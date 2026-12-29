"""Tests for data harmonization, transit physics transforms, and anti-leakage grouping."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import (
    DATA_PATH,
    PROVENANCE_PATH,
    STANDARD_FEATURES,
    load_combined_dataset,
    load_k2_dataset,
    load_kepler_dataset,
    load_tess_dataset,
)
from scripts.physics import (
    R_SUN_TO_R_EARTH,
    TransitPhysicsTransformer,
    compute_physical_transit_curve,
    evaluate_physical_plausibility,
    sanitize_physical_dataframe,
)
from scripts.training_core import grouped_holdout_split


def test_harmonized_dataset_and_provenance_integrity():
    assert DATA_PATH.exists(), "combined_exoplanets.csv must exist"
    assert PROVENANCE_PATH.exists(), "data_provenance.json must exist"

    prov = json.loads(PROVENANCE_PATH.read_text(encoding="utf-8"))
    assert prov["total_rows"] == 19073
    assert prov["vetted_rows"] == 10977
    assert prov["unvetted_candidate_rows"] == 8096

    # K2 transit depth unit fix verified: all 3 missions aligned near ~1.05-1.15 limb-darkened ratio
    ratios = prov["median_observed_to_geometric_depth_ratio"]
    for mission in ("KEPLER", "K2", "TESS"):
        assert 0.95 <= ratios[mission] <= 1.25, f"{mission} depth ratio misaligned: {ratios[mission]}"


def test_mission_loaders_actually_filter_missions():
    kep = load_kepler_dataset(vetted_only=False)
    k2 = load_k2_dataset(vetted_only=False)
    tess = load_tess_dataset(vetted_only=False)
    all_ds = load_combined_dataset(mission=None, vetted_only=False)

    assert set(kep.metadata["mission"].unique()) == {"KEPLER"}
    assert set(k2.metadata["mission"].unique()) == {"K2"}
    assert set(tess.metadata["mission"].unique()) == {"TESS"}
    assert len(kep.features) + len(k2.features) + len(tess.features) == len(all_ds.features) == 19073


def test_vetted_only_excludes_candidates():
    vetted = load_combined_dataset(vetted_only=True)
    disps = set(vetted.metadata["disposition"].unique())
    assert disps == {"CONFIRMED", "FALSE_POSITIVE"}
    assert "CANDIDATE" not in disps
    assert len(vetted.features) == 10977


def test_grouped_holdout_split_has_zero_host_star_leakage():
    vetted = load_combined_dataset(vetted_only=True)
    train_idx, test_idx = grouped_holdout_split(vetted, n_splits=5, random_state=42)
    train_groups = set(vetted.groups.iloc[train_idx])
    test_groups = set(vetted.groups.iloc[test_idx])
    assert len(train_groups & test_groups) == 0


def test_physical_sanitization_coerces_impossible_values():
    df = pd.DataFrame([{
        "orbital_period_days": -5.0,          # impossible
        "transit_duration_hr": 0.0,           # impossible
        "transit_depth_ppm": 1_500_000.0,     # >100% impossible
        "planet_radius_rearth": 2.5,
        "equilibrium_temp_k": 300.0,
        "insolation_flux_earth": float("inf"),# non-finite
        "stellar_teff_k": 5772.0,
        "stellar_radius_rsun": 1.0,
        "stellar_logg_cgs": 4.44,
        "magnitude": 12.0,
    }])
    clean, counts = sanitize_physical_dataframe(df)
    assert pd.isna(clean.loc[0, "orbital_period_days"])
    assert pd.isna(clean.loc[0, "transit_duration_hr"])
    assert pd.isna(clean.loc[0, "transit_depth_ppm"])
    assert pd.isna(clean.loc[0, "insolation_flux_earth"])
    assert clean.loc[0, "planet_radius_rearth"] == 2.5
    assert counts["transit_depth_ppm"] == 1


def test_physics_transformer_math_and_row_independence():
    # Earth-Sun exact analog: P=365.25d, Rp=1 R_earth, Rs=1 R_sun, logg=4.438, Teff=5772K
    expected_depth = ((1.0 / R_SUN_TO_R_EARTH) ** 2) * 1e6  # ~84.05 ppm
    row_earth = {
        "orbital_period_days": 365.25,
        "transit_duration_hr": 13.0,
        "transit_depth_ppm": expected_depth,
        "planet_radius_rearth": 1.0,
        "equilibrium_temp_k": 279.0,
        "insolation_flux_earth": 1.0,
        "stellar_teff_k": 5772.0,
        "stellar_radius_rsun": 1.0,
        "stellar_logg_cgs": 4.438,
        "magnitude": 12.0,
    }
    row_hot_jup = {
        "orbital_period_days": 3.0,
        "transit_duration_hr": 2.5,
        "transit_depth_ppm": 12000.0,
        "planet_radius_rearth": 12.0,
        "equilibrium_temp_k": 1400.0,
        "insolation_flux_earth": 800.0,
        "stellar_teff_k": 6000.0,
        "stellar_radius_rsun": 1.1,
        "stellar_logg_cgs": 4.35,
        "magnitude": 10.5,
    }
    tr = TransitPhysicsTransformer()
    two_rows = tr.fit_transform(pd.DataFrame([row_earth, row_hot_jup]))
    one_row = tr.transform(pd.DataFrame([row_earth]))

    # Row independence check (zero cross-row leakage)
    pd.testing.assert_series_equal(two_rows.iloc[0], one_row.iloc[0])

    # Earth-Sun physics checks
    assert abs(one_row.loc[0, "log_depth_consistency"]) < 0.01  # obs == geom depth
    assert abs(one_row.loc[0, "log10_stellar_density_solar"]) < 0.01  # rho == 1 rho_sun
    assert abs(one_row.loc[0, "log10_stellar_luminosity"]) < 0.01  # L == 1 L_sun
    # Earth a/R_sun ~ 215 -> log10(215) ~ 2.33
    assert 2.28 < one_row.loc[0, "log10_a_over_rs"] < 2.38
    # Central Earth transit T_max ~ 13.0 hr -> duration_to_tmax_ratio ~ 1.0
    assert 0.90 < one_row.loc[0, "duration_to_tmax_ratio"] < 1.10


def test_transit_light_curve_physics_and_plausibility_warnings():
    earth_like = {
        "orbital_period_days": 10.0,
        "transit_duration_hr": 3.5,
        "transit_depth_ppm": 10000.0,  # 1%
        "planet_radius_rearth": 10.9,
        "stellar_radius_rsun": 1.0,
        "stellar_logg_cgs": 4.44,
        "stellar_teff_k": 5772.0,
    }
    sim = compute_physical_transit_curve(earth_like)
    flux = np.asarray(sim["flux"])
    phase = np.asarray(sim["phase"])
    assert len(flux) == len(phase) == 361
    # Minimum flux should occur right at mid-transit (phase == 0)
    min_idx = int(np.argmin(flux))
    assert abs(phase[min_idx]) < 1e-4
    assert math.isclose(1.0 - float(flux[min_idx]), 0.01, rel_tol=0.02)

    # Plausibility warnings should fire on an oversized eclipsing binary
    eb_warnings = evaluate_physical_plausibility({
        "orbital_period_days": 1.5,
        "transit_duration_hr": 8.0,
        "transit_depth_ppm": 150000.0,
        "planet_radius_rearth": 55.0,
        "stellar_radius_rsun": 1.0,
        "stellar_logg_cgs": 4.44,
    })
    codes = {w["code"] for w in eb_warnings}
    assert "OVERSIZED_RADIUS" in codes
    assert "EXTREME_DEPTH" in codes
    assert "DURATION_EXCEEDS_KEPLERIAN" in codes


def test_exact_transit_contact_geometry_and_js_python_parity():
    """Regression M1: exact contact z(T1)=z(T4)=1+k (zero flux leakage outside T1/T4)
    AND exact parity between Python compute_physical_transit_curve and JS transit_physics.js."""
    import subprocess

    # 1. Short-period high-b grazing test where old y=b*cos(2*pi*phase) leaked 5.16% flux at T1
    short_hot_b = {
        "orbital_period_days": 0.45,
        "transit_duration_hr": 1.2,
        "transit_depth_ppm": 18000.0,
        "planet_radius_rearth": 15.0,
        "stellar_radius_rsun": 1.0,
        "stellar_logg_cgs": 4.44,
        "stellar_teff_k": 5772.0,
    }
    sim = compute_physical_transit_curve(short_hot_b, n_points=801)
    phases = np.asarray(sim["phase"])
    flux = np.asarray(sim["flux"])
    t1, t4 = float(sim["t1_phase"]), float(sim["t4_phase"])
    outside = (phases <= t1 - 1e-6) | (phases >= t4 + 1e-6)
    assert outside.any()
    assert float(np.min(flux[outside])) == pytest.approx(1.0, abs=1e-6), "Flux leaked outside T1/T4!"

    # 2. Grazing eclipsing binary parity between Python backend and JS client
    eb = {
        "orbital_period_days": 1.85,
        "transit_duration_hr": 3.4,
        "transit_depth_ppm": 115000.0,
        "planet_radius_rearth": 38.0,
        "equilibrium_temp_k": 1850.0,
        "insolation_flux_earth": 1950.0,
        "stellar_teff_k": 6100.0,
        "stellar_radius_rsun": 1.15,
        "stellar_logg_cgs": 4.35,
        "magnitude": 11.4,
    }
    py_eb = compute_physical_transit_curve(eb)
    assert py_eb["impact_parameter"] >= 0.75, "Backend must model grazing EB consistently with frontend"
    assert py_eb["u1"] == pytest.approx(0.36, abs=1e-3)
    assert py_eb["u2"] == pytest.approx(0.26, abs=1e-3)

    # Cross-check directly against Node execution of static/js/transit_physics.js
    js_path = (PROJECT_ROOT / "static" / "js" / "transit_physics.js").as_posix()
    node_code = (
        f"const fs=require('fs'), vm=require('vm');"
        f"const ctx={{window:{{}}, Math, Number, Array, Object}};"
        f"vm.runInNewContext(fs.readFileSync('{js_path}','utf8'), ctx);"
        f"const P=ctx.window.ExoTransitPhysics;"
        f"const m1=P.buildTransitModel({json.dumps(short_hot_b)},{{}});"
        f"const m2=P.buildTransitModel({json.dumps(eb)},{{}});"
        f"console.log(JSON.stringify({{"
        f"fT1:m1.fluxAtPhase(m1.t1Phase),"
        f"fBefore:m1.fluxAtPhase(m1.t1Phase - 0.002),"
        f"eb_b:m2.impactParameter,"
        f"eb_u1:m2.u1, eb_u2:m2.u2,"
        f"eb_t1:m2.t1Phase, eb_t4:m2.t4Phase,"
        f"eb_fT1:m2.fluxAtPhase(m2.t1Phase)"
        f"}}));"
    )
    proc = subprocess.run(["node", "-e", node_code], capture_output=True, text=True, check=True)
    js_res = json.loads(proc.stdout.strip())
    assert js_res["fT1"] == pytest.approx(1.0, abs=1e-6)
    assert js_res["fBefore"] == pytest.approx(1.0, abs=1e-6)
    assert js_res["eb_fT1"] == pytest.approx(1.0, abs=1e-6)
    assert js_res["eb_b"] == pytest.approx(py_eb["impact_parameter"], abs=1e-3)
    assert js_res["eb_u1"] == pytest.approx(py_eb["u1"], abs=1e-3)
    assert js_res["eb_u2"] == pytest.approx(py_eb["u2"], abs=1e-3)
    assert js_res["eb_t1"] == pytest.approx(py_eb["t1_phase"], abs=1e-5)
    assert js_res["eb_t4"] == pytest.approx(py_eb["t4_phase"], abs=1e-5)
