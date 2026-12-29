"""Tests for ML pipeline consistency, zero train-serve skew, OOD, SHAP, and custom retraining."""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import STANDARD_FEATURES, load_k2_dataset
from services.exoplanet_service import (
    DEFAULT_MODEL_NAMES,
    EXOPLANET_PRESETS,
    evaluate_ood_for_features,
    explain_single_prediction,
    load_model_registry,
    load_models,
    run_predictions,
    summarize_model_consensus,
    train_custom_model,
)


def test_all_production_models_and_registry_load():
    registry = load_model_registry()
    assert registry.get("schema_version") == "2.0"
    assert "ood_reference" in registry
    assert "ensemble" in registry

    model_map, missing = load_models("all", DEFAULT_MODEL_NAMES)
    assert len(missing) == 0, f"Missing models: {missing}"
    assert set(model_map.keys()) == set(DEFAULT_MODEL_NAMES)


def test_zero_train_serve_skew_on_missing_values():
    """Ensure run_predictions() preserves NaNs for the pipeline's median imputer (no fillna(0.0) skew!)."""
    k2 = load_k2_dataset(vetted_only=False)
    # Pick K2 rows with missing features (where old fillna(0.0) caused up to 0.97 probability error!)
    nan_rows = k2.features[k2.features.isna().any(axis=1)].head(15)
    assert len(nan_rows) >= 5

    model_map, _ = load_models("all", ["CatBoost", "LightGBM", "XGBoost"])
    served = run_predictions(model_map, nan_rows, operating_mode="standard")

    for name, pipe in model_map.items():
        direct_proba = pipe.predict_proba(nan_rows)[:, 1]
        served_proba = served[name]["planet_candidate_probability"].to_numpy()
        np.testing.assert_allclose(served_proba, direct_proba, atol=1e-12)


def test_local_shap_explanation_across_model_families():
    preset_df = pd.DataFrame([EXOPLANET_PRESETS[0]["values"]], columns=list(STANDARD_FEATURES))
    model_map, _ = load_models("all", ["CatBoost", "LightGBM", "Logistic Regression", "MLP"])

    for mname, pipe in model_map.items():
        exp = explain_single_prediction(pipe, mname, preset_df, top_n=5)
        assert exp["model"] == mname
        assert len(exp["concepts"]) >= 3
        assert any(abs(c["impact"]) > 0 for c in exp["concepts"])


def test_ood_detector_separates_nominal_and_extreme_inputs():
    nominal = pd.DataFrame([EXOPLANET_PRESETS[0]["values"]], columns=list(STANDARD_FEATURES))
    extreme = pd.DataFrame([{
        "orbital_period_days": 50000.0,
        "transit_duration_hr": 500.0,
        "transit_depth_ppm": 900000.0,
        "planet_radius_rearth": 5000.0,
        "equilibrium_temp_k": 25000.0,
        "insolation_flux_earth": 1e7,
        "stellar_teff_k": 35000.0,
        "stellar_radius_rsun": 150.0,
        "stellar_logg_cgs": 0.5,
        "magnitude": 2.0,
    }], columns=list(STANDARD_FEATURES))

    res_nom = evaluate_ood_for_features(nominal)
    res_ext = evaluate_ood_for_features(extreme)
    assert res_nom["statuses"][0] in {"in_distribution", "borderline"}
    assert res_ext["statuses"][0] == "ood"
    assert res_ext["distances"][0] > res_nom["distances"][0]
    assert len(res_ext["flags"][0]) >= 2


def test_consensus_summary_and_preset_sanity():
    model_map, _ = load_models("all", ["CatBoost", "XGBoost", "LightGBM"])

    # Confirmed planet preset (Kepler-22 b) should score high
    kep22_df = pd.DataFrame([EXOPLANET_PRESETS[0]["values"]], columns=list(STANDARD_FEATURES))
    preds_pos = run_predictions(model_map, kep22_df)
    probs_pos = {m: float(df["planet_candidate_probability"].iloc[0]) for m, df in preds_pos.items()}
    cons_pos = summarize_model_consensus(probs_pos)
    assert cons_pos["consensus_probability"] > 0.70

    # Eclipsing binary FP preset should score low
    eb_df = pd.DataFrame([EXOPLANET_PRESETS[3]["values"]], columns=list(STANDARD_FEATURES))
    preds_neg = run_predictions(model_map, eb_df)
    probs_neg = {m: float(df["planet_candidate_probability"].iloc[0]) for m, df in preds_neg.items()}
    cons_neg = summarize_model_consensus(probs_neg)
    assert cons_neg["consensus_probability"] < 0.30


def test_custom_retraining_uses_extra_training_file():
    """Regression test: extra_training_file MUST be merged before splitting and counted."""
    # Build tiny valid extra CSV (10 rows) using K2 subset so test runs fast
    extra_rows = []
    for i in range(10):
        row = dict(EXOPLANET_PRESETS[0 if i < 5 else 3]["values"])
        row["disposition"] = "CONFIRMED" if i < 5 else "FALSE_POSITIVE"
        extra_rows.append(row)
    csv_bytes = pd.DataFrame(extra_rows).to_csv(index=False).encode("utf-8")

    class _FakeUpload:
        filename = "extra.csv"
        def __init__(self, b: bytes):
            self.stream = io.BytesIO(b)

    _, metrics_base, _ = train_custom_model("k2", "Random Forest", {"n_estimators": 50, "cv_splits": 2}, None)
    _, metrics_extra, _ = train_custom_model(
        "k2", "Random Forest", {"n_estimators": 50, "cv_splits": 2}, _FakeUpload(csv_bytes)
    )
    assert metrics_extra["extra_rows_added"] == 10
    assert (metrics_extra["n_train"] + metrics_extra["n_test"]) == (metrics_base["n_train"] + metrics_base["n_test"] + 10)
