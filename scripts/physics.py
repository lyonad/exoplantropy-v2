"""Transit photometry astrophysics utilities, feature engineering, and simulation.

This module is the single source of truth for:
1. Physical constants and domain plausibility bounds for exoplanet transits.
2. Deterministic, leak-free scikit-learn feature engineering
   (`TransitPhysicsTransformer`) embedded inside every trained pipeline so
   training and serving share identical transformations.
3. Analytical limb-darkened transit light-curve synthesis for the interactive
   web simulation (`/manual`).
4. Out-of-distribution (OOD) and physical-plausibility diagnostics.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# --- Astrophysical constants ---
R_SUN_TO_R_EARTH = 109.07637070600963  # IAU nominal solar / Earth equatorial radius ratio
LOGG_SUN_CGS = 4.438068  # log10(GM_sun / R_sun^2) in cgs [cm/s^2]
TEFF_SUN_K = 5772.0  # IAU nominal solar effective temperature [K]
# Kepler's 3rd law constant: ((G * rho_sun_cgs * (86400 s/day)^2) / (3 * pi))^(1/3)
# With G = 6.67430e-8 cgs, rho_sun = 1.408 g/cm^3 -> (74.432)^(1/3) ~= 4.20649
KEPLER_A_OVER_RS_COEFF = 4.20649

# Canonical 10-feature input contract shared across CLI, CSV uploads, and UI
STANDARD_FEATURES: Tuple[str, ...] = (
    "orbital_period_days",
    "transit_duration_hr",
    "transit_depth_ppm",
    "planet_radius_rearth",
    "equilibrium_temp_k",
    "insolation_flux_earth",
    "stellar_teff_k",
    "stellar_radius_rsun",
    "stellar_logg_cgs",
    "magnitude",
)

# Physical hard-validity rules applied during harmonization & inference.
# Values strictly violating physics (e.g. non-positive radii, >100% transit depth)
# are coerced to NaN so the pipeline imputer handles them safely.
PHYSICAL_VALIDITY_BOUNDS: Dict[str, Tuple[Optional[float], Optional[float]]] = {
    "orbital_period_days": (1e-3, 1e6),       # > 1.4 min
    "transit_duration_hr": (1e-3, 1e4),       # > 3.6 sec
    "transit_depth_ppm": (1e-2, 1_000_000.0), # (0%, 100%] light drop
    "planet_radius_rearth": (1e-2, 1e6),      # positive radius (large EBs retained!)
    "equilibrium_temp_k": (1.0, 1e5),         # > 1 K
    "insolation_flux_earth": (1e-6, 1e9),     # strictly positive flux
    "stellar_teff_k": (1000.0, 100_000.0),    # brown dwarf to O-star range
    "stellar_radius_rsun": (1e-2, 2000.0),    # white/red dwarf to supergiant
    "stellar_logg_cgs": (-1.0, 8.0),          # supergiant to white dwarf
    "magnitude": (-5.0, 30.0),                # apparent photometric magnitude
}

# Derived physics feature names produced by TransitPhysicsTransformer
PHYSICS_DERIVED_FEATURES: Tuple[str, ...] = (
    "log10_orbital_period",
    "log10_transit_duration",
    "log10_transit_depth_ppm",
    "log10_planet_radius",
    "log10_equilibrium_temp",
    "log10_insolation_flux",
    "log10_stellar_radius",
    "radius_ratio_rp_rs",
    "log_depth_consistency",
    "transit_duty_cycle",
    "log10_stellar_density_solar",
    "log10_a_over_rs",
    "duration_to_tmax_ratio",
    "log_teq_consistency",
    "log10_stellar_luminosity",
)


def sanitize_physical_dataframe(
    df: pd.DataFrame,
    columns: Sequence[str] = STANDARD_FEATURES,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Coerce non-numeric or physically impossible values to NaN.

    Returns the sanitized DataFrame copy and a count of coerced anomalies per column.
    """
    out = df.copy()
    anomaly_counts: Dict[str, int] = {}

    for col in columns:
        if col not in out.columns:
            continue
        series = pd.to_numeric(out[col], errors="coerce").astype(float)
        # Replace +/-inf with NaN
        inf_mask = np.isinf(series.to_numpy(dtype=float, copy=False))
        low, high = PHYSICAL_VALIDITY_BOUNDS.get(col, (None, None))
        invalid = pd.Series(inf_mask, index=series.index)
        if low is not None:
            invalid |= series.notna() & (series < low)
        if high is not None:
            invalid |= series.notna() & (series > high)

        count = int(invalid.sum())
        if count > 0:
            series = series.mask(invalid, np.nan)
        anomaly_counts[col] = count
        out[col] = series

    return out, anomaly_counts


def compute_physics_features(
    df: pd.DataFrame,
    include_magnitude: bool = True,
    include_physics: bool = True,
    include_missing_flags: bool = False,
) -> pd.DataFrame:
    """Compute astrophysically motivated transit features from the 10 standard columns.

    All formulas operate element-wise (row-independent), ensuring zero leakage
    across train/validation/test splits.
    """
    clean_df, _ = sanitize_physical_dataframe(df, STANDARD_FEATURES)

    base_cols = [
        c for c in STANDARD_FEATURES
        if c in clean_df.columns and (include_magnitude or c != "magnitude")
    ]
    result = clean_df[base_cols].copy()

    if include_missing_flags:
        for col in base_cols:
            result[f"isna_{col}"] = clean_df[col].isna().astype(float)

    if not include_physics:
        return result

    def _col(name: str) -> pd.Series:
        if name in clean_df.columns:
            return clean_df[name].astype(float)
        return pd.Series(np.nan, index=clean_df.index, dtype=float)

    period = _col("orbital_period_days")
    duration_hr = _col("transit_duration_hr")
    depth_ppm = _col("transit_depth_ppm")
    planet_r = _col("planet_radius_rearth")
    teq = _col("equilibrium_temp_k")
    insol = _col("insolation_flux_earth")
    st_teff = _col("stellar_teff_k")
    st_rad = _col("stellar_radius_rsun")
    st_logg = _col("stellar_logg_cgs")

    with np.errstate(divide="ignore", invalid="ignore"):
        # 1. Log-scale transforms for heavy-tailed positive astrophysics observables
        result["log10_orbital_period"] = np.log10(period.where(period > 0))
        result["log10_transit_duration"] = np.log10(duration_hr.where(duration_hr > 0))
        result["log10_transit_depth_ppm"] = np.log10(depth_ppm.where(depth_ppm > 0))
        result["log10_planet_radius"] = np.log10(planet_r.where(planet_r > 0))
        result["log10_equilibrium_temp"] = np.log10(teq.where(teq > 0))
        result["log10_insolation_flux"] = np.log10(insol.where(insol > 0))
        result["log10_stellar_radius"] = np.log10(st_rad.where(st_rad > 0))

        # 2. Geometric planet-to-star radius ratio k = R_p / R_*
        rp_over_rs = planet_r / (st_rad * R_SUN_TO_R_EARTH)
        result["radius_ratio_rp_rs"] = rp_over_rs.clip(lower=0.0, upper=20.0)

        # 3. Transit depth consistency: log10(delta_obs / (k^2 * 1e6))
        # Real transits cluster near ~0.04-0.06 (limb brightening of central transit);
        # grazing / diluted eclipsing binaries deviate strongly.
        expected_depth_ppm = (rp_over_rs ** 2) * 1_000_000.0
        depth_ratio = depth_ppm / expected_depth_ppm.where(expected_depth_ppm > 1e-4)
        result["log_depth_consistency"] = np.log10(depth_ratio.where(depth_ratio > 0)).clip(-4.0, 4.0)

        # 4. Transit duty cycle: fraction of orbital period spent in transit
        period_hr = period * 24.0
        duty_cycle = duration_hr / period_hr.where(period_hr > 0)
        result["transit_duty_cycle"] = duty_cycle.clip(lower=0.0, upper=1.0)

        # 5. Stellar mean density relative to solar: rho_* / rho_sun = 10^(logg - logg_sun) / R_*
        log10_rho_solar = (st_logg - LOGG_SUN_CGS) - np.log10(st_rad.where(st_rad > 0))
        log10_rho_solar = log10_rho_solar.clip(-6.0, 4.0)
        result["log10_stellar_density_solar"] = log10_rho_solar
        rho_solar = np.power(10.0, log10_rho_solar)

        # 6. Scaled semi-major axis a / R_* from Kepler's 3rd law
        a_over_rs = KEPLER_A_OVER_RS_COEFF * np.cbrt(rho_solar * (period ** 2))
        a_over_rs = a_over_rs.where(a_over_rs > 0)
        result["log10_a_over_rs"] = np.log10(a_over_rs).clip(-2.0, 5.0)

        # 7. Observed duration vs maximum central circular transit duration T_max
        # T_max = (P / pi) * arcsin((1 + k) / (a / R_*))  (using small-angle safe clip)
        sin_arg = ((1.0 + rp_over_rs.clip(0.0, 5.0)) / a_over_rs).clip(lower=1e-6, upper=1.0)
        t_max_hr = (period_hr / math.pi) * np.arcsin(sin_arg)
        dur_ratio = duration_hr / t_max_hr.where(t_max_hr > 1e-4)
        result["duration_to_tmax_ratio"] = dur_ratio.clip(lower=0.0, upper=10.0)

        # 8. Radiative equilibrium temperature consistency (zero-albedo, full redistribution)
        # T_eq_calc = T_eff * sqrt(R_* / (2 * a)) = T_eff / sqrt(2 * (a / R_*))
        teq_calc = st_teff / np.sqrt(2.0 * a_over_rs.where(a_over_rs > 0.5))
        teq_ratio = teq / teq_calc.where(teq_calc > 1.0)
        result["log_teq_consistency"] = np.log10(teq_ratio.where(teq_ratio > 0)).clip(-3.0, 3.0)

        # 9. Stellar bolometric luminosity: log10(L_* / L_sun) = 2 log10(R_*) + 4 log10(T_eff / T_sun)
        log10_lum = (
            2.0 * np.log10(st_rad.where(st_rad > 0))
            + 4.0 * np.log10((st_teff / TEFF_SUN_K).where(st_teff > 0))
        )
        result["log10_stellar_luminosity"] = log10_lum.clip(-6.0, 8.0)

    # Guard against any stray infs from floating-point extremes
    result = result.replace([np.inf, -np.inf], np.nan)
    return result


class TransitPhysicsTransformer(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer embedding astrophysical feature engineering in pipelines."""

    def __init__(
        self,
        include_magnitude: bool = True,
        include_physics: bool = True,
        include_missing_flags: bool = False,
    ) -> None:
        self.include_magnitude = include_magnitude
        self.include_physics = include_physics
        self.include_missing_flags = include_missing_flags

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "TransitPhysicsTransformer":
        df = self._ensure_dataframe(X)
        self.feature_names_in_ = np.asarray(df.columns, dtype=object)
        self.n_features_in_ = df.shape[1]
        transformed = compute_physics_features(
            df,
            include_magnitude=self.include_magnitude,
            include_physics=self.include_physics,
            include_missing_flags=self.include_missing_flags,
        )
        self.output_features_ = list(transformed.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = self._ensure_dataframe(X)
        transformed = compute_physics_features(
            df,
            include_magnitude=self.include_magnitude,
            include_physics=self.include_physics,
            include_missing_flags=self.include_missing_flags,
        )
        if hasattr(self, "output_features_"):
            transformed = transformed.reindex(columns=self.output_features_)
        return transformed

    def get_feature_names_out(self, input_features: Optional[Sequence[str]] = None) -> np.ndarray:
        if hasattr(self, "output_features_"):
            return np.asarray(self.output_features_, dtype=object)
        return np.asarray(STANDARD_FEATURES, dtype=object)

    def _ensure_dataframe(self, X: Any) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X
        cols = (
            list(self.feature_names_in_)
            if hasattr(self, "feature_names_in_")
            else list(STANDARD_FEATURES[: X.shape[1]])
        )
        return pd.DataFrame(X, columns=cols)


def _stellar_appearance_and_ld(st_teff: float) -> Tuple[Dict[str, str], float, float]:
    """Return consistent spectral tint and Teff-dependent quadratic limb-darkening (u1, u2).

    Mirrors `stellarAppearance()` in `static/js/transit_physics.js` so `/api/simulate`
    and the client-side observatory render identical physical profiles.
    """
    if st_teff >= 9500:
        return {"core": "#ffffff", "mid": "#dbeafe", "edge": "#60a5fa", "spectral": "B/A-type (Hot Blue-White)"}, 0.22, 0.26
    if st_teff >= 7200:
        return {"core": "#ffffff", "mid": "#e0f2fe", "edge": "#93c5fd", "spectral": "A-type (Blue-White)"}, 0.28, 0.27
    if st_teff >= 6000:
        return {"core": "#ffffff", "mid": "#fef9c3", "edge": "#fde047", "spectral": "F-type (Yellow-White)"}, 0.36, 0.26
    if st_teff >= 5200:
        return {"core": "#ffffff", "mid": "#fde68a", "edge": "#f59e0b", "spectral": "G-type (Sun-like)"}, 0.43, 0.24
    if st_teff >= 3900:
        return {"core": "#fff7ed", "mid": "#fdba74", "edge": "#ea580c", "spectral": "K-type (Orange Dwarf)"}, 0.52, 0.22
    return {"core": "#ffedd5", "mid": "#fb923c", "edge": "#dc2626", "spectral": "M-type (Red Dwarf)"}, 0.58, 0.20


def _circle_overlap_area(zi: float, k_val: float) -> float:
    if zi >= 1.0 + k_val:
        return 0.0
    if zi <= abs(1.0 - k_val):
        return math.pi * (min(k_val, 1.0) ** 2)
    c1 = float(np.clip((zi * zi + 1.0 - k_val * k_val) / (2.0 * zi), -1.0, 1.0))
    c2 = float(np.clip((zi * zi + k_val * k_val - 1.0) / (2.0 * zi * k_val), -1.0, 1.0))
    part3 = 0.5 * math.sqrt(
        max(0.0, (-zi + 1.0 + k_val) * (zi + 1.0 - k_val) * (zi - 1.0 + k_val) * (zi + 1.0 + k_val))
    )
    return math.acos(c1) + (k_val ** 2) * math.acos(c2) - part3


def compute_physical_transit_curve(
    feature_values: Mapping[str, object],
    stats: Optional[pd.DataFrame] = None,
    n_points: int = 361,
    u1: Optional[float] = None,
    u2: Optional[float] = None,
) -> Dict[str, Any]:
    """Synthesize a physically grounded limb-darkened phase-folded transit light curve.

    Uses exact outer/inner contact geometry (`z(T1) = z(T4) = 1 + k`), Kepler's 3rd law
    from stellar `log g`, `R_*`, and orbital period, and Teff-dependent quadratic limb
    darkening aligned identically with `static/js/transit_physics.js`.
    """
    if not feature_values:
        raise ValueError("Feature values are required to build a transit simulation.")

    def _lookup(keys: Sequence[str], fallback: float) -> float:
        for key in keys:
            if key in feature_values and feature_values[key] is not None:
                try:
                    val = float(feature_values[key])
                    if math.isfinite(val):
                        return val
                except (TypeError, ValueError):
                    pass
            if stats is not None and key in stats.index:
                try:
                    val = float(stats.loc[key, "median"])
                    if math.isfinite(val):
                        return val
                except Exception:
                    pass
        return fallback

    period_days = float(np.clip(_lookup(["orbital_period_days", "pl_orbper", "koi_period"], 5.7), 0.05, 5e4))
    period_hr = period_days * 24.0
    duration_hr = float(np.clip(_lookup(["transit_duration_hr", "pl_trandurh"], 3.2), 0.05, period_hr * 0.48))
    depth_ppm = float(np.clip(_lookup(["transit_depth_ppm", "pl_trandep", "koi_depth"], 850.0), 1.0, 950_000.0))
    planet_r = float(np.clip(_lookup(["planet_radius_rearth", "pl_rade", "koi_prad"], 2.5), 0.05, 5000.0))
    st_rad = float(np.clip(_lookup(["stellar_radius_rsun", "st_rad", "koi_srad"], 1.0), 0.05, 500.0))
    st_logg = float(np.clip(_lookup(["stellar_logg_cgs", "st_logg", "koi_slogg"], LOGG_SUN_CGS), 0.0, 7.0))
    st_teff = float(np.clip(_lookup(["stellar_teff_k", "st_teff", "koi_steff"], TEFF_SUN_K), 2200.0, 35000.0))

    # Derive stellar density and Keplerian a / R_*
    rho_solar = float(np.clip((10.0 ** (st_logg - LOGG_SUN_CGS)) / st_rad, 1e-5, 1e4))
    a_over_rs = float(np.clip(KEPLER_A_OVER_RS_COEFF * ((rho_solar * (period_days ** 2)) ** (1.0 / 3.0)), 1.8, 400.0))

    # Geometric planet-to-star radius ratio k = R_p / R_*
    k_geom = float(planet_r / (st_rad * R_SUN_TO_R_EARTH))
    depth_frac = float(np.clip(depth_ppm / 1_000_000.0, 1e-6, 0.95))
    k_from_depth = math.sqrt(depth_frac)
    k_vis = float(np.clip(k_from_depth, 0.004, 0.65))

    duration_fraction = float(np.clip(duration_hr / period_hr, 0.0005, 0.45))

    # Estimate T_max and impact parameter b (matching JS grazing eclipsing-binary logic)
    sin_arg = min(1.0, max(1e-5, (1.0 + min(k_geom, 2.0)) / a_over_rs))
    t_max_hr = (period_hr / math.pi) * math.asin(sin_arg)
    dur_ratio = duration_hr / max(t_max_hr, 1e-4)
    if dur_ratio < 1.0:
        impact_parameter = float(np.clip(math.sqrt(max(0.0, 1.0 - dur_ratio ** 2)), 0.0, 0.97))
    else:
        impact_parameter = 0.0
    if planet_r > 22.0 and k_vis >= 0.25 and impact_parameter < 0.72:
        impact_parameter = float(np.clip(1.0 - k_vis * 0.45, 0.75, 0.88))

    star_color, teff_u1, teff_u2 = _stellar_appearance_and_ld(st_teff)
    eff_u1 = teff_u1 if u1 is None else float(u1)
    eff_u2 = teff_u2 if u2 is None else float(u2)
    i_mean = 1.0 - eff_u1 / 3.0 - eff_u2 / 6.0

    # Exact outer contact condition at phase = +/- D/2:
    # a_eff^2 * sin^2(pi*D) + b^2 * cos^2(pi*D) = (1 + k)^2  =>  z(T1) = z(T4) = 1 + k identically!
    half_tot = duration_fraction / 2.0
    t1_phase = -half_tot
    t4_phase = half_tot
    sin_pi_d = max(math.sin(math.pi * duration_fraction), 1e-5)
    cos_pi_d = math.cos(math.pi * duration_fraction)
    outer_sq = max(1e-6, (1.0 + k_vis) ** 2 - (impact_parameter * cos_pi_d) ** 2)
    a_eff = math.sqrt(outer_sq) / sin_pi_d

    # Exact inner contact phases T2/T3 when non-grazing (b < 1 - k)
    is_grazing = (impact_parameter + k_vis) >= 0.995
    t2_phase = 0.0
    t3_phase = 0.0
    denom_sq = max(1e-9, a_eff * a_eff - impact_parameter * impact_parameter)
    inner_num = max(0.0, 1.0 - k_vis) ** 2 - impact_parameter * impact_parameter
    if not is_grazing and inner_num > 0.0 and denom_sq > 0.0:
        sin_in = math.sqrt(min(1.0, inner_num / denom_sq))
        phi_in = math.asin(sin_in) / (2.0 * math.pi)
        t2_phase = -min(half_tot, phi_in)
        t3_phase = min(half_tot, phi_in)

    def _raw_drop_at_z(zi: float) -> float:
        area = _circle_overlap_area(zi, k_vis)
        if area <= 0.0:
            return 0.0
        r_eff = min(zi, 0.999)
        mu = math.sqrt(max(0.0, 1.0 - r_eff * r_eff))
        limb_intensity = 1.0 - eff_u1 * (1.0 - mu) - eff_u2 * ((1.0 - mu) ** 2)
        return (area / math.pi) * (limb_intensity / i_mean)

    center_raw_drop = max(1e-9, _raw_drop_at_z(impact_parameter))
    depth_anchor_scale = depth_frac / center_raw_drop

    # Build a zoomed phase window around transit center (phase = 0) spanning +/- 2.5 * duration_fraction
    half_window = float(np.clip(max(duration_fraction * 2.5, 0.03), 0.03, 0.5))
    phases_zoom = np.linspace(-half_window, half_window, n_points)

    flux = np.ones(n_points, dtype=float)
    for i, ph in enumerate(phases_zoom):
        wrapped = ((float(ph) + 0.5) % 1.0 + 1.0) % 1.0 - 0.5
        if abs(wrapped) >= 0.25:
            continue
        th = 2.0 * math.pi * wrapped
        zi = math.hypot(a_eff * math.sin(th), impact_parameter * math.cos(th))
        if zi >= 1.0 + k_vis:
            continue
        drop = _raw_drop_at_z(zi) * depth_anchor_scale
        flux[i] = float(np.clip(1.0 - drop, 0.0, 1.0))

    expected_depth_ppm = min(1_000_000.0, (k_geom ** 2) * 1_000_000.0)
    depth_consistency_ratio = depth_ppm / max(expected_depth_ppm, 1e-3)

    return {
        "phase": [round(float(v), 6) for v in phases_zoom.tolist()],
        "flux": [round(float(v), 7) for v in flux.tolist()],
        "half_window": round(half_window, 5),
        "radius_ratio": round(k_vis, 5),
        "geometric_radius_ratio": round(k_geom, 5),
        "impact_parameter": round(impact_parameter, 4),
        "semi_major_ratio": round(a_over_rs, 3),
        "depth": round(depth_frac, 7),
        "depth_ppm": round(depth_ppm, 2),
        "expected_depth_ppm": round(expected_depth_ppm, 2),
        "depth_consistency_ratio": round(depth_consistency_ratio, 3),
        "duration_hours": round(duration_hr, 4),
        "tmax_hours": round(t_max_hr, 4),
        "duration_to_tmax": round(dur_ratio, 3),
        "period_hours": round(period_hr, 4),
        "period_days": round(period_days, 4),
        "duration_fraction": round(duration_fraction, 5),
        "t1_phase": round(t1_phase, 6),
        "t2_phase": round(t2_phase, 6),
        "t3_phase": round(t3_phase, 6),
        "t4_phase": round(t4_phase, 6),
        "u1": round(eff_u1, 3),
        "u2": round(eff_u2, 3),
        "stellar_density_solar": round(rho_solar, 4),
        "stellar_teff_k": round(st_teff, 1),
        "star_color": star_color,
    }


def evaluate_physical_plausibility(feature_values: Mapping[str, object]) -> List[Dict[str, str]]:
    """Return human-readable astrophysical plausibility warnings for a target."""
    warnings: List[Dict[str, str]] = []

    def _get(key: str) -> Optional[float]:
        val = feature_values.get(key)
        if val is None:
            return None
        try:
            f = float(val)
            return f if math.isfinite(f) else None
        except (TypeError, ValueError):
            return None

    rp = _get("planet_radius_rearth")
    rs = _get("stellar_radius_rsun")
    depth = _get("transit_depth_ppm")
    dur = _get("transit_duration_hr")
    period = _get("orbital_period_days")
    logg = _get("stellar_logg_cgs")

    if rp is not None and rp > 22.0:
        warnings.append({
            "severity": "warning",
            "code": "OVERSIZED_RADIUS",
            "message": (
                f"Radius planet ({rp:.1f} R⊕) melebihi batas fisik planet raksasa (~22 R⊕ / ~2 R_Jup); "
                "sangat mungkin merupakan bintang katai coklat atau sistem bintang biner gerhana (eclipsing binary)."
            ),
        })

    if depth is not None and depth > 50_000.0:
        warnings.append({
            "severity": "warning",
            "code": "EXTREME_DEPTH",
            "message": (
                f"Kedalaman transit ({depth:,.0f} ppm = {depth / 10000:.2f}%) sangat dalam; "
                "transit planet biasa jarang melampaui ~5% (50.000 ppm)."
            ),
        })

    if rp is not None and rs is not None and depth is not None and rp > 0 and rs > 0 and depth > 0:
        exp_ppm = ((rp / (rs * R_SUN_TO_R_EARTH)) ** 2) * 1_000_000.0
        ratio = depth / max(exp_ppm, 1e-3)
        if ratio < 0.25 or ratio > 4.0:
            warnings.append({
                "severity": "warning",
                "code": "DEPTH_RADIUS_MISMATCH",
                "message": (
                    f"Kedalaman transit teramati ({depth:,.0f} ppm) tidak konsisten dengan kedalaman geometris "
                    f"(R_p/R_*)² ≈ {exp_ppm:,.0f} ppm (rasio {ratio:.2f}×). Dapat mengindikasikan kontaminasi cahaya/blending atau transit grazing."
                ),
            })

    if period is not None and dur is not None and rs is not None and logg is not None and period > 0 and dur > 0 and rs > 0:
        rho_solar = (10.0 ** (logg - LOGG_SUN_CGS)) / rs
        a_rs = KEPLER_A_OVER_RS_COEFF * ((max(rho_solar, 1e-5) * (period ** 2)) ** (1.0 / 3.0))
        k = (rp / (rs * R_SUN_TO_R_EARTH)) if (rp and rp > 0) else 0.05
        sin_arg = min(1.0, max(1e-5, (1.0 + k) / max(a_rs, 1.0)))
        t_max_hr = (period * 24.0 / math.pi) * math.asin(sin_arg)
        dur_ratio = dur / max(t_max_hr, 1e-4)
        if dur_ratio > 1.8:
            warnings.append({
                "severity": "warning",
                "code": "DURATION_EXCEEDS_KEPLERIAN",
                "message": (
                    f"Durasi transit ({dur:.2f} jam) mencapai {dur_ratio:.2f}× batas orbit melingkar Keplerian "
                    f"(T_max ≈ {t_max_hr:.2f} jam). Biasanya mengindikasikan bintang induk lebih besar dari estimasi, "
                    "orbit sangat eksentrik, atau false positive latar belakang."
                ),
            })

    return warnings
