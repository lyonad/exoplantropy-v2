"""Shared dataset loaders, paths, OOD diagnostics, and preprocessing utilities."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

try:
    from scripts.physics import (
        PHYSICS_DERIVED_FEATURES,
        PHYSICAL_VALIDITY_BOUNDS,
        STANDARD_FEATURES,
        TransitPhysicsTransformer,
        compute_physics_features,
        evaluate_physical_plausibility,
        sanitize_physical_dataframe,
    )
except ImportError:  # When invoked directly from inside scripts/
    from physics import (  # type: ignore[no-redef]
        PHYSICS_DERIVED_FEATURES,
        PHYSICAL_VALIDITY_BOUNDS,
        STANDARD_FEATURES,
        TransitPhysicsTransformer,
        compute_physics_features,
        evaluate_physical_plausibility,
        sanitize_physical_dataframe,
    )

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
DATA_PATH = PROCESSED_DATA_DIR / "combined_exoplanets.csv"
PROVENANCE_PATH = PROCESSED_DATA_DIR / "data_provenance.json"
TESS_DATA_PATH = DATA_PATH
KEPLER_DATA_PATH = DATA_PATH
K2_DATA_PATH = DATA_PATH
REPORTS_DIR = PROJECT_ROOT / "reports"
METRICS_DIR = REPORTS_DIR / "metrics"
CONFUSION_MATRICES_DIR = REPORTS_DIR / "confusion_matrices"
FEATURE_IMPORTANCE_DIR = REPORTS_DIR / "feature_importance"
EVALUATION_DIR = REPORTS_DIR / "evaluation"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_REGISTRY_PATH = MODELS_DIR / "registry.json"

# Metadata columns preserved from combined_exoplanets.csv
IDENTIFIER_COLUMNS: Tuple[str, ...] = (
    "unified_id",
    "stellar_id",
    "disposition",
    "mission",
    "alt_names",
    "ra_deg",
    "dec_deg",
    "star_group_id",
    "cross_mission_ids",
)

# Column aliases allowing tolerant CSV uploads from raw NASA Kepler/TESS/K2 exports
FEATURE_COLUMN_ALIASES: Dict[str, Tuple[str, ...]] = {
    "orbital_period_days": ("orbital_period_days", "koi_period", "pl_orbper", "period", "orbital_period"),
    "transit_duration_hr": ("transit_duration_hr", "koi_duration", "pl_trandurh", "pl_trandur", "duration", "transit_duration"),
    "transit_depth_ppm": ("transit_depth_ppm", "koi_depth", "pl_trandep", "depth", "transit_depth"),
    "planet_radius_rearth": ("planet_radius_rearth", "koi_prad", "pl_rade", "planet_radius", "prad"),
    "equilibrium_temp_k": ("equilibrium_temp_k", "koi_teq", "pl_eqt", "teq", "eqt"),
    "insolation_flux_earth": ("insolation_flux_earth", "koi_insol", "pl_insol", "insol", "insolation"),
    "stellar_teff_k": ("stellar_teff_k", "koi_steff", "st_teff", "teff", "stellar_teff"),
    "stellar_radius_rsun": ("stellar_radius_rsun", "koi_srad", "st_rad", "srad", "stellar_radius"),
    "stellar_logg_cgs": ("stellar_logg_cgs", "koi_slogg", "st_logg", "logg", "stellar_logg"),
    "magnitude": ("magnitude", "koi_kepmag", "st_tmag", "sy_kepmag", "sy_tmag", "kepmag", "tmag", "mag"),
}

METADATA_COLUMN_ALIASES: Dict[str, Tuple[str, ...]] = {
    "unified_id": ("unified_id", "kepoi_name", "toi", "pl_name", "id", "target_id", "name"),
    "stellar_id": ("stellar_id", "kepid", "tid", "epic_hostname", "tic_id", "hostname"),
    "disposition": ("disposition", "koi_disposition", "tfopwg_disp", "label", "status"),
    "mission": ("mission", "catalogue", "catalog", "survey"),
    "alt_names": ("alt_names", "kepler_name", "k2_name", "ctoi_alias"),
    "ra_deg": ("ra_deg", "ra", "ra_str"),
    "dec_deg": ("dec_deg", "dec", "dec_str"),
    "star_group_id": ("star_group_id",),
}

TOP_FEATURES: Dict[str, Tuple[str, ...]] = {
    "all": STANDARD_FEATURES,
    "tess": STANDARD_FEATURES,
    "kepler": STANDARD_FEATURES,
    "k2": STANDARD_FEATURES,
}

# Positive log-scaled features for robust OOD distance calculations
LOG_SCALE_FEATURES = {
    "orbital_period_days",
    "transit_duration_hr",
    "transit_depth_ppm",
    "planet_radius_rearth",
    "equilibrium_temp_k",
    "insolation_flux_earth",
    "stellar_teff_k",
    "stellar_radius_rsun",
}


def _restrict_to_top_features(features: pd.DataFrame, dataset_key: str) -> pd.DataFrame:
    """Return a dataframe limited to the standard features."""
    selected = TOP_FEATURES.get(dataset_key, STANDARD_FEATURES)
    available_columns = [col for col in selected if col in features.columns]
    if not available_columns:
        return features
    return features[available_columns].copy()


@dataclass
class Dataset:
    """Feature matrix, binary target vector, metadata, and host-star grouping."""

    features: pd.DataFrame
    target: pd.Series
    metadata: Optional[pd.DataFrame] = None
    groups: Optional[pd.Series] = None


class DataFrameSimpleImputer(SimpleImputer):
    """SimpleImputer variant that preserves pandas DataFrame columns and index."""

    def transform(self, X):
        result = super().transform(X)
        if isinstance(X, pd.DataFrame):
            return pd.DataFrame(result, columns=X.columns, index=X.index)
        return result

    def fit_transform(self, X, y=None):
        result = super().fit_transform(X, y)
        if isinstance(X, pd.DataFrame):
            return pd.DataFrame(result, columns=X.columns, index=X.index)
        return result


def fit_ood_reference(features: pd.DataFrame) -> Dict[str, object]:
    """Compute robust training-distribution reference stats for OOD detection.

    Uses log10-transformed robust statistics (p01, p05, median, p95, p99, IQR)
    and a diagonal-scaled robust distance threshold calibrated at the 99th
    percentile of the training population.
    """
    clean, _ = sanitize_physical_dataframe(features, STANDARD_FEATURES)
    feature_stats: Dict[str, Dict[str, float]] = {}
    transformed_cols: List[np.ndarray] = []

    for col in STANDARD_FEATURES:
        if col not in clean.columns:
            continue
        raw_vals = clean[col].dropna().to_numpy(dtype=float)
        if len(raw_vals) == 0:
            continue

        use_log = col in LOG_SCALE_FEATURES
        t_vals = np.log10(np.clip(raw_vals, 1e-6, None)) if use_log else raw_vals
        med = float(np.median(t_vals))
        q25, q75 = float(np.percentile(t_vals, 25)), float(np.percentile(t_vals, 75))
        iqr = max(q75 - q25, float(np.std(t_vals)) * 0.5, 1e-4)

        feature_stats[col] = {
            "use_log": use_log,
            "raw_p01": float(np.percentile(raw_vals, 1)),
            "raw_p05": float(np.percentile(raw_vals, 5)),
            "raw_p50": float(np.percentile(raw_vals, 50)),
            "raw_p95": float(np.percentile(raw_vals, 95)),
            "raw_p99": float(np.percentile(raw_vals, 99)),
            "t_median": med,
            "t_iqr": iqr,
        }

        col_full = clean[col].to_numpy(dtype=float)
        t_full = np.where(
            np.isfinite(col_full) & (col_full > 0 if use_log else True),
            np.log10(np.clip(col_full, 1e-6, None)) if use_log else col_full,
            med,
        )
        z = (t_full - med) / (iqr / 1.349)  # scale IQR to match Gaussian sigma
        transformed_cols.append(z)

    if transformed_cols:
        z_mat = np.column_stack(transformed_cols)
        rms_dist = np.sqrt(np.mean(z_mat ** 2, axis=1))
        dist_p95 = float(np.percentile(rms_dist, 95))
        dist_p99 = float(np.percentile(rms_dist, 99))
    else:
        dist_p95, dist_p99 = 3.0, 4.5

    return {
        "features": feature_stats,
        "distance_p95": round(dist_p95, 4),
        "distance_p99": round(dist_p99, 4),
    }


def score_ood_rows_detailed(
    features: pd.DataFrame,
    ood_ref: Dict[str, object],
) -> Dict[str, Any]:
    """Compute per-row robust OOD distance (over observed valid features only) plus
    explicit missingness and physical-sanitization diagnostics.

    Prevents the all-NaN / all-corrupt blind spot where replacing missing values with
    the training median produced a misleading `distance = 0.0 (in_distribution)`.
    """
    feat_stats: Dict[str, Dict[str, float]] = ood_ref.get("features", {})  # type: ignore[assignment]
    n = len(features)
    if n == 0 or not feat_stats:
        return {
            "distances": np.zeros(n, dtype=float),
            "flags": [[] for _ in range(n)],
            "valid_counts": np.zeros(n, dtype=int),
            "missing_counts": np.zeros(n, dtype=int),
            "sanitized_counts": np.zeros(n, dtype=int),
            "total_features": len(feat_stats),
        }

    # Inspect raw finite presence BEFORE physical sanitization to distinguish natural NaN vs corrupt values
    raw_df = features.copy()
    clean, _ = sanitize_physical_dataframe(features, STANDARD_FEATURES)
    p99_ref = float(ood_ref.get("distance_p99", 4.5))
    empty_sentinel_dist = round(max(p99_ref * 2.0, 9.99), 2)

    z_sq_cols: List[np.ndarray] = []
    valid_cols: List[np.ndarray] = []
    sanitized_cols_per_row: List[List[str]] = [[] for _ in range(n)]
    out_flags: List[List[str]] = [[] for _ in range(n)]
    active_features = [col for col in feat_stats.keys() if col in clean.columns]

    for col in active_features:
        st = feat_stats[col]
        vals = clean[col].to_numpy(dtype=float)
        use_log = bool(st["use_log"])
        med = float(st["t_median"])
        sigma = max(float(st["t_iqr"]) / 1.349, 1e-4)
        p01, p99 = float(st["raw_p01"]), float(st["raw_p99"])

        valid = np.isfinite(vals) & ((vals > 0) if use_log else True)
        # Value was non-null in raw input (finite non-physical or +/-inf) yet became invalid after sanitization
        raw_present = raw_df[col].notna().to_numpy(dtype=bool) if col in raw_df.columns else np.zeros(n, dtype=bool)
        was_sanitized = raw_present & (~valid)
        for idx in np.flatnonzero(was_sanitized):
            sanitized_cols_per_row[int(idx)].append(col)

        t_vals = np.where(valid, np.log10(np.clip(vals, 1e-6, None)) if use_log else vals, med)
        z = np.where(valid, (t_vals - med) / sigma, 0.0)
        z_sq_cols.append(z ** 2)
        valid_cols.append(valid.astype(int))

        # Record extreme feature-level flags (beyond 99% envelope AND |z| > 3.5)
        low_out = valid & (vals < p01) & (z < -3.5)
        high_out = valid & (vals > p99) & (z > 3.5)
        for idx in np.flatnonzero(low_out):
            out_flags[int(idx)].append(f"{col} sangat rendah ({vals[idx]:.3g} < p01={p01:.3g})")
        for idx in np.flatnonzero(high_out):
            out_flags[int(idx)].append(f"{col} sangat tinggi ({vals[idx]:.3g} > p99={p99:.3g})")

    total_feats = len(active_features)
    if total_feats == 0:
        return {
            "distances": np.full(n, empty_sentinel_dist, dtype=float),
            "flags": [["Tidak ada fitur referensi yang tersedia"] for _ in range(n)],
            "valid_counts": np.zeros(n, dtype=int),
            "missing_counts": np.zeros(n, dtype=int),
            "sanitized_counts": np.zeros(n, dtype=int),
            "total_features": 0,
        }

    z_sq_sum = np.sum(np.column_stack(z_sq_cols), axis=1)
    valid_counts = np.sum(np.column_stack(valid_cols), axis=1).astype(int)
    missing_counts = (total_feats - valid_counts).astype(int)
    sanitized_counts = np.asarray([len(c) for c in sanitized_cols_per_row], dtype=int)

    # RMS z-distance computed strictly over observed valid features; never 0.0 when all features are missing/corrupt
    rms_dist = np.where(
        valid_counts > 0,
        np.sqrt(z_sq_sum / np.maximum(valid_counts, 1)),
        empty_sentinel_dist,
    )

    for idx in range(n):
        sc = int(sanitized_counts[idx])
        mc = int(missing_counts[idx])
        vc = int(valid_counts[idx])
        if sc > 0:
            bad_preview = ", ".join(sanitized_cols_per_row[idx][:4])
            if sc > 4:
                bad_preview += f", +{sc - 4} lainnya"
            out_flags[idx].append(
                f"{sc} fitur bernilai non-fisik disanitasi ke NaN ({bad_preview})"
            )
        if vc == 0:
            out_flags[idx].append(
                f"Seluruh {total_feats} fitur hilang atau non-fisik — tidak ada sinyal observasi valid"
            )
        elif mc >= 4:
            out_flags[idx].append(
                f"{mc}/{total_feats} fitur tidak teramati (diimputasi median — reliabilitas prediksi terbatas)"
            )

    return {
        "distances": rms_dist,
        "flags": out_flags,
        "valid_counts": valid_counts,
        "missing_counts": missing_counts,
        "sanitized_counts": sanitized_counts,
        "total_features": total_feats,
    }


def score_ood_rows(
    features: pd.DataFrame,
    ood_ref: Dict[str, object],
) -> Tuple[np.ndarray, List[List[str]]]:
    """Compute per-row robust OOD distance and list of out-of-range / missingness flags."""
    res = score_ood_rows_detailed(features, ood_ref)
    return res["distances"], res["flags"]


def load_combined_dataset(
    path: Path = DATA_PATH,
    drop_identifier_columns: Iterable[str] | None = None,
    mission: Optional[str] = None,
    vetted_only: bool = True,
) -> Dataset:
    """Load the harmonized exoplanet dataset and return features, target, metadata, and groups.

    Parameters
    ----------
    path : Path
        Path to `combined_exoplanets.csv`.
    drop_identifier_columns : Iterable[str] | None
        Optional metadata columns to omit from `Dataset.metadata`.
    mission : str | None
        Optional mission filter (`"kepler"`, `"k2"`, `"tess"`, or `None`/`"all"`).
    vetted_only : bool
        When `True` (default for scientific supervised training & evaluation),
        retains strictly vetted dispositions (`CONFIRMED` -> 1, `FALSE_POSITIVE` -> 0)
        and excludes unvetted `CANDIDATE` rows so real planets in `CANDIDATE`
        do not contaminate class 0. When `False` (used for catalog inference,
        ranking, and search), returns all 19,073 rows including `CANDIDATE`.
    """
    df = pd.read_csv(path, na_values=["", " "], low_memory=False)
    df.columns = df.columns.astype(str)

    label_column = "disposition"
    if label_column not in df.columns:
        raise KeyError(f"Column '{label_column}' is required in the combined dataset")

    df = df.dropna(subset=[label_column]).copy()

    if mission and mission.lower() not in {"all", "combined", "unified"}:
        mission_upper = mission.strip().upper()
        if "mission" in df.columns:
            df = df.loc[df["mission"].astype(str).str.upper() == mission_upper].copy()

    label_series = df[label_column].astype(str).str.strip().str.upper()
    if vetted_only:
        allowed_labels = {"CONFIRMED", "FALSE_POSITIVE"}
    else:
        allowed_labels = {"CONFIRMED", "FALSE_POSITIVE", "CANDIDATE"}

    mask_allowed = label_series.isin(allowed_labels)
    df = df.loc[mask_allowed].copy()
    target = (label_series.loc[mask_allowed] == "CONFIRMED").astype(int)

    drop_set = set(drop_identifier_columns or ())
    metadata_cols = [
        col for col in IDENTIFIER_COLUMNS
        if col in df.columns and col not in drop_set
    ]
    metadata = df[metadata_cols].copy() if metadata_cols else None

    available_features = [col for col in STANDARD_FEATURES if col in df.columns]
    if not available_features:
        raise KeyError(f"No standard features found in dataset. Expected: {STANDARD_FEATURES}")

    features = df[available_features].apply(pd.to_numeric, errors="coerce")

    if "star_group_id" in df.columns:
        groups = df["star_group_id"].astype(str).copy()
    elif "stellar_id" in df.columns and "mission" in df.columns:
        groups = (df["mission"].astype(str) + ":" + df["stellar_id"].astype(str)).copy()
    else:
        groups = pd.Series(df.index.astype(str), index=df.index)

    if metadata is not None:
        metadata = metadata.reindex(features.index)
    target = target.reindex(features.index)
    groups = groups.reindex(features.index)

    return Dataset(features=features, target=target, metadata=metadata, groups=groups)


def load_all_missions_dataset(
    path: Path = DATA_PATH,
    vetted_only: bool = False,
) -> Dataset:
    """Load the full unified 3-mission catalog (Kepler + K2 + TESS)."""
    return load_combined_dataset(path=path, mission=None, vetted_only=vetted_only)


def load_tess_dataset(
    path: Path = DATA_PATH,
    drop_identifier_columns: Iterable[str] | None = None,
    vetted_only: bool = False,
) -> Dataset:
    """Load TESS (TOI) records from the harmonized catalog."""
    return load_combined_dataset(
        path=path,
        drop_identifier_columns=drop_identifier_columns,
        mission="TESS",
        vetted_only=vetted_only,
    )


def load_kepler_dataset(
    path: Path = DATA_PATH,
    drop_identifier_columns: Iterable[str] | None = None,
    vetted_only: bool = False,
) -> Dataset:
    """Load Kepler (KOI) records from the harmonized catalog."""
    return load_combined_dataset(
        path=path,
        drop_identifier_columns=drop_identifier_columns,
        mission="KEPLER",
        vetted_only=vetted_only,
    )


def load_k2_dataset(
    path: Path = DATA_PATH,
    drop_identifier_columns: Iterable[str] | None = None,
    vetted_only: bool = False,
) -> Dataset:
    """Load K2 records from the harmonized catalog."""
    return load_combined_dataset(
        path=path,
        drop_identifier_columns=drop_identifier_columns,
        mission="K2",
        vetted_only=vetted_only,
    )


def ensure_output_directories() -> None:
    """Create directories for models and reports if they do not already exist."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    CONFUSION_MATRICES_DIR.mkdir(parents=True, exist_ok=True)
    FEATURE_IMPORTANCE_DIR.mkdir(parents=True, exist_ok=True)
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)


__all__ = [
    "PROJECT_ROOT",
    "DATA_DIR",
    "RAW_DATA_DIR",
    "PROCESSED_DATA_DIR",
    "DATA_PATH",
    "PROVENANCE_PATH",
    "TESS_DATA_PATH",
    "KEPLER_DATA_PATH",
    "K2_DATA_PATH",
    "REPORTS_DIR",
    "METRICS_DIR",
    "CONFUSION_MATRICES_DIR",
    "FEATURE_IMPORTANCE_DIR",
    "EVALUATION_DIR",
    "MODELS_DIR",
    "MODEL_REGISTRY_PATH",
    "IDENTIFIER_COLUMNS",
    "STANDARD_FEATURES",
    "PHYSICS_DERIVED_FEATURES",
    "PHYSICAL_VALIDITY_BOUNDS",
    "FEATURE_COLUMN_ALIASES",
    "METADATA_COLUMN_ALIASES",
    "TOP_FEATURES",
    "Dataset",
    "DataFrameSimpleImputer",
    "TransitPhysicsTransformer",
    "compute_physics_features",
    "sanitize_physical_dataframe",
    "evaluate_physical_plausibility",
    "fit_ood_reference",
    "score_ood_rows",
    "load_combined_dataset",
    "load_all_missions_dataset",
    "load_tess_dataset",
    "load_kepler_dataset",
    "load_k2_dataset",
    "ensure_output_directories",
]
