"""Reusable backend logic for Exoplantropy-v2 ML inference, simulation, and retraining.

Centralizes:
  - Structured model registry (`models/registry.json`) and mtime-aware pipeline caching.
  - Mission-filtered dataset loading (`all`, `kepler`, `k2`, `tess`).
  - Zero-skew vectorized inference (preserves NaNs for embedded pipeline imputers).
  - Consensus Ensemble scoring, OOD detection, and operating-mode thresholds.
  - Cached catalog predictions for instant `/search` and bundled `/batch` workflows.
  - Physically grounded limb-darkened transit light-curve synthesis.
  - Leak-free custom retraining with proper `extra_training_file` integration.
"""
from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
from collections import OrderedDict
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from joblib import dump, load
from scipy.spatial import cKDTree
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from scripts.common import (
    CONFUSION_MATRICES_DIR,
    DATA_PATH,
    EVALUATION_DIR,
    FEATURE_IMPORTANCE_DIR,
    METRICS_DIR,
    MODEL_REGISTRY_PATH,
    MODELS_DIR,
    PROVENANCE_PATH,
    REPORTS_DIR,
    STANDARD_FEATURES,
    DataFrameSimpleImputer,
    Dataset,
    TransitPhysicsTransformer,
    ensure_output_directories,
    evaluate_physical_plausibility,
    load_all_missions_dataset,
    load_combined_dataset,
    load_k2_dataset,
    load_kepler_dataset,
    load_tess_dataset,
    score_ood_rows,
    score_ood_rows_detailed,
)
from scripts.physics import compute_physical_transit_curve
from scripts.training_core import (
    ENSEMBLE_MEMBER_SLUGS,
    MODEL_CMAPS,
    MODEL_DISPLAY_NAMES,
    compute_binary_metrics,
    compute_operating_thresholds,
    extract_feature_importance,
    grouped_holdout_split,
    save_confusion_matrix_plot,
)
from services.catalog_service import (
    build_feature_percentiles,
    clear_search_index_cache,
    map_uploaded_csv_columns,
    normalize_identifier_token,
    read_and_validate_uploaded_csv,
    search_catalog_indices,
)
from services.explain_service import (
    clear_explainer_cache,
    explain_single_prediction,
    summarize_model_consensus,
)
from services.security_utils import (
    BoundedDownloadCache,
    parse_safe_float,
    sanitize_dataframe_for_csv_export,
)

logger = logging.getLogger(__name__)

UPLOAD_OPTION_LABEL = "Upload CSV (standard or raw NASA schema)"

MODEL_FILES_MAP: Dict[str, str] = {
    "CatBoost": "catboost.joblib",
    "XGBoost": "xgboost.joblib",
    "LightGBM": "lightgbm.joblib",
    "Gradient Boosting": "gradient_boosting.joblib",
    "Random Forest": "random_forest.joblib",
    "MLP": "mlp.joblib",
    "Logistic Regression": "logistic_regression.joblib",
}

DEFAULT_MODEL_NAMES: Tuple[str, ...] = (
    "CatBoost",
    "XGBoost",
    "LightGBM",
    "Gradient Boosting",
    "Random Forest",
    "MLP",
    "Logistic Regression",
)

CONSENSUS_MEMBERS: Tuple[str, ...] = tuple(MODEL_DISPLAY_NAMES[s] for s in ENSEMBLE_MEMBER_SLUGS)

DEFAULT_IDENTIFIER_PRIORITY: List[str] = [
    "unified_id",
    "alt_names",
    "stellar_id",
    "mission",
    "disposition",
    "cross_mission_ids",
    "sample_index",
]

DATASET_CONFIG: Dict[str, Dict[str, object]] = {
    "all": {
        "label": "All Missions Unified (Kepler + K2 + TESS)",
        "loader": lambda: load_all_missions_dataset(vetted_only=False),
        "model_files": MODEL_FILES_MAP,
        "default_models": DEFAULT_MODEL_NAMES,
        "identifier_priority": DEFAULT_IDENTIFIER_PRIORITY,
    },
    "kepler": {
        "label": "Kepler KOI Catalogue",
        "loader": lambda: load_kepler_dataset(vetted_only=False),
        "model_files": MODEL_FILES_MAP,
        "default_models": DEFAULT_MODEL_NAMES,
        "identifier_priority": DEFAULT_IDENTIFIER_PRIORITY,
    },
    "tess": {
        "label": "TESS TOI Catalogue",
        "loader": lambda: load_tess_dataset(vetted_only=False),
        "model_files": MODEL_FILES_MAP,
        "default_models": DEFAULT_MODEL_NAMES,
        "identifier_priority": DEFAULT_IDENTIFIER_PRIORITY,
    },
    "k2": {
        "label": "K2 Planet Candidate Catalogue",
        "loader": lambda: load_k2_dataset(vetted_only=False),
        "model_files": MODEL_FILES_MAP,
        "default_models": DEFAULT_MODEL_NAMES,
        "identifier_priority": DEFAULT_IDENTIFIER_PRIORITY,
    },
}

DATASET_LABEL_TO_KEY = {cfg["label"]: key for key, cfg in DATASET_CONFIG.items()}
DATASET_LABELS = [cfg["label"] for cfg in DATASET_CONFIG.values()]

STANDARD_FEATURE_ORDER = STANDARD_FEATURES

FEATURE_DISPLAY_ORDER: Dict[str, Tuple[str, ...]] = {
    key: STANDARD_FEATURE_ORDER for key in DATASET_CONFIG
}

STANDARD_FEATURE_DESCRIPTIONS: Dict[str, str] = {
    "orbital_period_days": "Orbital period (days) — time for one full orbit around the host star",
    "transit_duration_hr": "Transit duration (hours) — total time the planet crosses the stellar disk",
    "transit_depth_ppm": "Transit depth (ppm) — fractional stellar brightness drop (1% = 10,000 ppm)",
    "planet_radius_rearth": "Planet radius (R⊕) — estimated planetary radius in Earth radii",
    "equilibrium_temp_k": "Equilibrium temperature (K) — radiative blackbody temperature of the planet",
    "insolation_flux_earth": "Insolation flux (S⊕) — stellar irradiance received relative to Earth",
    "stellar_teff_k": "Stellar effective temperature (K) — surface temperature of the host star",
    "stellar_radius_rsun": "Stellar radius (R☉) — radius of the host star in Solar radii",
    "stellar_logg_cgs": "Stellar surface gravity (log g, cgs) — distinguishes dwarfs (~4.4) from giants (<3.5)",
    "magnitude": "Photometric magnitude (mag) — apparent brightness (smaller = brighter star)",
}

FEATURE_DESCRIPTIONS: Dict[str, Dict[str, str]] = {
    key: STANDARD_FEATURE_DESCRIPTIONS for key in DATASET_CONFIG
}

# Authentic NASA Archive educational & scientific presets (Kepler, TESS, K2 + False Positive)
EXOPLANET_PRESETS: List[Dict[str, Any]] = [
    {
        "id": "kepler_22b",
        "name": "Kepler-22 b (Habitable-Zone Super-Earth)",
        "tag": "Confirmed (Kepler)",
        "description": "Data asli KOI K00087.01 — Super-Earth di zona layak huni bintang tipe-G (periode 289,9 hari).",
        "values": {
            "orbital_period_days": 289.864067,
            "transit_duration_hr": 7.565,
            "transit_depth_ppm": 529.1,
            "planet_radius_rearth": 2.34,
            "equilibrium_temp_k": 257.0,
            "insolation_flux_earth": 1.03,
            "stellar_teff_k": 5516.0,
            "stellar_radius_rsun": 0.886,
            "stellar_logg_cgs": 4.446,
            "magnitude": 11.664,
        },
    },
    {
        "id": "toi_700d",
        "name": "TOI-700 d (Earth-Size M-Dwarf Planet)",
        "tag": "Confirmed (TESS)",
        "description": "Data asli TOI 700.02 — Planet seukuran Bumi di zona layak huni bintang katai merah terang.",
        "values": {
            "orbital_period_days": 37.4236838,
            "transit_duration_hr": 3.3650101,
            "transit_depth_ppm": 737.5519387,
            "planet_radius_rearth": 1.3296571,
            "equilibrium_temp_k": 247.1816698,
            "insolation_flux_earth": 0.8822386,
            "stellar_teff_k": 3482.0,
            "stellar_radius_rsun": 0.419457,
            "stellar_logg_cgs": 4.438,
            "magnitude": 10.9102,
        },
    },
    {
        "id": "k2_18b",
        "name": "K2-18 b (Habitable-Zone Sub-Neptune)",
        "tag": "Confirmed (K2)",
        "description": "Data asli K2-18 b (terharmonisasi ke ppm) — kandidat dunia Hycean terkenal yang diamati JWST.",
        "values": {
            "orbital_period_days": 32.939623,
            "transit_duration_hr": 2.3059589,
            "transit_depth_ppm": 3192.1429,
            "planet_radius_rearth": 2.37,
            "equilibrium_temp_k": 284.0,
            "insolation_flux_earth": 1.48,
            "stellar_teff_k": 3457.0,
            "stellar_radius_rsun": 0.411,
            "stellar_logg_cgs": 4.6,
            "magnitude": 12.473,
        },
    },
    {
        "id": "eclipsing_binary_fp",
        "name": "Grazing Eclipsing Binary (False Positive)",
        "tag": "False Positive",
        "description": "Sinyal gerhana bintang biner dengan radius semu >40 R⊕, kedalaman ekstrem, dan durasi tak wajar.",
        "values": {
            "orbital_period_days": 1.85,
            "transit_duration_hr": 5.80,
            "transit_depth_ppm": 145000.0,
            "planet_radius_rearth": 48.5,
            "equilibrium_temp_k": 2150.0,
            "insolation_flux_earth": 5100.0,
            "stellar_teff_k": 6120.0,
            "stellar_radius_rsun": 1.25,
            "stellar_logg_cgs": 4.21,
            "magnitude": 14.3,
        },
    },
]

OPERATING_MODE_INFO: Dict[str, Dict[str, str]] = {
    "balanced": {
        "label": "Balanced Vetting (F1-Optimal)",
        "short": "Balanced",
        "help": "Keseimbangan optimal antara presisi dan recall untuk penyaringan umum kandidat.",
    },
    "followup": {
        "label": "Follow-up Triage (Precision >= 90%)",
        "short": "High Precision",
        "help": "Prioritas tinggi untuk jadwal observasi teleskop terbatas — meminimalkan false positive.",
    },
    "discovery": {
        "label": "Discovery Screening (Recall >= 92%)",
        "short": "High Recall",
        "help": "Jaring lebar untuk tidak melewatkan kandidat eksoplanet baru yang potensial.",
    },
    "standard": {
        "label": "Standard Threshold (0.50)",
        "short": "0.50 Default",
        "help": "Ambang batas probabilitas terkalibrasi standar 50%.",
    },
}

TRAINING_LABEL_CONFIG: Dict[str, Dict[str, object]] = {
    key: {
        "label_column": "disposition",
        "positive_labels": {"CONFIRMED"},
        "allowed_labels": {"CONFIRMED", "FALSE_POSITIVE"},
    }
    for key in DATASET_CONFIG
}

DEFAULT_TOP_K = 15

# Thread-safe runtime caches invalidated automatically when model files change on disk
_CACHE_LOCK = threading.RLock()
_MODEL_OBJECT_CACHE: Dict[str, Tuple[float, Any]] = {}
_CATALOG_PRED_CACHE: "OrderedDict[Tuple[str, str, float], pd.DataFrame]" = OrderedDict()
_MAX_CATALOG_PRED_CACHE_ENTRIES = 32


class MissingModelArtifact(Exception):
    """Raised when a requested model artefact is unavailable."""


def metrics_filename_for_model(model_filename: str) -> str:
    return f"{Path(model_filename).stem}.json"


def clear_runtime_caches() -> None:
    """Clear all in-memory model, dataset, prediction, SHAP, and search caches."""
    with _CACHE_LOCK:
        _MODEL_OBJECT_CACHE.clear()
        _CATALOG_PRED_CACHE.clear()
    _load_dataset_bundle_cached.cache_clear()
    clear_explainer_cache()
    clear_search_index_cache()


def load_model_registry() -> Dict[str, Any]:
    """Load `models/registry.json` containing thresholds, metrics, and OOD stats."""
    if not MODEL_REGISTRY_PATH.exists():
        return {}
    try:
        return json.loads(MODEL_REGISTRY_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Failed to read model registry: %s", exc)
        return {}


def load_data_provenance() -> Dict[str, Any]:
    """Load `data/processed/data_provenance.json` for transparency and UI display."""
    if not PROVENANCE_PATH.exists():
        return {}
    try:
        return json.loads(PROVENANCE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def load_benchmark_summary() -> Dict[str, Any]:
    """Load `reports/evaluation/benchmark_summary.json` for the Model Card / Project page."""
    path = EVALUATION_DIR / "benchmark_summary.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def get_threshold_for_mode(operating_mode: str = "balanced", model_name: Optional[str] = None) -> float:
    """Look up calibrated decision threshold for the requested operating mode."""
    mode = (operating_mode or "balanced").lower()
    if mode == "standard":
        return 0.5
    registry = load_model_registry()
    if model_name and model_name in registry.get("models", {}):
        thresholds = registry["models"][model_name].get("operating_thresholds", {})
        if mode in thresholds:
            return float(thresholds[mode]["threshold"])
    ens_thresholds = registry.get("ensemble", {}).get("operating_thresholds", {})
    if mode in ens_thresholds:
        return float(ens_thresholds[mode]["threshold"])
    return 0.5


@lru_cache(maxsize=8)
def _load_dataset_bundle_cached(dataset_key: str) -> Dataset:
    if dataset_key not in DATASET_CONFIG:
        dataset_key = "all"
    loader = DATASET_CONFIG[dataset_key]["loader"]  # type: ignore[index]
    dataset = loader()
    if not isinstance(dataset, Dataset):
        raise TypeError("Dataset loader must return a scripts.common.Dataset instance")
    return dataset


def load_dataset_bundle(dataset_key: str = "all") -> Dataset:
    """Return a copy of the dataset bundle for the requested catalogue."""
    cached = _load_dataset_bundle_cached(dataset_key)
    metadata_copy = None if cached.metadata is None else cached.metadata.copy()
    groups_copy = None if cached.groups is None else cached.groups.copy()
    return Dataset(
        features=cached.features.copy(),
        target=cached.target.copy(),
        metadata=metadata_copy,
        groups=groups_copy,
    )


def load_dataset_features(dataset_key: str = "all") -> pd.DataFrame:
    return load_dataset_bundle(dataset_key).features


def load_dataset_metadata(dataset_key: str = "all") -> pd.DataFrame:
    bundle = load_dataset_bundle(dataset_key)
    if bundle.metadata is None:
        return pd.DataFrame(index=bundle.features.index)
    return bundle.metadata


def available_models(dataset_key: str = "all") -> Sequence[str]:
    cfg = DATASET_CONFIG.get(dataset_key, DATASET_CONFIG["all"])
    return tuple(cfg["model_files"].keys())  # type: ignore[index]


def default_models(dataset_key: str = "all") -> Sequence[str]:
    cfg = DATASET_CONFIG.get(dataset_key, DATASET_CONFIG["all"])
    return cfg["default_models"]  # type: ignore[index]


def _load_pipeline_cached(model_path: Path) -> Any:
    key = str(model_path.resolve())
    mtime = model_path.stat().st_mtime
    with _CACHE_LOCK:
        cached = _MODEL_OBJECT_CACHE.get(key)
        if cached is not None and cached[0] == mtime:
            return cached[1]
    obj = load(model_path)
    with _CACHE_LOCK:
        _MODEL_OBJECT_CACHE[key] = (mtime, obj)
    return obj


def load_models(
    dataset_key: str,
    model_names: Iterable[str],
) -> Tuple[Dict[str, object], List[Tuple[str, Path]]]:
    """Load trained model pipelines (cached in memory, invalidated on file change)."""
    cfg = DATASET_CONFIG.get(dataset_key, DATASET_CONFIG["all"])
    model_files: Dict[str, str] = cfg["model_files"]  # type: ignore[index]
    models: Dict[str, object] = {}
    missing: List[Tuple[str, Path]] = []

    for name in model_names:
        filename = model_files.get(name)
        if not filename:
            continue
        path = MODELS_DIR / filename
        if not path.exists():
            missing.append((name, path))
            continue
        try:
            models[name] = _load_pipeline_cached(path)
        except Exception as exc:
            logger.error("Failed to load model '%s' from %s: %s", name, path, exc)
            missing.append((name, path))

    return models, missing


def load_metrics_for_models(
    dataset_key: str,
    model_names: Iterable[str],
) -> Tuple[Dict[str, Dict[str, object]], List[Tuple[str, Path]]]:
    """Load evaluation metrics JSON files for each selected model."""
    cfg = DATASET_CONFIG.get(dataset_key, DATASET_CONFIG["all"])
    model_files: Dict[str, str] = cfg["model_files"]  # type: ignore[index]
    metrics: Dict[str, Dict[str, object]] = {}
    missing: List[Tuple[str, Path]] = []

    for name in model_names:
        filename = model_files.get(name)
        if not filename:
            continue
        metrics_path = METRICS_DIR / metrics_filename_for_model(filename)
        if not metrics_path.exists():
            missing.append((name, metrics_path))
            continue
        try:
            with metrics_path.open("r", encoding="utf-8") as fp:
                metrics[name] = json.load(fp)
        except json.JSONDecodeError:
            missing.append((name, metrics_path))

    return metrics, missing


def preprocess_uploaded_file_detailed(
    uploaded_file,
    dataset_key: str = "all",
    depth_unit_mode: str = "auto",
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], Dict[str, Any]]:
    """Validate and harmonize an uploaded CSV, returning features, metadata, and mapping report."""
    return read_and_validate_uploaded_csv(uploaded_file, depth_unit_mode=depth_unit_mode)


def evaluate_ood_for_features(features: pd.DataFrame) -> Dict[str, Any]:
    """Score OOD distance, missingness/sanitization integrity, and status using `models/registry.json`."""
    registry = load_model_registry()
    ood_ref = registry.get("ood_reference")
    n = len(features)
    if not ood_ref:
        return {
            "distances": np.zeros(n, dtype=float),
            "statuses": ["in_distribution"] * n,
            "flags": [[] for _ in range(n)],
            "valid_counts": np.full(n, len(STANDARD_FEATURES), dtype=int),
            "missing_counts": np.zeros(n, dtype=int),
            "sanitized_counts": np.zeros(n, dtype=int),
            "p95_threshold": 3.0,
            "p99_threshold": 4.5,
        }

    detailed = score_ood_rows_detailed(features, ood_ref)
    distances = detailed["distances"]
    flags = detailed["flags"]
    valid_counts = detailed["valid_counts"]
    missing_counts = detailed["missing_counts"]
    sanitized_counts = detailed["sanitized_counts"]
    p95 = float(ood_ref.get("distance_p95", 3.0))
    p99 = float(ood_ref.get("distance_p99", 4.5))

    statuses: List[str] = []
    for dist, row_flags, vc, mc, sc in zip(distances, flags, valid_counts, missing_counts, sanitized_counts):
        if int(vc) == 0 or int(sc) >= 2 or int(mc) >= 6 or dist > p99 or len(row_flags) >= 2:
            statuses.append("ood")
        elif int(sc) >= 1 or int(mc) >= 4 or dist > p95 or len(row_flags) == 1:
            statuses.append("borderline")
        else:
            statuses.append("in_distribution")

    return {
        "distances": distances,
        "statuses": statuses,
        "flags": flags,
        "valid_counts": valid_counts,
        "missing_counts": missing_counts,
        "sanitized_counts": sanitized_counts,
        "p95_threshold": p95,
        "p99_threshold": p99,
    }


def _align_features_for_pipeline(features: pd.DataFrame, pipeline: Any) -> pd.DataFrame:
    """Align input DataFrame columns while PRESERVING NaNs (zero train-serve skew!)."""
    aligned = features.copy()
    expected_features = None
    if hasattr(pipeline, "feature_names_in_"):
        expected_features = list(pipeline.feature_names_in_)
    elif hasattr(pipeline, "steps"):
        for _, step_obj in pipeline.steps:
            if hasattr(step_obj, "feature_names_in_"):
                expected_features = list(step_obj.feature_names_in_)
                break

    if expected_features is None:
        expected_features = list(STANDARD_FEATURES)

    for col in expected_features:
        if col not in aligned.columns:
            aligned[col] = np.nan

    aligned = aligned[expected_features].apply(pd.to_numeric, errors="coerce")
    return aligned


def run_predictions(
    models: Dict[str, object],
    features: pd.DataFrame,
    metadata: Optional[pd.DataFrame] = None,
    threshold: Optional[float] = None,
    operating_mode: str = "balanced",
) -> Dict[str, pd.DataFrame]:
    """Run zero-skew vectorized predictions for each model and return enriched DataFrames."""
    results: Dict[str, pd.DataFrame] = {}
    if metadata is not None:
        meta_aligned = metadata.reindex(features.index).copy()
    else:
        meta_aligned = pd.DataFrame(index=features.index)

    if meta_aligned.shape[1] == 0:
        meta_aligned["sample_index"] = np.arange(1, len(meta_aligned) + 1)

    for name, pipeline in models.items():
        pred_features = _align_features_for_pipeline(features, pipeline)
        eff_thresh = float(threshold) if threshold is not None else get_threshold_for_mode(operating_mode, name)

        try:
            proba = pipeline.predict_proba(pred_features)
            proba_vals = proba[:, -1] if proba.ndim > 1 else np.asarray(proba, dtype=float)
        except Exception as exc:
            raise RuntimeError(f"Model '{name}' gagal menghasilkan probabilitas prediksi: {exc}") from exc

        preds = (proba_vals >= eff_thresh).astype(int)
        df = pd.DataFrame(
            {
                "planet_candidate_probability": np.asarray(proba_vals, dtype=float),
                "predicted_label_numeric": preds,
                "decision_threshold": eff_thresh,
            },
            index=features.index,
        )
        enriched = meta_aligned.join(df, how="inner")
        enriched["prediction_label"] = np.where(
            enriched["predicted_label_numeric"] == 1,
            "confirmed",
            "false positive",
        )
        results[name] = enriched

    return results


def build_consensus_batch_table(
    predictions: Dict[str, pd.DataFrame],
    features: pd.DataFrame,
    metadata: Optional[pd.DataFrame] = None,
    operating_mode: str = "balanced",
) -> pd.DataFrame:
    """Combine multi-model predictions into a unified consensus + uncertainty + OOD table."""
    if not predictions:
        return pd.DataFrame()

    first_df = next(iter(predictions.values()))
    base_cols = [c for c in DEFAULT_IDENTIFIER_PRIORITY if c in first_df.columns]
    combined = first_df[base_cols].copy()

    prob_cols: Dict[str, np.ndarray] = {}
    vote_cols: List[np.ndarray] = []
    for model_name, df in predictions.items():
        probs = df["planet_candidate_probability"].to_numpy(dtype=float)
        prob_cols[model_name] = probs
        col_slug = "prob_" + model_name.lower().replace(" ", "_")
        combined[col_slug] = np.round(probs, 4)
        if "predicted_label_numeric" in df.columns:
            vote_cols.append(df["predicted_label_numeric"].to_numpy(dtype=int))
        else:
            m_thresh = get_threshold_for_mode(operating_mode, model_name)
            vote_cols.append((probs >= m_thresh).astype(int))

    # Prefer validated 3-GBDT consensus members if available
    gbdt_arrays = [prob_cols[m] for m in CONSENSUS_MEMBERS if m in prob_cols]
    all_arrays = list(prob_cols.values())
    all_mat = np.column_stack(all_arrays)

    consensus_prob = np.mean(np.column_stack(gbdt_arrays), axis=1) if gbdt_arrays else np.mean(all_mat, axis=1)
    spread = np.std(all_mat, axis=1) if all_mat.shape[1] > 1 else np.zeros(len(combined), dtype=float)
    threshold = get_threshold_for_mode(operating_mode)
    # Single source of truth: sum each model's own calibrated verdict rather than comparing all models to ens_threshold!
    votes_confirmed = np.sum(np.column_stack(vote_cols), axis=1)

    ood = evaluate_ood_for_features(features.reindex(combined.index))

    combined["consensus_probability"] = np.round(consensus_prob, 4)
    combined["consensus_label"] = np.where(consensus_prob >= threshold, "confirmed", "false positive")
    combined["model_spread_std"] = np.round(spread, 4)
    combined["agreement"] = np.where(spread <= 0.06, "high", np.where(spread <= 0.14, "medium", "low"))
    combined["votes_confirmed"] = votes_confirmed.astype(int)
    combined["total_models"] = int(len(prob_cols))
    combined["ood_status"] = ood["statuses"]
    combined["ood_distance"] = np.round(ood["distances"], 2)
    combined["ood_flags"] = ["; ".join(fl) if fl else "" for fl in ood["flags"]]
    return combined


def get_cached_catalog_predictions(
    dataset_key: str,
    model_names: Sequence[str],
    operating_mode: str = "balanced",
) -> Tuple[Dict[str, pd.DataFrame], List[Tuple[str, Path]]]:
    """Return cached full-catalog predictions for fast `/search` and bundled `/batch`."""
    bundle = load_dataset_bundle(dataset_key)
    cfg = DATASET_CONFIG.get(dataset_key, DATASET_CONFIG["all"])
    model_files: Dict[str, str] = cfg["model_files"]  # type: ignore[index]

    results: Dict[str, pd.DataFrame] = {}
    missing: List[Tuple[str, Path]] = []
    to_compute: List[str] = []

    for name in model_names:
        filename = model_files.get(name)
        if not filename:
            continue
        path = MODELS_DIR / filename
        if not path.exists():
            missing.append((name, path))
            continue
        mtime = path.stat().st_mtime
        cache_key = (dataset_key, name, mtime)
        with _CACHE_LOCK:
            cached_df = _CATALOG_PRED_CACHE.get(cache_key)
            if cached_df is not None:
                _CATALOG_PRED_CACHE.move_to_end(cache_key)
        if cached_df is not None:
            # Apply current operating threshold on cached probabilities cleanly
            eff_th = get_threshold_for_mode(operating_mode, name)
            df_copy = cached_df.copy()
            df_copy["decision_threshold"] = eff_th
            df_copy["predicted_label_numeric"] = (df_copy["planet_candidate_probability"] >= eff_th).astype(int)
            df_copy["prediction_label"] = np.where(df_copy["predicted_label_numeric"] == 1, "confirmed", "false positive")
            results[name] = df_copy
        else:
            to_compute.append(name)

    if to_compute:
        loaded_models, load_missing = load_models(dataset_key, to_compute)
        missing.extend(load_missing)
        if loaded_models:
            computed = run_predictions(loaded_models, bundle.features, bundle.metadata, operating_mode=operating_mode)
            with _CACHE_LOCK:
                for name, df in computed.items():
                    path = MODELS_DIR / model_files[name]
                    new_key = (dataset_key, name, path.stat().st_mtime)
                    # Evict any superseded mtime entries for the same (dataset_key, model_name)
                    stale_keys = [
                        k for k in list(_CATALOG_PRED_CACHE.keys())
                        if k[0] == dataset_key and k[1] == name and k != new_key
                    ]
                    for sk in stale_keys:
                        _CATALOG_PRED_CACHE.pop(sk, None)
                    _CATALOG_PRED_CACHE[new_key] = df.copy()
                    _CATALOG_PRED_CACHE.move_to_end(new_key)
                    while len(_CATALOG_PRED_CACHE) > _MAX_CATALOG_PRED_CACHE_ENTRIES:
                        _CATALOG_PRED_CACHE.popitem(last=False)
                    results[name] = df

    return results, missing


def generate_transit_simulation(
    dataset_key: str,
    feature_values: Mapping[str, object],
    stats: Optional[pd.DataFrame] = None,
) -> Dict[str, object]:
    """Synthesize a physically accurate limb-darkened transit curve and orbital geometry."""
    return compute_physical_transit_curve(feature_values, stats=stats)


def _derive_extra_star_groups(
    extra_meta: Optional[pd.DataFrame],
    base_metadata: Optional[pd.DataFrame],
    base_groups: pd.Series,
    n_extra: int,
) -> pd.Series:
    """Assign leak-free host-star groups to uploaded extra training rows.

    Matches against the NASA catalog by:
      1. Explicit `star_group_id`,
      2. Normalized `stellar_id`,
      3. 3D unit-sphere angular cross-match (`< 10"`) via `ra_deg` / `dec_deg`,
      4. Shared `stellar_id` or multi-planet host prefix (e.g. `K00752` from `K00752.01/.02`),
    so duplicate targets or sibling planets around the same host star are NEVER split
    across train and test folds.
    """
    assigned: List[Optional[str]] = [None] * n_extra
    if extra_meta is None or extra_meta.empty:
        return pd.Series([f"EXTRA_ROW_{i}" for i in range(n_extra)], dtype=object)

    # Build lookup from NASA catalog stellar_id -> star_group_id
    base_stellar_to_group: Dict[str, str] = {}
    base_uid_to_group: Dict[str, str] = {}
    if base_metadata is not None and not base_metadata.empty:
        grp_arr = base_groups.astype(str).to_numpy()
        if "stellar_id" in base_metadata.columns:
            for sid, gid in zip(base_metadata["stellar_id"].fillna("").astype(str), grp_arr):
                norm_sid = normalize_identifier_token(sid)
                if norm_sid and norm_sid not in base_stellar_to_group:
                    base_stellar_to_group[norm_sid] = gid
        if "unified_id" in base_metadata.columns:
            for uid, gid in zip(base_metadata["unified_id"].fillna("").astype(str), grp_arr):
                norm_uid = normalize_identifier_token(uid)
                if norm_uid and norm_uid not in base_uid_to_group:
                    base_uid_to_group[norm_uid] = gid

    # 1. Explicit star_group_id & exact/normalized stellar_id / unified_id matches against NASA catalog
    meta_reset = extra_meta.reset_index(drop=True)
    for i in range(n_extra):
        if "star_group_id" in meta_reset.columns:
            raw_gid = str(meta_reset.loc[i, "star_group_id"] or "").strip()
            if raw_gid and raw_gid.lower() != "nan":
                assigned[i] = raw_gid
                continue
        if "stellar_id" in meta_reset.columns:
            raw_sid = str(meta_reset.loc[i, "stellar_id"] or "").strip()
            norm_sid = normalize_identifier_token(raw_sid)
            if norm_sid and norm_sid in base_stellar_to_group:
                assigned[i] = base_stellar_to_group[norm_sid]
                continue
        if "unified_id" in meta_reset.columns:
            raw_uid = str(meta_reset.loc[i, "unified_id"] or "").strip()
            norm_uid = normalize_identifier_token(raw_uid)
            if norm_uid and norm_uid in base_uid_to_group:
                assigned[i] = base_uid_to_group[norm_uid]
                continue

    # 2. 3D unit-sphere angular cross-match (< 10 arcsec) when ra_deg & dec_deg are provided
    if "ra_deg" in meta_reset.columns and "dec_deg" in meta_reset.columns:
        extra_ra = pd.to_numeric(meta_reset["ra_deg"], errors="coerce").to_numpy(dtype=float)
        extra_dec = pd.to_numeric(meta_reset["dec_deg"], errors="coerce").to_numpy(dtype=float)
        extra_valid = np.isfinite(extra_ra) & np.isfinite(extra_dec)
        chord_10arcsec = 2.0 * np.sin(np.deg2rad(10.0 / 3600.0) / 2.0)

        def _to_xyz(ra_arr: np.ndarray, dec_arr: np.ndarray) -> np.ndarray:
            ra_r = np.deg2rad(ra_arr)
            dec_r = np.deg2rad(dec_arr)
            return np.column_stack([
                np.cos(dec_r) * np.cos(ra_r),
                np.cos(dec_r) * np.sin(ra_r),
                np.sin(dec_r),
            ])

        if extra_valid.any() and base_metadata is not None and "ra_deg" in base_metadata.columns and "dec_deg" in base_metadata.columns:
            b_ra = pd.to_numeric(base_metadata["ra_deg"], errors="coerce").to_numpy(dtype=float)
            b_dec = pd.to_numeric(base_metadata["dec_deg"], errors="coerce").to_numpy(dtype=float)
            b_valid = np.isfinite(b_ra) & np.isfinite(b_dec)
            if b_valid.any():
                b_tree = cKDTree(_to_xyz(b_ra[b_valid], b_dec[b_valid]))
                b_valid_groups = base_groups.astype(str).to_numpy()[b_valid]
                e_idxs = np.flatnonzero(extra_valid)
                dists, nn_idx = b_tree.query(_to_xyz(extra_ra[e_idxs], extra_dec[e_idxs]), k=1)
                for local_k, row_i in enumerate(e_idxs):
                    if assigned[int(row_i)] is None and float(dists[local_k]) <= chord_10arcsec:
                        assigned[int(row_i)] = str(b_valid_groups[int(nn_idx[local_k])])

        # Cluster remaining unassigned extra rows within 10 arcsec of each other
        rem_idxs = [i for i in range(n_extra) if assigned[i] is None and extra_valid[i]]
        if len(rem_idxs) >= 2:
            rem_xyz = _to_xyz(extra_ra[rem_idxs], extra_dec[rem_idxs])
            rem_tree = cKDTree(rem_xyz)
            parent = list(range(len(rem_idxs)))

            def _find(x: int) -> int:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            for a, b in rem_tree.query_pairs(r=chord_10arcsec):
                ra_p, rb_p = _find(a), _find(b)
                if ra_p != rb_p:
                    parent[rb_p] = ra_p
            for pos, row_i in enumerate(rem_idxs):
                root = _find(pos)
                if assigned[row_i] is None:
                    assigned[row_i] = f"EXTRA_SKY_{root}"

    # 3. Group remaining rows by shared stellar_id or host-planet prefix (e.g., K00752.01 -> K00752)
    for i in range(n_extra):
        if assigned[i] is not None:
            continue
        if "stellar_id" in meta_reset.columns:
            raw_sid = str(meta_reset.loc[i, "stellar_id"] or "").strip()
            norm_sid = normalize_identifier_token(raw_sid)
            if norm_sid:
                assigned[i] = f"EXTRA_STAR_{norm_sid}"
                continue
        if "unified_id" in meta_reset.columns:
            raw_uid = str(meta_reset.loc[i, "unified_id"] or "").strip()
            norm_uid = normalize_identifier_token(raw_uid)
            if norm_uid:
                host_stem = re.sub(r"(?:\.\d+|[b-i])$", "", norm_uid)
                if host_stem:
                    assigned[i] = f"EXTRA_HOST_{host_stem}"
                    continue
        assigned[i] = f"EXTRA_ROW_{i}"

    return pd.Series(assigned, dtype=object)


def _prepare_additional_training_bundle(
    dataset_key: str,
    uploaded_file,
    reference_columns: pd.Index,
) -> Tuple[pd.DataFrame, pd.Series, Optional[pd.DataFrame]]:
    """Convert an uploaded labelled CSV into features, targets, and preserved metadata."""
    if uploaded_file is None:
        raise ValueError("Tidak ada berkas latih tambahan yang diunggah.")

    features, metadata, _ = read_and_validate_uploaded_csv(uploaded_file)
    if metadata is None or "disposition" not in metadata.columns:
        raise ValueError("Berkas latih tambahan wajib memiliki kolom label 'disposition' (atau koi_disposition / tfopwg_disp).")

    raw_labels = metadata["disposition"].astype(str).str.strip().str.upper()
    disp_normalize = {
        "CONFIRMED": "CONFIRMED",
        "CP": "CONFIRMED",
        "KP": "CONFIRMED",
        "1": "CONFIRMED",
        "FALSE_POSITIVE": "FALSE_POSITIVE",
        "FALSE POSITIVE": "FALSE_POSITIVE",
        "FP": "FALSE_POSITIVE",
        "FA": "FALSE_POSITIVE",
        "REFUTED": "FALSE_POSITIVE",
        "0": "FALSE_POSITIVE",
    }
    normalized = raw_labels.map(disp_normalize)
    valid_mask = normalized.notna()
    if not valid_mask.any():
        raise ValueError(
            "Tidak ada baris berlabel valid (CONFIRMED / FALSE_POSITIVE) pada berkas latih tambahan."
        )

    target = (normalized.loc[valid_mask] == "CONFIRMED").astype(int)
    aligned_features = features.loc[valid_mask, list(reference_columns)].copy()
    valid_meta = metadata.loc[valid_mask].copy()
    return aligned_features, target, valid_meta


def prepare_additional_training_data(
    dataset_key: str,
    uploaded_file,
    reference_columns: pd.Index,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Convert an uploaded labelled CSV into features/targets for custom retraining."""
    aligned_features, target, _ = _prepare_additional_training_bundle(
        dataset_key, uploaded_file, reference_columns
    )
    return aligned_features, target


def _atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON atomically via temp file + os.replace to prevent partial corruption."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.stem + "_", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            json.dump(payload, fp, indent=2)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def train_custom_model_with_artifacts(
    dataset_key: str,
    algorithm: str,
    params: Dict[str, object],
    extra_training_file=None,
) -> Tuple[Pipeline, Dict[str, object], pd.Index, Dict[str, Any]]:
    """Train a custom model using leak-free host-star grouped CV, calibrated OOF thresholds,
    and leak-free host-star grouping for uploaded extra training data.

    Returns `(pipeline, metrics, transformed_cols, eval_bundle)` where `eval_bundle`
    holds `(X_test, y_test, y_proba)` for MLP permutation importance & confusion matrix sync.
    """
    mission_filter = None if dataset_key == "all" else dataset_key
    bundle = load_combined_dataset(mission=mission_filter, vetted_only=True)
    X = bundle.features.reset_index(drop=True)
    y = bundle.target.reset_index(drop=True)
    groups = bundle.groups.reset_index(drop=True) if bundle.groups is not None else pd.Series(X.index.astype(str))
    base_meta = bundle.metadata.reset_index(drop=True) if bundle.metadata is not None else None

    def _to_float(value, default):
        if isinstance(value, str):
            value = value.strip()
            if not value:
                return default
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    def _to_int(value, default):
        if isinstance(value, str):
            value = value.strip()
            if not value:
                return default
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    random_state = _to_int(params.get("random_state", 42), 42)
    cv_splits = max(2, min(10, _to_int(params.get("cv_splits", 5), 5)))

    extra_rows_added = 0
    if extra_training_file is not None:
        extra_features, extra_target, extra_meta = _prepare_additional_training_bundle(
            dataset_key,
            extra_training_file,
            X.columns,
        )
        extra_rows_added = int(len(extra_features))
        extra_groups = _derive_extra_star_groups(extra_meta, base_meta, groups, extra_rows_added)
        X = pd.concat([X, extra_features], axis=0, ignore_index=True)
        y = pd.concat([y, extra_target], axis=0, ignore_index=True)
        groups = pd.concat([groups, extra_groups], axis=0, ignore_index=True)

    # Leak-free host-star-grouped split with explicit zero-overlap assertion
    sgkf_holdout = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_state)
    train_idx, test_idx = next(sgkf_holdout.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx].reset_index(drop=True), X.iloc[test_idx].reset_index(drop=True)
    y_train, y_test = y.iloc[train_idx].reset_index(drop=True), y.iloc[test_idx].reset_index(drop=True)
    g_train = groups.iloc[train_idx].reset_index(drop=True)
    g_test = groups.iloc[test_idx].reset_index(drop=True)
    if set(g_train) & set(g_test):
        raise RuntimeError("Kebocoran grup bintang induk terdeteksi pada split hold-out!")

    algorithm_lower = algorithm.lower()
    physics = TransitPhysicsTransformer(include_magnitude=True, include_physics=True, include_missing_flags=False)
    imputer = DataFrameSimpleImputer(strategy="median")

    if algorithm_lower == "random forest":
        max_depth_raw = params.get("max_depth", "22")
        max_depth: Optional[int] = 22
        if max_depth_raw is not None:
            s = str(max_depth_raw).strip().lower()
            if s in {"auto", "none", ""}:
                max_depth = None
            else:
                max_depth = max(2, min(60, _to_int(s, 22)))
        model_param_keys = {"n_estimators", "max_depth", "min_samples_split", "min_samples_leaf"}
        pipeline = Pipeline([
            ("physics", physics),
            ("imputer", imputer),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=max(50, min(1000, _to_int(params.get("n_estimators", 400), 400))),
                    max_depth=max_depth,
                    min_samples_split=max(2, _to_int(params.get("min_samples_split", 4), 4)),
                    min_samples_leaf=max(1, _to_int(params.get("min_samples_leaf", 2), 2)),
                    max_features="sqrt",
                    n_jobs=-1,
                    random_state=random_state,
                ),
            ),
        ])
    elif algorithm_lower == "gradient boosting":
        model_param_keys = {"n_estimators", "learning_rate", "max_depth", "subsample"}
        pipeline = Pipeline([
            ("physics", physics),
            ("imputer", imputer),
            (
                "model",
                GradientBoostingClassifier(
                    n_estimators=max(50, min(1000, _to_int(params.get("n_estimators", 300), 300))),
                    learning_rate=max(0.005, min(0.5, _to_float(params.get("learning_rate", 0.05), 0.05))),
                    max_depth=max(1, min(10, _to_int(params.get("max_depth", 4), 4))),
                    subsample=max(0.3, min(1.0, _to_float(params.get("subsample", 0.85), 0.85))),
                    random_state=random_state,
                ),
            ),
        ])
    elif algorithm_lower == "mlp":
        hidden_raw = params.get("hidden_layer_sizes", "128,64,32")
        if isinstance(hidden_raw, (list, tuple)):
            hidden_sizes = tuple(max(4, min(512, int(layer))) for layer in hidden_raw)
        else:
            parsed = [max(4, min(512, int(p.strip()))) for p in str(hidden_raw).split(",") if p.strip().isdigit()]
            hidden_sizes = tuple(parsed) if parsed else (128, 64, 32)
        activation = str(params.get("activation", "relu")).strip().lower()
        if activation not in {"relu", "tanh", "logistic"}:
            activation = "relu"
        model_param_keys = {"hidden_layer_sizes", "activation", "alpha", "learning_rate_init", "max_iter"}
        pipeline = Pipeline([
            ("physics", physics),
            ("imputer", imputer),
            ("scaler", RobustScaler()),
            (
                "model",
                MLPClassifier(
                    hidden_layer_sizes=hidden_sizes,
                    activation=activation,
                    alpha=max(1e-6, min(1.0, _to_float(params.get("alpha", 0.001), 0.001))),
                    learning_rate_init=max(1e-5, min(0.1, _to_float(params.get("learning_rate_init", 0.001), 0.001))),
                    max_iter=max(50, min(1000, _to_int(params.get("max_iter", 300), 300))),
                    early_stopping=True,
                    n_iter_no_change=15,
                    random_state=random_state,
                ),
            ),
        ])
    else:
        raise ValueError(f"Algoritme tidak didukung: {algorithm}")

    pipeline.fit(X_train, y_train)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)
    holdout = compute_binary_metrics(y_test.to_numpy(), y_proba)

    # Leak-free grouped CV on training split + out-of-fold calibrated operating thresholds
    cv = StratifiedGroupKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    cv_acc, cv_auc, cv_f1 = [], [], []
    oof_probs = np.zeros(len(y_train), dtype=float)
    from sklearn.base import clone
    for tr_i, va_i in cv.split(X_train, y_train, g_train):
        p_fold = clone(pipeline)
        p_fold.fit(X_train.iloc[tr_i], y_train.iloc[tr_i])
        va_prob = p_fold.predict_proba(X_train.iloc[va_i])[:, 1]
        oof_probs[va_i] = va_prob
        fm = compute_binary_metrics(y_train.iloc[va_i].to_numpy(), va_prob)
        cv_acc.append(float(fm["accuracy"]))
        cv_auc.append(float(fm["roc_auc"]))
        cv_f1.append(float(fm["f1"]))

    operating_thresholds = compute_operating_thresholds(y_train.to_numpy(), oof_probs)

    model = pipeline.named_steps["model"]
    metrics: Dict[str, object] = {
        "model_name": algorithm,
        "dataset_key": dataset_key,
        "extra_rows_added": extra_rows_added,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "accuracy": holdout["accuracy"],
        "precision": holdout["precision"],
        "recall": holdout["recall"],
        "f1": holdout["f1"],
        "roc_auc": holdout["roc_auc"],
        "pr_auc": holdout["pr_auc"],
        "brier_score": holdout["brier_score"],
        "ece": holdout["ece"],
        "operating_thresholds": operating_thresholds,
        "classification_report": classification_report(
            y_test, y_pred, target_names=["false_positive", "confirmed"], output_dict=True
        ),
        "model_params": {
            k: (list(v) if isinstance(v, tuple) else v)
            for k, v in model.get_params(deep=False).items()
            if k in model_param_keys
        },
        "cross_validation": {
            "accuracy": {"mean": float(np.mean(cv_acc)), "std": float(np.std(cv_acc)), "all_scores": cv_acc},
            "roc_auc": {"mean": float(np.mean(cv_auc)), "std": float(np.std(cv_auc)), "all_scores": cv_auc},
            "f1": {"mean": float(np.mean(cv_f1)), "std": float(np.std(cv_f1)), "all_scores": cv_f1},
        },
    }

    transformed_cols = pd.Index(pipeline.named_steps["physics"].get_feature_names_out())
    eval_bundle = {
        "X_test": X_test,
        "y_test": y_test,
        "y_proba": y_proba,
        "groups_train_unique": int(g_train.nunique()),
        "groups_test_unique": int(g_test.nunique()),
    }
    return pipeline, metrics, transformed_cols, eval_bundle


def train_custom_model(
    dataset_key: str,
    algorithm: str,
    params: Dict[str, object],
    extra_training_file=None,
) -> Tuple[Pipeline, Dict[str, object], pd.Index]:
    """Train a custom model using leak-free grouped CV and proper extra-data integration."""
    pipeline, metrics, transformed_cols, _ = train_custom_model_with_artifacts(
        dataset_key, algorithm, params, extra_training_file
    )
    return pipeline, metrics, transformed_cols


def save_trained_model(
    pipeline: Pipeline,
    metrics: Dict[str, object],
    target_filename: str,
    feature_names: Sequence[str],
    *,
    sandbox: bool = False,
    eval_bundle: Optional[Dict[str, Any]] = None,
) -> Path:
    """Persist a trained pipeline, feature importance (including MLP), confusion matrix,
    and synchronized registry/benchmark metadata; refreshes all runtime caches.

    When `sandbox=True`, artifacts are stored strictly under `models/custom/` and
    `reports/custom/` without touching global production models or registry files.
    """
    ensure_output_directories()
    artifact_stem = Path(target_filename).stem

    if sandbox:
        models_out = MODELS_DIR / "custom"
        metrics_out = REPORTS_DIR / "custom" / "metrics"
        fi_out = REPORTS_DIR / "custom" / "feature_importance"
        cm_out = REPORTS_DIR / "custom" / "confusion_matrices"
        for d in (models_out, metrics_out, fi_out, cm_out):
            d.mkdir(parents=True, exist_ok=True)
    else:
        models_out = MODELS_DIR
        metrics_out = METRICS_DIR
        fi_out = FEATURE_IMPORTANCE_DIR
        cm_out = CONFUSION_MATRICES_DIR

    model_path = models_out / target_filename
    dump(pipeline, model_path, compress=3)

    metrics_path = metrics_out / metrics_filename_for_model(target_filename)
    _atomic_write_json(metrics_path, metrics)

    # Write feature importance for ALL supported model families (including MLP!)
    model = pipeline.named_steps["model"]
    fi_path = fi_out / f"{artifact_stem}.csv"
    if hasattr(model, "coef_"):
        coefficients = model.coef_[0]
        pd.DataFrame({
            "feature": feature_names,
            "coefficient": coefficients,
            "abs_coefficient": np.abs(coefficients),
        }).sort_values("abs_coefficient", ascending=False).to_csv(fi_path, index=False)
    elif hasattr(model, "feature_importances_"):
        pd.DataFrame({
            "feature": feature_names,
            "importance": model.feature_importances_,
        }).sort_values("importance", ascending=False).to_csv(fi_path, index=False)
    elif hasattr(model, "coefs_"):
        # MLPClassifier uses `coefs_` (plural): compute permutation importance on holdout if available,
        # else fall back to L2 norm of first-layer weights so mlp.csv is NEVER left stale.
        if eval_bundle is not None and "X_test" in eval_bundle and "y_test" in eval_bundle:
            fi_df = extract_feature_importance(
                pipeline, "mlp", eval_bundle["X_test"], eval_bundle["y_test"], permutation_repeats=5
            )
            fi_df.to_csv(fi_path, index=False)
        else:
            w_norm = np.linalg.norm(np.asarray(model.coefs_[0], dtype=float), axis=1)
            pd.DataFrame({
                "feature": feature_names[: len(w_norm)],
                "importance": w_norm,
            }).sort_values("importance", ascending=False).to_csv(fi_path, index=False)

    # Regenerate confusion matrix PNG if evaluation hold-out predictions are available
    if eval_bundle is not None and "y_test" in eval_bundle and "y_proba" in eval_bundle:
        y_true_arr = np.asarray(eval_bundle["y_test"], dtype=int)
        y_prob_arr = np.asarray(eval_bundle["y_proba"], dtype=float)
        bal_th = float(
            (metrics.get("operating_thresholds") or {}).get("balanced", {}).get("threshold", 0.5)  # type: ignore[union-attr]
        )
        y_pred_arr = (y_prob_arr >= bal_th).astype(int)
        display_name = str(metrics.get("model_name") or MODEL_DISPLAY_NAMES.get(artifact_stem, artifact_stem))
        save_confusion_matrix_plot(
            y_true_arr,
            y_pred_arr,
            cm_out / f"{artifact_stem}.png",
            title=f"{display_name} — Hold-out Confusion Matrix (t={bal_th:.3f})",
            cmap=MODEL_CMAPS.get(artifact_stem, "Blues"),
        )

    # Synchronize registry.json & benchmark_summary.json atomically when updating production models
    if not sandbox:
        display_name = MODEL_DISPLAY_NAMES.get(artifact_stem, str(metrics.get("model_name") or artifact_stem))
        if MODEL_REGISTRY_PATH.exists():
            registry = load_model_registry()
            reg_models = registry.setdefault("models", {})
            entry = reg_models.setdefault(display_name, {})
            entry["slug"] = artifact_stem
            entry["artifact"] = target_filename
            if "operating_thresholds" in metrics:
                entry["operating_thresholds"] = metrics["operating_thresholds"]
            entry["metrics"] = {
                k: metrics[k]
                for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier_score", "ece")
                if k in metrics
            }
            entry["retrained_at_utc"] = datetime.now(timezone.utc).isoformat()
            _atomic_write_json(MODEL_REGISTRY_PATH, registry)

        bench_path = EVALUATION_DIR / "benchmark_summary.json"
        if bench_path.exists():
            benchmark = load_benchmark_summary()
            bench_models = benchmark.setdefault("models", {})
            b_entry = bench_models.setdefault(artifact_stem, {"model_name": display_name})
            for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier_score", "ece"):
                if k in metrics:
                    b_entry[k] = metrics[k]
            b_entry["retrained_at_utc"] = datetime.now(timezone.utc).isoformat()
            _atomic_write_json(bench_path, benchmark)

    clear_runtime_caches()
    return model_path


def dataset_feature_statistics(dataset_key: str = "all") -> pd.DataFrame:
    """Return median, mean, std, p05, and p95 for each standard feature."""
    features = load_dataset_features(dataset_key)
    return pd.DataFrame({
        "median": features.median(),
        "mean": features.mean(),
        "std": features.std().fillna(0.0),
        "p05": features.quantile(0.05),
        "p95": features.quantile(0.95),
    })


__all__ = [
    "UPLOAD_OPTION_LABEL",
    "DATASET_CONFIG",
    "DATASET_LABELS",
    "DATASET_LABEL_TO_KEY",
    "FEATURE_DISPLAY_ORDER",
    "FEATURE_DESCRIPTIONS",
    "EXOPLANET_PRESETS",
    "OPERATING_MODE_INFO",
    "TRAINING_LABEL_CONFIG",
    "DEFAULT_IDENTIFIER_PRIORITY",
    "DEFAULT_TOP_K",
    "CONSENSUS_MEMBERS",
    "MissingModelArtifact",
    "metrics_filename_for_model",
    "clear_runtime_caches",
    "load_model_registry",
    "load_data_provenance",
    "load_benchmark_summary",
    "get_threshold_for_mode",
    "load_dataset_bundle",
    "load_dataset_features",
    "load_dataset_metadata",
    "available_models",
    "default_models",
    "load_models",
    "load_metrics_for_models",
    "preprocess_uploaded_file_detailed",
    "evaluate_ood_for_features",
    "evaluate_physical_plausibility",
    "run_predictions",
    "build_consensus_batch_table",
    "get_cached_catalog_predictions",
    "prepare_additional_training_data",
    "train_custom_model",
    "train_custom_model_with_artifacts",
    "save_trained_model",
    "save_trained_model",
    "dataset_feature_statistics",
    "generate_transit_simulation",
    "ensure_output_directories",
    "explain_single_prediction",
    "summarize_model_consensus",
    "search_catalog_indices",
    "build_feature_percentiles",
    "normalize_identifier_token",
    "BoundedDownloadCache",
    "parse_safe_float",
    "sanitize_dataframe_for_csv_export",
]
