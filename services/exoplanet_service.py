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
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from joblib import dump, load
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
)
from scripts.physics import compute_physical_transit_curve
from scripts.training_core import (
    ENSEMBLE_MEMBER_SLUGS,
    MODEL_DISPLAY_NAMES,
    compute_binary_metrics,
    grouped_holdout_split,
)
from services.catalog_service import (
    build_feature_percentiles,
    map_uploaded_csv_columns,
    normalize_identifier_token,
    read_and_validate_uploaded_csv,
    search_catalog_indices,
)
from services.explain_service import (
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
            "orbital_period_days": 289.8641,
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
            "orbital_period_days": 37.4237,
            "transit_duration_hr": 3.365,
            "transit_depth_ppm": 737.55,
            "planet_radius_rearth": 1.33,
            "equilibrium_temp_k": 247.18,
            "insolation_flux_earth": 0.882,
            "stellar_teff_k": 3482.0,
            "stellar_radius_rsun": 0.4195,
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
            "orbital_period_days": 32.9396,
            "transit_duration_hr": 2.306,
            "transit_depth_ppm": 3192.14,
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

# Runtime caches invalidated automatically when model files change on disk
_MODEL_OBJECT_CACHE: Dict[str, Tuple[float, Any]] = {}
_CATALOG_PRED_CACHE: Dict[Tuple[str, str, float], pd.DataFrame] = {}


class MissingModelArtifact(Exception):
    """Raised when a requested model artefact is unavailable."""


def metrics_filename_for_model(model_filename: str) -> str:
    return f"{Path(model_filename).stem}.json"


def clear_runtime_caches() -> None:
    """Clear in-memory model, dataset, and prediction caches (e.g. after retraining)."""
    _MODEL_OBJECT_CACHE.clear()
    _CATALOG_PRED_CACHE.clear()
    _load_dataset_bundle_cached.cache_clear()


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
    cached = _MODEL_OBJECT_CACHE.get(key)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    obj = load(model_path)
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


def preprocess_uploaded_file(
    uploaded_file,
    dataset_key: str = "all",
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """Backward-compatible wrapper returning `(features, metadata)` for an uploaded CSV."""
    features, metadata, _ = read_and_validate_uploaded_csv(uploaded_file)
    return features, metadata


def preprocess_uploaded_file_detailed(
    uploaded_file,
    dataset_key: str = "all",
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], Dict[str, Any]]:
    """Validate and harmonize an uploaded CSV, returning features, metadata, and mapping report."""
    return read_and_validate_uploaded_csv(uploaded_file)


def evaluate_ood_for_features(features: pd.DataFrame) -> Dict[str, Any]:
    """Score OOD distance and status for every row using `models/registry.json`."""
    registry = load_model_registry()
    ood_ref = registry.get("ood_reference")
    n = len(features)
    if not ood_ref:
        return {
            "distances": np.zeros(n, dtype=float),
            "statuses": ["in_distribution"] * n,
            "flags": [[] for _ in range(n)],
            "p95_threshold": 3.0,
            "p99_threshold": 4.5,
        }

    distances, flags = score_ood_rows(features, ood_ref)
    p95 = float(ood_ref.get("distance_p95", 3.0))
    p99 = float(ood_ref.get("distance_p99", 4.5))
    statuses: List[str] = []
    for dist, row_flags in zip(distances, flags):
        if dist > p99 or len(row_flags) >= 2:
            statuses.append("ood")
        elif dist > p95 or len(row_flags) == 1:
            statuses.append("borderline")
        else:
            statuses.append("in_distribution")

    return {
        "distances": distances,
        "statuses": statuses,
        "flags": flags,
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
    for model_name, df in predictions.items():
        probs = df["planet_candidate_probability"].to_numpy(dtype=float)
        prob_cols[model_name] = probs
        col_slug = "prob_" + model_name.lower().replace(" ", "_")
        combined[col_slug] = np.round(probs, 4)

    # Prefer validated 3-GBDT consensus members if available
    gbdt_arrays = [prob_cols[m] for m in CONSENSUS_MEMBERS if m in prob_cols]
    all_arrays = list(prob_cols.values())
    all_mat = np.column_stack(all_arrays)

    consensus_prob = np.mean(np.column_stack(gbdt_arrays), axis=1) if gbdt_arrays else np.mean(all_mat, axis=1)
    spread = np.std(all_mat, axis=1) if all_mat.shape[1] > 1 else np.zeros(len(combined), dtype=float)
    threshold = get_threshold_for_mode(operating_mode)
    votes_confirmed = np.sum(all_mat >= threshold, axis=1)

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
        cached_df = _CATALOG_PRED_CACHE.get(cache_key)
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
            for name, df in computed.items():
                path = MODELS_DIR / model_files[name]
                _CATALOG_PRED_CACHE[(dataset_key, name, path.stat().st_mtime)] = df.copy()
                results[name] = df

    return results, missing


def generate_transit_simulation(
    dataset_key: str,
    feature_values: Mapping[str, object],
    stats: Optional[pd.DataFrame] = None,
) -> Dict[str, object]:
    """Synthesize a physically accurate limb-darkened transit curve and orbital geometry."""
    return compute_physical_transit_curve(feature_values, stats=stats)


def prepare_additional_training_data(
    dataset_key: str,
    uploaded_file,
    reference_columns: pd.Index,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Convert an uploaded labelled CSV into features/targets for custom retraining."""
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
    return aligned_features, target


def train_custom_model(
    dataset_key: str,
    algorithm: str,
    params: Dict[str, object],
    extra_training_file=None,
) -> Tuple[Pipeline, Dict[str, object], pd.Index]:
    """Train a custom model using leak-free grouped CV and proper extra-data integration."""
    mission_filter = None if dataset_key == "all" else dataset_key
    bundle = load_combined_dataset(mission=mission_filter, vetted_only=True)
    X = bundle.features.reset_index(drop=True)
    y = bundle.target.reset_index(drop=True)
    groups = bundle.groups.reset_index(drop=True) if bundle.groups is not None else pd.Series(X.index.astype(str))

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

    # FIXED BUG: Merge extra_training_file BEFORE splitting so it is genuinely used in training!
    extra_rows_added = 0
    if extra_training_file is not None:
        extra_features, extra_target = prepare_additional_training_data(
            dataset_key,
            extra_training_file,
            X.columns,
        )
        extra_rows_added = int(len(extra_features))
        extra_groups = pd.Series(
            [f"EXTRA_{i}" for i in range(extra_rows_added)],
            index=extra_features.index,
        )
        X = pd.concat([X, extra_features], axis=0, ignore_index=True)
        y = pd.concat([y, extra_target], axis=0, ignore_index=True)
        groups = pd.concat([groups, extra_groups], axis=0, ignore_index=True)

    # Leak-free host-star-grouped split
    sgkf_holdout = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_state)
    train_idx, test_idx = next(sgkf_holdout.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx].reset_index(drop=True), X.iloc[test_idx].reset_index(drop=True)
    y_train, y_test = y.iloc[train_idx].reset_index(drop=True), y.iloc[test_idx].reset_index(drop=True)
    g_train = groups.iloc[train_idx].reset_index(drop=True)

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

    # Leak-free grouped CV on training split
    cv = StratifiedGroupKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    cv_acc, cv_auc, cv_f1 = [], [], []
    from sklearn.base import clone
    for tr_i, va_i in cv.split(X_train, y_train, g_train):
        p_fold = clone(pipeline)
        p_fold.fit(X_train.iloc[tr_i], y_train.iloc[tr_i])
        va_prob = p_fold.predict_proba(X_train.iloc[va_i])[:, 1]
        fm = compute_binary_metrics(y_train.iloc[va_i].to_numpy(), va_prob)
        cv_acc.append(float(fm["accuracy"]))
        cv_auc.append(float(fm["roc_auc"]))
        cv_f1.append(float(fm["f1"]))

    model = pipeline.named_steps["model"]
    metrics: Dict[str, object] = {
        "model_name": algorithm,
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
    return pipeline, metrics, transformed_cols


def save_trained_model(
    pipeline: Pipeline,
    metrics: Dict[str, object],
    target_filename: str,
    feature_names: Sequence[str],
) -> None:
    """Persist a trained pipeline and refresh runtime caches."""
    ensure_output_directories()

    model_path = MODELS_DIR / target_filename
    dump(pipeline, model_path, compress=3)

    metrics_path = METRICS_DIR / metrics_filename_for_model(target_filename)
    with metrics_path.open("w", encoding="utf-8") as fp:
        json.dump(metrics, fp, indent=2)

    artifact_stem = Path(target_filename).stem
    model = pipeline.named_steps["model"]
    if hasattr(model, "coef_"):
        coefficients = model.coef_[0]
        pd.DataFrame({
            "feature": feature_names,
            "coefficient": coefficients,
            "abs_coefficient": np.abs(coefficients),
        }).sort_values("abs_coefficient", ascending=False).to_csv(
            FEATURE_IMPORTANCE_DIR / f"{artifact_stem}.csv", index=False
        )
    elif hasattr(model, "feature_importances_"):
        pd.DataFrame({
            "feature": feature_names,
            "importance": model.feature_importances_,
        }).sort_values("importance", ascending=False).to_csv(
            FEATURE_IMPORTANCE_DIR / f"{artifact_stem}.csv", index=False
        )

    clear_runtime_caches()


def format_summary_table(
    df: pd.DataFrame,
    top_k: Optional[int] = DEFAULT_TOP_K,
    identifier_priority: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """Return highest-probability rows (or all rows if `top_k` is `None`)."""
    priority = list(identifier_priority or DEFAULT_IDENTIFIER_PRIORITY)
    identifier_columns = [col for col in priority if col in df.columns]
    df_display = df.copy()

    value_columns = [
        col
        for col in ("planet_candidate_probability", "prediction_label", "predicted_label_numeric")
        if col in df_display.columns
    ]

    if top_k is None:
        return df_display[identifier_columns + value_columns].copy()

    subset = df_display.nlargest(top_k, "planet_candidate_probability").copy()
    subset["rank"] = np.arange(1, len(subset) + 1)
    return subset[["rank"] + identifier_columns + value_columns]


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
    "preprocess_uploaded_file",
    "preprocess_uploaded_file_detailed",
    "evaluate_ood_for_features",
    "evaluate_physical_plausibility",
    "run_predictions",
    "build_consensus_batch_table",
    "get_cached_catalog_predictions",
    "prepare_additional_training_data",
    "train_custom_model",
    "save_trained_model",
    "format_summary_table",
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
