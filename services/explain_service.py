"""Individual prediction explainability (SHAP / linear / local attribution) in astrophysical terms."""
from __future__ import annotations

import logging
import threading
import weakref
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import shap  # type: ignore
except ImportError:  # pragma: no cover - optional runtime fallback
    shap = None  # type: ignore

logger = logging.getLogger(__name__)

# Human-friendly astrophysical labels for both raw and derived physics features
FEATURE_ASTRO_LABELS: Dict[str, Tuple[str, str]] = {
    "orbital_period_days": ("Periode Orbit", "hari"),
    "log10_orbital_period": ("Periode Orbit (skala log)", "log₁₀ hari"),
    "transit_duration_hr": ("Durasi Transit", "jam"),
    "log10_transit_duration": ("Durasi Transit (skala log)", "log₁₀ jam"),
    "transit_depth_ppm": ("Kedalaman Transit", "ppm"),
    "log10_transit_depth_ppm": ("Kedalaman Transit (skala log)", "log₁₀ ppm"),
    "planet_radius_rearth": ("Radius Planet", "R⊕"),
    "log10_planet_radius": ("Radius Planet (skala log)", "log₁₀ R⊕"),
    "equilibrium_temp_k": ("Suhu Kesetimbangan Planet", "K"),
    "log10_equilibrium_temp": ("Suhu Kesetimbangan (skala log)", "log₁₀ K"),
    "insolation_flux_earth": ("Fluks Insolasi", "S⊕"),
    "log10_insolation_flux": ("Fluks Insolasi (skala log)", "log₁₀ S⊕"),
    "stellar_teff_k": ("Suhu Efektif Bintang (T_eff)", "K"),
    "stellar_radius_rsun": ("Radius Bintang", "R☉"),
    "log10_stellar_radius": ("Radius Bintang (skala log)", "log₁₀ R☉"),
    "stellar_logg_cgs": ("Gravitasi Permukaan Bintang (log g)", "cgs"),
    "magnitude": ("Magnitudo Fotometri Bintang", "mag"),
    "radius_ratio_rp_rs": ("Rasio Radius Planet/Bintang (R_p/R_*)", "rasio"),
    "log_depth_consistency": ("Konsistensi Kedalaman vs (R_p/R_*)²", "log₁₀ rasio"),
    "transit_duty_cycle": ("Duty Cycle Transit (T_dur / P)", "fraksi orbit"),
    "log10_stellar_density_solar": ("Densitas Rata-rata Bintang (ρ_*/ρ_☉)", "log₁₀ ρ_☉"),
    "log10_a_over_rs": ("Jarak Orbit Relatif (a / R_*)", "log₁₀ a/R_*"),
    "duration_to_tmax_ratio": ("Rasio Durasi terhadap Batas Keplerian (T/T_max)", "rasio"),
    "log_teq_consistency": ("Konsistensi Suhu Kesetimbangan Radiatif", "log₁₀ rasio"),
    "log10_stellar_luminosity": ("Luminositas Bintang (L_*/L_☉)", "log₁₀ L_☉"),
}

# Group raw + log/derived features into clear astrophysical themes for clean explanations
FEATURE_TO_CONCEPT: Dict[str, str] = {
    "planet_radius_rearth": "Ukuran Planet (Radius R_p)",
    "log10_planet_radius": "Ukuran Planet (Radius R_p)",
    "radius_ratio_rp_rs": "Rasio Radius Planet/Bintang (R_p / R_*)",
    "transit_depth_ppm": "Kedalaman Transit (δ)",
    "log10_transit_depth_ppm": "Kedalaman Transit (δ)",
    "log_depth_consistency": "Konsistensi Fisika Kedalaman vs Radius",
    "orbital_period_days": "Periode & Jarak Orbit (P, a/R_*)",
    "log10_orbital_period": "Periode & Jarak Orbit (P, a/R_*)",
    "log10_a_over_rs": "Periode & Jarak Orbit (P, a/R_*)",
    "transit_duration_hr": "Durasi & Geometri Transit (T_dur, Duty Cycle)",
    "log10_transit_duration": "Durasi & Geometri Transit (T_dur, Duty Cycle)",
    "transit_duty_cycle": "Durasi & Geometri Transit (T_dur, Duty Cycle)",
    "duration_to_tmax_ratio": "Kesesuaian Durasi Keplerian (T / T_max)",
    "equilibrium_temp_k": "Suhu & Insolasi Planet (T_eq, S)",
    "log10_equilibrium_temp": "Suhu & Insolasi Planet (T_eq, S)",
    "insolation_flux_earth": "Suhu & Insolasi Planet (T_eq, S)",
    "log10_insolation_flux": "Suhu & Insolasi Planet (T_eq, S)",
    "log_teq_consistency": "Konsistensi Suhu Radiatif",
    "stellar_teff_k": "Karakteristik Bintang Induk (T_eff, R_*, ρ_*, L_*)",
    "stellar_radius_rsun": "Karakteristik Bintang Induk (T_eff, R_*, ρ_*, L_*)",
    "log10_stellar_radius": "Karakteristik Bintang Induk (T_eff, R_*, ρ_*, L_*)",
    "stellar_logg_cgs": "Karakteristik Bintang Induk (T_eff, R_*, ρ_*, L_*)",
    "log10_stellar_density_solar": "Karakteristik Bintang Induk (T_eff, R_*, ρ_*, L_*)",
    "log10_stellar_luminosity": "Karakteristik Bintang Induk (T_eff, R_*, ρ_*, L_*)",
    "magnitude": "Kecerahan / Magnitudo Bintang",
}

_EXPLAINER_LOCK = threading.RLock()
_TREE_EXPLAINER_WEAK_CACHE: "weakref.WeakKeyDictionary[Any, Any]" = weakref.WeakKeyDictionary()
_TREE_EXPLAINER_FALLBACK_CACHE: "OrderedDict[int, Tuple[Any, Any]]" = OrderedDict()
_MAX_FALLBACK_EXPLAINERS = 16


def clear_explainer_cache() -> None:
    """Clear all cached SHAP explainers safely (called when models reload/retrain)."""
    with _EXPLAINER_LOCK:
        _TREE_EXPLAINER_WEAK_CACHE.clear()
        _TREE_EXPLAINER_FALLBACK_CACHE.clear()


def _get_tree_explainer(model_obj: Any) -> Any:
    if shap is None:
        return None
    with _EXPLAINER_LOCK:
        try:
            explainer = _TREE_EXPLAINER_WEAK_CACHE.get(model_obj)
            if explainer is not None:
                return explainer
            explainer = shap.TreeExplainer(model_obj)
            _TREE_EXPLAINER_WEAK_CACHE[model_obj] = explainer
            return explainer
        except TypeError:
            # Estimator class does not support weak references: store (obj_ref, explainer)
            # bounded LRU so `id()` reuse cannot collide with a live reference.
            key = id(model_obj)
            entry = _TREE_EXPLAINER_FALLBACK_CACHE.get(key)
            if entry is not None and entry[0] is model_obj:
                _TREE_EXPLAINER_FALLBACK_CACHE.move_to_end(key)
                return entry[1]
            explainer = shap.TreeExplainer(model_obj)
            _TREE_EXPLAINER_FALLBACK_CACHE[key] = (model_obj, explainer)
            _TREE_EXPLAINER_FALLBACK_CACHE.move_to_end(key)
            while len(_TREE_EXPLAINER_FALLBACK_CACHE) > _MAX_FALLBACK_EXPLAINERS:
                _TREE_EXPLAINER_FALLBACK_CACHE.popitem(last=False)
            return explainer


def _transform_before_model(pipeline: Any, X_row: pd.DataFrame) -> Tuple[pd.DataFrame, Any]:
    """Run all preprocessing steps before the final estimator in a scikit-learn Pipeline."""
    if not hasattr(pipeline, "steps"):
        return X_row, pipeline
    Xt = X_row
    for _, step in pipeline.steps[:-1]:
        Xt = step.transform(Xt)
    if not isinstance(Xt, pd.DataFrame):
        # Recover feature names from physics step if available
        names = None
        if "physics" in pipeline.named_steps:
            names = list(pipeline.named_steps["physics"].get_feature_names_out())
        elif hasattr(pipeline.steps[-2][1], "get_feature_names_out"):
            names = list(pipeline.steps[-2][1].get_feature_names_out())
        Xt = pd.DataFrame(Xt, columns=names)
    return Xt, pipeline.steps[-1][1]


def explain_single_prediction(
    pipeline: Any,
    model_name: str,
    X_row: pd.DataFrame,
    top_n: int = 6,
) -> Dict[str, Any]:
    """Compute local feature attributions (log-odds / SHAP contributions) for one target.

    Supports:
      - Exact TreeSHAP for CatBoost, LightGBM, XGBoost, GradientBoosting, RandomForest.
      - Exact linear log-odds attribution for LogisticRegression.
      - Fast local perturbation attribution for MLP / other black-box models.
    Returns both feature-level contributions and aggregated astrophysical concepts.
    """
    Xt, estimator = _transform_before_model(pipeline, X_row.iloc[[0]])
    feat_names = list(Xt.columns)
    vals = Xt.iloc[0].to_numpy(dtype=float)

    contributions: Optional[np.ndarray] = None
    method = "unavailable"
    unit_label = "log-odds"

    # 1. Exact TreeSHAP for tree ensembles
    est_cls = type(estimator).__name__
    if shap is not None and est_cls in {
        "CatBoostClassifier",
        "LGBMClassifier",
        "XGBClassifier",
        "GradientBoostingClassifier",
        "RandomForestClassifier",
    }:
        try:
            explainer = _get_tree_explainer(estimator)
            sv = explainer.shap_values(Xt)
            if isinstance(sv, list):
                arr = np.asarray(sv[-1], dtype=float)
            else:
                arr = np.asarray(sv, dtype=float)
            if arr.ndim == 3:
                arr = arr[:, :, -1]
            contributions = arr[0]
            # RandomForestClassifier TreeSHAP raw output is probability space, NOT log-odds!
            if est_cls == "RandomForestClassifier":
                method = "TreeSHAP (Δ probabilitas)"
                unit_label = "probabilitas"
            else:
                method = "TreeSHAP (log-odds)"
                unit_label = "log-odds"
        except Exception as exc:
            logger.debug("TreeSHAP fallback for %s: %s", model_name, exc)

    # 2. Exact linear contribution for Logistic Regression
    if contributions is None and hasattr(estimator, "coef_"):
        coef = np.asarray(estimator.coef_[0], dtype=float)
        contributions = coef * vals
        method = "Linear log-odds (coef × scaled feature)"
        unit_label = "log-odds"

    # 3. Fast fallback: local sensitivity by setting each transformed feature to 0 (median in RobustScaler space)
    if contributions is None:
        try:
            use_array = not hasattr(estimator, "feature_names_in_")
            X_base = Xt.to_numpy(dtype=float) if use_array else Xt
            base_prob = float(estimator.predict_proba(X_base)[:, 1][0])
            base_logit = float(np.log(np.clip(base_prob, 1e-5, 1 - 1e-5) / (1.0 - np.clip(base_prob, 1e-5, 1 - 1e-5))))
            deltas = np.zeros(len(feat_names), dtype=float)
            for idx in range(len(feat_names)):
                if use_array:
                    X_pert = X_base.copy()
                    X_pert[0, idx] = 0.0
                else:
                    X_pert = Xt.copy()
                    X_pert.iloc[0, idx] = 0.0
                p_pert = float(estimator.predict_proba(X_pert)[:, 1][0])
                p_pert_c = np.clip(p_pert, 1e-5, 1 - 1e-5)
                logit_pert = float(np.log(p_pert_c / (1.0 - p_pert_c)))
                deltas[idx] = base_logit - logit_pert
            contributions = deltas
            method = "Local perturbation (Δ log-odds)"
            unit_label = "log-odds"
        except Exception:
            contributions = np.zeros(len(feat_names), dtype=float)

    # Aggregate into astrophysical themes
    concept_totals: Dict[str, float] = {}
    for fname, contrib in zip(feat_names, contributions):
        concept = FEATURE_TO_CONCEPT.get(fname, fname)
        concept_totals[concept] = concept_totals.get(concept, 0.0) + float(contrib)

    sorted_concepts = sorted(concept_totals.items(), key=lambda kv: abs(kv[1]), reverse=True)
    max_abs = max((abs(v) for _, v in sorted_concepts), default=1.0) or 1.0

    concept_items: List[Dict[str, Any]] = []
    for concept, impact in sorted_concepts[:top_n]:
        direction = "confirmed" if impact >= 0 else "false_positive"
        if unit_label == "probabilitas":
            delta_str = f"{impact * 100:+.1f} poin % probabilitas"
        else:
            delta_str = f"{impact:+.2f} log-odds"
        concept_items.append({
            "concept": concept,
            "impact": round(float(impact), 4),
            "direction": direction,
            "bar_pct": round(min(100.0, abs(float(impact)) / max_abs * 100.0), 1),
            "summary": (
                f"Mendorong ke arah planet terkonfirmasi ({delta_str})"
                if impact >= 0
                else f"Mendorong ke arah false positive ({delta_str})"
            ),
        })

    # Also expose top individual features with raw values
    feat_rows = []
    for fname, val, contrib in zip(feat_names, vals, contributions):
        label, unit = FEATURE_ASTRO_LABELS.get(fname, (fname, ""))
        feat_rows.append({
            "feature": fname,
            "label": label,
            "unit": unit,
            "value": round(float(val), 4) if np.isfinite(val) else None,
            "impact": round(float(contrib), 4),
            "direction": "confirmed" if contrib >= 0 else "false_positive",
        })
    feat_rows.sort(key=lambda r: abs(r["impact"]), reverse=True)

    return {
        "model": model_name,
        "method": method,
        "unit": unit_label,
        "concepts": concept_items,
        "top_features": feat_rows[:8],
    }


def summarize_model_consensus(
    model_probabilities: Dict[str, float],
    threshold: float = 0.5,
    ensemble_members: Tuple[str, ...] = ("CatBoost", "XGBoost", "LightGBM"),
    model_thresholds: Optional[Dict[str, float]] = None,
    model_labels: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Compute calibrated consensus score, uncertainty spread, and agreement verdict.

    When per-model `model_labels` or `model_thresholds` are supplied, `votes_confirmed`
    is computed strictly from each model's own calibrated decision (single source of
    truth with the per-model comparison table).
    """
    if not model_probabilities:
        return {
            "consensus_probability": 0.0,
            "verdict": "false positive",
            "agreement_level": "unknown",
            "std_spread": 0.0,
            "min_probability": 0.0,
            "max_probability": 0.0,
            "votes_confirmed": 0,
            "total_models": 0,
        }

    # Prefer the validated 3-GBDT ensemble members when all are present; otherwise average selected models
    member_probs = [model_probabilities[m] for m in ensemble_members if m in model_probabilities]
    all_probs = list(model_probabilities.values())
    consensus_prob = float(np.mean(member_probs)) if member_probs else float(np.mean(all_probs))
    spread = float(np.std(all_probs)) if len(all_probs) > 1 else 0.0
    if model_labels is not None:
        votes_confirmed = sum(
            1 for m in model_probabilities if str(model_labels.get(m, "")).strip().lower() == "confirmed"
        )
    elif model_thresholds is not None:
        votes_confirmed = sum(
            1 for m, p in model_probabilities.items() if p >= float(model_thresholds.get(m, threshold))
        )
    else:
        votes_confirmed = sum(1 for p in all_probs if p >= threshold)

    if spread <= 0.06:
        agreement = "Tinggi (Konsensus Kuat)"
        agreement_code = "high"
    elif spread <= 0.14:
        agreement = "Sedang (Variasi Minor)"
        agreement_code = "medium"
    else:
        agreement = "Rendah (Ketidaksepakatan Antar-Model)"
        agreement_code = "low"

    return {
        "consensus_probability": round(consensus_prob, 4),
        "verdict": "confirmed" if consensus_prob >= threshold else "false positive",
        "threshold_used": round(float(threshold), 4),
        "agreement_level": agreement,
        "agreement_code": agreement_code,
        "std_spread": round(spread, 4),
        "min_probability": round(float(min(all_probs)), 4),
        "max_probability": round(float(max(all_probs)), 4),
        "votes_confirmed": int(votes_confirmed),
        "total_models": int(len(all_probs)),
        "used_gbdt_members": bool(member_probs),
    }
