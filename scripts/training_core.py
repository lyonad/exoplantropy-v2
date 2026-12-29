"""Unified, leak-free training, calibration, and evaluation core for Exoplantropy-v2.

Ensures every model family (LightGBM, XGBoost, CatBoost, Random Forest,
Gradient Boosting, MLP, Logistic Regression) shares identical:
  - Strictly vetted binary labels (CONFIRMED=1 vs FALSE_POSITIVE=0; unvetted
    CANDIDATE rows are excluded from supervised training and reserved for ranking).
  - Host-star-grouped hold-out split (`StratifiedGroupKFold`) with zero overlap
    of `star_group_id` between train and test.
  - Embedded `TransitPhysicsTransformer` + `DataFrameSimpleImputer` inside each
    `sklearn.pipeline.Pipeline` so training and serving are 100% identical.
  - Comprehensive metrics: Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC,
    Brier Score, Log-Loss, Expected Calibration Error (ECE), per-mission metrics,
    Leave-One-Mission-Out (LOMO) generalization, and operating thresholds.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from catboost import CatBoostClassifier
from joblib import dump
from lightgbm import LGBMClassifier
from sklearn.calibration import calibration_curve
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import (  # noqa: E402
    CONFUSION_MATRICES_DIR,
    EVALUATION_DIR,
    FEATURE_IMPORTANCE_DIR,
    METRICS_DIR,
    MODEL_REGISTRY_PATH,
    MODELS_DIR,
    PROVENANCE_PATH,
    DataFrameSimpleImputer,
    Dataset,
    ensure_output_directories,
    fit_ood_reference,
    load_combined_dataset,
)
from scripts.physics import STANDARD_FEATURES, TransitPhysicsTransformer  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)

MODEL_DISPLAY_NAMES: Dict[str, str] = {
    "catboost": "CatBoost",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "gradient_boosting": "Gradient Boosting",
    "random_forest": "Random Forest",
    "mlp": "MLP",
    "logistic_regression": "Logistic Regression",
}

MODEL_CMAPS: Dict[str, str] = {
    "catboost": "Purples",
    "xgboost": "Blues",
    "lightgbm": "Greens",
    "gradient_boosting": "YlOrBr",
    "random_forest": "Oranges",
    "mlp": "magma",
    "logistic_regression": "PuBu",
}

# Top-3 calibrated GBDT models forming the Consensus Ensemble (validated via ablation)
ENSEMBLE_MEMBER_SLUGS: Tuple[str, ...] = ("catboost", "xgboost", "lightgbm")


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute weighted Expected Calibration Error (ECE) over uniform probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= lo) & (y_prob < hi if hi < 1.0 else y_prob <= hi)
        if mask.any():
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (int(mask.sum()) / n) * abs(acc - conf)
    return float(ece)


def compute_operating_thresholds(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, Dict[str, float]]:
    """Derive scientifically meaningful decision thresholds from OOF probabilities."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    # Align lengths (precision_recall_curve returns n+1 precision/recall for n thresholds)
    p = precisions[:-1]
    r = recalls[:-1]
    t = thresholds

    # 1. Balanced (maximize F1)
    denom = p + r
    f1s = np.divide(2.0 * p * r, denom, out=np.zeros_like(p, dtype=float), where=denom > 0)
    idx_f1 = int(np.argmax(f1s))

    # 2. High-precision follow-up triage (precision >= 0.90, maximize recall)
    high_prec_mask = p >= 0.90
    if high_prec_mask.any():
        cand_idxs = np.flatnonzero(high_prec_mask)
        idx_hp = int(cand_idxs[np.argmax(r[cand_idxs])])
    else:
        idx_hp = int(np.argmax(p))

    # 3. High-recall discovery screening (recall >= 0.92, maximize precision)
    high_rec_mask = r >= 0.92
    if high_rec_mask.any():
        cand_idxs = np.flatnonzero(high_rec_mask)
        idx_hr = int(cand_idxs[np.argmax(p[cand_idxs])])
    else:
        idx_hr = int(np.argmax(r))

    def _entry(idx: int, description: str) -> Dict[str, float]:
        return {
            "threshold": round(float(t[idx]), 4),
            "oof_precision": round(float(p[idx]), 4),
            "oof_recall": round(float(r[idx]), 4),
            "oof_f1": round(float(f1s[idx]), 4),
            "description": description,
        }

    return {
        "discovery": _entry(idx_hr, "High-recall screening (Recall >= 92%) for discovering new candidates"),
        "balanced": _entry(idx_f1, "Balanced F1-optimal threshold for general exoplanet vetting"),
        "followup": _entry(idx_hp, "High-precision triage (Precision >= 90%) for scarce telescope follow-up"),
    }


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, object]:
    """Compute comprehensive discrimination and calibration metrics."""
    y_prob_clipped = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    y_pred = (y_prob_clipped >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob_clipped)) if len(np.unique(y_true)) > 1 else float("nan"),
        "pr_auc": float(average_precision_score(y_true, y_prob_clipped)) if len(np.unique(y_true)) > 1 else float("nan"),
        "brier_score": float(brier_score_loss(y_true, y_prob_clipped)),
        "log_loss": float(log_loss(y_true, y_prob_clipped)),
        "ece": float(expected_calibration_error(y_true, y_prob_clipped)),
        "support": int(len(y_true)),
        "positive_support": int(np.sum(y_true == 1)),
        "confusion_matrix": cm.tolist(),
    }


def build_model_pipeline(model_slug: str, random_state: int = 42) -> Pipeline:
    """Instantiate the production scikit-learn Pipeline for a given model slug."""
    physics = TransitPhysicsTransformer(
        include_magnitude=True,
        include_physics=True,
        include_missing_flags=False,
    )
    imputer = DataFrameSimpleImputer(strategy="median")

    if model_slug == "catboost":
        model = CatBoostClassifier(
            iterations=600,
            depth=6,
            learning_rate=0.05,
            l2_leaf_reg=3.0,
            loss_function="Logloss",
            border_count=128,
            random_state=random_state,
            verbose=0,
            allow_writing_files=False,
            thread_count=-1,
        )
        return Pipeline([("physics", physics), ("imputer", imputer), ("model", model)])

    if model_slug == "xgboost":
        model = XGBClassifier(
            n_estimators=450,
            learning_rate=0.04,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3,
            reg_alpha=0.1,
            reg_lambda=1.5,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
        )
        return Pipeline([("physics", physics), ("imputer", imputer), ("model", model)])

    if model_slug == "lightgbm":
        model = LGBMClassifier(
            n_estimators=400,
            learning_rate=0.035,
            num_leaves=31,
            min_child_samples=30,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=0.2,
            reg_lambda=2.0,
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        )
        return Pipeline([("physics", physics), ("imputer", imputer), ("model", model)])

    if model_slug == "gradient_boosting":
        model = GradientBoostingClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.85,
            min_samples_leaf=5,
            random_state=random_state,
        )
        return Pipeline([("physics", physics), ("imputer", imputer), ("model", model)])

    if model_slug == "random_forest":
        model = RandomForestClassifier(
            n_estimators=400,
            max_depth=22,
            min_samples_split=4,
            min_samples_leaf=2,
            max_features="sqrt",
            random_state=random_state,
            n_jobs=-1,
        )
        return Pipeline([("physics", physics), ("imputer", imputer), ("model", model)])

    if model_slug == "mlp":
        model = MLPClassifier(
            hidden_layer_sizes=(128, 64, 32),
            activation="relu",
            solver="adam",
            alpha=1e-3,
            learning_rate="adaptive",
            learning_rate_init=1e-3,
            max_iter=300,
            early_stopping=True,
            n_iter_no_change=15,
            validation_fraction=0.15,
            random_state=random_state,
        )
        return Pipeline([("physics", physics), ("imputer", imputer), ("scaler", RobustScaler()), ("model", model)])

    if model_slug == "logistic_regression":
        model = LogisticRegression(
            C=1.0,
            max_iter=1000,
            random_state=random_state,
        )
        return Pipeline([("physics", physics), ("imputer", imputer), ("scaler", RobustScaler()), ("model", model)])

    raise ValueError(f"Unknown model slug: {model_slug}")


def grouped_holdout_split(
    dataset: Dataset,
    n_splits: int = 5,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return a deterministic ~20% hold-out test split with ZERO host-star overlap."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    train_idx, test_idx = next(sgkf.split(dataset.features, dataset.target, dataset.groups))
    # Assert zero host-star group leakage
    train_groups = set(dataset.groups.iloc[train_idx])
    test_groups = set(dataset.groups.iloc[test_idx])
    overlap = train_groups & test_groups
    if overlap:
        raise RuntimeError(f"Host-star leakage detected across hold-out split: {len(overlap)} overlapping groups!")
    return train_idx, test_idx


def save_confusion_matrix_plot(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path,
    title: str,
    cmap: str = "Blues",
) -> None:
    cm = confusion_matrix(y_true, y_pred)
    labels = ["False Positive", "Confirmed"]
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap=cmap, xticklabels=labels, yticklabels=labels)
    plt.title(title, fontsize=11, fontweight="bold")
    plt.ylabel("Actual (NASA Vetted)")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


def extract_feature_importance(
    pipeline: Pipeline,
    model_slug: str,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    random_state: int = 42,
    permutation_repeats: int = 10,
) -> pd.DataFrame:
    """Export feature importance or coefficients matching the transformed feature space."""
    physics_step: TransitPhysicsTransformer = pipeline.named_steps["physics"]
    transformed_names = list(physics_step.get_feature_names_out())
    model = pipeline.named_steps["model"]

    if model_slug == "catboost":
        imp = model.get_feature_importance()
        df = pd.DataFrame({"feature": transformed_names, "importance": imp})
        return df.sort_values("importance", ascending=False).reset_index(drop=True)

    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
        df = pd.DataFrame({"feature": transformed_names, "importance": imp})
        return df.sort_values("importance", ascending=False).reset_index(drop=True)

    if hasattr(model, "coef_"):
        coeffs = model.coef_[0]
        df = pd.DataFrame({
            "feature": transformed_names,
            "coefficient": coeffs,
            "abs_coefficient": np.abs(coeffs),
            "importance": np.abs(coeffs),
        })
        return df.sort_values("abs_coefficient", ascending=False).reset_index(drop=True)

    # Fallback: permutation importance on the 10 raw input features for MLP
    result = permutation_importance(
        pipeline,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=permutation_repeats,
        random_state=random_state,
        n_jobs=-1,
    )
    df = pd.DataFrame({
        "feature": list(X_test.columns),
        "importance": result.importances_mean,
        "std": result.importances_std,
    })
    return df.sort_values("importance", ascending=False).reset_index(drop=True)


def run_lomo_evaluation(
    model_slug: str,
    dataset: Dataset,
    random_state: int = 42,
) -> Dict[str, object]:
    """Leave-One-Mission-Out (LOMO) generalization audit with cross-mission star exclusion."""
    X = dataset.features.reset_index(drop=True)
    y = dataset.target.reset_index(drop=True).to_numpy()
    groups = dataset.groups.reset_index(drop=True).to_numpy()
    missions = dataset.metadata["mission"].reset_index(drop=True).to_numpy()

    lomo_results: Dict[str, Dict[str, float]] = {}
    for held_out in ("KEPLER", "K2", "TESS"):
        te_mask = missions == held_out
        if not te_mask.any():
            continue
        held_groups = set(groups[te_mask])
        tr_mask = (~te_mask) & (~np.isin(groups, list(held_groups)))
        pipe = build_model_pipeline(model_slug, random_state=random_state)
        pipe.fit(X.iloc[tr_mask], y[tr_mask])
        probs = pipe.predict_proba(X.iloc[te_mask])[:, 1]
        m = compute_binary_metrics(y[te_mask], probs)
        lomo_results[held_out] = {
            "accuracy": round(float(m["accuracy"]), 4),
            "precision": round(float(m["precision"]), 4),
            "recall": round(float(m["recall"]), 4),
            "f1": round(float(m["f1"]), 4),
            "roc_auc": round(float(m["roc_auc"]), 4),
            "pr_auc": round(float(m["pr_auc"]), 4),
            "brier_score": round(float(m["brier_score"]), 4),
            "ece": round(float(m["ece"]), 4),
            "support": int(m["support"]),
            "train_support": int(tr_mask.sum()),
        }

    mean_auc = float(np.mean([v["roc_auc"] for v in lomo_results.values()])) if lomo_results else 0.0
    mean_f1 = float(np.mean([v["f1"] for v in lomo_results.values()])) if lomo_results else 0.0
    mean_brier = float(np.mean([v["brier_score"] for v in lomo_results.values()])) if lomo_results else 0.0
    return {
        "per_mission_unseen": lomo_results,
        "mean_roc_auc": round(mean_auc, 4),
        "mean_f1": round(mean_f1, 4),
        "mean_brier_score": round(mean_brier, 4),
    }


def train_and_evaluate_model(
    model_slug: str,
    mission: str = "all",
    cv_splits: int = 5,
    random_state: int = 42,
    compute_lomo: bool = True,
    permutation_repeats: int = 10,
) -> Tuple[Pipeline, Dict[str, object], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Train, validate (grouped hold-out + grouped CV + LOMO), and persist one model.

    Returns (fitted_pipeline, metrics_dict, y_test, test_proba, y_train, oof_proba).
    """
    ensure_output_directories()

    dataset = load_combined_dataset(mission=None if mission == "all" else mission, vetted_only=True)
    train_idx, test_idx = grouped_holdout_split(dataset, n_splits=5, random_state=random_state)

    X_train = dataset.features.iloc[train_idx].reset_index(drop=True)
    y_train = dataset.target.iloc[train_idx].reset_index(drop=True)
    g_train = dataset.groups.iloc[train_idx].reset_index(drop=True)

    X_test = dataset.features.iloc[test_idx].reset_index(drop=True)
    y_test = dataset.target.iloc[test_idx].reset_index(drop=True)
    m_test = dataset.metadata["mission"].iloc[test_idx].reset_index(drop=True) if dataset.metadata is not None else None

    # 1. Grouped CV on training split -> honest OOF predictions for thresholds & CV scores
    cv = StratifiedGroupKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    oof_proba = np.zeros(len(X_train), dtype=float)
    fold_metrics: Dict[str, List[float]] = {k: [] for k in ("accuracy", "roc_auc", "pr_auc", "f1", "brier_score", "ece")}

    for tr_i, va_i in cv.split(X_train, y_train, g_train):
        fold_pipe = build_model_pipeline(model_slug, random_state=random_state)
        fold_pipe.fit(X_train.iloc[tr_i], y_train.iloc[tr_i])
        va_prob = fold_pipe.predict_proba(X_train.iloc[va_i])[:, 1]
        oof_proba[va_i] = va_prob
        fm = compute_binary_metrics(y_train.iloc[va_i].to_numpy(), va_prob)
        for key in fold_metrics:
            fold_metrics[key].append(float(fm[key]))

    operating_thresholds = compute_operating_thresholds(y_train.to_numpy(), oof_proba)

    # 2. Fit final production pipeline on full grouped training split
    pipeline = build_model_pipeline(model_slug, random_state=random_state)
    pipeline.fit(X_train, y_train)

    test_proba = pipeline.predict_proba(X_test)[:, 1]
    test_pred = (test_proba >= 0.5).astype(int)
    holdout = compute_binary_metrics(y_test.to_numpy(), test_proba, threshold=0.5)

    # Evaluate operating thresholds on hold-out test set
    for mode_key, t_cfg in operating_thresholds.items():
        th = float(t_cfg["threshold"])
        m_th = compute_binary_metrics(y_test.to_numpy(), test_proba, threshold=th)
        t_cfg["test_precision"] = round(float(m_th["precision"]), 4)
        t_cfg["test_recall"] = round(float(m_th["recall"]), 4)
        t_cfg["test_f1"] = round(float(m_th["f1"]), 4)

    # 3. Per-mission breakdown on hold-out test set
    per_mission: Dict[str, Dict[str, object]] = {}
    if m_test is not None:
        for ms in ("KEPLER", "K2", "TESS"):
            mask = (m_test == ms).to_numpy()
            if mask.any():
                pm = compute_binary_metrics(y_test.to_numpy()[mask], test_proba[mask])
                per_mission[ms] = {
                    "accuracy": round(float(pm["accuracy"]), 4),
                    "precision": round(float(pm["precision"]), 4),
                    "recall": round(float(pm["recall"]), 4),
                    "f1": round(float(pm["f1"]), 4),
                    "roc_auc": round(float(pm["roc_auc"]), 4),
                    "pr_auc": round(float(pm["pr_auc"]), 4),
                    "brier_score": round(float(pm["brier_score"]), 4),
                    "ece": round(float(pm["ece"]), 4),
                    "support": int(pm["support"]),
                }

    # 4. Leave-One-Mission-Out (LOMO) evaluation when trained across all missions
    lomo_summary = (
        run_lomo_evaluation(model_slug, dataset, random_state=random_state)
        if compute_lomo and mission == "all"
        else None
    )

    model_obj = pipeline.named_steps["model"]
    raw_params = model_obj.get_params(deep=False)
    safe_params = {
        k: (list(v) if isinstance(v, tuple) else v)
        for k, v in raw_params.items()
        if isinstance(v, (int, float, str, bool, list, tuple)) or v is None
    }

    metrics: Dict[str, object] = {
        "model_slug": model_slug,
        "model_name": MODEL_DISPLAY_NAMES[model_slug],
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "labels": "CONFIRMED (1) vs FALSE_POSITIVE (0); unvetted CANDIDATE excluded from supervised training",
            "split_strategy": "StratifiedGroupKFold grouped by star_group_id (zero host-star/cross-mission leakage)",
            "feature_pipeline": "10 standard inputs -> TransitPhysicsTransformer (25 features) -> median imputer",
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "unique_train_star_groups": int(g_train.nunique()),
            "unique_test_star_groups": int(dataset.groups.iloc[test_idx].nunique()),
        },
        "accuracy": holdout["accuracy"],
        "precision": holdout["precision"],
        "recall": holdout["recall"],
        "f1": holdout["f1"],
        "roc_auc": holdout["roc_auc"],
        "pr_auc": holdout["pr_auc"],
        "brier_score": holdout["brier_score"],
        "log_loss": holdout["log_loss"],
        "ece": holdout["ece"],
        "confusion_matrix": holdout["confusion_matrix"],
        "classification_report": classification_report(
            y_test,
            test_pred,
            target_names=["false_positive", "confirmed"],
            output_dict=True,
        ),
        "per_mission": per_mission,
        "operating_thresholds": operating_thresholds,
        "cross_validation": {
            metric_name: {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "all_scores": [round(float(v), 6) for v in vals],
            }
            for metric_name, vals in fold_metrics.items()
        },
        "lomo": lomo_summary,
        "model_params": safe_params,
    }

    # Persist artefacts
    model_path = MODELS_DIR / f"{model_slug}.joblib"
    dump(pipeline, model_path, compress=3)

    metrics_path = METRICS_DIR / f"{model_slug}.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    save_confusion_matrix_plot(
        y_test.to_numpy(),
        test_pred,
        CONFUSION_MATRICES_DIR / f"{model_slug}.png",
        title=f"{MODEL_DISPLAY_NAMES[model_slug]} — Grouped Hold-out (n={len(y_test):,})",
        cmap=MODEL_CMAPS.get(model_slug, "Blues"),
    )

    fi_df = extract_feature_importance(
        pipeline,
        model_slug,
        X_test,
        y_test,
        random_state=random_state,
        permutation_repeats=permutation_repeats,
    )
    fi_df.to_csv(FEATURE_IMPORTANCE_DIR / f"{model_slug}.csv", index=False)

    print(
        f"[{MODEL_DISPLAY_NAMES[model_slug]}] "
        f"Acc={metrics['accuracy']:.4f} | F1={metrics['f1']:.4f} | "
        f"ROC-AUC={metrics['roc_auc']:.4f} | PR-AUC={metrics['pr_auc']:.4f} | "
        f"Brier={metrics['brier_score']:.4f} | ECE={metrics['ece']:.4f}"
    )
    if lomo_summary:
        print(
            f"   LOMO unseen-mission mean AUC={lomo_summary['mean_roc_auc']:.4f} "
            f"(Kepler={lomo_summary['per_mission_unseen'].get('KEPLER', {}).get('roc_auc')}, "
            f"K2={lomo_summary['per_mission_unseen'].get('K2', {}).get('roc_auc')}, "
            f"TESS={lomo_summary['per_mission_unseen'].get('TESS', {}).get('roc_auc')})"
        )

    return pipeline, metrics, y_test.to_numpy(), test_proba, y_train.to_numpy(), oof_proba


def generate_evaluation_visuals(
    all_metrics: Dict[str, Dict[str, object]],
    y_test: np.ndarray,
    test_probas: Dict[str, np.ndarray],
    ensemble_metrics: Dict[str, object],
    ensemble_proba: np.ndarray,
) -> None:
    """Create publication-grade comparison charts in reports/evaluation/."""
    ensure_output_directories()

    # 1. Model Comparison Bar Chart (ROC-AUC, PR-AUC, F1, Accuracy)
    order = ["consensus_ensemble", "catboost", "xgboost", "lightgbm", "gradient_boosting", "random_forest", "mlp", "logistic_regression"]
    rows = []
    for slug in order:
        m = ensemble_metrics if slug == "consensus_ensemble" else all_metrics.get(slug)
        if not m:
            continue
        rows.append({
            "Model": m["model_name"],
            "ROC-AUC": m["roc_auc"],
            "PR-AUC": m["pr_auc"],
            "F1": m["f1"],
            "Accuracy": m["accuracy"],
        })
    comp_df = pd.DataFrame(rows).melt(id_vars="Model", var_name="Metric", value_name="Score")
    plt.figure(figsize=(11.5, 5.8))
    sns.barplot(data=comp_df, x="Model", y="Score", hue="Metric", palette="viridis")
    plt.ylim(0.75, 1.02)
    plt.xticks(rotation=18, ha="right")
    plt.title("Exoplantropy-v2 — Grouped Hold-out Model Performance (Zero Host-Star Leakage)", fontweight="bold", pad=28)
    plt.grid(axis="y", alpha=0.3)
    plt.legend(loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=4, frameon=False)
    plt.tight_layout()
    plt.savefig(EVALUATION_DIR / "model_comparison.png", dpi=220)
    plt.close()

    # 2. Calibration Reliability Diagrams
    plt.figure(figsize=(7.5, 6))
    plt.plot([0, 1], [0, 1], "k--", label="Perfect Calibration", alpha=0.7)
    plot_items = [
        ("Consensus Ensemble", ensemble_proba, ensemble_metrics["ece"], "#38bdf8", 2.5),
        ("CatBoost", test_probas.get("catboost"), all_metrics.get("catboost", {}).get("ece"), "#a855f7", 1.8),
        ("XGBoost", test_probas.get("xgboost"), all_metrics.get("xgboost", {}).get("ece"), "#3b82f6", 1.8),
        ("LightGBM", test_probas.get("lightgbm"), all_metrics.get("lightgbm", {}).get("ece"), "#22c55e", 1.8),
        ("Logistic Regression", test_probas.get("logistic_regression"), all_metrics.get("logistic_regression", {}).get("ece"), "#f97316", 1.5),
    ]
    for label, probs, ece_val, color, lw in plot_items:
        if probs is None:
            continue
        frac_pos, mean_pred = calibration_curve(y_test, probs, n_bins=10, strategy="uniform")
        plt.plot(mean_pred, frac_pos, marker="o", linewidth=lw, color=color, label=f"{label} (ECE={ece_val:.4f})")
    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Observed Fraction of Confirmed Planets")
    plt.title("Probability Calibration Curves (Grouped Hold-out Test Set)", fontweight="bold")
    plt.legend(loc="upper left", fontsize=9)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(EVALUATION_DIR / "calibration_curves.png", dpi=220)
    plt.close()

    # 3. Precision-Recall Curves with Operating Thresholds
    plt.figure(figsize=(7.5, 6))
    for label, probs, color, lw in [
        ("Consensus Ensemble", ensemble_proba, "#0284c7", 2.6),
        ("CatBoost", test_probas.get("catboost"), "#9333ea", 1.6),
        ("XGBoost", test_probas.get("xgboost"), "#2563eb", 1.6),
        ("LightGBM", test_probas.get("lightgbm"), "#16a34a", 1.6),
        ("MLP", test_probas.get("mlp"), "#e11d48", 1.4),
        ("Logistic Regression", test_probas.get("logistic_regression"), "#ea580c", 1.4),
    ]:
        if probs is None:
            continue
        prec, rec, _ = precision_recall_curve(y_test, probs)
        ap = average_precision_score(y_test, probs)
        plt.plot(rec, prec, color=color, linewidth=lw, label=f"{label} (PR-AUC={ap:.4f})")

    # Mark operating points for Consensus Ensemble
    for mode, style in [("discovery", ("^", "#22c55e")), ("balanced", ("o", "#eab308")), ("followup", ("s", "#ef4444"))]:
        op = ensemble_metrics["operating_thresholds"][mode]
        plt.scatter(
            [op["test_recall"]],
            [op["test_precision"]],
            marker=style[0],
            s=90,
            color=style[1],
            edgecolor="black",
            zorder=5,
            label=f"Ensemble {mode.title()} (t={op['threshold']:.2f})",
        )
    plt.xlabel("Recall (Confirmed Exoplanets Recovered)")
    plt.ylabel("Precision (True Exoplanet Purity)")
    plt.title("Precision–Recall Trade-off & Astronomical Operating Modes", fontweight="bold")
    plt.legend(loc="lower left", fontsize=8.5)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(EVALUATION_DIR / "precision_recall_curves.png", dpi=220)
    plt.close()

    # 4. LOMO Cross-Mission Generalization Heatmap
    lomo_rows = []
    for slug in ("catboost", "xgboost", "lightgbm", "gradient_boosting", "random_forest", "mlp", "logistic_regression"):
        m = all_metrics.get(slug)
        if not m or not m.get("lomo"):
            continue
        lomo = m["lomo"]["per_mission_unseen"]
        lomo_rows.append({
            "Model": m["model_name"],
            "Hold-out Kepler": lomo.get("KEPLER", {}).get("roc_auc", np.nan),
            "Hold-out K2": lomo.get("K2", {}).get("roc_auc", np.nan),
            "Hold-out TESS": lomo.get("TESS", {}).get("roc_auc", np.nan),
            "Mean LOMO AUC": m["lomo"]["mean_roc_auc"],
            "In-Dist Grouped AUC": m["roc_auc"],
        })
    if lomo_rows:
        lomo_df = pd.DataFrame(lomo_rows).set_index("Model")
        plt.figure(figsize=(9.5, 5.2))
        sns.heatmap(lomo_df, annot=True, fmt=".4f", cmap="YlGnBu", vmin=0.65, vmax=0.98)
        plt.title("Cross-Mission Generalization (ROC-AUC)\nLeave-One-Mission-Out (LOMO) vs Grouped Hold-out", fontweight="bold", fontsize=11.5, pad=12)
        plt.tight_layout()
        plt.savefig(EVALUATION_DIR / "lomo_generalization.png", dpi=220)
        plt.close()


def build_cli_parser(model_slug: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=f"Train {MODEL_DISPLAY_NAMES[model_slug]} for Exoplantropy-v2 (leak-free grouped CV)."
    )
    parser.add_argument(
        "mission",
        nargs="?",
        default="all",
        choices=("all", "kepler", "k2", "tess"),
        help="Mission subset to train on (default: 'all' unified 3-mission catalog).",
    )
    parser.add_argument("--cv-splits", type=int, default=5, help="StratifiedGroupKFold splits.")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed.")
    parser.add_argument("--skip-lomo", action="store_true", help="Skip Leave-One-Mission-Out audit.")
    parser.add_argument("--permutation-repeats", type=int, default=10, help="Permutation repeats for MLP importance.")
    return parser


def run_single_trainer_cli(model_slug: str, cli_args: Iterable[str] | None = None) -> None:
    parser = build_cli_parser(model_slug)
    args = parser.parse_args(cli_args)
    train_and_evaluate_model(
        model_slug=model_slug,
        mission=args.mission,
        cv_splits=args.cv_splits,
        random_state=args.random_state,
        compute_lomo=not args.skip_lomo,
        permutation_repeats=args.permutation_repeats,
    )
