"""End-to-end reproducible training orchestrator for Exoplantropy-v2.

Trains all 7 production classifiers on the identical host-star-grouped split,
evaluates the 3-GBDT Consensus Soft-Vote Ensemble (CatBoost + XGBoost + LightGBM),
fits the training-distribution OOD reference, builds `models/registry.json`,
and exports full benchmark JSON & evaluation figures under `reports/evaluation/`.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

import numpy as np
from sklearn.metrics import classification_report

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import (  # noqa: E402
    CONFUSION_MATRICES_DIR,
    EVALUATION_DIR,
    METRICS_DIR,
    MODEL_REGISTRY_PATH,
    PROVENANCE_PATH,
    ensure_output_directories,
    fit_ood_reference,
    load_combined_dataset,
)
from scripts.training_core import (  # noqa: E402
    ENSEMBLE_MEMBER_SLUGS,
    MODEL_DISPLAY_NAMES,
    compute_binary_metrics,
    compute_operating_thresholds,
    generate_evaluation_visuals,
    grouped_holdout_split,
    save_confusion_matrix_plot,
    train_and_evaluate_model,
)

MODEL_ORDER = (
    "logistic_regression",
    "lightgbm",
    "xgboost",
    "catboost",
    "gradient_boosting",
    "random_forest",
    "mlp",
)


def main() -> None:
    ensure_output_directories()

    print("=" * 76)
    print("EXOPLANTROPY-V2 — UNIFIED LEAK-FREE TRAINING & BENCHMARK SUITE")
    print("=" * 76)

    all_metrics: Dict[str, Dict[str, object]] = {}
    test_probas: Dict[str, np.ndarray] = {}
    oof_probas: Dict[str, np.ndarray] = {}
    y_test_ref: np.ndarray | None = None
    y_train_ref: np.ndarray | None = None

    for idx, slug in enumerate(MODEL_ORDER, 1):
        print(f"\n[{idx}/{len(MODEL_ORDER)}] Training {MODEL_DISPLAY_NAMES[slug]}...")
        _, metrics, y_test, test_proba, y_train, oof_proba = train_and_evaluate_model(
            model_slug=slug,
            mission="all",
            cv_splits=5,
            random_state=42,
            compute_lomo=True,
        )
        all_metrics[slug] = metrics
        test_probas[slug] = test_proba
        oof_probas[slug] = oof_proba
        y_test_ref = y_test
        y_train_ref = y_train

    assert y_test_ref is not None and y_train_ref is not None

    # Compute Consensus Ensemble (equal soft-vote across CatBoost + XGBoost + LightGBM)
    ens_test_proba = np.mean([test_probas[s] for s in ENSEMBLE_MEMBER_SLUGS], axis=0)
    ens_oof_proba = np.mean([oof_probas[s] for s in ENSEMBLE_MEMBER_SLUGS], axis=0)
    ens_thresholds = compute_operating_thresholds(y_train_ref, ens_oof_proba)
    ens_holdout = compute_binary_metrics(y_test_ref, ens_test_proba, threshold=0.5)
    for mode_key, t_cfg in ens_thresholds.items():
        m_th = compute_binary_metrics(y_test_ref, ens_test_proba, threshold=float(t_cfg["threshold"]))
        t_cfg["test_precision"] = round(float(m_th["precision"]), 4)
        t_cfg["test_recall"] = round(float(m_th["recall"]), 4)
        t_cfg["test_f1"] = round(float(m_th["f1"]), 4)

    # Per-mission breakdown for Consensus Ensemble
    dataset = load_combined_dataset(mission=None, vetted_only=True)
    train_idx, test_idx = grouped_holdout_split(dataset, n_splits=5, random_state=42)
    m_test = dataset.metadata["mission"].iloc[test_idx].reset_index(drop=True)
    ens_per_mission: Dict[str, Dict[str, object]] = {}
    for ms in ("KEPLER", "K2", "TESS"):
        mask = (m_test == ms).to_numpy()
        if mask.any():
            pm = compute_binary_metrics(y_test_ref[mask], ens_test_proba[mask])
            ens_per_mission[ms] = {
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

    ensemble_metrics: Dict[str, object] = {
        "model_slug": "consensus_ensemble",
        "model_name": "Consensus Ensemble (CatBoost+XGB+LGBM)",
        "members": list(ENSEMBLE_MEMBER_SLUGS),
        "weights": {s: round(1.0 / len(ENSEMBLE_MEMBER_SLUGS), 4) for s in ENSEMBLE_MEMBER_SLUGS},
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "accuracy": ens_holdout["accuracy"],
        "precision": ens_holdout["precision"],
        "recall": ens_holdout["recall"],
        "f1": ens_holdout["f1"],
        "roc_auc": ens_holdout["roc_auc"],
        "pr_auc": ens_holdout["pr_auc"],
        "brier_score": ens_holdout["brier_score"],
        "log_loss": ens_holdout["log_loss"],
        "ece": ens_holdout["ece"],
        "confusion_matrix": ens_holdout["confusion_matrix"],
        "classification_report": classification_report(
            y_test_ref,
            (ens_test_proba >= 0.5).astype(int),
            target_names=["false_positive", "confirmed"],
            output_dict=True,
        ),
        "per_mission": ens_per_mission,
        "operating_thresholds": ens_thresholds,
    }
    (METRICS_DIR / "consensus_ensemble.json").write_text(json.dumps(ensemble_metrics, indent=2), encoding="utf-8")
    save_confusion_matrix_plot(
        y_test_ref,
        (ens_test_proba >= 0.5).astype(int),
        CONFUSION_MATRICES_DIR / "consensus_ensemble.png",
        title=f"Consensus Ensemble — Grouped Hold-out (n={len(y_test_ref):,})",
        cmap="BuGn",
    )

    print(
        f"\n[Consensus Ensemble (CatBoost+XGB+LGBM)] "
        f"Acc={ensemble_metrics['accuracy']:.4f} | F1={ensemble_metrics['f1']:.4f} | "
        f"ROC-AUC={ensemble_metrics['roc_auc']:.4f} | PR-AUC={ensemble_metrics['pr_auc']:.4f} | "
        f"Brier={ensemble_metrics['brier_score']:.4f} | ECE={ensemble_metrics['ece']:.4f}"
    )

    # Fit OOD reference strictly on training features
    X_train = dataset.features.iloc[train_idx].reset_index(drop=True)
    ood_reference = fit_ood_reference(X_train)

    # Build model registry consumed by Flask backend
    provenance = json.loads(PROVENANCE_PATH.read_text(encoding="utf-8")) if PROVENANCE_PATH.exists() else {}
    registry = {
        "schema_version": "2.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_provenance_generated_at": provenance.get("generated_at_utc"),
        "ensemble": {
            "slug": "consensus_ensemble",
            "display_name": "Consensus Ensemble",
            "members": [MODEL_DISPLAY_NAMES[s] for s in ENSEMBLE_MEMBER_SLUGS],
            "member_slugs": list(ENSEMBLE_MEMBER_SLUGS),
            "operating_thresholds": ens_thresholds,
            "summary_metrics": {
                "accuracy": round(float(ensemble_metrics["accuracy"]), 4),
                "f1": round(float(ensemble_metrics["f1"]), 4),
                "roc_auc": round(float(ensemble_metrics["roc_auc"]), 4),
                "pr_auc": round(float(ensemble_metrics["pr_auc"]), 4),
                "brier_score": round(float(ensemble_metrics["brier_score"]), 4),
                "ece": round(float(ensemble_metrics["ece"]), 4),
            },
        },
        "models": {
            MODEL_DISPLAY_NAMES[slug]: {
                "slug": slug,
                "filename": f"{slug}.joblib",
                "metrics_file": f"{slug}.json",
                "confusion_matrix_file": f"{slug}.png",
                "feature_importance_file": f"{slug}.csv",
                "operating_thresholds": all_metrics[slug]["operating_thresholds"],
                "summary_metrics": {
                    "accuracy": round(float(all_metrics[slug]["accuracy"]), 4),
                    "precision": round(float(all_metrics[slug]["precision"]), 4),
                    "recall": round(float(all_metrics[slug]["recall"]), 4),
                    "f1": round(float(all_metrics[slug]["f1"]), 4),
                    "roc_auc": round(float(all_metrics[slug]["roc_auc"]), 4),
                    "pr_auc": round(float(all_metrics[slug]["pr_auc"]), 4),
                    "brier_score": round(float(all_metrics[slug]["brier_score"]), 4),
                    "ece": round(float(all_metrics[slug]["ece"]), 4),
                    "lomo_mean_roc_auc": (all_metrics[slug].get("lomo") or {}).get("mean_roc_auc"),
                },
            }
            for slug in ("catboost", "xgboost", "lightgbm", "gradient_boosting", "random_forest", "mlp", "logistic_regression")
        },
        "ood_reference": ood_reference,
    }
    MODEL_REGISTRY_PATH.write_text(json.dumps(registry, indent=2), encoding="utf-8")

    # Export summary benchmark JSON and publication figures
    benchmark_summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "consensus_ensemble": ensemble_metrics,
        "models": all_metrics,
    }
    (EVALUATION_DIR / "benchmark_summary.json").write_text(json.dumps(benchmark_summary, indent=2), encoding="utf-8")
    generate_evaluation_visuals(all_metrics, y_test_ref, test_probas, ensemble_metrics, ens_test_proba)

    print("\n" + "=" * 76)
    print(f"Saved model registry : {MODEL_REGISTRY_PATH}")
    print(f"Saved benchmark JSON : {EVALUATION_DIR / 'benchmark_summary.json'}")
    print(f"Saved eval figures   : {EVALUATION_DIR}")
    print("ALL 7 MODELS + CONSENSUS ENSEMBLE TRAINING COMPLETE!")
    print("=" * 76)


if __name__ == "__main__":
    main()
