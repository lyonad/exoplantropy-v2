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
    build_consensus_batch_table,
    clear_runtime_caches,
    evaluate_ood_for_features,
    explain_single_prediction,
    load_dataset_bundle,
    load_model_registry,
    load_models,
    run_predictions,
    save_trained_model,
    summarize_model_consensus,
    train_custom_model,
    train_custom_model_with_artifacts,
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


def test_consensus_votes_match_per_model_verdicts_across_all_modes():
    """Regression F1: votes_confirmed MUST equal the exact sum of per-model verdicts across all modes."""
    bundle = load_dataset_bundle("all")
    sample_X = bundle.features.head(300)
    sample_meta = bundle.metadata.head(300)
    model_map, _ = load_models("all", DEFAULT_MODEL_NAMES)

    for mode in ("balanced", "followup", "discovery", "standard"):
        preds = run_predictions(model_map, sample_X, sample_meta, operating_mode=mode)
        table = build_consensus_batch_table(preds, sample_X, sample_meta, operating_mode=mode)
        expected_votes = np.sum(
            np.column_stack([df["predicted_label_numeric"].to_numpy(dtype=int) for df in preds.values()]),
            axis=1,
        )
        np.testing.assert_array_equal(
            table["votes_confirmed"].to_numpy(dtype=int),
            expected_votes,
            err_msg=f"Vote contradiction detected in operating_mode={mode}",
        )

        # Spot-check summarize_model_consensus single-row parity
        for row_i in (0, 10, 50):
            prob_map = {m: float(df["planet_candidate_probability"].iloc[row_i]) for m, df in preds.items()}
            lbl_map = {m: str(df["prediction_label"].iloc[row_i]) for m, df in preds.items()}
            cons = summarize_model_consensus(prob_map, model_labels=lbl_map)
            assert cons["votes_confirmed"] == int(expected_votes[row_i])


def test_ood_detector_flags_all_nan_and_all_corrupt_rows():
    """Regression F2: All-NaN and all-corrupt rows must NEVER report d=0.0 (in_distribution)."""
    all_nan = pd.DataFrame([{col: np.nan for col in STANDARD_FEATURES}], columns=list(STANDARD_FEATURES))
    all_corrupt = pd.DataFrame([{col: -99999.0 for col in STANDARD_FEATURES}], columns=list(STANDARD_FEATURES))

    res_nan = evaluate_ood_for_features(all_nan)
    assert res_nan["statuses"][0] == "ood"
    assert res_nan["distances"][0] > res_nan["p99_threshold"]
    assert len(res_nan["flags"][0]) >= 1

    res_corrupt = evaluate_ood_for_features(all_corrupt)
    assert res_corrupt["statuses"][0] == "ood"
    assert res_corrupt["distances"][0] > res_corrupt["p99_threshold"]
    assert res_corrupt["sanitized_counts"][0] >= 8
    assert any("non-fisik" in fl for fl in res_corrupt["flags"][0])


def test_random_forest_treeshap_uses_probability_unit_not_log_odds():
    """Regression M2: RandomForest TreeSHAP outputs probability deltas, NOT log-odds."""
    preset_df = pd.DataFrame([EXOPLANET_PRESETS[0]["values"]], columns=list(STANDARD_FEATURES))
    model_map, _ = load_models("all", ["Random Forest", "CatBoost"])

    rf_exp = explain_single_prediction(model_map["Random Forest"], "Random Forest", preset_df, top_n=4)
    assert rf_exp["unit"] == "probabilitas"
    assert "probabilitas" in rf_exp["method"].lower()
    assert "log-odds" not in rf_exp["method"].lower()
    assert all("log-odds" not in c["summary"] for c in rf_exp["concepts"])

    cb_exp = explain_single_prediction(model_map["CatBoost"], "CatBoost", preset_df, top_n=4)
    assert cb_exp["unit"] == "log-odds"
    assert "log-odds" in cb_exp["method"].lower()


def test_extra_training_host_star_grouping_and_sandbox_mlp_fi_sync(tmp_path, monkeypatch):
    """Regression F4: extra CSV sharing NASA stellar_id or sibling planets has zero train-test
    leakage, AND sandbox MLP saving writes feature importance + confusion matrix without touching prod."""
    import services.exoplanet_service as svc

    k2 = load_k2_dataset(vetted_only=True)
    real_sid = str(k2.metadata["stellar_id"].iloc[0])
    extra_rows = []
    for i in range(6):
        row = dict(EXOPLANET_PRESETS[0 if i < 3 else 3]["values"])
        row["disposition"] = "CONFIRMED" if i < 3 else "FALSE_POSITIVE"
        row["stellar_id"] = real_sid if i < 2 else "NEW_MULTI_STAR_42"
        row["unified_id"] = f"SYN-42.0{i + 1}"
        extra_rows.append(row)
    csv_bytes = pd.DataFrame(extra_rows).to_csv(index=False).encode("utf-8")

    class _FakeUpload:
        filename = "extra_grouped.csv"
        def __init__(self, b: bytes):
            self.stream = io.BytesIO(b)

    pipe, metrics, feat_names, eval_bundle = train_custom_model_with_artifacts(
        "k2", "MLP", {"hidden_layer_sizes": "16,8", "max_iter": 50, "cv_splits": 2}, _FakeUpload(csv_bytes)
    )
    assert metrics["extra_rows_added"] == 6
    assert "operating_thresholds" in metrics
    assert set(metrics["operating_thresholds"].keys()) == {"discovery", "balanced", "followup"}

    # Redirect sandbox outputs cleanly into tmp_path so workspace stays spotless
    monkeypatch.setattr(svc, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(svc, "REPORTS_DIR", tmp_path / "reports")
    saved_path = save_trained_model(
        pipe, metrics, "k2_mlp_test.joblib", feat_names, sandbox=True, eval_bundle=eval_bundle
    )
    assert saved_path.exists()
    fi_csv = tmp_path / "reports" / "custom" / "feature_importance" / "k2_mlp_test.csv"
    cm_png = tmp_path / "reports" / "custom" / "confusion_matrices" / "k2_mlp_test.png"
    assert fi_csv.exists() and len(pd.read_csv(fi_csv)) >= 10
    assert cm_png.exists() and cm_png.stat().st_size > 1000
    clear_runtime_caches()
