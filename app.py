"""Flask web application for Exoplantropy-v2.

Exposes routes for:
  - `/`                : Scientific landing page & live catalog/ensemble overview
  - `/manual`          : Single-target scoring, presets, synchronized 2D orbit +
                         phase-folded light curve, OOD & physics checks, and local SHAP explanation
  - `/api/simulate`    : JSON endpoint for live transit curve/orbit preview
  - `/batch`           : Multi-model consensus batch scoring (bundled missions,
                         unvetted CANDIDATE triage, or tolerant CSV upload)
  - `/download/<token>`: CSV-injection-safe export from bounded TTL cache
  - `/search`          : Cached typo-tolerant candidate search across missions with
                         full astrophysical profile, cross-mission links & SHAP explanation
  - `/project`         : Model cards, grouped-CV/LOMO benchmarks, evaluation charts &
                         leak-free custom model retraining lab
  - `/about`           : Team Syntropy (UNNES & BINUS), BRIN mentorship & NASA credits
"""
from __future__ import annotations

import hmac
import io
import logging
import os
import secrets
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from flask import (
    Flask,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    send_from_directory,
    session,
    url_for,
)

from scripts.common import (
    CONFUSION_MATRICES_DIR,
    EVALUATION_DIR,
    FEATURE_IMPORTANCE_DIR,
    PHYSICAL_VALIDITY_BOUNDS,
)
from services.exoplanet_service import (
    DATASET_CONFIG,
    DATASET_LABELS,
    DATASET_LABEL_TO_KEY,
    DEFAULT_TOP_K,
    EXOPLANET_PRESETS,
    FEATURE_DESCRIPTIONS,
    FEATURE_DISPLAY_ORDER,
    OPERATING_MODE_INFO,
    UPLOAD_OPTION_LABEL,
    BoundedDownloadCache,
    available_models,
    build_consensus_batch_table,
    build_feature_percentiles,
    dataset_feature_statistics,
    default_models,
    evaluate_ood_for_features,
    evaluate_physical_plausibility,
    explain_single_prediction,
    generate_transit_simulation,
    get_cached_catalog_predictions,
    get_threshold_for_mode,
    load_benchmark_summary,
    load_data_provenance,
    load_dataset_bundle,
    load_metrics_for_models,
    load_model_registry,
    load_models,
    parse_safe_float,
    preprocess_uploaded_file_detailed,
    run_predictions,
    sanitize_dataframe_for_csv_export,
    save_trained_model,
    search_catalog_indices,
    summarize_model_consensus,
    train_custom_model,
    train_custom_model_with_artifacts,
)

_RETRAIN_LOCK = threading.Lock()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("exoplantropy.web")

TEAM_MEMBERS: List[Dict[str, str]] = [
    {
        "name": "Muhammad Khoirul Ihsan",
        "role": "Universitas Negeri Semarang",
        "photo": "img/team/member_1.jpg",
        "linkedin": "https://www.linkedin.com/in/Khoirul-ihsan-syntropy/",
    },
    {
        "name": "Riski Yuniar Pratama",
        "role": "Universitas Negeri Semarang",
        "photo": "img/team/member_2.jpg",
        "linkedin": "https://www.linkedin.com/in/riski-yuniar-pratama/",
    },
    {
        "name": "Lyon Ambrosio Djuanda",
        "role": "Universitas Negeri Semarang",
        "photo": "img/team/member_3.jpeg",
        "linkedin": "https://www.linkedin.com/in/lyon-ambrosio-djuanda/",
    },
    {
        "name": "Fikri Achmad Fadilah",
        "role": "Universitas Negeri Semarang",
        "photo": "img/team/member_4.jpg",
        "linkedin": "https://www.linkedin.com/in/fikri-achmad-fadilah/",
    },
    {
        "name": "Sayyid Muhammad Muslim As'ad Sunarko",
        "role": "Universitas Bina Nusantara",
        "photo": "img/team/member_5.jpg",
        "linkedin": "https://www.linkedin.com/in/sayyid-muhammad/",
    },
    {
        "name": "Muhammad Dany Hidayat",
        "role": "Universitas Negeri Semarang",
        "photo": "img/team/member_6.jpg",
        "linkedin": "https://www.linkedin.com/in/muhammad-dany-hidayat-740091385/",
    },
]

SUPERVISORS: List[Dict[str, str]] = [
    {
        "name": "Badan Riset dan Inovasi Nasional (BRIN)",
        "title": "Pembimbing & Mitra Riset Antariksa",
        "intro": (
            "Pusat Riset Antariksa BRIN berperan penting dalam mengarahkan metodologi ilmiah, "
            "validasi astrofisika fotometri transit, serta ketelitian interpretasi kandidat eksoplanet pada ExoPlanTropy."
        ),
        "photo": "img/partners/supervisor_brin.webp",
        "linkedin": "https://www.brin.go.id/",
    }
]

THANKS_TO: List[Dict[str, str]] = [
    {
        "name": "Sesi Diskusi Riset bersama BRIN",
        "photo": "img/partners/brin.jpg",
        "link": "https://www.brin.go.id/",
        "caption": "Badan Riset dan Inovasi Nasional | Pusat Riset Antariksa",
        "thanks": (
            "Terima kasih sebesar-besarnya kepada Prof. Thomas Djamaluddin dan Bapak Immanuel Sungging Mumpuni "
            "atas bimbingan mendalam mengenai fisika transit dan pemaknaan katalog eksoplanet."
        ),
    },
    {
        "name": "Sesi Pendampingan NASA Space Apps",
        "photo": "img/partners/nasa.jpg",
        "link": "https://www.nasa.gov/",
        "caption": "NASA International Space Apps Challenge & Arsip Terbuka NExScI",
        "thanks": (
            "Terima kasih kepada Bapak Irwan Prabowo atas masukan berharga dalam menyajikan data sains "
            "eksoplanet NASA agar jernih, interaktif, dan mudah diakses oleh peneliti maupun publik."
        ),
    },
]


def _pick_explanation_model(model_map: Dict[str, object]) -> tuple[str, object] | tuple[None, None]:
    for preferred in ("CatBoost", "LightGBM", "XGBoost", "Gradient Boosting", "Random Forest", "Logistic Regression", "MLP"):
        if preferred in model_map:
            return preferred, model_map[preferred]
    if model_map:
        name = next(iter(model_map))
        return name, model_map[name]
    return None, None


def create_app() -> Flask:
    app = Flask(__name__)
    env_secret = os.environ.get("FLASK_SECRET_KEY", "").strip()
    if env_secret:
        app.secret_key = env_secret
    else:
        app.secret_key = secrets.token_hex(32)
        if not os.environ.get("PYTEST_CURRENT_TEST"):
            logger.warning(
                "FLASK_SECRET_KEY tidak disetel; memakai kunci acak sementara per proses "
                "(setel FLASK_SECRET_KEY untuk deployment produksi/multi-worker)."
            )
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload guard
    app.config["TEMPLATES_AUTO_RELOAD"] = True
    download_cache = BoundedDownloadCache(max_items=16, ttl_seconds=1800)
    app.config["DOWNLOAD_CACHE"] = download_cache

    @app.after_request
    def apply_security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        return response

    @app.errorhandler(413)
    def handle_file_too_large(_error):
        flash("Ukuran berkas yang diunggah melebihi batas maksimum 16 MB.", "error")
        return redirect(request.referrer or url_for("batch"))

    def _asset_version(rel_path: str) -> str:
        try:
            return str(int((Path(app.static_folder or "static") / rel_path).stat().st_mtime))
        except OSError:
            return "1"

    @app.context_processor
    def inject_globals():
        return {
            "dataset_labels": DATASET_LABELS,
            "dataset_label_to_key": DATASET_LABEL_TO_KEY,
            "dataset_options": [
                {"key": key, "label": str(cfg["label"])}
                for key, cfg in DATASET_CONFIG.items()
            ],
            "default_dataset_key": "all",
            "upload_option_label": UPLOAD_OPTION_LABEL,
            "operating_modes": OPERATING_MODE_INFO,
            "active_path": request.path,
            "asset_version": _asset_version,
        }

    def _resolve_dataset_key(raw_key: str | None) -> str:
        if not raw_key:
            return "all"
        cleaned = raw_key.strip().lower()
        if cleaned in DATASET_CONFIG:
            return cleaned
        if raw_key in DATASET_LABEL_TO_KEY:
            return DATASET_LABEL_TO_KEY[raw_key]
        return "all"

    def _resolve_operating_mode(raw_mode: str | None) -> str:
        mode = (raw_mode or "balanced").strip().lower()
        return mode if mode in OPERATING_MODE_INFO else "balanced"

    @app.route("/reports/eval/<path:filename>")
    def serve_eval_report(filename: str):
        safe_name = Path(filename).name
        if not safe_name.lower().endswith(".png"):
            abort(404)
        return send_from_directory(EVALUATION_DIR, safe_name)

    @app.route("/reports/cm/<path:filename>")
    def serve_confusion_matrix(filename: str):
        safe_name = Path(filename).name
        if not safe_name.lower().endswith(".png"):
            abort(404)
        return send_from_directory(CONFUSION_MATRICES_DIR, safe_name)

    @app.route("/")
    def index():
        dataset_key = _resolve_dataset_key(request.args.get("dataset"))
        registry = load_model_registry()
        provenance = load_data_provenance()
        models = available_models(dataset_key)
        return render_template(
            "index.html",
            dataset_key=dataset_key,
            dataset_label=DATASET_CONFIG[dataset_key]["label"],
            model_count=len(models),
            ensemble_summary=registry.get("ensemble", {}).get("summary_metrics", {}),
            provenance=provenance,
            presets=EXOPLANET_PRESETS,
            feature_descriptions=FEATURE_DESCRIPTIONS.get(dataset_key, {}),
            feature_order=FEATURE_DISPLAY_ORDER.get(dataset_key, ()),
        )

    @app.route("/about")
    def about():
        return render_template(
            "about.html",
            team_members=TEAM_MEMBERS,
            supervisors=SUPERVISORS,
            thanks_to=THANKS_TO,
        )

    @app.route("/api/simulate", methods=["POST"])
    def api_simulate():
        """Return live physical transit light-curve & orbital geometry JSON."""
        payload = request.get_json(silent=True) or {}
        dataset_key = _resolve_dataset_key(payload.get("dataset_key"))
        raw_values = payload.get("features") if isinstance(payload.get("features"), dict) else payload
        try:
            stats = dataset_feature_statistics(dataset_key)
            cleaned: Dict[str, float] = {}
            for feat in FEATURE_DISPLAY_ORDER[dataset_key]:
                low, high = PHYSICAL_VALIDITY_BOUNDS.get(feat, (None, None))
                cleaned[feat] = parse_safe_float(
                    raw_values.get(feat),
                    feat,
                    default=float(stats.loc[feat, "median"]),
                    min_value=low,
                    max_value=high,
                )
            sim = generate_transit_simulation(dataset_key, cleaned, stats)
            warnings_list = evaluate_physical_plausibility(cleaned)
            return jsonify({"ok": True, "transit_data": sim, "physics_warnings": warnings_list})
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception as exc:  # pragma: no cover
            logger.exception("Live simulation error: %s", exc)
            return jsonify({"ok": False, "error": "Gagal menghitung simulasi transit."}), 500

    @app.route("/manual", methods=["GET", "POST"])
    def manual():
        dataset_key = _resolve_dataset_key(
            request.form.get("dataset_key") or request.args.get("dataset")
        )
        operating_mode = _resolve_operating_mode(
            request.form.get("operating_mode") or request.args.get("mode")
        )
        stats = dataset_feature_statistics(dataset_key)
        ordered_features = [f for f in FEATURE_DISPLAY_ORDER[dataset_key] if f in stats.index]
        stats = stats.loc[ordered_features]
        desc_map = FEATURE_DESCRIPTIONS.get(dataset_key, {})

        feature_list = [
            {
                "name": feat,
                "median": float(stats.loc[feat, "median"]),
                "std": float(stats.loc[feat, "std"]),
                "p05": float(stats.loc[feat, "p05"]),
                "p95": float(stats.loc[feat, "p95"]),
                "min_bound": PHYSICAL_VALIDITY_BOUNDS.get(feat, (None, None))[0],
                "max_bound": PHYSICAL_VALIDITY_BOUNDS.get(feat, (None, None))[1],
                "description": desc_map.get(feat, feat),
            }
            for feat in ordered_features
        ]

        # Precompute reference stats for all 4 mission catalogs so changing baseline updates live client-side
        all_dataset_stats: Dict[str, Dict[str, Dict[str, float]]] = {}
        for dkey in DATASET_CONFIG:
            dstats = dataset_feature_statistics(dkey)
            all_dataset_stats[dkey] = {
                feat: {
                    "median": round(float(dstats.loc[feat, "median"]), 6),
                    "p05": round(float(dstats.loc[feat, "p05"]), 6),
                    "p95": round(float(dstats.loc[feat, "p95"]), 6),
                }
                for feat in ordered_features
                if feat in dstats.index
            }

        models_available = list(available_models(dataset_key))
        raw_selection = (
            request.form.getlist("models")
            if request.method == "POST"
            else request.args.getlist("models")
        )
        selected_models = [name for name in raw_selection if name in models_available]
        if not selected_models:
            if request.method == "POST" and request.form.get("_models_submitted") == "1":
                flash(
                    "Minimal 1 model wajib dipilih untuk klasifikasi; sistem menggunakan seluruh model bawaan.",
                    "info",
                )
            selected_models = list(default_models(dataset_key))

        prediction_results: List[Dict[str, object]] | None = None
        consensus_summary: Dict[str, Any] | None = None
        ood_summary: Dict[str, Any] | None = None
        physics_warnings: List[Dict[str, str]] = []
        local_explanation: Dict[str, Any] | None = None
        missing_models: List[str] = []

        # Always keep concrete numeric defaults for all 10 features (never partial on POST error!)
        manual_inputs: Dict[str, float] = {f["name"]: f["median"] for f in feature_list}
        input_display_values: Dict[str, str] = {
            f["name"]: f"{f['median']:.6g}" for f in feature_list
        }
        missing_input_features: List[str] = []

        if request.method == "POST":
            ml_inputs: Dict[str, float] = dict(manual_inputs)
            # First snapshot all submitted strings so validation failure keeps user's form state intact
            for feat in ordered_features:
                form_key = f"feature_{feat}"
                if form_key in request.form:
                    input_display_values[feat] = request.form.get(form_key, "").strip()

            try:
                for feat in ordered_features:
                    form_key = f"feature_{feat}"
                    low, high = PHYSICAL_VALIDITY_BOUNDS.get(feat, (None, None))
                    if form_key in request.form:
                        raw_str = request.form.get(form_key, "").strip()
                        if raw_str == "":
                            # Explicitly unobserved parameter: preserve NaN for vetted training pipeline imputer
                            # (eliminates /search -> /manual train-serve skew!)
                            ml_inputs[feat] = float("nan")
                            missing_input_features.append(feat)
                            input_display_values[feat] = ""
                            continue
                        val = parse_safe_float(
                            raw_str,
                            feat,
                            min_value=low,
                            max_value=high,
                        )
                        ml_inputs[feat] = val
                        manual_inputs[feat] = val
                        input_display_values[feat] = raw_str
                    else:
                        # Programmatic POST omitting feature fields falls back to catalog median
                        med_val = float(stats.loc[feat, "median"])
                        ml_inputs[feat] = med_val
                        manual_inputs[feat] = med_val
                        input_display_values[feat] = f"{med_val:.6g}"

                model_map, missing = load_models(dataset_key, selected_models)
                missing_models = [name for name, _ in missing]
                if not model_map:
                    flash("Tidak ada model yang berhasil dimuat. Periksa artefak di folder models/.", "error")
                else:
                    manual_df = pd.DataFrame([ml_inputs], columns=ordered_features)
                    predictions = run_predictions(model_map, manual_df, operating_mode=operating_mode)
                    prediction_results = []
                    prob_by_model: Dict[str, float] = {}
                    label_by_model: Dict[str, str] = {}
                    thresh_by_model: Dict[str, float] = {}
                    for model_name, df in predictions.items():
                        row = df.iloc[0]
                        prob = float(row["planet_candidate_probability"])
                        lbl = str(row["prediction_label"])
                        th = float(row["decision_threshold"])
                        prob_by_model[model_name] = prob
                        label_by_model[model_name] = lbl
                        thresh_by_model[model_name] = th
                        prediction_results.append({
                            "model": model_name,
                            "probability": prob,
                            "threshold": th,
                            "label": lbl,
                        })
                    prediction_results.sort(key=lambda item: float(item["probability"]), reverse=True)

                    ens_threshold = get_threshold_for_mode(operating_mode)
                    consensus_summary = summarize_model_consensus(
                        prob_by_model,
                        threshold=ens_threshold,
                        model_thresholds=thresh_by_model,
                        model_labels=label_by_model,
                    )

                    ood_res = evaluate_ood_for_features(manual_df)
                    ood_summary = {
                        "status": ood_res["statuses"][0],
                        "distance": round(float(ood_res["distances"][0]), 2),
                        "p95_threshold": ood_res["p95_threshold"],
                        "p99_threshold": ood_res["p99_threshold"],
                        "flags": ood_res["flags"][0],
                        "missing_count": int(ood_res["missing_counts"][0]),
                        "sanitized_count": int(ood_res["sanitized_counts"][0]),
                    }
                    physics_warnings = evaluate_physical_plausibility(ml_inputs)

                    exp_name, exp_pipe = _pick_explanation_model(model_map)
                    if exp_name and exp_pipe is not None:
                        local_explanation = explain_single_prediction(exp_pipe, exp_name, manual_df, top_n=6)
            except ValueError as exc:
                flash(str(exc), "error")
            except Exception as exc:  # pragma: no cover
                logger.exception("Manual prediction failed: %s", exc)
                flash("Terjadi kesalahan saat menjalankan prediksi. Periksa kembali nilai masukan.", "error")
        else:
            # Hydrate GET query parameters cleanly (including explicit unobserved NASA fields from /search!)
            raw_missing_param = request.args.get("missing_features", "").strip()
            explicit_missing = {
                tok.strip() for tok in raw_missing_param.split(",") if tok.strip() in ordered_features
            }
            for feat in ordered_features:
                if feat in explicit_missing:
                    input_display_values[feat] = ""
                    missing_input_features.append(feat)
                    continue
                q_val = request.args.get(f"feature_{feat}")
                if q_val is not None and q_val.strip() != "":
                    input_display_values[feat] = q_val.strip()
                    try:
                        parsed_q = float(q_val.strip())
                        if np.isfinite(parsed_q):
                            manual_inputs[feat] = parsed_q
                    except ValueError:
                        pass

        return render_template(
            "manual.html",
            dataset_key=dataset_key,
            dataset_label=DATASET_CONFIG[dataset_key]["label"],
            operating_mode=operating_mode,
            features=feature_list,
            input_values=manual_inputs,
            input_display_values=input_display_values,
            missing_input_features=missing_input_features,
            all_dataset_stats=all_dataset_stats,
            presets=EXOPLANET_PRESETS,
            models=models_available,
            selected_models=selected_models,
            predictions=prediction_results,
            consensus=consensus_summary,
            ood=ood_summary,
            physics_warnings=physics_warnings,
            explanation=local_explanation,
            missing_models=missing_models,
        )

    @app.route("/batch", methods=["GET", "POST"])
    def batch():
        dataset_key = _resolve_dataset_key(
            request.form.get("dataset_key") or request.args.get("dataset")
        )
        operating_mode = _resolve_operating_mode(
            request.form.get("operating_mode") or request.args.get("mode")
        )
        candidates_only = request.form.get("candidates_only") == "1"
        data_source = request.form.get("data_source", "bundled")
        if data_source not in {"bundled", "upload"}:
            data_source = "bundled"
        depth_unit_mode = (request.form.get("depth_unit_mode") or "auto").strip().lower()
        if depth_unit_mode not in {"auto", "ppm", "percent"}:
            depth_unit_mode = "auto"

        feature_descriptions = FEATURE_DESCRIPTIONS.get(dataset_key, {})
        feature_order = FEATURE_DISPLAY_ORDER.get(dataset_key, ())
        models_available = list(available_models(dataset_key))
        raw_selection = request.form.getlist("models")
        selected_models = [name for name in raw_selection if name in models_available]
        if not selected_models:
            if request.method == "POST" and request.form.get("_models_submitted") == "1":
                flash(
                    "Minimal 1 model wajib dipilih untuk batch; sistem menggunakan seluruh model bawaan.",
                    "info",
                )
            selected_models = list(default_models(dataset_key))

        top_k_raw = request.form.get("top_k")
        if top_k_raw is None or top_k_raw.strip() == "":
            top_k_limit: int | None = DEFAULT_TOP_K
            top_k_input_value = DEFAULT_TOP_K
        else:
            try:
                parsed_top_k = int(float(top_k_raw))
            except (TypeError, ValueError):
                parsed_top_k = DEFAULT_TOP_K
            if parsed_top_k <= 0:
                top_k_limit = None
                top_k_input_value = 0
            else:
                top_k_limit = min(parsed_top_k, 500)
                top_k_input_value = top_k_limit

        consensus_rows: List[Dict[str, Any]] | None = None
        batch_stats: Dict[str, Any] | None = None
        upload_report: Dict[str, Any] | None = None
        missing_models: List[str] = []
        download_token: str | None = None

        if request.method == "POST":
            try:
                if data_source == "bundled":
                    bundle = load_dataset_bundle(dataset_key)
                    predictions, missing = get_cached_catalog_predictions(
                        dataset_key, selected_models, operating_mode=operating_mode
                    )
                    missing_models = [name for name, _ in missing]
                    features = bundle.features
                    metadata = bundle.metadata

                    # Optional astronomical filter: score & rank ONLY unvetted NASA CANDIDATEs
                    if candidates_only and metadata is not None and "disposition" in metadata.columns:
                        cand_mask = metadata["disposition"].astype(str).str.upper() == "CANDIDATE"
                        features = features.loc[cand_mask]
                        metadata = metadata.loc[cand_mask]
                        predictions = {m: df.loc[cand_mask] for m, df in predictions.items()}
                else:
                    uploaded_file = request.files.get("data_file")
                    features, metadata, upload_report = preprocess_uploaded_file_detailed(
                        uploaded_file, dataset_key, depth_unit_mode=depth_unit_mode
                    )
                    # Honor candidates_only on uploaded CSVs too whenever disposition column exists!
                    if candidates_only:
                        if metadata is not None and "disposition" in metadata.columns:
                            disp_up = metadata["disposition"].astype(str).str.strip().str.upper()
                            cand_mask = disp_up.isin({"CANDIDATE", "PC", "APC", "CANDIDATES"})
                            features = features.loc[cand_mask]
                            metadata = metadata.loc[cand_mask]
                            upload_report["unit_notes"].append(
                                f"Filter 'CANDIDATE only' diterapkan pada CSV unggahan ({int(cand_mask.sum()):,} dari {len(cand_mask):,} baris lolos)."
                            )
                        else:
                            upload_report["unit_notes"].append(
                                "Catatan: Filter 'CANDIDATE only' dicentang tetapi CSV unggahan tidak memiliki kolom `disposition`, sehingga seluruh baris tetap dinilai."
                            )

                    model_map, missing = load_models(dataset_key, selected_models)
                    missing_models = [name for name, _ in missing]
                    predictions = (
                        run_predictions(model_map, features, metadata, operating_mode=operating_mode)
                        if (model_map and not features.empty)
                        else {}
                    )

                if features.empty:
                    flash("Tidak ada baris yang memenuhi filter katalog yang dipilih.", "info")
                elif not predictions:
                    flash("Tidak ada model yang tersedia untuk prediksi batch.", "error")
                else:
                    consensus_df = build_consensus_batch_table(
                        predictions, features, metadata, operating_mode=operating_mode
                    )
                    consensus_df = consensus_df.sort_values("consensus_probability", ascending=False)
                    consensus_df.insert(0, "rank", range(1, len(consensus_df) + 1))

                    total_rows = int(len(consensus_df))
                    n_confirmed = int((consensus_df["consensus_label"] == "confirmed").sum())
                    n_ood = int((consensus_df["ood_status"] == "ood").sum())
                    n_low_agree = int((consensus_df["agreement"] == "low").sum())
                    batch_stats = {
                        "total_rows": total_rows,
                        "predicted_confirmed": n_confirmed,
                        "predicted_fp": total_rows - n_confirmed,
                        "ood_count": n_ood,
                        "disagreement_count": n_low_agree,
                        "threshold_used": get_threshold_for_mode(operating_mode),
                        "display_capped": top_k_limit is None and total_rows > 250,
                    }

                    # Cap rendered HTML rows to keep browser responsive; full dataset is in CSV export!
                    display_limit = top_k_limit if top_k_limit is not None else min(total_rows, 250)
                    consensus_rows = consensus_df.head(display_limit).fillna("").to_dict(orient="records")

                    # Sanitize against CSV/Excel formula injection before caching for export
                    safe_export_df = sanitize_dataframe_for_csv_export(consensus_df)
                    csv_bytes = safe_export_df.to_csv(index=False).encode("utf-8")
                    ts = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
                    token = f"exoplantropy_{dataset_key}_{ts}_{secrets.token_hex(4)}"
                    download_cache.put(token, csv_bytes, f"{token}.csv")
                    download_token = token
            except ValueError as exc:
                flash(str(exc), "error")
            except Exception as exc:  # pragma: no cover
                logger.exception("Batch prediction failed: %s", exc)
                flash("Prediksi batch gagal diproses. Pastikan format berkas dan kolom valid.", "error")

        return render_template(
            "batch.html",
            dataset_key=dataset_key,
            dataset_label=DATASET_CONFIG[dataset_key]["label"],
            operating_mode=operating_mode,
            candidates_only=candidates_only,
            depth_unit_mode=depth_unit_mode,
            models=models_available,
            selected_models=selected_models,
            data_source=data_source,
            top_k=top_k_limit,
            top_k_input_value=top_k_input_value,
            consensus_rows=consensus_rows,
            batch_stats=batch_stats,
            upload_report=upload_report,
            missing_models=missing_models,
            download_token=download_token,
            feature_descriptions=feature_descriptions,
            feature_order=feature_order,
        )

    @app.route("/download/<token>")
    def download_predictions(token: str):
        entry = download_cache.get(token, pop=False)
        if entry is None:
            flash("File unduhan tidak ditemukan atau sudah kedaluwarsa.", "error")
            return redirect(url_for("batch"))
        payload, filename = entry
        return send_file(
            io.BytesIO(payload),
            as_attachment=True,
            download_name=filename,
            mimetype="text/csv; charset=utf-8",
        )

    @app.route("/search", methods=["GET", "POST"])
    def search():
        dataset_key = _resolve_dataset_key(
            request.form.get("dataset_key") or request.args.get("dataset")
        )
        operating_mode = _resolve_operating_mode(
            request.form.get("operating_mode") or request.args.get("mode")
        )
        query = (request.form.get("query") or request.args.get("q") or "").strip()
        models_available = list(available_models(dataset_key))
        raw_selection = (
            request.form.getlist("models")
            if request.method == "POST"
            else request.args.getlist("models")
        )
        selected_models = [name for name in raw_selection if name in models_available]
        if not selected_models:
            if request.method == "POST" and request.form.get("_models_submitted") == "1":
                flash(
                    "Minimal 1 model wajib dipilih; sistem menggunakan seluruh model bawaan.",
                    "info",
                )
            selected_models = list(default_models(dataset_key))

        matched_candidates: List[Dict[str, Any]] | None = None
        spotlight: Dict[str, Any] | None = None
        match_mode: str = "none"

        if query:
            try:
                bundle = load_dataset_bundle(dataset_key)
                if bundle.metadata is None:
                    flash("Metadata katalog tidak tersedia.", "error")
                else:
                    hit_positions, match_mode = search_catalog_indices(bundle.metadata, query, max_results=12)
                    if not hit_positions:
                        flash(
                            f"Target '{query}' tidak ditemukan di {DATASET_CONFIG[dataset_key]['label']}. "
                            "Coba pilih 'All Missions Unified' atau gunakan nama seperti Kepler-22 b, K00752.01, TOI 700, atau K2-18 b.",
                            "info",
                        )
                    else:
                        predictions, _ = get_cached_catalog_predictions(
                            dataset_key, selected_models, operating_mode=operating_mode
                        )
                        if not predictions:
                            flash("Model belum tersedia untuk katalog ini.", "error")
                        else:
                            hit_index_labels = bundle.features.index[hit_positions]
                            sub_features = bundle.features.loc[hit_index_labels]
                            ood_res = evaluate_ood_for_features(sub_features)
                            ens_threshold = get_threshold_for_mode(operating_mode)

                            matched_candidates = []
                            for local_i, idx_label in enumerate(hit_index_labels):
                                meta_row = bundle.metadata.loc[idx_label]
                                feat_row = bundle.features.loc[idx_label]
                                per_model = []
                                prob_map: Dict[str, float] = {}
                                label_map: Dict[str, str] = {}
                                thresh_map: Dict[str, float] = {}
                                for mname, df_pred in predictions.items():
                                    prow = df_pred.loc[idx_label]
                                    prob = float(prow["planet_candidate_probability"])
                                    lbl = str(prow["prediction_label"])
                                    th = float(prow["decision_threshold"])
                                    prob_map[mname] = prob
                                    label_map[mname] = lbl
                                    thresh_map[mname] = th
                                    per_model.append({
                                        "model": mname,
                                        "probability": prob,
                                        "threshold": th,
                                        "label": lbl,
                                    })
                                per_model.sort(key=lambda r: r["probability"], reverse=True)
                                consensus = summarize_model_consensus(
                                    prob_map,
                                    threshold=ens_threshold,
                                    model_thresholds=thresh_map,
                                    model_labels=label_map,
                                )

                                cross_raw = str(meta_row.get("cross_mission_ids", "") or "").strip()
                                cross_links = []
                                if cross_raw and cross_raw.lower() != "nan":
                                    for item in cross_raw.split("|"):
                                        part = item.strip()
                                        if ":" in part:
                                            cm_mission, cm_id = part.split(":", 1)
                                            cross_links.append({"mission": cm_mission.strip(), "id": cm_id.strip()})

                                alt_raw = str(meta_row.get("alt_names", "") or "").strip()
                                alt_list = [a.strip() for a in alt_raw.split("|") if a.strip() and a.strip().lower() != "nan"]

                                card = {
                                    "unified_id": str(meta_row.get("unified_id", "")),
                                    "stellar_id": str(meta_row.get("stellar_id", "")),
                                    "mission": str(meta_row.get("mission", "")),
                                    "disposition": str(meta_row.get("disposition", "")),
                                    "star_group_id": str(meta_row.get("star_group_id", "")),
                                    "ra_deg": None if pd.isna(meta_row.get("ra_deg")) else round(float(meta_row.get("ra_deg")), 5),
                                    "dec_deg": None if pd.isna(meta_row.get("dec_deg")) else round(float(meta_row.get("dec_deg")), 5),
                                    "alt_names": alt_list,
                                    "cross_links": cross_links,
                                    "consensus": consensus,
                                    "per_model": per_model,
                                    "ood": {
                                        "status": ood_res["statuses"][local_i],
                                        "distance": round(float(ood_res["distances"][local_i]), 2),
                                        "flags": ood_res["flags"][local_i],
                                        "missing_count": int(ood_res["missing_counts"][local_i]),
                                        "sanitized_count": int(ood_res["sanitized_counts"][local_i]),
                                    },
                                    "physics_warnings": evaluate_physical_plausibility(feat_row.to_dict()),
                                    "feature_profile": build_feature_percentiles(feat_row, bundle.features),
                                }
                                matched_candidates.append(card)

                            # Build local SHAP explanation for the top matched candidate (spotlight)
                            spotlight = matched_candidates[0]
                            top_df = bundle.features.loc[[hit_index_labels[0]]]
                            loaded_map, _ = load_models(dataset_key, selected_models)
                            exp_name, exp_pipe = _pick_explanation_model(loaded_map)
                            if exp_name and exp_pipe is not None:
                                spotlight["explanation"] = explain_single_prediction(exp_pipe, exp_name, top_df, top_n=6)
            except Exception as exc:  # pragma: no cover
                logger.exception("Search failed: %s", exc)
                flash("Pencarian gagal diproses. Silakan coba kata kunci lain.", "error")

        return render_template(
            "search.html",
            dataset_key=dataset_key,
            dataset_label=DATASET_CONFIG[dataset_key]["label"],
            operating_mode=operating_mode,
            query=query,
            match_mode=match_mode,
            candidates=matched_candidates,
            spotlight=spotlight,
            models=models_available,
            selected_models=selected_models,
            feature_descriptions=FEATURE_DESCRIPTIONS.get(dataset_key, {}),
        )

    @app.route("/project", methods=["GET", "POST"])
    def project():
        dataset_key = _resolve_dataset_key(
            request.form.get("dataset_key") or request.args.get("dataset")
        )
        algorithm = request.form.get("algorithm", "Random Forest")
        retrain_metrics = None
        saved_filename = None
        saved_location = None
        missing_models: List[str] = []
        http_status = 200

        web_retrain_enabled = os.environ.get("EXOPLANTROPY_ALLOW_WEB_RETRAIN", "0").strip() == "1"
        prod_overwrite_enabled = os.environ.get("EXOPLANTROPY_ALLOW_PROD_OVERWRITE", "0").strip() == "1"
        expected_admin_token = os.environ.get("EXOPLANTROPY_ADMIN_TOKEN", "").strip()
        csrf_token = session.setdefault("_csrf_token", secrets.token_hex(24))

        if request.method == "POST":
            form_csrf = (request.form.get("csrf_token") or "").strip()
            form_admin_token = (request.form.get("admin_token") or "").strip()
            save_target = (request.form.get("save_target") or "sandbox").strip().lower()

            if not web_retrain_enabled:
                flash(
                    "Pelatihan ulang melalui web dinonaktifkan secara default demi keamanan artefak produksi. "
                    "Setel EXOPLANTROPY_ALLOW_WEB_RETRAIN=1 pada lingkungan lokal terpercaya untuk mengaktifkan Lab Retraining.",
                    "error",
                )
                http_status = 403
            elif not form_csrf or not hmac.compare_digest(form_csrf, str(csrf_token)):
                flash("Token keamanan sesi (CSRF) tidak valid atau kedaluwarsa. Muat ulang halaman lalu coba lagi.", "error")
                http_status = 403
            elif expected_admin_token and not hmac.compare_digest(form_admin_token, expected_admin_token):
                flash("Token administrator retraining tidak valid.", "error")
                http_status = 403
            elif save_target == "production" and not prod_overwrite_enabled:
                flash(
                    "Penimpaan artefak produksi dikunci (EXOPLANTROPY_ALLOW_PROD_OVERWRITE=0). "
                    "Pilih mode Sandbox agar artefak produksi tetap aman.",
                    "error",
                )
                http_status = 403
            elif save_target == "production" and dataset_key != "all":
                flash(
                    "Model produksi bersifat lintas misi (All Missions). Dataset satu misi hanya boleh disimpan ke mode Sandbox.",
                    "error",
                )
                http_status = 400
            elif not _RETRAIN_LOCK.acquire(blocking=False):
                flash("Proses pelatihan ulang lain sedang berjalan. Tunggu hingga selesai sebelum mengirim ulang.", "error")
                http_status = 429
            else:
                try:
                    algorithm_lower = algorithm.lower()
                    # Cap web-triggered compute budget to prevent accidental/malicious CPU DoS
                    def _bounded_str_int(raw_v: str, default: int, lo: int, hi: int) -> str:
                        try:
                            val = int(float(raw_v))
                        except (TypeError, ValueError):
                            val = default
                        return str(max(lo, min(hi, val)))

                    params: Dict[str, object] = {
                        "cv_splits": _bounded_str_int(request.form.get("cv_splits", "5"), 5, 2, 5),
                        "random_state": request.form.get("random_state", "42"),
                    }
                    if algorithm_lower == "random forest":
                        params.update({
                            "n_estimators": _bounded_str_int(request.form.get("n_estimators", "300"), 300, 50, 400),
                            "max_depth": request.form.get("max_depth", "22"),
                            "min_samples_split": request.form.get("min_samples_split", "4"),
                            "min_samples_leaf": request.form.get("min_samples_leaf", "2"),
                        })
                    elif algorithm_lower == "gradient boosting":
                        params.update({
                            "n_estimators": _bounded_str_int(request.form.get("n_estimators", "250"), 250, 50, 400),
                            "learning_rate": request.form.get("learning_rate", "0.05"),
                            "max_depth": request.form.get("max_depth", "4"),
                            "subsample": request.form.get("subsample", "0.85"),
                        })
                    elif algorithm_lower == "mlp":
                        params.update({
                            "hidden_layer_sizes": request.form.get("hidden_layer_sizes", "128,64,32"),
                            "activation": request.form.get("activation", "relu"),
                            "alpha": request.form.get("alpha", "0.001"),
                            "learning_rate_init": request.form.get("learning_rate_init", "0.001"),
                            "max_iter": _bounded_str_int(request.form.get("max_iter", "200"), 200, 50, 250),
                        })
                    else:
                        flash("Algoritme tidak dikenal untuk pelatihan ulang manual.", "error")
                        algorithm_lower = ""

                    if algorithm_lower:
                        extra_file = request.files.get("extra_training")
                        if extra_file and extra_file.filename == "":
                            extra_file = None
                        try:
                            pipeline, retrain_metrics, feature_names, eval_bundle = train_custom_model_with_artifacts(
                                dataset_key, algorithm, params, extra_file
                            )
                            model_files: Dict[str, str] = DATASET_CONFIG[dataset_key]["model_files"]  # type: ignore[index]
                            keyword_map = {
                                "random forest": "random_forest",
                                "gradient boosting": "gradient_boosting",
                                "mlp": "mlp",
                            }
                            keyword = keyword_map.get(algorithm_lower)
                            target_entry = next(
                                (fname for fname in model_files.values() if keyword and keyword in fname),
                                None,
                            )
                            if not target_entry:
                                flash("Artefak model dasar tidak ditemukan.", "error")
                            else:
                                is_sandbox = save_target != "production"
                                if is_sandbox:
                                    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
                                    out_name = f"{dataset_key}_{Path(target_entry).stem}_{ts}.joblib"
                                else:
                                    out_name = target_entry
                                saved_path = save_trained_model(
                                    pipeline,
                                    retrain_metrics,
                                    out_name,
                                    feature_names,
                                    sandbox=is_sandbox,
                                    eval_bundle=eval_bundle,
                                )
                                saved_filename = out_name
                                saved_location = f"models/custom/{out_name}" if is_sandbox else f"models/{out_name}"
                                mode_desc = "Sandbox (artefak produksi tetap utuh)" if is_sandbox else "Produksi (registry, benchmark & CM disinkronkan)"
                                flash(
                                    f"Model {algorithm} berhasil dilatih ulang dengan StratifiedGroupKFold "
                                    f"(ROC-AUC={retrain_metrics['roc_auc']:.4f}, F1={retrain_metrics['f1']:.4f}) "
                                    f"dan disimpan ke {saved_location} [{mode_desc}].",
                                    "success",
                                )
                        except ValueError as exc:
                            flash(str(exc), "error")
                        except Exception as exc:  # pragma: no cover
                            logger.exception("Custom retraining failed: %s", exc)
                            flash("Pelatihan ulang gagal diproses. Periksa parameter atau berkas CSV tambahan.", "error")
                finally:
                    _RETRAIN_LOCK.release()

        benchmark = load_benchmark_summary()
        provenance = load_data_provenance()
        registry = load_model_registry()
        _, missing = load_metrics_for_models(dataset_key, default_models(dataset_key))
        missing_models = [name for name, _ in missing]

        eval_charts = [
            f for f in ("model_comparison.png", "calibration_curves.png", "precision_recall_curves.png", "lomo_generalization.png")
            if (EVALUATION_DIR / f).exists()
        ]
        cm_charts = [
            {"slug": slug, "name": label, "file": f"{slug}.png"}
            for slug, label in [
                ("consensus_ensemble", "Consensus Ensemble"),
                ("catboost", "CatBoost"),
                ("xgboost", "XGBoost"),
                ("lightgbm", "LightGBM"),
                ("gradient_boosting", "Gradient Boosting"),
                ("random_forest", "Random Forest"),
                ("mlp", "MLP"),
                ("logistic_regression", "Logistic Regression"),
            ]
            if (CONFUSION_MATRICES_DIR / f"{slug}.png").exists()
        ]

        # Strictly additive read-only load of existing feature importance CSVs for /project UI
        feature_importances: Dict[str, List[Dict[str, Any]]] = {}
        for slug in ("catboost", "xgboost", "lightgbm", "gradient_boosting", "random_forest", "mlp", "logistic_regression"):
            fi_path = FEATURE_IMPORTANCE_DIR / f"{slug}.csv"
            if fi_path.exists():
                try:
                    fi_df = pd.read_csv(fi_path).head(12)
                    val_col = "importance" if "importance" in fi_df.columns else (
                        "abs_coefficient" if "abs_coefficient" in fi_df.columns else fi_df.columns[1]
                    )
                    max_val = float(fi_df[val_col].abs().max()) or 1.0
                    rows_fi = []
                    for _, r in fi_df.iterrows():
                        raw_v = float(r[val_col])
                        rows_fi.append({
                            "feature": str(r["feature"]),
                            "value": round(raw_v, 4),
                            "pct": round(min(100.0, abs(raw_v) / max_val * 100.0), 1),
                            "signed_coef": round(float(r["coefficient"]), 4) if "coefficient" in fi_df.columns else None,
                        })
                    feature_importances[slug] = rows_fi
                except Exception:
                    pass

        return (
            render_template(
                "project.html",
                dataset_key=dataset_key,
                dataset_label=DATASET_CONFIG[dataset_key]["label"],
                algorithm=algorithm,
                metrics=retrain_metrics,
                saved_filename=saved_filename,
                saved_location=saved_location,
                web_retrain_enabled=web_retrain_enabled,
                prod_overwrite_enabled=prod_overwrite_enabled,
                admin_token_required=bool(expected_admin_token),
                csrf_token=csrf_token,
                missing_models=missing_models,
                available_algorithms=["Random Forest", "Gradient Boosting", "MLP"],
                benchmark=benchmark,
                provenance=provenance,
                registry=registry,
                eval_charts=eval_charts,
                cm_charts=cm_charts,
                feature_importances=feature_importances,
            ),
            http_status,
        )

    return app


app = create_app()


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG", "0") == "1")
