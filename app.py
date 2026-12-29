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

import io
import logging
import os
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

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
)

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
        "caption": "Badan Riset dan Inovasi Nasional — Pusat Riset Antariksa",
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
    app.secret_key = os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload guard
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

        models_available = list(available_models(dataset_key))
        raw_selection = request.form.getlist("models")
        selected_models = [name for name in raw_selection if name in models_available]
        if not selected_models:
            selected_models = list(default_models(dataset_key))

        prediction_results: List[Dict[str, object]] | None = None
        consensus_summary: Dict[str, Any] | None = None
        ood_summary: Dict[str, Any] | None = None
        physics_warnings: List[Dict[str, str]] = []
        local_explanation: Dict[str, Any] | None = None
        missing_models: List[str] = []
        manual_inputs: Dict[str, float] = {f["name"]: f["median"] for f in feature_list}
        transit_data: Dict[str, object] | None = None

        if request.method == "POST":
            try:
                manual_inputs = {}
                for feat in ordered_features:
                    low, high = PHYSICAL_VALIDITY_BOUNDS.get(feat, (None, None))
                    manual_inputs[feat] = parse_safe_float(
                        request.form.get(f"feature_{feat}"),
                        feat,
                        default=float(stats.loc[feat, "median"]),
                        min_value=low,
                        max_value=high,
                    )

                model_map, missing = load_models(dataset_key, selected_models)
                missing_models = [name for name, _ in missing]
                if not model_map:
                    flash("Tidak ada model yang berhasil dimuat. Periksa artefak di folder models/.", "error")
                else:
                    manual_df = pd.DataFrame([manual_inputs], columns=ordered_features)
                    predictions = run_predictions(model_map, manual_df, operating_mode=operating_mode)
                    prediction_results = []
                    prob_by_model: Dict[str, float] = {}
                    for model_name, df in predictions.items():
                        row = df.iloc[0]
                        prob = float(row["planet_candidate_probability"])
                        prob_by_model[model_name] = prob
                        prediction_results.append({
                            "model": model_name,
                            "probability": prob,
                            "threshold": float(row["decision_threshold"]),
                            "label": str(row["prediction_label"]),
                        })
                    prediction_results.sort(key=lambda item: float(item["probability"]), reverse=True)

                    ens_threshold = get_threshold_for_mode(operating_mode)
                    consensus_summary = summarize_model_consensus(prob_by_model, threshold=ens_threshold)

                    ood_res = evaluate_ood_for_features(manual_df)
                    ood_summary = {
                        "status": ood_res["statuses"][0],
                        "distance": round(float(ood_res["distances"][0]), 2),
                        "p95_threshold": ood_res["p95_threshold"],
                        "p99_threshold": ood_res["p99_threshold"],
                        "flags": ood_res["flags"][0],
                    }
                    physics_warnings = evaluate_physical_plausibility(manual_inputs)

                    exp_name, exp_pipe = _pick_explanation_model(model_map)
                    if exp_name and exp_pipe is not None:
                        local_explanation = explain_single_prediction(exp_pipe, exp_name, manual_df, top_n=6)

                    transit_data = generate_transit_simulation(dataset_key, manual_inputs, stats)
            except ValueError as exc:
                flash(str(exc), "error")
            except Exception as exc:  # pragma: no cover
                logger.exception("Manual prediction failed: %s", exc)
                flash("Terjadi kesalahan saat menjalankan prediksi. Periksa kembali nilai masukan.", "error")
        else:
            # Show baseline transit preview even on GET!
            try:
                transit_data = generate_transit_simulation(dataset_key, manual_inputs, stats)
            except Exception:
                transit_data = None

        return render_template(
            "manual.html",
            dataset_key=dataset_key,
            dataset_label=DATASET_CONFIG[dataset_key]["label"],
            operating_mode=operating_mode,
            features=feature_list,
            input_values=manual_inputs,
            presets=EXOPLANET_PRESETS,
            models=models_available,
            selected_models=selected_models,
            predictions=prediction_results,
            consensus=consensus_summary,
            ood=ood_summary,
            physics_warnings=physics_warnings,
            explanation=local_explanation,
            missing_models=missing_models,
            transit_data=transit_data,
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

        feature_descriptions = FEATURE_DESCRIPTIONS.get(dataset_key, {})
        feature_order = FEATURE_DISPLAY_ORDER.get(dataset_key, ())
        models_available = list(available_models(dataset_key))
        raw_selection = request.form.getlist("models")
        selected_models = [name for name in raw_selection if name in models_available]
        if not selected_models:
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
                        uploaded_file, dataset_key
                    )
                    model_map, missing = load_models(dataset_key, selected_models)
                    missing_models = [name for name, _ in missing]
                    predictions = (
                        run_predictions(model_map, features, metadata, operating_mode=operating_mode)
                        if model_map
                        else {}
                    )

                if not predictions:
                    flash("Tidak ada model yang tersedia untuk prediksi batch.", "error")
                elif features.empty:
                    flash("Tidak ada baris yang memenuhi filter katalog yang dipilih.", "info")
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
        raw_selection = request.form.getlist("models")
        selected_models = [name for name in raw_selection if name in models_available]
        if not selected_models:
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
                                for mname, df_pred in predictions.items():
                                    prow = df_pred.loc[idx_label]
                                    prob = float(prow["planet_candidate_probability"])
                                    prob_map[mname] = prob
                                    per_model.append({
                                        "model": mname,
                                        "probability": prob,
                                        "label": str(prow["prediction_label"]),
                                    })
                                per_model.sort(key=lambda r: r["probability"], reverse=True)
                                consensus = summarize_model_consensus(prob_map, threshold=ens_threshold)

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
                            try:
                                stats = dataset_feature_statistics(dataset_key)
                                spotlight["transit_data"] = generate_transit_simulation(
                                    dataset_key, top_df.iloc[0].to_dict(), stats
                                )
                            except Exception:
                                spotlight["transit_data"] = None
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
        missing_models: List[str] = []

        if request.method == "POST":
            algorithm_lower = algorithm.lower()
            params: Dict[str, object] = {
                "cv_splits": request.form.get("cv_splits", "5"),
                "random_state": request.form.get("random_state", "42"),
            }
            if algorithm_lower == "random forest":
                params.update({
                    "n_estimators": request.form.get("n_estimators", "400"),
                    "max_depth": request.form.get("max_depth", "22"),
                    "min_samples_split": request.form.get("min_samples_split", "4"),
                    "min_samples_leaf": request.form.get("min_samples_leaf", "2"),
                })
            elif algorithm_lower == "gradient boosting":
                params.update({
                    "n_estimators": request.form.get("n_estimators", "300"),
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
                    "max_iter": request.form.get("max_iter", "300"),
                })
            else:
                flash("Algoritme tidak dikenal untuk pelatihan ulang manual.", "error")
                algorithm_lower = ""

            if algorithm_lower:
                extra_file = request.files.get("extra_training")
                if extra_file and extra_file.filename == "":
                    extra_file = None
                try:
                    pipeline, retrain_metrics, feature_names = train_custom_model(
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
                        save_trained_model(pipeline, retrain_metrics, target_entry, feature_names)
                        saved_filename = target_entry
                        flash(
                            f"Model {algorithm} berhasil dilatih ulang dengan StratifiedGroupKFold "
                            f"(ROC-AUC={retrain_metrics['roc_auc']:.4f}, F1={retrain_metrics['f1']:.4f}) dan disimpan ke models/{target_entry}.",
                            "success",
                        )
                except ValueError as exc:
                    flash(str(exc), "error")
                except Exception as exc:  # pragma: no cover
                    logger.exception("Custom retraining failed: %s", exc)
                    flash("Pelatihan ulang gagal diproses. Periksa parameter atau berkas CSV tambahan.", "error")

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

        return render_template(
            "project.html",
            dataset_key=dataset_key,
            dataset_label=DATASET_CONFIG[dataset_key]["label"],
            algorithm=algorithm,
            metrics=retrain_metrics,
            saved_filename=saved_filename,
            missing_models=missing_models,
            available_algorithms=["Random Forest", "Gradient Boosting", "MLP"],
            benchmark=benchmark,
            provenance=provenance,
            registry=registry,
            eval_charts=eval_charts,
            cm_charts=cm_charts,
            feature_importances=feature_importances,
        )

    return app


app = create_app()


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG", "1") == "1")
