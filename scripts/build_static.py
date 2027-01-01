"""Deterministic static-site exporter for zero-backend Vercel deployment.

Generates a self-contained static bundle inside `dist/` while leaving the live
Flask application (`app.py`), ML artifacts, and pytest suite completely intact.

Usage:
    python scripts/build_static.py
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from catboost import Pool

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app import create_app
from scripts.common import (
    CONFUSION_MATRICES_DIR,
    EVALUATION_DIR,
    STANDARD_FEATURES,
)
from services.exoplanet_service import (
    DATASET_CONFIG,
    EXOPLANET_PRESETS,
    FEATURE_DISPLAY_ORDER,
    OPERATING_MODE_INFO,
    available_models,
    build_consensus_batch_table,
    dataset_feature_statistics,
    evaluate_ood_for_features,
    evaluate_physical_plausibility,
    explain_single_prediction,
    get_cached_catalog_predictions,
    get_threshold_for_mode,
    load_dataset_bundle,
    load_models,
    run_predictions,
)
from services.explain_service import (
    FEATURE_TO_CONCEPT,
    _transform_before_model,
)

logging.disable(logging.WARNING)

DIST_DIR = ROOT_DIR / "dist"
MODEL_ORDER = [
    "CatBoost",
    "XGBoost",
    "LightGBM",
    "Gradient Boosting",
    "Random Forest",
    "MLP",
    "Logistic Regression",
]
MISSIONS = ["KEPLER", "K2", "TESS"]
MISSION_TO_IDX = {m: i for i, m in enumerate(MISSIONS)}
DISPOSITIONS = ["CONFIRMED", "CANDIDATE", "FALSE_POSITIVE"]
DISP_TO_IDX = {d: i for i, d in enumerate(DISPOSITIONS)}
OOD_STATUSES = ["in_distribution", "borderline", "ood"]
OOD_TO_IDX = {s: i for i, s in enumerate(OOD_STATUSES)}

# Stable ordered list of unique astrophysical SHAP concepts
CONCEPT_NAMES: List[str] = []
for _c in FEATURE_TO_CONCEPT.values():
    if _c not in CONCEPT_NAMES:
        CONCEPT_NAMES.append(_c)
CONCEPT_TO_IDX = {c: i for i, c in enumerate(CONCEPT_NAMES)}


FLAGSHIP_IDS = [
    ("KEPLER", "K00087.01"),  # Kepler-22 b
    ("TESS", "700.02"),       # TOI-700 d
    ("K2", "K2-18 b"),        # K2-18 b
    ("KEPLER", "K00001.01"),  # Kepler-1 b (cross-mission with TESS)
    ("KEPLER", "K00571.05"),  # Kepler-186 f
    ("KEPLER", "K07016.01"),  # Kepler-452 b
    ("KEPLER", "K00072.01"),  # Kepler-10 b
    ("TESS", "700.01"),       # TOI-700 b
    ("KEPLER", "K00752.01"),  # Kepler-227 b
]
FLAGSHIP_RANK = {pair: idx for idx, pair in enumerate(FLAGSHIP_IDS)}


def build_search_index_json() -> Dict[str, Any]:
    """Build ultra-compact 19,073-target searchable dropdown index for both Flask & static Vercel."""
    bundle = load_dataset_bundle("all")
    md = bundle.metadata.reset_index(drop=True)

    counts = [0, 0, 0]
    sortable_rows: List[Tuple[Tuple[int, int, int, str], List[Any]]] = []

    uids = md["unified_id"].fillna("").astype(str).tolist()
    missions_col = md["mission"].fillna("").astype(str).str.upper().tolist()
    disps_col = md["disposition"].fillna("").astype(str).str.upper().tolist()
    alts_col = md["alt_names"].fillna("").astype(str).tolist() if "alt_names" in md.columns else [""] * len(md)
    sids_col = md["stellar_id"].fillna("").astype(str).tolist() if "stellar_id" in md.columns else [""] * len(md)

    for i in range(len(md)):
        uid = uids[i].strip()
        m_str = missions_col[i].strip()
        d_str = disps_col[i].strip()
        m_idx = MISSION_TO_IDX.get(m_str, 0)
        d_idx = DISP_TO_IDX.get(d_str, 1)
        sid = sids_col[i].strip()
        counts[m_idx] += 1

        # Extract concise non-redundant planet alias (skip repeated KIC/TIC/TOI/EPIC host tokens)
        alias = ""
        if alts_col[i]:
            uid_low = uid.lower()
            sid_low = sid.lower()
            for tok in alts_col[i].split("|"):
                t = tok.strip()
                tl = t.lower()
                if not t or tl == uid_low:
                    continue
                if m_str == "TESS" and (tl == f"toi {uid_low}" or tl.startswith("tic ") or (sid_low and tl.startswith(sid_low + "."))):
                    continue
                if m_str == "KEPLER" and tl.startswith("kic "):
                    continue
                if m_str == "K2" and sid_low and tl == f"epic {sid_low}":
                    continue
                alias = t
                break

        flag_rank = FLAGSHIP_RANK.get((m_str, uid), 999)
        has_named_alias = 0 if (alias and not alias.upper().startswith(("EPIC ", "TIC ", "KIC "))) else 1
        sort_key = (flag_rank, d_idx, has_named_alias, (alias or uid).lower())
        sortable_rows.append((sort_key, [uid, m_idx, d_idx, alias, sid]))

    sortable_rows.sort(key=lambda pair: pair[0])
    return {
        "missions": MISSIONS,
        "dispositions": DISPOSITIONS,
        "counts": counts,
        "rows": [row for _, row in sortable_rows],
    }


def _round_opt(val: Any, ndigits: int = 4) -> Optional[float]:
    if val is None or pd.isna(val):
        return None
    f = float(val)
    if not np.isfinite(f):
        return None
    if abs(f) >= 1000:
        return round(f, 2)
    return round(f, ndigits)


def _thresholds_payload() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for mode in OPERATING_MODE_INFO:
        out[mode] = {
            "ensemble": round(float(get_threshold_for_mode(mode)), 4),
            "models": {
                m: round(float(get_threshold_for_mode(mode, model_name=m)), 4)
                for m in MODEL_ORDER
            },
        }
    return out


def _build_presets_json(model_map: Dict[str, Any], thresholds: Dict[str, Any]) -> Dict[str, Any]:
    stats_by_ds: Dict[str, Dict[str, float]] = {}
    for dkey in DATASET_CONFIG:
        st = dataset_feature_statistics(dkey)
        stats_by_ds[dkey] = {
            f: round(float(st.loc[f, "median"]), 5) for f in STANDARD_FEATURES
        }

    presets_out: Dict[str, Any] = {}
    cb_model = model_map.get("CatBoost")

    for preset in EXOPLANET_PRESETS:
        pid = preset["id"]
        vals = preset["values"]
        row_df = pd.DataFrame(
            [{f: float(vals[f]) for f in STANDARD_FEATURES}],
            columns=list(STANDARD_FEATURES),
        )
        preds = run_predictions(model_map, row_df, operating_mode="balanced")
        probs = {
            m: round(float(preds[m].iloc[0]["planet_candidate_probability"]), 4)
            for m in MODEL_ORDER
            if m in preds
        }
        ood = evaluate_ood_for_features(row_df)
        phys_warns = evaluate_physical_plausibility(vals)
        expl = (
            explain_single_prediction(cb_model, "CatBoost", row_df)
            if cb_model is not None
            else None
        )
        presets_out[pid] = {
            "id": pid,
            "name": preset["name"],
            "tag": preset["tag"],
            "description": preset["description"],
            "features": vals,
            "probs": probs,
            "ood": {
                "status": str(ood["statuses"][0]),
                "distance": round(float(ood["distances"][0]), 2),
                "p95_threshold": round(float(ood["p95_threshold"]), 2),
                "p99_threshold": round(float(ood["p99_threshold"]), 2),
                "flags": list(ood["flags"][0]) if ood["flags"] else [],
            },
            "physics_warnings": phys_warns,
            "explanation": expl,
        }

    return {
        "models": MODEL_ORDER,
        "gbdt_priority": ["CatBoost", "XGBoost", "LightGBM"],
        "feature_order": list(STANDARD_FEATURES),
        "thresholds": thresholds,
        "dataset_medians": stats_by_ds,
        "presets": presets_out,
    }


def _build_batch_json(thresholds: Dict[str, Any]) -> Dict[str, Any]:
    datasets_out: Dict[str, Any] = {}
    for dkey in ("all", "kepler", "k2", "tess"):
        bundle = load_dataset_bundle(dkey)
        preds, _ = get_cached_catalog_predictions(dkey, MODEL_ORDER, operating_mode="balanced")
        for cand_flag in (False, True):
            key = f"{dkey}_{'cand' if cand_flag else 'all'}"
            if cand_flag and bundle.metadata is not None and "disposition" in bundle.metadata.columns:
                mask = bundle.metadata["disposition"].astype(str).str.upper() == "CANDIDATE"
                sub_f = bundle.features.loc[mask]
                sub_m = bundle.metadata.loc[mask]
                sub_p = {m: df.loc[mask] for m, df in preds.items()}
            else:
                sub_f = bundle.features
                sub_m = bundle.metadata
                sub_p = preds

            cdf = build_consensus_batch_table(sub_p, sub_f, sub_m, operating_mode="balanced")
            cdf = cdf.sort_values("consensus_probability", ascending=False)

            # Store full-dataset per-model probabilities? Too big; instead store full counts
            # per mode (default 7 models) + top 250 ranked rows with all 7 model probs!
            mode_totals: Dict[str, Dict[str, int]] = {}
            ens_probs_all = cdf["consensus_probability"].to_numpy(dtype=float)
            ood_all = cdf["ood_status"].to_numpy()
            agree_all = cdf["agreement"].to_numpy()
            n_total = int(len(cdf))
            n_ood = int((ood_all == "ood").sum())
            n_disagree = int((agree_all == "low").sum())
            for mode in OPERATING_MODE_INFO:
                th = thresholds[mode]["ensemble"]
                n_conf = int((ens_probs_all >= th).sum())
                mode_totals[mode] = {
                    "total": n_total,
                    "confirmed": n_conf,
                    "fp": n_total - n_conf,
                    "ood": n_ood,
                    "disagreement": n_disagree,
                }

            top_df = cdf.head(250)
            rows_packed: List[List[Any]] = []
            for _, r in top_df.iterrows():
                m_probs = [round(float(r.get(f"prob_{m}", 0.0)), 4) for m in MODEL_ORDER]
                rows_packed.append([
                    str(r.get("unified_id", "")),
                    str(r.get("mission", "")),
                    str(r.get("disposition", "")),
                    str(r.get("star_group_id", "")),
                    str(r.get("ood_status", "in_distribution")),
                    round(float(r.get("ood_distance", 0.0)), 2),
                    str(r.get("ood_flags", "")),
                    m_probs,
                ])

            datasets_out[key] = {
                "total_rows": n_total,
                "mode_totals": mode_totals,
                "rows": rows_packed,
            }

    return {
        "models": MODEL_ORDER,
        "gbdt_priority": ["CatBoost", "XGBoost", "LightGBM"],
        "thresholds": thresholds,
        "datasets": datasets_out,
    }


def _build_catalog_json(model_map: Dict[str, Any], thresholds: Dict[str, Any]) -> Dict[str, Any]:
    bundle = load_dataset_bundle("all")
    features = bundle.features.reset_index(drop=True)
    metadata = bundle.metadata.reset_index(drop=True)
    n_rows = len(features)

    # 1. All 7 model probabilities (reuses fast vectorized prediction)
    preds, _ = get_cached_catalog_predictions("all", MODEL_ORDER, operating_mode="balanced")
    prob_matrix = np.column_stack([
        preds[m]["planet_candidate_probability"].to_numpy(dtype=float)
        for m in MODEL_ORDER
    ])

    # 2. Exact OOD evaluation across all 19,073 rows
    ood_all = evaluate_ood_for_features(features)
    ood_statuses = ood_all["statuses"]
    ood_distances = ood_all["distances"]
    ood_flags_list = ood_all["flags"]
    p95 = round(float(ood_all["p95_threshold"]), 2)
    p99 = round(float(ood_all["p99_threshold"]), 2)

    # 3. Exact CatBoost TreeSHAP across all 19,073 rows in ~1.3s
    cb_pipe = model_map["CatBoost"]
    Xt, cb_est = _transform_before_model(cb_pipe, features)
    sv = cb_est.get_feature_importance(Pool(Xt), type="ShapValues")[:, :-1]
    feat_names_out = list(Xt.columns)
    col_to_cidx = [CONCEPT_TO_IDX.get(FEATURE_TO_CONCEPT.get(fn, fn), -1) for fn in feat_names_out]
    n_concepts = len(CONCEPT_NAMES)
    concept_matrix = np.zeros((n_rows, n_concepts), dtype=float)
    for col_j, cidx in enumerate(col_to_cidx):
        if cidx >= 0:
            concept_matrix[:, cidx] += sv[:, col_j]

    # 4. Quantile lookup tables (101 quantiles 0..100%) per dataset for instant client-side percentiles
    quantiles_out: Dict[str, Dict[str, List[Optional[float]]]] = {}
    q_grid = np.linspace(0.0, 1.0, 101)
    missions_arr = metadata["mission"].fillna("").astype(str).str.upper().to_numpy()
    for dkey in ("all", "kepler", "k2", "tess"):
        mask = np.ones(n_rows, dtype=bool) if dkey == "all" else (missions_arr == dkey.upper())
        qmap: Dict[str, List[Optional[float]]] = {}
        for f in STANDARD_FEATURES:
            col = pd.to_numeric(features.loc[mask, f], errors="coerce").dropna().to_numpy(dtype=float)
            if len(col) == 0:
                qmap[f] = []
            else:
                qs = np.quantile(col, q_grid)
                qmap[f] = [_round_opt(v, 4) for v in qs]
        quantiles_out[dkey] = qmap

    # 5. Pack all 19,073 rows compactly
    # Tuple layout:
    # [0: uid, 1: mIdx, 2: dIdx, 3: altStr, 4: stellarId, 5: starGroup,
    #  6: ra, 7: dec, 8: crossLinksStr, 9: feats[10], 10: probs[7],
    #  11: oodIdx, 12: oodDist, 13: oodFlagsArr, 14: top6Shap [[cIdx, val], ...]]
    rows_packed: List[List[Any]] = []
    feat_arrays = {f: features[f].to_numpy(dtype=float) for f in STANDARD_FEATURES}

    uids = metadata["unified_id"].fillna("").astype(str).tolist()
    disps = metadata["disposition"].fillna("").astype(str).str.upper().tolist()
    alts = metadata["alt_names"].fillna("").astype(str).tolist() if "alt_names" in metadata.columns else [""] * n_rows
    st_ids = metadata["stellar_id"].fillna("").astype(str).tolist() if "stellar_id" in metadata.columns else [""] * n_rows
    sg_ids = metadata["star_group_id"].fillna("").astype(str).tolist() if "star_group_id" in metadata.columns else [""] * n_rows
    ras = pd.to_numeric(metadata["ra_deg"], errors="coerce").to_numpy(dtype=float) if "ra_deg" in metadata.columns else np.full(n_rows, np.nan)
    decs = pd.to_numeric(metadata["dec_deg"], errors="coerce").to_numpy(dtype=float) if "dec_deg" in metadata.columns else np.full(n_rows, np.nan)
    crosses = metadata["cross_mission_ids"].fillna("").astype(str).tolist() if "cross_mission_ids" in metadata.columns else [""] * n_rows

    for i in range(n_rows):
        fvals = [_round_opt(feat_arrays[f][i], 4) for f in STANDARD_FEATURES]
        pvals = [round(float(prob_matrix[i, j]), 4) for j in range(len(MODEL_ORDER))]
        c_row = concept_matrix[i]
        top_idx = np.argsort(np.abs(c_row))[::-1][:6]
        shap_pairs = [
            [int(ci), round(float(c_row[ci]), 3)]
            for ci in top_idx
            if abs(float(c_row[ci])) >= 0.0005
        ]
        ra_v = _round_opt(ras[i], 4)
        dec_v = _round_opt(decs[i], 4)
        rows_packed.append([
            uids[i],
            MISSION_TO_IDX.get(missions_arr[i], 0),
            DISP_TO_IDX.get(disps[i], 1),
            alts[i],
            st_ids[i],
            sg_ids[i],
            ra_v,
            dec_v,
            crosses[i],
            fvals,
            pvals,
            OOD_TO_IDX.get(str(ood_statuses[i]), 0),
            round(float(ood_distances[i]), 2),
            list(ood_flags_list[i]) if ood_flags_list[i] else [],
            shap_pairs,
        ])

    return {
        "missions": MISSIONS,
        "dispositions": DISPOSITIONS,
        "ood_statuses": OOD_STATUSES,
        "ood_p95": p95,
        "ood_p99": p99,
        "models": MODEL_ORDER,
        "gbdt_priority": ["CatBoost", "XGBoost", "LightGBM"],
        "feature_order": list(STANDARD_FEATURES),
        "concepts": CONCEPT_NAMES,
        "thresholds": thresholds,
        "quantiles": quantiles_out,
        "rows": rows_packed,
    }


def _export_html_pages(runtime_version: str) -> None:
    os.environ["PYTEST_CURRENT_TEST"] = "1"  # silence transient secret key warning during export
    app = create_app()
    client = app.test_client()

    routes: List[Tuple[str, str]] = [
        ("/", "index.html"),
        ("/manual", "manual.html"),
        ("/batch", "batch.html"),
        ("/search", "search.html"),
        ("/project", "project.html"),
        ("/about", "about.html"),
    ]

    runtime_tag = f'    <script src="/static/js/static_runtime.js?v={runtime_version}" defer></script>\n'
    search_transit_tags = (
        '    <script src="/static/js/transit_physics.js" defer></script>\n'
        '    <script src="/static/js/transit_scene.js" defer></script>\n'
        '    <script src="/static/js/transit_instrument.js" defer></script>\n'
    )
    for route, out_name in routes:
        resp = client.get(route)
        if resp.status_code != 200:
            raise RuntimeError(f"Failed rendering {route}: HTTP {resp.status_code}")
        html = resp.get_data(as_text=True)
        extra_tags = (search_transit_tags if route == "/search" else "") + runtime_tag
        # Inject static_runtime.js (and transit scripts for /search) right before </body>
        if "</body>" in html:
            html = html.replace("</body>", f"{extra_tags}  </body>", 1)
        else:
            html += extra_tags
        (DIST_DIR / out_name).write_text(html, encoding="utf-8")


def build_static() -> None:
    t0 = time.time()
    print("[build_static] Cleaning dist/ ...")
    if DIST_DIR.exists():
        shutil.rmtree(DIST_DIR)
    DIST_DIR.mkdir(parents=True, exist_ok=True)

    # 0. Refresh compact searchable dropdown index in static/data/ so BOTH live Flask and dist/ share it
    print("[build_static] Building compact 19,073-target dropdown index (static/data/search_index.json) ...")
    src_data_dir = ROOT_DIR / "static" / "data"
    src_data_dir.mkdir(parents=True, exist_ok=True)
    search_index_payload = build_search_index_json()
    (src_data_dir / "search_index.json").write_text(
        json.dumps(search_index_payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )

    # 1. Copy static assets & evaluation PNGs
    print("[build_static] Copying static/ and reports/ charts ...")
    shutil.copytree(ROOT_DIR / "static", DIST_DIR / "static")

    eval_dst = DIST_DIR / "reports" / "eval"
    eval_dst.mkdir(parents=True, exist_ok=True)
    for png in EVALUATION_DIR.glob("*.png"):
        shutil.copy2(png, eval_dst / png.name)

    cm_dst = DIST_DIR / "reports" / "cm"
    cm_dst.mkdir(parents=True, exist_ok=True)
    for png in CONFUSION_MATRICES_DIR.glob("*.png"):
        shutil.copy2(png, cm_dst / png.name)

    # 2. Precompute real ML bundles into dist/static/data/
    data_dst = DIST_DIR / "static" / "data"
    data_dst.mkdir(parents=True, exist_ok=True)

    thresholds = _thresholds_payload()
    model_map, missing = load_models("all", MODEL_ORDER)
    if missing:
        print(f"[build_static] WARNING: missing models: {missing}")

    print("[build_static] Precomputing 4 presets + SHAP + OOD ...")
    presets_payload = _build_presets_json(model_map, thresholds)
    (data_dst / "presets_static.json").write_text(
        json.dumps(presets_payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )

    print("[build_static] Precomputing 8 batch catalog leaderboards ...")
    batch_payload = _build_batch_json(thresholds)
    (data_dst / "batch_static.json").write_text(
        json.dumps(batch_payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )

    print("[build_static] Precomputing all 19,073 NASA objects (7 models + OOD + CatBoost SHAP) ...")
    catalog_payload = _build_catalog_json(model_map, thresholds)
    (data_dst / "catalog_static.json").write_text(
        json.dumps(catalog_payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )

    # 3. Export rendered HTML pages
    rt_path = ROOT_DIR / "static" / "js" / "static_runtime.js"
    rt_ver = str(int(rt_path.stat().st_mtime)) if rt_path.exists() else "1"
    print("[build_static] Rendering 6 HTML routes ...")
    _export_html_pages(rt_ver)

    # 4. Write a self-contained dist/vercel.json so deploying with
    #    Vercel Root Directory = "dist" preserves cleanUrls & headers
    #    while keeping app.py and requirements.txt completely out of scope.
    root_vercel_path = ROOT_DIR / "vercel.json"
    dist_vercel_cfg: Dict[str, Any] = {
        "$schema": "https://openapi.vercel.sh/vercel.json",
        "framework": None,
        "installCommand": "echo 'Static bundle ready'",
        "buildCommand": "echo 'Static bundle ready'",
        "outputDirectory": ".",
        "cleanUrls": True,
        "trailingSlash": False,
    }
    if root_vercel_path.exists():
        root_cfg = json.loads(root_vercel_path.read_text(encoding="utf-8"))
        if "headers" in root_cfg:
            dist_vercel_cfg["headers"] = root_cfg["headers"]
    (DIST_DIR / "vercel.json").write_text(
        json.dumps(dist_vercel_cfg, indent=2) + "\n",
        encoding="utf-8",
    )

    # Report sizes
    total_bytes = sum(p.stat().st_size for p in DIST_DIR.rglob("*") if p.is_file())
    for jf in sorted(data_dst.glob("*.json")):
        print(f"  - {jf.relative_to(DIST_DIR)}: {jf.stat().st_size / 1024:.1f} KB")
    print(f"[build_static] Done in {time.time() - t0:.2f}s — dist/ total: {total_bytes / (1024 * 1024):.2f} MB")


if __name__ == "__main__":
    build_static()
