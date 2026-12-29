"""Security, CSV tolerance, search normalization, and Flask end-to-end endpoint tests."""
from __future__ import annotations

import io
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import create_app
from services.catalog_service import map_uploaded_csv_columns, normalize_identifier_token, search_catalog_indices
from services.exoplanet_service import load_dataset_metadata
from services.security_utils import (
    BoundedDownloadCache,
    parse_safe_float,
    sanitize_csv_cell,
    sanitize_dataframe_for_csv_export,
)


@pytest.fixture()
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def test_csv_formula_injection_sanitization():
    assert sanitize_csv_cell("=CMD|' /C calc'!A0") == "'=CMD|' /C calc'!A0"
    assert sanitize_csv_cell("+1+1") == "'+1+1"
    assert sanitize_csv_cell("@SUM(A1:A5)") == "'@SUM(A1:A5)"
    assert sanitize_csv_cell("-A1+B1") == "'-A1+B1"
    # Genuine negative numbers & normal IDs must remain untouched
    assert sanitize_csv_cell("-12.34") == "-12.34"
    assert sanitize_csv_cell(-12.34) == -12.34
    assert sanitize_csv_cell("K00752.01") == "K00752.01"

    df = pd.DataFrame({"id": ["=HYPERLINK(\"http://evil\")", "K00001.01"], "val": [-3.5, 1.2]})
    safe = sanitize_dataframe_for_csv_export(df)
    assert safe.loc[0, "id"].startswith("'=")
    assert safe.loc[1, "id"] == "K00001.01"
    assert safe.loc[0, "val"] == -3.5


def test_bounded_download_cache_lru_and_ttl():
    cache = BoundedDownloadCache(max_items=2, ttl_seconds=1)
    cache.put("t1", b"a", "a.csv")
    cache.put("t2", b"b", "b.csv")
    cache.put("t3", b"c", "c.csv")
    assert cache.get("t1") is None  # evicted by LRU
    assert cache.get("t2") == (b"b", "b.csv")
    assert cache.get("t3") == (b"c", "c.csv")
    time.sleep(1.1)
    assert cache.get("t2") is None  # expired by TTL


def test_tolerant_nasa_csv_column_mapping_and_k2_unit_conversion():
    # Raw K2 columns with transit depth in percent (%)
    k2_raw = pd.DataFrame([{
        "pl_name": "K2-TEST b",
        "pl_orbper": 5.2,
        "pl_trandur": 2.4,
        "pl_trandep": 0.15,  # 0.15% -> should auto-convert to 1500 ppm!
        "pl_rade": 3.5,
        "pl_eqt": 900.0,
        "pl_insol": 120.0,
        "st_teff": 5400.0,
        "st_rad": 0.9,
        "st_logg": 4.45,
        "sy_kepmag": 12.1,
    }])
    feats, meta, report = map_uploaded_csv_columns(k2_raw)
    assert feats.loc[0, "transit_depth_ppm"] == pytest.approx(1500.0)
    assert meta.loc[0, "unified_id"] == "K2-TEST b"
    assert len(report["unit_notes"]) == 1


def test_search_identifier_normalization_and_cross_mission_lookup():
    assert normalize_identifier_token("KOI 752") == "k752"
    assert normalize_identifier_token("K00752.01") == "k752.01"
    assert normalize_identifier_token("TOI-700.01") == "700.01"
    assert normalize_identifier_token("KEPID 10797460") == "10797460"

    meta = load_dataset_metadata("all")
    for q in ("Kepler-1 b", "KOI 752", "TOI 700", "K2-18 b", "KEPID 10797460"):
        hits, mode = search_catalog_indices(meta, q, max_results=5)
        assert len(hits) >= 1, f"Query '{q}' returned no hits"
        assert mode in {"exact", "normalized", "prefix", "substring"}

    # Typo tolerance check
    hits_typo, mode_typo = search_catalog_indices(meta, "Keplr-22 b", max_results=5)
    assert len(hits_typo) >= 1
    assert mode_typo == "fuzzy"


def test_all_flask_get_routes_security_headers_and_no_ai(client):
    for route in ("/", "/manual", "/batch", "/search", "/project", "/about"):
        resp = client.get(route)
        assert resp.status_code == 200, f"Route {route} failed with {resp.status_code}"
        body = resp.get_data(as_text=True)
        assert "/ai" not in body
        assert resp.headers.get("X-Content-Type-Options") == "nosniff"
        assert resp.headers.get("X-Frame-Options") == "SAMEORIGIN"

    assert client.get("/ai").status_code == 404
    assert client.post("/ai").status_code == 404


def test_manual_prediction_and_api_simulate(client):
    resp = client.post("/manual", data={"models": ["CatBoost", "LightGBM"], "operating_mode": "balanced"})
    assert resp.status_code == 200
    body = resp.get_data(as_text=True)
    assert "Konsensus Multi-Model" in body
    assert "Penjelasan Prediksi Lokal" in body
    assert "lightcurve-canvas" in body

    # Reject physically invalid negative period cleanly (stays 200 with flash error)
    bad = client.post("/manual", data={"feature_orbital_period_days": "-10", "models": ["CatBoost"]})
    assert bad.status_code == 200
    assert "batas fisik minimum" in bad.get_data(as_text=True)

    # Live simulate API
    sim_ok = client.post("/api/simulate", json={"features": {"orbital_period_days": 5.0, "transit_depth_ppm": 2000.0}})
    assert sim_ok.status_code == 200
    payload = sim_ok.get_json()
    assert payload["ok"] is True
    assert len(payload["transit_data"]["flux"]) == 361

    sim_bad = client.post("/api/simulate", json={"features": {"orbital_period_days": "not-a-number"}})
    assert sim_bad.status_code == 400


def test_batch_candidates_triage_and_sanitized_csv_upload_download(client):
    # 1. Bundled TESS unvetted CANDIDATE triage
    resp = client.post(
        "/batch",
        data={
            "dataset_key": "tess",
            "data_source": "bundled",
            "candidates_only": "1",
            "top_k": "10",
            "models": ["CatBoost", "LightGBM"],
        },
    )
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)
    assert "Peringkat Konsensus Multi-Model" in html
    assert "CANDIDATE" in html

    # 2. Upload CSV containing formula injection attempt in ID column -> export must escape it!
    malicious_csv = pd.DataFrame([{
        "unified_id": "=CMD|' /C calc'!A0",
        "orbital_period_days": 12.5,
        "transit_duration_hr": 3.2,
        "transit_depth_ppm": 850.0,
        "planet_radius_rearth": 2.4,
        "equilibrium_temp_k": 750.0,
        "insolation_flux_earth": 60.0,
        "stellar_teff_k": 5700.0,
        "stellar_radius_rsun": 1.0,
        "stellar_logg_cgs": 4.44,
        "magnitude": 11.8,
    }]).to_csv(index=False).encode("utf-8")

    up = client.post(
        "/batch",
        data={
            "dataset_key": "all",
            "data_source": "upload",
            "models": ["CatBoost"],
            "data_file": (io.BytesIO(malicious_csv), "targets.csv"),
        },
        content_type="multipart/form-data",
    )
    assert up.status_code == 200
    up_html = up.get_data(as_text=True)
    import re
    m = re.search(r"/download/([a-zA-Z0-9_]+)", up_html)
    assert m is not None, "Download link missing from batch response"
    dl = client.get(f"/download/{m.group(1)}")
    assert dl.status_code == 200
    csv_text = dl.get_data(as_text=True)
    assert "'=CMD" in csv_text


def test_search_cross_mission_and_eval_report_serving(client):
    resp = client.post("/search", data={"query": "Kepler-1 b", "dataset_key": "all", "models": ["CatBoost", "LightGBM"]})
    assert resp.status_code == 200
    body = resp.get_data(as_text=True)
    assert "K00001.01" in body
    assert "2140.01" in body  # Cross-mission TESS sibling!
    assert "Alasan Prediksi (SHAP Lokal)" in body

    # Evaluation charts & confusion matrices served safely
    assert client.get("/reports/eval/calibration_curves.png").status_code == 200
    assert client.get("/reports/cm/consensus_ensemble.png").status_code == 200
    assert client.get("/reports/eval/benchmark_summary.json").status_code == 404  # non-PNG blocked


def test_observatory_ui_assets_deep_links_and_diagnostics(client):
    # No dead parallax.js references anywhere
    for route in ("/", "/manual", "/batch", "/search", "/project", "/about"):
        html = client.get(route).get_data(as_text=True)
        assert "parallax.js" not in html
        assert "ui_core.js" in html
        assert "glossary-drawer" in html

    # /manual hydrates deep-link parameters from /search cleanly
    deep = client.get("/manual?feature_orbital_period_days=2.4706&target_label=Kepler-1+b")
    assert deep.status_code == 200
    deep_html = deep.get_data(as_text=True)
    assert "transit_physics.js" in deep_html
    assert "transit_instrument.js" in deep_html
    assert 'value="2.4706"' in deep_html

    # /search spotlight embeds live transit instrument & link to /manual
    sr = client.post("/search", data={"query": "Kepler-1 b", "dataset_key": "all", "models": ["CatBoost"]})
    assert sr.status_code == 200
    sr_html = sr.get_data(as_text=True)
    assert "search-transit-instrument" in sr_html
    assert "search-spotlight-features-json" in sr_html
    assert "Muat &amp; Eksperimen Parameter di Manual Lab" in sr_html

    # /project includes interactive feature importance & confusion matrix tabs
    pr = client.get("/project")
    assert pr.status_code == 200
    pr_html = pr.get_data(as_text=True)
    assert "project-fi-json" in pr_html
    assert "data-cm-tab" in pr_html
    assert "project_page.js" in pr_html
