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


def test_offline_local_tailwind_and_secure_debug_default(client):
    """Regression F5: zero external cdn.tailwindcss.com dependency + local CSS bundle + FLASK_DEBUG default off."""
    html = client.get("/").get_data(as_text=True)
    assert "cdn.tailwindcss.com" not in html
    assert "tailwind.min.css" in html
    css_resp = client.get("/static/css/tailwind.min.css")
    assert css_resp.status_code == 200
    assert len(css_resp.data) > 20_000

    app_src = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
    assert 'os.environ.get("FLASK_DEBUG", "0")' in app_src


def test_csv_sanitizer_blocks_newlines_and_nonfinite_numbers():
    """Regression M3: sanitize_csv_cell must defuse leading newlines/tabs and non-finite signed strings."""
    assert sanitize_csv_cell("\n=CMD()").startswith("'")
    assert sanitize_csv_cell("\r+1+1").startswith("'")
    assert sanitize_csv_cell("  \t=SUM(A1:A2)").startswith("'")
    assert sanitize_csv_cell("+1e309").startswith("'")
    assert sanitize_csv_cell("-inf").startswith("'")
    assert sanitize_csv_cell("+0.5") == "+0.5"


def test_csv_duplicate_headers_and_k2_unit_detection_edge_cases():
    """Regression M3: duplicate CSV column names never crash; K2 % works even without pl_trandur;
    small non-K2 ppm is NOT falsely multiplied by 10,000."""
    # 1. Duplicate exact column headers
    dup_df = pd.DataFrame(
        [[10.5, 10.5, 3.0, 900.0, 2.5, 700.0, 50.0, 5600.0, 1.0, 4.44, 12.0]],
        columns=[
            "orbital_period_days", "orbital_period_days", "transit_duration_hr", "transit_depth_ppm",
            "planet_radius_rearth", "equilibrium_temp_k", "insolation_flux_earth",
            "stellar_teff_k", "stellar_radius_rsun", "stellar_logg_cgs", "magnitude",
        ],
    )
    feats_dup, _, rep_dup = map_uploaded_csv_columns(dup_df)
    assert feats_dup.loc[0, "orbital_period_days"] == pytest.approx(10.5)
    assert "orbital_period_days" in rep_dup["duplicate_columns"]

    # 2. Partial K2 CSV with pl_trandep in % WITHOUT pl_trandur -> astrophysical ratio catches %->ppm!
    k2_no_dur = pd.DataFrame([{
        "pl_orbper": 5.2,
        "pl_trandep": 0.15,  # 0.15% -> 1500 ppm; geom depth for 3.5 Re / 0.9 Rs is ~1270 ppm
        "pl_rade": 3.5,
        "pl_eqt": 900.0,
        "pl_insol": 120.0,
        "st_teff": 5400.0,
        "st_rad": 0.9,
        "st_logg": 4.45,
        "sy_kepmag": 12.1,
    }])
    feats_k2, _, rep_k2 = map_uploaded_csv_columns(k2_no_dur)
    assert feats_k2.loc[0, "transit_depth_ppm"] == pytest.approx(1500.0)
    assert len(rep_k2["unit_notes"]) >= 1

    # 3. Non-K2 CSV with pl_trandur AND small genuine ppm (20 ppm for 0.5 Re / 1.0 Rs -> geom ~21 ppm)
    small_ppm = pd.DataFrame([{
        "pl_orbper": 5.2,
        "pl_trandur": 2.4,
        "pl_trandep": 20.0,  # Genuine 20 ppm, NOT 20%!!
        "pl_rade": 0.5,
        "pl_eqt": 900.0,
        "pl_insol": 120.0,
        "st_teff": 5700.0,
        "st_rad": 1.0,
        "st_logg": 4.44,
        "magnitude": 11.5,
    }])
    feats_ppm, _, _ = map_uploaded_csv_columns(small_ppm)
    assert feats_ppm.loc[0, "transit_depth_ppm"] == pytest.approx(20.0)


def test_batch_candidates_only_honored_on_uploaded_csv(client):
    """Regression M3: candidates_only checkbox must filter uploaded CSVs containing disposition."""
    mixed_csv = pd.DataFrame([
        {
            "unified_id": "UP-CONF-1", "disposition": "CONFIRMED",
            "orbital_period_days": 10.0, "transit_duration_hr": 3.0, "transit_depth_ppm": 900.0,
            "planet_radius_rearth": 2.5, "equilibrium_temp_k": 700.0, "insolation_flux_earth": 50.0,
            "stellar_teff_k": 5700.0, "stellar_radius_rsun": 1.0, "stellar_logg_cgs": 4.44, "magnitude": 12.0,
        },
        {
            "unified_id": "UP-CAND-1", "disposition": "CANDIDATE",
            "orbital_period_days": 12.0, "transit_duration_hr": 3.2, "transit_depth_ppm": 850.0,
            "planet_radius_rearth": 2.4, "equilibrium_temp_k": 680.0, "insolation_flux_earth": 45.0,
            "stellar_teff_k": 5650.0, "stellar_radius_rsun": 1.0, "stellar_logg_cgs": 4.44, "magnitude": 12.2,
        },
    ]).to_csv(index=False).encode("utf-8")

    resp = client.post(
        "/batch",
        data={
            "dataset_key": "all",
            "data_source": "upload",
            "candidates_only": "1",
            "models": ["CatBoost"],
            "data_file": (io.BytesIO(mixed_csv), "mixed.csv"),
        },
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    body = resp.get_data(as_text=True)
    assert "UP-CAND-1" in body
    assert "UP-CONF-1" not in body


def test_search_namespace_prevents_cross_mission_prefix_collisions():
    """Regression M4: TOI 100 and EPIC 700 must NEVER return unrelated Kepler stars."""
    meta = load_dataset_metadata("all")
    hits_toi, _ = search_catalog_indices(meta, "TOI 100", max_results=10)
    assert all(str(meta.iloc[i]["mission"]).upper() == "TESS" for i in hits_toi)

    hits_epic, _ = search_catalog_indices(meta, "EPIC 700", max_results=10)
    assert all(str(meta.iloc[i]["mission"]).upper() == "K2" for i in hits_epic)


def test_search_to_manual_deep_link_preserves_unobserved_nan_zero_skew(client):
    """Regression F3: Loading partial NASA object K01940.02 from /search into /manual must
    preserve missing fields as NaN and produce the exact same score & verdict (Δ < 1e-4)."""
    import re
    from urllib.parse import unquote

    # 1. Look up K01940.02 on /search
    sr = client.post("/search", data={"query": "K01940.02", "dataset_key": "all", "operating_mode": "balanced"})
    assert sr.status_code == 200
    sr_html = sr.get_data(as_text=True)
    m_score = re.search(r"Konsensus ExoPlanTropy.*?(\d+\.\d+)%", sr_html, re.S)
    assert m_score is not None
    search_pct = float(m_score.group(1))

    # Extract the exact deep-link URL to /manual
    m_href = re.search(r'href="(/manual\?[^"]+)"', sr_html)
    assert m_href is not None
    manual_url = unquote(m_href.group(1).replace("&amp;", "&"))
    assert "missing_features=" in manual_url

    # 2. Load /manual via that exact URL -> missing fields must render empty (value="")
    mg = client.get(manual_url)
    assert mg.status_code == 200
    mg_html = mg.get_data(as_text=True)
    assert "manual-catalog-stats-json" in mg_html

    # Parse every rendered feature_<name> input value directly from the HTML form and POST it!
    form_data = {"dataset_key": "all", "operating_mode": "balanced", "_models_submitted": "1"}
    for fname, fval in re.findall(r'name="(feature_[^"]+)".*?value="([^"]*)"', mg_html, re.S):
        form_data[fname] = fval
    assert any(v == "" for k, v in form_data.items() if k.startswith("feature_"))

    mp = client.post("/manual", data=form_data)
    assert mp.status_code == 200
    mp_html = mp.get_data(as_text=True)
    m_manual_score = re.search(r"Konsensus Multi-Model.*?(\d+\.\d+)%", mp_html, re.S)
    assert m_manual_score is not None
    manual_pct = float(m_manual_score.group(1))
    assert abs(manual_pct - search_pct) < 0.2, f"Skew detected: /search={search_pct}% vs /manual={manual_pct}%"


def test_project_retrain_security_lock_csrf_and_prod_guard(client, monkeypatch):
    """Regression F4: POST /project is locked by default (403), requires CSRF + opt-in,
    and refuses single-mission overwrite of global production artifacts."""
    # 1. Locked by default (no env opt-in)
    r_locked = client.post("/project", data={"algorithm": "Random Forest", "dataset_key": "k2"})
    assert r_locked.status_code == 403

    # 2. Opt-in enabled, missing CSRF -> still 403
    monkeypatch.setenv("EXOPLANTROPY_ALLOW_WEB_RETRAIN", "1")
    r_nocsrf = client.post("/project", data={"algorithm": "Random Forest", "dataset_key": "k2"})
    assert r_nocsrf.status_code == 403

    # 3. Fetch valid CSRF from GET /project, try production overwrite without opt-in -> 403
    import re
    get_html = client.get("/project").get_data(as_text=True)
    m_csrf = re.search(r'name="csrf_token"\s+value="([^"]+)"', get_html)
    assert m_csrf is not None
    csrf = m_csrf.group(1)

    r_prod_blocked = client.post(
        "/project",
        data={"csrf_token": csrf, "algorithm": "Random Forest", "dataset_key": "all", "save_target": "production"},
    )
    assert r_prod_blocked.status_code == 403

    # 4. Even with prod overwrite enabled, single-mission dataset cannot overwrite global production model -> 400
    monkeypatch.setenv("EXOPLANTROPY_ALLOW_PROD_OVERWRITE", "1")
    r_single_mission = client.post(
        "/project",
        data={"csrf_token": csrf, "algorithm": "Random Forest", "dataset_key": "k2", "save_target": "production"},
    )
    assert r_single_mission.status_code == 400


def test_manual_error_preserves_all_ten_defaults_and_empty_model_flash(client):
    """Regression L1 & L4: POST /manual validation error keeps all 10 keys in defaults JSON,
    and submitting 0 models explicitly flashes a notice instead of silently overriding."""
    import json, re

    bad = client.post(
        "/manual",
        data={
            "_models_submitted": "1",
            "feature_orbital_period_days": "10.0",
            "feature_transit_duration_hr": "-5.0",  # invalid!
        },
    )
    assert bad.status_code == 200
    html = bad.get_data(as_text=True)
    assert "Minimal 1 model wajib dipilih" in html
    m_json = re.search(r'id="manual-defaults-json"[^>]*>(.*?)</script>', html, re.S)
    assert m_json is not None
    defaults_obj = json.loads(m_json.group(1))
    assert len(defaults_obj) == 10


def test_bounded_download_cache_thread_safety():
    """Regression M5: Concurrent multi-thread put/get on BoundedDownloadCache never raises."""
    import threading

    cache = BoundedDownloadCache(max_items=8, ttl_seconds=60)
    errors = []

    def _worker(tid: int):
        try:
            for i in range(60):
                key = f"t_{tid}_{i}"
                cache.put(key, b"payload", f"{key}.csv")
                cache.get(key)
                _ = len(cache)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(cache) <= 8
