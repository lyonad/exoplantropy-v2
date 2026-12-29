"""Reproducible, auditable cross-mission data harmonization pipeline.

Reads the three raw NASA Exoplanet Archive exports under `data/raw/`:
  - `kepler_koi.csv`   (Kepler Objects of Interest)
  - `k2_candidates.csv` (K2 Planets and Candidates, multi-release)
  - `tess_toi.csv`     (TESS Objects of Interest)

Applies documented astrophysical harmonization rules:
1. K2 deduplication & parameter coalescing across published releases ordered by
   `default_flag DESC, releasedate DESC` (preserves canonical disposition while
   recovering hundreds of missing peer-reviewed stellar/transit measurements).
2. Cross-mission unit alignment: converts K2 `pl_trandep` from percent (`%`)
   to parts per million (`ppm`, x 10,000) to match Kepler `koi_depth` and
   TESS `pl_trandep`.
3. Physical validity sanitization: coerces strictly impossible values
   (e.g., non-positive periods/durations/radii/fluxes or transit depths > 1e6 ppm)
   to NaN without dropping rows, logging every coerced count.
4. Host-star grouping & cross-mission sky cross-matching (<10 arcsec via cKDTree
   and union-find connected components) to produce:
   - `star_group_id` for leak-free `StratifiedGroupKFold` validation, and
   - `cross_mission_ids` linking targets observed by multiple NASA missions.
5. Enriches metadata with searchable aliases (`alt_names`, e.g. `Kepler-10 b`,
   `K2-18 b`, `TOI 700.01`, `TIC ...`) and coordinates (`ra_deg`, `dec_deg`).

Outputs:
  - `data/processed/combined_exoplanets.csv`
  - `data/processed/data_provenance.json`
  - `data/schemas/combined_schema.txt`
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

from physics import STANDARD_FEATURES, sanitize_physical_dataframe

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SCHEMAS_DIR = PROJECT_ROOT / "data" / "schemas"

KEPLER_RAW = RAW_DIR / "kepler_koi.csv"
K2_RAW = RAW_DIR / "k2_candidates.csv"
TESS_RAW = RAW_DIR / "tess_toi.csv"

OUTPUT_CSV = PROCESSED_DIR / "combined_exoplanets.csv"
PROVENANCE_JSON = PROCESSED_DIR / "data_provenance.json"
SCHEMA_TXT = SCHEMAS_DIR / "combined_schema.txt"

CROSS_MATCH_ARCSEC = 10.0


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _clean_str_series(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.strip()
        .replace({"nan": "", "None": "", "<NA>": "", "NaN": ""})
    )


def _join_aliases(*series_list: pd.Series) -> pd.Series:
    cleaned = [_clean_str_series(s) for s in series_list]
    rows: List[str] = []
    for values in zip(*cleaned):
        seen: List[str] = []
        for v in values:
            if v and v not in seen:
                seen.append(v)
        rows.append(" | ".join(seen))
    return pd.Series(rows, index=series_list[0].index, dtype=object)


def load_and_harmonize_kepler(path: Path = KEPLER_RAW) -> Tuple[pd.DataFrame, Dict[str, object]]:
    raw = pd.read_csv(path)
    disp_map = {
        "CONFIRMED": "CONFIRMED",
        "CANDIDATE": "CANDIDATE",
        "FALSE POSITIVE": "FALSE_POSITIVE",
    }
    disposition = raw["koi_disposition"].astype(str).str.strip().str.upper().map(disp_map)
    kepid_str = _clean_str_series(raw["kepid"])
    kic_alias = kepid_str.map(lambda v: f"KIC {v}" if v else "")
    kepler_name = _clean_str_series(raw.get("kepler_name", pd.Series("", index=raw.index)))

    df = pd.DataFrame({
        "unified_id": _clean_str_series(raw["kepoi_name"]),
        "stellar_id": kepid_str,
        "disposition": disposition,
        "mission": "KEPLER",
        "alt_names": _join_aliases(kepler_name, kic_alias),
        "ra_deg": pd.to_numeric(raw["ra"], errors="coerce"),
        "dec_deg": pd.to_numeric(raw["dec"], errors="coerce"),
        "orbital_period_days": pd.to_numeric(raw["koi_period"], errors="coerce"),
        "transit_duration_hr": pd.to_numeric(raw["koi_duration"], errors="coerce"),
        "transit_depth_ppm": pd.to_numeric(raw["koi_depth"], errors="coerce"),
        "planet_radius_rearth": pd.to_numeric(raw["koi_prad"], errors="coerce"),
        "equilibrium_temp_k": pd.to_numeric(raw["koi_teq"], errors="coerce"),
        "insolation_flux_earth": pd.to_numeric(raw["koi_insol"], errors="coerce"),
        "stellar_teff_k": pd.to_numeric(raw["koi_steff"], errors="coerce"),
        "stellar_radius_rsun": pd.to_numeric(raw["koi_srad"], errors="coerce"),
        "stellar_logg_cgs": pd.to_numeric(raw["koi_slogg"], errors="coerce"),
        "magnitude": pd.to_numeric(raw["koi_kepmag"], errors="coerce"),
    })
    meta = {
        "source_file": str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "sha256": _sha256(path),
        "raw_rows": int(len(raw)),
        "harmonized_rows": int(len(df)),
        "named_planets": int((kepler_name != "").sum()),
    }
    return df, meta


def load_and_harmonize_k2(path: Path = K2_RAW) -> Tuple[pd.DataFrame, Dict[str, object]]:
    raw = pd.read_csv(path)
    raw["_rd"] = pd.to_datetime(raw.get("releasedate"), format="mixed", errors="coerce")
    raw["_def"] = pd.to_numeric(raw.get("default_flag"), errors="coerce").fillna(0).astype(int)

    # Sort so default_flag=1 and newest release come first, then coalesce non-null
    # measurements per unique planet (`pl_name`) across peer-reviewed releases.
    sorted_raw = raw.sort_values(["_def", "_rd"], ascending=[False, False], kind="mergesort")
    coalesced = sorted_raw.groupby("pl_name", sort=False).first().reset_index()

    # Count measurements recovered by coalescing vs. naive default_flag==1 subset
    default_only = raw[raw["_def"] == 1]
    recovered_counts: Dict[str, int] = {}
    for col in ("pl_orbper", "pl_trandur", "pl_trandep", "pl_rade", "pl_eqt", "pl_insol", "st_teff", "st_rad", "st_logg"):
        if col in coalesced.columns and col in default_only.columns:
            recovered_counts[col] = int(coalesced[col].notna().sum() - default_only[col].notna().sum())

    disp_map = {
        "CONFIRMED": "CONFIRMED",
        "CANDIDATE": "CANDIDATE",
        "FALSE POSITIVE": "FALSE_POSITIVE",
        "REFUTED": "FALSE_POSITIVE",
    }
    disposition = coalesced["disposition"].astype(str).str.strip().str.upper().map(disp_map)

    # CRITICAL ASTROPHYSICS FIX: K2 `pl_trandep` is recorded in percent (%),
    # whereas Kepler (`koi_depth`) and TESS (`pl_trandep`) are in parts per million (ppm).
    depth_pct = pd.to_numeric(coalesced["pl_trandep"], errors="coerce")
    depth_ppm = depth_pct * 10_000.0

    # Use sy_kepmag with fallback to sy_tmag if sy_kepmag is missing
    mag = pd.to_numeric(coalesced["sy_kepmag"], errors="coerce")
    if "sy_tmag" in coalesced.columns:
        mag = mag.fillna(pd.to_numeric(coalesced["sy_tmag"], errors="coerce"))

    k2_name = _clean_str_series(coalesced.get("k2_name", pd.Series("", index=coalesced.index)))
    hostname = _clean_str_series(coalesced.get("hostname", pd.Series("", index=coalesced.index)))
    epic_cand = _clean_str_series(coalesced.get("epic_candname", pd.Series("", index=coalesced.index)))
    tic_id = _clean_str_series(coalesced.get("tic_id", pd.Series("", index=coalesced.index)))
    epic_host = _clean_str_series(coalesced.get("epic_hostname", pd.Series("", index=coalesced.index)))
    stellar_id = epic_host.where(epic_host != "", hostname)

    df = pd.DataFrame({
        "unified_id": _clean_str_series(coalesced["pl_name"]),
        "stellar_id": stellar_id,
        "disposition": disposition,
        "mission": "K2",
        "alt_names": _join_aliases(k2_name, epic_cand, hostname, tic_id),
        "ra_deg": pd.to_numeric(coalesced["ra"], errors="coerce"),
        "dec_deg": pd.to_numeric(coalesced["dec"], errors="coerce"),
        "orbital_period_days": pd.to_numeric(coalesced["pl_orbper"], errors="coerce"),
        "transit_duration_hr": pd.to_numeric(coalesced["pl_trandur"], errors="coerce"),
        "transit_depth_ppm": depth_ppm,
        "planet_radius_rearth": pd.to_numeric(coalesced["pl_rade"], errors="coerce"),
        "equilibrium_temp_k": pd.to_numeric(coalesced["pl_eqt"], errors="coerce"),
        "insolation_flux_earth": pd.to_numeric(coalesced["pl_insol"], errors="coerce"),
        "stellar_teff_k": pd.to_numeric(coalesced["st_teff"], errors="coerce"),
        "stellar_radius_rsun": pd.to_numeric(coalesced["st_rad"], errors="coerce"),
        "stellar_logg_cgs": pd.to_numeric(coalesced["st_logg"], errors="coerce"),
        "magnitude": mag,
    })

    meta = {
        "source_file": str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "sha256": _sha256(path),
        "raw_rows": int(len(raw)),
        "harmonized_rows": int(len(df)),
        "dedup_strategy": "sort(default_flag DESC, releasedate DESC) -> coalesce per pl_name",
        "unit_conversion": "pl_trandep [%] * 10000 -> transit_depth_ppm [ppm]",
        "measurements_recovered_by_coalescing": recovered_counts,
    }
    return df, meta


def load_and_harmonize_tess(path: Path = TESS_RAW) -> Tuple[pd.DataFrame, Dict[str, object]]:
    raw = pd.read_csv(path)
    disp_map = {
        "CP": "CONFIRMED",
        "KP": "CONFIRMED",
        "PC": "CANDIDATE",
        "APC": "CANDIDATE",
        "FP": "FALSE_POSITIVE",
        "FA": "FALSE_POSITIVE",
    }
    disposition = raw["tfopwg_disp"].astype(str).str.strip().str.upper().map(disp_map)

    toi_str = _clean_str_series(raw["toi"])
    tid_str = _clean_str_series(raw["tid"])
    toi_alias = toi_str.map(lambda v: f"TOI {v}" if v else "")
    tic_alias = tid_str.map(lambda v: f"TIC {v}" if v else "")
    ctoi_alias = _clean_str_series(raw.get("ctoi_alias", pd.Series("", index=raw.index)))

    df = pd.DataFrame({
        "unified_id": toi_str,
        "stellar_id": tid_str,
        "disposition": disposition,
        "mission": "TESS",
        "alt_names": _join_aliases(toi_alias, tic_alias, ctoi_alias),
        "ra_deg": pd.to_numeric(raw["ra"], errors="coerce"),
        "dec_deg": pd.to_numeric(raw["dec"], errors="coerce"),
        "orbital_period_days": pd.to_numeric(raw["pl_orbper"], errors="coerce"),
        "transit_duration_hr": pd.to_numeric(raw["pl_trandurh"], errors="coerce"),
        "transit_depth_ppm": pd.to_numeric(raw["pl_trandep"], errors="coerce"),
        "planet_radius_rearth": pd.to_numeric(raw["pl_rade"], errors="coerce"),
        "equilibrium_temp_k": pd.to_numeric(raw["pl_eqt"], errors="coerce"),
        "insolation_flux_earth": pd.to_numeric(raw["pl_insol"], errors="coerce"),
        "stellar_teff_k": pd.to_numeric(raw["st_teff"], errors="coerce"),
        "stellar_radius_rsun": pd.to_numeric(raw["st_rad"], errors="coerce"),
        "stellar_logg_cgs": pd.to_numeric(raw["st_logg"], errors="coerce"),
        "magnitude": pd.to_numeric(raw["st_tmag"], errors="coerce"),
    })
    meta = {
        "source_file": str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "sha256": _sha256(path),
        "raw_rows": int(len(raw)),
        "harmonized_rows": int(len(df)),
    }
    return df, meta


def assign_star_groups_and_cross_matches(
    df: pd.DataFrame,
    radius_arcsec: float = CROSS_MATCH_ARCSEC,
) -> Tuple[pd.Series, pd.Series, Dict[str, int]]:
    """Build connected host-star groups across multi-planet systems and missions.

    Two rows are placed in the same `star_group_id` if:
      1. They share the same `(mission, stellar_id)` (multi-planet host star), OR
      2. Their sky coordinates `(ra_deg, dec_deg)` lie within `radius_arcsec`
         (cross-mission observation of the exact same star, e.g., Kepler + TESS).
    """
    n = len(df)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    # 1. Link rows sharing the same (mission, stellar_id)
    stellar_keys: Dict[Tuple[str, str], int] = {}
    for idx, (mission, sid) in enumerate(zip(df["mission"], df["stellar_id"])):
        if sid:
            key = (str(mission), str(sid))
            if key in stellar_keys:
                union(stellar_keys[key], idx)
            else:
                stellar_keys[key] = idx

    # 2. Link rows within sky radius_arcsec using 3D unit-sphere cKDTree
    valid_pos = df["ra_deg"].notna() & df["dec_deg"].notna()
    valid_indices = np.flatnonzero(valid_pos.to_numpy())
    if len(valid_indices) > 0:
        ra_rad = np.deg2rad(df["ra_deg"].to_numpy()[valid_indices])
        dec_rad = np.deg2rad(df["dec_deg"].to_numpy()[valid_indices])
        xyz = np.column_stack([
            np.cos(dec_rad) * np.cos(ra_rad),
            np.cos(dec_rad) * np.sin(ra_rad),
            np.sin(dec_rad),
        ])
        # Chord length for small angle theta: 2 * sin(theta / 2) ~= theta
        max_chord = 2.0 * np.sin(np.deg2rad(radius_arcsec / 3600.0) / 2.0)
        tree = cKDTree(xyz)
        for i_local, j_local in tree.query_pairs(r=max_chord):
            union(int(valid_indices[i_local]), int(valid_indices[j_local]))

    roots = [find(i) for i in range(n)]
    # Assign compact deterministic group IDs
    root_to_gid: Dict[int, str] = {}
    group_members: Dict[str, List[int]] = {}
    group_ids: List[str] = []
    for idx, r in enumerate(roots):
        if r not in root_to_gid:
            root_to_gid[r] = f"SG{len(root_to_gid) + 1:05d}"
        gid = root_to_gid[r]
        group_ids.append(gid)
        group_members.setdefault(gid, []).append(idx)

    # Identify cross-mission references for each row
    cross_refs: List[str] = [""] * n
    cross_mission_groups = 0
    cross_mission_rows = 0
    multi_object_groups = 0

    missions_arr = df["mission"].to_numpy()
    ids_arr = df["unified_id"].to_numpy()

    for gid, members in group_members.items():
        if len(members) > 1:
            multi_object_groups += 1
        member_missions = {missions_arr[m] for m in members}
        if len(member_missions) > 1:
            cross_mission_groups += 1
            for m in members:
                others = [
                    f"{missions_arr[o]}:{ids_arr[o]}"
                    for o in members
                    if o != m and missions_arr[o] != missions_arr[m]
                ]
                if others:
                    cross_refs[m] = " | ".join(others)
                    cross_mission_rows += 1

    stats = {
        "unique_star_groups": len(root_to_gid),
        "multi_object_star_groups": multi_object_groups,
        "cross_mission_star_groups": cross_mission_groups,
        "cross_mission_linked_rows": cross_mission_rows,
        "sky_match_tolerance_arcsec": radius_arcsec,
    }
    return (
        pd.Series(group_ids, index=df.index, dtype=object),
        pd.Series(cross_refs, index=df.index, dtype=object),
        stats,
    )


def write_schema_documentation(df: pd.DataFrame, provenance: Dict[str, object]) -> None:
    counts_by_mission = df["mission"].value_counts().to_dict()
    disp_counts = df["disposition"].value_counts().to_dict()
    lines = [
        "# Unified Cross-Mission Exoplanet Dataset Schema",
        "# Generated by: scripts/prepare_data.py",
        "# Provenance report: data/processed/data_provenance.json",
        "#",
        f"# Total rows (combined_exoplanets.csv): {len(df):,}",
        f"#   - KEPLER : {counts_by_mission.get('KEPLER', 0):,} rows (from data/raw/kepler_koi.csv)",
        f"#   - TESS   : {counts_by_mission.get('TESS', 0):,} rows (from data/raw/tess_toi.csv)",
        f"#   - K2     : {counts_by_mission.get('K2', 0):,} rows (deduplicated & coalesced by pl_name from data/raw/k2_candidates.csv)",
        "#",
        "# Unified disposition breakdown:",
        f"#   - CONFIRMED      : {disp_counts.get('CONFIRMED', 0):,} (Kepler CONFIRMED | K2 CONFIRMED | TESS CP, KP)",
        f"#   - FALSE_POSITIVE : {disp_counts.get('FALSE_POSITIVE', 0):,} (Kepler FALSE POSITIVE | K2 FALSE POSITIVE, REFUTED | TESS FP, FA)",
        f"#   - CANDIDATE      : {disp_counts.get('CANDIDATE', 0):,} (Kepler CANDIDATE | K2 CANDIDATE | TESS PC, APC -- unvetted inference pool)",
        "#",
        "# Key harmonization guarantees:",
        "#   - K2 transit depth (`pl_trandep`) converted from % to ppm (x 10,000) to match Kepler & TESS.",
        "#   - Physically impossible non-positive values and transit depths > 1,000,000 ppm sanitized to NaN.",
        f"#   - Host stars grouped across multi-planet systems and missions (<10 arcsec): {provenance['star_grouping']['unique_star_groups']:,} groups.",
        "",
        "## Metadata / Identifier Columns (9)",
        "- unified_id            : Canonical mission candidate ID (Kepler kepoi_name, TESS toi, or K2 pl_name)",
        "- stellar_id            : Host star identifier (Kepler kepid, TESS tid, or K2 epic_hostname)",
        "- disposition           : Unified disposition (CONFIRMED, FALSE_POSITIVE, CANDIDATE)",
        "- mission               : Source NASA mission (KEPLER, K2, or TESS)",
        "- alt_names             : Pipe-delimited aliases (e.g. Kepler-10 b, KIC ..., K2-18 b, TOI ..., TIC ...)",
        "- ra_deg                : Right Ascension [decimal degrees]",
        "- dec_deg               : Declination [decimal degrees]",
        "- star_group_id         : Connected host-star group ID (multi-planet & cross-mission <10 arcsec)",
        "- cross_mission_ids     : Linked candidate IDs observed in other NASA missions for the same host star",
        "",
        "## Standardized Model Feature Columns (10)",
        "- orbital_period_days   : Orbital period [days] (Kepler koi_period, TESS/K2 pl_orbper)",
        "- transit_duration_hr   : Transit duration [hours] (Kepler koi_duration, TESS pl_trandurh, K2 pl_trandur)",
        "- transit_depth_ppm     : Transit depth [ppm] (Kepler koi_depth, TESS pl_trandep, K2 pl_trandep * 10000)",
        "- planet_radius_rearth  : Planet radius [Earth radii] (Kepler koi_prad, TESS/K2 pl_rade)",
        "- equilibrium_temp_k    : Planet equilibrium temperature [K] (Kepler koi_teq, TESS/K2 pl_eqt)",
        "- insolation_flux_earth : Insolation flux [Earth flux] (Kepler koi_insol, TESS/K2 pl_insol)",
        "- stellar_teff_k        : Stellar effective temperature [K] (Kepler koi_steff, TESS/K2 st_teff)",
        "- stellar_radius_rsun   : Stellar radius [Solar radii] (Kepler koi_srad, TESS/K2 st_rad)",
        "- stellar_logg_cgs      : Stellar surface gravity [log10(cm/s^2)] (Kepler koi_slogg, TESS/K2 st_logg)",
        "- magnitude             : Mission photometric magnitude (Kepler koi_kepmag, TESS st_tmag, K2 sy_kepmag/sy_tmag)",
    ]
    SCHEMAS_DIR.mkdir(parents=True, exist_ok=True)
    SCHEMA_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_combined_dataset() -> Tuple[pd.DataFrame, Dict[str, object]]:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    kepler_df, kepler_meta = load_and_harmonize_kepler()
    tess_df, tess_meta = load_and_harmonize_tess()
    k2_df, k2_meta = load_and_harmonize_k2()

    combined = pd.concat([kepler_df, tess_df, k2_df], ignore_index=True)

    # Sanitize physically impossible numeric values to NaN
    combined, anomaly_counts = sanitize_physical_dataframe(combined, STANDARD_FEATURES)

    # Group host stars & cross-match stars observed across missions
    star_groups, cross_refs, grouping_stats = assign_star_groups_and_cross_matches(combined)
    combined["star_group_id"] = star_groups
    combined["cross_mission_ids"] = cross_refs

    # Order columns cleanly: original 4 identifiers first, then 10 features, then enriched metadata
    ordered_cols = [
        "unified_id",
        "stellar_id",
        "disposition",
        "mission",
        *STANDARD_FEATURES,
        "alt_names",
        "ra_deg",
        "dec_deg",
        "star_group_id",
        "cross_mission_ids",
    ]
    combined = combined[ordered_cols]

    # Compute missingness and cross-tab statistics for provenance
    mission_disp = (
        pd.crosstab(combined["mission"], combined["disposition"])
        .to_dict(orient="index")
    )
    missing_pct_by_mission = {
        mission: {
            col: round(float(grp[col].isna().mean() * 100.0), 2)
            for col in STANDARD_FEATURES
        }
        for mission, grp in combined.groupby("mission")
    }

    # Verify transit depth consistency median across missions after unit alignment
    depth_consistency_check: Dict[str, float] = {}
    for mission, grp in combined.groupby("mission"):
        sub = grp[["transit_depth_ppm", "planet_radius_rearth", "stellar_radius_rsun"]].dropna()
        if not sub.empty:
            exp_ppm = ((sub["planet_radius_rearth"] / (sub["stellar_radius_rsun"] * 109.07637)) ** 2) * 1e6
            ratio = sub["transit_depth_ppm"] / exp_ppm.where(exp_ppm > 0)
            depth_consistency_check[str(mission)] = round(float(ratio.median()), 4)

    provenance: Dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "pipeline_script": "scripts/prepare_data.py",
        "output_file": str(OUTPUT_CSV.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "total_rows": int(len(combined)),
        "vetted_rows": int(combined["disposition"].isin(["CONFIRMED", "FALSE_POSITIVE"]).sum()),
        "unvetted_candidate_rows": int((combined["disposition"] == "CANDIDATE").sum()),
        "sources": {
            "kepler": kepler_meta,
            "tess": tess_meta,
            "k2": k2_meta,
        },
        "sanitized_physical_anomalies": anomaly_counts,
        "star_grouping": grouping_stats,
        "mission_x_disposition": mission_disp,
        "missing_percent_by_mission": missing_pct_by_mission,
        "median_observed_to_geometric_depth_ratio": depth_consistency_check,
    }

    combined.to_csv(OUTPUT_CSV, index=False)
    PROVENANCE_JSON.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    write_schema_documentation(combined, provenance)
    return combined, provenance


def main() -> None:
    df, prov = build_combined_dataset()
    print("=" * 72)
    print("EXOPLANTROPY-V2 DATA HARMONIZATION COMPLETE")
    print("=" * 72)
    print(f"Total rows: {len(df):,} | Vetted: {prov['vetted_rows']:,} | Candidates: {prov['unvetted_candidate_rows']:,}")
    print(f"Star groups: {prov['star_grouping']}")
    print(f"Sanitized physical anomalies: {prov['sanitized_physical_anomalies']}")
    print(f"Median obs/geom depth ratio (should be ~1.05-1.15 across all missions): {prov['median_observed_to_geometric_depth_ratio']}")
    print(f"Saved: {OUTPUT_CSV}")
    print(f"Saved: {PROVENANCE_JSON}")
    print(f"Saved: {SCHEMA_TXT}")


if __name__ == "__main__":
    main()
