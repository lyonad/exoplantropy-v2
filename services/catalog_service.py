"""Catalog management, tolerant CSV column mapping, cross-mission linking, and search."""
from __future__ import annotations

import difflib
import re
import threading
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from scripts.common import (
    FEATURE_COLUMN_ALIASES,
    METADATA_COLUMN_ALIASES,
    STANDARD_FEATURES,
)
from scripts.physics import R_SUN_TO_R_EARTH, sanitize_physical_dataframe
from services.security_utils import MAX_UPLOAD_ROWS, validate_uploaded_csv_file

# Explicit mission prefix -> compatible catalog mission / token namespace
_PREFIX_NAMESPACE_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("TESS_TOI", re.compile(r"^toi[\s\-_]+|^toi(?=\d)", re.IGNORECASE)),
    ("TESS_TIC", re.compile(r"^tic[\s\-_]*\d", re.IGNORECASE)),
    ("K2_EPIC", re.compile(r"^epic[\s\-_]*\d", re.IGNORECASE)),
    ("K2_NAME", re.compile(r"^k2[\s\-_]+\d", re.IGNORECASE)),
    ("KEPLER_KIC", re.compile(r"^(?:kepid|kic)[\s\-_]*\d", re.IGNORECASE)),
    ("KEPLER_KOI", re.compile(r"^(?:koi[\s\-_]*\d|k0*\d+(?:\.\d+)?$)", re.IGNORECASE)),
    ("KEPLER_NAME", re.compile(r"^kepler[\s\-_]*\d", re.IGNORECASE)),
)

_NAMESPACE_ALLOWED_MISSION: Dict[str, str] = {
    "TESS_TOI": "TESS",
    "TESS_TIC": "TESS",
    "K2_EPIC": "K2",
    "K2_NAME": "K2",
    "KEPLER_KIC": "KEPLER",
    "KEPLER_KOI": "KEPLER",
    "KEPLER_NAME": "KEPLER",
}

_SEARCH_INDEX_LOCK = threading.RLock()
_SEARCH_INDEX_CACHE: "OrderedDict[Tuple[Any, ...], Dict[str, Any]]" = OrderedDict()
_MAX_SEARCH_INDEX_ENTRIES = 8


def clear_search_index_cache() -> None:
    """Clear prebuilt in-memory catalog search indices."""
    with _SEARCH_INDEX_LOCK:
        _SEARCH_INDEX_CACHE.clear()


def _extract_query_namespace(raw: str) -> Optional[str]:
    """Detect explicit mission/catalog prefix in a search query (e.g. `TOI 100` -> `TESS_TOI`)."""
    s = str(raw or "").strip()
    if not s:
        return None
    for ns, pat in _PREFIX_NAMESPACE_PATTERNS:
        if pat.match(s):
            return ns
    return None


def _token_namespace(col_name: str, token: str, row_mission: str) -> Optional[str]:
    """Infer the catalog namespace of a stored metadata token."""
    tl = token.strip().lower()
    if not tl:
        return None
    if col_name == "cross_mission_ids" and ":" in tl:
        prefix, rest = tl.split(":", 1)
        m = prefix.strip().upper()
        if m == "TESS":
            return "TESS_TOI"
        if m == "K2":
            return "K2_NAME"
        if m == "KEPLER":
            return "KEPLER_KOI"
        return _extract_query_namespace(rest)
    explicit = _extract_query_namespace(tl)
    if explicit:
        return explicit
    mission_u = row_mission.upper()
    if col_name == "stellar_id":
        if mission_u == "KEPLER":
            return "KEPLER_KIC"
        if mission_u == "TESS":
            return "TESS_TIC"
        if mission_u == "K2":
            return "K2_EPIC"
    if col_name == "unified_id":
        if mission_u == "TESS":
            return "TESS_TOI"
        if mission_u == "K2":
            return "K2_NAME"
        if mission_u == "KEPLER":
            return "KEPLER_KOI"
    return None


def _namespaces_compatible(query_ns: Optional[str], tok_ns: Optional[str], row_mission: str, col_name: str) -> bool:
    """Return True if a stored token is eligible to match a namespaced query."""
    if query_ns is None:
        return True
    if tok_ns == query_ns:
        return True
    # Allow cross-mission token explicitly tagged with matching mission (e.g. TESS:2140.01)
    expected_mission = _NAMESPACE_ALLOWED_MISSION.get(query_ns)
    if col_name == "cross_mission_ids" and tok_ns is not None:
        return _NAMESPACE_ALLOWED_MISSION.get(tok_ns) == expected_mission
    # For stellar vs planet namespaces within same mission: keep strict so `TOI 100`
    # matches TOI numbers (not arbitrary TIC IDs starting with 100) and `EPIC 700` never matches Kepler KIC!
    if query_ns in {"TESS_TOI", "TESS_TIC", "K2_EPIC", "KEPLER_KIC"}:
        return tok_ns == query_ns
    return row_mission.upper() == expected_mission


def normalize_identifier_token(raw: str) -> str:
    """Normalize astronomical IDs across Kepler, K2, and TESS conventions.

    Examples:
      - 'KOI 752'       -> 'k752'
      - 'K00752.01'     -> 'k752.01'
      - 'TOI-700.01'    -> '700.01'
      - 'KEPID 10797460'-> '10797460'
      - 'KIC 10797460'  -> '10797460'
      - 'TIC 150428135' -> '150428135'
      - 'EPIC 201912552'-> '201912552'
      - 'Kepler-22 b'   -> 'kepler22b'
    """
    s = str(raw or "").strip().lower()
    if not s or s in {"nan", "none"}:
        return ""
    # Strip common catalog prefixes to canonical core
    s = re.sub(r"^(kepid|kic|tic|epic|toi)[\s\-_]*", "", s)
    # Normalize KOI / K00752 -> k752 (strip leading zeros after 'k')
    m_koi = re.match(r"^(?:koi[\s\-_]*|k)0*(\d+(?:\.\d+)?)$", s)
    if m_koi:
        return f"k{m_koi.group(1)}"
    # Remove spaces, hyphens, underscores while preserving dots
    s = re.sub(r"[\s\-_]+", "", s)
    return s


def map_uploaded_csv_columns(
    raw_df: pd.DataFrame,
    depth_unit_mode: str = "auto",
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], Dict[str, Any]]:
    """Map an uploaded CSV (standard OR raw NASA Kepler/K2/TESS columns) onto the 10 standard features.

    Safely deduplicates repeated CSV column headers without crashing, detects K2 percent
    transit depth (`pl_trandep`) using both astrophysical `(R_p/R_*)²` consistency and
    column provenance (or honors explicit `depth_unit_mode` = `ppm` / `percent`), and
    reports every harmonization decision transparently.
    """
    if len(raw_df) == 0:
        raise ValueError("Berkas CSV tidak memiliki baris data.")
    if len(raw_df) > MAX_UPLOAD_ROWS:
        raise ValueError(
            f"Jumlah baris CSV ({len(raw_df):,}) melebihi batas maksimum {MAX_UPLOAD_ROWS:,} baris per batch."
        )

    unit_mode = (depth_unit_mode or "auto").strip().lower()
    if unit_mode not in {"auto", "ppm", "percent"}:
        unit_mode = "auto"

    # Case-insensitive positional lookup that handles duplicate exact CSV headers cleanly
    lower_to_positions: Dict[str, List[int]] = {}
    duplicate_headers: List[str] = []
    for pos, col_name in enumerate(raw_df.columns):
        key = str(col_name).strip().lower()
        if key in lower_to_positions:
            if str(col_name) not in duplicate_headers:
                duplicate_headers.append(str(col_name))
            lower_to_positions[key].append(pos)
        else:
            lower_to_positions[key] = [pos]

    def _select_series(lower_key: str) -> Tuple[str, pd.Series]:
        positions = lower_to_positions[lower_key]
        # Prefer the first duplicate column that has the most non-null entries
        best_pos = positions[0]
        if len(positions) > 1:
            best_pos = max(positions, key=lambda idx: int(raw_df.iloc[:, idx].notna().sum()))
        return str(raw_df.columns[best_pos]), raw_df.iloc[:, best_pos]

    mapped_features: Dict[str, pd.Series] = {}
    column_mapping: Dict[str, str] = {}
    missing_features: List[str] = []

    for std_col in STANDARD_FEATURES:
        aliases = FEATURE_COLUMN_ALIASES.get(std_col, (std_col,))
        matched_key: Optional[str] = None
        for alias in aliases:
            al = alias.lower()
            if al in lower_to_positions:
                matched_key = al
                break
        if matched_key is not None:
            orig_name, col_series = _select_series(matched_key)
            mapped_features[std_col] = pd.to_numeric(col_series, errors="coerce")
            column_mapping[std_col] = orig_name
        else:
            missing_features.append(std_col)

    if len(missing_features) == len(STANDARD_FEATURES):
        raise ValueError(
            "Tidak ada kolom fitur yang dikenali pada berkas CSV. "
            "Gunakan 10 kolom standar Exoplantropy-v2 atau kolom standar NASA Kepler/K2/TESS."
        )

    # Allow tolerant upload if >= 6 of 10 core features exist (missing columns become NaN -> imputed)
    if len(missing_features) > 4:
        raise ValueError(
            "Terlalu banyak kolom fitur yang hilang ("
            + ", ".join(missing_features)
            + "). Minimal 6 dari 10 kolom fitur wajib tersedia."
        )

    for col in missing_features:
        mapped_features[col] = pd.Series(np.nan, index=raw_df.index, dtype=float)

    features = pd.DataFrame(mapped_features, index=raw_df.index)[list(STANDARD_FEATURES)]

    unit_notes: List[str] = []
    if duplicate_headers:
        unit_notes.append(
            "Terdeteksi nama kolom duplikat pada CSV ("
            + ", ".join(duplicate_headers[:5])
            + "): sistem memilih kolom dengan data valid terbanyak secara otomatis."
        )

    # Transit depth unit harmonization (% -> ppm)
    depth_source = column_mapping.get("transit_depth_ppm", "").lower()
    dep_vals = features["transit_depth_ppm"].dropna()
    if unit_mode == "percent":
        if not dep_vals.empty:
            features["transit_depth_ppm"] = features["transit_depth_ppm"] * 10_000.0
            unit_notes.append("Mode satuan persen (%) dipilih manual: `transit_depth_ppm` dikonversi ×10.000 ke ppm.")
    elif unit_mode == "ppm":
        unit_notes.append("Mode satuan ppm dipilih manual: tidak ada konversi persentase otomatis yang diterapkan.")
    elif depth_source == "pl_trandep" and not dep_vals.empty:
        # Astrophysical cross-check against geometric depth (R_p / R_*)^2 * 1e6 whenever Rp & R* exist
        rp = features["planet_radius_rearth"]
        rs = features["stellar_radius_rsun"]
        valid_geom = (features["transit_depth_ppm"] > 0) & (rp > 0) & (rs > 0)
        should_convert = False
        reason = ""

        if valid_geom.any():
            geom_ppm = ((rp[valid_geom] / (rs[valid_geom] * R_SUN_TO_R_EARTH)) ** 2) * 1_000_000.0
            ratios = features.loc[valid_geom, "transit_depth_ppm"] / np.clip(geom_ppm, 1e-3, None)
            med_ratio = float(ratios.median())
            # In percent units, obs / geom_ppm sits around ~1e-4 (far below 0.005),
            # whereas obs * 10_000 / geom_ppm lands near ~1.0 (within physical 0.05..20x range).
            if med_ratio < 0.005 and 0.05 <= (med_ratio * 10_000.0) <= 25.0:
                should_convert = True
                reason = (
                    "Terdeteksi format persen (%) pada `pl_trandep` (rasio terhadap kedalaman geometris "
                    f"(R_p/R_*)² ≈ {med_ratio:.5f}): nilai otomatis dikonversi ×10.000 ke ppm."
                )
        else:
            # Fallback column provenance heuristic when Rp/R* are absent
            has_k2_hint = (
                ("pl_trandur" in lower_to_positions or "sy_kepmag" in lower_to_positions or "epic_hostname" in lower_to_positions)
                and "pl_trandurh" not in lower_to_positions
                and "st_tmag" not in lower_to_positions
            )
            if has_k2_hint and float(dep_vals.median()) < 25.0:
                should_convert = True
                reason = (
                    "Terdeteksi format K2 (`pl_trandep` dalam persen %): nilai otomatis dikonversi ×10.000 ke ppm."
                )

        if should_convert:
            features["transit_depth_ppm"] = features["transit_depth_ppm"] * 10_000.0
            unit_notes.append(reason)

    # Sanitize physically impossible numeric values to NaN (handled by pipeline median imputer)
    features, anomaly_counts = sanitize_physical_dataframe(features, STANDARD_FEATURES)

    # Map optional metadata columns (using deduplicated positional lookup)
    meta_dict: Dict[str, pd.Series] = {}
    meta_mapping: Dict[str, str] = {}
    for std_meta, aliases in METADATA_COLUMN_ALIASES.items():
        for alias in aliases:
            al = alias.lower()
            if al in lower_to_positions:
                orig_name, col_series = _select_series(al)
                meta_dict[std_meta] = col_series
                meta_mapping[std_meta] = orig_name
                break

    metadata = pd.DataFrame(meta_dict, index=raw_df.index) if meta_dict else None

    report: Dict[str, Any] = {
        "row_count": int(len(features)),
        "column_mapping": column_mapping,
        "metadata_mapping": meta_mapping,
        "missing_imputed_columns": missing_features,
        "sanitized_anomalies": {k: v for k, v in anomaly_counts.items() if v > 0},
        "unit_notes": unit_notes,
        "duplicate_columns": duplicate_headers,
    }
    return features, metadata, report


def read_and_validate_uploaded_csv(
    uploaded_file,
    depth_unit_mode: str = "auto",
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], Dict[str, Any]]:
    """Read, security-validate, and column-harmonize an uploaded CSV file."""
    bio = validate_uploaded_csv_file(uploaded_file)
    try:
        raw_df = pd.read_csv(bio, comment="#", na_values=["", " ", "NA", "null", "None"], low_memory=False)
    except Exception as exc:
        raise ValueError(f"Berkas CSV tidak dapat dibaca: {exc}") from exc

    return map_uploaded_csv_columns(raw_df, depth_unit_mode=depth_unit_mode)


def _get_or_build_search_index(metadata: pd.DataFrame) -> Dict[str, Any]:
    """Build or retrieve a cached O(1)/indexed token table for fast namespace-aware search."""
    search_cols = tuple(
        c for c in ("unified_id", "alt_names", "stellar_id", "cross_mission_ids") if c in metadata.columns
    )
    n = len(metadata)
    first_uid = str(metadata["unified_id"].iloc[0]) if ("unified_id" in metadata.columns and n > 0) else ""
    last_uid = str(metadata["unified_id"].iloc[-1]) if ("unified_id" in metadata.columns and n > 0) else ""
    cache_key = (n, search_cols, first_uid, last_uid)

    with _SEARCH_INDEX_LOCK:
        cached = _SEARCH_INDEX_CACHE.get(cache_key)
        if cached is not None:
            _SEARCH_INDEX_CACHE.move_to_end(cache_key)
            return cached

    missions = (
        metadata["mission"].fillna("").astype(str).to_numpy()
        if "mission" in metadata.columns
        else np.full(n, "", dtype=object)
    )
    cols_arrays = [(c, metadata[c].fillna("").astype(str).to_numpy()) for c in search_cols]

    exact_map: Dict[str, List[Tuple[int, Optional[str], str, str]]] = {}
    norm_map: Dict[str, List[Tuple[int, Optional[str], str, str]]] = {}
    # Compact flat list for prefix/substring scans: (row_idx, lower_tok, norm_tok, tok_ns, row_mission, col_name)
    all_entries: List[Tuple[int, str, str, Optional[str], str, str]] = []
    fuzzy_keys_by_ns: Dict[Optional[str], Dict[str, int]] = {None: {}}

    for i in range(n):
        row_mission = str(missions[i]).strip().upper()
        for col_name, arr in cols_arrays:
            val = arr[i]
            if not val:
                continue
            parts = [p.strip() for p in val.split("|") if p.strip()] if "|" in val else [val.strip()]
            for tok in parts:
                tl = tok.lower()
                # For cross_mission_ids like `TESS:2140.01`, index the bare ID after `:` cleanly too
                raw_for_norm = tok.split(":", 1)[1].strip() if (col_name == "cross_mission_ids" and ":" in tok) else tok
                tn = normalize_identifier_token(raw_for_norm)
                tok_ns = _token_namespace(col_name, tok, row_mission)

                exact_map.setdefault(tl, []).append((i, tok_ns, row_mission, col_name))
                if tn:
                    norm_map.setdefault(tn, []).append((i, tok_ns, row_mission, col_name))
                all_entries.append((i, tl, tn, tok_ns, row_mission, col_name))

                if col_name in {"unified_id", "alt_names"} and tn:
                    if tn not in fuzzy_keys_by_ns[None]:
                        fuzzy_keys_by_ns[None][tn] = i
                    ns_bucket = fuzzy_keys_by_ns.setdefault(tok_ns, {})
                    if tn not in ns_bucket:
                        ns_bucket[tn] = i

    index_obj = {
        "exact_map": exact_map,
        "norm_map": norm_map,
        "all_entries": all_entries,
        "fuzzy_keys_by_ns": fuzzy_keys_by_ns,
    }
    with _SEARCH_INDEX_LOCK:
        _SEARCH_INDEX_CACHE[cache_key] = index_obj
        _SEARCH_INDEX_CACHE.move_to_end(cache_key)
        while len(_SEARCH_INDEX_CACHE) > _MAX_SEARCH_INDEX_ENTRIES:
            _SEARCH_INDEX_CACHE.popitem(last=False)
    return index_obj


def search_catalog_indices(
    metadata: pd.DataFrame,
    query: str,
    max_results: int = 12,
) -> Tuple[List[int], str]:
    """Search catalog metadata robustly with namespace-aware prefix normalization and typo tolerance.

    Prevents cross-mission prefix collisions (e.g. `TOI 100` or `EPIC 700` never match
    unrelated Kepler KEPIDs/KICs starting with `100` or `700`) and uses a prebuilt
    in-memory index to avoid per-request `O(N)` regex scans.

    Returns `(matched_positional_indices, match_mode)` where `match_mode` is one of
    `'exact'`, `'normalized'`, `'prefix'`, `'substring'`, `'fuzzy'`, or `'none'`.
    """
    q = str(query or "").strip()
    if not q or metadata.empty:
        return [], "none"

    search_cols = [c for c in ("unified_id", "alt_names", "stellar_id", "cross_mission_ids") if c in metadata.columns]
    if not search_cols:
        return [], "none"

    q_lower = q.lower()
    q_norm = normalize_identifier_token(q)
    q_ns = _extract_query_namespace(q)
    idx = _get_or_build_search_index(metadata)

    def _dedup_hits(candidates: List[int]) -> List[int]:
        seen: set[int] = set()
        out: List[int] = []
        for pos in candidates:
            if pos not in seen:
                seen.add(pos)
                out.append(pos)
                if len(out) >= max_results:
                    break
        return out

    # 1. Exact O(1) lookup (namespace-checked)
    exact_hits = _dedup_hits([
        row_i for row_i, tok_ns, row_m, col_n in idx["exact_map"].get(q_lower, [])
        if _namespaces_compatible(q_ns, tok_ns, row_m, col_n)
    ])
    if exact_hits:
        return exact_hits, "exact"

    # 2. Normalized O(1) lookup (namespace-checked)
    if q_norm:
        norm_hits = _dedup_hits([
            row_i for row_i, tok_ns, row_m, col_n in idx["norm_map"].get(q_norm, [])
            if _namespaces_compatible(q_ns, tok_ns, row_m, col_n)
        ])
        if norm_hits:
            return norm_hits, "normalized"

    # 3. Prefix & Substring scan over pre-normalized entries (zero regex during query!)
    prefix_hits: List[int] = []
    substr_hits: List[int] = []
    prefix_seen: set[int] = set()
    substr_seen: set[int] = set()

    for row_i, tl, tn, tok_ns, row_m, col_n in idx["all_entries"]:
        if not _namespaces_compatible(q_ns, tok_ns, row_m, col_n):
            continue
        if q_norm and (tn.startswith(q_norm + ".") or (len(q_norm) >= 3 and tn.startswith(q_norm))):
            if row_i not in prefix_seen:
                prefix_seen.add(row_i)
                prefix_hits.append(row_i)
        elif q_lower in tl or (q_norm and len(q_norm) >= 3 and q_norm in tn):
            if row_i not in substr_seen:
                substr_seen.add(row_i)
                substr_hits.append(row_i)

    if prefix_hits:
        return prefix_hits[:max_results], "prefix"
    if substr_hits:
        return substr_hits[:max_results], "substring"

    # 4. Typo-tolerant fallback using difflib (scoped to matching namespace if explicit prefix given)
    if q_norm:
        if q_ns is not None:
            candidates_map = idx["fuzzy_keys_by_ns"].get(q_ns, {})
        else:
            candidates_map = idx["fuzzy_keys_by_ns"].get(None, {})
        if candidates_map:
            close = difflib.get_close_matches(q_norm, list(candidates_map.keys()), n=min(max_results, 6), cutoff=0.72)
            if close:
                seen_f: List[int] = []
                for key in close:
                    row_pos = candidates_map[key]
                    if row_pos not in seen_f:
                        seen_f.append(row_pos)
                return seen_f, "fuzzy"

    return [], "none"


def build_feature_percentiles(
    row_features: pd.Series,
    catalog_features: pd.DataFrame,
) -> List[Dict[str, Any]]:
    """Compute value and catalog percentile rank for each of the 10 standard features."""
    profile: List[Dict[str, Any]] = []
    for col in STANDARD_FEATURES:
        if col not in catalog_features.columns:
            continue
        val = row_features.get(col)
        col_vals = catalog_features[col].dropna().to_numpy(dtype=float)
        if pd.isna(val) or len(col_vals) == 0:
            profile.append({
                "feature": col,
                "value": None,
                "percentile": None,
                "catalog_median": float(np.median(col_vals)) if len(col_vals) else None,
                "is_missing": True,
            })
        else:
            fval = float(val)
            pct = float(np.mean(col_vals <= fval) * 100.0)
            profile.append({
                "feature": col,
                "value": fval,
                "percentile": round(pct, 1),
                "catalog_median": float(np.median(col_vals)),
                "is_missing": False,
            })
    return profile
