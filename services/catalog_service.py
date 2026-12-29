"""Catalog management, tolerant CSV column mapping, cross-mission linking, and search."""
from __future__ import annotations

import difflib
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from scripts.common import (
    FEATURE_COLUMN_ALIASES,
    METADATA_COLUMN_ALIASES,
    STANDARD_FEATURES,
)
from scripts.physics import sanitize_physical_dataframe
from services.security_utils import MAX_UPLOAD_ROWS, validate_uploaded_csv_file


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
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], Dict[str, Any]]:
    """Map an uploaded CSV (standard OR raw NASA Kepler/K2/TESS columns) onto the 10 standard features.

    Automatically detects K2 percent transit depth (`pl_trandep` when median < 50
    and `koi_period` is absent / `pl_trandur` is present) and reports every column
    mapping decision so the UI can show full transparency to the user.
    """
    if len(raw_df) == 0:
        raise ValueError("Berkas CSV tidak memiliki baris data.")
    if len(raw_df) > MAX_UPLOAD_ROWS:
        raise ValueError(
            f"Jumlah baris CSV ({len(raw_df):,}) melebihi batas maksimum {MAX_UPLOAD_ROWS:,} baris per batch."
        )

    # Case-insensitive lookup of original column names
    lower_to_orig = {str(c).strip().lower(): str(c) for c in raw_df.columns}

    mapped_features: Dict[str, pd.Series] = {}
    column_mapping: Dict[str, str] = {}
    missing_features: List[str] = []

    for std_col in STANDARD_FEATURES:
        aliases = FEATURE_COLUMN_ALIASES.get(std_col, (std_col,))
        matched_orig: Optional[str] = None
        for alias in aliases:
            if alias.lower() in lower_to_orig:
                matched_orig = lower_to_orig[alias.lower()]
                break
        if matched_orig is not None:
            mapped_features[std_col] = pd.to_numeric(raw_df[matched_orig], errors="coerce")
            column_mapping[std_col] = matched_orig
        else:
            missing_features.append(std_col)

    if len(missing_features) == len(STANDARD_FEATURES):
        raise ValueError(
            "Tidak ada kolom fitur yang dikenali pada berkas CSV. "
            "Gunakan 10 kolom standar Exoplantropy-v2 atau kolom standar NASA Kepler/K2/TESS."
        )

    # Allow tolerant upload if >= 6 of 10 core features exist (missing columns become NaN -> imputed)
    # Wait: if all 10 are required strictly for some callers, we also report missing_features clearly.
    if len(missing_features) > 4:
        raise ValueError(
            "Terlalu banyak kolom fitur yang hilang ("
            + ", ".join(missing_features)
            + "). Minimal 6 dari 10 kolom fitur wajib tersedia."
        )

    for col in missing_features:
        mapped_features[col] = pd.Series(np.nan, index=raw_df.index, dtype=float)

    features = pd.DataFrame(mapped_features, index=raw_df.index)[list(STANDARD_FEATURES)]

    # Detect K2 percent transit depth automatically if source column is `pl_trandep` with `pl_trandur`
    unit_notes: List[str] = []
    if column_mapping.get("transit_depth_ppm", "").lower() == "pl_trandep":
        has_k2_dur = "pl_trandur" in lower_to_orig and "pl_trandurh" not in lower_to_orig
        dep_vals = features["transit_depth_ppm"].dropna()
        if has_k2_dur and not dep_vals.empty and float(dep_vals.median()) < 25.0:
            features["transit_depth_ppm"] = features["transit_depth_ppm"] * 10_000.0
            unit_notes.append(
                "Terdeteksi format K2 (`pl_trandep` dalam persen %): nilai otomatis dikonversi ×10.000 ke ppm."
            )

    # Sanitize physically impossible numeric values to NaN (handled by pipeline median imputer)
    features, anomaly_counts = sanitize_physical_dataframe(features, STANDARD_FEATURES)

    # Map optional metadata columns
    meta_dict: Dict[str, pd.Series] = {}
    meta_mapping: Dict[str, str] = {}
    for std_meta, aliases in METADATA_COLUMN_ALIASES.items():
        for alias in aliases:
            if alias.lower() in lower_to_orig:
                orig = lower_to_orig[alias.lower()]
                meta_dict[std_meta] = raw_df[orig]
                meta_mapping[std_meta] = orig
                break

    metadata = pd.DataFrame(meta_dict, index=raw_df.index) if meta_dict else None

    report: Dict[str, Any] = {
        "row_count": int(len(features)),
        "column_mapping": column_mapping,
        "metadata_mapping": meta_mapping,
        "missing_imputed_columns": missing_features,
        "sanitized_anomalies": {k: v for k, v in anomaly_counts.items() if v > 0},
        "unit_notes": unit_notes,
    }
    return features, metadata, report


def read_and_validate_uploaded_csv(
    uploaded_file,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], Dict[str, Any]]:
    """Read, security-validate, and column-harmonize an uploaded CSV file."""
    bio = validate_uploaded_csv_file(uploaded_file)
    try:
        raw_df = pd.read_csv(bio, comment="#", na_values=["", " ", "NA", "null", "None"], low_memory=False)
    except Exception as exc:
        raise ValueError(f"Berkas CSV tidak dapat dibaca: {exc}") from exc

    return map_uploaded_csv_columns(raw_df)


def search_catalog_indices(
    metadata: pd.DataFrame,
    query: str,
    max_results: int = 12,
) -> Tuple[List[int], str]:
    """Search catalog metadata robustly with prefix normalization and typo tolerance.

    Returns `(matched_positional_indices, match_mode)` where `match_mode` is one of
    `'exact'`, `'normalized'`, `'substring'`, `'fuzzy'`, or `'none'`.
    """
    q = str(query or "").strip()
    if not q or metadata.empty:
        return [], "none"

    q_lower = q.lower()
    q_norm = normalize_identifier_token(q)
    search_cols = [c for c in ("unified_id", "alt_names", "stellar_id", "cross_mission_ids") if c in metadata.columns]
    if not search_cols:
        return [], "none"

    # Build per-row token lists once for fast exact/normalized lookup
    exact_hits: List[int] = []
    norm_hits: List[int] = []
    prefix_hits: List[int] = []
    substr_hits: List[int] = []

    cols_arrays = [metadata[c].fillna("").astype(str).to_numpy() for c in search_cols]
    n = len(metadata)

    for i in range(n):
        row_tokens: List[str] = []
        for arr in cols_arrays:
            val = arr[i]
            if not val:
                continue
            if "|" in val:
                row_tokens.extend(part.strip() for part in val.split("|") if part.strip())
            else:
                row_tokens.append(val.strip())

        matched_exact = False
        matched_norm = False
        matched_prefix = False
        matched_substr = False

        for tok in row_tokens:
            tl = tok.lower()
            if tl == q_lower:
                matched_exact = True
                break
            tn = normalize_identifier_token(tok)
            if q_norm and tn == q_norm:
                matched_norm = True
            elif q_norm and (tn.startswith(q_norm + ".") or (len(q_norm) >= 3 and tn.startswith(q_norm))):
                matched_prefix = True
            elif q_lower in tl or (q_norm and len(q_norm) >= 3 and q_norm in tn):
                matched_substr = True

        if matched_exact:
            exact_hits.append(i)
        elif matched_norm:
            norm_hits.append(i)
        elif matched_prefix:
            prefix_hits.append(i)
        elif matched_substr:
            substr_hits.append(i)

    if exact_hits:
        return exact_hits[:max_results], "exact"
    if norm_hits:
        return norm_hits[:max_results], "normalized"
    if prefix_hits:
        return prefix_hits[:max_results], "prefix"
    if substr_hits:
        return substr_hits[:max_results], "substring"

    # Typo-tolerant fallback using difflib over unified_id & primary alt_name
    candidates_map: Dict[str, int] = {}
    uid_arr = metadata["unified_id"].fillna("").astype(str).to_numpy()
    alt_arr = metadata["alt_names"].fillna("").astype(str).to_numpy() if "alt_names" in metadata.columns else None
    for i in range(n):
        u_key = normalize_identifier_token(uid_arr[i])
        if u_key and u_key not in candidates_map:
            candidates_map[u_key] = i
        if alt_arr is not None and alt_arr[i]:
            first_alt = alt_arr[i].split("|")[0].strip()
            a_key = normalize_identifier_token(first_alt)
            if a_key and a_key not in candidates_map:
                candidates_map[a_key] = i

    if q_norm:
        close = difflib.get_close_matches(q_norm, list(candidates_map.keys()), n=min(max_results, 6), cutoff=0.72)
        if close:
            seen: List[int] = []
            for key in close:
                idx = candidates_map[key]
                if idx not in seen:
                    seen.append(idx)
            return seen, "fuzzy"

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
