"""Security, input validation, CSV formula sanitization, and bounded caching utilities."""
from __future__ import annotations

import io
import math
import threading
import time
from collections import OrderedDict
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

import pandas as pd

# Security limits for uploaded CSV files
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB
MAX_UPLOAD_ROWS = 50_000
ALLOWED_UPLOAD_EXTENSIONS = {".csv"}

# Leading characters that trigger formula execution in Excel / LibreOffice / Google Sheets
_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r", "\n")


def sanitize_csv_cell(value: Any) -> Any:
    """Defuse spreadsheet formula injection (CSV Injection / CWE-1236) in exported cells.

    Numeric types (`int`, `float`) are preserved untouched so negative numbers remain
    numeric in spreadsheets; strings beginning with formula trigger characters or
    leading control whitespace (`\\t`, `\\r`, `\\n`) are prefixed with a single quote (`'`)
    unless they are pure finite signed numbers without control characters.
    """
    if not isinstance(value, str) or not value:
        return value
    has_leading_control = value[0] in ("\t", "\r", "\n")
    stripped = value.lstrip()
    if not stripped:
        return ("'" + value) if has_leading_control else value
    if has_leading_control or stripped[0] in _CSV_FORMULA_PREFIXES:
        # Allow genuine finite numeric strings such as "-12.4" or "+0.5" (no control chars or inf/nan)
        if not has_leading_control and not any(ch in value for ch in ("\t", "\r", "\n")):
            try:
                num = float(stripped)
                if math.isfinite(num):
                    return value
            except ValueError:
                pass
        return "'" + value
    return value


def sanitize_dataframe_for_csv_export(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `df` with all object/string columns sanitized against CSV injection."""
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object or str(out[col].dtype) == "string":
            out[col] = out[col].map(sanitize_csv_cell)
    return out


def validate_uploaded_csv_file(uploaded_file) -> io.BytesIO:
    """Validate uploaded CSV filename, size, and readability; return a fresh BytesIO stream."""
    if uploaded_file is None or not getattr(uploaded_file, "filename", ""):
        raise ValueError("Silakan pilih berkas CSV terlebih dahulu.")

    filename = str(uploaded_file.filename).strip()
    lower_name = filename.lower()
    if not any(lower_name.endswith(ext) for ext in ALLOWED_UPLOAD_EXTENSIONS):
        raise ValueError("Format berkas tidak didukung. Hanya berkas berekstensi .csv yang diizinkan.")

    # Read up to MAX_UPLOAD_BYTES + 1 to enforce hard limit without trusting Content-Length
    stream = uploaded_file.stream if hasattr(uploaded_file, "stream") else uploaded_file
    if hasattr(stream, "seek"):
        stream.seek(0)
    raw_bytes = stream.read(MAX_UPLOAD_BYTES + 1)
    if isinstance(raw_bytes, str):
        raw_bytes = raw_bytes.encode("utf-8")

    if not raw_bytes:
        raise ValueError("Berkas CSV kosong.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        max_mb = MAX_UPLOAD_BYTES // (1024 * 1024)
        raise ValueError(f"Ukuran berkas CSV melebihi batas maksimum {max_mb} MB.")

    return io.BytesIO(raw_bytes)


def parse_safe_float(
    raw_value: Any,
    field_name: str,
    default: Optional[float] = None,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
) -> float:
    """Parse a finite float with clear user-facing bounds validation."""
    if raw_value is None or (isinstance(raw_value, str) and raw_value.strip() == ""):
        if default is not None:
            return float(default)
        raise ValueError(f"Nilai untuk '{field_name}' wajib diisi.")

    try:
        val = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Nilai '{field_name}' harus berupa angka yang valid.") from exc

    if not math.isfinite(val):
        raise ValueError(f"Nilai '{field_name}' tidak boleh NaN atau tak hingga (Infinity).")
    if min_value is not None and val < min_value:
        raise ValueError(f"Nilai '{field_name}' ({val}) berada di bawah batas fisik minimum ({min_value}).")
    if max_value is not None and val > max_value:
        raise ValueError(f"Nilai '{field_name}' ({val}) melebihi batas fisik maksimum ({max_value}).")
    return val


class BoundedDownloadCache:
    """Thread-safe in-memory LRU + TTL cache for batch CSV export buffers."""

    def __init__(self, max_items: int = 16, ttl_seconds: int = 1800) -> None:
        self.max_items = max_items
        self.ttl_seconds = ttl_seconds
        self._lock = threading.RLock()
        self._store: "OrderedDict[str, Tuple[float, bytes, str]]" = OrderedDict()

    def _evict_expired(self) -> None:
        now = time.monotonic()
        expired = [k for k, (ts, _, _) in list(self._store.items()) if now - ts > self.ttl_seconds]
        for k in expired:
            self._store.pop(k, None)

    def put(self, token: str, payload: bytes, filename: str) -> None:
        with self._lock:
            self._evict_expired()
            self._store[token] = (time.monotonic(), payload, filename)
            self._store.move_to_end(token)
            while len(self._store) > self.max_items:
                self._store.popitem(last=False)

    def get(self, token: str, pop: bool = False) -> Optional[Tuple[bytes, str]]:
        with self._lock:
            self._evict_expired()
            entry = self._store.pop(token, None) if pop else self._store.get(token)
            if entry is None:
                return None
            if not pop:
                self._store.move_to_end(token)
            _, payload, filename = entry
            return payload, filename

    def __len__(self) -> int:
        with self._lock:
            self._evict_expired()
            return len(self._store)
