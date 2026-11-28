"""Upload and loading for CSV and JSON datasets."""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import BinaryIO, Optional, Union

import pandas as pd

from config.settings import get_settings


def load_file(
    path_or_buffer: Union[str, Path, BinaryIO],
    filename: Optional[str] = None,
    max_mb: Optional[int] = None,
    max_rows: Optional[int] = None,
) -> pd.DataFrame:
    """Load and parse CSV or JSON datasets enforcing size and row limits.

    - Reads CSV with encoding utf-8-sig falling back to latin-1.
    - Preserves literal text such as "NA" or "None" without converting to NaN.
    - Accepts only a list of dictionaries for JSON.
    - Emits plain-English errors for invalid file types, malformed data, or size/row limits.
    """
    settings = get_settings()
    effective_max_mb = max_mb if max_mb is not None else settings.max_upload_mb
    # Enforce hard sanity ceiling (10x MAX_ROWS) even when max_rows is explicitly passed (P2)
    hard_limit = settings.max_rows * 10
    if max_rows is not None:
        effective_max_rows = min(max_rows, hard_limit)
    else:
        effective_max_rows = hard_limit
    max_bytes = effective_max_mb * 1024 * 1024

    # Determine filename
    actual_filename = filename
    if actual_filename is None:
        if isinstance(path_or_buffer, (str, Path)):
            actual_filename = Path(path_or_buffer).name
        elif hasattr(path_or_buffer, "name") and isinstance(path_or_buffer.name, str):
            actual_filename = Path(path_or_buffer.name).name
        else:
            actual_filename = "data.csv"

    # Validate file extension
    ext = Path(actual_filename).suffix.lower()
    if ext not in (".csv", ".json"):
        raise ValueError(
            f"Unsupported file type '{ext}'. Please upload a CSV (.csv) or JSON (.json) file."
        )

    # Check size before reading full payload into memory (P4)
    if isinstance(path_or_buffer, (str, Path)):
        p = Path(path_or_buffer)
        if not p.is_file():
            raise ValueError(f"File not found: {p}")
        file_size = p.stat().st_size
        if file_size == 0:
            raise ValueError("The uploaded file is empty.")
        if file_size > max_bytes:
            raise ValueError(
                f"File size exceeds the maximum limit of {effective_max_mb} MB "
                f"(file size: {file_size / (1024 * 1024):.1f} MB)."
            )
        raw_bytes = p.read_bytes()
    elif hasattr(path_or_buffer, "read"):
        stream_size = getattr(path_or_buffer, "size", None)
        if isinstance(stream_size, int):
            if stream_size == 0:
                raise ValueError("The uploaded file is empty.")
            if stream_size > max_bytes:
                raise ValueError(
                    f"File size exceeds the maximum limit of {effective_max_mb} MB "
                    f"(file size: {stream_size / (1024 * 1024):.1f} MB)."
                )
        content = path_or_buffer.read(max_bytes + 1)
        if isinstance(content, str):
            raw_bytes = content.encode("utf-8")
        else:
            raw_bytes = bytes(content)
    else:
        raise ValueError("Invalid input: expected file path or binary buffer.")

    # Check for empty file
    if len(raw_bytes) == 0 or raw_bytes.strip() == b"":
        raise ValueError("The uploaded file is empty.")

    # Check byte size (catches streams without .size attribute)
    if len(raw_bytes) > max_bytes:
        raise ValueError(
            f"File size exceeds the maximum limit of {effective_max_mb} MB "
            f"(file size: {len(raw_bytes) / (1024 * 1024):.1f} MB)."
        )

    # Decode and parse according to extension
    if ext == ".csv":
        # Try utf-8-sig first, fall back to latin-1
        try:
            text = raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw_bytes.decode("latin-1")

        if not text.strip():
            raise ValueError("The uploaded file is empty.")

        try:
            df = pd.read_csv(
                io.StringIO(text),
                keep_default_na=False,
                dtype=str,
            )
        except Exception as e:
            raise ValueError(f"Could not parse CSV file: {e}") from e

        if df.empty or len(df) == 0:
            raise ValueError("The dataset contains no data rows.")

    elif ext == ".json":
        try:
            text = raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw_bytes.decode("latin-1")

        if not text.strip():
            raise ValueError("The uploaded file is empty.")

        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"The uploaded JSON file is malformed and could not be parsed: {e.msg} at line {e.lineno} column {e.colno}."
            ) from e

        if not isinstance(parsed, list):
            raise ValueError("JSON file must contain an array of review objects.")

        if len(parsed) == 0:
            raise ValueError("The dataset contains no data rows.")

        if not all(isinstance(item, dict) for item in parsed):
            raise ValueError("JSON array must contain review objects (dictionaries).")

        df = pd.DataFrame(parsed).astype(str)

    # Enforce row limit
    if len(df) > effective_max_rows:
        raise ValueError(
            f"Dataset exceeds the maximum limit of {effective_max_rows} rows (found {len(df)} rows)."
        )

    return df
