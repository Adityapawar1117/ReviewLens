"""Upload and loading for CSV and JSON datasets."""
from __future__ import annotations

from pathlib import Path
from typing import BinaryIO, Union

import pandas as pd


def load_file(
    path_or_buffer: Union[str, Path, BinaryIO],
    max_mb: int = 10,
    max_rows: int = 20000,
) -> pd.DataFrame:
    """Load and parse CSV or JSON datasets enforcing size and row limits."""
    raise NotImplementedError("File loader will be implemented in Phase 1")
