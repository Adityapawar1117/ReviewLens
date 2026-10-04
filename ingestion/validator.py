"""Structural data validation for raw incoming reviews."""
from __future__ import annotations

from typing import List, Tuple

import pandas as pd


def validate_raw_dataframe(
    df: pd.DataFrame,
    text_col: str,
    rating_col: str,
) -> Tuple[pd.DataFrame, List[str]]:
    """Validate numeric ratings and presence of non-empty review text."""
    raise NotImplementedError("Data validator will be implemented in Phase 1")
