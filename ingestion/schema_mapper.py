"""Column mapping suggestion and standardization."""
from __future__ import annotations

from typing import Dict, List

import pandas as pd


def suggest_column_mapping(columns: List[str]) -> Dict[str, str]:
    """Auto-suggest mapping from input dataframe column names to canonical schema."""
    raise NotImplementedError("Schema mapper will be implemented in Phase 1")


def apply_column_mapping(
    df: pd.DataFrame,
    mapping: Dict[str, str],
) -> pd.DataFrame:
    """Rename columns in DataFrame according to validated mapping."""
    raise NotImplementedError("Schema mapper will be implemented in Phase 1")
