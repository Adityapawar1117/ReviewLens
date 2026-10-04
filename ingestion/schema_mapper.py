"""Column mapping suggestion and standardization."""
from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd

# Priority list for matching each canonical field (earlier in list = higher priority)
CANONICAL_SYNONYMS: Dict[str, List[str]] = {
    "review_text": [
        "review_text",
        "review",
        "comment",
        "text",
        "body",
        "content",
        "feedback",
        "comments",
        "description",
    ],
    "rating": [
        "rating",
        "stars",
        "score",
        "rate",
        "star_rating",
    ],
    "review_id": [
        "review_id",
        "id",
        "uid",
        "identifier",
    ],
    "product_id": [
        "product_id",
        "sku",
        "sku_id",
        "asin",
        "item_id",
    ],
    "product_name": [
        "product_name",
        "product",
        "item",
        "item_name",
    ],
    "review_date": [
        "review_date",
        "date",
        "created_at",
        "timestamp",
        "time",
    ],
}


def suggest_column_mapping(columns: List[str]) -> Dict[str, str]:
    """Auto-suggest mapping from input columns to canonical fields.

    If multiple columns match the same canonical field, the column matching
    the higher-priority synonym is selected.
    """
    col_lookup = {c.strip().lower(): c for c in columns}
    mapping: Dict[str, str] = {}

    for canonical, synonyms in CANONICAL_SYNONYMS.items():
        # Find all columns matching synonyms for this canonical field
        best_col: Optional[str] = None
        best_priority: int = len(synonyms) + 1

        for priority, syn in enumerate(synonyms):
            if syn in col_lookup:
                actual_col = col_lookup[syn]
                if priority < best_priority:
                    best_priority = priority
                    best_col = actual_col

        if best_col is not None and best_col not in mapping:
            mapping[best_col] = canonical

    return mapping


def apply_column_mapping(
    df: pd.DataFrame,
    mapping: Optional[Dict[str, str]] = None,
    user_override: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """Standardize column names according to mapping and user overrides.

    Validates that required columns 'review_text' and 'rating' are present.
    """
    effective_mapping = dict(mapping) if mapping is not None else suggest_column_mapping(list(df.columns))

    if user_override:
        # If user overrides a field, remove any previous column that was mapped to the same field
        overridden_targets = set(user_override.values())
        effective_mapping = {
            col: target
            for col, target in effective_mapping.items()
            if target not in overridden_targets and col not in user_override
        }
        # Apply user overrides (user override always wins)
        effective_mapping.update(user_override)

    renamed = df.rename(columns=effective_mapping)

    # Check required columns
    if "rating" not in renamed.columns:
        raise ValueError(
            "Missing required 'rating' column. Please map a column containing ratings between 1 and 5."
        )
    if "review_text" not in renamed.columns:
        raise ValueError(
            "Missing required 'review_text' column. Please map a column containing review text."
        )

    return renamed
