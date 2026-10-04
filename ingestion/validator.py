"""Structural data validation for raw incoming reviews."""
from __future__ import annotations

import math
from typing import Any, List, Optional, Tuple

import pandas as pd

from core.contracts import ProcessingStatus


def validate_review_row(
    text: Any,
    rating: Any,
) -> Tuple[ProcessingStatus, Optional[str], Optional[float]]:
    """Validate a single review's rating and text.

    - Rating must be a finite numeric value between 1 and 5 (decimals like 4.5 allowed).
    - Blank, text, 0, values above 5, nan, and inf are invalid.
    - Review text must contain at least one letter or digit (Unicode isalnum).
    - Multiple problems are joined with '; '.
    """
    problems: List[str] = []
    validated_rating: Optional[float] = None

    # 1. Validate rating
    if rating is None:
        problems.append("Rating is missing or blank")
    else:
        str_val = str(rating).strip()
        if not str_val:
            problems.append("Rating is missing or blank")
        elif str_val.lower() in ("nan", "inf", "-inf", "+inf"):
            problems.append(f"Rating must be a finite number (got '{rating}')")
        else:
            try:
                r = float(str_val)
                if math.isnan(r) or math.isinf(r):
                    problems.append(f"Rating must be a finite number (got '{rating}')")
                elif r == 0:
                    problems.append("Rating must be between 1 and 5 (got 0)")
                elif r < 1.0 or r > 5.0:
                    problems.append(f"Rating must be between 1 and 5 (got {rating})")
                else:
                    validated_rating = r
            except (ValueError, TypeError):
                problems.append(f"Rating must be numeric (got '{rating}')")

    # 2. Validate review text: empty text means no letters or digits
    if text is None:
        problems.append("Empty review text (no letters or digits)")
    else:
        text_str = str(text)
        if not any(c.isalnum() for c in text_str):
            problems.append("Empty review text (no letters or digits)")

    if problems:
        return ProcessingStatus.INVALID, "; ".join(problems), validated_rating

    return ProcessingStatus.VALID, None, validated_rating


def validate_raw_dataframe(
    df: pd.DataFrame,
    text_col: str = "review_text",
    rating_col: str = "rating",
) -> Tuple[pd.DataFrame, List[str]]:
    """Validate ratings and presence of non-empty text for all rows in DataFrame.

    Appends 'processing_status', 'status_reason', and 'rating_numeric'.
    Returns (validated_df, warnings).
    """
    validated_df = df.copy()
    statuses: List[str] = []
    reasons: List[Optional[str]] = []
    ratings_numeric: List[Optional[float]] = []
    invalid_count = 0

    for _, row in validated_df.iterrows():
        raw_text = row.get(text_col)
        raw_rating = row.get(rating_col)
        status, reason, num_rating = validate_review_row(raw_text, raw_rating)

        statuses.append(status.value)
        reasons.append(reason)
        ratings_numeric.append(num_rating)
        if status == ProcessingStatus.INVALID:
            invalid_count += 1

    validated_df["processing_status"] = statuses
    validated_df["status_reason"] = reasons
    validated_df["rating_numeric"] = ratings_numeric

    warnings: List[str] = []
    if invalid_count > 0:
        warnings.append(
            f"Found {invalid_count} invalid row(s) out of {len(validated_df)} total rows."
        )

    return validated_df, warnings
