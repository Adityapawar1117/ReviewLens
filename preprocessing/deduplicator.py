"""Duplicate review detection and tracking."""
from __future__ import annotations

import re
from typing import List, Optional, Set, Tuple

from core.contracts import ProcessingStatus, ReviewRecord

PUNCT_PATTERN = re.compile(r"[^\w\s]")
WHITESPACE_PATTERN = re.compile(r"\s+")


def normalize_for_dedup(text: str) -> str:
    """Normalize text for deduplication: lowercase, strip punctuation, collapse whitespace."""
    t = text.lower()
    t = PUNCT_PATTERN.sub("", t)
    return WHITESPACE_PATTERN.sub(" ", t).strip()


def deduplicate_reviews(records: List[ReviewRecord]) -> List[ReviewRecord]:
    """Flag duplicate reviews based on (product, rating, normalized text, review_date).

    - Only compares rows whose status is VALID; invalid and empty rows are never marked duplicate.
    - Treats missing date as a distinct value (None != specific date).
    - Keeps the first occurrence in file order; marks subsequent duplicates as DUPLICATE.
    """
    seen: Set[Tuple[str, Optional[float], str, Optional[str]]] = set()

    for record in records:
        if record.processing_status != ProcessingStatus.VALID:
            continue

        raw_text = record.review_text or ""
        norm_text = normalize_for_dedup(raw_text)
        product_key = record.product_id or record.product_name or ""
        date_key = str(record.review_date) if record.review_date is not None else None

        key = (product_key, record.rating, norm_text, date_key)

        if key in seen:
            record.processing_status = ProcessingStatus.DUPLICATE
            reason = "Duplicate review"
            if record.status_reason:
                record.status_reason = f"{record.status_reason}; {reason}"
            else:
                record.status_reason = reason
        else:
            seen.add(key)

    return records
