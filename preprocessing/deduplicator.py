"""Duplicate review detection and tracking."""
from __future__ import annotations

from typing import List

from core.contracts import ReviewRecord


def deduplicate_reviews(records: List[ReviewRecord]) -> List[ReviewRecord]:
    """Flag duplicate reviews based on normalized text, keeping the first occurrence."""
    raise NotImplementedError("Deduplication will be implemented in Phase 2")
