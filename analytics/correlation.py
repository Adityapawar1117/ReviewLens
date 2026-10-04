"""Rating vs. sentiment cross-tabulation and association metrics."""
from __future__ import annotations

from typing import Any, Dict, List

from core.contracts import KPIValue, ReviewRecord


def compute_rating_sentiment_crosstab(
    records: List[ReviewRecord],
) -> Dict[str, Any]:
    """Compute cross-tabulation of ratings vs predicted sentiment."""
    raise NotImplementedError("Rating-sentiment correlation will be implemented in Phase 4")
