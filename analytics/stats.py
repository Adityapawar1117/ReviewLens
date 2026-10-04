"""Statistical utilities including Wilson score confidence intervals and support rules."""
from __future__ import annotations

from typing import Tuple


def wilson_score_interval(
    successes: int,
    total: int,
    confidence: float = 0.95,
) -> Tuple[float, float]:
    """Calculate Wilson score interval for a binomial proportion as percentages (0-100 scale)."""
    raise NotImplementedError("Wilson interval will be implemented in Phase 4")


def is_low_support(
    mentions: int,
    accepted_count: int,
    min_mentions: int = 5,
    min_share: float = 0.01,
) -> bool:
    """Determine whether an aspect falls below the minimum support threshold."""
    raise NotImplementedError("Support rule check will be implemented in Phase 4")
