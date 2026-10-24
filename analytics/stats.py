"""Statistical utilities including Wilson score confidence intervals and support rules."""
from __future__ import annotations

import math
from statistics import NormalDist
from typing import Optional, Tuple


def wilson_score_interval(
    successes: int,
    total: int,
    confidence: float = 0.95,
) -> Tuple[float, float]:
    """Calculate Wilson score interval for a binomial proportion as percentages (0-100 scale).

    Uses statistics.NormalDist to determine z.
    Raises ValueError if total <= 0 or successes is not in 0..total.
    """
    if total <= 0:
        raise ValueError(f"total must be greater than 0, got {total}")
    if successes < 0 or successes > total:
        raise ValueError(
            f"successes must be between 0 and total ({total}), got {successes}"
        )

    alpha = 1.0 - confidence
    z = NormalDist().inv_cdf(1.0 - alpha / 2.0)

    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = (z * math.sqrt(p * (1.0 - p) / total + z2 / (4.0 * total * total))) / denom

    low = 0.0 if successes == 0 else max(0.0, (center - margin) * 100.0)
    high = 100.0 if successes == total else min(100.0, (center + margin) * 100.0)

    return (low, high)


def min_support(
    accepted_count: int,
    min_mentions: Optional[int] = None,
    min_share: Optional[float] = None,
) -> int:
    """Calculate minimum support threshold: max(min_mentions, ceil(min_share * accepted_count)).

    Defaults for min_mentions and min_share are read from application settings.
    """
    if min_mentions is None or min_share is None:
        from config.settings import get_settings

        settings = get_settings()
        if min_mentions is None:
            min_mentions = settings.min_aspect_mentions
        if min_share is None:
            min_share = settings.min_aspect_share

    return max(min_mentions, math.ceil(min_share * accepted_count))


def is_low_support(
    mentions: int,
    accepted_count: int,
    min_mentions: Optional[int] = None,
    min_share: Optional[float] = None,
) -> bool:
    """Determine whether an aspect falls below the minimum support threshold."""
    return mentions < min_support(accepted_count, min_mentions, min_share)
