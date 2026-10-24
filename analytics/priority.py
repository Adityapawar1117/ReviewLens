"""Aspect priority matrix computation and quadrant assignment."""
from __future__ import annotations

from typing import List, Optional

from core.contracts import AspectStat, Quadrant


def priority_note(aspects: List[AspectStat]) -> Optional[str]:
    """Return an explanatory note if fewer than two eligible aspects exist, or None."""
    eligible_count = sum(1 for a in aspects if not a.low_support)
    if eligible_count < 2:
        return (
            f"Fewer than two eligible aspects meet the minimum support threshold "
            f"({eligible_count} found); priority quadrants cannot be calculated."
        )
    return None


def calculate_priority_matrix(
    aspects: List[AspectStat],
    accepted_count: int,
    threshold_pct: Optional[float] = None,
) -> List[AspectStat]:
    """Assign priority quadrants to aspects based on frequency and negative share.

    Only aspects with sufficient support (not low_support) are eligible.
    With fewer than two eligible aspects, no quadrants are assigned.
    """
    if threshold_pct is None:
        from config.settings import get_settings

        threshold_pct = get_settings().priority_negative_pct_threshold

    eligible = [a for a in aspects if not a.low_support]

    if len(eligible) < 2:
        for a in aspects:
            a.quadrant = None
        return aspects

    # Calculate median mention_pct among eligible aspects
    vals = sorted([a.mention_pct for a in eligible])
    all_equal = len(set(vals)) == 1

    n = len(vals)
    if n % 2 == 1:
        median_mention_pct = vals[n // 2]
    else:
        median_mention_pct = (vals[n // 2 - 1] + vals[n // 2]) / 2.0

    for a in aspects:
        if a.low_support:
            a.quadrant = None
            continue

        high_freq = (a.mention_pct >= median_mention_pct) or all_equal
        high_neg = a.negative_pct >= threshold_pct

        if high_freq and high_neg:
            a.quadrant = Quadrant.FIX_FIRST
        elif not high_freq and high_neg:
            a.quadrant = Quadrant.MONITOR
        elif high_freq and not high_neg:
            a.quadrant = Quadrant.PROTECT_STRENGTH
        else:
            a.quadrant = Quadrant.LOW_PRIORITY

    return aspects
