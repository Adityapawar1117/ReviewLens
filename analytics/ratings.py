"""Deterministic rating metric computations."""
from __future__ import annotations

import math
from typing import Dict, List

from core.contracts import KPIValue, ProcessingStatus, ReviewRecord


def _round_half_up(val: float) -> int:
    """Round half-up to nearest integer (e.g. 4.5 -> 5, 4.4 -> 4)."""
    return int(math.floor(val + 0.5))


def compute_rating_kpis(records: List[ReviewRecord]) -> Dict[str, KPIValue]:
    """Compute average rating, distribution counts, and percentage KPIs.

    Uses only accepted records (status VALID) with a numeric rating.
    Star distribution rounds half up (e.g. 4.5 -> 5), while the average uses raw values.
    """
    valid_ratings: List[float] = [
        r.rating
        for r in records
        if r.processing_status == ProcessingStatus.VALID and r.rating is not None
    ]

    n = len(valid_ratings)
    avg_rating = sum(valid_ratings) / n if n > 0 else 0.0

    star_counts = {star: 0 for star in range(1, 6)}
    for r in valid_ratings:
        star = min(5, max(1, _round_half_up(r)))
        star_counts[star] += 1

    kpis: Dict[str, KPIValue] = {
        "rating.average": KPIValue(
            key="rating.average",
            label="Average Rating",
            value=avg_rating,
            unit="rating",
            n=n,
        )
    }

    for star in range(1, 6):
        cnt = star_counts[star]
        pct = (cnt * 100.0 / n) if n > 0 else 0.0
        kpis[f"rating.count.{star}"] = KPIValue(
            key=f"rating.count.{star}",
            label=f"{star}-Star Reviews",
            value=cnt,
            unit="count",
            n=n,
        )
        kpis[f"rating.pct.{star}"] = KPIValue(
            key=f"rating.pct.{star}",
            label=f"{star}-Star Share",
            value=pct,
            unit="percent",
            n=n,
        )

    return kpis
