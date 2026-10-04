"""Aspect priority matrix computation and quadrant assignment."""
from __future__ import annotations

from typing import List

from core.contracts import AspectStat


def calculate_priority_matrix(
    aspects: List[AspectStat],
    accepted_count: int,
    negative_threshold_pct: float = 25.0,
) -> List[AspectStat]:
    """Assign priority quadrants and calculate priority percentage scores."""
    raise NotImplementedError("Priority matrix calculation will be implemented in Phase 4")
