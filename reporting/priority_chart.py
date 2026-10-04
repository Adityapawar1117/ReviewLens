"""Aspect priority matrix charts in Plotly and Matplotlib (Feature F3)."""
from __future__ import annotations

from typing import Any, List

from core.contracts import AspectStat


def create_priority_chart(
    aspects: List[AspectStat],
    interactive: bool = True,
) -> Any:
    """Create an interactive Plotly figure or static Matplotlib figure for the priority matrix."""
    raise NotImplementedError("Priority chart will be implemented in Phase 9")
