"""Deterministic rating metric computations."""
from __future__ import annotations

from typing import Dict, List

from core.contracts import KPIValue, ReviewRecord


def compute_rating_kpis(records: List[ReviewRecord]) -> Dict[str, KPIValue]:
    """Compute average rating, distribution counts, and percentage KPIs."""
    raise NotImplementedError("Rating metrics will be implemented in Phase 4")
