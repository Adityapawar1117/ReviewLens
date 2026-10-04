"""Deterministic sentiment distribution and KPI computations."""
from __future__ import annotations

from typing import Dict, List

from core.contracts import KPIValue, ReviewRecord


def compute_sentiment_kpis(records: List[ReviewRecord]) -> Dict[str, KPIValue]:
    """Compute overall sentiment distribution counts and percentage KPIs."""
    raise NotImplementedError("Sentiment metrics will be implemented in Phase 4")
