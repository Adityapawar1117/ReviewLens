"""Dataset-level KPIs and summary metrics."""
from __future__ import annotations

from typing import Dict, List

from core.contracts import KPIValue, ProcessingStatus, ReviewRecord


def compute_dataset_kpis(records: List[ReviewRecord]) -> Dict[str, KPIValue]:
    """Compute overall dataset KPIs: total, accepted, excluded, duplicate, and skipped rows,
    plus start and end review dates if present.
    """
    total_rows = len(records)
    accepted_rows = sum(
        1 for r in records if r.processing_status == ProcessingStatus.VALID
    )
    excluded_rows = total_rows - accepted_rows
    duplicate_rows = sum(
        1 for r in records if r.processing_status == ProcessingStatus.DUPLICATE
    )
    skipped_rows = sum(
        1 for r in records if r.processing_status == ProcessingStatus.SKIPPED
    )

    kpis: Dict[str, KPIValue] = {
        "dataset.total_rows": KPIValue(
            key="dataset.total_rows",
            label="Total Reviews",
            value=total_rows,
            unit="count",
            n=total_rows,
        ),
        "dataset.accepted_rows": KPIValue(
            key="dataset.accepted_rows",
            label="Accepted Reviews",
            value=accepted_rows,
            unit="count",
            n=total_rows,
        ),
        "dataset.excluded_rows": KPIValue(
            key="dataset.excluded_rows",
            label="Excluded Reviews",
            value=excluded_rows,
            unit="count",
            n=total_rows,
        ),
        "dataset.duplicate_rows": KPIValue(
            key="dataset.duplicate_rows",
            label="Duplicate Reviews",
            value=duplicate_rows,
            unit="count",
            n=total_rows,
        ),
        "dataset.skipped_rows": KPIValue(
            key="dataset.skipped_rows",
            label="Skipped Reviews",
            value=skipped_rows,
            unit="count",
            n=total_rows,
        ),
    }

    dates = [r.review_date for r in records if r.review_date is not None]
    if dates:
        min_date = min(dates)
        max_date = max(dates)
        kpis["dataset.date_start"] = KPIValue(
            key="dataset.date_start",
            label="Date Range Start",
            value=min_date.isoformat(),
            unit="text",
            n=len(dates),
        )
        kpis["dataset.date_end"] = KPIValue(
            key="dataset.date_end",
            label="Date Range End",
            value=max_date.isoformat(),
            unit="text",
            n=len(dates),
        )

    return kpis

