"""Status tracking and validation reason assignment for ReviewRecord instances."""
from __future__ import annotations

from typing import Optional

from core.contracts import ProcessingStatus, ReviewRecord


def record_row_status(
    record: ReviewRecord,
    status: ProcessingStatus,
    reason: Optional[str] = None,
) -> ReviewRecord:
    """Update review record processing status and attach an explanatory reason."""
    raise NotImplementedError("Status tracker will be implemented in Phase 2")
