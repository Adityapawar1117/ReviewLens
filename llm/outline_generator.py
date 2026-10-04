"""Stage 1 report outline generation and retry loop."""
from __future__ import annotations

from typing import Any

from core.contracts import EvidencePayload
from llm.schemas import ReportOutline


def generate_outline(
    payload: EvidencePayload,
    llm: Any,
    max_retries: int = 2,
) -> ReportOutline:
    """Generate and validate a ReportOutline using Stage 1 LLM chain."""
    raise NotImplementedError("Outline generator will be implemented in Phase 6")
