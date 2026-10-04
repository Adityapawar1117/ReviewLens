"""Stage 2 section-by-section report generation with guardrail integration."""
from __future__ import annotations

from typing import Any

from core.contracts import EvidencePayload
from llm.schemas import OutlineSection, Report, ReportOutline, ReportSection


def generate_section(
    section_spec: OutlineSection,
    payload: EvidencePayload,
    llm: Any,
    max_retries: int = 2,
) -> ReportSection:
    """Generate a single report section with structured claims and placeholders."""
    raise NotImplementedError("Section generator will be implemented in Phase 6")


def generate_full_report(
    outline: ReportOutline,
    payload: EvidencePayload,
    llm: Any,
) -> Report:
    """Iterate through all outline sections to assemble the complete Report."""
    raise NotImplementedError("Full report generator will be implemented in Phase 6")
