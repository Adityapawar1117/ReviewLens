"""Markdown report generation."""
from __future__ import annotations

from core.contracts import EvidencePayload, KPIStore
from llm.schemas import Report, VerificationSummary


def generate_markdown_report(
    report: Report,
    kpi_store: KPIStore,
    payload: EvidencePayload,
    verification: VerificationSummary,
) -> str:
    """Generate Markdown text representation of the report."""
    raise NotImplementedError("Markdown export will be implemented in Phase 10")
