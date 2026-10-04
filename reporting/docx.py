"""DOCX report generation using python-docx."""
from __future__ import annotations

from core.contracts import EvidencePayload, KPIStore
from llm.schemas import Report, VerificationSummary


def generate_docx_report(
    report: Report,
    kpi_store: KPIStore,
    payload: EvidencePayload,
    verification: VerificationSummary,
) -> bytes:
    """Generate a downloadable DOCX document of the report."""
    raise NotImplementedError("DOCX export will be implemented in Phase 10")
