"""PDF report generation using ReportLab."""
from __future__ import annotations

from core.contracts import EvidencePayload, KPIStore
from llm.schemas import Report, VerificationSummary


def generate_pdf_report(
    report: Report,
    kpi_store: KPIStore,
    payload: EvidencePayload,
    verification: VerificationSummary,
) -> bytes:
    """Generate a downloadable PDF document of the report."""
    raise NotImplementedError("PDF export will be implemented in Phase 10")
