"""Streamlit report preview renderer with substituted placeholders, badges, and export options."""
from __future__ import annotations

import html
import logging
from typing import List, Optional

from config.settings import APP_NAME
from core.contracts import EvidencePayload, KPIStore
from guardrails.placeholders import substitute_placeholders
from llm.schemas import GuardrailIssue, Report, VerificationSummary
from reporting.evidence_viewer import render_claim_evidence, render_verification_header

logger = logging.getLogger(__name__)


def generate_simple_markdown(
    report: Report,
    kpi_store: KPIStore,
    verification: VerificationSummary,
) -> str:
    """Generate Markdown text representation of the report with substituted KPIs."""
    lines: List[str] = [
        f"# {APP_NAME} — Customer Review Analysis Report",
        f"**Model:** {report.llm_model} | **Prompt Version:** {report.prompt_version}",
        f"**Verification:** {verification.verified} of {verification.total_claims} claims verified ({verification.flagged} flagged)",
        "",
        "---",
        "",
    ]

    for sec in report.sections:
        lines.append(f"## {sec.title}")
        lines.append("")
        for claim in sec.claims:
            substituted_text, _ = substitute_placeholders(claim.text, kpi_store)
            kpi_info = f"*(KPIs: {', '.join(claim.kpi_refs)})*" if claim.kpi_refs else ""
            ev_info = f"*(Evidence: {', '.join(claim.evidence_ids)})*" if claim.evidence_ids else ""
            lines.append(f"- **[{claim.claim_id}]** ({claim.claim_type.value}): {substituted_text} {kpi_info} {ev_info}".strip())
        lines.append("")

    return "\n".join(lines)


def render_report_preview(
    report: Report,
    kpi_store: KPIStore,
    payload: EvidencePayload,
    verification: VerificationSummary,
    structural_issues: Optional[List[GuardrailIssue]] = None,
) -> None:
    """Render the generated report in Streamlit with substituted placeholders, verification badges, and evidence."""
    import streamlit as st

    # 1. Verification Summary Header
    render_verification_header(verification, structural_issues=structural_issues)

    if payload.method_notes.llm_disclosure:
        st.info(payload.method_notes.llm_disclosure, icon="ℹ️")

    if report.needs_human_review:
        st.warning(
            "⚠️ **Report Flagged for Human Review:** One or more sections had zero valid claims "
            "or the unsupported claim rate exceeded threshold.",
            icon="⚠️",
        )

    st.markdown("<div style='margin-top: 24px;'></div>", unsafe_allow_html=True)

    # 2. Render sections in report order
    claim_check_map = {c.claim_id: c for c in verification.checks}

    for sec in report.sections:
        st.markdown(
            f"""
            <div style="border-bottom: 2px solid #E53935; padding-bottom: 6px; margin-top: 28px; margin-bottom: 16px;">
                <h3 style="color: #F5F5F5; margin: 0; font-size: 1.3rem;">{html.escape(sec.title)}</h3>
                <span style="color: #71717A; font-family: monospace; font-size: 0.75rem;">section_id: {html.escape(sec.section_id.value)}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        for claim in sec.claims:
            # Substitute [[kpi:KEY]] with verified KPIValue.display()
            substituted_text, sub_issues = substitute_placeholders(claim.text, kpi_store)
            claim_check = claim_check_map.get(claim.claim_id)

            # Render claim text card
            st.markdown(
                f"""
                <div style="background-color: #141416; border-left: 3px solid #E53935; border-right: 1px solid #303036; border-bottom: 1px solid #303036; padding: 12px 16px; margin-bottom: 4px;">
                    <div style="color: #F5F5F5; font-size: 0.95rem; line-height: 1.5;">
                        {html.escape(substituted_text)}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Render evidence expander and badges
            render_claim_evidence(
                claim=claim,
                payload=payload,
                kpi_store=kpi_store,
                claim_check=claim_check,
            )

    # 3. Export Section
    st.markdown("<div style='margin-top: 36px;'></div>", unsafe_allow_html=True)
    st.markdown(
        """
        <div style="border-bottom: 1px solid #303036; padding-bottom: 8px; margin-bottom: 16px;">
            <h4 style="color: #F5F5F5; margin: 0;">Export Report</h4>
            <span style="color: #A1A1AA; font-size: 0.85rem;">Download verified business report in supported formats.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    from reporting.docx import generate_docx_report
    from reporting.markdown import generate_markdown_bundle, generate_markdown_report
    from reporting.pdf import generate_pdf_report
    from reporting.priority_chart import create_static_priority_chart

    # Pre-render exports with shared static chart image
    chart_png = create_static_priority_chart(payload.aspects)
    pdf_data = generate_pdf_report(
        report=report,
        kpi_store=kpi_store,
        payload=payload,
        verification=verification,
        structural_issues=structural_issues,
        image_bytes=chart_png,
    )
    docx_data = generate_docx_report(
        report=report,
        kpi_store=kpi_store,
        payload=payload,
        verification=verification,
        structural_issues=structural_issues,
        image_bytes=chart_png,
    )
    zip_data = generate_markdown_bundle(
        report=report,
        kpi_store=kpi_store,
        payload=payload,
        verification=verification,
        structural_issues=structural_issues,
        image_bytes=chart_png,
    )
    md_data = generate_markdown_report(
        report=report,
        kpi_store=kpi_store,
        payload=payload,
        verification=verification,
        structural_issues=structural_issues,
    )

    from datetime import date
    _date_str = date.today().strftime("%Y%m%d")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.download_button(
            label="Download PDF (.pdf)",
            data=pdf_data,
            file_name=f"ReviewLens_Report_{_date_str}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

    with col2:
        st.download_button(
            label="Download Word (.docx)",
            data=docx_data,
            file_name=f"ReviewLens_Report_{_date_str}.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            use_container_width=True,
        )

    with col3:
        st.download_button(
            label="Download Bundle (.zip)",
            data=zip_data,
            file_name=f"ReviewLens_Report_{_date_str}.zip",
            mime="application/zip",
            use_container_width=True,
        )

    with col4:
        st.download_button(
            label="Download Markdown (.md)",
            data=md_data,
            file_name=f"ReviewLens_Report_{_date_str}.md",
            mime="text/markdown",
            use_container_width=True,
        )
