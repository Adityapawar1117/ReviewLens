"""PDF report generation using ReportLab with running footers and complete evidence appendix."""
from __future__ import annotations

import html
import io
from typing import Any, Dict, List, Optional

from config.settings import APP_NAME
from core.contracts import EvidencePayload, KPIStore
from guardrails.placeholders import substitute_placeholders
from llm.schemas import (
    REQUIRED_SECTIONS,
    ClaimCheck,
    GuardrailIssue,
    Report,
    ReportSection,
    SectionId,
    VerificationSummary,
)
from reporting.markdown import build_appendix_rows
from reporting.priority_chart import MANDATORY_FOOTNOTE, create_static_priority_chart


def build_pdf_story(
    report: Report,
    kpi_store: KPIStore,
    payload: EvidencePayload,
    verification: VerificationSummary,
    structural_issues: Optional[List[GuardrailIssue]] = None,
    image_bytes: Optional[bytes] = None,
) -> List[Any]:
    """Build the list of ReportLab flowables representing the canonical report and appendix."""
    # Lazy imports to ensure test_no_heavy_imports_at_module_level passes
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import (
        Image,
        KeepTogether,
        PageBreak,
        Paragraph,
        Spacer,
        Table,
        TableStyle,
    )

    styles = getSampleStyleSheet()

    # Custom typography styles
    style_title = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=colors.HexColor("#19191C"),
        spaceAfter=4,
    )
    style_meta = ParagraphStyle(
        "ReportMeta",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#71717A"),
        spaceAfter=12,
    )
    style_sec_h = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=16,
        textColor=colors.HexColor("#E53935"),
        spaceBefore=12,
        spaceAfter=6,
        keepWithNext=True,
    )
    style_claim_h = ParagraphStyle(
        "ClaimHeading",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=9.5,
        leading=12,
        spaceBefore=6,
        spaceAfter=2,
        keepWithNext=True,
    )
    style_body = ParagraphStyle(
        "ClaimBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=12.5,
        textColor=colors.HexColor("#1F2937"),
        spaceAfter=4,
    )
    style_issue = ParagraphStyle(
        "ClaimIssue",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8,
        leading=10,
        textColor=colors.HexColor("#B45309"),
        leftIndent=12,
        spaceAfter=3,
    )
    style_caption = ParagraphStyle(
        "ImageCaption",
        parent=styles["Italic"],
        fontName="Helvetica-Oblique",
        fontSize=7.5,
        leading=10,
        textColor=colors.HexColor("#71717A"),
        alignment=1,  # Center
        spaceBefore=4,
        spaceAfter=10,
    )
    style_cell = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7,
        leading=8.5,
        textColor=colors.HexColor("#111827"),
    )
    style_cell_hdr = ParagraphStyle(
        "TableCellHdr",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=7.5,
        leading=9,
        textColor=colors.HexColor("#FFFFFF"),
    )

    story: List[Any] = []

    # Title & Metadata
    story.append(Paragraph(f"{APP_NAME} — Customer Review Intelligence Report", style_title))
    story.append(
        Paragraph(
            f"<b>Model:</b> {report.llm_model}   |   <b>Prompt Version:</b> {report.prompt_version}",
            style_meta,
        )
    )

    # Verification Summary Callout Banner
    v_bg = colors.HexColor("#F0FDF4") if verification.flagged == 0 else colors.HexColor("#FFFBEB")
    v_border = colors.HexColor("#059669") if verification.flagged == 0 else colors.HexColor("#D97706")
    v_status_str = "All Claims Verified" if verification.flagged == 0 else f"{verification.flagged} Flagged Claims"

    summary_html = (
        f"<b>Verification Summary:</b> {verification.verified} of {verification.total_claims} claims verified "
        f"({v_status_str})"
    )
    if structural_issues:
        summary_html += "<br/><font color='#DC2626'><b>Structural Issues:</b> " + "; ".join(
            f"{s.code.value}: {s.message}" for s in structural_issues
        ) + "</font>"

    if report.needs_human_review:
        summary_html += "<br/><font color='#DC2626'><b>⚠️ FLAGGED FOR HUMAN REVIEW:</b> One or more sections had zero valid claims or dropped claim rate exceeded threshold.</font>"

    p_summary = Paragraph(summary_html, style_body)
    t_summary = Table([[p_summary]], colWidths=[504])
    t_summary.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), v_bg),
                ("BOX", (0, 0), (-1, -1), 1, v_border),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    story.append(t_summary)
    story.append(Spacer(1, 10))

    # Priority matrix static image
    if image_bytes is None:
        image_bytes = create_static_priority_chart(payload.aspects)

    sec_map: Dict[SectionId, ReportSection] = {s.section_id: s for s in report.sections}
    check_map: Dict[str, ClaimCheck] = {c.claim_id: c for c in verification.checks}

    # Render all 10 canonical sections in order
    for req_sec_id in REQUIRED_SECTIONS:
        sec = sec_map.get(req_sec_id)
        if not sec:
            story.append(
                Paragraph(
                    f"<b>{req_sec_id.value.replace('_', ' ').title()}</b>",
                    style_sec_h,
                )
            )
            story.append(
                Paragraph(
                    f"<font color='#DC2626'><i>[Unavailable Section] Canonical section '{req_sec_id.value}' was not generated.</i></font>",
                    style_body,
                )
            )
            if req_sec_id == SectionId.ASPECT_PRIORITY and image_bytes:
                story.append(Spacer(1, 4))
                img_flowable = Image(io.BytesIO(image_bytes), width=6.5 * inch, height=3.8 * inch)
                story.append(img_flowable)
                story.append(Paragraph(f"<i>* {MANDATORY_FOOTNOTE}</i>", style_caption))
            if req_sec_id == SectionId.METHODOLOGY and (report.warnings or payload.method_notes.llm_disclosure):
                story.append(Spacer(1, 4))
                story.append(Paragraph("<b>Data Hygiene & Unsupported Claim Removal:</b>", style_claim_h))
                if payload.method_notes.llm_disclosure:
                    story.append(Paragraph(f"• {html.escape(payload.method_notes.llm_disclosure)}", style_body))
                for w in report.warnings:
                    story.append(Paragraph(f"• {html.escape(w)}", style_body))
                story.append(Spacer(1, 4))
            story.append(Spacer(1, 8))
            continue

        story.append(Paragraph(f"<b>{sec.title}</b>", style_sec_h))

        for cl in sec.claims:
            substituted_text, _ = substitute_placeholders(cl.text, kpi_store)
            check = check_map.get(cl.claim_id)
            is_verified = (check.status == "verified") if check else True
            is_placeholder = cl.claim_id.endswith("-placeholder") or cl.text.startswith("[REVIEW REQUIRED]")

            if is_placeholder:
                status_badge = "⚠️ [REVIEW REQUIRED - ZERO VALID CLAIMS]"
                badge_color = "#DC2626"
            elif is_verified:
                status_badge = "✅ [VERIFIED]"
                badge_color = "#059669"
            else:
                status_badge = "⚠️ [FLAGGED]"
                badge_color = "#D97706"

            hdr_html = (
                f"<b>[{cl.claim_id}]</b> "
                f"<font color='{badge_color}'><b>{status_badge}</b></font> "
                f"<font color='#6B7280' size='7.5'>({cl.claim_type.value.upper()})</font>"
            )

            claim_flowables: List[Any] = [
                Paragraph(hdr_html, style_claim_h),
                Paragraph(html.escape(substituted_text), style_body),
            ]

            if check and check.issues:
                for iss in check.issues:
                    claim_flowables.append(
                        Paragraph(f"⚠️ <b>{iss.code.value}:</b> {html.escape(iss.message)}", style_issue)
                    )

            claim_flowables.append(Spacer(1, 4))
            story.append(KeepTogether(claim_flowables))

        # Append data hygiene warnings and LLM disclosure in Methodology section
        if req_sec_id == SectionId.METHODOLOGY and (report.warnings or payload.method_notes.llm_disclosure):
            story.append(Spacer(1, 4))
            story.append(Paragraph("<b>Data Hygiene & Unsupported Claim Removal:</b>", style_claim_h))
            if payload.method_notes.llm_disclosure:
                story.append(Paragraph(f"• {html.escape(payload.method_notes.llm_disclosure)}", style_body))
            for w in report.warnings:
                story.append(Paragraph(f"• {html.escape(w)}", style_body))
            story.append(Spacer(1, 4))

        # Anchor priority matrix image and mandatory footnote to canonical SectionId.ASPECT_PRIORITY
        if req_sec_id == SectionId.ASPECT_PRIORITY and image_bytes:
            story.append(Spacer(1, 4))
            # Image flowable scaled to fit printable width
            img_flowable = Image(io.BytesIO(image_bytes), width=6.5 * inch, height=3.8 * inch)
            story.append(img_flowable)
            story.append(Paragraph(f"<i>* {MANDATORY_FOOTNOTE}</i>", style_caption))

    # Appendix: Claim-to-Evidence Traceability Matrix
    story.append(PageBreak())
    story.append(Paragraph("<b>Appendix: Claim-to-Evidence Traceability Matrix</b>", style_sec_h))
    story.append(
        Paragraph(
            "Traceability mapping linking each claim identifier to verified KPI values, cited evidence snippets, and corresponding original review references.",
            style_meta,
        )
    )

    appendix_rows = build_appendix_rows(report, payload, verification)

    # Column widths summing to 504 pt
    col_widths = [65, 50, 85, 75, 75, 154]
    table_data = [
        [
            Paragraph("<b>Claim ID</b>", style_cell_hdr),
            Paragraph("<b>Status</b>", style_cell_hdr),
            Paragraph("<b>Cited KPIs</b>", style_cell_hdr),
            Paragraph("<b>Evidence IDs</b>", style_cell_hdr),
            Paragraph("<b>Review IDs</b>", style_cell_hdr),
            Paragraph("<b>Issues</b>", style_cell_hdr),
        ]
    ]

    for r_data in appendix_rows:
        stat_color = "#059669" if r_data.is_verified else "#D97706"
        stat_txt = f"<font color='{stat_color}'><b>{'Verified' if r_data.is_verified else 'FLAGGED'}</b></font>"

        kpis_txt = ", ".join(r_data.kpi_refs) if r_data.kpi_refs else "—"
        ev_txt = ", ".join(r_data.evidence_ids) if r_data.evidence_ids else "—"
        rev_txt = ", ".join(r_data.review_ids) if r_data.review_ids else "—"
        iss_txt = "; ".join(r_data.issues) if r_data.issues else "—"

        table_data.append(
            [
                Paragraph(f"<b>{r_data.claim_id}</b>", style_cell),
                Paragraph(stat_txt, style_cell),
                Paragraph(html.escape(kpis_txt), style_cell),
                Paragraph(html.escape(ev_txt), style_cell),
                Paragraph(html.escape(rev_txt), style_cell),
                Paragraph(html.escape(iss_txt), style_cell),
            ]
        )

    t_app = Table(table_data, colWidths=col_widths, repeatRows=1)
    t_app.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#19191C")),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E5E7EB")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#FFFFFF"), colors.HexColor("#F9FAFB")]),
            ]
        )
    )
    story.append(t_app)
    return story


def generate_pdf_report(
    report: Report,
    kpi_store: KPIStore,
    payload: EvidencePayload,
    verification: VerificationSummary,
    structural_issues: Optional[List[GuardrailIssue]] = None,
    image_bytes: Optional[bytes] = None,
) -> bytes:
    """Generate a downloadable, professionally formatted PDF document."""
    # Lazy imports to ensure test_no_heavy_imports_at_module_level passes
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas
    from reportlab.platypus import SimpleDocTemplate

    class NumberedCanvas(canvas.Canvas):
        """Two-pass canvas to dynamically compute and draw 'Page X of Y' headers and footers."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._saved_page_states = []

        def showPage(self):
            self._saved_page_states.append(dict(self.__dict__))
            self._startPage()

        def save(self):
            num_pages = len(self._saved_page_states)
            for state in self._saved_page_states:
                self.__dict__.update(state)
                self.draw_page_decorations(num_pages)
                super().showPage()
            super().save()

        def draw_page_decorations(self, page_count: int) -> None:
            self.saveState()
            self.setFont("Helvetica", 8)
            self.setFillColor(colors.HexColor("#71717A"))

            # Running Top Header
            self.drawString(54, 752, f"{APP_NAME} — Customer Review Intelligence Report")
            self.drawRightString(558, 752, f"Model: {report.llm_model}")
            self.setStrokeColor(colors.HexColor("#E5E7EB"))
            self.setLineWidth(0.6)
            self.line(54, 746, 558, 746)

            # Running Bottom Footer
            self.line(54, 46, 558, 46)
            self.drawString(54, 32, f"{APP_NAME} — Verified Business Report")
            self.drawRightString(558, 32, f"Page {self._pageNumber} of {page_count}")
            self.restoreState()

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54,
    )
    story = build_pdf_story(
        report=report,
        kpi_store=kpi_store,
        payload=payload,
        verification=verification,
        structural_issues=structural_issues,
        image_bytes=image_bytes,
    )
    doc.build(story, canvasmaker=NumberedCanvas)
    return buf.getvalue()
