"""DOCX report generation using python-docx with complete evidence appendix."""
from __future__ import annotations

import io
from typing import Dict, List, Optional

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


def generate_docx_report(
    report: Report,
    kpi_store: KPIStore,
    payload: EvidencePayload,
    verification: VerificationSummary,
    structural_issues: Optional[List[GuardrailIssue]] = None,
    image_bytes: Optional[bytes] = None,
) -> bytes:
    """Generate a downloadable, professionally formatted Word (.docx) document."""
    # Lazy import to ensure test_no_heavy_imports_at_module_level passes
    import docx
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt, RGBColor

    doc = docx.Document()

    # Set page margins to 0.8 inches
    for s in doc.sections:
        s.top_margin = Inches(0.8)
        s.bottom_margin = Inches(0.8)
        s.left_margin = Inches(0.8)
        s.right_margin = Inches(0.8)

    # Document Title
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run_title = p_title.add_run(f"{APP_NAME} — Customer Review Intelligence Report")
    run_title.font.name = "Calibri"
    run_title.font.size = Pt(22)
    run_title.font.bold = True
    run_title.font.color.rgb = RGBColor(0x19, 0x19, 0x1C)

    # Subtitle / Metadata
    p_meta = doc.add_paragraph()
    p_meta.paragraph_format.space_after = Pt(14)
    run_meta = p_meta.add_run(
        f"Model: {report.llm_model}   |   Prompt Version: {report.prompt_version}"
    )
    run_meta.font.size = Pt(9.5)
    run_meta.font.color.rgb = RGBColor(0x71, 0x71, 0x7A)

    # Verification Summary Callout Table
    summary_table = doc.add_table(rows=1, cols=1)
    summary_table.autofit = True
    cell = summary_table.cell(0, 0)
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_shd = OxmlElement("w:shd")
    tc_shd.set(qn("w:val"), "clear")
    tc_shd.set(qn("w:color"), "auto")
    bg_hex = "F0FDF4" if verification.flagged == 0 else "FFFBEB"
    tc_shd.set(qn("w:fill"), bg_hex)
    tc_pr.append(tc_shd)

    p_sum = cell.paragraphs[0]
    p_sum.paragraph_format.space_before = Pt(6)
    p_sum.paragraph_format.space_after = Pt(6)
    run_sum_lbl = p_sum.add_run("Verification Summary: ")
    run_sum_lbl.font.bold = True
    run_sum_lbl.font.size = Pt(10)
    run_sum_val = p_sum.add_run(
        f"{verification.verified} of {verification.total_claims} claims verified "
        f"({verification.flagged} flagged)"
    )
    run_sum_val.font.size = Pt(10)
    run_sum_val.font.bold = True
    run_sum_val.font.color.rgb = (
        RGBColor(0x05, 0x96, 0x69) if verification.flagged == 0 else RGBColor(0xD9, 0x77, 0x06)
    )

    if report.needs_human_review:
        p_rev = cell.add_paragraph()
        p_rev.paragraph_format.space_after = Pt(4)
        run_rev = p_rev.add_run("⚠️ FLAGGED FOR HUMAN REVIEW: One or more sections had zero valid claims or dropped claim rate exceeded threshold.")
        run_rev.font.bold = True
        run_rev.font.size = Pt(9.5)
        run_rev.font.color.rgb = RGBColor(0xDC, 0x26, 0x26)

    if structural_issues:
        p_struct = cell.add_paragraph()
        p_struct.paragraph_format.space_after = Pt(4)
        run_st = p_struct.add_run("Structural Verification Issues: ")
        run_st.font.bold = True
        run_st.font.size = Pt(9)
        run_st.font.color.rgb = RGBColor(0xDC, 0x26, 0x26)
        for s_iss in structural_issues:
            p_iss = cell.add_paragraph()
            p_iss.paragraph_format.left_indent = Inches(0.2)
            p_iss.paragraph_format.space_after = Pt(2)
            run_iss = p_iss.add_run(f"• {s_iss.code.value}: {s_iss.message}")
            run_iss.font.size = Pt(8.5)
            run_iss.font.color.rgb = RGBColor(0xDC, 0x26, 0x26)

    doc.add_paragraph().paragraph_format.space_after = Pt(12)

    # Static priority chart bytes
    if image_bytes is None:
        image_bytes = create_static_priority_chart(payload.aspects)

    sec_map: Dict[SectionId, ReportSection] = {s.section_id: s for s in report.sections}
    check_map: Dict[str, ClaimCheck] = {c.claim_id: c for c in verification.checks}

    # Render all 10 canonical sections in order
    for req_sec_id in REQUIRED_SECTIONS:
        sec = sec_map.get(req_sec_id)
        if not sec:
            h_miss = doc.add_heading(req_sec_id.value.replace("_", " ").title(), level=1)
            h_miss.paragraph_format.space_before = Pt(14)
            h_miss.paragraph_format.space_after = Pt(4)
            p_miss = doc.add_paragraph()
            r_miss = p_miss.add_run(
                f"[Unavailable Section] Canonical section '{req_sec_id.value}' was not generated."
            )
            r_miss.font.italic = True
            r_miss.font.color.rgb = RGBColor(0xDC, 0x26, 0x26)
            if req_sec_id == SectionId.ASPECT_PRIORITY and image_bytes:
                p_img_title = doc.add_paragraph()
                p_img_title.paragraph_format.space_before = Pt(10)
                p_img_title.paragraph_format.space_after = Pt(4)
                r_img_title = p_img_title.add_run("Aspect Priority Matrix Visualizer")
                r_img_title.font.bold = True
                r_img_title.font.size = Pt(11)

                p_img = doc.add_paragraph()
                p_img.paragraph_format.space_after = Pt(4)
                doc.add_picture(io.BytesIO(image_bytes), width=Inches(6.2))

                p_foot = doc.add_paragraph()
                p_foot.paragraph_format.space_after = Pt(10)
                r_foot = p_foot.add_run(f"* {MANDATORY_FOOTNOTE}")
                r_foot.font.size = Pt(8.5)
                r_foot.font.italic = True
                r_foot.font.color.rgb = RGBColor(0x71, 0x71, 0x7A)
            if req_sec_id == SectionId.METHODOLOGY and (report.warnings or payload.method_notes.llm_disclosure):
                p_warn_hdr = doc.add_paragraph()
                p_warn_hdr.paragraph_format.space_before = Pt(8)
                p_warn_hdr.paragraph_format.space_after = Pt(2)
                r_wh = p_warn_hdr.add_run("Data Hygiene & Unsupported Claim Removal:")
                r_wh.font.bold = True
                r_wh.font.size = Pt(9.5)
                if payload.method_notes.llm_disclosure:
                    p_disc = doc.add_paragraph()
                    p_disc.paragraph_format.left_indent = Inches(0.2)
                    p_disc.paragraph_format.space_after = Pt(2)
                    r_disc = p_disc.add_run(f"• {payload.method_notes.llm_disclosure}")
                    r_disc.font.size = Pt(8.5)
                for w in report.warnings:
                    p_w = doc.add_paragraph()
                    p_w.paragraph_format.left_indent = Inches(0.2)
                    p_w.paragraph_format.space_after = Pt(2)
                    r_w = p_w.add_run(f"• {w}")
                    r_w.font.size = Pt(8.5)
            continue

        h = doc.add_heading(sec.title, level=1)
        h.paragraph_format.space_before = Pt(16)
        h.paragraph_format.space_after = Pt(4)
        h.paragraph_format.keep_with_next = True
        for r in h.runs:
            r.font.name = "Calibri"
            r.font.size = Pt(14)
            r.font.bold = True
            r.font.color.rgb = RGBColor(0xE5, 0x39, 0x35)

        for cl in sec.claims:
            substituted_text, _ = substitute_placeholders(cl.text, kpi_store)
            check = check_map.get(cl.claim_id)
            is_verified = (check.status == "verified") if check else True

            p_claim_hdr = doc.add_paragraph()
            p_claim_hdr.paragraph_format.space_before = Pt(8)
            p_claim_hdr.paragraph_format.space_after = Pt(2)
            p_claim_hdr.paragraph_format.keep_with_next = True

            run_cid = p_claim_hdr.add_run(f"[{cl.claim_id}] ")
            run_cid.font.bold = True
            run_cid.font.size = Pt(10)

            is_placeholder = cl.claim_id.endswith("-placeholder") or cl.text.startswith("[REVIEW REQUIRED]")
            if is_placeholder:
                badge_text = "[REVIEW REQUIRED - ZERO VALID CLAIMS]"
                badge_color = RGBColor(0xDC, 0x26, 0x26)
            elif is_verified:
                badge_text = "[VERIFIED]"
                badge_color = RGBColor(0x05, 0x96, 0x69)
            else:
                badge_text = "[FLAGGED]"
                badge_color = RGBColor(0xD9, 0x77, 0x06)

            run_badge = p_claim_hdr.add_run(badge_text)
            run_badge.font.bold = True
            run_badge.font.size = Pt(9)
            run_badge.font.color.rgb = badge_color

            p_body = doc.add_paragraph()
            p_body.paragraph_format.space_after = Pt(6)
            run_body = p_body.add_run(substituted_text)
            run_body.font.size = Pt(10)
            run_body.font.name = "Calibri"

            if check and check.issues:
                for iss in check.issues:
                    p_iss = doc.add_paragraph()
                    p_iss.paragraph_format.left_indent = Inches(0.2)
                    p_iss.paragraph_format.space_after = Pt(2)
                    run_warn = p_iss.add_run(f"⚠️ Flagged Issue: {iss.code.value} - {iss.message}")
                    run_warn.font.size = Pt(8.5)
                    run_warn.font.color.rgb = RGBColor(0xD9, 0x77, 0x06)

        # Append data hygiene warnings and LLM disclosure in Methodology section
        if req_sec_id == SectionId.METHODOLOGY and (report.warnings or payload.method_notes.llm_disclosure):
            p_warn_hdr = doc.add_paragraph()
            p_warn_hdr.paragraph_format.space_before = Pt(8)
            p_warn_hdr.paragraph_format.space_after = Pt(2)
            r_wh = p_warn_hdr.add_run("Data Hygiene & Unsupported Claim Removal:")
            r_wh.font.bold = True
            r_wh.font.size = Pt(9.5)
            if payload.method_notes.llm_disclosure:
                p_disc = doc.add_paragraph()
                p_disc.paragraph_format.left_indent = Inches(0.2)
                p_disc.paragraph_format.space_after = Pt(2)
                r_disc = p_disc.add_run(f"• {payload.method_notes.llm_disclosure}")
                r_disc.font.size = Pt(8.5)
            for w in report.warnings:
                p_w = doc.add_paragraph()
                p_w.paragraph_format.left_indent = Inches(0.2)
                p_w.paragraph_format.space_after = Pt(2)
                r_w = p_w.add_run(f"• {w}")
                r_w.font.size = Pt(8.5)

        # Anchor priority matrix image and mandatory footnote to canonical SectionId.ASPECT_PRIORITY
        if req_sec_id == SectionId.ASPECT_PRIORITY and image_bytes:
            p_img_title = doc.add_paragraph()
            p_img_title.paragraph_format.space_before = Pt(10)
            p_img_title.paragraph_format.space_after = Pt(4)
            r_img_title = p_img_title.add_run("Aspect Priority Matrix Visualizer")
            r_img_title.font.bold = True
            r_img_title.font.size = Pt(11)

            p_img = doc.add_paragraph()
            p_img.paragraph_format.space_after = Pt(4)
            doc.add_picture(io.BytesIO(image_bytes), width=Inches(6.2))

            p_foot = doc.add_paragraph()
            p_foot.paragraph_format.space_after = Pt(10)
            r_foot = p_foot.add_run(f"* {MANDATORY_FOOTNOTE}")
            r_foot.font.size = Pt(8.5)
            r_foot.font.italic = True
            r_foot.font.color.rgb = RGBColor(0x71, 0x71, 0x7A)

    # Appendix: Claim-to-Evidence Traceability Matrix
    doc.add_page_break()
    h_app = doc.add_heading("Appendix: Claim-to-Evidence Traceability Matrix", level=1)
    h_app.paragraph_format.space_before = Pt(14)
    h_app.paragraph_format.space_after = Pt(8)
    for r in h_app.runs:
        r.font.name = "Calibri"
        r.font.size = Pt(14)
        r.font.bold = True
        r.font.color.rgb = RGBColor(0xE5, 0x39, 0x35)

    appendix_rows = build_appendix_rows(report, payload, verification)
    col_headers = ["Claim ID", "Status", "Cited KPIs", "Evidence IDs", "Review IDs", "Issues"]
    table = doc.add_table(rows=1 + len(appendix_rows), cols=len(col_headers))
    table.autofit = True

    # Header styling
    hdr_cells = table.rows[0].cells
    for i, title in enumerate(col_headers):
        hdr_cells[i].text = title
        p_hdr = hdr_cells[i].paragraphs[0]
        p_hdr.runs[0].font.bold = True
        p_hdr.runs[0].font.size = Pt(9)
        p_hdr.runs[0].font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        # Dark header background
        tc_pr = hdr_cells[i]._tc.get_or_add_tcPr()
        tc_shd = OxmlElement("w:shd")
        tc_shd.set(qn("w:val"), "clear")
        tc_shd.set(qn("w:color"), "auto")
        tc_shd.set(qn("w:fill"), "19191C")
        tc_pr.append(tc_shd)

    # Populate rows
    for row_idx, r_data in enumerate(appendix_rows, start=1):
        row_cells = table.rows[row_idx].cells
        row_cells[0].text = r_data.claim_id
        row_cells[1].text = "Verified" if r_data.is_verified else "FLAGGED"
        row_cells[2].text = ", ".join(r_data.kpi_refs) if r_data.kpi_refs else "—"
        row_cells[3].text = ", ".join(r_data.evidence_ids) if r_data.evidence_ids else "—"
        row_cells[4].text = ", ".join(r_data.review_ids) if r_data.review_ids else "—"
        row_cells[5].text = "; ".join(r_data.issues) if r_data.issues else "—"

        for c_idx in range(len(col_headers)):
            p_cell = row_cells[c_idx].paragraphs[0]
            if p_cell.runs:
                p_cell.runs[0].font.size = Pt(8)
                p_cell.runs[0].font.name = "Calibri"
                if c_idx == 1:
                    p_cell.runs[0].font.bold = True
                    p_cell.runs[0].font.color.rgb = (
                        RGBColor(0x05, 0x96, 0x69) if r_data.is_verified else RGBColor(0xD9, 0x77, 0x06)
                    )

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()
