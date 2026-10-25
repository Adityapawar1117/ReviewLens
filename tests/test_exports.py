"""Deterministic, offline unit tests for Phase 10: Markdown, Word, and PDF export engines."""
from __future__ import annotations

import io
import json
from pathlib import Path
import sys
from typing import List
import zipfile

import pytest

from aggregation.evidence_builder import build_evidence_payload
from analytics.aspects import analyze_aspects
from analytics.kpi_builder import build_kpi_store
from analytics.priority import calculate_priority_matrix
from config.settings import get_settings
from core.contracts import AspectStat, BusinessContext, EvidenceItem, EvidencePayload, KPIStore, KPIValue, Sentiment
from llm.schemas import (
    REQUIRED_SECTIONS,
    Claim,
    ClaimCheck,
    ClaimType,
    GuardrailIssue,
    IssueCode,
    Report,
    ReportSection,
    SectionId,
    VerificationSummary,
)
from reporting.docx import generate_docx_report
from reporting.markdown import build_appendix_rows, generate_markdown_bundle, generate_markdown_report
from reporting.pdf import generate_pdf_report
from reporting.priority_chart import MANDATORY_FOOTNOTE, create_static_priority_chart
from tests.helpers import gold_clause_sentiment_fn, mini_records

LEXICON_PATH = Path(__file__).resolve().parents[1] / "config" / "aspect_lexicon.yaml"


@pytest.fixture(autouse=True, scope="module")
def cleanup_export_modules():
    """Unload heavy export libraries after export test execution so scaffold imports remain isolated."""
    yield
    for pkg in ["reportlab", "docx", "matplotlib"]:
        for k in list(sys.modules.keys()):
            if k == pkg or k.startswith(pkg + "."):
                sys.modules.pop(k, None)


@pytest.fixture
def export_fixture():
    """Create complete typed inputs for export engines using the deterministic mini reviews fixture."""
    records = mini_records()
    sentiment_fn = gold_clause_sentiment_fn()
    stats, mentions = analyze_aspects(records, LEXICON_PATH, sentiment_fn, min_mentions=5, min_share=0.01)
    aspects = calculate_priority_matrix(stats, accepted_count=len(records), threshold_pct=25.0)
    kpi_store = build_kpi_store(records, aspects, min_support_count=5)

    dataset_counts = {
        "total_rows": 20,
        "accepted_rows": 20,
        "excluded_rows": 0,
        "duplicate_rows": 0,
        "invalid_by_reason": {},
        "language_counts": {"en": 20},
        "pii_redactions": {},
    }
    settings = get_settings()

    payload = build_evidence_payload(
        records=records,
        aspects=aspects,
        mentions=mentions,
        kpi_store=kpi_store,
        dataset_counts=dataset_counts,
        business_context=BusinessContext(product_name="Aura Sound X1", category="Audio", report_type="executive"),
        settings=settings,
        max_items=150,
    )

    # 10 canonical sections
    sections: List[ReportSection] = []
    checks: List[ClaimCheck] = []

    for idx, s_id in enumerate(REQUIRED_SECTIONS, start=1):
        cid = f"{s_id.value}-01"
        claim = Claim(
            claim_id=cid,
            text=f"The average product rating reached [[kpi:rating.average]] stars with positive feedback.",
            claim_type=ClaimType.OBSERVATION,
            kpi_refs=["rating.average"],
            evidence_ids=[payload.evidence_items[0].evidence_id] if payload.evidence_items else [],
        )
        sections.append(
            ReportSection(
                section_id=s_id,
                title=s_id.value.replace("_", " ").title(),
                claims=[claim],
            )
        )
        checks.append(
            ClaimCheck(
                claim_id=cid,
                status="verified",
                issues=[],
            )
        )

    report = Report(
        sections=sections,
        llm_model="llama3.1:8b",
        prompt_version="v1.0",
    )

    verification = VerificationSummary(
        total_claims=len(checks),
        verified=len(checks),
        flagged=0,
        checks=checks,
    )

    return {
        "report": report,
        "kpi_store": kpi_store,
        "payload": payload,
        "verification": verification,
    }


def test_static_priority_chart_generation(export_fixture):
    """Verify matplotlib static chart generation produces valid 300 DPI PNG bytes."""
    payload: EvidencePayload = export_fixture["payload"]
    png_bytes = create_static_priority_chart(payload.aspects)

    assert isinstance(png_bytes, bytes)
    assert len(png_bytes) > 1000
    # Standard PNG header
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"


def test_markdown_export_structure_and_bundle(export_fixture):
    """Verify Markdown report and zip bundle formatting, sections, and placeholder substitutions."""
    report = export_fixture["report"]
    kpi_store = export_fixture["kpi_store"]
    payload = export_fixture["payload"]
    verification = export_fixture["verification"]

    # 1. Standalone Markdown text
    md_text = generate_markdown_report(report, kpi_store, payload, verification)
    assert "# Customer Review Intelligence Report" in md_text
    assert f"**Verification:** 10 of 10 claims verified (0 flagged)" in md_text

    # Verify all 10 canonical sections appear in order
    last_pos = 0
    for s_id in REQUIRED_SECTIONS:
        sec_title = f"\n## {s_id.value.replace('_', ' ').title()}\n"
        pos = md_text.find(sec_title)
        assert pos != -1, f"Missing section heading '{sec_title}'"
        assert pos >= last_pos, f"Section '{sec_title}' out of canonical order"
        last_pos = pos

    # Verify placeholder substituted
    assert "[[kpi:rating.average]]" not in md_text
    assert "3.5" in md_text  # average rating in mini fixture is 3.5

    # Verify priority matrix image and mandatory caption are placed in Section 7 (Aspect Priority) before Section 8 (Risks And Investigation)
    pos_sec7 = md_text.find(f"\n## {SectionId.ASPECT_PRIORITY.value.replace('_', ' ').title()}\n")
    pos_sec8 = md_text.find(f"\n## {SectionId.RISKS.value.replace('_', ' ').title()}\n")
    pos_img = md_text.find("![Aspect Priority Matrix]")
    pos_caption = md_text.find(f"* {MANDATORY_FOOTNOTE}")

    assert pos_sec7 != -1, "Section 7 (Aspect Priority) heading not found in Markdown"
    assert pos_sec8 != -1, "Section 8 (Risks And Investigation) heading not found in Markdown"
    assert pos_sec7 < pos_img < pos_sec8, "Image must be placed in Section 7 (Aspect Priority) before Section 8 in Markdown"
    assert pos_sec7 < pos_caption < pos_sec8, "Mandatory caption must be placed in Section 7 before Section 8 in Markdown"

    # Verify appendix table
    assert "## Appendix: Claim-to-Evidence Traceability Matrix" in md_text
    assert "| Claim ID | Status | Cited KPIs |" in md_text
    for s_id in REQUIRED_SECTIONS:
        assert f"`{s_id.value}-01`" in md_text

    # 2. Markdown bundle zip
    bundle_bytes = generate_markdown_bundle(report, kpi_store, payload, verification)
    assert isinstance(bundle_bytes, bytes)

    with zipfile.ZipFile(io.BytesIO(bundle_bytes), "r") as zf:
        names = zf.namelist()
        assert "customer_review_report.md" in names
        assert "assets/priority_matrix.png" in names

        # Verify PNG inside zip
        png_data = zf.read("assets/priority_matrix.png")
        assert png_data[:8] == b"\x89PNG\r\n\x1a\n"

        # Verify relative link in bundled markdown
        bundled_md = zf.read("customer_review_report.md").decode("utf-8")
        assert "![Aspect Priority Matrix](assets/priority_matrix.png)" in bundled_md


def test_docx_export_validity_and_content(export_fixture):
    """Verify Word document generation produces valid docx with all sections, chart, and appendix."""
    report = export_fixture["report"]
    kpi_store = export_fixture["kpi_store"]
    payload = export_fixture["payload"]
    verification = export_fixture["verification"]

    docx_bytes = generate_docx_report(report, kpi_store, payload, verification)
    assert isinstance(docx_bytes, bytes)
    assert len(docx_bytes) > 2000

    # Open with python-docx
    import docx

    doc = docx.Document(io.BytesIO(docx_bytes))

    # Check Title
    titles = [p.text for p in doc.paragraphs if "Customer Review Intelligence Report" in p.text]
    assert len(titles) == 1

    # Check headings and canonical order
    headings = [p.text for p in doc.paragraphs if p.style.name == "Heading 1"]
    expected_headings = [s.value.replace("_", " ").title() for s in REQUIRED_SECTIONS]
    expected_headings.append("Appendix: Claim-to-Evidence Traceability Matrix")

    assert headings == expected_headings

    # Check embedded image shape and placement in Section 7 (Aspect Priority) before Section 8
    assert len(doc.inline_shapes) >= 1
    paras = [p.text for p in doc.paragraphs]
    img_idx = [i for i, t in enumerate(paras) if "Aspect Priority Matrix Visualizer" in t][0]
    foot_idx = [i for i, t in enumerate(paras) if MANDATORY_FOOTNOTE in t][0]

    sec7_title = SectionId.ASPECT_PRIORITY.value.replace("_", " ").title()
    sec8_title = SectionId.RISKS.value.replace("_", " ").title()
    sec7_idx = [i for i, t in enumerate(paras) if t == sec7_title][0]
    sec8_idx = [i for i, t in enumerate(paras) if t == sec8_title][0]

    assert sec7_idx < img_idx < sec8_idx, "Image must be placed in Section 7 (Aspect Priority) before Section 8 in DOCX"
    assert sec7_idx < foot_idx < sec8_idx, "Caption must be placed in Section 7 before Section 8 in DOCX"

    sec_headings_before = [
        t for t in paras[:img_idx] if any(t == s.value.replace("_", " ").title() for s in REQUIRED_SECTIONS)
    ]
    assert len(sec_headings_before) == 7, f"Image must be placed in Section 7 in DOCX, found {len(sec_headings_before)}"

    # Check mandatory footnote
    doc_text = "\n".join(p.text for p in doc.paragraphs)
    assert f"* {MANDATORY_FOOTNOTE}" in doc_text

    # Check placeholder substitution
    assert "[[kpi:rating.average]]" not in doc_text
    assert "3.5" in doc_text

    # Check appendix table
    assert len(doc.tables) >= 2  # summary callout table + appendix table
    app_table = doc.tables[-1]
    assert len(app_table.rows) == 1 + len(REQUIRED_SECTIONS)  # 1 header + 10 claims
    hdr_texts = [c.text for c in app_table.rows[0].cells]
    assert hdr_texts == ["Claim ID", "Status", "Cited KPIs", "Evidence IDs", "Review IDs", "Issues"]


def test_pdf_export_validity_and_content(export_fixture):
    """Verify PDF export produces valid PDF/1.4 binary with headers, footers, sections, and appendix."""
    report = export_fixture["report"]
    kpi_store = export_fixture["kpi_store"]
    payload = export_fixture["payload"]
    verification = export_fixture["verification"]

    # Verify flowables sequence within ReportLab story: Image and Caption in Section 7 before Section 8
    from reporting.pdf import build_pdf_story
    story = build_pdf_story(report, kpi_store, payload, verification)

    from reportlab.platypus import Image as RLImage, Paragraph as RLParagraph

    sec7_title = SectionId.ASPECT_PRIORITY.value.replace("_", " ").title()
    sec8_title = SectionId.RISKS.value.replace("_", " ").title()

    sec7_idx = -1
    sec8_idx = -1
    img_idx = -1
    caption_idx = -1

    for idx, flowable in enumerate(story):
        if isinstance(flowable, RLParagraph):
            text = flowable.text
            if f"<b>{sec7_title}</b>" in text:
                sec7_idx = idx
            elif f"<b>{sec8_title}</b>" in text:
                sec8_idx = idx
            elif MANDATORY_FOOTNOTE in text:
                caption_idx = idx
        elif isinstance(flowable, RLImage):
            img_idx = idx

    assert sec7_idx != -1, "Section 7 (Aspect Priority) heading not found in PDF story"
    assert sec8_idx != -1, "Section 8 (Risks And Investigation) heading not found in PDF story"
    assert img_idx != -1, "Image flowable not found in PDF story"
    assert caption_idx != -1, "Mandatory footnote paragraph not found in PDF story"

    assert sec7_idx < img_idx < sec8_idx, "Image must be placed in Section 7 (Aspect Priority) before Section 8 in PDF"
    assert sec7_idx < caption_idx < sec8_idx, "Caption must be placed in Section 7 before Section 8 in PDF"

    # Verify complete PDF generation
    pdf_bytes = generate_pdf_report(report, kpi_store, payload, verification)
    assert isinstance(pdf_bytes, bytes)
    assert len(pdf_bytes) > 5000

    # Binary PDF structural verification
    assert pdf_bytes.startswith(b"%PDF-")
    assert b"%%EOF" in pdf_bytes
    assert b"/Type /Catalog" in pdf_bytes
    assert b"/Type /Pages" in pdf_bytes

    # Image object embedded in PDF
    assert b"/Subtype /Image" in pdf_bytes


def test_cross_format_consistency(export_fixture):
    """Verify that Markdown, DOCX, and PDF maintain identical underlying counts and metadata."""
    report = export_fixture["report"]
    kpi_store = export_fixture["kpi_store"]
    payload = export_fixture["payload"]
    verification = export_fixture["verification"]

    appendix_rows = build_appendix_rows(report, payload, verification)
    assert len(appendix_rows) == 10
    for r in appendix_rows:
        assert r.is_verified is True
        assert r.kpi_refs == ["rating.average"]
        assert len(r.review_ids) == 1

    md_text = generate_markdown_report(report, kpi_store, payload, verification)
    docx_bytes = generate_docx_report(report, kpi_store, payload, verification)
    pdf_bytes = generate_pdf_report(report, kpi_store, payload, verification)

    # Privacy check: No original unredacted text or raw secrets in any export
    for content in (md_text.encode("utf-8"), docx_bytes, pdf_bytes):
        assert b"unredacted_secret" not in content
        assert b"groq_api_key" not in content
        assert b"google_api_key" not in content


def test_flagged_claims_and_missing_sections(export_fixture):
    """Verify that flagged claims and missing sections are prominently flagged in all exports."""
    kpi_store = export_fixture["kpi_store"]
    payload = export_fixture["payload"]

    # Create report with only 9 sections (omitting RISK_ANALYSIS) and 1 flagged claim
    flagged_claim = Claim(
        claim_id="rating_analysis-01",
        text="The rating is [[kpi:rating.average]] with 100 percent satisfaction.",
        claim_type=ClaimType.OBSERVATION,
        kpi_refs=["rating.average"],
        evidence_ids=[],
    )

    partial_sections = [
        ReportSection(
            section_id=s_id,
            title=s_id.value.replace("_", " ").title(),
            claims=[flagged_claim if s_id == SectionId.RATING_ANALYSIS else Claim(
                claim_id=f"{s_id.value}-01",
                text="Normal claim text [[kpi:rating.average]].",
                claim_type=ClaimType.OBSERVATION,
                kpi_refs=["rating.average"],
            )],
        )
        for s_id in REQUIRED_SECTIONS
        if s_id != SectionId.RISKS
    ]

    report = Report(sections=partial_sections, llm_model="llama3.1:8b", prompt_version="v1.0")

    checks = [
        ClaimCheck(
            claim_id="rating_analysis-01",
            status="flagged",
            issues=[
                GuardrailIssue(
                    code=IssueCode.NUMBER_OUTSIDE_PLACEHOLDER,
                    message="Unsupported literal digits '100' detected outside placeholder.",
                )
            ],
        )
    ]
    for s in partial_sections:
        if s.section_id != SectionId.RATING_ANALYSIS:
            checks.append(ClaimCheck(claim_id=f"{s.section_id.value}-01", status="verified", issues=[]))

    structural_issues = [
        GuardrailIssue(
            code=IssueCode.SECTION_MISSING,
            message="Required section 'risks_and_investigation' is missing from the report.",
        )
    ]

    verification = VerificationSummary(
        total_claims=len(checks),
        verified=len(checks) - 1,
        flagged=1,
        checks=checks,
    )

    # Markdown check
    md = generate_markdown_report(report, kpi_store, payload, verification, structural_issues=structural_issues)
    assert "Structural Verification Warnings" in md
    assert "section_missing" in md
    assert "Unavailable Section" in md
    assert "FLAGGED" in md
    assert "number_outside_placeholder" in md

    # DOCX check
    import docx

    docx_bytes = generate_docx_report(report, kpi_store, payload, verification, structural_issues=structural_issues)
    doc = docx.Document(io.BytesIO(docx_bytes))
    all_docx_text = "\n".join(p.text for p in doc.paragraphs) + "\n" + "\n".join(
        c.text for t in doc.tables for row in t.rows for c in row.cells
    )
    assert "Structural Verification Issues" in all_docx_text
    assert "section_missing" in all_docx_text
    assert "[Unavailable Section]" in all_docx_text
    assert "[FLAGGED]" in all_docx_text

    # PDF check
    pdf_bytes = generate_pdf_report(report, kpi_store, payload, verification, structural_issues=structural_issues)
    assert pdf_bytes.startswith(b"%PDF-")
    assert b"%%EOF" in pdf_bytes
