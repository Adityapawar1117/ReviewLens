"""Markdown report generation with complete evidence appendix and bundle export."""
from __future__ import annotations

import html
import io
import re
import zipfile
from dataclasses import dataclass
from typing import Dict, List, Optional

from config.settings import APP_NAME
from core.contracts import EvidencePayload, KPIStore
from guardrails.placeholders import substitute_placeholders
from llm.schemas import (
    REQUIRED_SECTIONS,
    Claim,
    ClaimCheck,
    GuardrailIssue,
    Report,
    ReportSection,
    SectionId,
    VerificationSummary,
)
from reporting.priority_chart import MANDATORY_FOOTNOTE, create_static_priority_chart


@dataclass
class ExportClaimView:
    claim_id: str
    text_substituted: str
    claim_type: str
    is_verified: bool
    status: str
    kpi_refs: List[str]
    evidence_ids: List[str]
    review_ids: List[str]
    issues: List[str]


def build_appendix_rows(
    report: Report,
    payload: EvidencePayload,
    verification: VerificationSummary,
) -> List[ExportClaimView]:
    """Map every claim to cited KPIs, resolved review IDs, and verification results."""
    ev_map: Dict[str, str] = {e.evidence_id: e.review_id for e in payload.evidence_items}
    check_map: Dict[str, ClaimCheck] = {c.claim_id: c for c in verification.checks}

    rows: List[ExportClaimView] = []
    for sec in report.sections:
        for cl in sec.claims:
            check = check_map.get(cl.claim_id)
            is_verified = (check.status == "verified") if check else True
            status_str = check.status if check else "verified"
            issues_list = [f"{iss.code.value}: {iss.message}" for iss in check.issues] if check else []

            # Resolve evidence IDs to review IDs
            resolved_reviews: List[str] = []
            for eid in cl.evidence_ids:
                if eid in ev_map:
                    resolved_reviews.append(ev_map[eid])
                else:
                    resolved_reviews.append(f"Unresolved({eid})")

            rows.append(
                ExportClaimView(
                    claim_id=cl.claim_id,
                    text_substituted=cl.text,
                    claim_type=cl.claim_type.value,
                    is_verified=is_verified,
                    status=status_str,
                    kpi_refs=list(cl.kpi_refs),
                    evidence_ids=list(cl.evidence_ids),
                    review_ids=resolved_reviews,
                    issues=issues_list,
                )
            )
    return rows


def generate_markdown_report(
    report: Report,
    kpi_store: KPIStore,
    payload: EvidencePayload,
    verification: VerificationSummary,
    structural_issues: Optional[List[GuardrailIssue]] = None,
    image_rel_path: Optional[str] = "assets/priority_matrix.png",
) -> str:
    """Generate canonical Markdown text representation of the report."""
    lines: List[str] = []

    # Title & Metadata
    lines.append(f"# {APP_NAME} — Customer Review Intelligence Report")
    lines.append("")
    lines.append(f"**Model:** `{report.llm_model}` | **Prompt Version:** `{report.prompt_version}`")
    lines.append(
        f"**Verification:** {verification.verified} of {verification.total_claims} claims verified "
        f"({verification.flagged} flagged)"
    )
    lines.append("")

    # Human review required banner
    if report.needs_human_review:
        lines.append("> ⚠️ **FLAGGED FOR HUMAN REVIEW:** One or more sections had zero valid claims or dropped claim rate exceeded threshold.")
        lines.append("")

    # Structural issues banner
    if structural_issues:
        lines.append("> ⚠️ **Structural Verification Warnings:**")
        for s_iss in structural_issues:
            lines.append(f"> - `{s_iss.code.value}`: {s_iss.message}")
        lines.append("")

    lines.append("---")
    lines.append("")

    # Map sections by SectionId
    sec_map: Dict[SectionId, ReportSection] = {s.section_id: s for s in report.sections}
    check_map: Dict[str, ClaimCheck] = {c.claim_id: c for c in verification.checks}

    # Render all 10 canonical sections in order
    for req_sec_id in REQUIRED_SECTIONS:
        sec = sec_map.get(req_sec_id)
        if not sec:
            lines.append(f"## {req_sec_id.value.replace('_', ' ').title()}")
            lines.append("")
            lines.append(
                f"> ⚠️ **Unavailable Section:** Canonical section `{req_sec_id.value}` "
                "was not produced by the generation pipeline."
            )
            lines.append("")
            if req_sec_id == SectionId.ASPECT_PRIORITY and image_rel_path:
                lines.append("### Priority Matrix Visualizer")
                lines.append("")
                lines.append(f"![Aspect Priority Matrix]({image_rel_path})")
                lines.append("")
                lines.append(f"* {MANDATORY_FOOTNOTE}")
                lines.append("")
            if req_sec_id == SectionId.METHODOLOGY and (report.warnings or payload.method_notes.llm_disclosure):
                lines.append("### Data Hygiene & Unsupported Claim Removal")
                lines.append("")
                if payload.method_notes.llm_disclosure:
                    lines.append(f"- {payload.method_notes.llm_disclosure}")
                for w in report.warnings:
                    lines.append(f"- {w}")
                lines.append("")
            continue

        lines.append(f"## {sec.title}")
        lines.append(f"*Section ID: `{sec.section_id.value}`*")
        lines.append("")

        for cl in sec.claims:
            substituted_text, _ = substitute_placeholders(cl.text, kpi_store)
            check = check_map.get(cl.claim_id)
            is_verified = (check.status == "verified") if check else True
            is_placeholder = cl.claim_id.endswith("-placeholder") or cl.text.startswith("[REVIEW REQUIRED]")

            if is_placeholder:
                badge = "⚠️ **[REVIEW REQUIRED - ZERO VALID CLAIMS]**"
            elif is_verified:
                badge = "✅ **[VERIFIED]**"
            else:
                badge = "⚠️ **[FLAGGED]**"

            lines.append(f"### `{cl.claim_id}` {badge}")
            lines.append("")
            lines.append(substituted_text)
            lines.append("")
            if check and check.issues:
                lines.append("> **Flagged Verification Issues:**")
                for iss in check.issues:
                    lines.append(f"> - `{iss.code.value}`: {iss.message}")
                lines.append("")

        # Anchor priority matrix image and mandatory footnote to canonical SectionId.ASPECT_PRIORITY
        if req_sec_id == SectionId.ASPECT_PRIORITY and image_rel_path:
            lines.append("### Priority Matrix Visualizer")
            lines.append("")
            lines.append(f"![Aspect Priority Matrix]({image_rel_path})")
            lines.append("")
            lines.append(f"* {MANDATORY_FOOTNOTE}")
            lines.append("")

        # Append data hygiene warnings and LLM disclosure in Methodology section
        if req_sec_id == SectionId.METHODOLOGY and (report.warnings or payload.method_notes.llm_disclosure):
            lines.append("### Data Hygiene & Unsupported Claim Removal")
            lines.append("")
            if payload.method_notes.llm_disclosure:
                lines.append(f"- {payload.method_notes.llm_disclosure}")
            for w in report.warnings:
                lines.append(f"- {w}")
            lines.append("")

        lines.append("---")
        lines.append("")

    # Appendix: Claim-to-Evidence Traceability Matrix
    lines.append("## Appendix: Claim-to-Evidence Traceability Matrix")
    lines.append("")
    lines.append(
        "| Claim ID | Status | Cited KPIs | Cited Evidence IDs | Resolved Review IDs | Issues |"
    )
    lines.append(
        "| :--- | :--- | :--- | :--- | :--- | :--- |"
    )

    appendix_rows = build_appendix_rows(report, payload, verification)
    for row in appendix_rows:
        status_icon = "Verified" if row.is_verified else "**FLAGGED**"
        kpis_str = ", ".join(f"`{k}`" for k in row.kpi_refs) if row.kpi_refs else "—"
        ev_str = ", ".join(f"`{e}`" for e in row.evidence_ids) if row.evidence_ids else "—"
        rev_str = ", ".join(f"`{r}`" for r in row.review_ids) if row.review_ids else "—"
        issues_str = "; ".join(row.issues) if row.issues else "—"

        lines.append(
            f"| `{row.claim_id}` | {status_icon} | {kpis_str} | {ev_str} | {rev_str} | {issues_str} |"
        )

    lines.append("")
    return "\n".join(lines)


def generate_markdown_bundle(
    report: Report,
    kpi_store: KPIStore,
    payload: EvidencePayload,
    verification: VerificationSummary,
    structural_issues: Optional[List[GuardrailIssue]] = None,
    image_bytes: Optional[bytes] = None,
) -> bytes:
    """Generate a downloadable zip bundle containing report.md and the priority-matrix image asset."""
    if image_bytes is None:
        image_bytes = create_static_priority_chart(payload.aspects)

    md_content = generate_markdown_report(
        report=report,
        kpi_store=kpi_store,
        payload=payload,
        verification=verification,
        structural_issues=structural_issues,
        image_rel_path="assets/priority_matrix.png",
    )

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("ReviewLens_Report.md", md_content.encode("utf-8"))
        zf.writestr("assets/priority_matrix.png", image_bytes)

    return zip_buf.getvalue()
