"""Report schema and required sections completeness validation."""
from __future__ import annotations

import logging
from typing import List, Set

from llm.schemas import REQUIRED_SECTIONS, GuardrailIssue, IssueCode, Report, SectionId

logger = logging.getLogger(__name__)


def validate_report_structure(report: Report) -> List[GuardrailIssue]:
    """Verify that all required sections are present and claims conform to structural contracts.

    Validates against the trusted architectural definition (REQUIRED_SECTIONS).
    Returns a list of GuardrailIssue objects capturing structural violations.
    """
    issues: List[GuardrailIssue] = []

    if not report or not report.sections:
        issues.append(
            GuardrailIssue(
                code=IssueCode.SECTION_MISSING,
                message="Report contains no sections or is empty",
            )
        )
        return issues

    present_ids = [sec.section_id for sec in report.sections]

    # 1. Check for missing required sections
    for req_sec in REQUIRED_SECTIONS:
        if req_sec not in present_ids:
            issues.append(
                GuardrailIssue(
                    code=IssueCode.SECTION_MISSING,
                    message=f"Required section '{req_sec.value}' is missing from report",
                )
            )

    # 2. Check for duplicate sections
    seen_sections: Set[SectionId] = set()
    for sec_id in present_ids:
        if sec_id in seen_sections:
            issues.append(
                GuardrailIssue(
                    code=IssueCode.SECTION_MISSING,
                    message=f"Duplicate section '{sec_id.value}' found in report",
                )
            )
        seen_sections.add(sec_id)

    # 3. Check section claim constraints
    all_claim_ids: Set[str] = set()
    for sec in report.sections:
        s_val = sec.section_id.value
        claims = sec.claims

        if not (1 <= len(claims) <= 8):
            issues.append(
                GuardrailIssue(
                    code=IssueCode.SECTION_MISSING,
                    message=f"Section '{s_val}' has {len(claims)} claims; expected between 1 and 8",
                )
            )

        for c in claims:
            if c.claim_id in all_claim_ids:
                issues.append(
                    GuardrailIssue(
                        code=IssueCode.SECTION_MISSING,
                        message=f"Duplicate claim_id '{c.claim_id}' found in report",
                    )
                )
            all_claim_ids.add(c.claim_id)

            if not c.claim_id.startswith(f"{s_val}-"):
                issues.append(
                    GuardrailIssue(
                        code=IssueCode.SECTION_MISSING,
                        message=f"Claim ID '{c.claim_id}' does not match section prefix '{s_val}-'",
                    )
                )

    return issues
