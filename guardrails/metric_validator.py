"""Metric validation and numeric integrity checking for claim text and KPI references."""
from __future__ import annotations

import logging
import re
from typing import List

from core.contracts import KPIStore
from guardrails.placeholders import extract_placeholders
from llm.schemas import Claim, GuardrailIssue, IssueCode

logger = logging.getLogger(__name__)

# Pattern to mask out valid [[kpi:...]] placeholders before checking for digits
_PLACEHOLDER_MASK_REGEX = re.compile(r"\[\[kpi:[a-z0-9_.]+\]\]")
_DIGIT_REGEX = re.compile(r"\d+")


def check_numeric_integrity(claim: Claim) -> List[GuardrailIssue]:
    """Flag any literal digits appearing outside [[kpi:...]] placeholders in raw claim text.

    Deterministic limitation:
    This check verifies only the absence of raw literal digits (0-9) outside valid placeholders.
    It does not and cannot determine whether the authoring model made broader semantic or
    arithmetic errors beyond literal number insertion.
    """
    issues: List[GuardrailIssue] = []

    # Strip out valid placeholders so digits inside placeholder keys (e.g. Aura X1) are ignored
    residual_text = _PLACEHOLDER_MASK_REGEX.sub(" ", claim.text)

    # Find any remaining digits
    found_digits = _DIGIT_REGEX.findall(residual_text)
    if found_digits:
        issues.append(
            GuardrailIssue(
                code=IssueCode.NUMBER_OUTSIDE_PLACEHOLDER,
                message=(
                    f"Literal digit(s) {sorted(set(found_digits))} found outside placeholders "
                    f"in claim '{claim.claim_id}'. Numbers must only enter the report via "
                    f"[[kpi:KEY]] placeholders."
                ),
            )
        )

    return issues


def check_kpi_references(claim: Claim, kpi_store: KPIStore) -> List[GuardrailIssue]:
    """Verify that all KPI keys declared in claim.kpi_refs exist in the KPIStore."""
    issues: List[GuardrailIssue] = []
    cid = claim.claim_id

    for key in claim.kpi_refs:
        if not kpi_store.has(key):
            issues.append(
                GuardrailIssue(
                    code=IssueCode.UNKNOWN_KPI,
                    message=f"Claim '{cid}' cites unknown KPI key '{key}' in kpi_refs",
                )
            )

    return issues
