"""Verification and substitution of [[kpi:KEY]] placeholders using KPIStore."""
from __future__ import annotations

import logging
import re
from typing import List, Tuple

from core.contracts import KPI_KEY_PATTERN, KPIStore
from llm.schemas import Claim, GuardrailIssue, IssueCode

logger = logging.getLogger(__name__)

# Valid placeholder regex: [[kpi:key.name]]
_PLACEHOLDER_REGEX = re.compile(r"\[\[kpi:([a-z0-9_.]+)\]\]")

# Malformed placeholder patterns:
# 1. [[kpi:...]] with invalid characters (uppercase, spaces, punctuation) or empty key
_MALFORMED_ENCLOSED_REGEX = re.compile(r"\[\[kpi:([^\]]*?)\]\]")
# 2. Single-bracketed [kpi:KEY]
_SINGLE_BRACKET_REGEX = re.compile(r"(?<!\[)\[kpi:[^\]]+\](?!\])")
# 3. Unclosed [[kpi:... (not followed by ]] before end of line or next [[)
_UNCLOSED_REGEX = re.compile(r"\[\[kpi:[^\]\n]*?(?:$|(?=\[\[))")


def extract_placeholders(text: str) -> List[str]:
    """Extract all valid placeholder keys from text matching [[kpi:KEY]]."""
    if not text:
        return []
    return _PLACEHOLDER_REGEX.findall(text)


def find_malformed_placeholders(text: str) -> List[str]:
    """Identify malformed, unclosed, or invalid placeholder attempts in text."""
    if not text:
        return []

    malformed: List[str] = []

    # Check for enclosed [[kpi:...]] whose inner key is invalid
    for match in _MALFORMED_ENCLOSED_REGEX.finditer(text):
        raw_match = match.group(0)
        inner_key = match.group(1).strip()
        if not inner_key or not KPI_KEY_PATTERN.match(inner_key):
            malformed.append(raw_match)

    # Check for single-bracket attempts: [kpi:...]
    for match in _SINGLE_BRACKET_REGEX.finditer(text):
        malformed.append(match.group(0))

    # Check for unclosed [[kpi:...
    # Filter out matches that are actually closed by ]]
    for match in _UNCLOSED_REGEX.finditer(text):
        span_str = match.group(0)
        if not span_str.endswith("]]"):
            malformed.append(span_str)

    return list(dict.fromkeys(malformed))  # Deduplicate preserving order


def check_placeholders(claim: Claim, kpi_store: KPIStore) -> List[GuardrailIssue]:
    """Verify placeholder syntax, existence in KPIStore, and consistency with kpi_refs."""
    issues: List[GuardrailIssue] = []
    cid = claim.claim_id

    # 1. Flag malformed placeholders
    malformed = find_malformed_placeholders(claim.text)
    for m in malformed:
        issues.append(
            GuardrailIssue(
                code=IssueCode.UNKNOWN_KPI,
                message=f"Malformed placeholder '{m}' in claim '{cid}'",
            )
        )

    # 2. Flag unknown placeholder keys in text
    used_keys = extract_placeholders(claim.text)
    for key in used_keys:
        if not kpi_store.has(key):
            issues.append(
                GuardrailIssue(
                    code=IssueCode.UNKNOWN_KPI,
                    message=f"Placeholder key '{key}' in claim '{cid}' does not exist in KPIStore",
                )
            )

    # 3. Consistency check: placeholders used in claim text must be declared in claim.kpi_refs
    declared_set = set(claim.kpi_refs)
    undeclared_used = [k for k in used_keys if k not in declared_set]
    if undeclared_used:
        issues.append(
            GuardrailIssue(
                code=IssueCode.UNKNOWN_KPI,
                message=f"Placeholder key(s) {sorted(undeclared_used)} used in claim '{cid}' text but not declared in kpi_refs",
            )
        )

    return issues


def substitute_placeholders(text: str, kpi_store: KPIStore) -> Tuple[str, List[GuardrailIssue]]:
    """Substitute [[kpi:KEY]] placeholders with KPIValue.display() strings.

    Flags unknown keys and malformed placeholders. Unresolved placeholders are
    preserved in place and flagged rather than silently dropped.
    """
    issues: List[GuardrailIssue] = []

    # Flag malformed placeholders
    for m in find_malformed_placeholders(text):
        issues.append(
            GuardrailIssue(
                code=IssueCode.UNKNOWN_KPI,
                message=f"Malformed placeholder '{m}' encountered during substitution",
            )
        )

    def _replace_match(match: re.Match[str]) -> str:
        key = match.group(1)
        if not kpi_store.has(key):
            issues.append(
                GuardrailIssue(
                    code=IssueCode.UNKNOWN_KPI,
                    message=f"Unresolved placeholder [[kpi:{key}]]: key not found in KPIStore",
                )
            )
            return match.group(0)  # Preserve placeholder

        kpi_val = kpi_store.get(key)
        return kpi_val.display()

    substituted = _PLACEHOLDER_REGEX.sub(_replace_match, text)
    return substituted, issues


def render_claim(claim: Claim, kpi_store: KPIStore) -> Tuple[str, List[GuardrailIssue]]:
    """Render a claim's text by substituting placeholders with verified KPI values."""
    return substitute_placeholders(claim.text, kpi_store)
