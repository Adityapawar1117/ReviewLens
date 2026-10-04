"""Verification that no unescaped digits exist outside placeholders in claim text."""
from __future__ import annotations

from typing import List

from llm.schemas import Claim, GuardrailIssue


def check_numeric_integrity(claim: Claim) -> List[GuardrailIssue]:
    """Flag any digits appearing outside [[kpi:...]] placeholders in claim text."""
    raise NotImplementedError("Metric validator will be implemented in Phase 7")
