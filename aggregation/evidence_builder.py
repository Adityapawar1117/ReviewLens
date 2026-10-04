"""Traceable evidence collection and EvidencePayload creation."""
from __future__ import annotations

from typing import List

from core.contracts import (
    AspectStat,
    BusinessContext,
    DatasetSummary,
    EvidenceItem,
    EvidencePayload,
    KPIStore,
    MethodNotes,
    ReviewRecord,
)


def build_evidence_items(
    records: List[ReviewRecord],
    aspects: List[AspectStat],
) -> List[EvidenceItem]:
    """Generate deterministic EV#### evidence items from matched review clauses."""
    raise NotImplementedError("Evidence items builder will be implemented in Phase 5")


def build_evidence_payload(
    dataset_summary: DatasetSummary,
    kpis: KPIStore,
    aspects: List[AspectStat],
    evidence_items: List[EvidenceItem],
    business_context: BusinessContext,
    method_notes: MethodNotes,
) -> EvidencePayload:
    """Assemble compact EvidencePayload for the LLM layer."""
    raise NotImplementedError("Evidence payload builder will be implemented in Phase 5")
