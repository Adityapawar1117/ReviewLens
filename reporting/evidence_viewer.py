"""Interactive claim-to-evidence viewer for Streamlit (Feature F1)."""
from __future__ import annotations

from core.contracts import EvidencePayload, KPIStore
from llm.schemas import Claim


def render_claim_evidence(
    claim: Claim,
    payload: EvidencePayload,
    kpi_store: KPIStore,
) -> None:
    """Render the evidence expander displaying supporting KPIs and cited review snippets."""
    raise NotImplementedError("Evidence viewer will be implemented in Phase 9")
