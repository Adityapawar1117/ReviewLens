"""Evidence aggregation and payload construction."""
from aggregation.evidence_builder import (
    build_evidence_items,
    build_evidence_payload,
    format_snippet,
    payload_prompt_parts,
    slice_payload,
)

__all__ = [
    "build_evidence_items",
    "build_evidence_payload",
    "format_snippet",
    "payload_prompt_parts",
    "slice_payload",
]
