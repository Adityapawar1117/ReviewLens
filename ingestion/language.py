"""Language detection for ingested review texts."""
from __future__ import annotations


def detect_language(text: str, seed: int = 0) -> str:
    """Detect ISO 639-1 language code using seeded detector, or 'unknown'."""
    raise NotImplementedError("Language detection will be implemented in Phase 1")
