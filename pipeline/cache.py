"""LLM response disk cache for stability and reproducibility."""
from __future__ import annotations

from pathlib import Path
from typing import Optional


def compute_prompt_hash(
    provider: str,
    model: str,
    prompt_version: str,
    prompt_text: str,
) -> str:
    """Compute a deterministic hash key for caching LLM outputs."""
    raise NotImplementedError("Cache hash computation will be implemented in Phase 8")


def get_cached_llm_response(
    cache_dir: Path,
    cache_key: str,
) -> Optional[str]:
    """Retrieve a cached LLM response if present on disk."""
    raise NotImplementedError("Cache lookup will be implemented in Phase 8")


def set_cached_llm_response(
    cache_dir: Path,
    cache_key: str,
    response_text: str,
) -> None:
    """Persist an LLM response to disk."""
    raise NotImplementedError("Cache persistence will be implemented in Phase 8")
