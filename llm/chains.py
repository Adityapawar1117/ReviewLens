"""LangChain LCEL chain compositions for outline and section generation."""
from __future__ import annotations

from typing import Any


def create_outline_chain(llm: Any) -> Any:
    """Build LCEL prompt | model | parser chain for Stage 1 outline generation."""
    raise NotImplementedError("Outline chain will be implemented in Phase 6")


def create_section_chain(llm: Any) -> Any:
    """Build LCEL prompt | model | parser chain for Stage 2 section generation."""
    raise NotImplementedError("Section chain will be implemented in Phase 6")
