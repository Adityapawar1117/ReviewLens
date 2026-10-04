"""LLM factory for Ollama, Groq, and Gemini free tiers."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from langchain_core.language_models.chat_models import BaseChatModel


def get_llm(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    temperature: float = 0.0,
    timeout: int = 120,
    **kwargs: Any,
) -> Any:
    """Instantiate and return a configured LangChain chat model.

    Imports provider-specific packages lazily to keep imports fast and headless.
    """
    raise NotImplementedError("LLM factory will be implemented in Phase 6")
