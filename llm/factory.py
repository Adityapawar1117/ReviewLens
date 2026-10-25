"""LLM factory for Ollama, Groq, and Gemini free tiers."""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Optional

from config.settings import get_settings

if TYPE_CHECKING:
    from langchain_core.language_models.chat_models import BaseChatModel

logger = logging.getLogger(__name__)

SUPPORTED_PROVIDERS = ("ollama", "groq", "gemini")


def get_llm(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    temperature: float = 0.0,
    timeout: int = 120,
    **kwargs: Any,
) -> Any:
    """Instantiate and return a configured LangChain chat model.

    Imports provider-specific packages lazily to keep imports fast and headless.
    Always uses temperature 0.0 for deterministic outputs.
    """
    settings = get_settings()
    prov = (provider or settings.llm_provider).strip().lower()

    if prov not in SUPPORTED_PROVIDERS:
        raise ValueError(
            f"Unsupported LLM provider: {prov!r}. Supported providers: {', '.join(SUPPORTED_PROVIDERS)}."
        )

    # Enforce temperature 0.0 per Golden Rules
    temp = 0.0

    if prov == "ollama":
        target_model = model or settings.ollama_model
        base_url = settings.ollama_base_url
        try:
            from langchain_ollama import ChatOllama
        except ImportError as exc:
            raise ImportError(
                "Package 'langchain-ollama' is required for the ollama provider. "
                "Install it with: pip install langchain-ollama"
            ) from exc

        logger.info("Initializing ChatOllama: model=%s, base_url=%s", target_model, base_url)
        return ChatOllama(
            model=target_model,
            base_url=base_url,
            temperature=temp,
            timeout=timeout,
            **kwargs,
        )

    elif prov == "groq":
        target_model = model or settings.groq_model
        api_key = settings.groq_api_key
        if not api_key:
            raise ValueError(
                "Groq API key not configured. Set GROQ_API_KEY in .env or environment."
            )
        try:
            from langchain_groq import ChatGroq
        except ImportError as exc:
            raise ImportError(
                "Package 'langchain-groq' is required for the groq provider. "
                "Install it with: pip install langchain-groq"
            ) from exc

        logger.info("Initializing ChatGroq: model=%s", target_model)
        return ChatGroq(
            model=target_model,
            api_key=api_key,
            temperature=temp,
            timeout=timeout,
            **kwargs,
        )

    elif prov == "gemini":
        target_model = model or settings.gemini_model
        api_key = settings.google_api_key
        if not api_key:
            raise ValueError(
                "Google Gemini API key not configured. Set GOOGLE_API_KEY in .env or environment."
            )
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as exc:
            raise ImportError(
                "Package 'langchain-google-genai' is required for the gemini provider. "
                "Install it with: pip install langchain-google-genai"
            ) from exc

        logger.info("Initializing ChatGoogleGenerativeAI: model=%s", target_model)
        return ChatGoogleGenerativeAI(
            model=target_model,
            google_api_key=api_key,
            temperature=temp,
            timeout=timeout,
            **kwargs,
        )
