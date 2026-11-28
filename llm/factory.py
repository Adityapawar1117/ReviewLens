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
    api_key: Optional[str] = None,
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

        logger.info(
            "Initializing ChatOllama: model=%s, base_url=%s, num_ctx=%d",
            target_model,
            base_url,
            settings.ollama_num_ctx,
        )
        return ChatOllama(
            model=target_model,
            base_url=base_url,
            temperature=temp,
            timeout=timeout,
            num_ctx=kwargs.pop("num_ctx", settings.ollama_num_ctx),
            **kwargs,
        )

    elif prov == "groq":
        target_model = model or settings.groq_model
        resolved_key = api_key if api_key is not None else settings.groq_api_key
        if not resolved_key:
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
        groq_kwargs: dict[str, Any] = {
            "model": target_model,
            "api_key": resolved_key,
            "temperature": temp,
            "timeout": timeout,
            "max_tokens": kwargs.pop("max_tokens", settings.llm_max_output_tokens),
        }
        if "gpt-oss" in target_model.lower() and settings.groq_reasoning_effort:
            groq_kwargs["reasoning_effort"] = kwargs.pop(
                "reasoning_effort", settings.groq_reasoning_effort
            )
        groq_kwargs.update(kwargs)
        return ChatGroq(**groq_kwargs)

    elif prov == "gemini":
        target_model = model or settings.gemini_model
        resolved_key = api_key if api_key is not None else settings.google_api_key
        if not resolved_key:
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
            google_api_key=resolved_key,
            temperature=temp,
            timeout=timeout,
            max_output_tokens=kwargs.pop("max_output_tokens", settings.llm_max_output_tokens),
            **kwargs,
        )


def check_llm_health(settings: Optional[AppSettings] = None) -> None:
    """Pre-flight health check to verify LLM endpoint connectivity and model availability.

    Raises ConnectionError if the endpoint is unreachable or returns a non-200 code.
    Raises ValueError if the configured model is not available in the provider's model catalog.
    """
    if settings is None:
        settings = get_settings()

    prov = settings.llm_provider.strip().lower()

    if prov == "ollama":
        import httpx

        base_url = settings.ollama_base_url.rstrip("/")
        tags_url = f"{base_url}/api/tags"

        try:
            resp = httpx.get(tags_url, timeout=5.0)
            resp.raise_for_status()
        except (httpx.ConnectError, ConnectionError, ConnectionRefusedError) as exc:
            raise ConnectionError(f"LLM endpoint unreachable at {base_url}: {exc}") from exc
        except Exception as exc:
            raise ConnectionError(f"LLM health check failed for {tags_url}: {exc}") from exc

        data = resp.json()
        models = [m.get("name", "") for m in data.get("models", [])]
        target = settings.ollama_model

        # Match exact name, with/without :latest, or prefix/suffix tag match
        found = any(
            m == target
            or m == f"{target}:latest"
            or (m.split(":")[0] == target.split(":")[0] and ":" not in target)
            for m in models
        )
        if not found:
            raise ValueError(
                f"Configured model '{target}' not found in Ollama at {base_url}. "
                f"Available models: {models}. Pull it with: ollama pull {target}"
            )
        logger.info("Ollama health check passed for model '%s' at %s", target, base_url)
