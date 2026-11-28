"""Configuration settings loaded from environment or .env file."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional, Union

import dotenv
from pydantic import BaseModel, model_validator

# ---------------------------------------------------------------------------
# Branding constants — single source of truth for the product name
# ---------------------------------------------------------------------------
APP_NAME: str = "ReviewLens"
APP_TAGLINE: str = "Turn customer reviews into evidence-backed business reports."


def _strip_comment(val: Any) -> Any:
    if isinstance(val, str):
        # Strip trailing unquoted inline comments if present
        if " #" in val:
            val = val.split(" #", 1)[0]
        val = val.strip()
    return val


class AppSettings(BaseModel):
    """Typed application configuration matching .env.example keys."""

    # --- LLM ---
    llm_provider: str = "ollama"
    llm_max_retries: int = 2
    llm_timeout_seconds: int = 120
    llm_inter_call_delay_seconds: Optional[float] = None
    llm_max_calls_per_report: int = 40
    llm_max_evidence_per_section: int = 8
    llm_max_output_tokens: int = 2000
    llm_tpm_limit: Optional[int] = None
    llm_tpd_limit: Optional[int] = None

    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "llama3.1:8b"
    ollama_num_ctx: int = 8192

    groq_api_key: Optional[str] = None
    groq_model: str = "openai/gpt-oss-120b"
    groq_reasoning_effort: str = "low"

    google_api_key: Optional[str] = None
    gemini_model: str = "gemini-2.5-flash"

    # --- Sentiment ---
    sentiment_backend: str = "transformers"
    sentiment_model: str = "cardiffnlp/twitter-roberta-base-sentiment-latest"
    sentiment_batch_size: int = 32

    # --- Analysis rules ---
    min_aspect_mentions: int = 5
    min_aspect_share: float = 0.01
    priority_negative_pct_threshold: float = 25.0
    dropped_claims_review_threshold_pct: float = 30.0
    exclude_non_english: bool = True

    # --- Limits and housekeeping ---
    max_upload_mb: int = 5
    max_rows: int = 3000
    max_review_chars: int = 2000
    cache_dir: str = ".cache"
    cache_ttl_hours: int = 24
    cache_enabled: bool = True
    log_level: str = "INFO"

    @model_validator(mode="before")
    @classmethod
    def _preprocess_env_dict(cls, data: Any) -> Any:
        if isinstance(data, dict):
            cleaned = {}
            for k, v in data.items():
                norm_k = str(k).lower()
                cleaned_v = _strip_comment(v)
                if cleaned_v == "" and norm_k in (
                    "groq_api_key",
                    "google_api_key",
                    "llm_inter_call_delay_seconds",
                    "llm_tpm_limit",
                    "llm_tpd_limit",
                ):
                    cleaned_v = None
                cleaned[norm_k] = cleaned_v
            return cleaned
        return data

    def effective_inter_call_delay(self) -> float:
        """Return inter-call delay in seconds (0.0 for ollama, 2.0 for cloud if unset)."""
        if self.llm_inter_call_delay_seconds is not None:
            return max(0.0, float(self.llm_inter_call_delay_seconds))
        return 0.0 if self.llm_provider.strip().lower() == "ollama" else 2.0

    def effective_tpm_limit(self) -> Optional[int]:
        """Return per-minute token limit (always None/disabled for ollama)."""
        if self.llm_provider.strip().lower() == "ollama":
            return None
        return self.llm_tpm_limit if (self.llm_tpm_limit and self.llm_tpm_limit > 0) else None

    def effective_tpd_limit(self) -> Optional[int]:
        """Return daily token limit (always None/disabled for ollama)."""
        if self.llm_provider.strip().lower() == "ollama":
            return None
        return self.llm_tpd_limit if (self.llm_tpd_limit and self.llm_tpd_limit > 0) else None


_GLOBAL_SETTINGS: Optional[AppSettings] = None


def _read_streamlit_secrets() -> Dict[str, Any]:
    """Safely read root-level scalar keys from st.secrets when running in Streamlit."""
    import sys

    st = sys.modules.get("streamlit")
    if st is None:
        return {}
    try:
        secrets = getattr(st, "secrets", None)
        if secrets is None:
            return {}
        out: Dict[str, Any] = {}
        for k in list(secrets.keys()):
            val = secrets[k]
            if isinstance(val, (str, int, float, bool)):
                out[str(k)] = val
        return out
    except Exception:
        return {}


def load_settings(
    env_file: Optional[Union[str, Path]] = None,
    env_dict: Optional[Dict[str, Any]] = None,
) -> AppSettings:
    """Load settings from a dictionary, explicit file, or default .env / st.secrets / os.environ."""
    data: Dict[str, Any] = {}
    if env_dict is not None:
        data.update(env_dict)
    elif env_file is not None:
        file_path = Path(env_file)
        if file_path.is_file():
            loaded = dotenv.dotenv_values(file_path)
            data.update(loaded)
    else:
        default_env = Path(".env")
        if default_env.is_file():
            data.update(dotenv.dotenv_values(default_env))
        data.update(_read_streamlit_secrets())
        data.update(os.environ)

    return AppSettings(**data)


def get_settings(
    env_file: Optional[Union[str, Path]] = None,
    reload: bool = False,
) -> AppSettings:
    """Get the cached settings singleton or reload if requested."""
    global _GLOBAL_SETTINGS
    if _GLOBAL_SETTINGS is None or reload or env_file is not None:
        settings = load_settings(env_file=env_file)
        if env_file is None:
            _GLOBAL_SETTINGS = settings
        return settings
    return _GLOBAL_SETTINGS
