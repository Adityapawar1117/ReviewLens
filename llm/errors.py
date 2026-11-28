"""Typed LLM exceptions, provider error classification, and call-budget tracking."""
from __future__ import annotations

import json
import logging
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Tuple

logger = logging.getLogger(__name__)


class LLMRateLimitError(Exception):
    """Raised when an LLM provider returns HTTP 429 or rate-limit/quota exhaustion."""

    def __init__(
        self,
        message: str,
        *,
        retry_after: Optional[float] = None,
        provider: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.retry_after = retry_after
        self.provider = provider


class LLMTimeoutError(Exception):
    """Raised when an LLM request times out (read/connect/deadline exceeded)."""


class LLMServerError(Exception):
    """Raised when an LLM provider returns a 5xx server error."""


class LLMAuthError(Exception):
    """Raised when authentication/authorization fails (401/403). Never retried."""


class LLMInvalidModelError(Exception):
    """Raised when the configured model is missing or invalid (400/404). Never retried."""


class LLMOutputError(Exception):
    """Raised when LLM output fails JSON or Pydantic schema parsing."""


class LLMCallBudgetExceeded(Exception):
    """Raised when the per-report LLM call budget is exhausted."""

    def __init__(
        self,
        message: str,
        *,
        calls_made: int = 0,
        max_calls: int = 0,
        partial_report: Optional[Any] = None,
        failed_stage: Optional[str] = None,
        failed_section_id: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.calls_made = calls_made
        self.max_calls = max_calls
        self.partial_report = partial_report
        self.failed_stage = failed_stage
        self.failed_section_id = failed_section_id


@dataclass
class CallBudgetTracker:
    """Tracks real LLM requests (excluding cache hits) and optional 60 s TPM window."""

    max_calls: int = 40
    calls_made: int = 0
    tpm_limit: Optional[int] = None
    max_output_tokens: int = 3500
    clock_fn: Callable[[], float] = time.monotonic
    _token_window: List[Tuple[float, int]] = field(default_factory=list)

    def consume_call(self, stage: str = "", section_id: Optional[str] = None) -> int:
        """Increment call count and raise LLMCallBudgetExceeded if budget is exceeded."""
        if self.calls_made >= self.max_calls:
            loc = f" at stage '{stage}'" + (f" (section '{section_id}')" if section_id else "")
            raise LLMCallBudgetExceeded(
                f"LLM call budget exceeded ({self.calls_made}/{self.max_calls} calls used){loc}. "
                "Increase LLM_MAX_CALLS_PER_REPORT or reduce retries.",
                calls_made=self.calls_made,
                max_calls=self.max_calls,
                failed_stage=stage or None,
                failed_section_id=section_id,
            )
        self.calls_made += 1
        return self.calls_made

    def _prune_window(self, now: float) -> None:
        cutoff = now - 60.0
        self._token_window = [(ts, toks) for ts, toks in self._token_window if ts > cutoff]

    def wait_for_tpm_headroom(
        self,
        needed_tokens: int,
        *,
        progress_cb: Optional[Callable[[str, float], None]] = None,
        progress_fraction: float = 0.8,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        """Wait until the sliding 60-second token window has headroom for `needed_tokens`."""
        if self.tpm_limit is None or self.tpm_limit <= 0:
            return
        if needed_tokens > self.tpm_limit:
            raise ValueError(
                f"Single LLM call ({needed_tokens} estimated tokens) exceeds LLM_TPM_LIMIT ({self.tpm_limit}). "
                "Reduce LLM_MAX_EVIDENCE_PER_SECTION or LLM_MAX_OUTPUT_TOKENS, or raise LLM_TPM_LIMIT."
            )

        while True:
            now = self.clock_fn()
            self._prune_window(now)
            used = sum(toks for _, toks in self._token_window)
            if used + needed_tokens <= self.tpm_limit or not self._token_window:
                return
            oldest_ts = self._token_window[0][0]
            wait_s = max(0.05, (oldest_ts + 60.0) - now)
            if progress_cb is not None:
                progress_cb(
                    f"Waiting {int(round(wait_s))} s for the per-minute token limit",
                    progress_fraction,
                )
            sleep_fn(wait_s)

    def record_token_usage(self, tokens: int) -> None:
        """Record token usage at the current timestamp in the sliding 60 s window."""
        if self.tpm_limit is not None and self.tpm_limit > 0 and tokens > 0:
            self._token_window.append((self.clock_fn(), tokens))


def estimate_prompt_tokens(inputs: Any) -> int:
    """Estimate approximate token count of a prompt payload (characters / 4)."""
    if inputs is None:
        return 0
    if isinstance(inputs, str):
        return max(1, len(inputs) // 4) if inputs else 0
    if isinstance(inputs, dict):
        total_chars = sum(len(str(k)) + len(str(v)) for k, v in inputs.items())
        return max(1, total_chars // 4) if total_chars else 0
    return max(1, len(str(inputs)) // 4)


_PROVIDER_ENV_HINTS = {
    "ollama": ("OLLAMA_BASE_URL", "OLLAMA_MODEL"),
    "groq": ("GROQ_API_KEY", "GROQ_MODEL"),
    "gemini": ("GOOGLE_API_KEY", "GEMINI_MODEL"),
}

_RETRY_AFTER_RE = re.compile(
    r"retry[-_\s]*(?:after|in)\s*[:=]?\s*(\d+(?:\.\d+)?)\s*(?:s|sec|seconds)?",
    re.IGNORECASE,
)


def _extract_status_code(exc: BaseException) -> Optional[int]:
    """Walk exception chain and extract an HTTP/API status code if present."""
    cur: Optional[BaseException] = exc
    visited: set[int] = set()
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        for attr in ("status_code", "code"):
            val = getattr(cur, attr, None)
            if isinstance(val, int) and 100 <= val < 600:
                return val
        resp = getattr(cur, "response", None)
        if resp is not None:
            val = getattr(resp, "status_code", None)
            if isinstance(val, int) and 100 <= val < 600:
                return val
        cur = cur.__cause__ or cur.__context__
    return None


_DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(ms|s|m|h)", re.IGNORECASE)


def parse_duration_seconds(raw: Any) -> Optional[float]:
    """Parse duration strings like '14.2s', '1m5s', '500ms', or '12' into seconds."""
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return max(0.0, float(raw))
    text = str(raw).strip()
    if not text:
        return None
    try:
        return max(0.0, float(text))
    except ValueError:
        pass
    matches = _DURATION_PART_RE.findall(text)
    if not matches:
        return None
    total = 0.0
    for num_str, unit in matches:
        val = float(num_str)
        u = unit.lower()
        if u == "ms":
            total += val / 1000.0
        elif u == "s":
            total += val
        elif u == "m":
            total += val * 60.0
        elif u == "h":
            total += val * 3600.0
    return max(0.0, total)


def _extract_retry_after(exc: BaseException) -> Optional[float]:
    """Extract Retry-After or x-ratelimit-reset-* seconds from response headers, attribute, or message."""
    candidates: List[float] = []
    cur: Optional[BaseException] = exc
    visited: set[int] = set()
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        ra = getattr(cur, "retry_after", None)
        if isinstance(ra, (int, float)) and ra >= 0:
            candidates.append(float(ra))
        resp = getattr(cur, "response", None)
        headers = getattr(resp, "headers", None) if resp is not None else None
        if headers is not None and hasattr(headers, "get"):
            # Case-insensitive lookup across dict or httpx.Headers
            hdr_lower = {str(k).lower(): v for k, v in headers.items()} if hasattr(headers, "items") else {}
            for hdr_name in (
                "retry-after",
                "x-ratelimit-reset-tokens",
                "x-ratelimit-reset-requests",
            ):
                parsed = parse_duration_seconds(hdr_lower.get(hdr_name) or headers.get(hdr_name))
                if parsed is not None:
                    candidates.append(parsed)
        cur = cur.__cause__ or cur.__context__

    if candidates:
        return max(candidates)

    match = _RETRY_AFTER_RE.search(str(exc))
    if match:
        try:
            return max(0.0, float(match.group(1)))
        except (TypeError, ValueError):
            pass
    return None


def _collect_chain_messages(exc: BaseException) -> str:
    """Concatenate lowercased exception class names and messages across the cause chain."""
    parts = []
    cur: Optional[BaseException] = exc
    visited: set[int] = set()
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        parts.append(f"{type(cur).__name__}: {cur}")
        cur = cur.__cause__ or cur.__context__
    return " | ".join(parts).lower()


def _is_cloud_provider(provider: Optional[str]) -> bool:
    """Return True if provider string identifies a hosted cloud provider (groq or gemini)."""
    prov = (provider or "").strip().lower()
    return any(name in prov for name in ("groq", "gemini", "google"))


def classify_exception(exc: BaseException, provider: Optional[str] = None) -> BaseException:
    """Map provider, httpx, or LangChain exceptions to typed ReviewLens LLM errors.

    Handles Ollama, Groq, and Gemini error shapes. Preserves ConnectionError so
    existing connection-failure handling remains intact.
    """
    if isinstance(
        exc,
        (
            LLMRateLimitError,
            LLMTimeoutError,
            LLMServerError,
            LLMAuthError,
            LLMInvalidModelError,
            LLMOutputError,
            LLMCallBudgetExceeded,
        ),
    ):
        return exc

    prov = (provider or "unknown").strip().lower()
    key_env, model_env = _PROVIDER_ENV_HINTS.get(prov, ("API_KEY", "LLM_MODEL"))
    status = _extract_status_code(exc)
    chain_text = _collect_chain_messages(exc)

    # 1. Authentication / Authorization (401 / 403) - never retried
    if status in (401, 403) or any(
        sig in chain_text
        for sig in (
            "invalid api key",
            "invalid_api_key",
            "api_key_invalid",
            "incorrect api key",
            "authentication",
            "unauthorized",
            "permission_denied",
            "permission denied",
            "invalid x-api-key",
        )
    ):
        return LLMAuthError(
            f"Authentication failed for provider '{prov}'. "
            f"Check {key_env} in your .env or environment."
        )

    # 2. Rate limit (429 / quota / resource exhausted) - retryable with backoff
    if status == 429 or any(
        sig in chain_text
        for sig in (
            "rate limit",
            "rate_limit",
            "ratelimit",
            "too many requests",
            "resource_exhausted",
            "quota exceeded",
        )
    ):
        retry_after = _extract_retry_after(exc)
        return LLMRateLimitError(
            f"Rate limit hit for provider '{prov}': {type(exc).__name__}",
            retry_after=retry_after,
            provider=prov,
        )

    # 3. Invalid / missing model (400 / 404 with model cues) - never retried
    model_cues = (
        "model" in chain_text
        and any(
            cue in chain_text
            for cue in (
                "not found",
                "does not exist",
                "unknown model",
                "not_found",
                "decommissioned",
                "invalid model",
                "pull",
                "not supported",
            )
        )
    )
    if status == 404 or (status == 400 and model_cues) or model_cues:
        return LLMInvalidModelError(
            f"Invalid or unavailable model for provider '{prov}'. "
            f"Check {model_env} in your .env or environment."
        )

    # 4. Server errors (5xx) - retryable
    if (status is not None and 500 <= status < 600) or any(
        sig in chain_text
        for sig in (
            "internal server error",
            "service unavailable",
            "bad gateway",
            "gateway timeout",
            "overloaded",
        )
    ):
        return LLMServerError(
            f"Provider '{prov}' returned a server error (status={status}): {type(exc).__name__}"
        )

    # 5. Timeouts (read / write / pool / connect timeout / deadline exceeded) - retryable
    try:
        import httpx

        httpx_timeout_types: tuple[type[BaseException], ...] = (httpx.TimeoutException,)
        httpx_connect_types: tuple[type[BaseException], ...] = (httpx.ConnectError,)
    except ImportError:
        httpx_timeout_types = ()
        httpx_connect_types = ()

    cur: Optional[BaseException] = exc
    visited: set[int] = set()
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        if isinstance(cur, (TimeoutError,) + httpx_timeout_types):
            return LLMTimeoutError(
                f"Request to provider '{prov}' timed out: {type(cur).__name__}"
            )
        if isinstance(cur, (ConnectionError, ConnectionRefusedError, ConnectionResetError) + httpx_connect_types):
            if _is_cloud_provider(prov):
                return LLMServerError(
                    f"Transient connection error for provider '{prov}': {type(cur).__name__}"
                )
            return ConnectionError(f"LLM endpoint unreachable: {cur}. Is Ollama running?")
        cur = cur.__cause__ or cur.__context__

    if any(
        sig in chain_text
        for sig in ("timed out", "timeout", "deadline_exceeded", "readtimeout")
    ):
        return LLMTimeoutError(f"Request to provider '{prov}' timed out: {type(exc).__name__}")

    if any(
        sig in chain_text
        for sig in ("connection refused", "connection reset", "winerror 10013", "connecterror")
    ):
        if _is_cloud_provider(prov):
            return LLMServerError(
                f"Transient connection error for provider '{prov}': {type(exc).__name__}"
            )
        return ConnectionError(f"LLM endpoint unreachable: {exc}. Is Ollama running?")

    # 6. Output / parsing errors
    try:
        from langchain_core.exceptions import OutputParserException

        parser_types: tuple[type[BaseException], ...] = (OutputParserException,)
    except ImportError:
        parser_types = ()

    if isinstance(exc, (json.JSONDecodeError,) + parser_types):
        return LLMOutputError(str(exc))

    return exc


FATAL_OR_NETWORK_ERRORS = (
    LLMAuthError,
    LLMInvalidModelError,
    LLMRateLimitError,
    LLMServerError,
    LLMTimeoutError,
    LLMCallBudgetExceeded,
    ConnectionError,
)


def invoke_with_retry(
    chain: Any,
    inputs: Any,
    *,
    stage: str,
    section_id: Optional[str] = None,
    provider: str = "unknown",
    model: str = "unknown",
    max_retries: int = 2,
    budget: Optional[CallBudgetTracker] = None,
    inter_call_delay_seconds: float = 0.0,
    progress_cb: Optional[Callable[[str, float], None]] = None,
    progress_fraction: float = 0.8,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Any:
    """Invoke an LCEL chain with network-error retries, backoff+jitter, inter-call delay, and call budget.

    Retries ONLY LLMRateLimitError, LLMServerError, and LLMTimeoutError up to `max_retries` times.
    Fail-fast errors (LLMAuthError, LLMInvalidModelError, ConnectionError) raise immediately.
    Output/schema parsing errors are re-raised for the caller's validation retry loop.
    """
    approx_tokens = estimate_prompt_tokens(inputs)

    for net_attempt in range(max_retries + 1):
        # Inter-call delay between consecutive logical LLM calls (never before first call, never on retry)
        if net_attempt == 0 and budget is not None and budget.calls_made > 0 and inter_call_delay_seconds > 0:
            if progress_cb is not None:
                progress_cb(
                    f"Waiting {inter_call_delay_seconds:g} s before the next section (rate-limit protection)",
                    progress_fraction,
                )
            sleep_fn(inter_call_delay_seconds)

        if budget is not None:
            budget.consume_call(stage=stage, section_id=section_id)
            needed_tokens = approx_tokens + budget.max_output_tokens
            budget.wait_for_tpm_headroom(
                needed_tokens,
                progress_cb=progress_cb,
                progress_fraction=progress_fraction,
                sleep_fn=sleep_fn,
            )

        t0 = time.perf_counter()
        try:
            result = chain.invoke(inputs)
            duration = time.perf_counter() - t0
            if budget is not None:
                # Extract actual total_tokens from response metadata if available, else estimate
                actual_tokens: Optional[int] = None
                usage_meta = getattr(result, "usage_metadata", None)
                if isinstance(usage_meta, dict) and isinstance(usage_meta.get("total_tokens"), int):
                    actual_tokens = usage_meta["total_tokens"]
                else:
                    resp_meta = getattr(result, "response_metadata", None)
                    if isinstance(resp_meta, dict):
                        tu = resp_meta.get("token_usage") or resp_meta.get("usage") or {}
                        if isinstance(tu, dict) and isinstance(tu.get("total_tokens"), int):
                            actual_tokens = tu["total_tokens"]
                budget.record_token_usage(
                    actual_tokens if actual_tokens is not None else (approx_tokens + budget.max_output_tokens)
                )
            logger.info(
                "LLM call completed: stage=%s section_id=%s provider=%s model=%s duration=%.2fs retries=%d approx_tokens=%d outcome=success",
                stage,
                section_id or "-",
                provider,
                model,
                duration,
                net_attempt,
                approx_tokens,
            )
            return result
        except Exception as exc:
            duration = time.perf_counter() - t0
            classified = classify_exception(exc, provider=provider)

            if isinstance(classified, (LLMAuthError, LLMInvalidModelError, ConnectionError)):
                logger.error(
                    "LLM call failed fast: stage=%s section_id=%s provider=%s model=%s duration=%.2fs retries=%d approx_tokens=%d outcome=%s",
                    stage,
                    section_id or "-",
                    provider,
                    model,
                    duration,
                    net_attempt,
                    approx_tokens,
                    type(classified).__name__,
                )
                raise classified from exc

            if isinstance(classified, (LLMRateLimitError, LLMServerError, LLMTimeoutError)):
                if net_attempt < max_retries:
                    base_delay = (2 ** net_attempt) + random.uniform(0.0, 1.0)
                    if isinstance(classified, LLMRateLimitError) and classified.retry_after is not None:
                        delay = min(max(base_delay, float(classified.retry_after)), 60.0)
                    else:
                        delay = min(base_delay, 60.0)

                    logger.warning(
                        "LLM call transient error: stage=%s section_id=%s provider=%s model=%s duration=%.2fs retries=%d approx_tokens=%d outcome=%s backoff=%.2fs",
                        stage,
                        section_id or "-",
                        provider,
                        model,
                        duration,
                        net_attempt,
                        approx_tokens,
                        type(classified).__name__,
                        delay,
                    )
                    if progress_cb is not None:
                        progress_cb(
                            f"Model is busy, retrying (attempt {net_attempt + 2}/{max_retries + 1}, waiting {int(round(delay))} s)...",
                            progress_fraction,
                        )
                    sleep_fn(delay)
                    continue

                logger.error(
                    "LLM call failed after retries: stage=%s section_id=%s provider=%s model=%s duration=%.2fs retries=%d approx_tokens=%d outcome=%s_exhausted",
                    stage,
                    section_id or "-",
                    provider,
                    model,
                    duration,
                    net_attempt,
                    approx_tokens,
                    type(classified).__name__,
                )
                raise classified from exc

            # Output / schema parsing error: let outer validation retry loop handle it
            logger.warning(
                "LLM output parsing error: stage=%s section_id=%s provider=%s model=%s duration=%.2fs retries=%d approx_tokens=%d outcome=output_parse_error",
                stage,
                section_id or "-",
                provider,
                model,
                duration,
                net_attempt,
                approx_tokens,
            )
            raise

