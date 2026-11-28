"""Sentiment prediction interface supporting transformers, VADER, and test stubs.

Ratings must NEVER be used as a feature or label source (avoids circular
rating-vs-sentiment results).
"""
from __future__ import annotations

import logging
import re
from typing import Callable, List, Optional, Tuple

from core.contracts import ProcessingStatus, ReviewRecord, Sentiment

logger = logging.getLogger(__name__)


class SentimentError(Exception):
    """Raised when a sentiment backend fails to load or run.

    Attributes:
        stage: The stage that failed (e.g. ``"load"``, ``"inference"``,
               ``"backend"``, ``"label"``).
    """

    def __init__(self, stage: str, message: str) -> None:
        self.stage = stage
        super().__init__(f"[{stage}] {message}")


# ---------------------------------------------------------------------------
# Pure helper functions (tested directly, no model download needed)
# ---------------------------------------------------------------------------

_LABEL_LOOKUP = {
    "positive": Sentiment.POSITIVE,
    "neutral": Sentiment.NEUTRAL,
    "negative": Sentiment.NEGATIVE,
    "label_0": Sentiment.NEGATIVE,
    "label_1": Sentiment.NEUTRAL,
    "label_2": Sentiment.POSITIVE,
}


def _map_label(raw_label: str) -> Sentiment:
    """Map a model output label to a :class:`Sentiment` enum value.

    Accepts ``negative / neutral / positive`` in any case and
    ``LABEL_0 / LABEL_1 / LABEL_2`` (in that order: neg, neu, pos).

    Raises:
        SentimentError: If *raw_label* is not recognised.
    """
    key = raw_label.strip().lower()
    try:
        return _LABEL_LOOKUP[key]
    except KeyError:
        raise SentimentError("label", f"Unknown sentiment label: {raw_label!r}")


# Pre-compiled patterns for PII-token replacement (inference only, never stored).
_HANDLE_RE = re.compile(r"\[HANDLE\]")
_URL_RE = re.compile(r"\[URL\]")
_EMAIL_RE = re.compile(r"\[EMAIL\]")
_PHONE_RE = re.compile(r"\[PHONE\]")


def _prepare_for_transformers(text: str) -> str:
    """Replace PII-redaction tokens for transformer inference.

    The ``cardiffnlp`` model was trained on tweets where ``@user`` and
    ``http`` are natural tokens.  This mapping improves accuracy.
    The result is NEVER stored back into the review record.
    """
    text = _HANDLE_RE.sub("@user", text)
    text = _URL_RE.sub("http", text)
    text = _EMAIL_RE.sub("", text)
    text = _PHONE_RE.sub("", text)
    return text


# ---------------------------------------------------------------------------
# VADER backend
# ---------------------------------------------------------------------------

def _predict_vader(texts: List[str]) -> List[Tuple[Sentiment, float]]:
    """VADER compound >= 0.05 → positive, <= −0.05 → negative, else neutral.

    Confidence is ``abs(compound)``, capped at 1.0.
    """
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    except ImportError as exc:
        raise SentimentError("load", "vaderSentiment is not installed") from exc

    try:
        analyzer = SentimentIntensityAnalyzer()
    except Exception as exc:
        raise SentimentError("load", f"Failed to initialise VADER: {exc}") from exc

    results: List[Tuple[Sentiment, float]] = []
    for text in texts:
        try:
            scores = analyzer.polarity_scores(text)
            compound = scores["compound"]
            if compound >= 0.05:
                sentiment = Sentiment.POSITIVE
            elif compound <= -0.05:
                sentiment = Sentiment.NEGATIVE
            else:
                sentiment = Sentiment.NEUTRAL
            results.append((sentiment, min(abs(compound), 1.0)))
        except Exception as exc:
            raise SentimentError("inference", f"VADER failed: {exc}") from exc
    return results


# ---------------------------------------------------------------------------
# Transformers backend  (lazy-loaded, model cached at module level)
# ---------------------------------------------------------------------------

_hf_pipe = None  # cached pipeline object
_hf_model_name: str = ""  # name of the currently loaded model
_st_cached_loader = None


def _build_transformers_pipeline(model_name: str):
    """Load the Hugging Face text-classification pipeline on CPU."""
    try:
        import torch
        from transformers import pipeline as hf_pipeline
    except ImportError as exc:
        raise SentimentError(
            "load",
            "torch and/or transformers are not installed",
        ) from exc

    try:
        logger.info(
            "Loading sentiment model %s (first run downloads ~500 MB)",
            model_name,
        )
        return hf_pipeline(
            "text-classification",
            model=model_name,
            dtype=torch.float32,
            device="cpu",
        )
    except Exception as exc:
        raise SentimentError(
            "load",
            f"Failed to load model {model_name!r}. "
            "The first run downloads approximately 500 MB. "
            f"Error: {exc}",
        ) from exc


def _load_transformers_pipeline(model_name: str):
    """Return a cached HF text-classification pipeline, loading once per process."""
    global _hf_pipe, _hf_model_name, _st_cached_loader

    if _hf_pipe is not None and _hf_model_name == model_name:
        return _hf_pipe

    import sys

    st_mod = sys.modules.get("streamlit")
    use_st_cache = False
    if st_mod is not None:
        try:
            use_st_cache = bool(st_mod.runtime.exists())
        except Exception:
            use_st_cache = False

    if use_st_cache:
        if _st_cached_loader is None:
            _st_cached_loader = st_mod.cache_resource(show_spinner=False)(_build_transformers_pipeline)
        pipe = _st_cached_loader(model_name)
    else:
        pipe = _build_transformers_pipeline(model_name)

    _hf_pipe = pipe
    _hf_model_name = model_name
    return pipe


def _predict_transformers(
    texts: List[str],
    model_name: str,
    batch_size: int,
) -> List[Tuple[Sentiment, float]]:
    """Predict sentiment with a Hugging Face transformer model (CPU, no grad)."""
    pipe = _load_transformers_pipeline(model_name)

    # Replace PII tokens for inference only – never stored back.
    prepared = [_prepare_for_transformers(t) for t in texts]

    try:
        import torch

        with torch.no_grad():
            outputs = pipe(
                prepared,
                batch_size=batch_size,
                truncation=True,
                max_length=512,
            )
    except Exception as exc:
        raise SentimentError(
            "inference", f"Transformers inference failed: {exc}"
        ) from exc

    results: List[Tuple[Sentiment, float]] = []
    for out in outputs:
        # Some pipeline configs return a list per input; take top prediction.
        if isinstance(out, list):
            out = out[0]
        label = _map_label(out["label"])
        results.append((label, float(out["score"])))
    return results


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def predict_sentiment(
    texts: List[str],
    *,
    backend: Optional[str] = None,
    stub_fn: Optional[
        Callable[[List[str]], List[Tuple[Sentiment, float]]]
    ] = None,
    model_name: Optional[str] = None,
    batch_size: Optional[int] = None,
) -> List[Tuple[Sentiment, float]]:
    """Predict sentiment labels and confidence scores from review texts.

    Returns exactly one ``(Sentiment, confidence)`` per input text, in the
    same order.  Empty or ``None`` texts yield ``(Sentiment.UNKNOWN, 0.0)``.

    **Ratings must NEVER be used as a feature or label source.**
    """
    # Separate empty / None texts from real ones.
    valid_indices: List[int] = []
    valid_texts: List[str] = []
    for i, t in enumerate(texts):
        if t is not None and t.strip():
            valid_indices.append(i)
            valid_texts.append(t)

    results: List[Tuple[Sentiment, float]] = [
        (Sentiment.UNKNOWN, 0.0)
    ] * len(texts)

    if not valid_texts:
        return results

    # --- stub path (tests) ---
    if stub_fn is not None:
        preds = stub_fn(valid_texts)
    else:
        # --- real backend path ---
        from config.settings import get_settings

        settings = get_settings()
        if backend is None:
            backend = settings.sentiment_backend
        if model_name is None:
            model_name = settings.sentiment_model
        if batch_size is None:
            batch_size = settings.sentiment_batch_size

        backend_lower = backend.lower()
        if backend_lower == "vader":
            preds = _predict_vader(valid_texts)
        elif backend_lower == "transformers":
            preds = _predict_transformers(
                valid_texts, model_name, batch_size
            )
        else:
            raise SentimentError(
                "backend",
                f"Unknown sentiment backend: {backend!r}. "
                "Use 'vader' or 'transformers'.",
            )

    for idx, pred in zip(valid_indices, preds):
        results[idx] = pred

    logger.info(
        "Sentiment prediction complete: %d texts, %d valid",
        len(texts),
        len(valid_texts),
    )
    return results


def apply_sentiment(
    records: List[ReviewRecord],
    predict_fn: Callable[[List[str]], List[Tuple[Sentiment, float]]],
) -> List[ReviewRecord]:
    """Set ``sentiment`` and ``sentiment_confidence`` on VALID records only.

    Skipped, duplicate and invalid records stay ``Sentiment.UNKNOWN``.
    """
    valid_indices: List[int] = []
    valid_texts: List[str] = []

    for i, rec in enumerate(records):
        if rec.processing_status == ProcessingStatus.VALID:
            valid_indices.append(i)
            valid_texts.append(rec.review_text or "")

    if valid_texts:
        predictions = predict_fn(valid_texts)
        for idx, (sentiment, confidence) in zip(valid_indices, predictions):
            records[idx].sentiment = sentiment
            records[idx].sentiment_confidence = confidence

    return records
