"""Language detection for ingested review texts."""
from __future__ import annotations

from typing import Dict, List

from langdetect import DetectorFactory, detect
from langdetect.lang_detect_exception import LangDetectException


def detect_language(text: str, seed: int = 0) -> str:
    """Detect ISO 639-1 language code using seeded detector, or 'unknown'.

    Returns 'unknown' for empty, whitespace, or non-alphanumeric text,
    or when detection fails.
    """
    if not text or not any(c.isalnum() for c in str(text)):
        return "unknown"

    DetectorFactory.seed = seed
    try:
        return detect(str(text))
    except LangDetectException:
        return "unknown"


def detect_languages(texts: List[str], seed: int = 0) -> List[str]:
    """Detect language codes for a list of texts, caching results for identical texts.

    Does not re-detect identical texts, saving computation time on duplicates.
    """
    DetectorFactory.seed = seed
    cache: Dict[str, str] = {}
    results: List[str] = []

    for t in texts:
        key = str(t)
        if key not in cache:
            cache[key] = detect_language(key, seed=seed)
        results.append(cache[key])

    return results
