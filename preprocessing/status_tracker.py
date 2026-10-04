"""Status tracking, summary calculation, and preprocessing pipeline execution."""
from __future__ import annotations

import logging
import unicodedata
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from langdetect import DetectorFactory, detect_langs
from langdetect.lang_detect_exception import LangDetectException

from config.settings import AppSettings, get_settings
from core.contracts import ProcessingStatus, ReviewRecord
from preprocessing.cleaner import clean_text
from preprocessing.deduplicator import deduplicate_reviews
from preprocessing.pii import redact_pii

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Common English stopwords used to anchor Latin-script texts as English.
# A Latin-script review containing ANY of these (whole word, case-insensitive)
# is kept even when langdetect disagrees.
# ---------------------------------------------------------------------------
ENGLISH_STOPWORDS: frozenset[str] = frozenset({
    "the", "and", "is", "was", "it", "this", "very", "for",
    "not", "but", "with", "are", "my", "i", "to", "of", "in", "on", "a",
})


def count_letters(text: str) -> int:
    """Count letters and combining vowel/diacritic marks (e.g. Devanagari matras)."""
    return sum(1 for c in text if unicodedata.category(c)[0] in ("L", "M"))


def _is_latin_letter(c: str) -> bool:
    """Return True if *c* is a letter that belongs to the Latin script.

    Covers Basic Latin, Latin-1 Supplement, Latin Extended A/B, and
    Latin Extended Additional (e.g. Vietnamese).  Excludes Greek, Cyrillic,
    Devanagari, Arabic, CJK, etc.
    """
    if unicodedata.category(c)[0] != "L":
        return False
    cp = ord(c)
    return (
        0x0041 <= cp <= 0x007A  # A-Z / a-z
        or 0x00C0 <= cp <= 0x024F  # Latin-1 Supplement + Extended-A/B
        or 0x1E00 <= cp <= 0x1EFF  # Latin Extended Additional
    )


def is_mostly_non_latin(text: str) -> bool:
    """Return True when more than half of the letters in *text* are non-Latin.

    Non-Latin examples: Devanagari, Arabic, CJK, Cyrillic, Greek, etc.
    Returns False for empty text (no letters to judge).
    """
    letters = [c for c in text if unicodedata.category(c)[0] == "L"]
    if not letters:
        return False
    latin_count = sum(1 for c in letters if _is_latin_letter(c))
    return latin_count < len(letters) / 2


def _has_english_stopword(text: str) -> bool:
    """Return True if *text* contains at least one whole-word English stopword."""
    words = text.lower().split()
    return any(w in ENGLISH_STOPWORDS for w in words)


def should_skip_as_non_english(
    top_lang: str,
    top_prob: float,
    cleaned: str,
) -> bool:
    """Apply the two-tier non-English filter and return True when the row must be skipped.

    Rule 1 – Non-Latin script (Devanagari, Arabic, CJK, Cyrillic, …):
        Skip when top_lang != "en" AND top_prob >= 0.90.

    Rule 2 – Latin script (European languages, romanized text, …):
        Skip only when ALL of the following hold:
          • top_lang != "en"
          • top_prob >= 0.99
          • the text has at least 8 words
          • the text contains none of the ENGLISH_STOPWORDS (whole word, case-insensitive)

    Rule 3 – Keep unconditionally:
        • top_lang == "en" or "unknown"
        • text has no letters (empty / punctuation-only)
        • Rule 1 or Rule 2 conditions are not fully met
    """
    if top_lang in ("en", "unknown", ""):
        return False

    if not cleaned or count_letters(cleaned) == 0:
        return False  # Rule 3: no letters to judge

    if is_mostly_non_latin(cleaned):
        # Rule 1 – non-Latin script
        return top_prob >= 0.90
    else:
        # Rule 2 – Latin script: all conditions must hold
        words = cleaned.split()
        return (
            top_prob >= 0.99
            and len(words) >= 8
            and not _has_english_stopword(cleaned)
        )


def record_row_status(
    record: ReviewRecord,
    status: ProcessingStatus,
    reason: Optional[str] = None,
) -> ReviewRecord:
    """Update review record processing status and attach an explanatory reason.

    Keeps the first problem as the main status; joins all reasons with '; '.
    """
    if record.processing_status == ProcessingStatus.VALID:
        record.processing_status = status
        record.status_reason = reason
    else:
        # Already has an issue: keep first status, append reason if new
        if reason:
            if record.status_reason:
                if reason not in record.status_reason:
                    record.status_reason = f"{record.status_reason}; {reason}"
            else:
                record.status_reason = reason

    return record


def build_status_summary(
    records: List[ReviewRecord],
    pii_counts: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """Compute summary counts dictionary for subsequent DatasetSummary construction."""
    total_rows = len(records)
    accepted_rows = sum(1 for r in records if r.processing_status == ProcessingStatus.VALID)
    excluded_rows = total_rows - accepted_rows
    duplicate_rows = sum(1 for r in records if r.processing_status == ProcessingStatus.DUPLICATE)
    skipped_rows = sum(1 for r in records if r.processing_status == ProcessingStatus.SKIPPED)

    invalid_by_reason: Counter[str] = Counter()
    for r in records:
        if r.processing_status == ProcessingStatus.INVALID and r.status_reason:
            invalid_by_reason[r.status_reason] += 1

    language_counts: Counter[str] = Counter()
    for r in records:
        lang = r.language or "unknown"
        language_counts[lang] += 1

    pii_summary = dict(pii_counts or {"EMAIL": 0, "PHONE": 0, "URL": 0, "HANDLE": 0})

    return {
        "total_rows": total_rows,
        "accepted_rows": accepted_rows,
        "excluded_rows": excluded_rows,
        "duplicate_rows": duplicate_rows,
        "skipped_rows": skipped_rows,
        "invalid_by_reason": dict(invalid_by_reason),
        "language_counts": dict(language_counts),
        "pii_redactions": pii_summary,
    }


def process_records(
    records: List[ReviewRecord],
    config: Optional[AppSettings] = None,
) -> Tuple[List[ReviewRecord], Dict[str, Any]]:
    """Execute complete Phase 2 preprocessing on ReviewRecord objects:

    1. Clean review text (preserves original in review_text_original).
    2. Detect language using seeded detect_langs on cleaned text before redaction.
    3. Exclude non-English rows using the two-tier script-aware filter
       (Rule 1: non-Latin script at p>=0.90; Rule 2: Latin script at p>=0.99,
       >=8 words, no English stopwords).  Status reason: "non-English (lang, prob)".
    4. Deduplicate on the cleaned text before redaction (comparing only VALID rows).
    5. Redact PII into review_text (tracking redaction counts).
    6. Build and return status summary dictionary.
    """
    cfg = config or get_settings()
    DetectorFactory.seed = 0

    # 1. Clean text (keep original untouched in review_text_original)
    for record in records:
        original = record.review_text or ""
        if record.review_text_original is None:
            record.review_text_original = original
        record.review_text = clean_text(original)

    # 2. Detect language & 3. Exclude non-English
    for record in records:
        cleaned = record.review_text or ""
        top_lang = "unknown"
        top_prob = 0.0

        if cleaned and count_letters(cleaned) > 0:
            try:
                detected_list = detect_langs(cleaned)
                if detected_list:
                    top_lang = detected_list[0].lang
                    top_prob = detected_list[0].prob
            except LangDetectException:
                top_lang = "unknown"

        record.language = top_lang

        if cfg.exclude_non_english and record.processing_status == ProcessingStatus.VALID:
            if should_skip_as_non_english(top_lang, top_prob, cleaned):
                record.processing_status = ProcessingStatus.SKIPPED
                record.status_reason = f"non-English ({top_lang}, {top_prob:.2f})"
                logger.debug(
                    "Row %s skipped as non-English: lang=%s prob=%.2f",
                    record.review_id, top_lang, top_prob,
                )

    # 4. Deduplicate on CLEANED text before redaction (only compares VALID rows)
    records = deduplicate_reviews(records)

    # 5. Redact PII into review_text
    total_pii = {"EMAIL": 0, "PHONE": 0, "URL": 0, "HANDLE": 0}
    for record in records:
        redacted_text, counts = redact_pii(record.review_text or "")
        record.review_text = redacted_text
        for k, v in counts.items():
            total_pii[k] += v

    summary = build_status_summary(records, pii_counts=total_pii)
    return records, summary
