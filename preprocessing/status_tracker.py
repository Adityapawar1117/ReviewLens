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


def count_letters(text: str) -> int:
    """Count letters and combining vowel/diacritic marks (e.g. Devanagari matras)."""
    return sum(1 for c in text if unicodedata.category(c)[0] in ("L", "M"))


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
    3. Exclude non-English if EXCLUDE_NON_ENGLISH is True (top lang != 'en', prob >= 0.90, letters >= 20).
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
            letters = count_letters(cleaned)
            if top_lang != "en" and top_prob >= 0.90 and letters >= 20:
                record.processing_status = ProcessingStatus.SKIPPED
                record.status_reason = "non-English"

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
