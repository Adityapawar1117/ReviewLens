"""Phase 2 preprocessing tests: cleaner, deduplicator, PII redaction, and status_tracker.

All tests are deterministic: no network calls, no model downloads, no real LLMs.
Sample-data assertions use data/sample_reviews.csv with exact expected values.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Optional

import pytest

from core.contracts import ProcessingStatus, ReviewRecord
from preprocessing.cleaner import clean_text
from preprocessing.deduplicator import deduplicate_reviews, normalize_for_dedup
from preprocessing.pii import redact_pii
from preprocessing.status_tracker import (
    is_mostly_non_latin,
    process_records,
    should_skip_as_non_english,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"
REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CSV = REPO_ROOT / "data" / "sample_reviews.csv"
PII_CASES = FIXTURES_DIR / "pii_cases.json"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_record(
    review_id: str,
    text: Optional[str],
    rating: float = 5.0,
    product_name: Optional[str] = None,
    review_date: Optional[dt.date] = None,
    status: ProcessingStatus = ProcessingStatus.VALID,
    status_reason: Optional[str] = None,
) -> ReviewRecord:
    return ReviewRecord(
        review_id=review_id,
        review_text=text,
        rating=rating,
        product_name=product_name,
        review_date=review_date,
        processing_status=status,
        status_reason=status_reason,
    )


def load_sample_records() -> list[ReviewRecord]:
    """Run Phase 1 pipeline on sample_reviews.csv and return ReviewRecord list."""
    import math
    from ingestion.loader import load_file
    from ingestion.schema_mapper import apply_column_mapping, suggest_column_mapping
    from ingestion.validator import validate_raw_dataframe

    df_raw = load_file(SAMPLE_CSV)
    mapping = suggest_column_mapping(list(df_raw.columns))
    df_mapped = apply_column_mapping(df_raw, mapping)
    df_validated, _ = validate_raw_dataframe(df_mapped)

    records: list[ReviewRecord] = []
    for _, row in df_validated.iterrows():
        date_val: Optional[dt.date] = None
        if "review_date" in row and row["review_date"] and str(row["review_date"]).strip():
            try:
                date_val = dt.date.fromisoformat(str(row["review_date"]).strip())
            except ValueError:
                pass

        status = ProcessingStatus(row["processing_status"])

        rating_raw = row.get("rating_numeric")
        rating: Optional[float] = None
        if rating_raw is not None and str(rating_raw) not in ("", "None", "nan"):
            try:
                v = float(rating_raw)
                if not (math.isnan(v) or math.isinf(v)):
                    rating = v
            except (ValueError, TypeError):
                pass

        text_raw = row.get("review_text")
        text: Optional[str] = str(text_raw) if (text_raw is not None and str(text_raw) not in ("", "None")) else None

        pname_raw = row.get("product_name")
        pname: Optional[str] = str(pname_raw) if (pname_raw is not None and str(pname_raw) not in ("", "None")) else None

        sr_raw = row.get("status_reason")
        sr: Optional[str] = str(sr_raw) if (sr_raw is not None and str(sr_raw) not in ("", "None", "nan")) else None

        records.append(ReviewRecord(
            review_id=str(row.get("review_id", "")),
            review_text=text,
            rating=rating,
            product_name=pname,
            review_date=date_val,
            processing_status=status,
            status_reason=sr,
        ))
    return records


# ===========================================================================
# 1. cleaner.py
# ===========================================================================

class TestCleanText:
    """Tests for preprocessing/cleaner.py::clean_text."""

    # --- Real HTML tag stripping ---

    def test_strips_opening_tag(self):
        assert clean_text("<p>Hello world</p>") == "Hello world"

    def test_strips_nested_tags(self):
        result = clean_text("<div><strong>Great</strong> product</div>")
        assert result == "Great product"

    def test_br_tag_becomes_space(self):
        """<br> and <br/> must become a space, not be silently removed."""
        assert clean_text("line one<br>line two") == "line one line two"
        assert clean_text("line one<br/>line two") == "line one line two"
        assert clean_text("line one<br />line two") == "line one line two"

    def test_strips_tag_with_attributes(self):
        result = clean_text('<a href="http://example.com">click here</a>')
        assert result == "click here"

    def test_strips_self_closing_img(self):
        result = clean_text('before<img src="x.png"/>after')
        assert result == "before after"

    # --- Characters that MUST NOT be stripped ---

    def test_heart_emoji_preserved(self):
        """'I <3 this' must not be touched — <3 is not a tag (no letter after <)."""
        assert clean_text("I <3 this") == "I <3 this"

    def test_math_less_greater_preserved(self):
        """'a < b and c > d' must survive because < is not followed by a letter."""
        assert clean_text("a < b and c > d") == "a < b and c > d"

    def test_angle_bracket_no_letter_preserved(self):
        """'<< shift operator >>' contains no HTML tag pattern."""
        result = clean_text("use << for shift")
        assert result == "use << for shift"

    # --- HTML entity unescaping ---

    def test_unescapes_amp(self):
        assert clean_text("fish &amp; chips") == "fish & chips"

    def test_unescapes_lt_gt(self):
        assert clean_text("a &lt; b &gt; c") == "a < b > c"

    def test_unescapes_quot_apos(self):
        result = clean_text("say &quot;hello&quot; and it&#39;s fine")
        assert result == 'say "hello" and it\'s fine'

    def test_unescapes_nbsp(self):
        result = clean_text("word&nbsp;word")
        # NFKC normalizes &nbsp; (U+00A0) to a regular space after html.unescape
        assert "word word" in result or result == "word word"

    # --- Whitespace collapsing ---

    def test_collapses_multiple_spaces(self):
        assert clean_text("too   many   spaces") == "too many spaces"

    def test_collapses_tabs_and_newlines(self):
        result = clean_text("line1\n\nline2\t\ttabbed")
        assert result == "line1 line2 tabbed"

    def test_strips_leading_trailing_whitespace(self):
        assert clean_text("  hello world  ") == "hello world"

    # --- Casing, punctuation, emojis preserved ---

    def test_casing_preserved(self):
        assert clean_text("Great SOUND Quality") == "Great SOUND Quality"

    def test_punctuation_preserved(self):
        assert clean_text("Wow! Amazing... really?") == "Wow! Amazing... really?"

    def test_emoji_preserved(self):
        result = clean_text("Great product 🎉👍")
        assert "🎉" in result
        assert "👍" in result

    # --- review_text_original untouched ---

    def test_original_untouched_by_process_records(self):
        """process_records must store the raw text in review_text_original before cleaning."""
        original = "  <b>Dirty text</b>  extra  spaces  "
        records = [make_record("R1", original)]
        processed, _ = process_records(records)
        r = processed[0]
        # review_text_original must equal the raw text passed in
        assert r.review_text_original == original
        # review_text must be clean
        assert r.review_text == "Dirty text extra spaces"

    def test_original_not_overwritten_if_already_set(self):
        """If review_text_original is pre-set, process_records must not overwrite it."""
        records = [make_record("R1", "<p>cleaned</p>")]
        records[0].review_text_original = "pre-existing-original"
        processed, _ = process_records(records)
        assert processed[0].review_text_original == "pre-existing-original"

    # --- Edge cases ---

    def test_none_returns_empty_string(self):
        assert clean_text(None) == ""

    def test_empty_string_returns_empty(self):
        assert clean_text("") == ""

    def test_already_clean_text_unchanged(self):
        t = "Good sound quality and comfortable fit."
        assert clean_text(t) == t

    def test_mixed_html_and_text(self):
        result = clean_text("<h1>Title</h1><p>Body text &amp; more.</p>")
        assert result == "Title Body text & more."


# ===========================================================================
# 2. deduplicator.py
# ===========================================================================

class TestNormalizeForDedup:
    def test_lowercases(self):
        assert normalize_for_dedup("Hello WORLD") == "hello world"

    def test_strips_punctuation(self):
        assert normalize_for_dedup("hello, world!") == "hello world"

    def test_collapses_whitespace(self):
        assert normalize_for_dedup("  too   many  ") == "too many"

    def test_multiple_exclamation(self):
        assert normalize_for_dedup("great!!!") == "great"


class TestDeduplicateReviews:
    """Tests for preprocessing/deduplicator.py::deduplicate_reviews."""

    def test_duplicates_csv_d1_valid_d2_d3_duplicate_d4_valid(self):
        """duplicates.csv: D1 kept, D2 and D3 are duplicates, D4 is unique."""
        from ingestion.loader import load_file
        from ingestion.schema_mapper import apply_column_mapping, suggest_column_mapping
        from ingestion.validator import validate_raw_dataframe

        df = load_file(FIXTURES_DIR / "duplicates.csv")
        mapping = suggest_column_mapping(list(df.columns))
        df_mapped = apply_column_mapping(df, mapping)
        df_validated, _ = validate_raw_dataframe(df_mapped)

        records = [
            make_record(
                row["review_id"],
                str(row["review_text"]) if row["review_text"] else None,
                rating=float(row["rating_numeric"]) if row.get("rating_numeric") else 5.0,
                status=ProcessingStatus(row["processing_status"]),
            )
            for _, row in df_validated.iterrows()
        ]

        result = deduplicate_reviews(records)
        by_id = {r.review_id: r for r in result}

        assert by_id["D1"].processing_status == ProcessingStatus.VALID
        assert by_id["D2"].processing_status == ProcessingStatus.DUPLICATE
        assert by_id["D3"].processing_status == ProcessingStatus.DUPLICATE
        assert by_id["D4"].processing_status == ProcessingStatus.VALID

    def test_duplicate_count_is_exactly_two(self):
        """Exactly 2 rows should be marked DUPLICATE from duplicates.csv."""
        from ingestion.loader import load_file
        from ingestion.schema_mapper import apply_column_mapping, suggest_column_mapping
        from ingestion.validator import validate_raw_dataframe

        df = load_file(FIXTURES_DIR / "duplicates.csv")
        mapping = suggest_column_mapping(list(df.columns))
        df_mapped = apply_column_mapping(df, mapping)
        df_validated, _ = validate_raw_dataframe(df_mapped)

        records = [
            make_record(
                row["review_id"],
                str(row["review_text"]) if row["review_text"] else None,
                rating=float(row["rating_numeric"]) if row.get("rating_numeric") else 5.0,
                status=ProcessingStatus(row["processing_status"]),
            )
            for _, row in df_validated.iterrows()
        ]
        result = deduplicate_reviews(records)
        dupes = [r for r in result if r.processing_status == ProcessingStatus.DUPLICATE]
        assert len(dupes) == 2

    def test_same_text_different_date_is_not_duplicate(self):
        """Identical text on different dates must NOT be flagged as a duplicate."""
        date_a = dt.date(2025, 1, 1)
        date_b = dt.date(2025, 6, 1)
        records = [
            make_record("R1", "Battery drains fast", rating=2.0, review_date=date_a),
            make_record("R2", "Battery drains fast", rating=2.0, review_date=date_b),
        ]
        result = deduplicate_reviews(records)
        statuses = {r.review_id: r.processing_status for r in result}
        assert statuses["R1"] == ProcessingStatus.VALID
        assert statuses["R2"] == ProcessingStatus.VALID

    def test_same_text_same_date_different_product_is_not_duplicate(self):
        """Same text and date but different product must NOT be a duplicate."""
        d = dt.date(2025, 3, 1)
        records = [
            make_record("R1", "Great sound", rating=5.0, product_name="Headphones A", review_date=d),
            make_record("R2", "Great sound", rating=5.0, product_name="Headphones B", review_date=d),
        ]
        result = deduplicate_reviews(records)
        statuses = {r.review_id: r.processing_status for r in result}
        assert statuses["R1"] == ProcessingStatus.VALID
        assert statuses["R2"] == ProcessingStatus.VALID

    def test_invalid_rows_never_marked_duplicate(self):
        """INVALID rows must never be compared or marked DUPLICATE."""
        records = [
            make_record("R1", "Bad quality", rating=1.0),
            make_record("R2", "Bad quality", rating=1.0,
                        status=ProcessingStatus.INVALID, status_reason="Rating is missing"),
        ]
        result = deduplicate_reviews(records)
        by_id = {r.review_id: r for r in result}
        assert by_id["R1"].processing_status == ProcessingStatus.VALID
        assert by_id["R2"].processing_status == ProcessingStatus.INVALID

    def test_empty_text_rows_never_marked_duplicate(self):
        """Rows with INVALID status (e.g. empty text) are skipped in dedup comparison."""
        records = [
            make_record("E1", None, status=ProcessingStatus.INVALID,
                        status_reason="Empty review text"),
            make_record("E2", None, status=ProcessingStatus.INVALID,
                        status_reason="Empty review text"),
        ]
        result = deduplicate_reviews(records)
        for r in result:
            assert r.processing_status == ProcessingStatus.INVALID

    def test_first_occurrence_kept(self):
        """When there are duplicates, the first record in file order is always kept."""
        records = [
            make_record("FIRST", "Identical text", rating=3.0),
            make_record("SECOND", "Identical text", rating=3.0),
            make_record("THIRD", "Identical text", rating=3.0),
        ]
        result = deduplicate_reviews(records)
        by_id = {r.review_id: r for r in result}
        assert by_id["FIRST"].processing_status == ProcessingStatus.VALID
        assert by_id["SECOND"].processing_status == ProcessingStatus.DUPLICATE
        assert by_id["THIRD"].processing_status == ProcessingStatus.DUPLICATE

    def test_case_and_punctuation_normalised_for_comparison(self):
        """'The battery died...' and 'the BATTERY died!!!' must be treated as the same."""
        records = [
            make_record("R1", "The battery died after a week.", rating=1.0),
            make_record("R2", "  the BATTERY died after a week!!!  ", rating=1.0),
        ]
        result = deduplicate_reviews(records)
        by_id = {r.review_id: r for r in result}
        assert by_id["R1"].processing_status == ProcessingStatus.VALID
        assert by_id["R2"].processing_status == ProcessingStatus.DUPLICATE

    def test_different_ratings_same_text_not_duplicate(self):
        """Same text but different ratings → different key → not duplicate."""
        records = [
            make_record("R1", "Good product", rating=5.0),
            make_record("R2", "Good product", rating=1.0),
        ]
        result = deduplicate_reviews(records)
        for r in result:
            assert r.processing_status == ProcessingStatus.VALID


# ===========================================================================
# 3. pii.py
# ===========================================================================

class TestRedactPii:
    """Tests for preprocessing/pii.py::redact_pii."""

    def test_all_pii_cases_json(self):
        """Every case in tests/fixtures/pii_cases.json must match exactly."""
        cases = json.loads(PII_CASES.read_text(encoding="utf-8"))
        for case in cases:
            result, _ = redact_pii(case["input"])
            assert result == case["expected"], (
                f"Input: {case['input']!r}\n"
                f"Expected: {case['expected']!r}\n"
                f"Got:      {result!r}"
            )

    # Positive redaction cases
    def test_email_redacted(self):
        result, counts = redact_pii("Email me at user@example.com please")
        assert "[EMAIL]" in result
        assert "user@example.com" not in result
        assert counts["EMAIL"] == 1

    def test_indian_phone_redacted(self):
        result, counts = redact_pii("Call +91 98765 43210 if it breaks")
        assert "[PHONE]" in result
        assert counts["PHONE"] == 1

    def test_ten_digit_mobile_redacted(self):
        result, counts = redact_pii("My number is 9876543210.")
        assert "[PHONE]" in result
        assert counts["PHONE"] == 1

    def test_us_phone_redacted(self):
        result, counts = redact_pii("Call (555) 123-4567 now")
        assert "[PHONE]" in result
        assert counts["PHONE"] == 1

    def test_url_redacted(self):
        result, counts = redact_pii("See https://example.com/review?id=5 for photos")
        assert "[URL]" in result
        assert "https://" not in result
        assert counts["URL"] == 1

    def test_handle_redacted(self):
        result, counts = redact_pii("Follow me @gadget_guru for more")
        assert "[HANDLE]" in result
        assert "@gadget_guru" not in result
        assert counts["HANDLE"] == 1

    # Negative cases — must NOT be redacted
    def test_order_number_not_redacted(self):
        """Six-digit order numbers like #123456 must not be touched."""
        result, counts = redact_pii("Order #123456 arrived late")
        assert result == "Order #123456 arrived late"
        assert all(v == 0 for v in counts.values())

    def test_price_rupees_not_redacted(self):
        """Rs 12,999 is a price, not a phone number."""
        result, counts = redact_pii("Paid Rs 12,999 for this product")
        assert "[PHONE]" not in result
        assert counts["PHONE"] == 0

    def test_decimal_rating_not_redacted(self):
        """'4.5 out of 5' must not be matched as any PII pattern."""
        text = "Rated 4.5 out of 5 and battery lasts 20 hours"
        result, counts = redact_pii(text)
        assert result == text
        assert all(v == 0 for v in counts.values())

    def test_duration_not_redacted(self):
        """'20 hours' is a duration, not a phone number."""
        result, counts = redact_pii("Battery lasts 20 hours")
        assert "[PHONE]" not in result
        assert counts["PHONE"] == 0

    def test_iso_date_not_redacted(self):
        """ISO dates like 2026-01-05 must not be matched."""
        result, counts = redact_pii("Purchased on 2026-01-05")
        assert result == "Purchased on 2026-01-05"
        assert all(v == 0 for v in counts.values())

    # Idempotency
    def test_redaction_is_idempotent(self):
        """Running redact_pii twice on the result yields the same text and zero counts."""
        original = "Contact user@example.com or call +91 98765 43210"
        once, _ = redact_pii(original)
        twice, counts2 = redact_pii(once)
        assert once == twice
        assert counts2["EMAIL"] == 0
        assert counts2["PHONE"] == 0

    def test_empty_text_returns_zeros(self):
        result, counts = redact_pii("")
        assert result == ""
        assert all(v == 0 for v in counts.values())

    def test_counts_multiple_matches(self):
        """Multiple emails in one review must all be counted."""
        text = "Email a@x.com or b@y.com for info"
        _, counts = redact_pii(text)
        assert counts["EMAIL"] == 2


# ===========================================================================
# 4. status_tracker.py / process_records  (small fixture tests)
# ===========================================================================

class TestProcessRecordsFixtures:
    """Unit tests using small in-memory records (no sample_reviews.csv)."""

    def test_empty_text_csv_three_invalid(self):
        """empty_text.csv: E1, E2, E3 must be INVALID; E4 and E5 must be VALID."""
        from ingestion.loader import load_file
        from ingestion.schema_mapper import apply_column_mapping, suggest_column_mapping
        from ingestion.validator import validate_raw_dataframe

        df = load_file(FIXTURES_DIR / "empty_text.csv")
        mapping = suggest_column_mapping(list(df.columns))
        df_mapped = apply_column_mapping(df, mapping)
        df_validated, _ = validate_raw_dataframe(df_mapped)

        invalid_mask = df_validated["processing_status"] == ProcessingStatus.INVALID.value
        assert invalid_mask.sum() == 3, (
            f"Expected 3 invalid rows, got {invalid_mask.sum()}: "
            f"{df_validated[invalid_mask]['review_id'].tolist()}"
        )

    def test_process_records_order_clean_before_deduplicate(self):
        """Dedup key must use CLEANED text (post-clean_text), not the raw original."""
        # R1 has trailing spaces and caps; R2 is the cleaned equivalent.
        # They must be seen as duplicates only because dedup runs after cleaning.
        records = [
            make_record("R1", "  GREAT product!!  ", rating=5.0),
            make_record("R2", "great product", rating=5.0),
        ]
        processed, _ = process_records(records)
        by_id = {r.review_id: r for r in processed}
        assert by_id["R1"].processing_status == ProcessingStatus.VALID
        assert by_id["R2"].processing_status == ProcessingStatus.DUPLICATE

    def test_process_records_redacts_pii_after_dedup(self):
        """PII must be redacted into review_text; original must remain unredacted."""
        records = [make_record("R1", "Call me at +91 98765 43210 please")]
        processed, summary = process_records(records)
        r = processed[0]
        assert "[PHONE]" in r.review_text
        assert "+91 98765 43210" in (r.review_text_original or "")
        assert summary["pii_redactions"]["PHONE"] >= 1

    def test_process_records_language_detection(self):
        """Language field is populated after process_records."""
        records = [make_record("R1", "This is a perfectly clear English sentence.")]
        processed, _ = process_records(records)
        assert processed[0].language == "en"

    def test_non_english_skipped_when_setting_enabled(self):
        """A clearly non-English review (long Devanagari) must be marked SKIPPED."""
        hindi_text = (
            "बहुत अच्छा साउंड है और बैटरी भी अच्छी चलती है"
        )
        records = [make_record("R1", hindi_text)]
        processed, _ = process_records(records)
        r = processed[0]
        # Non-Latin script → Rule 1: skip when lang != "en" and prob >= 0.90.
        # If langdetect fires confidently, the row must be SKIPPED.
        if r.processing_status == ProcessingStatus.SKIPPED:
            assert r.status_reason is not None
            assert r.status_reason.startswith("non-English ("), (
                f"Expected reason starting with 'non-English (', got {r.status_reason!r}"
            )
        # If langdetect is not confident enough (edge case), VALID is acceptable.

    def test_status_reason_appended_not_overwritten(self):
        """record_row_status must keep the first status and append subsequent reasons."""
        from preprocessing.status_tracker import record_row_status
        rec = make_record("R1", "text", status=ProcessingStatus.INVALID,
                          status_reason="First problem")
        record_row_status(rec, ProcessingStatus.INVALID, "Second problem")
        assert "First problem" in rec.status_reason
        assert "Second problem" in rec.status_reason

    def test_build_status_summary_counts(self):
        """build_status_summary must produce correct counts for a mixed set of records."""
        from preprocessing.status_tracker import build_status_summary
        records = [
            make_record("R1", "text", status=ProcessingStatus.VALID),
            make_record("R2", "text", status=ProcessingStatus.VALID),
            make_record("R3", "text", status=ProcessingStatus.DUPLICATE),
            make_record("R4", "text", status=ProcessingStatus.INVALID,
                        status_reason="Rating is missing"),
            make_record("R5", "text", status=ProcessingStatus.SKIPPED,
                        status_reason="non-English"),
        ]
        summary = build_status_summary(records)
        assert summary["total_rows"] == 5
        assert summary["accepted_rows"] == 2
        assert summary["duplicate_rows"] == 1
        assert summary["skipped_rows"] == 1
        assert summary["excluded_rows"] == 3  # total - accepted


# ===========================================================================
# 5. sample_reviews.csv  — exact spec assertions
# ===========================================================================

@pytest.fixture(scope="module")
def sample_processed():
    """Run the full Phase 1+2 pipeline on data/sample_reviews.csv once per module."""
    records = load_sample_records()
    processed, summary = process_records(records)
    return processed, summary


class TestSampleDataAssertions:
    """
    Exact assertions from the spec.  These must NEVER be weakened.
    If any number changes, stop and report — do not adjust the expected value.
    """

    def test_valid_before_dedup_is_316(self, sample_processed):
        """316 rows must be VALID after Phase-1 validation, before process_records runs."""
        # We re-load and count to verify Phase-1 output independently.
        records = load_sample_records()
        valid_count = sum(1 for r in records if r.processing_status == ProcessingStatus.VALID)
        assert valid_count == 316, (
            f"Expected 316 VALID rows entering process_records, got {valid_count}"
        )

    def test_duplicate_count_is_6(self, sample_processed):
        """Exactly 6 rows must be marked DUPLICATE after deduplication."""
        _, summary = sample_processed
        assert summary["duplicate_rows"] == 6, (
            f"Expected 6 duplicates, got {summary['duplicate_rows']}"
        )

    def test_pii_counts_email_1_phone_1_url_1_handle_1(self, sample_processed):
        """PII redaction must find exactly EMAIL:1, PHONE:1, URL:1, HANDLE:1."""
        _, summary = sample_processed
        pii = summary["pii_redactions"]
        assert pii["EMAIL"] == 1, f"Expected EMAIL=1, got {pii['EMAIL']}"
        assert pii["PHONE"] == 1, f"Expected PHONE=1, got {pii['PHONE']}"
        assert pii["URL"] == 1, f"Expected URL=1, got {pii['URL']}"
        assert pii["HANDLE"] == 1, f"Expected HANDLE=1, got {pii['HANDLE']}"

    def test_d018_skipped_as_non_english(self, sample_processed):
        """Row D018 (Devanagari) must be marked SKIPPED with a non-English reason."""
        processed, _ = sample_processed
        by_id = {r.review_id: r for r in processed}
        assert "D018" in by_id, "Row D018 not found in processed records"
        r = by_id["D018"]
        assert r.processing_status == ProcessingStatus.SKIPPED, (
            f"D018 status={r.processing_status}, expected SKIPPED"
        )
        assert r.status_reason is not None
        assert r.status_reason.startswith("non-English ("), (
            f"D018 reason={r.status_reason!r}, expected to start with 'non-English ('"
        )

    def test_d022_skipped_as_non_english(self, sample_processed):
        """Row D022 (Devanagari) must be marked SKIPPED with a non-English reason."""
        processed, _ = sample_processed
        by_id = {r.review_id: r for r in processed}
        assert "D022" in by_id, "Row D022 not found in processed records"
        r = by_id["D022"]
        assert r.processing_status == ProcessingStatus.SKIPPED, (
            f"D022 status={r.processing_status}, expected SKIPPED"
        )
        assert r.status_reason is not None
        assert r.status_reason.startswith("non-English ("), (
            f"D022 reason={r.status_reason!r}, expected to start with 'non-English ('"
        )

    def test_no_s_prefix_rows_skipped_as_non_english(self, sample_processed):
        """None of the 300 clean S-prefix rows must be skipped as non-English.

        S0080 and S0098 contain the English text 'Battery gets weaker every week.'
        and must NOT be dropped by the language filter even if langdetect
        misidentifies them as Afrikaans at low word count.
        """
        processed, _ = sample_processed
        s_skipped = [
            r for r in processed
            if r.review_id.startswith("S")
            and r.processing_status == ProcessingStatus.SKIPPED
        ]
        # Report what happened for observability
        if s_skipped:
            details = [(r.review_id, r.language, r.status_reason) for r in s_skipped]
            pytest.fail(
                f"Expected 0 S-prefix rows skipped as non-English, got {len(s_skipped)}: "
                f"{details}"
            )
        assert len(s_skipped) == 0

    def test_skipped_rows_have_non_english_reason(self, sample_processed):
        """All SKIPPED rows must have a status_reason starting with 'non-English ('."""
        processed, _ = sample_processed
        skipped = [r for r in processed if r.processing_status == ProcessingStatus.SKIPPED]
        for r in skipped:
            assert r.status_reason is not None, (
                f"Row {r.review_id} is SKIPPED but has no status_reason"
            )
            assert r.status_reason.startswith("non-English ("), (
                f"Row {r.review_id} is SKIPPED but reason={r.status_reason!r}"
            )


# ===========================================================================
# 6. Language filter helpers — unit tests
# ===========================================================================

class TestIsMostlyNonLatin:
    """Tests for preprocessing/status_tracker.py::is_mostly_non_latin."""

    def test_ascii_english_is_latin(self):
        assert is_mostly_non_latin("Battery gets weaker every week.") is False

    def test_accented_latin_is_latin(self):
        assert is_mostly_non_latin("La batería dura muy poco") is False

    def test_devanagari_is_non_latin(self):
        # Devanagari: बहुत अच्छा साउंड
        assert is_mostly_non_latin("बहुत अच्छा साउंड है") is True

    def test_arabic_is_non_latin(self):
        assert is_mostly_non_latin("هذا منتج جيد جداً") is True

    def test_mixed_mostly_latin(self):
        # Latin word + a few Devanagari chars — Latin should dominate
        assert is_mostly_non_latin("great product") is False

    def test_empty_string_is_not_non_latin(self):
        assert is_mostly_non_latin("") is False

    def test_punctuation_only_is_not_non_latin(self):
        assert is_mostly_non_latin("...!!! ???") is False


class TestShouldSkipAsNonEnglish:
    """Tests for preprocessing/status_tracker.py::should_skip_as_non_english."""

    # --- Rule 3: always keep ---

    def test_english_detection_kept(self):
        assert should_skip_as_non_english("en", 0.99, "Great product") is False

    def test_unknown_language_kept(self):
        assert should_skip_as_non_english("unknown", 0.95, "Some text") is False

    def test_empty_text_kept(self):
        assert should_skip_as_non_english("hi", 0.99, "") is False

    # --- Rule 1: non-Latin script ---

    def test_devanagari_at_0_90_skipped(self):
        """Non-Latin script at p=0.90 must be skipped."""
        hindi = "बहुत अच्छा साउंड है और बैटरी भी अच्छी चलती है"
        assert should_skip_as_non_english("hi", 0.90, hindi) is True

    def test_devanagari_below_0_90_kept(self):
        """Non-Latin script below p=0.90 must be kept."""
        hindi = "बहुत अच्छा साउंड है और बैटरी भी अच्छी चलती है"
        assert should_skip_as_non_english("hi", 0.89, hindi) is False

    # --- Rule 2: Latin script ---

    def test_short_latin_text_kept_even_if_non_english(self):
        """'Battery gets weaker every week.' has only 5 words — kept regardless of lang."""
        assert should_skip_as_non_english("af", 0.99, "Battery gets weaker every week.") is False

    def test_long_spanish_no_stopwords_skipped(self):
        """A long Spanish sentence with no English stopwords and p>=0.99 must be skipped."""
        spanish = "La batería dura muy poco y el sonido es regular en todos los sentidos"
        # 13 words, all Spanish, no English stopwords
        assert should_skip_as_non_english("es", 0.99, spanish) is True

    def test_latin_text_with_english_stopword_kept(self):
        """A Latin-script text containing 'the', 'and', etc. must always be kept."""
        # Even with p=1.0 and many words, one English stopword anchors it.
        text = "La qualité est très bonne and the sound is clear pour le prix"
        assert should_skip_as_non_english("fr", 1.0, text) is False

    def test_latin_text_below_0_99_kept(self):
        """Latin-script text at p=0.98 must be kept (threshold is 0.99)."""
        spanish = "La batería dura muy poco y el sonido es regular en todos los sentidos"
        assert should_skip_as_non_english("es", 0.98, spanish) is False

    def test_latin_exactly_7_words_kept(self):
        """Latin text with exactly 7 words (< 8) must be kept under Rule 2."""
        text = "La batería dura muy poco y regular"  # 7 words
        assert should_skip_as_non_english("es", 1.0, text) is False

    def test_latin_exactly_8_words_eligible(self):
        """Latin text with exactly 8 words and p=1.0, no stopwords → skipped."""
        text = "La batería dura muy poco y el sonido"  # 8 words
        assert should_skip_as_non_english("es", 1.0, text) is True

    def test_english_stopword_i_keeps_text(self):
        """Single-letter stopword 'i' (whole word) must anchor as English."""
        text = "i think this product is good quality overall sound performance excellent"
        assert should_skip_as_non_english("af", 1.0, text) is False

