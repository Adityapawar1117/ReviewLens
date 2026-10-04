"""Tests for data ingestion: loader, schema mapper, validator, and language detection."""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest

from core.contracts import ProcessingStatus
from ingestion.language import detect_language, detect_languages
from ingestion.loader import load_file
from ingestion.schema_mapper import apply_column_mapping, suggest_column_mapping
from ingestion.validator import validate_raw_dataframe, validate_review_row

FIXTURES_DIR = Path(__file__).parent / "fixtures"


# ===========================================================================
# 1. Loader tests
# ===========================================================================

def test_load_wrong_file_type():
    """Verify unsupported file type raises a user-friendly error message."""
    wrong_type_file = FIXTURES_DIR / "wrong_type.txt"
    with pytest.raises(ValueError) as exc_info:
        load_file(wrong_type_file)
    assert "Unsupported file type" in str(exc_info.value)
    assert "CSV" in str(exc_info.value)


def test_load_malformed_json():
    """Verify malformed JSON raises a user-friendly error message without raw traceback."""
    malformed_json = FIXTURES_DIR / "malformed.json"
    with pytest.raises(ValueError) as exc_info:
        load_file(malformed_json)
    assert "malformed and could not be parsed" in str(exc_info.value)


def test_load_valid_json_array():
    """Verify JSON array loads successfully into DataFrame."""
    reviews_json = FIXTURES_DIR / "reviews_array.json"
    df = load_file(reviews_json)
    assert len(df) == 5
    assert "review_id" in df.columns
    assert "rating" in df.columns
    assert df.iloc[0]["review_id"] == "J1"


def test_load_json_non_list_shape():
    """Verify JSON object (dict instead of array) raises a clear shape error."""
    buf = io.BytesIO(b'{"review_id": "1", "review_text": "great", "rating": 5}')
    with pytest.raises(ValueError) as exc_info:
        load_file(buf, filename="single_review.json")
    assert "must contain an array of review objects" in str(exc_info.value)


def test_load_empty_file_and_no_data_rows():
    """Verify empty files or datasets without data rows raise clear messages."""
    empty_csv = io.BytesIO(b"")
    with pytest.raises(ValueError) as exc_info:
        load_file(empty_csv, filename="empty.csv")
    assert "The uploaded file is empty" in str(exc_info.value)

    header_only_csv = io.BytesIO(b"review_id,review_text,rating\n")
    with pytest.raises(ValueError) as exc_info:
        load_file(header_only_csv, filename="header_only.csv")
    assert "contains no data rows" in str(exc_info.value)

    empty_json_array = io.BytesIO(b"[]")
    with pytest.raises(ValueError) as exc_info:
        load_file(empty_json_array, filename="empty.json")
    assert "contains no data rows" in str(exc_info.value)


def test_load_preserves_literal_na_and_none():
    """Verify literal 'NA' and 'None' in review text are not converted to NaN."""
    csv_content = (
        "review_id,review_text,rating\n"
        "1,NA,5\n"
        "2,None,4\n"
        "3,N/A,3\n"
    ).encode("utf-8")
    df = load_file(io.BytesIO(csv_content), filename="na_test.csv")
    assert df.iloc[0]["review_text"] == "NA"
    assert df.iloc[1]["review_text"] == "None"
    assert df.iloc[2]["review_text"] == "N/A"


def test_load_encoding_fallback_latin1():
    """Verify loader falls back to latin-1 when utf-8-sig fails."""
    # 0xE9 is 'é' in latin-1 / Windows-1252, which is invalid utf-8 without leading sequence
    content = b"review_id,review_text,rating\n1,Caf\xe9 sound is great,5\n"
    df = load_file(io.BytesIO(content), filename="latin1.csv")
    assert len(df) == 1
    assert "Caf" in df.iloc[0]["review_text"]


def test_load_limits_override():
    """Verify max_mb and max_rows can be overridden and raise appropriate errors."""
    # Row limit override
    csv_content = (
        "review_id,review_text,rating\n"
        "1,Great,5\n"
        "2,Okay,3\n"
        "3,Bad,1\n"
    ).encode("utf-8")
    with pytest.raises(ValueError) as exc_info:
        load_file(io.BytesIO(csv_content), filename="test.csv", max_rows=2)
    assert "exceeds the maximum limit of 2 rows" in str(exc_info.value)

    # Size limit override
    large_buf = io.BytesIO(b"a" * 1500)
    with pytest.raises(ValueError) as exc_info:
        load_file(large_buf, filename="large.csv", max_mb=0)  # max_mb=0 allows 0 bytes
    assert "File size exceeds the maximum limit" in str(exc_info.value)


# ===========================================================================
# 2. Schema mapper tests
# ===========================================================================

def test_suggest_column_mapping_alt_names():
    """Verify alt_column_names.csv matches sku to product_id and others appropriately."""
    alt_file = FIXTURES_DIR / "alt_column_names.csv"
    df = load_file(alt_file)
    mapping = suggest_column_mapping(list(df.columns))

    assert mapping["id"] == "review_id"
    assert mapping["comment"] == "review_text"
    assert mapping["stars"] == "rating"
    assert mapping["sku"] == "product_id"  # mapped to product_id, not product_name


def test_column_priority_order():
    """Verify that when two columns match the same field, the higher-priority synonym wins."""
    columns = ["item", "product", "notes"]
    mapping = suggest_column_mapping(columns)
    # Both 'product' and 'item' match product_name, but 'product' has higher priority
    assert mapping.get("product") == "product_name"
    assert "item" not in mapping or mapping["item"] != "product_name"


def test_apply_column_mapping_user_override():
    """Verify user override always wins over automatic mapping and duplicates."""
    df = pd.DataFrame([{"stars": "5", "comment": "Good", "sku": "SKU100"}])
    mapping = suggest_column_mapping(list(df.columns))
    assert mapping["sku"] == "product_id"

    # User explicitly wants sku mapped to product_name
    renamed = apply_column_mapping(df, mapping=mapping, user_override={"sku": "product_name"})
    assert "product_name" in renamed.columns
    assert "product_id" not in renamed.columns
    assert renamed.iloc[0]["product_name"] == "SKU100"


def test_missing_required_columns():
    """Verify missing rating or review_text raises clear plain-English error."""
    missing_rating_file = FIXTURES_DIR / "missing_rating_column.csv"
    df = load_file(missing_rating_file)
    mapping = suggest_column_mapping(list(df.columns))

    with pytest.raises(ValueError) as exc_info:
        apply_column_mapping(df, mapping=mapping)
    assert "Missing required 'rating' column" in str(exc_info.value)

    # Missing review_text
    df_no_text = pd.DataFrame([{"rating": "5", "id": "1"}])
    with pytest.raises(ValueError) as exc_info:
        apply_column_mapping(df_no_text, mapping={"rating": "rating"})
    assert "Missing required 'review_text' column" in str(exc_info.value)


# ===========================================================================
# 3. Validator tests
# ===========================================================================

def test_invalid_ratings_fixture():
    """Verify invalid_ratings.csv results in exactly 3 valid and 4 invalid rows."""
    invalid_file = FIXTURES_DIR / "invalid_ratings.csv"
    df = load_file(invalid_file)
    validated, warnings = validate_raw_dataframe(df)

    valid_mask = validated["processing_status"] == ProcessingStatus.VALID.value
    invalid_mask = validated["processing_status"] == ProcessingStatus.INVALID.value

    assert valid_mask.sum() == 3
    assert invalid_mask.sum() == 4
    assert len(warnings) == 1

    # Check row-specific validity and reasons
    row_v1 = validated[validated["review_id"] == "V1"].iloc[0]
    assert row_v1["processing_status"] == ProcessingStatus.VALID.value
    assert row_v1["rating_numeric"] == 5.0

    row_v2 = validated[validated["review_id"] == "V2"].iloc[0]
    assert row_v2["processing_status"] == ProcessingStatus.INVALID.value
    assert "Rating must be between 1 and 5 (got 0)" in row_v2["status_reason"]

    row_v3 = validated[validated["review_id"] == "V3"].iloc[0]
    assert row_v3["processing_status"] == ProcessingStatus.INVALID.value
    assert "Rating must be between 1 and 5 (got 6)" in row_v3["status_reason"]

    row_v4 = validated[validated["review_id"] == "V4"].iloc[0]
    assert row_v4["processing_status"] == ProcessingStatus.INVALID.value
    assert "Rating must be numeric (got 'abc')" in row_v4["status_reason"]

    row_v5 = validated[validated["review_id"] == "V5"].iloc[0]
    assert row_v5["processing_status"] == ProcessingStatus.INVALID.value
    assert "Rating is missing or blank" in row_v5["status_reason"]

    row_v6 = validated[validated["review_id"] == "V6"].iloc[0]
    assert row_v6["processing_status"] == ProcessingStatus.VALID.value
    assert row_v6["rating_numeric"] == 3.0

    row_v7 = validated[validated["review_id"] == "V7"].iloc[0]
    assert row_v7["processing_status"] == ProcessingStatus.VALID.value
    assert row_v7["rating_numeric"] == 4.5  # Decimal rating between 1 and 5 is valid


def test_validator_rejects_non_finite_ratings():
    """Verify nan, inf, and -inf are rejected with clear messages."""
    for val in ["nan", "inf", "-inf", "+inf", float("nan"), float("inf"), float("-inf")]:
        status, reason, num = validate_review_row("Valid review text here", val)
        assert status == ProcessingStatus.INVALID
        assert "Rating must be a finite number" in reason


def test_validator_joins_multiple_problems():
    """Verify that multiple problems in a row are joined with '; ' into status_reason."""
    status, reason, num = validate_review_row(text="...", rating="0")
    assert status == ProcessingStatus.INVALID
    assert "Rating must be between 1 and 5 (got 0)" in reason
    assert "Empty review text (no letters or digits)" in reason
    assert "; " in reason


def test_sample_reviews_validation():
    """Verify data/sample_reviews.csv has exactly 3 invalid ratings and 4 empty text rows."""
    sample_file = Path(__file__).resolve().parents[1] / "data" / "sample_reviews.csv"
    assert sample_file.is_file(), "data/sample_reviews.csv must exist"

    df = load_file(sample_file)
    validated, warnings = validate_raw_dataframe(df)

    # Check invalid ratings count
    invalid_ratings_mask = validated["status_reason"].fillna("").str.contains("Rating")
    assert invalid_ratings_mask.sum() == 3

    # Check empty text count
    empty_text_mask = validated["status_reason"].fillna("").str.contains("Empty review text")
    assert empty_text_mask.sum() == 4


# ===========================================================================
# 4. Language detection tests
# ===========================================================================

def test_language_detection_mixed_language_csv():
    """Verify language detection on clear cases (L1, L2, L4) in mixed_language.csv."""
    mixed_file = FIXTURES_DIR / "mixed_language.csv"
    df = load_file(mixed_file)

    l1 = df[df["review_id"] == "L1"].iloc[0]["review_text"]
    l2 = df[df["review_id"] == "L2"].iloc[0]["review_text"]
    l4 = df[df["review_id"] == "L4"].iloc[0]["review_text"]

    assert detect_language(l1, seed=0) == "en"
    assert detect_language(l2, seed=0) == "hi"
    assert detect_language(l4, seed=0) == "es"


def test_detect_languages_batch_and_caching():
    """Verify detect_languages batch helper processes list and handles repeated texts."""
    mixed_file = FIXTURES_DIR / "mixed_language.csv"
    df = load_file(mixed_file)

    texts = [
        df[df["review_id"] == "L1"].iloc[0]["review_text"],
        df[df["review_id"] == "L2"].iloc[0]["review_text"],
        df[df["review_id"] == "L4"].iloc[0]["review_text"],
        df[df["review_id"] == "L1"].iloc[0]["review_text"],  # duplicate to test caching
    ]

    results = detect_languages(texts, seed=0)
    assert len(results) == 4
    assert results[0] == "en"
    assert results[1] == "hi"
    assert results[2] == "es"
    assert results[3] == "en"


def test_language_detection_unknown():
    """Verify non-alphanumeric or empty text returns 'unknown'."""
    assert detect_language("", seed=0) == "unknown"
    assert detect_language("   ", seed=0) == "unknown"
    assert detect_language("... ??? !!!", seed=0) == "unknown"
