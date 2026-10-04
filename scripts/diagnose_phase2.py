"""Diagnostic: run Phase 1+2 pipeline on sample_reviews.csv, print exact counts."""
from __future__ import annotations

import datetime as dt
from pathlib import Path

from ingestion.loader import load_file
from ingestion.schema_mapper import apply_column_mapping, suggest_column_mapping
from ingestion.validator import validate_raw_dataframe
from core.contracts import ProcessingStatus, ReviewRecord
from preprocessing.status_tracker import process_records

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample_reviews.csv"


def build_records(df_validated) -> list[ReviewRecord]:
    records = []
    for _, row in df_validated.iterrows():
        date_val = None
        if "review_date" in row and row["review_date"] and str(row["review_date"]).strip():
            try:
                date_val = dt.date.fromisoformat(str(row["review_date"]).strip())
            except ValueError:
                pass

        status = ProcessingStatus(row["processing_status"])
        rating_raw = row.get("rating_numeric")
        rating = None
        if rating_raw is not None and str(rating_raw) not in ("", "None", "nan"):
            try:
                rating = float(rating_raw)
            except (ValueError, TypeError):
                pass

        text_raw = row.get("review_text")
        text = str(text_raw) if (text_raw is not None and str(text_raw) not in ("", "None")) else None

        pname_raw = row.get("product_name")
        pname = str(pname_raw) if (pname_raw is not None and str(pname_raw) not in ("", "None")) else None

        sr_raw = row.get("status_reason")
        sr = str(sr_raw) if (sr_raw is not None and str(sr_raw) not in ("", "None", "nan")) else None

        rec = ReviewRecord(
            review_id=str(row.get("review_id", "")),
            review_text=text,
            rating=rating,
            product_name=pname,
            review_date=date_val,
            processing_status=status,
            status_reason=sr,
        )
        records.append(rec)
    return records


def main() -> None:
    df_raw = load_file(SAMPLE)
    print(f"Raw rows loaded: {len(df_raw)}")

    mapping = suggest_column_mapping(list(df_raw.columns))
    df_mapped = apply_column_mapping(df_raw, mapping)
    df_validated, _ = validate_raw_dataframe(df_mapped)

    valid_before = (df_validated["processing_status"] == "valid").sum()
    invalid_before = (df_validated["processing_status"] == "invalid").sum()
    print(f"Phase-1 valid: {valid_before}, invalid: {invalid_before}")

    records = build_records(df_validated)
    valid_before_proc = sum(1 for r in records if r.processing_status == ProcessingStatus.VALID)
    print(f"VALID records entering process_records: {valid_before_proc}")

    processed, summary = process_records(records)

    print(f"\n=== Summary from process_records ===")
    print(f"total_rows:       {summary['total_rows']}")
    print(f"accepted (VALID): {summary['accepted_rows']}")
    print(f"duplicate_rows:   {summary['duplicate_rows']}")
    print(f"skipped_rows:     {summary['skipped_rows']}")
    print(f"excluded_rows:    {summary['excluded_rows']}")
    print(f"pii_redactions:   {summary['pii_redactions']}")

    print(f"\n=== SKIPPED rows (non-English) ===")
    skipped = [r for r in processed if r.processing_status == ProcessingStatus.SKIPPED]
    print(f"Total skipped: {len(skipped)}")
    for r in skipped:
        raw_text = (r.review_text_original or r.review_text or "")[:80]
        safe = raw_text.encode("ascii", "backslashreplace").decode("ascii")
        print(f"  {r.review_id:6s} lang={r.language}  text={safe!r}")

    s_skipped = [r for r in skipped if r.review_id.startswith("S")]
    print(f"\nS-prefix rows skipped as non-English: {len(s_skipped)}")
    for r in s_skipped:
        print(f"  {r.review_id}: lang={r.language}")

    print(f"\n=== DUPLICATE rows ===")
    dupes = [r for r in processed if r.processing_status == ProcessingStatus.DUPLICATE]
    print(f"Total duplicates: {len(dupes)}")
    for r in dupes:
        print(f"  {r.review_id}: {r.status_reason!r}")


if __name__ == "__main__":
    main()
