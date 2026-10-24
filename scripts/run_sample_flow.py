"""Demonstration script running full pipeline flow up to Phase 4B on sample_reviews.csv."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from ingestion.loader import load_file
from ingestion.validator import validate_raw_dataframe
from preprocessing.status_tracker import process_records
from core.contracts import ReviewRecord, ProcessingStatus
from sentiment.predict import apply_sentiment, predict_sentiment
from analytics.aspects import extract_aspect_sentiment
from analytics.priority import calculate_priority_matrix, priority_note
from analytics.kpi_builder import build_kpi_store
from analytics.stats import min_support

def run():
    csv_path = Path("data/sample_reviews.csv")
    lexicon_path = Path("config/aspect_lexicon.yaml")

    # Phase 1: Load and validate
    df = load_file(csv_path)
    validated_df, _ = validate_raw_dataframe(df)

    records = []
    for idx, row in validated_df.iterrows():
        r_date = None
        if "review_date" in row and pd.notna(row["review_date"]) and str(row["review_date"]).strip():
            try:
                r_date = pd.to_datetime(row["review_date"]).date()
            except Exception:
                pass
        rec = ReviewRecord(
            review_id=str(row.get("review_id", f"R{idx}")),
            review_text=str(row["review_text"]) if pd.notna(row.get("review_text")) else None,
            rating=row.get("rating_numeric"),
            product_name=str(row["product_name"]) if "product_name" in row and pd.notna(row["product_name"]) else None,
            review_date=r_date,
            processing_status=ProcessingStatus(row["processing_status"]),
            status_reason=str(row["status_reason"]) if pd.notna(row.get("status_reason")) else None,
        )
        records.append(rec)

    # Phase 2: Preprocess (clean, detect lang, dedup, redact PII)
    processed_records, summary = process_records(records)
    accepted_count = summary["accepted_rows"]

    # Phase 3: VADER sentiment on records
    def vader_predict(texts):
        return predict_sentiment(texts, backend="vader")

    apply_sentiment(processed_records, vader_predict)

    # Phase 4B: Aspect extraction with VADER on clauses
    aspect_stats = extract_aspect_sentiment(
        processed_records,
        lexicon_path,
        vader_predict,
    )
    priority_aspects = calculate_priority_matrix(
        aspect_stats,
        accepted_count=accepted_count,
    )

    min_sup = min_support(accepted_count)
    store = build_kpi_store(processed_records, priority_aspects, min_sup)

    print("=" * 115)
    print("  ASPECT PRIORITY MATRIX (NOTE: Evaluated on synthetic data: data/sample_reviews.csv)")
    print(f"  Accepted Reviews: {accepted_count} | Minimum Support: {min_sup}")
    note = priority_note(priority_aspects)
    if note:
        print(f"  Note: {note}")
    print("=" * 115)

    headers = ["Aspect", "Mentions", "Pos", "Neu", "Neg", "Mention%", "Neg%", "Priority%", "Rating Impact", "Low Support", "Quadrant"]
    row_fmt = "{:<18} {:>8} {:>5} {:>5} {:>5} {:>9} {:>8} {:>10} {:>14} {:>12} {:<18}"
    print(row_fmt.format(*headers))
    print("-" * 115)

    for a in sorted(priority_aspects, key=lambda x: x.priority_pct, reverse=True):
        quad_str = a.quadrant.value if a.quadrant else "None"
        impact_str = f"{a.rating_impact:+.2f}" if a.rating_impact is not None else "N/A"
        low_sup_str = "Yes" if a.low_support else "No"
        print(row_fmt.format(
            a.label[:18],
            a.mentions,
            a.positive,
            a.neutral,
            a.negative,
            f"{a.mention_pct:.1f}%",
            f"{a.negative_pct:.1f}%",
            f"{a.priority_pct:.1f}%",
            impact_str,
            low_sup_str,
            quad_str,
        ))
    print("=" * 115)
    print(f"Total KPIs in store: {len(store.values)}")

if __name__ == "__main__":
    run()
