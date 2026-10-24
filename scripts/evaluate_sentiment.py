#!/usr/bin/env python3
"""Evaluate sentiment predictions against a gold-labelled dataset.

Usage::

    python scripts/evaluate_sentiment.py --gold data/sample_reviews.csv --backend vader
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure the project root is importable when run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sentiment.predict import predict_sentiment  # noqa: E402
from sentiment.evaluator import evaluate_sentiment, print_evaluation_report  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate sentiment predictions on a gold-labelled CSV."
    )
    parser.add_argument(
        "--gold",
        type=Path,
        required=True,
        help="Path to gold CSV (must contain review_id, review_text, gold_sentiment)",
    )
    parser.add_argument(
        "--backend",
        choices=["vader", "transformers"],
        required=True,
        help="Sentiment backend to use",
    )
    args = parser.parse_args()

    if not args.gold.is_file():
        print(f"Error: gold file not found: {args.gold}", file=sys.stderr)
        sys.exit(1)

    def predict_fn(texts):
        return predict_sentiment(texts, backend=args.backend)

    print(f"Backend : {args.backend}")
    print(f"Gold CSV: {args.gold}")
    print(f"NOTE    : These numbers are from synthetic data.\n")

    result = evaluate_sentiment(args.gold, predict_fn)
    print_evaluation_report(result)


if __name__ == "__main__":
    main()

