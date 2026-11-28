"""Headless reliability test harness running pipeline N times on sample data.

Measures pass rate, failed sections, dropped claims, and human review flags across runs.
Usage:
    python scripts/reliability_check.py --runs 5
    python scripts/reliability_check.py --runs 5 --product "Aura X1 Wireless Headphones"
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from config.settings import get_settings
from core.contracts import BusinessContext
from pipeline.orchestrator import run_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("reliability_check")


def run_reliability_check(
    runs: int = 5,
    product_filter: Optional[str] = None,
    csv_path: str = "data/sample_reviews.csv",
    provider: str = "ollama",
    model: str = "llama3.1:8b",
) -> Dict[str, Any]:
    """Execute the pipeline N times and collect reliability statistics."""
    csv_file = Path(csv_path)
    if not csv_file.exists():
        raise FileNotFoundError(f"Dataset not found at {csv_file}")

    df_raw = pd.read_csv(csv_file)
    logger.info("Loaded %d rows from %s", len(df_raw), csv_file)

    if product_filter:
        if "product_name" in df_raw.columns:
            df_raw = df_raw[df_raw["product_name"] == product_filter].copy()
            logger.info("Filtered dataset for product '%s': %d rows remaining", product_filter, len(df_raw))
        else:
            logger.warning("No 'product_name' column found; using full dataset.")

    if len(df_raw) == 0:
        raise ValueError(f"No rows remaining after applying product filter '{product_filter}'")

    mapping = {
        "review_id": "review_id",
        "review_text": "review_text",
        "rating": "rating",
        "review_date": "review_date",
        "product_name": "product_name",
    }
    # Keep only mapped columns that exist
    mapping = {k: v for k, v in mapping.items() if v in df_raw.columns}

    bcontext = BusinessContext(
        product_name=product_filter or "Aura X1 Wireless Headphones",
        category="Audio",
        report_type="executive",
    )

    base_settings = get_settings()

    run_results: List[Dict[str, Any]] = []

    print("\n" + "=" * 90)
    print(f"  STARTING RELIABILITY TEST: {runs} runs | Provider: {provider} ({model})")
    print(f"  Product filter: {product_filter or '(None - all products)'}")
    print("=" * 90)

    for run_idx in range(1, runs + 1):
        run_start = time.time()
        print(f"\n--- Run {run_idx}/{runs} ---")

        # Use an isolated temporary cache directory per run so each run tests live generation
        with tempfile.TemporaryDirectory() as tmp_cache_dir:
            run_config = base_settings.model_copy(
                update={
                    "llm_provider": provider,
                    "ollama_model": model,
                    "cache_dir": Path(tmp_cache_dir),
                }
            )

            status = "UNKNOWN"
            failed_section = None
            dropped_count = 0
            needs_review = False
            error_msg = None
            section_drops: Dict[str, int] = {}
            total_claims = 0
            verified_claims = 0
            flagged_claims = 0

            def progress_cb(stage: str, frac: float) -> None:
                # print compact progress indicator
                pct = int(frac * 100)
                print(f"  [{pct:>3}%] {stage}...", end="\r", flush=True)

            try:
                res = run_pipeline(
                    df=df_raw,
                    mapping=mapping,
                    config=run_config,
                    business_context=bcontext,
                    progress_cb=progress_cb,
                )
                elapsed = time.time() - run_start
                status = "SUCCESS"
                dropped_count = res.report.dropped_claims_count
                needs_review = res.report.needs_human_review
                total_claims = res.verification.total_claims
                verified_claims = res.verification.verified
                flagged_claims = res.verification.flagged

                for sec in res.report.sections:
                    if sec.dropped_claims_count > 0:
                        section_drops[sec.section_id.value] = sec.dropped_claims_count

                print(
                    f"  Status: SUCCESS | Elapsed: {elapsed:.1f}s | "
                    f"Claims: {total_claims} ({verified_claims} verified, {flagged_claims} flagged) | "
                    f"Dropped: {dropped_count} | Review Flag: {needs_review}"
                )
                if section_drops:
                    print(f"    Per-section drops: {section_drops}")
                if res.report.warnings:
                    for w in res.report.warnings:
                        print(f"    Warning: {w}")

            except Exception as exc:
                elapsed = time.time() - run_start
                status = "FAIL"
                error_msg = str(exc)
                # Attempt to determine which section failed
                msg_lower = error_msg.lower()
                for sec_name in (
                    "dataset_overview",
                    "executive_summary",
                    "positive_themes",
                    "negative_themes",
                    "aspect_deep_dives",
                    "aspect_priority",
                    "trend_analysis",
                    "cross_segment_patterns",
                    "recommendations",
                    "methodology_and_limitations",
                ):
                    if sec_name in msg_lower:
                        failed_section = sec_name
                        break
                print(f"  Status: FAIL | Elapsed: {elapsed:.1f}s | Failed section: {failed_section or 'N/A'}")
                print(f"    Error: {error_msg}")

            run_results.append(
                {
                    "run": run_idx,
                    "status": status,
                    "elapsed_s": round(elapsed, 1),
                    "failed_section": failed_section,
                    "dropped_claims": dropped_count,
                    "section_drops": section_drops,
                    "needs_human_review": needs_review,
                    "total_claims": total_claims,
                    "verified_claims": verified_claims,
                    "flagged_claims": flagged_claims,
                    "error": error_msg,
                }
            )

    # Summary
    success_count = sum(1 for r in run_results if r["status"] == "SUCCESS")
    fail_count = sum(1 for r in run_results if r["status"] == "FAIL")
    pass_rate_pct = (success_count / runs * 100.0) if runs > 0 else 0.0
    total_dropped = sum(r["dropped_claims"] for r in run_results)
    review_flag_count = sum(1 for r in run_results if r["needs_human_review"])

    print("\n" + "=" * 90)
    print("  RELIABILITY SUMMARY")
    print("=" * 90)
    print(f"  Total Runs:          {runs}")
    print(f"  Successful:          {success_count}")
    print(f"  Failed:              {fail_count}")
    print(f"  Pass Rate:           {pass_rate_pct:.1f}%")
    print(f"  Total Dropped Claims:{total_dropped}")
    print(f"  Flagged for Review:  {review_flag_count}")
    print("-" * 90)
    print("  Run Details:")
    for r in run_results:
        sec_info = f" (Failed: {r['failed_section']})" if r["failed_section"] else ""
        drops_info = f" (Dropped: {r['dropped_claims']})" if r["dropped_claims"] > 0 else ""
        rev_info = " [NEEDS REVIEW]" if r["needs_human_review"] else ""
        print(f"    Run {r['run']}: {r['status']}{sec_info}{drops_info}{rev_info} in {r['elapsed_s']}s")
    print("=" * 90 + "\n")

    return {
        "runs": runs,
        "success_count": success_count,
        "fail_count": fail_count,
        "pass_rate_pct": pass_rate_pct,
        "total_dropped": total_dropped,
        "review_flag_count": review_flag_count,
        "results": run_results,
    }


def main():
    parser = argparse.ArgumentParser(description="Run headless pipeline reliability check.")
    parser.add_argument("--runs", type=int, default=5, help="Number of pipeline executions (default 5)")
    parser.add_argument("--product", type=str, default=None, help="Filter dataset by product_name")
    parser.add_argument("--csv", type=str, default="data/sample_reviews.csv", help="Dataset CSV path")
    parser.add_argument("--provider", type=str, default="ollama", help="LLM provider (default ollama)")
    parser.add_argument("--model", type=str, default="llama3.1:8b", help="LLM model (default llama3.1:8b)")
    args = parser.parse_args()

    results = run_reliability_check(
        runs=args.runs,
        product_filter=args.product,
        csv_path=args.csv,
        provider=args.provider,
        model=args.model,
    )
    if results["fail_count"] > 0:
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()

