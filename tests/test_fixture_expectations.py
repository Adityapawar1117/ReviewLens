"""Protects the fixtures themselves. If you edit mini_reviews.csv, these tell you what else to update.

It also documents two rules the real code must follow:
  * lexicon matching = lowercase, whole word / whole phrase, regex word boundaries
  * aspect polarity for the mini fixture equals the review's gold sentiment
"""
import json
import re
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures"


def _mini():
    return pd.read_csv(FIX / "mini_reviews.csv", keep_default_na=False)


def _expected():
    return json.loads((FIX / "expected_kpis.json").read_text())


def _lexicon():
    return yaml.safe_load((ROOT / "config" / "aspect_lexicon.yaml").read_text())["aspects"]


def _match(text, lexicon):
    t = text.lower()
    found = set()
    for aspect_id, spec in lexicon.items():
        for kw in spec["keywords"]:
            if re.search(rf"\b{re.escape(kw.lower())}\b", t):
                found.add(aspect_id)
                break
    return found


def test_mini_rating_and_sentiment_kpis_match_expectations():
    df, exp = _mini(), _expected()["kpis"]
    assert len(df) == exp["total_reviews"] == 20
    assert df["rating"].mean() == exp["average_rating"] == 3.5
    for star, count in exp["rating_counts"].items():
        assert int((df["rating"] == int(star)).sum()) == count
    for label, count in exp["sentiment_counts"].items():
        assert int((df["gold_sentiment"] == label).sum()) == count


def test_lexicon_reproduces_gold_aspects_for_every_mini_review():
    lex = _lexicon()
    for _, row in _mini().iterrows():
        gold = {a.split(":")[0] for a in row["gold_aspects"].split("|") if a}
        assert _match(row["review_text"], lex) == gold, row["review_id"]


def test_gold_aspect_polarity_equals_review_sentiment_in_mini():
    for _, row in _mini().iterrows():
        for a in [x for x in row["gold_aspects"].split("|") if x]:
            assert a.split(":")[1] == row["gold_sentiment"], row["review_id"]


def test_expected_aspect_counts_match_gold_aspects():
    df, exp = _mini(), _expected()["aspects"]
    counts = {}
    for _, row in df.iterrows():
        for a in [x for x in row["gold_aspects"].split("|") if x]:
            asp, pol = a.split(":")
            counts.setdefault(asp, {"mentions": 0, "positive": 0, "neutral": 0, "negative": 0})
            counts[asp]["mentions"] += 1
            counts[asp][pol] += 1
    for asp, c in counts.items():
        for k, v in c.items():
            assert exp[asp][k] == v, (asp, k)


def test_pii_cases_are_well_formed():
    cases = json.loads((FIX / "pii_cases.json").read_text())
    assert len(cases) >= 8 and all({"input", "expected"} <= set(c) for c in cases)
