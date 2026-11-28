# ReviewLens — Project Context

> Historical name: "Customer Review Report Generator" (renamed to ReviewLens in Phase 0)

Version 1.1 (condensed and updated for the free-stack build). 4 October 2026.

**One sentence.** The system accepts a customer-review dataset, analyzes reviews and ratings,
summarizes recurring strengths and complaints, uses an LLM to write a business report, checks the
report against computed evidence, and lets the user download it.

## 1. Problem
Large piles of reviews are slow to read by hand, and star ratings alone do not say why customers are
happy or unhappy. The project turns a review dataset into an evidence-based report showing what
customers like, which complaints repeat, how written sentiment compares with ratings, what deserves
investigation, and which fixes to consider first.

## 2. Solution
A dashboard where a user uploads CSV/JSON reviews. The system validates, cleans and redacts the data,
predicts sentiment, computes aspect-level sentiment and KPIs, builds a compact evidence summary, and
runs a two-stage LLM workflow. A validation layer checks every number and claim before preview and
export. Every finding can be opened to show the reviews behind it, and a priority matrix shows which
aspects to fix first.

| Input | Processing | Output |
|-------|-----------|--------|
| CSV/JSON with review text, rating, optional metadata | validate, clean, redact, sentiment, aspects, KPIs, evidence, LLM report, checks | Dashboard, evidence viewer, priority matrix, PDF/DOCX/Markdown report |

## 3. Why Python/NLP and an LLM together
| Component | Responsibility | May it invent metrics? |
|-----------|---------------|------------------------|
| Python analytics | Counts, averages, percentages, intervals, correlations | No |
| NLP model | Sentiment labels from text | No (predictions have limits) |
| LLM | Outline, narrative, cautious interpretation, recommendations | No (uses supplied evidence only) |
| Guardrails | Check numbers, evidence, sections, wording | No (validate and flag) |

## 4. Free stack
Streamlit, Pandas, Pydantic, Hugging Face sentiment model (CPU) with VADER fallback, keyword aspect
lexicon, LangChain core with Ollama (local) or Groq/Gemini free tiers, Matplotlib/Plotly,
python-docx, ReportLab, pytest. Details and alternatives are in `DECISIONS.md`.

## 5. Report sections
Executive summary; dataset overview and data quality; sentiment distribution; rating analysis and
sentiment/rating comparison; top positive themes; top negative themes; aspect priority matrix; risks
and areas to investigate; evidence-based recommendations; methodology, caveats and limitations.

## 6. Input requirements
Minimum: review text and a numeric rating (normally 1-5). Helpful: review id, product name or id,
review date, category. Users map column names instead of renaming their file. Missing text or ratings
are shown before analysis. Invalid rows are flagged with a reason and never silently hidden.

## 7. Scope
In scope: batch CSV/JSON upload, column mapping, data-quality checks, sentiment and rating analytics,
aspect-level sentiment, evidence-based report, claim-to-evidence viewer, priority matrix, PDF/DOCX/
Markdown export. Out of scope for the prototype: live scraping, anti-bot evasion, training an LLM,
autonomous agents, guaranteed causal diagnosis from review text.

## 8. Risks and mitigations
| Risk | Mitigation |
|------|-----------|
| Messy schemas | Column mapping, validation, warnings |
| Sentiment errors, sarcasm | Gold-set evaluation, stated limitations |
| Circular rating-vs-sentiment results | Sentiment from text only |
| Rare themes overclaimed | Minimum support, Wilson intervals |
| Too many reviews for the LLM | Aggregate evidence before generation |
| Hallucinated figures or claims | Placeholders, schemas, guardrails, evidence ids |
| Free-tier rate limits, small models | Section-by-section generation, caching, retries |
| Privacy | PII redaction, minimal data sent, provider disclosure, local Ollama option |

## 9. Success checks
Malformed files give clear errors; sentiment F1 is measured on a gold set; theme examples are
inspected by hand; KPIs match hand-calculated fixtures exactly; injected wrong numbers and fake
evidence ids are flagged; a teammate can go from upload to export unaided; runtime and LLM calls are
measured on a known dataset size.
