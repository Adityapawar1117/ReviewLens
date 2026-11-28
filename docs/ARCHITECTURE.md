# ReviewLens — System Architecture v2.1

> Historical name: "Customer Review Report Generator" (renamed to ReviewLens in Phase 0)

Free-stack edition. LangChain two-stage workflow. October 2026.
This is a target architecture, not a claim that every module exists. Build the smallest end-to-end
prototype first, measure it, and add complexity only when testing shows it helps.

> **Principle.** Python/NLP computes and extracts evidence. LangChain coordinates the LLM workflow.
> The LLM drafts language from trusted evidence. Deterministic guardrails validate every claim before
> export. The KPI store is the only source of numbers.

## 0. What changed from v2.0

| # | Change | Where it lives |
|---|--------|----------------|
| C1 | **Aspect-level sentiment**: each aspect gets mentions and % positive/neutral/negative | `analytics/aspects.py`, `AspectStat` |
| C2 | **No circularity**: sentiment never uses star ratings; evaluated on a hand-labelled gold set | `sentiment/`, `data/gold/` |
| C3 | **Structural traceability**: evidence ids, claims with `kpi_refs`/`evidence_ids`, numbers only as placeholders | `core/contracts.py`, `llm/schemas.py`, `guardrails/` |
| C4 | **Minimum support and uncertainty**: low-support flag, Wilson 95% intervals | `analytics/stats.py` |
| C5 | **Pipeline layer** between UI and modules | `pipeline/orchestrator.py` |
| C6 | **Typed schemas everywhere** (Pydantic) | `core/contracts.py`, `llm/schemas.py` |
| C7 | **PII redaction** before anything reaches the LLM | `preprocessing/pii.py` |
| C8 | **Reproducibility**: run manifest and LLM response cache | `pipeline/manifest.py`, `pipeline/cache.py` |
| C9 | **Language detection** at ingestion | `ingestion/language.py` |
| C10 | **LLM layer tested without a real LLM** (LangChain fake chat models) | `tests/test_llm_*.py` |
| F1 | **Claim-to-evidence viewer**: click a finding, see the reviews behind it | `reporting/evidence_viewer.py` |
| F3 | **Aspect priority matrix**: what to fix first | `analytics/priority.py`, `reporting/priority_chart.py` |

## 1. Free stack

| Layer | Choice | Notes |
|-------|--------|-------|
| UI | Streamlit | Reruns the script on each interaction, so keep state in `st.session_state` |
| Data | Pandas, NumPy | |
| Typed contracts | Pydantic v2 | |
| Sentiment | Hugging Face `cardiffnlp/twitter-roberta-base-sentiment-latest` (CPU) | VADER as a fast baseline and for CI |
| Language detection | `langdetect` (seeded for determinism) | Unreliable on romanized Hinglish; treat as a warning signal |
| Aspects | Keyword lexicon in `config/aspect_lexicon.yaml` | Embeddings/clustering stay in the backlog |
| LLM | Ollama (local), or Groq / Gemini free tiers | One factory, chosen by `LLM_PROVIDER` |
| Orchestration | `langchain-core` + provider packages | LCEL: `prompt \| model \| parser` |
| Charts | Matplotlib (exports), Plotly (interactive UI) | Matplotlib alone is acceptable if time is short |
| Export | `python-docx`, ReportLab, plain Markdown | |
| Tests | pytest | |

Privacy note: free hosted LLM tiers may allow the provider to use prompts to improve their products.
Check each provider's terms. Redaction reduces risk but does not remove it. For sensitive data use
Ollama locally.

## 2. End-to-end flow

1. **Upload** CSV/JSON (type and size checks).
2. **Inspect**: shape, columns, sample rows, missing values, duplicates, schema warnings.
3. **Map** review text, rating, optional id/product/date columns; optional product filter.
4. **Validate and clean**: ratings in 1-5 and numeric, empty text, duplicates (first kept), statuses
   recorded per row with a reason.
5. **Detect language** (C9). Non-English rows are excluded from sentiment by default, with a warning.
6. **Redact PII** (C7) into `review_text`; keep the original separately, local only.
7. **Classify sentiment** (C2) on review text only.
8. **Analyze**: rating distribution, sentiment mix, aspect-level sentiment (C1), support rules and
   intervals (C4), rating impact, priority quadrants (F3). Everything goes into the `KPIStore`.
9. **Build evidence**: stable `EV####` ids, redacted snippets, an `EvidencePayload` (C3, C6).
10. **Stage 1 (LLM)**: outline, validated against `ReportOutline`.
11. **Stage 2 (LLM)**: one section per call, claims with support, placeholders for numbers.
12. **Verify**: schema, placeholders, KPI keys, evidence ids, support rules, causal wording.
    Retry failed sections within limits, otherwise flag them.
13. **Render**: substitute placeholders, preview with the evidence viewer and priority matrix,
    export PDF/DOCX/Markdown with a verification appendix.

Steps 1-13 run through `pipeline/orchestrator.py` (C5). The UI never calls analytics or the LLM directly.

## 3. Module structure

```
customer-review-generator/
├── app.py                        # Streamlit entry point (thin)
├── AGENTS.md  BACKLOG.md  README.md  requirements.txt  .env.example  pytest.ini
├── config/
│   ├── settings.py               # reads .env, exposes typed settings
│   └── aspect_lexicon.yaml
├── core/
│   └── contracts.py              # ReviewRecord, KPIStore, AspectStat, EvidencePayload, RunManifest
├── pipeline/
│   ├── orchestrator.py           # runs the stages, returns typed results, progress callbacks
│   ├── manifest.py               # builds the RunManifest
│   └── cache.py                  # file cache for LLM responses
├── ingestion/    loader.py  validator.py  schema_mapper.py  language.py
├── preprocessing/ cleaner.py  deduplicator.py  pii.py  status_tracker.py
├── sentiment/    predict.py (transformers | vader, injectable)  evaluator.py
├── analytics/    ratings.py  sentiment_metrics.py  correlation.py  aspects.py  stats.py  priority.py
├── aggregation/  evidence_builder.py
├── llm/          factory.py  prompts.py  schemas.py  chains.py  outline_generator.py  report_generator.py
├── guardrails/   placeholders.py  metric_validator.py  schema_validator.py  factuality_checker.py
├── reporting/    preview.py  evidence_viewer.py  priority_chart.py  pdf.py  docx.py  markdown.py
├── scripts/      make_sample_data.py
├── data/         sample_reviews.csv  gold/
├── docs/         ARCHITECTURE.md  PROJECT_CONTEXT.md  DECISIONS.md  PHASE_PROMPTS.md
└── tests/        fixtures/  test_*.py
```

## 4. Data contracts (C6)

All defined in `core/contracts.py` and `llm/schemas.py`. Summary:

- `ReviewRecord`: normalized review with `processing_status` and `status_reason`. `review_text` is
  cleaned and redacted. `review_text_original` never leaves the machine.
- `KPIStore` / `KPIValue`: dotted keys such as `rating.average`, `sentiment.pct.negative`,
  `aspect.battery.negative_pct`. `KPIValue.display()` is the only formatter used for substitution.
- `AspectStat`: counts, percentages, Wilson interval, `priority_pct`, rating with/without,
  `rating_impact`, `low_support`, `quadrant`, example evidence ids.
- `EvidenceItem` / `EvidencePayload`: traceable examples and the compact object sent to the LLM.
  Construction fails if an aspect cites an unknown evidence id.
- `ReportOutline`, `ReportSection`, `Claim`, `Report`: LLM output schemas.
- `VerificationSummary` / `ClaimCheck` / `GuardrailIssue`: guardrail results.
- `RunManifest`: reproducibility record (C8).

The report has ten sections, enforced by `SectionId`: executive summary, dataset overview, sentiment
distribution, rating analysis, positive themes, negative themes, aspect priority, risks and
investigation, recommendations, methodology and limitations.

## 5. Analytics rules

**Sentiment (C2).** The model sees review text only. Ratings are never a feature or a label source.
Report precision, recall, F1 and a confusion matrix on `data/gold/gold_reviews.csv`. The methodology
section states how labels were produced. Rating-vs-sentiment comparison is a cross-tabulation of two
independently produced signals.

**Aspect-level sentiment (C1).** Split each review into clauses at sentence punctuation and at
contrast words (`but`, `however`, `although`, `though`, `whereas`, `;`). Match lexicon keywords per
clause (lowercase, whole word or phrase). The clause's sentiment becomes the polarity for each aspect
it mentions. A review counts at most once per aspect: if its clauses disagree, majority wins and ties
become neutral. Known limitation: two aspects inside one clause share a polarity.

**Minimum support (C4).** `min_support = max(MIN_ASPECT_MENTIONS, ceil(MIN_ASPECT_SHARE * accepted))`.
Aspects below it get `low_support = true` and no quadrant. They are never top themes. Proportions
within an aspect carry a Wilson 95% interval, and the UI shows a "low sample" badge.

**Rating impact.** Mean rating of reviews mentioning an aspect minus the mean of those that do not.
Always labelled an association, not a cause.

**Priority matrix (F3).** For each aspect that has enough support:

- x = `mention_pct`; y = `negative_pct`; bubble size = negative mentions; colour = `rating_impact`
- `priority_pct = negative mentions / accepted reviews * 100` (the sortable "fix first" score)
- Quadrants: high frequency means `mention_pct` is at least the median across eligible aspects; high
  negative share means `negative_pct` is at least `PRIORITY_NEGATIVE_PCT_THRESHOLD` (default 25).
  `fix_first` = both high; `monitor` = low frequency, high negative; `protect_strength` = high
  frequency, low negative; `low_priority` = neither.

Hand-checked expectations for all of this are in `tests/fixtures/expected_kpis.json`.

## 6. Evidence and traceability (C3)

- The evidence builder assigns ids `EV0001`, `EV0002`, ... in a deterministic order and stores the
  redacted clause that matched, the review id, aspect, polarity and rating.
- Stage 2 returns **claims**. Each has `claim_type`, `kpi_refs`, `evidence_ids`, and text where every
  quantity is a placeholder `[[kpi:KEY]]`.
- Guardrails check: every placeholder key exists; no digits outside placeholders; every `evidence_id`
  exists; every non-method claim has support; low-support aspects are not framed as major findings;
  no causal wording ("because", "due to", "caused by", "leads to").
- Rendering substitutes `KPIValue.display()` for each placeholder, so numbers are right by construction.

## 7. LLM workflow (LangChain)

- `llm/factory.py` returns a chat model for `LLM_PROVIDER` (Ollama, Groq or Gemini), temperature 0.
- `llm/chains.py` composes `prompt | model | PydanticOutputParser`. Use the parser's format
  instructions so any model works, including small local ones without tool calling.
- **Stage 1** builds an outline from the KPI catalog, aspect stats and dataset summary. Validate with
  `ReportOutline`. Retry up to `LLM_MAX_RETRIES` with the validation errors fed back.
- **Stage 2** writes one section per call with only the relevant KPI entries, aspects and evidence.
  Validate with `ReportSection`, then run guardrails. Regenerate only failed sections.
- Cache each response in `.cache/` keyed by a hash of provider, model, prompt version and prompt text (C8).
- Where LangChain does not help: classification accuracy, exact KPIs, guaranteeing truth. Those stay in
  Python and tests.

## 8. Guardrails

| Check | How | On failure |
|-------|-----|-----------|
| Schema | Pydantic validation of outline and sections | Retry with errors fed back, then mark failed |
| Placeholders | Every `[[kpi:KEY]]` resolves in the `KPIStore` | Regenerate the section |
| Digits | No digits outside placeholders | Regenerate, else flag |
| Evidence | Every cited id exists in the payload | Flag the claim |
| Support | Non-method claims cite something; low-support aspects not headlined | Flag the claim |
| Scope | No causal wording | Rewrite once, else flag |
| Export | Required sections present, file written | Show which format failed, keep the preview |

Automatic checks catch numeric and referencing errors. They cannot prove every interpretation is true,
so flagged claims are shown to the user and the verification summary says so.

## 9. Features

**F1: Claim-to-evidence viewer.** In the preview, each claim renders as a paragraph or bullet with a
verification badge and an "Evidence" expander. Opening it shows the KPI values behind the claim and a
table of the cited reviews: review id, rating, sentiment, and the redacted snippet with the matched
keyword highlighted. A header shows "N of M claims verified, K flagged" from `VerificationSummary`.
Exports include an appendix mapping claim id to evidence ids and review ids. The viewer only ever shows
redacted text.

**F3: Aspect priority matrix.** A sortable table plus a scatter chart (see section 5) in the preview, a
static PNG in PDF/DOCX, and a narrated `aspect_priority` section in the report. Low-support aspects are
greyed out and excluded from quadrants. A footnote states that rating impact is an association.

## 10. Privacy and language handling (C7, C9)

- Redaction regexes: email, phone (including Indian formats), URL, social handle, replaced by
  `[EMAIL]`, `[PHONE]`, `[URL]`, `[HANDLE]`. Cases are in `tests/fixtures/pii_cases.json`.
  Regex does not catch personal names; spaCy NER is a later option.
- The UI states when review snippets are sent to an external provider.
- Language is detected per review with a fixed seed. Non-English rows are excluded from sentiment by
  default (`EXCLUDE_NON_ENGLISH`) and counted in the dataset summary and warnings.
- Logs hold stage, duration, model and counts, not raw review text.

## 11. Reproducibility (C8)

Each run writes a `RunManifest`: dataset hash, column mapping, filters, sentiment and LLM identifiers,
prompt version, thresholds, seeds and package versions. Identical evidence and prompts hit the cache, so
repeat runs and demos are stable and free.

## 12. Testing (C10)

- Contracts: `tests/test_contracts.py` (provided).
- Fixtures: `tests/test_fixture_expectations.py` (provided) protects the 20-row hand-checkable dataset.
- Ingestion, cleaning, PII, KPIs, aspects, priority: exact-match tests on the fixtures.
- LLM layer: LangChain fake chat models returning valid, malformed and wrong-number output. Test
  retries, schema failures, injected bad numbers, unknown ids, missing sections.
- Guardrails: deliberately broken reports must be flagged.
- Exports: generate each format and check that the sections exist.
- Usability: a teammate completes upload to export with no help.

## 13. Errors and recovery

Unsupported type: list accepted formats. Missing columns: offer mapping. Invalid ratings: flag rows and
apply the documented rule. No usable text: stop before sentiment. Sentiment failure: report the stage,
never default labels. LLM timeout or rate limit: bounded retries with backoff, then a clear failure.
Malformed output: validate and retry within limits. Guardrail failure: regenerate or flag, never silently
export a known-invalid report. Export failure: keep the preview, name the failed format.

## 14. Limits

Prototype caps: `MAX_UPLOAD_MB` and `MAX_ROWS` in `.env.example`. Batch processing only; background jobs,
persistent storage and clustering are later options. Free LLM tiers have rate limits and small local
models write less fluently, which is why generation is section by section.

## 15. Build order

A scaffold and sample data. B ingestion. C cleaning, language, PII. D sentiment. E analytics, aspects,
priority. F evidence. G LLM layer. H guardrails. I orchestrator and manifest. J UI with F1 and F3.
K exports and final validation. Prompts for each are in `docs/PHASE_PROMPTS.md`.
