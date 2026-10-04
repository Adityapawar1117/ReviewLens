# Phase prompts for Antigravity

Use one prompt per phase, in order. Paste the **Preamble** at the start of every phase. After each
phase: run `pytest -q`, read the diff, commit, then move on. Do not start a phase on a red test suite.

## Preamble (paste at the start of every phase)

> Read `AGENTS.md`, `docs/ARCHITECTURE.md` and `docs/DECISIONS.md`. Implement ONLY the phase below.
> First give me a short plan (files, functions, tests) and wait for my approval. Then implement,
> run `pytest -q`, and list the files you changed. Anything outside this phase goes to `BACKLOG.md`.
> Do not modify `core/contracts.py` or `llm/schemas.py` without asking me.

## Kickoff (before phase 0)

> Read `AGENTS.md`, `docs/PROJECT_CONTEXT.md`, `docs/ARCHITECTURE.md` and `docs/DECISIONS.md`. Do not
> write code yet. Summarize your understanding in ten lines, list any ambiguities or contradictions,
> and tell me which packages in `requirements.txt` you expect to be troublesome on a laptop. Wait for
> my answer.

## Phase 0: scaffold

> Create the folder structure from section 3 of the architecture doc with `__init__.py` files, empty
> modules containing docstrings and type signatures only, `config/settings.py` reading `.env` into a
> typed settings object (all keys from `.env.example`), a logging setup, and a working
> `pytest -q` that runs the provided tests. Do not implement any logic yet.

## Phase 1: ingestion

> Implement `ingestion/loader.py` (CSV and JSON arrays, size and row limits, clear errors),
> `validator.py` (rating numeric and between 1 and 5, empty text means no letters or digits),
> `schema_mapper.py` (auto-suggest column mapping, user override) and `language.py` (seeded
> `langdetect`, returns an ISO code or "unknown"). Use the files in `tests/fixtures/`: wrong_type.txt,
> missing_rating_column.csv, alt_column_names.csv, invalid_ratings.csv, malformed.json,
> reviews_array.json, mixed_language.csv. Expected: invalid_ratings has 3 valid and 4 invalid rows.

## Phase 2: preprocessing

> Implement `cleaner.py`, `deduplicator.py` (normalize case, whitespace and punctuation, keep the
> first occurrence, mark the others `duplicate`), `pii.py` (replace emails, phones, URLs and handles
> with [EMAIL], [PHONE], [URL], [HANDLE]) and `status_tracker.py`. Produce `ReviewRecord` objects
> with `review_text` redacted and `review_text_original` kept locally. Tests: `duplicates.csv`
> (2 duplicates), `empty_text.csv` (3 empty), and every case in `tests/fixtures/pii_cases.json`.

## Phase 3: sentiment

> Implement `sentiment/predict.py` with two backends behind one interface, `transformers` (model and
> batch size from settings, CPU) and `vader`, plus a way to inject a stub function for tests.
> Ratings must never be used. Implement `evaluator.py` producing precision, recall, F1 and a confusion
> matrix from a gold CSV (`review_id,review_text,gold_sentiment`). Unit tests use the stub and VADER
> only; no model downloads in tests.

## Phase 4: analytics and aspects

> Implement `ratings.py`, `sentiment_metrics.py`, `correlation.py`, `stats.py` (Wilson interval,
> support rule), `aspects.py` (clause splitting, lexicon matching as described in section 5, one
> polarity per review per aspect) and `priority.py` (rating impact, `priority_pct`, quadrants).
> Fill a `KPIStore` with the key naming from the architecture doc. Inject `gold_sentiment` from
> `mini_reviews.csv` as the sentiment source and assert exact equality with
> `tests/fixtures/expected_kpis.json` (tolerance 0.01 for percentages and intervals).

## Phase 5: evidence

> Implement `aggregation/evidence_builder.py`. Assign `EV0001...` ids in deterministic order, store
> redacted matched clauses, pick up to three examples per aspect and polarity (most confident first,
> ties by review id) and build an `EvidencePayload`. Tests: ids are stable across runs, every
> `example_evidence_ids` resolves, no raw (unredacted) text appears.

## Phase 6: LLM layer

> Implement `llm/factory.py` (Ollama, Groq, Gemini from settings, temperature 0), `chains.py`,
> `outline_generator.py` and `report_generator.py` using `prompts.py` and `schemas.py` as given.
> Parse with `PydanticOutputParser`, feed validation errors back on retry (max `LLM_MAX_RETRIES`),
> cache responses in `pipeline/cache.py`. Test with LangChain fake chat models: valid output,
> malformed JSON, missing section, unknown evidence id, retry then success, retry then failure.
> Check the current LangChain docs for import paths before writing code.

## Phase 7: guardrails

> Implement `guardrails/placeholders.py` (find and substitute `[[kpi:KEY]]` using `KPIValue.display()`),
> `metric_validator.py` (unknown keys, digits outside placeholders), `schema_validator.py` (required
> sections) and `factuality_checker.py` (unknown evidence ids, missing support, low-support aspects
> framed as major, causal wording). Return a `VerificationSummary`. Tests must inject a wrong number, a
> fake evidence id, a missing section and a causal sentence, and show each is flagged.

## Phase 8: orchestrator and manifest

> Implement `pipeline/orchestrator.py` with `run_pipeline(df, mapping, config, progress_cb)` returning
> a typed `PipelineResult` (evidence payload, outline, report, verification summary, manifest) and
> `pipeline/manifest.py`. No Streamlit imports. Test the full pipeline on `mini_reviews.csv` with the
> stub sentiment and a fake LLM.

## Phase 9: Streamlit UI (includes F1 and F3)

> Implement `app.py` and `reporting/preview.py`, `evidence_viewer.py`, `priority_chart.py`. Screens:
> upload, dataset preview with warnings, mapping and filters, sentiment preview, generation progress
> (`st.status`), report preview, export. Evidence viewer: each claim shows a verification badge and an
> expander with its KPI values and the cited reviews (redacted snippets, keyword highlighted); a header
> shows "N of M claims verified". Priority matrix: sortable table plus scatter chart with quadrants,
> low-support aspects greyed out, footnote that rating impact is an association. Keep all state in
> `st.session_state`; the UI calls only the orchestrator.

## Phase 10: exports and final validation

> Implement `markdown.py`, `docx.py` and `pdf.py`. Each includes all ten sections, the priority-matrix
> image, and an appendix mapping claim ids to evidence ids and review ids plus the verification
> summary. Add export tests that open each file and check the sections. Then update `README.md` with
> setup steps, run instructions, known limitations and measured results (sentiment F1 on the gold set,
> runtime and LLM calls on the sample dataset).
