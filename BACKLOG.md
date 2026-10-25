# Backlog (not in scope until the core pipeline and guardrail tests pass)

- Trend and anomaly detection (needs `review_date`): sentiment and aspect frequency over time, spike flags.
  `data/sample_reviews.csv` has a built-in rising battery-complaint trend to test against.
- Rating-text mismatch detector (5 stars with negative text and the reverse).
- Period or product comparison with Python-computed deltas, narrated by the LLM.
- Audience-specific report modes (executive, product team, support team) through different report rules.
- Grounded Q&A over reviews (embedding retrieval with citations).
- Suspicious review detection (near-duplicate bursts, odd rating spikes).
- Embedding-based theme discovery to complement the lexicon (`sentence-transformers`, free).
- Names redaction with spaCy NER.
- Multilingual sentiment model for non-English reviews.
- Interactive Plotly priority matrix with drill-down to the evidence viewer.
- Embedding-based sentiment as an alternative backend (e.g. `sentence-transformers`).
- Confidence calibration / Platt scaling on sentiment model outputs.
- Multi-language sentiment model for non-English reviews (extends Phase 3).
- Claim-count discrepancy review: `SECTION_PROMPT` in `llm/prompts.py` instructs 2–6 claims, while `ReportSection.claims` in `llm/schemas.py` enforces 1–8. Align prompt and schema constraints.
- [x] Phase 10 Report Exports: Implemented ReportLab PDF (`reporting/pdf.py`), python-docx (`reporting/docx.py`), and Markdown bundle (`reporting/markdown.py`) export engines with evidence appendices.
