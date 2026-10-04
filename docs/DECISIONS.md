# Decisions

Fill in or change anything marked **CHECK**. The agent should treat this file as settled.

| Decision | Choice | Why | Alternatives |
|----------|--------|-----|--------------|
| Python | 3.11 or 3.12 | Broad library support | |
| UI | Streamlit only | Fast for a prototype | React + FastAPI later |
| Dev data | `data/sample_reviews.csv` (synthetic, generated) and `tests/fixtures/mini_reviews.csv` | Works offline, includes dirty rows | |
| Demo data (**CHECK**) | One real, openly licensed review dataset, one product category, at most 5,000 rows | Credible demo. Check the licence on the dataset page before publishing anything | Amazon Reviews 2023 (McAuley Lab, Hugging Face), Amazon Fine Food Reviews (Kaggle) |
| Sentiment | `cardiffnlp/twitter-roberta-base-sentiment-latest`, VADER fallback | Free, 3-class, CPU-friendly | Other Hugging Face models; benchmark on your gold set and switch if better |
| Sentiment source | Review text only, never ratings | Avoids circular comparisons | |
| Gold set | 200-300 hand-labelled reviews in `data/gold/` | Honest evaluation | |
| Aspects | Lexicon plus clause-level sentiment | Deterministic, free, explainable | Embeddings and clustering in backlog |
| Support rule | `max(5, ceil(1% of accepted reviews))` mentions, Wilson 95% intervals | Prevents overclaiming | |
| Priority threshold | High negative share at 25% or more; high frequency at or above the median | Simple and explainable | Tune on real data |
| LLM default (**CHECK**) | Ollama with `llama3.1:8b` | Free, local, private | Groq or Gemini free tiers via `.env`; verify current model names |
| LLM output parsing | `PydanticOutputParser` plus up to 2 retries | Works with small models | Native structured output if the chosen model supports it reliably |
| Language | `langdetect`, exclude non-English by default | Sentiment model is English | Multilingual model later |
| Charts | Plotly in the UI, Matplotlib in exports | Interactive plus static | Matplotlib only if short on time |
| Export | `python-docx`, ReportLab, Markdown | All free, pure Python | WeasyPrint needs system libraries |
| Limits | 10 MB upload, 20,000 rows | Keeps a laptop responsive | |
| Caching | Hash-keyed JSON files in `.cache/` | No extra service | |
| Logging | `logging`, no raw review text | Privacy | |

## Clarifications

1. **Python Version**: Target Python 3.12 (`.venv` rebuilt with 3.12).
2. **No-Digits Rule & Text KPIs**: Applies only to claim text written by the LLM. Section titles, fixed app text, and tables are not checked. Any date, date range, or model name that must appear in claim text must come from a text KPI placeholder (unit `"text"`), such as `dataset.date_start`, `dataset.date_end`, and `method.sentiment_model`. Digits inside placeholders are permitted.
3. **Settled CHECK Items**:
   - **LLM**: Ollama with `llama3.1:8b` (installed and tested).
   - **Demo Dataset**: Use `data/sample_reviews.csv` for now; a real dataset will be chosen before Phase 10.
4. **Priority Matrix Median & Edge Cases**:
   - With an even number of eligible aspects, use the mean of the two middle values.
   - If all values are equal, all count as high frequency.
   - With fewer than two eligible aspects, show no quadrants, only the table with an explanatory note.
5. **Clause Splitting Rules**:
   - Split on `.`, `!`, `?`, `;`, `:`, newlines, spaced dashes, and contrast words from the architecture document (`but`, `however`, `although`, `though`, `whereas`).
   - Do not split on decimal points (e.g. `4.5`).
