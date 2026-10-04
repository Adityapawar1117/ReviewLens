# Customer Review Report Generator: starter kit

Everything you need to give an AI coding agent (Antigravity or similar) a clear, bounded job.
This kit contains documents, contracts, prompts, fixtures and sample data. It does **not** contain the
application code; the agent builds that phase by phase.

## What is inside

| Path | Purpose |
|------|---------|
| `AGENTS.md` | Rules the agent must follow. Put its content where Antigravity reads workspace rules |
| `docs/ARCHITECTURE.md` | Architecture v2.1 (10 improvements, claim-to-evidence viewer, priority matrix, free stack) |
| `docs/PROJECT_CONTEXT.md` | Condensed project context |
| `docs/DECISIONS.md` | Settled choices; items marked CHECK need your confirmation |
| `docs/PHASE_PROMPTS.md` | Kickoff prompt plus eleven phase prompts |
| `core/contracts.py`, `llm/schemas.py` | Pydantic data contracts (you own these) |
| `llm/prompts.py` | Stage 1 and Stage 2 prompt drafts and the system rules |
| `config/aspect_lexicon.yaml` | Aspect keywords for headphones; edit for other products |
| `tests/` | Contract tests, fixture tests, and `fixtures/` including a 20-row hand-checkable dataset |
| `data/sample_reviews.csv`, `scripts/make_sample_data.py` | 323 synthetic reviews with dirty rows, PII and a battery trend |
| `data/gold/README.md` | How to build your sentiment gold set |
| `.env.example`, `requirements.txt`, `pytest.ini`, `.gitignore` | Setup |
| `BACKLOG.md` | Ideas parked until the core works |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install pydantic pytest pyyaml pandas               # enough to run the provided tests
pytest -q                                               # 13 tests should pass
cp .env.example .env                                    # then edit
# Local free LLM (optional, recommended): install Ollama from ollama.com, then
ollama pull llama3.1:8b
```

Full dependencies (`pip install -r requirements.txt`) are only needed once the agent builds the
sentiment and LLM layers. PyTorch is large; the file explains the CPU-only install.

## How to start

1. `git init`, commit this kit, open the folder in Antigravity.
2. Paste the **Kickoff** prompt from `docs/PHASE_PROMPTS.md` and check the agent understood.
3. Run the phases in order, with the preamble each time. Review the diff and tests after every phase.
4. Before phase 3, hand-label a gold set (`data/gold/README.md`).

## Things to verify yourself

- Free-tier model names (`GROQ_MODEL`, `GEMINI_MODEL`) change; check the provider pages.
- Antigravity's rules location and filename may change; check its current docs.
- The licence of whichever real dataset you choose for the demo.
- Synthetic sample data is for development only; draw no real conclusions from it.
