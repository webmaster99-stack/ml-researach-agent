# Research Landscape Agent

Given an ML topic (e.g. "RAG"), produces a research landscape instead of a
flat paper list: themes, an ordered reading path, per-paper cards, and real
citation relationships. See `research-landscape-plan.md` for the full spec
and `DECISIONS.md` for choices made while building it.

Status: milestone M5 (app and persistence) complete: results are saved to SQLite (versioned per topic), stages can be re-run with `--from-stage`, a topic can be refreshed (only new papers are rated/extracted), and there is a Streamlit UI (`uv run streamlit run app/streamlit_app.py`).

Earlier, at M4: `landscape run "<topic>"` works
end-to-end with arXiv + Semantic Scholar + OpenAlex retrieval (deduped,
enriched, citation-snowballed), a full rank pipeline (embedding pre-filter,
LLM re-rank, weighted scoring, quota-based selection to ~30 papers),
extraction, and synthesis (themes, an overview, an ordered reading path with
prerequisites, and real citation edges, with grounding checks on every
LLM-emitted paper id), and writes a Markdown landscape to `./output/`.
`landscape eval` reports candidate- and selected-stage recall against the
gold lists, cost and runtime for the 3 fixed eval topics; `landscape eval
--grounding` also spot-checks 10 extractions per topic against their
abstracts with a cheap LLM judge.

## Setup

```
uv sync
cp .env.example .env   # fill in OPENAI_API_KEY at minimum

uv run streamlit run app/streamlit_app.py   # the app
uv run landscape run "RAG"                  # or the CLI
```

## Development

```
uv run pytest      # tests never call OpenAI or any live API
uv run ruff check .
uv run ruff format --check .
```

A full README (architecture diagram, demo, cost/eval results) lands at
milestone M6.
