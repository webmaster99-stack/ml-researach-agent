# Research Landscape Agent

Given an ML topic (e.g. "RAG"), produces a research landscape instead of a
flat paper list: themes, an ordered reading path, per-paper cards, and real
citation relationships. See `research-landscape-plan.md` for the full spec
and `DECISIONS.md` for choices made while building it.

Status: milestone M3 (ranking) complete. `landscape run "<topic>"` works
end-to-end with arXiv + Semantic Scholar + OpenAlex retrieval (deduped,
enriched, citation-snowballed), a full rank pipeline (embedding pre-filter,
LLM re-rank, weighted scoring, quota-based selection to ~30 papers),
extraction and simple clustering, and writes a Markdown landscape to
`./output/`. `landscape eval` reports candidate- and selected-stage recall
against the gold lists, cost and runtime for the 3 fixed eval topics.

## Setup

```
uv sync
cp .env.example .env   # fill in OPENAI_API_KEY at minimum
```

## Development

```
uv run pytest      # tests never call OpenAI or any live API
uv run ruff check .
uv run ruff format --check .
```

A full README (architecture diagram, demo, cost/eval results) lands at
milestone M6.
