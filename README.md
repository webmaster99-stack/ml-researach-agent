# Research Landscape Agent

Given an ML topic (e.g. "RAG"), produces a research landscape instead of a
flat paper list: themes, an ordered reading path, per-paper cards, and real
citation relationships. See `research-landscape-plan.md` for the full spec
and `DECISIONS.md` for choices made while building it.

Status: milestone M2 (retrieval) complete. `landscape run "<topic>"` works
end-to-end with arXiv + Semantic Scholar + OpenAlex retrieval (deduped,
enriched, citation-snowballed) and writes a Markdown landscape to
`./output/`. `uv run python -m eval.run_eval` reports candidate-stage
recall against the gold lists; the full `landscape eval` CLI command (with
selected-stage recall) is not implemented yet (lands in M3).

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
