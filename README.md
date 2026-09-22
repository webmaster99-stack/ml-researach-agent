# Research Landscape Agent

Given an ML topic (e.g. "RAG"), produces a research landscape instead of a
flat paper list: themes, an ordered reading path, per-paper cards, and real
citation relationships. See `research-landscape-plan.md` for the full spec
and `DECISIONS.md` for choices made while building it.

Status: milestone M0 (setup) in progress. `landscape run` / `landscape eval`
are not implemented yet.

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
