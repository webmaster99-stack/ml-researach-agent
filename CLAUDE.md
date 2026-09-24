# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project status

**M4 (synthesis) complete.** `research-landscape-plan.md` is the authoritative spec — read it in full before doing any implementation work; it is more detailed than this summary and should be treated as the source of truth if the two ever disagree. `DECISIONS.md` records every "decide the simplest thing" call made so far, including exact model choices and prices, and every scope deferral — check it before assuming a detail not in this file or the spec.

The spec explicitly tells the coding agent to build **milestone by milestone** (see its §9 table: M0 setup → M1 thin end-to-end → M2 retrieval → M3 ranking → M4 synthesis → M5 app/persistence → M6 portfolio polish → M7 stretch graph view). At the end of each milestone the project must run end-to-end with all tests passing, and Claude must stop and summarize what was built before continuing to the next milestone — don't chain multiple milestones together in one uninterrupted pass. Where the spec says "decide", pick the simplest option and record it in `DECISIONS.md`.

Built so far (M0): `pyproject.toml`/`uv` scaffolding, `config.py` (settings, quotas, ranking weights, model prices), `cache.py` (disk cache for HTTP/LLM calls), `llm.py` (structured-output OpenAI wrapper with per-call cost tracking and a two-stage budget cap), CI, and `eval/gold/*.yaml`.

Built in M1: `models.py` (all seven spec §6 schemas, plain Pydantic for now — see DECISIONS.md), `ratelimit.py`, `sources/arxiv.py` (arXiv-only search, disk-cached, rate-limited, retried), `prompts/*.md` + a loader, and the full thin pipeline — `pipeline/expand.py`, `pipeline/retrieve.py` (arXiv-only, dedupe, no enrichment/snowballing yet), `pipeline/rank.py` (embedding pre-filter to top 20 only, no LLM re-rank/quotas yet), `pipeline/extract.py`, `pipeline/synthesize.py` (clustering + LLM theme labels, no reading path/overview/edges/grounding-retry yet), `pipeline/run.py` (orchestrator), and `export.py` (Markdown renderer). `landscape run "<topic>"` is wired up in `cli.py` and writes to `./output/<slug>.md`; `--from-stage` raises `NotImplementedError` (persistence lands in M5). Live-verified against the real arXiv + OpenAI APIs: `landscape run "RAG"` costs $0.0263 (target < $0.05).

Built in M2: `sources/semantic_scholar.py` (search + batch enrichment/snowball-reference client) and `sources/openalex.py` (search client; OpenAlex now requires a free API key, not the mailto polite pool the M0 `.env.example` assumed — see DECISIONS.md), a shared `sources/_http.py` retry helper for both, and a rewritten `pipeline/retrieve.py`: searches all three sources, dedupes/merges across them (id-based, then normalized-title fallback), enriches every candidate from S2's batch endpoint, and snowballs references cited by ≥3 of the top 10 preliminary-scored candidates. S2/OpenAlex failures (S2's unauthenticated pool 429s persistently in practice) degrade gracefully rather than crashing the run — arXiv stays the reliable backbone. `pipeline/run.py` and `cli.py`'s `run` command are wired through the new clients.

Built in M3: `pipeline/rank.py` rewritten to the full spec §5.3 pipeline — `embedding_prefilter()` (top ~60 by similarity boosted by citation count — a deliberate deviation from spec §5.3.1's literal cosine-only wording, chosen by the user after a live diagnostic showed pure similarity was cutting landmark high-citation papers like Stable Diffusion; see DECISIONS.md — plus always keeps snowballed papers ranking in the top 60% of the whole pool), `llm_rerank()` (LLM re-rank in batches of 10 via a new `prompts/rerank.md`, producing relevance/role/reason per paper, missing ratings default to `tangential`/0 rather than being dropped), `compute_final_scores()` (the weighted `RankedPaper.final_score`, with min-max normalized influence/recency — see DECISIONS.md for the normalization and missing-year fallback choices), and `select_with_quotas()` (foundational/recent/survey quotas, drops `tangential`, fills the rest by score, caps at `selection_max`). `pipeline/run.py` now calls `rank_papers()` instead of the old embedding-only `rank_by_embedding()`. `eval/run_eval.py`'s `report_eval()` runs expand → retrieve → rank (not extract/synthesize, to save budget) and reports candidate- *and* selected-stage recall, cost and runtime; `landscape eval` (cli.py) is wired up to it. Not yet built: `db.py`, the Streamlit app — those land in M5+.

Live-verified (2026-09-23), first clean-window run: selected-stage recall (rag/peft/diffusion) 30/22/30%, well under the 70% target for a diagnosed, structural reason — most gold papers were never found by retrieval at all (M2's territory), so no ranking-stage fix alone could close it. After the citation-boost fix above: 20/33/50% (net aggregate improvement, still short).

**Revisited M2 at the user's request** (see DECISIONS.md "Revisiting M2" for full detail) with three retrieval fixes, each diagnosed live before fixing: (1) `sources/arxiv.py` now also does a `ti:"{query}"` title-phrase search per query (arXiv's relevance ranking was burying old papers under later ones using the same broad terms — confirmed the original DPR/REALM/ColBERT papers don't appear in a plain `all:` search's top 30 at all, but do via `ti:`); (2) `prompts/expand.md` now explicitly asks for specific named methods (one per query item, never combined with "OR"/"AND" — an early test produced a literal-string `"REALM OR DPR OR ColBERT OR BM25"` query that would search for that nonsense phrase); (3) `retrieve.py`'s `_search_all_sources()` now round-robins across (query, source) result lists via a new `_round_robin()` instead of concatenating them — the worst bug of the three, diagnosed live: 2-3 generic queries alone produced 600+ raw candidates, pushing a *dedicated* "REALM" query's own top hit for the actual REALM paper down to position 455 of 505 deduped candidates, past the 200-cap truncation, even though it was that query's best result. Combined live verification: candidate recall 30/44/60% → 50/67/60%, selected recall 20/33/50% → **40/44/60%** — selected-stage recall roughly doubled in aggregate (28% → ~48% average) for $0.0334. rag/peft still short of 70%; diffusion is close. Remaining misses are named specifically in DECISIONS.md (RETRO/Atlas/HyDE; Adapters/Prompt-Tuning/Intrinsic-Dimensionality) rather than left as a vague gap.

Built in M4: `pipeline/synthesize.py` now produces the full spec §5.5 landscape via `synthesize_landscape()` — themes (KMeans + LLM labels; the LLM may flag a misplaced paper, which is moved to the next-closest cluster, never emptying a cluster), a cheap-tier overview, a strong-tier (`gpt-5-mini`) reading path with per-step `prerequisite_paper_ids` (a field added to `ReadingStep`), and citation `edges` from real S2 `reference_ids` only. Grounding check: any paper id in the reading-path output that isn't in the selected set triggers one regeneration (with the bad ids named in the prompt, so it isn't a cache replay), then invalid ids are dropped with a logged warning. `export.py` renders overview → reading path (grouped by track) → themes. `landscape eval --grounding` now runs the spec §10 spot-check (10 seeded-random extractions per topic, cheap LLM judge, pass rate; `eval/run_eval.py`'s `report_grounding()`). Live-verified 2026-09-23 on the 3 eval topics: $0.05/$0.05/$0.07 per topic, reading paths read well; edges verified on real data for diffusion only (171 links) because S2 429'd for RAG/LoRA (0 edges). Known open items (uneven theme quality, slow wall-clock, S2-dependent reproducibility) are listed in DECISIONS.md "M4 — Synthesis". The `--grounding` spot-check was run live 2026-09-24: 90% (9/10) on all three topics for $0.03 total; of the 3 failures, 1 was judge noise and 2 were mild real overclaims, none an invented number (see DECISIONS.md). Also 2026-09-24: `.env`, `.cache/` and the SQLite file are anchored to `config.REPO_ROOT` instead of the cwd, and `prompts/overview.md` was tightened (3 sentences, no theme-by-theme walk-through).

## What this project is

A personal, single-user Streamlit app: given an ML topic (e.g. "RAG"), it produces a **research landscape** — themes, an ordered reading path, per-paper cards (problem/method/results/contribution), and real citation relationships — instead of a flat paper list. The synthesis step is the product; retrieval/ranking/extraction exist to feed it good material.

## Commands

- `uv sync` — install/update the environment (dev group included by default).
- `uv run pytest` — run the test suite. Tests must never call OpenAI or any live API; source-client tests (`test_arxiv.py`, `test_semantic_scholar.py`, `test_openalex.py`) use `httpx.MockTransport` with inline fixture payloads rather than recorded files in `tests/fixtures/` (no such directory exists yet — revisit if fixtures grow unwieldy). Pipeline tests use a mocked OpenAI client (`MagicMock`) and mocked source clients, following the pattern in `tests/test_llm.py` / `tests/test_run_pipeline.py`.
- `uv run ruff check .` / `uv run ruff format --check .` — lint/format check (CI runs both). `research-landscape-plan.md` is excluded from formatting (`tool.ruff.extend-exclude`) since it's the spec doc, not code.
- `uv run landscape run "<topic>"` — runs the pipeline (arXiv + Semantic Scholar + OpenAlex retrieval, embedding pre-filter + LLM re-rank + weighted score + quota selection to ~30 papers, extraction, themes + overview + reading path + citation edges) and writes a Markdown landscape to `./output/<slug>.md`. `--from-stage <stage>` raises `NotImplementedError` until per-stage persistence lands in M5.
- `uv run landscape eval` — reports candidate-stage and selected-stage recall against the gold lists, cost and runtime for the 3 fixed eval topics (runs expand → retrieve → rank only, not extract/synthesize, to save budget). `--grounding` also runs the spec §10 grounding spot-check (10 seeded-random extractions per topic, cheap LLM judge, pass rate; adds ~$0.02).
- CI (`.github/workflows/ci.yml`): ruff check, ruff format check, then pytest, via `astral-sh/setup-uv`.

## Architecture (per the spec)

Fixed sequential pipeline, deliberately **no agent framework** (no LangChain/LangGraph) — plain, testable functions per stage:

```
topic → [1] expand → [2] retrieve → [3] rank → [4] extract → [5] synthesize → [6] persist → Streamlit UI
```

1. **expand** (`pipeline/expand.py`) — one LLM call, topic → 5–6 search queries.
2. **retrieve** (`pipeline/retrieve.py`, `sources/{arxiv,semantic_scholar,openalex}.py`) — search all three sources, dedupe (arXiv ID → DOI → normalized title), enrich via Semantic Scholar/OpenAlex, snowball citations from top candidates, cap at 200 candidates.
3. **rank** (`pipeline/rank.py`) — embedding pre-filter to ~60, LLM re-rank in batches of 10 (relevance/role/reason), weighted final score (`0.55·relevance + 0.30·influence + 0.15·recency`), quota-based selection to 20–40 papers.
4. **extract** (`pipeline/extract.py`) — one LLM call per paper, structured output, abstract-only, `"Not stated in abstract"` for anything not stated — never invent numbers. Cached by `paper_id` and reused across topics/runs.
5. **synthesize** (`pipeline/synthesize.py`) — cluster paper embeddings into 3–7 themes (LLM labels, doesn't invent structure), generate reading path (survey → foundational → per-theme tracks → recent advances) with a stronger model, citation edges from real Semantic Scholar data only (never LLM-generated), grounding check that every paper ID in LLM output exists in the selected set (regenerate once, then drop + warn).
6. **persist** — SQLModel over SQLite (must also work with Postgres via `DATABASE_URL`) → Streamlit UI.

### Cross-cutting principles (non-negotiable per spec §4)

- Each pipeline stage saves its output to the DB so any stage can be re-run alone without re-paying for earlier stages.
- Every external HTTP/LLM response is cached on disk, keyed by request — re-running the same topic must cost nothing.
- Citation relationships come only from real citation data, never from the LLM.
- All LLM output is validated against Pydantic schemas; on validation failure, retry once, then fail loudly.

### Budget constraint

Total OpenAI budget across dev + use is **$10** — protect it. Target < $0.10 per topic run, hard cap $0.25/run enforced in `llm.py` (`MAX_COST_PER_RUN_USD`), warn once cumulative spend passes $7. Use the cheapest mini/nano model for expand/rank/extract; a stronger model only for the reading-path synthesis call. Look up current OpenAI pricing before writing `config.py` and record model choices + prices in both `config.py` and `DECISIONS.md`.

### Data model

Core entities (spec §6): `Paper`, `RankedPaper`, `Extraction`, `Theme`, `ReadingStep`, `Landscape`, `Run` — `Paper`, `Landscape`, and `Run` are SQLModel tables; the rest are Pydantic schemas nested inside them. Canonical `paper_id` precedence: `arxiv:XXXX` > `doi:...` > `s2:...`.

### Evaluation

Gold lists of 8–10 must-include papers per test topic (RAG, LoRA/PEFT, diffusion models) live in `eval/gold/*.yaml`, matched to Semantic Scholar IDs at M0. `landscape eval` reports candidate-stage and selected-stage recall against gold (target ≥70% at selected stage), cost per run, and runtime. An on-demand `--grounding` flag spot-checks 10 random extractions per topic with a cheap LLM judge.

## Out of scope for v1

Full-text PDF parsing, multi-user accounts, a narrowing dialog for broad topics, non-OpenAI LLM providers, deployment to Vercel (Streamlit isn't supported there).
