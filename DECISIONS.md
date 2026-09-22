# Decisions

Record of "decide the simplest thing that works" calls made while building
against `research-landscape-plan.md`, in milestone order.

## M0 — Setup

**Package manager: `uv`.** Specified in the plan (§3). Project created with
`uv init --lib`, Python 3.12 pinned via `.python-version`.

**No agent framework.** Specified in the plan (§3) as a deliberate choice —
the pipeline is a fixed sequence of plain, testable functions instead of
LangChain/LangGraph, so each stage stays independently testable and cheap to
re-run.

**CLI framework: `click`.** Not specified in the plan beyond the command
shapes (`landscape run "<topic>"`, `landscape eval`, `--from-stage`). Chose
`click` over bare `argparse` for its subcommand grouping (`@main.command()`),
since the CLI needs `run` and `eval` as separate subcommands with their own
options.

**Model choices and prices**, looked up from
https://developers.openai.com/api/docs/pricing (Standard tier, per 1M
tokens) on 2026-09-21:

| Role | Model | Input | Output |
|---|---|---|---|
| Cheap (expand, rank, extract) | `gpt-5-nano` | $0.05 | $0.40 |
| Strong (reading path only) | `gpt-5-mini` | $0.25 | $2.00 |
| Embeddings | `text-embedding-3-small` | $0.02 | n/a |

`gpt-5-nano` was chosen over the newer `gpt-5.4-nano` ($0.20 in / $1.25 out)
because it's cheaper and still listed as currently available — the spec
prioritizes cost over recency for the cheap tier. `gpt-5-mini` was chosen
over `gpt-5.4-mini` ($0.75 in / $4.50 out) for the same reason: it's a real
step up from the nano tier for the single reading-path call, at a third of
the cost. These are recorded as defaults in `config.py`; re-check pricing
periodically since it changes over time.

**Disk cache format.** Flat JSON files under `.cache/<namespace>/<sha256 of
key>.json`, where `namespace` is `"llm"`, `"embed"`, or (from M2) an HTTP
source name. Simple enough to inspect by hand during prompt iteration, and
requires no extra dependency.

**Budget enforcement in `llm.py`.** Two checks around every paid call: (1)
before calling the API, refuse if the run's tracked spend is already at or
over `MAX_COST_PER_RUN_USD`; (2) after the call, if the just-completed call's
actual cost pushes spend over the cap, raise — but only after caching the
result, so a paid-for response is never thrown away. `CostTracker` here is
per-process/per-run; the cross-run cumulative total and the $7 warning (spec
§7) will be tracked via the `Run` table once `db.py` exists (M1+).

**Structured output validation.** Uses the OpenAI SDK's
`chat.completions.parse` with a Pydantic `response_model`. On a refusal or an
unparsed response, retry once (same call); if the second attempt also fails,
raise `StructuredOutputError` — matches the "retry once, then fail loudly"
rule (spec §4).

**Gold list papers matched to Semantic Scholar IDs** (spec §10): see
`eval/gold/{rag,peft,diffusion}.yaml`, all 29 papers found and
year-verified. The unauthenticated `/paper/search` endpoint hit persistent
429s (shared public pool); adding `S2_API_KEY` to `.env` didn't fix
`/paper/search` specifically (still rate-limited, possibly a longer cooldown
on that endpoint from the earlier unauthenticated run), but the direct
`/paper/arXiv:{id}` lookup worked immediately once keyed. Since every gold
paper's arXiv ID is well known, switched to that: looked up each paper by
its arXiv ID and cross-checked the returned title/year against the expected
values rather than trusting a fuzzy match. One title "mismatch" is
cosmetic — S2's title for arXiv:2208.03299 omits the informal "Atlas:"
prefix; same paper. `paper_id` in the gold files uses the canonical
`arxiv:XXXX` scheme from spec §6 (not the raw S2 hash), since that's what
`retrieve.py` will assign the same paper once it's actually fetched;
`s2_paper_id` is kept alongside for provenance.

## Pending (deferred to their milestone)

- **OpenAlex access requirements** (spec §5.2: "check OpenAlex's current
  access requirements before building this client") — deferred to M2, when
  `sources/openalex.py` is actually written.
