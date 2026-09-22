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

## M1 — Thin end-to-end version

**`models.py` is plain Pydantic for now, not SQLModel tables.** Spec §6
marks `Paper`, `Landscape` and `Run` as SQLModel tables, but their list-typed
fields (`authors`, `reference_ids`, `edges`, etc.) need JSON columns and an
engine, and persistence isn't built until M5. Rather than half-wire a DB
schema now and revisit it at M5 anyway, all seven schemas are plain
`BaseModel`s; M5 adds `table=True` + JSON columns + `db.py` on top of the
same field definitions.

**M1's `rank.py` only does the embedding pre-filter (spec §5.3.1), capped at
the top 20** — the M1 acceptance criterion — instead of the full top ~60. It
returns `(Paper, score)` pairs, not `RankedPaper` records, since the fields
that make up a `RankedPaper` (`relevance`, `role`, `reason` from the LLM
re-rank; `final_score` from the weighted formula) don't exist until M3. `M1`
also skips quota-based selection (§5.3.4) entirely.

**M1's `retrieve.py` is arXiv-only, with no enrichment or snowballing.**
Snowballing (spec §5.2) needs a reference list, which only Semantic Scholar
provides; enrichment likewise needs S2/OpenAlex. Both land in M2. Dedup for
M1 is just arXiv ID then normalized title (the DOI step is moot with a
single arXiv-only source).

**M1's `synthesize.py` only clusters and labels themes.** Reading path,
overview, citation edges and the "regenerate once, then drop" grounding
retry (spec §5.5) all need data/calls M1 doesn't have yet (a stronger model
call, real citation edges, a full selected-paper grounding check) — they
land in M4. The one grounding-style check M1 *does* keep: an LLM-proposed
anchor paper id that isn't actually in its cluster is dropped and replaced
with the cluster's first paper, since that check is a few lines and keeps
output from citing papers that aren't there.

**Persistence and `--from-stage` are deferred to M5.** The non-negotiable
"each stage saves to the DB" principle (spec §4) is real, but M1's
acceptance criterion doesn't require it, and M5 is explicitly "app and
persistence." In the meantime `landscape run` re-runs the whole pipeline
every time, but every HTTP/LLM call is still disk-cached (spec §4's other
non-negotiable principle), so a repeat run of the same topic costs nothing.
`--from-stage` raises `NotImplementedError` rather than silently ignoring
the flag.

**Markdown export location: `./output/<slugified-topic>.md`**, gitignored.
No existing convention to follow here; picked the simplest thing that keeps
generated run artifacts out of the repo.

**arXiv client uses `https://export.arxiv.org` with `follow_redirects=True`
on the httpx client.** Discovered during the M1 live-verification run:
arXiv now 301-redirects the documented `http://export.arxiv.org` API URL to
`https`, and httpx doesn't follow redirects by default — an unmocked live
run failed on this while the mocked test suite (which never hits the real
redirect) passed. Fixed by using the `https` URL directly and still
following redirects for resilience against future ones.

**Live verification (2026-09-22).** `landscape run "RAG"` end-to-end against
the real arXiv and OpenAI APIs: 20 papers selected, 4 themes, cost
**$0.0263** — under the $0.05 M1 target and the $0.25 per-run cap. As
expected for an arXiv-only, embedding-only M1 (no citation-based influence
score, no snowballing), the selected set skewed recent and missed some
foundational classics (e.g. the original RAG/REALM papers) that M2's
Semantic Scholar enrichment and M3's ranking/quotas are meant to fix.

## Pending (deferred to their milestone)

- **OpenAlex access requirements** (spec §5.2: "check OpenAlex's current
  access requirements before building this client") — deferred to M2, when
  `sources/openalex.py` is actually written.
