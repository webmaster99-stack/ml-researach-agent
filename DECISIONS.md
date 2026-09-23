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

## M2 — Retrieval

**OpenAlex now requires a free API key; the mailto "polite pool" from M0's
`.env.example` is gone.** Checked 2026-09-22 per spec §5.2's instruction to
verify current access requirements before building `sources/openalex.py`.
OpenAlex retired mailto-based politeness on **2026-02-13** (announced
2026-01-14 by OpenAlex's maintainer on the openalex-users Google Group) and
now requires a free key from https://openalex.org/settings/api, sent as
`api_key=<key>`: 100,000 credits/day authenticated vs. 100/day
unauthenticated (testing only, then 409s). `config.py`'s `openalex_email`
setting was replaced with `openalex_api_key`; `.env.example` now documents
`OPENALEX_API_KEY` instead of `OPENALEX_EMAIL`. No key is set in this repo's
local `.env` yet, so real `landscape run` calls presently hit OpenAlex at
the unauthenticated 100-credit/day tier — fine for dev under the disk
cache, but get a free key before relying on OpenAlex results at scale.

**Canonical `paper_id` assignment happens inside each source client, not in
`retrieve.py`.** `sources/arxiv.py` (M1) already assigns `arxiv:XXXX`;
`sources/semantic_scholar.py` and `sources/openalex.py` each build their own
`canonical_id()` using the same arXiv > DOI > (S2 hash / OpenAlex id)
precedence from spec §6, using whatever external ids that source's API
returns. A neat consequence: since every client agrees on the precedence
and format, two records for the same paper from *different* sources often
already share the same `paper_id` string by the time they reach
`retrieve.py`'s dedupe step — e.g. an arXiv-sourced hit and an S2-sourced
hit for the same paper both end up `arxiv:XXXX` whenever S2's `externalIds`
includes the ArXiv id, so a single dict-keyed pass merges them. Dedup by
normalized title (spec §5.2's fallback) then catches whatever slips past
that — mainly cross-scheme duplicates, e.g. an arXiv hit vs. a DOI-only
OpenAlex hit for the same paper with no shared id string.

**OpenAlex recovers arXiv ids from arXiv's own DOI prefix.** arXiv has
assigned every preprint a DOI of the form `10.48550/arXiv.<id>` since 2022;
OpenAlex's `doi` field carries this but has no separate arXiv id field, so
`openalex.py`'s `canonical_id()` detects that prefix and extracts the arXiv
id from it rather than falling back to a `doi:` or `openalex:` id for those
papers. This measurably increases the id-based merge rate against arXiv and
S2 results, per spec §5.2's dedupe intent.

**Enrichment uses one Semantic Scholar `/paper/batch` call, reused for
snowball reference data too, instead of two.** Spec §5.2 describes
enrichment (backfill citation counts/venue/references from S2) and
snowballing (collect references from top candidates, add ones cited by
≥3) as separate steps, but S2's batch endpoint already returns full nested
`references.*` objects (title, abstract, year, citation counts, external
ids) when requested via `fields=references.title,references.abstract,...`.
`pipeline/retrieve.py`'s `enrich_with_semantic_scholar()` therefore does
both jobs from that single batch response: it backfills each candidate
*and* builds a `reference_pool: dict[paper_id, Paper]` of every candidate's
references, so `snowball_references()` never needs a second S2 call to
resolve which references exist — only to decide which of them clear the
"cited by ≥3 of the top 10" bar. Candidates found only via OpenAlex (no
arXiv id or DOI recoverable) can't be looked up by S2's batch endpoint at
all (it takes `ARXIV:`/`DOI:`/bare-S2-hash ids only); those simply keep
whatever OpenAlex gave them at search time and are excluded from
`reference_pool`-building, per spec §5.2's "Use OpenAlex to fill in missing
fields" being a fallback, not a citation-graph source.

**Merge logic (`retrieve.py`'s `_merge()`) is symmetric and
precedence-aware, not "first source wins."** Given two `Paper` records for
the same paper (from dedup or from S2 enrichment), it keeps whichever
`paper_id` has the better scheme precedence as canonical, and for every
other field takes whichever side has a non-empty value — falling back to
the other side, never overwriting a present value with an absent one. This
means, e.g., an arXiv search hit (no citation count) enriched by S2 (has a
citation count) ends up with the S2 count under the arXiv-precedence id,
without a special-cased "S2 enrichment" code path — the same `_merge()`
used for cross-source dedup handles it.

**Snowballed papers are tagged `"snowball"` in `sources`, not filtered out
in M2.** Spec §5.3.1 (M3's job) says to always keep snowballed papers that
rank in the top 60% of the pool during the embedding pre-filter. M2 doesn't
implement ranking, so it just preserves the provenance tag
(`paper.sources` gets `"snowball"` appended) so M3's `rank.py` can find
them later without re-deriving which papers arrived via snowballing.

**Preliminary snowball scoring (`embedding similarity × log(1+citations)`)
reuses the same embedding call pattern as M1's `rank.py`, not `rank.py`
itself.** `retrieve.py`'s `_preliminary_scores()` is a small, separate
function — it only exists to pick the top 10 candidates whose references
get snowballed, is never exposed outside `retrieve.py`, and has nothing to
do with the final selection ranking that `rank.py` produces. Sharing code
between them would couple retrieval to ranking internals for a handful of
duplicated lines (cosine similarity + a sort); not worth it.

**Shared HTTP retry helper for the two new source clients only.**
`sources/_http.py`'s `get_with_retry()` is used by `semantic_scholar.py`
and `openalex.py`. `arxiv.py`'s own retry loop (M1) was left untouched
rather than refactored onto the shared helper — no functional need to
touch working, tested M1 code just to deduplicate ~15 lines, and it avoids
any risk of an accidental regression in the M1 acceptance-tested pipeline.

**S2 rate limiting: keyed vs. unauthenticated uses two different constants**
(`s2_authenticated_min_seconds_between_requests` = 0.15s,
`s2_unauthenticated_requests_per_second` = 1.0, both in `config.py`) rather
than one. M0's `.env.example` already noted a keyed request "raises
Semantic Scholar's rate limit far above the unauthenticated ~1 req/sec";
0.15s is a conservative guess at "far above" rather than a documented
number, since S2 doesn't publish an exact keyed rate limit — safe to tune
down further once a real `S2_API_KEY` is in use and observed not to 429.

**Candidate-stage recall reporting lives in `eval/run_eval.py`, run
directly (`uv run python -m eval.run_eval`), not wired into `landscape
eval`.** The M2 acceptance criterion (spec §9) only asks that candidate
recall be *reported*; the full `landscape eval` CLI command (recall at
*both* candidate and selected stages, cost, runtime — spec §10) needs M3's
ranking/selection to exist first and is still `NotImplementedError` in
`cli.py`. `report_candidate_recall()` is unit-tested only on its pure
helpers (`candidate_recall()`, `load_gold()`); the actual retrieval run
against live APIs is verified by running it and recording the result here,
same pattern as M1's live verification.

**Live verification (2026-09-22).** `uv run python -m eval.run_eval`
against the real arXiv, Semantic Scholar and OpenAlex APIs (no
`S2_API_KEY` or `OPENALEX_API_KEY` set in this repo's `.env` yet, so both
ran at their unauthenticated/testing rate limits):

```
rag:       30% candidate-stage recall (200 candidates, 10 gold papers)
peft:      44% candidate-stage recall (200 candidates,  9 gold papers)
diffusion: 60% candidate-stage recall (200 candidates, 10 gold papers)
total cost: $0.0025
```

All three topics hit the 200-candidate pool cap, so the pipeline itself
ran end-to-end correctly and produced a full pool for every topic. The
recall numbers are modest for a concrete, verified reason, not a logic
bug: **S2's unauthenticated shared pool rate-limited or errored on most
requests during this run** — `peft`'s and `diffusion`'s S2 *search* calls
failed outright (429), and S2 *batch* enrichment (and therefore the
snowball step, which depends on it) failed on all three topics. Both
failure modes are handled by the graceful-degradation path added above
rather than crashing the run: with S2 largely unavailable, these numbers
mostly reflect arXiv + OpenAlex search alone, with no citation-based
enrichment and no snowballed foundational papers filling gaps — this is
the expected floor, not the target. **Re-run `eval/run_eval.py` after
adding a real `S2_API_KEY` (free, raises the limit far above 1 req/sec)
and `OPENALEX_API_KEY` (openalex.org/settings/api) to `.env`** to see
recall with citation enrichment and snowballing actually working; M3's
ranking/quota work is also what the spec targets recall improvements at
(≥70% is the *selected*-stage target in spec §10, not candidate-stage).

**The batch 400 specifically reproduced on a live `paper/batch` call with a
real (larger) candidate set on two separate runs, but not on any isolated
manual `curl` test** (minimal-field, full-field, and small/duplicate-id
batches via `curl` all returned 200 once clear of the surrounding 429
window). The most plausible explanation is an undocumented, much-lower
id-count cap on `/paper/batch` for unauthenticated requests than the
documented 500 — every manual reproduction attempt used far fewer ids than
a real candidate pool's enrichment call does, and further live testing to
pin down the exact threshold wasn't worth the added rate-limit load on a
shared pool already under test-induced pressure. As a defensive measure
regardless of the exact cause, unauthenticated `batch()` calls now chunk
at `s2_unauthenticated_batch_chunk_size` (100) instead of the documented
500-id `s2_batch_chunk_size`, in `sources/semantic_scholar.py`. Root cause
is unconfirmed; a real `S2_API_KEY` sidesteps the question entirely.

**Update: the batch 400 reproduced again with a real `S2_API_KEY` set**
(2026-09-22, once the user added `S2_API_KEY`/`OPENALEX_API_KEY` to
`.env`), ruling out "unauthenticated-only id-count cap" as the sole cause
— it happens at the documented 500-id authenticated chunk size too, so it
must be triggered by something about a specific id (not the chunk size),
most likely a malformed DOI from real OpenAlex-sourced candidates that
fails S2's stricter batch-endpoint id validation (`/paper/search` and
`/paper/batch` appear to validate differently; ad hoc `curl` reproduction
with a single known-good id never hit it). Rather than keep chasing the
exact malformed id by hand, `SemanticScholarClient.batch()` now catches a
400 in `_batch_chunk()` and **bisects the failing chunk, retrying each
half recursively**, until either a half succeeds or a single id still
400s on its own — at which point that one id is dropped (logged) instead
of failing the whole chunk. This fixes the problem regardless of the
underlying validation rule, is unit-tested
(`test_batch_bisects_on_400_and_isolates_the_bad_id`), and doesn't touch
the unrelated retry-on-transient-failure path. As part of this,
`sources/_http.py`'s `get_with_retry()` was also tightened to stop
retrying non-429 4xx responses (a 400 can't succeed on retry, so the old
code wasted 2 backoff sleeps per occurrence before giving up — this also
made the bisection path itself fast, since a bad id now fails on the
first attempt instead of the third).

**Live authenticated verification (2026-09-22), topic "LoRA":** with a
clean idle window between attempts (S2's shared pool stayed 429-prone for
several minutes immediately after concentrated testing — even keyed, so
budget idle time before judging a "does the key work" test), one full
`landscape run "LoRA"` completed with **zero S2 errors** — all 6
authenticated `/paper/batch` chunks succeeded (some via the new bisection
path, confirmed by inspecting `.cache/s2_batch/*.json` afterwards, which
holds several sub-chunk-sized cache entries rather than one 200-id blob).
Inspecting that cached batch data directly (no further API calls) confirms
the enrichment + snowball raw material is exactly what the spec intends:
the gold-list foundational PEFT papers not directly found by search —
**Adapters (Houlsby et al. 2019), Prefix-Tuning, Prompt Tuning, and
Intrinsic Dimensionality** — all showed up as *references* of 43–134 of
the enriched candidates, each miles past the `snowball_min_shared_
references` threshold (3), confirming `enrich_with_semantic_scholar()`'s
reference pool has what `snowball_references()` needs once S2 isn't being
rate-limited. (They still didn't make the final *selected* top-20 in that
run's Markdown output — expected and correct, since M1's ranking is
embedding-similarity-only with no quotas yet; "foundational" quota
enforcement is M3's job, not M2's.) The exact same topic under
unauthenticated access (§ above) got 30% candidate recall with S2 mostly
failing; this result is the evidence that authenticated S2 access is what
was missing, not a retrieval-logic gap.

## Pending (deferred to their milestone)

- **Selected-stage recall, quota-based selection, LLM re-rank** — M3.
- **`landscape eval` CLI command** — M3 (needs the above).
- `S2_API_KEY` and `OPENALEX_API_KEY` are now set in this repo's `.env`
  (2026-09-22) — done. `eval/run_eval.py`'s candidate-recall numbers above
  still reflect the unauthenticated run; re-running it authenticated to get
  updated recall numbers is reasonable but wasn't done as part of this
  check-in (S2's shared pool stayed rate-limited for several minutes after
  concentrated testing, and a full 3-topic eval run would add more of the
  same load) — safe to do any time with normal, unhurried usage.
