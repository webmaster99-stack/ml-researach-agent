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
than one. **Update 2026-09-26: tuned to 1.1s, and S2 now backs off harder.**
A `landscape eval` run hit a 429 on batch enrichment (peft, which then ranked
without citation counts and dropped 44% -> 33% selected recall; the degraded
ranking was then cached, see the verification note below). The
key was verified valid (a garbage key gets 403; the real one gets 200) but still
429s intermittently even at 2.5s spacing, so 0.15s was clearly too fast for a
key that is documented at about 1 request/second. Changes: the keyed spacing is
1.1s (adds ~10-15s to a cold retrieval), and `get_with_retry` now takes
`initial_delay`/`max_delay` and honors a numeric `Retry-After` header. S2 calls
use 5 attempts starting at 2s (2+4+8+16 = 30s of waiting) instead of the shared
default of 3 attempts, ~3s. OpenAlex keeps the old defaults.

**Follow-up, 2026-09-27: `batch()` now keeps a succeeding chunk's results
when another chunk fails**, instead of the whole call raising and
`retrieve.py`'s `enrich_with_semantic_scholar()` discarding every chunk's
enrichment (which is what turned S2's earlier 429 into the degraded 33% peft
selected recall investigated above — that specific run had only one chunk, so
it made no practical difference there, but a real candidate pool spans several
chunks). `batch()` now catches `httpx.HTTPError` per chunk (`_batch_chunk`'s
own retries and 400-bisection already ran and gave up) and, on failure, logs a
warning and fills that chunk's ids with empty-dict placeholders — the same
shape `_batch_chunk` already used for a single id that 400s on its own — so
the list `batch()` returns stays positionally aligned with `ids` either way.
The failed chunk isn't cached (only a successful `_batch_chunk` call caches),
so a later run retries it fresh instead of replaying the failure.
`enrich_with_semantic_scholar`'s existing try/except around `s2_client.batch()`
is now mostly a defensive fallback rather than the common path: it only fires
for something `batch()` itself doesn't catch. Tests:
`test_batch_falls_back_to_placeholders_on_a_persistent_error_without_bisecting`
(renamed from the old "propagates" test, whose assumption this replaces) and a
new `test_batch_keeps_a_succeeding_chunks_results_when_another_chunk_fails`.
Not done: re-running the eval to see this land a concrete recall number back —
the peft 429 that motivated this had only one chunk, so there's no live
regression to point at; this is a robustness fix for pools large enough to
need multiple batch chunks, which the 3 eval topics' ~200-candidate pools
already are (chunked at 500 authenticated / 100 unauthenticated).

*Verification (2026-09-26).* Re-running `landscape eval` after the change showed
no 429s but the same 33% for peft at $0: that was the degraded run's ranking
replayed from the disk cache, so it proved nothing. A peft-only run against an
empty cache directory (fully cold, keyed S2 at the new spacing, no warnings,
$0.0156, 304s) gave **candidate 78% (7/9), selected 44% (4/9)**. So the
documented 44% selected recall holds, the 33% was a degraded cached run, and
candidate recall was 78% in that run. Found: LoRA,
AdaLoRA, QLoRA, DoRA. Missed: `arxiv:1902.00751`, `2012.13255`, `2101.00190`,
`2104.08691`, `2205.05638`. rag (50/40%) and diffusion (60/60%) were only
replayed from cache, not re-measured.

*Cache cleanup and the 78% vs 67% question (2026-09-26).* The shared `.cache/`
still held the degraded peft ranking, so I moved 12 peft entries to a
quarantine folder (not deleted): the 10 written by the degraded first re-run
(6 re-rank outputs, 2 S2 batches, 2 embedding batches) and 2 arxiv search
entries cached on 09-22 with 30 results each, where current code returns 50/55
because they predate the `ti:` title search. The S2/OpenAlex search entries
were left alone (they differ from the cold run by a paper or two of ordinary
live variation). A plain `landscape eval` afterwards gave **candidate 67%,
selected 44%** ($0.0142, 215s), so selected recall is confirmed, but the cold
run's 78% candidate recall did **not** reproduce: it depended on that run's
live S2/OpenAlex results containing one more gold paper. Treat peft candidate
recall as 67-78% (about one paper of run-to-run variation), not an improvement
from the S2 fix. The README states the range.

**Re-measured rag and diffusion cold, 2026-09-27** (same approach: a fresh
empty cache dir, live end-to-end, no shared-cache replay). rag came back
**candidate 50%, selected 40%**, matching the documented numbers exactly. Diffusion came
back **candidate 50%, selected 50%**, reproduced twice (once with a live S2
`search` 429 on the "Stable Diffusion" query that was skipped gracefully,
once — after a 90s cooldown — clean with no 429; both gave the identical
found/missed gold set), not the 60%/60% recorded above from the 09-23
"Revisiting M2" live verification. Checked whether this was peft's
stale-arxiv-cache cause: the shared `.cache/`'s diffusion `arxiv` entries do
include several 30-result entries next to fresh 40-60-result entries for the
*same* query+limit key — but that's arXiv's own search results shifting over
three days, not a code change (the cache key would differ if the query or
limit had changed), and it didn't affect gold recall either way (both
diffusion runs found the identical 5/10 gold papers regardless of that
variance). So diffusion's selected recall has genuinely drifted from 60% to
50% since the 09-23 measurement — most likely S2 citation counts (which feed
`final_score`) or the LLM re-rank output changing slightly over three days,
not a bug from this session's work. README and CLAUDE.md updated to 50%/50%.
Not investigated further: which specific gold paper dropped out, or whether
it's citation-count drift, re-rank sensitivity, or something else — not worth
another live run to pin down for a single-user portfolio project.

The original note follows. M0's `.env.example` already noted a keyed request "raises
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

## M3 — Ranking

**Relevance normalization is a plain `/10`, not min-max.** Spec §5.3.3 only
says `relevance_norm` without specifying how; since the LLM re-rank prompt
already constrains `relevance` to a fixed 0–10 scale (spec §5.3.2), dividing
by 10 is simplest and keeps the scale stable across runs/topics — unlike
min-max normalizing relevance within a pool, which would arbitrarily inflate
a weak pool's best paper to 1.0.

**`influence_norm` and `recency_norm` are min-max normalized across the
pre-filtered pool being scored (~60 papers), not globally.** The spec
doesn't say how to normalize these; a fixed global scale isn't meaningful
since citation counts and paper age vary hugely by topic and sub-field, so
normalizing relative to the current pool is the simplest way to make the
weighted sum comparable across topics. All-equal input (including
all-zero, e.g. a topic with no citation data at all) normalizes to a
neutral **0.5** for every paper on that dimension, rather than 0.0 or 1.0 —
so a dimension carrying no signal doesn't silently zero out or dominate the
weighted score.

**A paper with an unknown publication year gets raw `influence`/`recency`
of 0.0 (pre-normalization), not a default age.** `_age_years()` can't
compute an age without a year, and guessing one (e.g. "assume old") would
silently bias the score. A 0.0 raw score before normalization is the
simplest fallback that doesn't crash and doesn't fabricate a date; such
papers just don't get a boost on either dimension. In practice this should
be rare — arXiv/S2/OpenAlex all supply a year for the vast majority of
indexed papers.

**"Published in the last `recent_months` (18)" is approximated as
"published in the current calendar year or the previous one."** `Paper`
(spec §6) only stores a publication `year`, not month, so an exact 18-month
cutoff isn't computable from the data the pipeline has. `recent_cutoff_year
= now_year - ceil(recent_months / 12) + 1` gives a 2-calendar-year window,
the simplest year-level approximation of "last 18 months" — see
`select_with_quotas()` in `pipeline/rank.py`.

**A paper the LLM re-rank batch doesn't return a rating for defaults to
`relevance=0.0`, `role="tangential"`.** The model is asked to rate every
paper in a batch, but structured output isn't guaranteed to be complete;
rather than crash or silently drop the paper from scoring, it gets the
lowest-possible rating so `select_with_quotas()`'s "no tangential papers"
rule naturally excludes it instead of letting an unrated paper slip through
with an arbitrary or inflated score.

**`select_with_quotas()` doesn't need a separate "ensure survey minimum"
fallback.** Config already guarantees `survey_quota_max` (3) >=
`survey_quota_min` (1), so taking `surveys[:survey_quota_max]` always
satisfies the minimum whenever at least one survey exists in the eligible
pool; a fallback loop for this case would be unreachable dead code, so it
was left out.

**`landscape eval` runs expand -> retrieve -> rank only, not the full
pipeline (extract/synthesize).** Spec §10 asks for candidate- and
selected-stage recall, cost and runtime — all computable from paper ids
alone. Running extraction and synthesis too would add real LLM cost with no
eval signal, working against the "protect the $10 budget" principle (spec
§7); `eval/run_eval.py`'s `report_eval()` stops right after `rank_papers()`.

**`landscape eval --grounding` still raises `NotImplementedError`.** The
grounding spot-check (spec §10) needs `Extraction` data over the selected
papers, which `report_eval()` deliberately doesn't produce (see above) — it
pairs naturally with M4's synthesis/grounding-check work, so it's deferred
there rather than pulling extraction into M3's eval path just to support an
on-demand flag.

**`eval/run_eval.py` is imported from `cli.py` via a `sys.path` insert at
call time, not turned into an installed sub-package.** `eval/` intentionally
lives at the repo root alongside `src/` (spec §4's repository layout), not
inside the installed `landscape` package, so it isn't on `sys.path` when
`landscape` runs as an installed console script (confirmed empirically:
`uv run landscape --help` does not have the repo root on `sys.path`, unlike
`uv run python -c ...`, which does). The `eval` command inserts
`Path(__file__).resolve().parent.parent.parent` (the repo root, since
`cli.py` sits at `src/landscape/cli.py`) before importing, mirroring the
same pattern `tests/test_run_eval.py` already used for the same reason.

**Live verification #1 (2026-09-23, S2-degraded).** `uv run landscape eval`
end-to-end against the real arXiv, Semantic Scholar, OpenAlex and OpenAI
APIs:

```
rag:       candidate 20% (200 candidates) · selected 20% (30 selected, 10 gold) · $0.0094 · 233.4s
peft:      candidate 44% (200 candidates) · selected 22% (30 selected,  9 gold) · $0.0021 ·  66.0s
diffusion: candidate 60% (200 candidates) · selected 30% (30 selected, 10 gold) · $0.0112 · 265.6s
total cost: $0.0226
```

The ranking pipeline ran correctly end-to-end (every topic filled to exactly
`selection_target`/30, well within the $0.25 cap), but every Semantic
Scholar `/paper/search` and `/paper/batch` call 429'd for the whole run
(visible in stderr) despite `S2_API_KEY` being set and sent — the same
"shared pool stays rate-limited for several minutes after concentrated
testing, even keyed" phenomenon from M2's notes. No citation enrichment, no
snowballing that run.

**Live verification #2 (2026-09-23, clean window, ~1.5h later, no S2
errors).** Re-ran during a quiet window to isolate real ranking-logic
performance from infra noise:

```
rag:       candidate 30% · selected 30% (3/10 gold) · $0.0119 · 222.9s
peft:      candidate 44% · selected 22% (2/9 gold)  · $0.0079 · 162.2s
diffusion: candidate 60% · selected 30% (3/10 gold) · $0.0044 · 104.2s
```

Still well under the 70% target, and this time for a **real, precisely
diagnosed reason, not infra**: a scratch diagnostic script (embedding
pre-filter ranks for every gold paper found in each candidate pool) showed
gold papers split cleanly into two groups — comfortably inside the
embedding-pre-filter's top 60 (ranks 1–38), or far outside it (ranks
89–147) — with nothing in between, so a modest cutoff bump wouldn't help.
The far-outside group were landmark, massively-cited papers whose abstracts
are phrased more broadly than the topic/query text: **Stable Diffusion**
(27,491 citations, rank 94), **Diffusion Beats GANs** (13,029, rank 122),
**QLoRA** (5,679, rank 89), **DiT** (7,221, rank 147), **Few-Shot PEFT**
(1,464, rank 124) — all cut by the embedding pre-filter before the LLM
re-rank or the citation-aware final score ever saw them.

**Fix (2026-09-23, deliberate deviation from spec §5.3.1's literal
wording).** `embedding_prefilter()`'s cutoff score changed from plain
cosine similarity to `similarity * (1 + log(1 + citation_count))`
(`_prefilter_score()` in `pipeline/rank.py`) — the same shape as
`retrieve.py`'s existing snowball preliminary score, but with a `1 +`
so a paper with no citation data (typically a brand-new `recent_advance`
candidate) keeps its plain similarity score instead of being zeroed out;
only well-cited papers get boosted. Presented as an explicit choice to the
user (raise the cutoff a lot / blend citations in / leave as spec'd and
document) rather than decided unilaterally, since it's a documented spec
formula, not a "decide" placeholder — the user chose the citation blend.

**Live verification #3 (2026-09-23, same clean window, after the fix):**

```
rag:       candidate 30% · selected 20% (2/10 gold) · $0.0094 · 233.7s
peft:      candidate 44% · selected 33% (3/9 gold)  · $0.0099 · 229.1s
diffusion: candidate 60% · selected 50% (5/10 gold) · $0.0102 · 234.7s
total cost: $0.0295
```

Net improvement in aggregate (10/29 gold papers selected across all 3
topics, ~34%, vs. 8/29 ≈ 28% before the fix) — diffusion and peft both
picked up real landmark papers the fix targeted. rag went from 3/3 found-gold
selected to 2/3: traced with another scratch diagnostic to confirm it's
*not* a bug — Self-RAG (final_score 0.668, above the eventual 30th-place
cutoff of 0.647) lost its slot to `select_with_quotas()`'s foundational
quota reserving 8 slots for the highest-scoring *foundational*-role papers
regardless of their score relative to non-quota papers, exactly as spec
§5.3.4 intends ("about 25% foundational... fill remaining slots by final
score" — quotas trade pure score-rank for guaranteed category coverage by
design). This is expected quota behavior plus ordinary LLM re-rank
run-to-run variance (the top-60 set's membership shifted slightly under the
new pre-filter score, changing rerank batch composition), not a regression
from the fix.

**Conclusion: recall is still structurally capped well below 70% mainly by
candidate-stage (M2) gaps, not M3's ranking.** For all 3 topics, most gold
papers are simply never found by search or snowballing at all (e.g. DPR,
REALM, FiD, ColBERT, HyDE for RAG; Adapters, Prefix-Tuning, AdaLoRA for
PEFT) — no ranking-stage fix can select a paper that was never retrieved.
Closing the rest of the gap needs M2-level retrieval improvements — three
were made, revisiting M2, at the user's request; see below.

## Revisiting M2 — retrieval-recall fixes (2026-09-23)

Three concrete, diagnosed retrieval bugs/gaps were found and fixed, each
verified live before moving to the next.

**Fix 1 — `sources/arxiv.py` now issues a second, title-only phrase search
per query, merged with the existing broad search.** Root cause, verified
directly against the live arXiv API: arXiv's own relevance ranking buries
old, foundational papers under a flood of later papers using the same broad
terminology — a plain `all:` search for "Dense Passage Retrieval" doesn't
surface the original DPR paper anywhere in 30 results (out of ~130k total
hits), while `ti:"Dense Passage Retrieval"` (title field, exact phrase)
finds it at rank 9 of only 39 title matches. `ArxivClient.search()` now
fetches both `all:{query}` (unchanged) and `ti:"{query}"` (new) and merges
the unique results — purely additive, never removes a hit the old code
would have found. Confirmed live: this alone surfaces REALM (`ti:"REALM"`,
rank 12/30, previously not found by *any* source/query) and ColBERT
(`ti:"ColBERT"`, rank 18/30, same). `tests/test_arxiv.py` updated for the
now-2-calls-per-search behavior.

**Fix 2 — `prompts/expand.md` now explicitly asks for named methods, not
just descriptive phrases, one per query item.** The original prompt asked
for "well-known foundational terminology" but in practice the model
produced generic conceptual queries ('retriever-reader architecture',
'end-to-end training RAG') that named zero specific methods — none of
REALM/ColBERT/FiD/Prefix-Tuning ever got a matching query at all, so no
search-precision fix could have found them regardless. Rewrote the prompt
to explicitly request specific named methods/models "as they'd appear in a
paper title," and — after a first test produced a single combined query
`"REALM OR DPR OR ColBERT OR BM25"` that would search literally for that
nonsense string (arXiv partially tolerates unquoted boolean terms but S2
and OpenAlex do not; quoting it for the new `ti:` search in Fix 1 would
have made it actively wrong) — added an explicit instruction to never
combine methods with "OR"/"AND"/commas, one method per query item. Verified
live (gpt-5-nano, $0.0044 total for all 3 topics): RAG's queries now
include REALM, FiD, ColBERT as separate items; PEFT's include
`Prefix-tuning`. Not exhaustive (RETRO/Atlas/HyDE for RAG and
Adapters/Prompt-Tuning/Intrinsic-Dimensionality for PEFT still aren't named
— gpt-5-nano's own knowledge and a 5-6 query budget are the limits here)
and deliberately *not* hand-tuned further to memorize this specific gold
list, which would defeat the point of using it as an eval.

**Fix 3 (the big one) — `retrieve.py`'s `_search_all_sources()` now
round-robins across (query, source) result lists instead of concatenating
them.** Diagnosed live with a scratch script after Fixes 1-2 landed but
candidate recall for rag/peft didn't move: the old code fully exhausted
each query's arXiv+S2+OpenAlex results before moving to the next query, so
2-3 generic queries alone produced 600+ raw candidates before `_dedupe_
and_merge` and the 200-cap truncation ever got to a later, far more
specific query. Concretely: a dedicated `"REALM"` query found the actual
REALM paper as its own #1-ish hit, but by the time that query's results
were appended to the accumulated list, REALM landed at **position 455** of
505 deduped candidates — comfortably past the 200 cap, discarded before
ranking ever saw it. Same for ColBERT (position 295). `_round_robin()`
(new, using `itertools.zip_longest`) interleaves every (query, source)
list one result at a time, so every query gets a fair share of the 200-slot
budget before any single query can crowd out the others. `tests/
test_retrieve.py` needed no changes (single-query tests are order-invariant
here); `retrieve_candidates()`'s public behavior/signature is unchanged.

**Combined live verification (2026-09-23, same clean window, all 3 fixes
together):**

```
                candidate recall          selected recall
rag:        30% → 50%   (+20pp)       20% → 40%   (+20pp)
peft:       44% → 67%   (+23pp)       33% → 44%   (+11pp)
diffusion:  60% → 60%   (unchanged)   50% → 60%   (+10pp)
total cost: $0.0334 for all 3 topics
```

Selected-stage recall roughly doubled in aggregate since the first clean
run before any M3/retrieval fixes (28% → ~48% average), and diffusion is
now close to the 70% target. rag and peft are still short — remaining gaps
are concrete and named above (RETRO/Atlas/HyDE; Adapters/Prompt-Tuning/
Intrinsic-Dimensionality), not a vague "recall is low" finding, and would
need either a larger query budget than spec's "5-6", or a domain-specific
seed list, or accepting that a fixed-budget generic query expander won't
name literally everything a hand-curated gold list expects. Left here as a
well-documented, still-open item rather than chased indefinitely — every
fix so far has been verified against real data with a clear, reproducible
before/after, and diminishing returns are setting in per fix.

## M4 — Synthesis

**Misplaced papers are reassigned once, from the original centroids, with no
re-label.** Spec §5.5 says the LLM may flag a paper as misplaced and it gets
reassigned to its next-closest cluster. `theme_label.md` now asks for
`misplaced_paper_ids` in the same per-cluster call (no extra LLM call), told
to flag only clearly off-topic papers. `_reassign_misplaced()` moves each
flagged paper to the cluster whose centroid is most cosine-similar (excluding
its own), with centroids computed once from the original clustering so the
result doesn't depend on move order. Three guards: ids the LLM flagged that
aren't in that cluster are ignored; a move that would empty its source
cluster is skipped (a model flagging *every* paper can't delete a theme); and
if the moved paper was an anchor, the source's anchors are repaired. The
receiving theme is **not** re-labelled — its name/description were written
before the move, and a second labelling pass would cost extra calls for a
change of one paper.

**The overview is a cheap-tier call, not the strong tier.** Spec §5.5 only
specifies "a 1-paragraph summary", while §7 says to use the stronger model
"only for the reading-path call". It's summarising theme descriptions the
LLM already wrote (not the raw abstracts), which is an easy task for the
nano model, so it follows §7 literally.

**`ReadingStep` gains `prerequisite_paper_ids: list[str]`.** Spec §5.5 says
each step "lists its prerequisites", but the §6 `ReadingStep` starting point
has no field for it (`Extraction.prerequisites` are free-text *concepts*, not
papers). Chose paper ids of *earlier steps in the path* over concept strings:
it's actionable ("read X first"), and it puts a second class of LLM-emitted
paper ids under the grounding check instead of leaving free text unchecked.
Prerequisites that aren't earlier in the path (or are the step itself) are
dropped deterministically — a "prerequisite" placed later is meaningless.

**Grounding check: regenerate once *with feedback*, then drop + warn.**
Spec §5.5: every paper id in the LLM output must exist in the selected set;
regenerate once; if it still fails, drop the invalid reference and log a
warning. Covers step `paper_id`s *and* `prerequisite_paper_ids`. The
regenerate call appends a sentence to the prompt naming the bad ids — this
isn't just a nicety: `llm.py` caches by prompt, so re-sending the identical
prompt would replay the cached bad answer and "regenerate" would silently be
a no-op. Dropping an invalid *step* removes it from the path (remaining
steps are renumbered); dropping an invalid *prerequisite* just removes that
one link. Warnings go through `logging` (`landscape.pipeline.synthesize`),
matching how `retrieve.py` reports degraded sources; they are not persisted
on the `Landscape`.

**Track and `order` are repaired deterministically instead of triggering a
regeneration.** These are not paper ids, so §5.5's grounding rule doesn't
cover them, and a strong-tier retry is the most expensive call in the
pipeline. `order` is the step's position (the model's own numbering is never
used); a track that differs from "Start here" / "Foundations" / "Recent" / a
theme name only by case is normalised; anything else falls back to the
paper's own theme name; a paper listed twice keeps its first step.

**The reading path doesn't have to include every paper.** Spec §5.5 lays out
"1 survey → foundational → a short track per theme → 2-3 recent", i.e. a
curated path, not a full ordering. The prompt says leaving out low-value
papers is fine. Every selected paper still appears in its theme section of the
export, so nothing is lost.

**Edges come only from `Paper.reference_ids` (Semantic Scholar).**
`build_edges()` emits `(citing, cited)` for each selected paper's references
that are also selected (deduped, no self-loops). A selected paper with no S2
reference data (found only via arXiv/OpenAlex, or S2 rate-limited during
retrieval) contributes no outgoing edges, so the edge count is a lower bound
under S2 degradation, never an overcount.

**`--grounding` (spec §10) is implemented here.** `report_eval()` now also
returns each topic's selected `Paper`s so `report_grounding()` reuses them
instead of running retrieve/rank a second time. For each topic it samples 10
selected papers, extracts them (through the normal cached `extract_paper`, so
the extractions are reusable by real runs), and asks the cheap model "is
every claim supported by the abstract?" (`prompts/grounding_judge.md`,
structured `supported` + `unsupported_claims`). The sample is seeded
(`random.Random(0)`) so a re-run judges the same papers and is served from
the disk cache for free; the trade-off is that it always checks the same 10
per topic (change `seed` for a fresh sample). A judge this small is
lenient/noisy, so treat the pass rate as a smoke test, not a proof.

**Live verification (2026-09-23), `landscape run` on the 3 eval topics,
against the real OpenAI/arXiv/S2/OpenAlex APIs** (retrieval/rank were mostly
disk-cached from M3; extraction of newly selected papers, theme labels,
overview and the `gpt-5-mini` reading path were paid):

```
                 papers  themes  reading-path steps  edges  cost
RAG                30       3            18             0    $0.0511
LoRA / PEFT        30       5            21             0    $0.0463
diffusion models   30       3            21           171    $0.0663
```

All three under the $0.10 target and $0.25 cap (themes and steps counted
from the export's headings/numbered items). By hand, the reading paths read well: the survey
first, then the foundational papers (REALM + the original RAG paper; LoRA +
the unified-PEFT papers; DDPM/DDIM/Latent Diffusion), then one track per
theme, then recent work, with every "read first" prerequisite pointing at an
earlier step and every id grounded (no regeneration was needed in these
runs, as far as the warnings on stderr show).

**Edges are verified on real data for diffusion only.** RAG and LoRA got `0
citation links` because Semantic Scholar's batch enrichment 429'd during
retrieval, so no selected paper had reference data (`build_edges()` degrades
to "no edges", as designed — see above). Diffusion's enrichment succeeded and
produced 171 edges. Offline re-check from the cached S2 batch responses
(29 of the 30 selected papers found in the cache): 160 edges recomputed,
the ~11 difference presumably belonging to the one selected paper not in the
cache (a survey), not confirmed; within-set most-cited papers are DDPM (26),
Diffusion Beats GANs (23), Latent Diffusion (19), DDIM (19), Improved DDPM
(15); 2 of 160 edges point at a *newer* paper (a 2022 survey citing 2023
ControlNet, DPM-Solver++ citing Stable Video Diffusion), which comes from
S2's reference data, not the LLM — likely preprint-revision dating, not
checked. **Still open:** re-run RAG and LoRA in a quiet S2 window to see
non-zero edges there too.

**Known weaknesses, not fixed in M4:**
- *The overview was weak* in all three exports (fixed, see "Overview prompt
  tightened" below).
- *Theme quality varies:* RAG produced only 3 themes, one oddly named
  ("Retrieval-Augmented Language Models (RAG)"), and a "Surveys & Benchmarks"
  theme that lumps domain surveys (education, healthcare) with general ones.
  This is clustering (`min_theme_clusters` = 3, silhouette choice), not the
  labeling step.
- *"Re-running the same topic costs nothing" is only true if retrieval is
  identical.* A re-run of diffusion missed the S2 batch cache (a different
  candidate set changes the batch request key) and went to the live API,
  which 429'd. The LLM/embedding caches stay valid, but retrieval isn't
  fully reproducible under S2 degradation. M5's persistence (saving the
  candidate set per stage) is the real fix.
- *Wall-clock time is long:* ~16 min (RAG), ~12 min (LoRA), ~40 min
  (diffusion, including a ~10-min stretch with no LLM cache writes that
  resolved by itself; cause not identified — plausibly OpenAI-side
  latency). Nano/mini calls took ~25 s each; `run_pipeline` has no progress
  output yet (progress callbacks are M5).
- `LLMClient` uses the OpenAI SDK's default request timeout/retries; a hung
  request can block for many minutes. Worth setting an explicit timeout.
- Cosmetic: `landscape run`'s summary line prints a garbled "—" on a
  Windows cp1252 console (pre-existing, M1).

**Overview prompt tightened (2026-09-24).** The M4 live exports' overviews
were 111-161-word run-ons that walked the theme descriptions one by one.
Rewrote `prompts/overview.md` in three passes, each checked by regenerating
only the overview for all 3 topics from the real theme names/descriptions in
the exports (identical inputs to `write_overview`; ~$0.005 per pass, no
re-run of retrieval): (1) 3-4 sentences / ~90 words, don't enumerate themes,
banned "theme/cluster/strand/another/a third" stepping; result was shorter
but ended in generic filler ("a newcomer will see how..."). (2) Required a
concrete "how the directions connect" closing sentence — this **made it worse
in a different way**: the nano model invented causal links the themes never
state (e.g. "faster solvers enable tighter feedback and more precise edits").
(3) Final: 3 sentences / ~80 words; sentence 2 describes one or two
directions in its own words (no copying theme names, no lists); sentence 3
states only relationships the themes actually state, else the shared
problem — "never invent a causal link"; no addressing the reader. Result:
67-78 words, exactly 3 sentences, synthesized rather than enumerated, and on
a manual read the closing sentences state shared goals rather than
invented mechanisms. Not guaranteed faithful — a nano model can still
embellish; the check was a read-through against the theme text, not an
automated one. The exports already in `output/` still contain the old
overviews until those topics are re-run.

**`.env`, the disk cache and the SQLite file are anchored to the repo root
(2026-09-24).** Found while checking API-key loading: `config.py`'s
`env_file=".env"`, `cache.py`'s `Path(".cache")` and the
`sqlite:///./landscape.db` default were all resolved against the *current
directory*, so running from anywhere but the repo root silently loaded all
three API keys as `""` (S2/OpenAlex quietly fell back to unauthenticated;
OpenAI failed with a confusing "Missing credentials"), split the disk cache
in two, and would have created a second DB. `config.REPO_ROOT` (two levels up
from `config.py`, falling back to the cwd if there's no `pyproject.toml`
there, e.g. a non-editable install) now anchors all three. The gotcha for the
DB: the real `.env` sets `DATABASE_URL=sqlite:///./landscape.db` (copied from
`.env.example`), which overrides the code default, so anchoring only the
default would have changed nothing. A `field_validator` (with
`validate_default=True`, since pydantic skips validators on defaults
otherwise) resolves *relative* sqlite paths against `REPO_ROOT` whatever their
source, and leaves absolute paths, `:memory:` and non-sqlite (Postgres) URLs
alone. Verified from C:/Users/ilian and C:/Windows: all 3 keys load, the cache
dir and DB path resolve to the repo, and SQLAlchemy parses/connects to the
anchored URL even with the spaces in `VS Code Projects`. Deliberately *not*
changed: `./output/` (the Markdown export dir, `export.py`/`cli.py`). It's an
output location the user may want relative to where they run the command,
and it wasn't one of the config/state paths at issue.

**Live `--grounding` spot-check (2026-09-24).** `uv run landscape eval
--grounding`, real APIs, total **$0.0301** (recall pass + 30 extractions/30
judge calls). Recall reproduced the post-"Revisiting M2" numbers exactly
(candidate 50/67/60%, selected 40/44/60% for rag/peft/diffusion), as expected
from the disk cache; two S2 429s during the run didn't change it.

```
rag        grounding 90% (9/10)
peft       grounding 90% (9/10)
diffusion  grounding 90% (9/10)
```

I inspected all 3 failures against the abstracts and the cached extractions:
**1 judge false positive** (InfLoRA: the "unsupported claim" appears in none
of the four extraction fields the judge sees, and the abstract's own title
says low-rank adaptation), **1 real but mild overclaim** (HippoRAG 2 described
as "a non-parametric continual learning framework"; the abstract calls it a
RAG framework that "paves the way for" that), and **1 paper with a real small
slip the judge didn't cite** (Video LDM: extraction says the temporal layers
generalize to "image-to-video LDMs", the abstract says "text-to-image LDMs";
the claim the judge actually flagged was a fair paraphrase). None involves an
invented number or result. Caveats: 10 papers per topic from a fixed seed, a
nano judge that can emit claims not in the extraction (so failures need a
human read, as above), and I only inspected the failures, not the 27
passes, so the judge's false-negative rate is unmeasured. Treat 90% as
"no fabricated numbers found", not "90% precisely faithful". A cheap
improvement if it matters: tell the judge to quote the extraction text it is
objecting to, so a claim that isn't in the extraction can be discarded
automatically.

## M5 — App and persistence

**Table classes live in `db.py`, separate from the Pydantic models — a change
from the M1 plan** (which said M5 would add `table=True` to `models.py`).
SQLModel `table=True` classes skip validation on construction, and nested
models (themes, reading steps) need JSON columns and custom (de)serialization
either way, so `models.py` stays plain validated Pydantic and `Store` converts
at the boundary; the pipeline never sees a row class. List/nested fields are
generic JSON columns to stay portable. **Postgres is untested** — the code uses
only portable types, but no Postgres driver is a dependency and none was run;
add `psycopg` and try it before relying on it. **No migrations:** tables are
created if missing; a schema change means deleting the SQLite file (or a manual
ALTER). Fine for a single-user local tool, worth revisiting if it's deployed.

**Two small additions to the §6 models.** `Run.error` (why a run failed, shown
in the UI) and `Landscape.ranked` (the selected papers' role/relevance/reason,
so a saved landscape can show role badges without re-deriving them).
`ReadingStep.prerequisite_paper_ids` was the earlier such addition.

**What each stage saves.** Papers and extractions are global, keyed by
`paper_id`, and reused across topics. A `stage_output` row per (topic, stage)
holds the stage's output for the topic's *latest* run: `expand` → queries,
`retrieve` → ordered candidate ids, `rank` → the selection, *every* scored
paper (not only the selected), and the selected papers' embeddings (only those:
all ~200 candidates' vectors would be megabytes, and synthesis only clusters
the selected). Landscapes are never overwritten: each synthesis saves the next
version for the topic (topic identity is case/whitespace-insensitive).
Re-running a stage replaces that topic's saved output for it, not older
landscapes.

**`--from-stage X` re-runs X and everything after it, from the topic's saved
outputs; it fails with `MissingStageError` (a clean CLI error) if an earlier
stage was never saved.** Stages that need their predecessors' data load only
what they use (e.g. `synthesize` loads the saved selection, papers,
extractions and embeddings, and touches no source or LLM except synthesis).

**Refresh (spec §5.6) = `--from-stage retrieve`, and "only rank and extract
what's new" means *reuse*, not a special path.** The LLM re-rank skips papers
already in the topic's previous `rank` output (their relevance/role/reason are
reused) and only sends new ones; extraction skips papers already extracted
(any topic). The cheap, deterministic steps — embedding pre-filter, final
score, quota selection — re-run over the union, because the min-max
normalisation depends on the whole pool. Consequence: **plain `landscape run
"<existing topic>"` behaves like a refresh** (ratings/extractions reused, new
version) except that it also re-runs expand; there is no separate "fresh, pay
for everything again" mode. **Known limitation:** ratings are never
invalidated, so after editing `rerank.md` or the model, old ratings are still
reused until the topic's saved `rank` stage is replaced (e.g. by a run whose
pre-filter set doesn't include them). There is no `--force` flag; add one if
prompt iteration on an existing topic needs it. Also, a refresh always writes a
new version even when nothing new was found (identical to the last one, at
~$0 thanks to reuse) rather than detecting "unchanged".

**Saving papers merges with what's stored** (`retrieve.merge_papers`, formerly
private `_merge`): new non-empty values win, gaps are filled from the old row,
citation counts take the max. Without this, a run whose Semantic Scholar
enrichment was rate-limited would overwrite good citation data from an earlier
run with nulls — and S2 429s are common here (see M2/M4).

**Cost and spend.** `Run` rows are saved at start and after every stage
(`_RunRecorder`), so a failed run keeps the tokens/cost it incurred, status
`failed`, its stage and error. Total spend = sum of every run's `cost_usd`; the
$7 warning appears whenever the total is at or above the threshold (CLI: to
stderr after a run; UI: in the sidebar), not literally once. Nothing blocks a
run when the total passes $10 — only the per-run cap in `llm.py` does. **A
process killed mid-run (Ctrl-C is caught and recorded as failed, a hard kill or
a Streamlit server restart is not) leaves its run row at `running` forever**,
with the cost as of the last stage checkpoint.

**Progress = `StageEvent` callbacks from `run_pipeline`** (`started` /
`progress` / `done` / `skipped`, each with the run's spend so far). Extraction
reports `n/total` per paper since it is the slowest stage; nothing finer-grained
exists for retrieval or the reading-path call (one long LLM call).

**Streamlit + background runs (`jobs.py`).** Streamlit re-executes the script
on every interaction, so a run can't live in it: a `JobManager` (kept in
`st.cache_resource`) starts the pipeline in a daemon thread and the UI polls a
`Job` snapshot from `st.fragment(run_every=…)` — the thread never touches
Streamlit. **One run at a time** (single user, small budget, and two runs of one
topic would race on the landscape version). Job state is in memory only; the
persisted record is the `run` row. When a run finishes the app jumps to its new
landscape, and a failed run stays on screen with a Dismiss button. The UI is
tested headlessly with `streamlit.testing.v1.AppTest` (no server, no live API).

**Live verification (2026-09-24), real APIs.** `uv run landscape run "RAG"`
(retrieval/LLM mostly served from the disk cache): 200 candidates, 30
selected, 3 themes, **$0.0176**, saved as v1, progress lines on stderr. Then
**Refresh topic clicked in the Streamlit app** (real thread, real fragment
polling, viewed in a browser): expand skipped, retrieve re-ran, **0 papers to
rate and 0 to extract → $0.0000**, saved as v2 with 83 citation links (S2
worked this time, unlike M4's RAG run), the app jumped to v2, and v1 stayed in
the sidebar. Checked in the SQLite file: two `completed` runs, RAG versions
1 and 2. I did **not** live-test a refresh that finds genuinely new papers —
that path is covered only by the mocked-pipeline tests (one new paper → one
rerank batch of one and one extraction) — nor Postgres, nor a failed run in the
browser (AppTest covers the failure UI).

**Cosmetic fixes along the way.** `landscape run`'s summary line uses a plain
`-` instead of an em dash (the M4-noted garbled character on a cp1252 console).
`tests/test_cli.py`'s three `eval` tests still only pass when the whole suite
is collected (or `tests/test_run_eval.py` is), because they patch
`eval.run_eval.*` before anything has put the repo root on `sys.path` — true
before M5 as well (verified on the pre-M5 tree); not fixed.

### OpenAI request timeout (2026-09-24)

`LLMClient` now builds its OpenAI client with `timeout=180 s, max_retries=1`
(`config.openai_timeout_seconds` / `openai_max_retries`, overridable via
`OPENAI_TIMEOUT_SECONDS` / `OPENAI_MAX_RETRIES`); the SDK defaults were 600 s
and 2 retries, i.e. one hung call could stall a run (and the UI's "running"
state) for ~30 min. Worst case is now ~6 min per call (2 attempts x 180 s),
after which `openai.APITimeoutError` propagates, the run is recorded as
`failed` with that error, and everything already paid for stays in the disk
cache and DB, so a re-run resumes cheaply. **The 180 s is a judgment call, not
a measurement:** nano calls take ~25 s (M4 notes) but I have no timing for the
`gpt-5-mini` reading-path call over 30 paper cards, so if it ever times out on
a healthy API, raise the setting rather than the retries — a timed-out request
may still be billed, and a retry then pays twice. Not exercised against a real
hung request; covered by tests that the client is built with the limits and that
a timeout propagates without being cached or counted as cost. Applies to
embeddings too (same client). The httpx clients for arXiv/S2/OpenAlex already
had 30 s timeouts.

## M6 - Portfolio polish

**Coverage: measured first, then only the real gaps were filled.** Baseline
was already 98% (167 tests), so M6 didn't add tests for their own sake. The
uncovered lines in the pipeline/LLM/HTTP layers were each a real behaviour
with no test, and are now covered: `--from-stage rank` reloading saved
candidates instead of searching again; `MissingStageError` when a saved
selected paper or its extraction has gone missing; a model *refusal* (as
opposed to an unparsed response) being retried once and chained as the
error's cause; the embedding call's budget checks (already over budget before
the call, and pushed over by it, with the paid vectors still cached);
`sources/_http.get_with_retry` directly (transport-error backoff, 429/5xx
retried, other 4xx not retried, attempt limit; it had only been exercised
indirectly through the S2 bisection test); `merge_papers` (precedence,
gap-filling, max citation count, never overwriting a known count with a
missing one); a zero-vector embedding not dividing by zero; `rank()` with no
candidates and the `rank_papers()` wrapper; `_choose_k` (too few papers,
natural cluster count, degenerate identical embeddings); and an empty reading
path after grounding. Now 192 tests, 99%. What's still uncovered is small and
deliberate to leave: `__init__` version line, the arXiv client's rarely-hit
error branches, and a few defensive lines.

**A coverage floor is enforced in CI (`fail_under = 95`), not just measured.**
`pytest-cov` is a new dev dependency (`uv.lock` regenerated; CI uses
`--locked`), and CI runs `pytest --cov`. 95% is deliberately below the actual
99% so one untested branch doesn't fail the build, but an untested module
would. The README's "coverage" claim is therefore checked on every push.

**Fixed the M5-noted `tests/test_cli.py` order dependency** by adding
`pythonpath = ["."]` to `[tool.pytest.ini_options]`: the `eval` tests patch
`eval.run_eval.*`, and `eval/` lives at the repo root (spec section 4) rather
than in the installed package, so it wasn't importable unless another test had
already put the root on `sys.path`. `uv run pytest tests/test_cli.py` alone now
passes (it failed with `No module named 'eval'`).

**README screenshots, not a GIF.** Spec section 9 allows either. Three
screenshots (`docs/img/`) were captured with Playwright driving the installed
Edge against the app reading the already-saved RAG landscape (v1), so it cost
nothing in API spend. Playwright was run via `uv run --with playwright` and
is *not* a project dependency. They show a single, real saved landscape and
will go stale if the UI changes; regenerate by hand when it does. The
architecture diagram is Mermaid (renders on GitHub, no image to maintain).

**README numbers are copied from the runs recorded above, not re-measured in
M6** (no live API calls were made for this milestone): cost per topic from the
M4 live runs, recall from the "Revisiting M2" combined verification, grounding
from the 2026-09-24 spot-check. The M4 cost figures reused disk-cached
retrieval/ranking, so the README states the cold-run cost as an *estimate*
($0.06-0.08 = the M4 figures plus ~$0.01 per topic for expand+retrieve+rank,
from the $0.0334 3-topic eval). The 70% recall target is reported as unmet.

**Found while taking the screenshots: extraction over-applies "Not stated in
abstract".** In the saved RAG landscape, 1 of 30 extractions
(`arxiv:2502.11371`, "RAG vs. GraphRAG: A Systematic Evaluation") has problem,
method, results and contribution all set to "Not stated in abstract" although
the stored abstract is 1,751 characters and states its problem and evaluation
clearly (`key_terms` and `prerequisites` were filled in fine). One paper of
one saved topic, so the true rate is unknown. It is a `gpt-5-nano` overcorrection of the
never-invent rule, and the grounding judge cannot detect it (an absent claim
is trivially "supported"). Not fixed in M6 (out of scope, and changing
`extract.md` invalidates the extraction cache). Cheap next step if it matters:
count all-"Not stated" extractions across every saved paper and, if it recurs,
add a retry or a prompt line that says the abstract is provided and fields
should be filled from it.

**Fixed 2026-09-26: all-"Not stated" extractions.** Counted first, as the note
above suggested: 1 of 30 saved extractions (the same `arxiv:2502.11371`), so
still a rare, single-paper failure. Three changes, in `pipeline/extract.py` and
`prompts/extract.md`: (1) the prompt now says the full abstract is provided and
fields should be filled from it, "Not stated" only for a field it truly doesn't
cover; (2) if a paper with an abstract of at least 200 characters still comes
back with all four prose fields "Not stated in abstract" (case/trailing-period
insensitive), `extract_paper` retries once with a nudge appended to the user
prompt (a different prompt, so not a cache replay), and keeps the result with a
logged warning rather than failing the run if the retry is also empty; (3)
`extract_papers` no longer reuses a *saved* all-"Not stated" extraction for
such a paper, so old bad rows heal on the next run/refresh with no manual DB
edit. Live check: re-extracting `arxiv:2502.11371` now gives real
problem/method/results ($0.0012). The saved Supabase row is not rewritten by
this fix; it is replaced the next time that topic is refreshed. Trade-offs:
editing `extract.md` changes every extraction cache key, so `landscape eval
--grounding` and any paper not already saved will be re-extracted once
(nano-tier, cents); only the all-four case is detected, not a single field
wrongly set to "Not stated".

**Remote CI was not observed at the time of M6 (see the 2026-09-26 update in M7: it is green).** Locally the same three CI steps pass (ruff
check, ruff format --check, `pytest --cov` with the floor), but the GitHub repo
isn't publicly readable and `gh` isn't installed here, so whether the pushed
workflow is green on GitHub is unverified until the M6 commit is pushed. The
README CI badge points at that workflow and will only render for people who can
see the repo.

## M7 - Citation graph (deployment: see the end of this section)

**`streamlit-agraph` (new dependency), not `pyvis`.** Spec section 8 allows
either. `pyvis` renders a static HTML page in an iframe; `streamlit-agraph` is a
Streamlit component that returns the clicked node id to Python, which is what
lets a click show that paper's card under the graph. Cost: it drags in
`networkx` and `rdflib`, and the package hasn't been released since 2023 (it works
with the installed Streamlit 1.64; if a future Streamlit breaks it, `pyvis`
is the fallback and the click-to-card feature would go).

**Graph data is built in `graph.py`, without Streamlit** (`build_graph()`), so it
is unit-tested; `app/streamlit_app.py` only turns it into agraph nodes/edges.
Nodes are the landscape's papers, coloured by theme (a fixed 7-colour palette,
one per possible theme; more themes than colours would reuse colours). Size is
log citation count scaled to that landscape's own min/max. Edges are only the
landscape's saved citation links (`Landscape.edges`, from S2 reference data), with
unknown endpoints, self-links and duplicates dropped. A paper in two themes is
one node in its first theme; a paper in none is grey ("No theme").

**When there are no edges the graph is not drawn**, just a note explaining why
(S2 is often rate-limited and a refresh can fill the links in), because a cloud
of unconnected dots says nothing. Papers with no link to another selected paper
are counted under the graph rather than hidden.

**Labels are light text with a dark outline**, chosen after the first live look:
the default dark-grey labels were unreadable on Streamlit's dark theme. That
reads on both themes but was only checked visually on the dark one.

**Live-verified 2026-09-25** in a browser against the saved RAG v2 landscape
($0 spend): 30 nodes in 3 theme colours, 83 arrows, legend, hover tooltips, the
"4 papers have no citation link" note, and clicking a node shows its paper card.
Not verified: the light theme, phone-width layout, or a landscape with many
themes. `AppTest` can't render the custom component, so the app tests only cover
the surrounding section (legend, counts, the no-links message); the graph itself
was checked by hand. The layout is 700 px wide inside the app's centred column.

### M7 deployment: private full app on Community Cloud (prepared, not deployed)

**Decision (the user's): deploy the full app privately**, not a read-only demo.
A public URL holding the OpenAI key would let anyone spend the $10 budget, so
the app must be viewer-restricted to the owner's account; nothing in the code
enforces that, it is a sharing setting on Community Cloud. The alternative
offered and declined: a public read-only demo mode with a committed snapshot.

**What was prepared** (no deployment was performed; that needs the user's
GitHub/Streamlit accounts and secrets): `psycopg[binary]` (psycopg 3) is now a
dependency; `Settings` rewrites a plain `postgres://` or `postgresql://`
`DATABASE_URL` to `postgresql+psycopg://` (SQLAlchemy would otherwise pick
psycopg2, which isn't installed) and leaves URLs that name a driver alone;
non-SQLite engines use `pool_pre_ping=True` because hosted Postgres drops idle
connections and a long-lived Streamlit server would hit dead ones;
`.streamlit/secrets.toml.example` and a README checklist. Streamlit exposes
top-level secrets as environment variables, so `Settings` needed no
Streamlit-specific code (this is documented Streamlit behaviour that was not
run here).

**Postgres verified against a real server (2026-09-25), locally only.** A
throwaway `postgres:17` Docker container (removed afterwards; nothing hosted was
touched). (1) The DB-, pipeline-, jobs-, export- and app-test files (52 tests)
were run with every in-memory store redirected to it by a scratch pytest plugin
(not in the repo): all passed, and querying the container showed the tables and
rows really were there (JSON columns round-trip, landscape versioning works).
(2) The real local `landscape.db` (200 papers, 30 extractions, 2 landscapes, 3
stage outputs) was copied in with a scratch script and the actual app was run
against it with `DATABASE_URL=postgres://...` (also exercising the URL rewrite):
saved RAG v1/v2 listed and rendered with the graph, total spend read $0.0176,
and **Refresh topic clicked in the browser ran the background-thread pipeline
against Postgres**, saved v3 (83 edges) at $0.0000 with v1/v2 kept, and the UI
jumped to it. Not verified: a *hosted* Postgres (Neon/Supabase: TLS
`sslmode=require`, pooler/idle-connection behaviour, network latency),
Community Cloud itself, a refresh that finds genuinely new papers, and a run
from an empty database on Postgres. The full test suite still runs on SQLite
only; the Postgres check was manual and is not in CI.

**First real deploy (2026-09-26) failed on Supabase's direct host.** The app
started, read `DATABASE_URL` from Community Cloud secrets and used psycopg (so the
URL rewrite worked), then died in `Store()` with `failed to resolve host
'db.<ref>.supabase.co': No address associated with hostname`. A DNS lookup
showed the host has only an AAAA record: Supabase's direct connection is
IPv6-only (IPv4 is a paid add-on) and Community Cloud has no IPv6. Fix: use the
*Session pooler* URL (`aws-0-<region>.pooler.supabase.com:5432`, user
`postgres.<ref>`). Session mode, not Transaction mode (6543): transaction pooling
breaks psycopg 3's server-side prepared statements unless
`prepare_threshold=None` is set, which the code does not do. Not yet confirmed
working after the switch. The local Docker check could never have caught this.

**Resolved and deployed (2026-09-26).** After switching to the Supabase Session
pooler URL (host `aws-1-eu-west-1.pooler.supabase.com:5432`, user
`postgres.<ref>`), the user confirmed the app works on Community Cloud. Sharing
is set to invite-only by email (the user's statement; not checked by me).
The local landscapes (200 papers, 30 extractions, 2 landscapes, 2 runs, 3 stage
outputs) were copied into the empty Supabase tables with a one-off scratch
script (single transaction, refused to run if any target table had rows, never
dropped anything); counts matched, and `Store` loaded RAG v2 with its 83 edges
from the hosted DB. Consequence: the local `.env` `DATABASE_URL` now points at
Supabase, so local runs and the cloud app share one database. The graph was also
screenshotted in the *light* theme (`docs/img/citation-graph.png`), where the
outlined labels stay readable, which closes the "only checked on dark" gap
above; phone width and many-theme landscapes are still unchecked.

**Remote CI observed green (2026-09-26).** Installed `gh` and listed the
workflow runs: all 8 pushes since M2 succeeded (20-39 s each), including the M6,
M7, deploy and docs commits. The latest run (`Document Supabase IPv6-only direct
host...`) ran ruff check, ruff format --check and `pytest -q --cov`: 207 passed,
coverage 99.12% against the 95% floor. Annotations, none failing: Node.js 20
deprecation for `actions/checkout@v4` / `astral-sh/setup-uv@v4` (forced to Node 24
for now; bump the action versions eventually), a failed uv cache save/restore
caused by a GitHub cache-service outage at the time (the run just went uncached),
and a notice that `ubuntu-latest` moves to Ubuntu 26 on 2026-10-19 (untested on
that image). CI runs SQLite only, so the Postgres checks above are still manual.

**Known consequences:** the disk cache (`.cache/`) is lost on restart, so a
restarted cloud app re-pays for calls it had cached; landscapes already in the
local `landscape.db` are not migrated (no copy tool exists; pointing the local
`DATABASE_URL` at the same Postgres shares data from then on); the existing
"no migrations" rule (M5) applies to the cloud DB too.

## Ratings invalidation and stale-run cleanup (2026-09-27)

Two items named in "Pending" since M5, fixed post-deployment (no milestone of
their own — small, self-contained bug fixes rather than new scope).

**Ratings invalidation.** `_known_ratings()` (`pipeline/run.py`) used to reuse
every saved rating for a topic unconditionally, so editing `rerank.md` or
switching `ModelPrices.cheap_model` had no effect on a topic that had already
been rated once — a refresh would keep serving ratings produced by the old
prompt/model forever. Fixed with a fingerprint, `rank.rating_version()`
(`sha256` of the loaded `_RERANK_TEMPLATE` text, truncated to 16 hex chars,
plus the current `cheap_model` name), saved alongside `"scored"`/`"selected"`
in the `rank` stage's payload. `_known_ratings()` now compares the saved
fingerprint to the current one and returns nothing (forcing every paper to be
re-rated) on any mismatch, including a payload saved before this fix (no
`"rating_version"` key at all — `.get()` returns `None`, which never matches
a real fingerprint, so old data fails safe rather than being trusted). Decided
against a full history of fingerprinted rating sets per topic (e.g. keeping
old and new ratings side by side) — simplest thing: a version bump invalidates
that topic's ratings wholesale, same as changing the underlying model already
silently changes results.

**Stale-run cleanup.** A run killed hard (process killed, crash, power loss)
never reaches `_RunRecorder.finish()`, so its `RunRow` stays `status="running"`
in the DB forever — a normal exception is already handled (`run_pipeline`
catches `BaseException` and calls `recorder.finish("failed", ...)` before
re-raising), so this only affects kills the process itself can't catch.
Fixed with `Store._reap_stale_runs()`, called once from `Store.__init__`:
every row still `"running"` at construction time is marked `"failed"` with an
explanatory error and `finished_at` set to now. This relies on the app's
documented "one run at a time" design (`jobs.py`'s `JobManager`, and a single
CLI invocation): a freshly constructed `Store` never has a run of its own in
flight yet, so any `"running"` row already on disk must belong to a dead
process. Accepted, narrow edge case: two *separate* processes sharing one
`DATABASE_URL` (e.g. the CLI run against the same DB the deployed app is
using) could have the second process's `Store()` reap the first's genuinely
in-progress run — not guarded against, since the tool is single-user and
already documented as one-run-at-a-time; a real fix would need a heartbeat or
process-id column, judged not worth it for this project's scope.

## Pending (deferred to their milestone)

- ~~Explicit OpenAI request timeout~~ — done, see "OpenAI request timeout" below.

- ~~Ratings are never invalidated~~ / ~~a hard-killed run leaves a `running`
  row~~ — both fixed 2026-09-27, see "Ratings invalidation and stale-run
  cleanup" below.

- **rag (40%), peft (44%) and diffusion (50%, re-measured 2026-09-27, down
  from the 60% recorded at the time) selected-stage recall still short of
  70%** after the "Revisiting M2" fixes. Remaining
  misses are named specifically (RETRO/Atlas/HyDE; Adapters/Prompt-Tuning/
  Intrinsic-Dimensionality) in that section — closing them further would
  need a larger query budget than spec's "5-6" or a domain-specific seed
  list, not another generic-pipeline fix.
- `S2_API_KEY` and `OPENALEX_API_KEY` are now set in this repo's `.env`
  (2026-09-22) — done. `eval/run_eval.py`'s candidate-recall numbers in M2's
  live-verification note above still reflect the unauthenticated run;
  re-running it authenticated to get updated recall numbers is reasonable
  but wasn't done as part of this check-in (S2's shared pool stayed
  rate-limited for several minutes after concentrated testing, and a full
  3-topic eval run would add more of the same load) — safe to do any time
  with normal, unhurried usage.
