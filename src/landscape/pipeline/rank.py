"""Stage 3: ranking (spec §5.3).

Full pipeline: embedding pre-filter (§5.3.1) -> LLM re-rank in batches of 10
(§5.3.2) -> weighted final score (§5.3.3) -> quota-based selection
(§5.3.4). See DECISIONS.md for the normalization and quota-tie-breaking
choices made along the way.
"""

from __future__ import annotations

import hashlib
import math
from datetime import UTC, datetime
from typing import Literal, NamedTuple

import numpy as np
from pydantic import BaseModel

from landscape.config import settings
from landscape.llm import LLMClient
from landscape.models import Paper, RankedPaper
from landscape.prompts import load as load_prompt

_RERANK_SYSTEM = (
    "You rate how relevant candidate ML papers are to a research topic, for "
    "building a reading list. Rate only the papers given; never invent ones."
)
_RERANK_TEMPLATE = load_prompt("rerank.md")

Role = Literal[
    "foundational", "core_method", "survey", "benchmark_eval", "recent_advance", "tangential"
]


class _RerankItem(BaseModel):
    paper_id: str
    relevance: float
    role: Role
    reason: str


class _RerankBatch(BaseModel):
    papers: list[_RerankItem]


# Public name for one paper's LLM rating, so callers (the pipeline's persistence
# layer) can build known ratings without importing a private class.
Rating = _RerankItem


def rating_version() -> str:
    """Fingerprint of what can change a rating: the re-rank prompt and the
    model it's sent to. Saved alongside a topic's ratings so a later run can
    tell whether they're still valid to reuse rather than always reusing them
    (see DECISIONS.md "ratings invalidation") — editing `rerank.md` or
    `ModelPrices.cheap_model` changes this and makes every saved rating stale."""
    digest = hashlib.sha256(_RERANK_TEMPLATE.encode()).hexdigest()[:16]
    return f"{settings.prices.cheap_model}:{digest}"


def _cosine(a: list[float], b: list[float]) -> float:
    va, vb = np.array(a), np.array(b)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    if denom == 0:
        return 0.0
    return float(np.dot(va, vb) / denom)


def _prefilter_score(similarity: float, citation_count: int | None) -> float:
    """similarity, boosted (never reduced) by citation count.

    Deliberate deviation from spec §5.3.1's literal "score = cosine
    similarity" — see DECISIONS.md. Pure embedding similarity ranked
    several real gold-list landmark papers (e.g. Stable Diffusion, 27k+
    citations) below rank 90/200, because their abstracts are phrased more
    broadly than the topic/query text — cutting them before the LLM re-rank
    or the citation-aware final score ever saw them. The `1 +` factor means
    a paper with no citation data (typically a brand-new `recent_advance`
    candidate) keeps its plain similarity score rather than being zeroed
    out — only well-cited papers get boosted, so this doesn't work against
    the "~25% published in the last 18 months" quota later.
    """
    return similarity * (1.0 + math.log(1 + (citation_count or 0)))


def embedding_prefilter(
    topic: str,
    queries: list[str],
    candidates: list[Paper],
    llm: LLMClient,
    top_n: int | None = None,
) -> tuple[list[Paper], dict[str, list[float]]]:
    """Score each candidate by its max cosine similarity to the topic or any
    expanded query, boosted by citation count (`_prefilter_score`, see
    DECISIONS.md). Keep the top `top_n` (default: `embedding_prefilter_top_n`),
    plus any snowballed paper that ranks in the top
    `snowball_keep_percentile` of the *whole* pool even if it falls outside
    that cut (spec §5.3.1) — otherwise foundational papers snowballing was
    meant to surface could get dropped again here for the same reason they
    didn't match the search keywords in the first place.

    Also returns every candidate's embedding (not just the kept ones) so
    later stages, e.g. clustering, can reuse it without paying for the
    embedding call again.
    """
    top_n = top_n or settings.embedding_prefilter_top_n
    if not candidates:
        return [], {}

    query_texts = [topic, *(q for q in queries if q != topic)]
    candidate_texts = [f"{p.title}. {p.abstract}" for p in candidates]

    query_vectors = llm.embed(query_texts)
    candidate_vectors = llm.embed(candidate_texts)

    embeddings_by_id = {p.paper_id: v for p, v in zip(candidates, candidate_vectors, strict=True)}

    scored = [
        (
            paper,
            _prefilter_score(
                max(_cosine(vector, qv) for qv in query_vectors), paper.citation_count
            ),
        )
        for paper, vector in zip(candidates, candidate_vectors, strict=True)
    ]
    scored.sort(key=lambda pair: pair[1], reverse=True)

    cutoff_rank = math.ceil(len(scored) * settings.snowball_keep_percentile)
    kept_ids = {paper.paper_id for paper, _score in scored[:top_n]}
    for rank, (paper, _score) in enumerate(scored):
        if rank >= cutoff_rank:
            break
        if "snowball" in paper.sources:
            kept_ids.add(paper.paper_id)

    kept = [paper for paper, _score in scored if paper.paper_id in kept_ids]
    return kept, embeddings_by_id


def llm_rerank(
    topic: str,
    papers: list[Paper],
    llm: LLMClient,
    known: dict[str, Rating] | None = None,
) -> dict[str, _RerankItem]:
    """Send batches of `rerank_batch_size` abstracts to the LLM and collect a
    relevance/role/reason rating for every paper. A paper the model fails to
    rate (dropped from its response) gets a default `tangential`/0 rating
    rather than being silently excluded from scoring — see DECISIONS.md.

    Papers with an entry in `known` (ratings from an earlier run of the same
    topic) are reused as-is and never sent to the LLM — this is what makes a
    refresh only pay for papers that are new (spec §5.6). Results keep the
    order of `papers`.
    """
    known = known or {}
    results: dict[str, _RerankItem] = {}
    to_rate = [p for p in papers if p.paper_id not in known]
    for i in range(0, len(to_rate), settings.rerank_batch_size):
        batch = to_rate[i : i + settings.rerank_batch_size]
        listing = "\n".join(f"- ({p.paper_id}) {p.title}: {p.abstract}" for p in batch)
        user = _RERANK_TEMPLATE.format(topic=topic, papers=listing)
        response = llm.complete_structured(
            tier="cheap",
            system=_RERANK_SYSTEM,
            user=user,
            response_model=_RerankBatch,
            cache_key_extra=[topic, *(p.paper_id for p in batch)],
        )
        rated = {item.paper_id: item for item in response.papers}
        for paper in batch:
            results[paper.paper_id] = rated.get(
                paper.paper_id,
                _RerankItem(
                    paper_id=paper.paper_id,
                    relevance=0.0,
                    role="tangential",
                    reason="LLM did not return a rating for this paper.",
                ),
            )
    return {p.paper_id: known.get(p.paper_id) or results[p.paper_id] for p in papers}


def _normalize(values: list[float]) -> list[float]:
    """Min-max normalize to [0, 1]. All-equal input (including all-zero, e.g.
    no citation data at all) normalizes to a neutral 0.5 for everyone rather
    than 0.0 or 1.0, so a dimension with no signal doesn't silently zero out
    or dominate the weighted score."""
    lo, hi = min(values), max(values)
    if hi == lo:
        return [0.5] * len(values)
    return [(v - lo) / (hi - lo) for v in values]


def _age_years(year: int | None, now_year: int) -> float | None:
    if year is None:
        return None
    return float(max(1, now_year - year))


def compute_final_scores(
    rerank_results: dict[str, _RerankItem], papers_by_id: dict[str, Paper]
) -> list[RankedPaper]:
    """final_score = relevance_weight * relevance_norm
                    + influence_weight * influence_norm
                    + recency_weight   * recency_norm  (spec §5.3.3)

    influence_norm = log(1 + citations) / age_years, min-max normalized.
    recency_norm = 1 / age_years, min-max normalized, independent of
    citations. A paper with no known year gets a raw 0.0 on both — unknown
    age can't be scored as young or old, so it neither helps nor hurts
    relative to the normalized 0.5 baseline other papers might land on.
    """
    now_year = datetime.now(UTC).year
    paper_ids = list(rerank_results)

    influence_raw: list[float] = []
    recency_raw: list[float] = []
    for pid in paper_ids:
        paper = papers_by_id[pid]
        age = _age_years(paper.year, now_year)
        if age is None:
            influence_raw.append(0.0)
            recency_raw.append(0.0)
        else:
            citations = paper.citation_count or 0
            influence_raw.append(math.log(1 + citations) / age)
            recency_raw.append(1.0 / age)

    influence_norm = _normalize(influence_raw)
    recency_norm = _normalize(recency_raw)

    ranked = []
    for pid, inf_n, rec_n in zip(paper_ids, influence_norm, recency_norm, strict=True):
        item = rerank_results[pid]
        relevance_norm = item.relevance / 10.0
        final_score = (
            settings.relevance_weight * relevance_norm
            + settings.influence_weight * inf_n
            + settings.recency_weight * rec_n
        )
        ranked.append(
            RankedPaper(
                paper_id=pid,
                relevance=item.relevance,
                role=item.role,
                reason=item.reason,
                final_score=final_score,
            )
        )
    return ranked


def recent_cutoff_year(now_year: int | None = None) -> int:
    """First publication year counted as "recent" (spec §5.3.4's "last 18
    months"). `Paper` only stores a year, not a month, so this is the year-level
    approximation "the current calendar year or the previous one" — see
    DECISIONS.md."""
    now_year = now_year or datetime.now(UTC).year
    return now_year - math.ceil(settings.recent_months / 12) + 1


def select_with_quotas(
    ranked: list[RankedPaper], papers_by_id: dict[str, Paper]
) -> list[RankedPaper]:
    """Quota-based selection to `selection_target` (range `selection_min`-
    `selection_max`): ~`foundational_quota_pct` foundational, ~`recent_
    quota_pct` published in the last `recent_months`, `survey_quota_min`-
    `survey_quota_max` surveys, no `tangential` papers. Remaining slots are
    filled by `final_score` (spec §5.3.4).

    "Recent" is the year-level approximation in `recent_cutoff_year()`.
    """
    cutoff_year = recent_cutoff_year()

    eligible = [rp for rp in ranked if rp.role != "tangential"]
    eligible.sort(key=lambda rp: rp.final_score, reverse=True)

    def is_recent(rp: RankedPaper) -> bool:
        year = papers_by_id[rp.paper_id].year
        return year is not None and year >= cutoff_year

    foundational = [rp for rp in eligible if rp.role == "foundational"]
    recent = [rp for rp in eligible if is_recent(rp)]
    surveys = [rp for rp in eligible if rp.role == "survey"]

    foundational_n = round(settings.foundational_quota_pct * settings.selection_target)
    recent_n = round(settings.recent_quota_pct * settings.selection_target)

    selected: dict[str, RankedPaper] = {}
    for rp in foundational[:foundational_n]:
        selected[rp.paper_id] = rp
    for rp in recent[:recent_n]:
        selected[rp.paper_id] = rp
    # survey_quota_max (3) >= survey_quota_min (1) by config, so taking up to
    # survey_quota_max already satisfies the minimum whenever any survey exists.
    for rp in surveys[: settings.survey_quota_max]:
        selected[rp.paper_id] = rp

    for rp in eligible:
        if len(selected) >= settings.selection_target:
            break
        selected.setdefault(rp.paper_id, rp)

    result = sorted(selected.values(), key=lambda rp: rp.final_score, reverse=True)
    return result[: settings.selection_max]


class RankResult(NamedTuple):
    selected: list[RankedPaper]  # sorted by final_score, descending
    embeddings: dict[str, list[float]]  # every candidate's embedding
    scored: list[RankedPaper]  # every pre-filtered paper, before quota selection


def rank(
    topic: str,
    queries: list[str],
    candidates: list[Paper],
    llm: LLMClient,
    known_ratings: dict[str, Rating] | None = None,
) -> RankResult:
    """Full ranking pipeline: embedding pre-filter -> LLM re-rank (skipping
    papers in `known_ratings`) -> final score -> quota selection. `scored`
    holds every pre-filtered paper's `RankedPaper`, which is what a later run
    of the same topic passes back in as `known_ratings`."""
    prefiltered, embeddings = embedding_prefilter(topic, queries, candidates, llm)
    if not prefiltered:
        return RankResult([], embeddings, [])

    papers_by_id = {p.paper_id: p for p in prefiltered}
    rerank_results = llm_rerank(topic, prefiltered, llm, known_ratings)
    scored = compute_final_scores(rerank_results, papers_by_id)
    selected = select_with_quotas(scored, papers_by_id)
    selected.sort(key=lambda rp: rp.final_score, reverse=True)

    return RankResult(selected, embeddings, scored)


def rank_papers(
    topic: str, queries: list[str], candidates: list[Paper], llm: LLMClient
) -> tuple[list[RankedPaper], dict[str, list[float]]]:
    """`rank()` without known ratings: the selected `RankedPaper`s (sorted by
    `final_score`, descending) and every candidate's embedding (for reuse by
    synthesis's clustering step)."""
    result = rank(topic, queries, candidates, llm)
    return result.selected, result.embeddings
