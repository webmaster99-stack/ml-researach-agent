"""Stage 2: retrieval and enrichment (spec §5.2).

Searches arXiv, Semantic Scholar and OpenAlex for every expanded query,
dedupes/merges across sources, enriches every candidate from Semantic
Scholar's batch endpoint (citation counts, venue, reference ids —
falling back to whatever OpenAlex already found at search time for
anything S2 doesn't have), and snowballs references shared by the
top-scoring candidates so foundational papers get found even when their
titles don't match the search keywords.

Semantic Scholar and OpenAlex calls degrade gracefully (log a warning, act
as if that source returned nothing) rather than crashing the run — arXiv is
the reliable backbone (as in M1), and S2's shared unauthenticated pool in
particular 429s persistently in practice (see DECISIONS.md).
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from itertools import zip_longest

import httpx
import numpy as np

from landscape.config import settings
from landscape.llm import LLMClient
from landscape.models import Paper
from landscape.sources import semantic_scholar as s2
from landscape.sources.arxiv import ArxivClient
from landscape.sources.openalex import OpenAlexClient
from landscape.sources.semantic_scholar import SemanticScholarClient

# arxiv > doi > s2/openalex, matching the canonical `paper_id` precedence
# every source client already assigns at fetch time (spec §6).
_ID_SCHEME_PRECEDENCE = {"arxiv": 0, "doi": 1, "s2": 2, "openalex": 3}

logger = logging.getLogger(__name__)


def _normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", title.lower())


def _scheme(paper_id: str) -> str:
    return paper_id.split(":", 1)[0]


def _max_opt(a: int | None, b: int | None) -> int | None:
    if a is None:
        return b
    if b is None:
        return a
    return max(a, b)


def merge_papers(a: Paper, b: Paper) -> Paper:
    """Combine two records for the same paper: keep the better-precedence
    canonical id, and fill in whatever either side is missing."""
    primary, secondary = a, b
    if _ID_SCHEME_PRECEDENCE.get(_scheme(b.paper_id), 9) < _ID_SCHEME_PRECEDENCE.get(
        _scheme(a.paper_id), 9
    ):
        primary, secondary = b, a
    return Paper(
        paper_id=primary.paper_id,
        title=primary.title or secondary.title,
        abstract=primary.abstract or secondary.abstract,
        authors=primary.authors or secondary.authors,
        year=primary.year or secondary.year,
        venue=primary.venue or secondary.venue,
        url=primary.url or secondary.url,
        citation_count=_max_opt(primary.citation_count, secondary.citation_count),
        influential_citation_count=_max_opt(
            primary.influential_citation_count, secondary.influential_citation_count
        ),
        reference_ids=list(dict.fromkeys([*primary.reference_ids, *secondary.reference_ids])),
        sources=list(dict.fromkeys([*primary.sources, *secondary.sources])),
    )


def _dedupe_and_merge(papers: list[Paper]) -> list[Paper]:
    """Dedupe in spec §5.2's order: canonical id (which is already arXiv id
    > DOI > S2/OpenAlex id, per how each source client builds it), then
    normalized title for cross-scheme duplicates that slip past that."""
    by_id: dict[str, Paper] = {}
    id_order: list[str] = []
    for paper in papers:
        if paper.paper_id in by_id:
            by_id[paper.paper_id] = merge_papers(by_id[paper.paper_id], paper)
        else:
            by_id[paper.paper_id] = paper
            id_order.append(paper.paper_id)

    by_title_key: dict[str, str] = {}
    merged: dict[str, Paper] = {}
    final_order: list[str] = []
    for paper_id in id_order:
        paper = by_id[paper_id]
        title_key = _normalize_title(paper.title)
        canonical_key = by_title_key.get(title_key)
        if canonical_key is not None:
            merged[canonical_key] = merge_papers(merged[canonical_key], paper)
        else:
            by_title_key[title_key] = paper_id
            merged[paper_id] = paper
            final_order.append(paper_id)

    return [merged[key] for key in final_order]


def _safe_search(
    client: SemanticScholarClient | OpenAlexClient, query: str, source_name: str
) -> list[Paper]:
    try:
        return client.search(query)
    except httpx.HTTPError as exc:
        logger.warning(
            "%s search failed for %r (%s); continuing without it", source_name, query, exc
        )
        return []


def _round_robin(result_lists: list[list[Paper]]) -> list[Paper]:
    """Interleave several result lists instead of concatenating them, so a
    later, more specific query's hits (e.g. a distinctive method name) aren't
    buried past `max_candidate_pool`'s truncation point by an earlier,
    broader query's much larger raw hit count. Diagnosed live: two generic
    queries alone produced 600+ raw candidates, pushing a dedicated "REALM"
    query's own hit for the actual REALM paper down to position 455 — well
    past the 200 cap, even though the paper was the #1 result for its own
    query — see DECISIONS.md.
    """
    merged: list[Paper] = []
    for round_ in zip_longest(*result_lists):
        merged.extend(paper for paper in round_ if paper is not None)
    return merged


def _search_all_sources(
    queries: list[str],
    arxiv_client: ArxivClient,
    s2_client: SemanticScholarClient,
    openalex_client: OpenAlexClient,
) -> list[Paper]:
    result_lists = []
    for query in queries:
        result_lists.append(arxiv_client.search(query))
        result_lists.append(_safe_search(s2_client, query, "semantic_scholar"))
        result_lists.append(_safe_search(openalex_client, query, "openalex"))
    return _round_robin(result_lists)


def enrich_with_semantic_scholar(
    candidates: list[Paper], s2_client: SemanticScholarClient
) -> tuple[list[Paper], dict[str, Paper]]:
    """Backfill each candidate from S2's batch endpoint, and collect a pool
    of their references (by canonical id) for the snowball step below —
    the batch response already includes full reference data, so this is
    the only S2 batch call the pipeline needs to pay for.

    `SemanticScholarClient.batch()` already degrades per chunk (a chunk that
    fails after retries comes back as empty placeholders rather than failing
    the call), so most candidates still get enriched even when one chunk
    doesn't. The try/except below is just a defensive fallback for something
    `batch()` itself doesn't catch.
    """
    query_ids: dict[str, str] = {}
    for paper in candidates:
        query_id = s2.s2_batch_id(paper.paper_id)
        if query_id is not None:
            query_ids[paper.paper_id] = query_id
    if not query_ids:
        return candidates, {}

    ids_in_order = list(query_ids.values())
    try:
        raw_items = s2_client.batch(ids_in_order)
    except httpx.HTTPError as exc:
        logger.warning("Semantic Scholar batch enrichment failed (%s); continuing without it", exc)
        return candidates, {}
    items_by_query_id = dict(zip(ids_in_order, raw_items, strict=True))

    reference_pool: dict[str, Paper] = {}
    enriched: list[Paper] = []
    for paper in candidates:
        query_id = query_ids.get(paper.paper_id)
        item = items_by_query_id.get(query_id) if query_id else None
        if item:
            s2_paper = s2.to_paper(item)
            if s2_paper is not None:
                paper = merge_papers(paper, s2_paper)
            for ref in s2.reference_papers(item):
                reference_pool.setdefault(ref.paper_id, ref)
        enriched.append(paper)

    return enriched, reference_pool


def _cosine(a: list[float], b: list[float]) -> float:
    va, vb = np.array(a), np.array(b)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    if denom == 0:
        return 0.0
    return float(np.dot(va, vb) / denom)


def _preliminary_scores(
    candidates: list[Paper], topic: str, queries: list[str], llm: LLMClient
) -> dict[str, float]:
    """embedding similarity to topic/queries x log(1 + citations) — used
    only to pick which candidates' references get snowballed (spec §5.2);
    the real ranking is rank.py's job (M3)."""
    query_texts = [topic, *(q for q in queries if q != topic)]
    candidate_texts = [f"{p.title}. {p.abstract}" for p in candidates]

    query_vectors = llm.embed(query_texts)
    candidate_vectors = llm.embed(candidate_texts)

    scores = {}
    for paper, vector in zip(candidates, candidate_vectors, strict=True):
        similarity = max(_cosine(vector, qv) for qv in query_vectors)
        scores[paper.paper_id] = similarity * math.log(1 + (paper.citation_count or 0))
    return scores


def snowball_references(
    candidates: list[Paper],
    reference_pool: dict[str, Paper],
    topic: str,
    queries: list[str],
    llm: LLMClient,
) -> list[Paper]:
    """Add references shared by at least `snowball_min_shared_references` of
    the top `snowball_top_n_candidates` candidates (by preliminary score),
    up to `snowball_max_extra_papers` extra papers."""
    if not candidates or not reference_pool:
        return []

    scores = _preliminary_scores(candidates, topic, queries, llm)
    top = sorted(candidates, key=lambda p: scores.get(p.paper_id, 0.0), reverse=True)
    top = top[: settings.snowball_top_n_candidates]

    existing_ids = {p.paper_id for p in candidates}
    reference_counts = Counter(
        ref_id
        for paper in top
        for ref_id in paper.reference_ids
        if ref_id in reference_pool and ref_id not in existing_ids
    )

    extra_ids = [
        ref_id
        for ref_id, count in reference_counts.most_common()
        if count >= settings.snowball_min_shared_references
    ][: settings.snowball_max_extra_papers]

    # Tag provenance so M3's ranking quota rule ("keep snowballed papers in
    # the top 60% of the pool", spec §5.3.1) can tell these apart later.
    return [
        reference_pool[ref_id].model_copy(
            update={"sources": [*reference_pool[ref_id].sources, "snowball"]}
        )
        for ref_id in extra_ids
    ]


def retrieve_candidates(
    topic: str,
    queries: list[str],
    arxiv_client: ArxivClient,
    s2_client: SemanticScholarClient,
    openalex_client: OpenAlexClient,
    llm: LLMClient,
) -> list[Paper]:
    """Search all three sources, dedupe/merge, enrich from Semantic
    Scholar, snowball shared references, drop candidates with no abstract,
    and cap the pool at `max_candidate_pool` (spec §5.2)."""
    raw = _search_all_sources(queries, arxiv_client, s2_client, openalex_client)
    candidates = _dedupe_and_merge(raw)

    enriched, reference_pool = enrich_with_semantic_scholar(candidates, s2_client)
    extra = snowball_references(enriched, reference_pool, topic, queries, llm)

    combined = _dedupe_and_merge([*enriched, *extra])
    combined = [paper for paper in combined if paper.abstract]

    return combined[: settings.max_candidate_pool]
