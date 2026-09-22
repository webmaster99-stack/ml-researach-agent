"""Stage 2: retrieval (spec §5.2).

M1 is arXiv-only, with no enrichment or citation snowballing — those need
Semantic Scholar / OpenAlex data and land in M2 (see DECISIONS.md).
"""

from __future__ import annotations

import re

from landscape.config import settings
from landscape.models import Paper
from landscape.sources.arxiv import ArxivClient


def _normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", title.lower())


def retrieve_candidates(queries: list[str], arxiv_client: ArxivClient) -> list[Paper]:
    """Search arXiv for every query, dedupe (arXiv ID, then normalized title),
    drop candidates with no abstract, and cap the pool at `max_candidate_pool`.
    """
    seen_ids: set[str] = set()
    seen_titles: set[str] = set()
    candidates: list[Paper] = []

    for query in queries:
        for paper in arxiv_client.search(query, max_results=settings.arxiv_results_per_query):
            if not paper.abstract:
                continue
            norm_title = _normalize_title(paper.title)
            if paper.paper_id in seen_ids or norm_title in seen_titles:
                continue
            seen_ids.add(paper.paper_id)
            seen_titles.add(norm_title)
            candidates.append(paper)
            if len(candidates) >= settings.max_candidate_pool:
                return candidates

    return candidates
