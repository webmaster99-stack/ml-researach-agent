"""Semantic Scholar client (spec §5.2): paper search plus the batch
endpoint used for enrichment and citation snowballing in
`pipeline/retrieve.py`. S2 is the only one of the three sources that gives
citation counts, influential-citation counts and a reference list.
"""

from __future__ import annotations

import logging

import httpx

from landscape.cache import DiskCache, make_key
from landscape.config import settings
from landscape.models import Paper
from landscape.ratelimit import RateLimiter
from landscape.sources._http import get_with_retry

BASE_URL = "https://api.semanticscholar.org/graph/v1"

logger = logging.getLogger(__name__)

# S2's 429s clear on a scale of seconds, not the helper's default ~3s total
# (observed live with a valid key, 2026-09-26): 2+4+8+16 = 30s across 5 attempts.
_RETRY = {"attempts": 5, "initial_delay": 2.0}

SEARCH_FIELDS = (
    "title,abstract,year,venue,authors,citationCount,influentialCitationCount,externalIds"
)
BATCH_FIELDS = (
    "title,abstract,year,venue,authors,citationCount,influentialCitationCount,externalIds,"
    "references.title,references.abstract,references.year,references.venue,"
    "references.authors,references.citationCount,references.influentialCitationCount,"
    "references.externalIds"
)


def canonical_id(external_ids: dict | None, s2_paper_id: str | None) -> str:
    """arXiv id > DOI > S2's own hash (spec §6 precedence)."""
    external_ids = external_ids or {}
    arxiv_id = external_ids.get("ArXiv")
    if arxiv_id:
        return f"arxiv:{arxiv_id}"
    doi = external_ids.get("DOI")
    if doi:
        return f"doi:{doi.lower()}"
    return f"s2:{s2_paper_id}"


def s2_batch_id(paper_id: str) -> str | None:
    """Map a canonical `paper_id` to the ID format S2's batch endpoint
    accepts. Returns None for ids (e.g. `openalex:...`) S2 can't look up
    directly."""
    scheme, _, value = paper_id.partition(":")
    if scheme == "arxiv":
        return f"ARXIV:{value}"
    if scheme == "doi":
        return f"DOI:{value}"
    if scheme == "s2":
        return value
    return None


def to_paper(item: dict | None) -> Paper | None:
    if not item or not item.get("title") or not item.get("abstract"):
        return None
    s2_id = item.get("paperId")
    authors = [a.get("name", "") for a in (item.get("authors") or []) if a.get("name")]
    reference_ids = [
        canonical_id(ref.get("externalIds"), ref.get("paperId"))
        for ref in (item.get("references") or [])
        if ref and ref.get("title") and ref.get("abstract")
    ]
    return Paper(
        paper_id=canonical_id(item.get("externalIds"), s2_id),
        title=item["title"],
        abstract=item["abstract"],
        authors=authors,
        year=item.get("year"),
        venue=item.get("venue") or None,
        url=f"https://www.semanticscholar.org/paper/{s2_id}" if s2_id else "",
        citation_count=item.get("citationCount"),
        influential_citation_count=item.get("influentialCitationCount"),
        reference_ids=reference_ids,
        sources=["semantic_scholar"],
    )


def reference_papers(item: dict | None) -> list[Paper]:
    """Full `Paper` records for a batch item's nested `references` — the
    batch response already carries these, so this is how the snowball step
    gets reference data without a second S2 call."""
    papers = []
    for ref in (item or {}).get("references") or []:
        paper = to_paper(ref)
        if paper is not None:
            papers.append(paper)
    return papers


class SemanticScholarClient:
    def __init__(
        self,
        http_client: httpx.Client | None = None,
        cache: DiskCache | None = None,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        self._http_client = http_client
        self.cache = cache or DiskCache()
        if rate_limiter is not None:
            self.rate_limiter = rate_limiter
        elif settings.s2_api_key:
            self.rate_limiter = RateLimiter(settings.s2_authenticated_min_seconds_between_requests)
        else:
            self.rate_limiter = RateLimiter(1.0 / settings.s2_unauthenticated_requests_per_second)

    @property
    def http_client(self) -> httpx.Client:
        if self._http_client is None:
            headers = {"x-api-key": settings.s2_api_key} if settings.s2_api_key else {}
            self._http_client = httpx.Client(timeout=30.0, headers=headers, follow_redirects=True)
        return self._http_client

    def search(self, query: str, limit: int | None = None) -> list[Paper]:
        """Search S2 for `query`, cached by (query, limit)."""
        limit = limit or settings.s2_results_per_query
        namespace = "s2_search"
        key = make_key(query, limit)

        cached = self.cache.get(namespace, key)
        if cached is not None:
            return [Paper.model_validate(item) for item in cached]

        self.rate_limiter.wait()
        response = get_with_retry(
            self.http_client,
            "GET",
            f"{BASE_URL}/paper/search",
            params={"query": query, "limit": limit, "fields": SEARCH_FIELDS},
            **_RETRY,
        )
        data = response.json().get("data") or []
        papers = [paper for item in data if (paper := to_paper(item)) is not None]

        self.cache.set(namespace, key, [p.model_dump(mode="json") for p in papers])
        return papers

    def batch(self, ids: list[str]) -> list[dict]:
        """Raw batch-endpoint items for `ids` (already in S2's own ID
        format, e.g. "ARXIV:...", "DOI:...", or a bare S2 hash — see
        `s2_batch_id`), positionally aligned with `ids`. Returns raw JSON
        (not `Paper`) since callers need each item's nested `references`
        too. Chunked at `s2_batch_chunk_size` (authenticated) or
        `s2_unauthenticated_batch_chunk_size` (a conservative guess — see
        DECISIONS.md).

        A chunk that still fails after `get_with_retry`'s retries (a 429 that
        never clears, a 5xx, a transport error) does not fail the whole call:
        it's logged and filled with empty placeholders, positionally aligned
        like every other chunk, so callers still get enrichment for every
        chunk that *did* succeed instead of none (see DECISIONS.md, "S2 rate
        limiting"). The failed chunk isn't cached, so a later run retries it
        fresh rather than replaying the failure.
        """
        if not ids:
            return []

        results: list[dict] = []
        chunk_size = (
            settings.s2_batch_chunk_size
            if settings.s2_api_key
            else settings.s2_unauthenticated_batch_chunk_size
        )
        for start in range(0, len(ids), chunk_size):
            chunk = ids[start : start + chunk_size]
            try:
                results.extend(self._batch_chunk(chunk))
            except httpx.HTTPError as exc:
                logger.warning(
                    "Semantic Scholar batch chunk of %d ids failed (%s); "
                    "continuing without enrichment for those ids",
                    len(chunk),
                    exc,
                )
                results.extend({} for _ in chunk)

        return results

    def _batch_chunk(self, chunk: list[str]) -> list[dict]:
        """Fetch one chunk, positionally aligned with `chunk`, cached as a
        whole. A 400 means S2 rejected something in this specific chunk
        (observed live against a real candidate pool with a malformed id
        we couldn't isolate manually — see DECISIONS.md) rather than a
        transient failure, so bisect and retry each half instead of giving
        up on the whole batch; a single id that still 400s on its own is
        dropped (logged) rather than raised.
        """
        namespace = "s2_batch"
        key = make_key(chunk, BATCH_FIELDS)

        cached = self.cache.get(namespace, key)
        if cached is not None:
            return cached

        self.rate_limiter.wait()
        try:
            response = get_with_retry(
                self.http_client,
                "POST",
                f"{BASE_URL}/paper/batch",
                params={"fields": BATCH_FIELDS},
                json={"ids": chunk},
                **_RETRY,
            )
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 400:
                raise
            if len(chunk) == 1:
                logger.warning("Semantic Scholar rejected id %r (400); dropping it", chunk[0])
                return [{}]
            mid = len(chunk) // 2
            return self._batch_chunk(chunk[:mid]) + self._batch_chunk(chunk[mid:])

        items = [item or {} for item in (response.json() or [])]
        self.cache.set(namespace, key, items)
        return items
