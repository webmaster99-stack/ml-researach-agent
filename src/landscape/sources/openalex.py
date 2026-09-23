"""OpenAlex works-search client (spec §5.2).

**Access requirements (checked 2026-09-22, per spec §5.2's instruction to
verify before building this client — see DECISIONS.md):** OpenAlex retired
its mailto-based "polite pool" on 2026-02-13 and now requires a free API
key for a usable rate limit — 100,000 credits/day authenticated vs. 100/day
unauthenticated (testing only). Get a free key at
https://openalex.org/settings/api and send it as `api_key=<key>`.
"""

from __future__ import annotations

import httpx

from landscape.cache import DiskCache, make_key
from landscape.config import settings
from landscape.models import Paper
from landscape.ratelimit import RateLimiter
from landscape.sources._http import get_with_retry

BASE_URL = "https://api.openalex.org/works"

# arXiv assigns every preprint a DOI of this form; OpenAlex often has that DOI
# but no separate arXiv field, so this is how we recover the canonical arXiv id.
_ARXIV_DOI_PREFIX = "10.48550/arxiv."


def _reconstruct_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    """OpenAlex stores abstracts as {word: [positions]} to dodge publisher
    copyright on the full text; put it back in reading order."""
    if not inverted_index:
        return ""
    positions: dict[int, str] = {}
    for word, idxs in inverted_index.items():
        for idx in idxs:
            positions[idx] = word
    return " ".join(positions[i] for i in sorted(positions))


def canonical_id(openalex_id: str, doi: str | None) -> str:
    """arXiv id (recovered from an arXiv-assigned DOI) > DOI > OpenAlex's
    own id (spec §6 precedence)."""
    if doi:
        doi_clean = doi.removeprefix("https://doi.org/").lower()
        if doi_clean.startswith(_ARXIV_DOI_PREFIX):
            return f"arxiv:{doi_clean[len(_ARXIV_DOI_PREFIX) :]}"
        return f"doi:{doi_clean}"
    return f"openalex:{openalex_id.rsplit('/', 1)[-1]}"


def to_paper(item: dict) -> Paper | None:
    title = item.get("title") or item.get("display_name")
    abstract = _reconstruct_abstract(item.get("abstract_inverted_index"))
    if not title or not abstract:
        return None

    openalex_id = item.get("id", "")
    doi = item.get("doi")
    authors = [
        authorship["author"]["display_name"]
        for authorship in (item.get("authorships") or [])
        if authorship.get("author", {}).get("display_name")
    ]
    primary_location = item.get("primary_location") or {}
    venue = (primary_location.get("source") or {}).get("display_name")
    url = primary_location.get("landing_page_url") or doi or openalex_id

    return Paper(
        paper_id=canonical_id(openalex_id, doi),
        title=title,
        abstract=abstract,
        authors=authors,
        year=item.get("publication_year"),
        venue=venue,
        url=url or "",
        citation_count=item.get("cited_by_count"),
        influential_citation_count=None,  # OpenAlex has no equivalent metric
        reference_ids=[],  # snowballing uses S2's reference data only (spec §5.2)
        sources=["openalex"],
    )


class OpenAlexClient:
    def __init__(
        self,
        http_client: httpx.Client | None = None,
        cache: DiskCache | None = None,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        self._http_client = http_client
        self.cache = cache or DiskCache()
        self.rate_limiter = rate_limiter or RateLimiter(
            settings.openalex_min_seconds_between_requests
        )

    @property
    def http_client(self) -> httpx.Client:
        if self._http_client is None:
            self._http_client = httpx.Client(timeout=30.0, follow_redirects=True)
        return self._http_client

    def search(self, query: str, limit: int | None = None) -> list[Paper]:
        """Search OpenAlex works for `query`, cached by (query, limit)."""
        limit = limit or settings.openalex_results_per_query
        namespace = "openalex"
        key = make_key(query, limit)

        cached = self.cache.get(namespace, key)
        if cached is not None:
            return [Paper.model_validate(item) for item in cached]

        params: dict[str, object] = {"search": query, "per_page": limit}
        if settings.openalex_api_key:
            params["api_key"] = settings.openalex_api_key

        self.rate_limiter.wait()
        response = get_with_retry(self.http_client, "GET", BASE_URL, params=params)
        results = response.json().get("results") or []
        papers = [paper for item in results if (paper := to_paper(item)) is not None]

        self.cache.set(namespace, key, [p.model_dump(mode="json") for p in papers])
        return papers
