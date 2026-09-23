"""arXiv search client (spec §5.2). M1 uses arXiv only; Semantic Scholar and
OpenAlex land in M2.
"""

from __future__ import annotations

import re
import time
from xml.etree import ElementTree as ET

import httpx

from landscape.cache import DiskCache, make_key
from landscape.config import settings
from landscape.models import Paper
from landscape.ratelimit import RateLimiter

ARXIV_API_URL = "https://export.arxiv.org/api/query"
_ATOM_NS = "{http://www.w3.org/2005/Atom}"
_ID_RE = re.compile(r"abs/([\w.\-/]+?)(?:v\d+)?$")


def _clean(text: str | None) -> str:
    return " ".join((text or "").split())


def _parse_entry(entry: ET.Element) -> Paper | None:
    id_text = entry.findtext(f"{_ATOM_NS}id") or ""
    match = _ID_RE.search(id_text)
    if not match:
        return None
    arxiv_id = match.group(1)

    title = _clean(entry.findtext(f"{_ATOM_NS}title"))
    abstract = _clean(entry.findtext(f"{_ATOM_NS}summary"))
    if not title or not abstract:
        return None

    authors = [
        _clean(name.text) for name in entry.findall(f"{_ATOM_NS}author/{_ATOM_NS}name") if name.text
    ]
    published = entry.findtext(f"{_ATOM_NS}published") or ""
    year = int(published[:4]) if published[:4].isdigit() else None

    return Paper(
        paper_id=f"arxiv:{arxiv_id}",
        title=title,
        abstract=abstract,
        authors=authors,
        year=year,
        venue=None,
        url=f"https://arxiv.org/abs/{arxiv_id}",
        citation_count=None,
        influential_citation_count=None,
        reference_ids=[],
        sources=["arxiv"],
    )


def _get_with_retry(
    client: httpx.Client, url: str, params: dict, attempts: int = 3
) -> httpx.Response:
    delay = 1.0
    for attempt in range(attempts):
        try:
            response = client.get(url, params=params)
            response.raise_for_status()
            return response
        except (httpx.HTTPStatusError, httpx.TransportError):
            if attempt == attempts - 1:
                raise
            time.sleep(delay)
            delay *= 2
    raise AssertionError("unreachable")  # pragma: no cover


class ArxivClient:
    def __init__(
        self,
        http_client: httpx.Client | None = None,
        cache: DiskCache | None = None,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        self._http_client = http_client
        self.cache = cache or DiskCache()
        self.rate_limiter = rate_limiter or RateLimiter(settings.arxiv_min_seconds_between_requests)

    @property
    def http_client(self) -> httpx.Client:
        if self._http_client is None:
            self._http_client = httpx.Client(timeout=30.0, follow_redirects=True)
        return self._http_client

    def search(self, query: str, max_results: int | None = None) -> list[Paper]:
        """Search arXiv for `query`, cached by (query, max_results).

        Issues two searches and merges the results: a broad `all:` search
        (as before), plus a `ti:"..."` exact-title-phrase search. The title
        search is purely additive (never removes a broad-search hit) — it
        exists because arXiv's own relevance ranking buries old, foundational
        papers under a flood of later papers that just happen to use the same
        broad terminology (verified empirically: a plain `all:` search for
        "Dense Passage Retrieval" doesn't surface the original DPR paper
        anywhere in 30 results out of ~130k total hits, while `ti:"Dense
        Passage Retrieval"` finds it at rank 9 of only 39 title matches) — see
        DECISIONS.md.
        """
        max_results = max_results or settings.arxiv_results_per_query
        namespace = "arxiv"
        key = make_key(query, max_results)

        cached = self.cache.get(namespace, key)
        if cached is not None:
            return [Paper.model_validate(item) for item in cached]

        broad = self._fetch(f"all:{query}", max_results)
        title_exact = self._fetch(f'ti:"{query}"', max_results)

        papers = list(broad)
        seen_ids = {p.paper_id for p in papers}
        for paper in title_exact:
            if paper.paper_id not in seen_ids:
                papers.append(paper)
                seen_ids.add(paper.paper_id)

        self.cache.set(namespace, key, [p.model_dump(mode="json") for p in papers])
        return papers

    def _fetch(self, search_query: str, max_results: int) -> list[Paper]:
        self.rate_limiter.wait()
        response = _get_with_retry(
            self.http_client,
            ARXIV_API_URL,
            {"search_query": search_query, "start": 0, "max_results": max_results},
        )
        root = ET.fromstring(response.text)
        return [
            paper
            for entry in root.findall(f"{_ATOM_NS}entry")
            if (paper := _parse_entry(entry)) is not None
        ]
