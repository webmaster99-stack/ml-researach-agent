from unittest.mock import patch

import httpx

from landscape.cache import DiskCache
from landscape.ratelimit import RateLimiter
from landscape.sources.arxiv import ArxivClient

SAMPLE_ATOM_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2005.11401v4</id>
    <published>2020-05-22T20:59:57Z</published>
    <title>
      Retrieval-Augmented Generation for
  Knowledge-Intensive NLP Tasks
    </title>
    <summary>  We build a RAG system.  </summary>
    <author><name>Patrick Lewis</name></author>
    <author><name>Ethan Perez</name></author>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2004.04906v3</id>
    <published>2020-04-10T00:00:00Z</published>
    <title>Dense Passage Retrieval for Open-Domain Question Answering</title>
    <summary>We introduce DPR.</summary>
    <author><name>Vladimir Karpukhin</name></author>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/9999.99999v1</id>
    <published>2021-01-01T00:00:00Z</published>
    <title>No Abstract Paper</title>
    <summary></summary>
    <author><name>Nobody</name></author>
  </entry>
</feed>
"""


def make_client(tmp_path, handler):
    transport = httpx.MockTransport(handler)
    return ArxivClient(
        http_client=httpx.Client(transport=transport),
        cache=DiskCache(tmp_path),
        rate_limiter=RateLimiter(0),
    )


def test_search_parses_entries_and_drops_missing_abstract(tmp_path):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, text=SAMPLE_ATOM_XML)

    client = make_client(tmp_path, handler)

    papers = client.search("retrieval augmented generation", max_results=10)

    assert len(papers) == 2
    assert papers[0].paper_id == "arxiv:2005.11401"
    assert papers[0].title == "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"
    assert papers[0].abstract == "We build a RAG system."
    assert papers[0].authors == ["Patrick Lewis", "Ethan Perez"]
    assert papers[0].year == 2020
    assert papers[0].url == "https://arxiv.org/abs/2005.11401"
    assert papers[0].sources == ["arxiv"]
    # one broad `all:` search plus one `ti:"..."` title-phrase search, merged/deduped
    assert len(calls) == 2
    search_queries = [dict(c.url.params)["search_query"] for c in calls]
    assert "all:retrieval augmented generation" in search_queries
    assert 'ti:"retrieval augmented generation"' in search_queries


def test_search_second_call_is_served_from_cache(tmp_path):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, text=SAMPLE_ATOM_XML)

    client = make_client(tmp_path, handler)

    first = client.search("RAG", max_results=10)
    second = client.search("RAG", max_results=10)

    assert first == second
    assert len(calls) == 2  # both HTTP calls happen on the first search() only


def test_search_retries_transient_failure(tmp_path):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(503, text="temporarily unavailable")
        return httpx.Response(200, text=SAMPLE_ATOM_XML)

    client = make_client(tmp_path, handler)

    with patch("landscape.sources.arxiv.time.sleep"):
        papers = client.search("RAG", max_results=10)

    assert len(papers) == 2
    # 1st fetch: fails once then retries successfully (2 calls); 2nd fetch succeeds (1 call)
    assert len(calls) == 3
