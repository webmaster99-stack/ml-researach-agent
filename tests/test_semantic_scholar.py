import json

import httpx

from landscape.cache import DiskCache
from landscape.ratelimit import RateLimiter
from landscape.sources.semantic_scholar import (
    SemanticScholarClient,
    canonical_id,
    reference_papers,
    s2_batch_id,
    to_paper,
)


def make_client(tmp_path, handler):
    transport = httpx.MockTransport(handler)
    return SemanticScholarClient(
        http_client=httpx.Client(transport=transport),
        cache=DiskCache(tmp_path),
        rate_limiter=RateLimiter(0),
    )


def test_canonical_id_prefers_arxiv_then_doi_then_s2():
    assert canonical_id({"ArXiv": "2005.11401", "DOI": "10.1/x"}, "hash") == "arxiv:2005.11401"
    assert canonical_id({"DOI": "10.1/X"}, "hash") == "doi:10.1/x"
    assert canonical_id({}, "hash") == "s2:hash"
    assert canonical_id(None, "hash") == "s2:hash"


def test_s2_batch_id_maps_schemes():
    assert s2_batch_id("arxiv:2005.11401") == "ARXIV:2005.11401"
    assert s2_batch_id("doi:10.1/x") == "DOI:10.1/x"
    assert s2_batch_id("s2:abcd") == "abcd"
    assert s2_batch_id("openalex:W123") is None


def test_to_paper_drops_items_missing_title_or_abstract():
    assert to_paper(None) is None
    assert to_paper({}) is None
    assert to_paper({"title": "T", "abstract": None}) is None


def test_to_paper_parses_fields():
    item = {
        "paperId": "hash1",
        "title": "A Great Paper",
        "abstract": "We do things.",
        "year": 2021,
        "venue": "NeurIPS",
        "authors": [{"name": "A"}, {"name": "B"}],
        "citationCount": 100,
        "influentialCitationCount": 10,
        "externalIds": {"ArXiv": "2101.00001"},
    }
    paper = to_paper(item)
    assert paper.paper_id == "arxiv:2101.00001"
    assert paper.title == "A Great Paper"
    assert paper.authors == ["A", "B"]
    assert paper.citation_count == 100
    assert paper.influential_citation_count == 10
    assert paper.venue == "NeurIPS"
    assert paper.sources == ["semantic_scholar"]


def test_to_paper_collects_reference_ids():
    item = {
        "paperId": "hash1",
        "title": "T",
        "abstract": "A",
        "externalIds": {},
        "references": [
            {
                "paperId": "refhash",
                "title": "Ref",
                "abstract": "abs",
                "externalIds": {"DOI": "10.1/r"},
            },
            {"paperId": "norefabstract", "title": "No abstract ref", "abstract": None},
        ],
    }
    paper = to_paper(item)
    assert paper.reference_ids == ["doi:10.1/r"]


def test_reference_papers_returns_full_records():
    item = {
        "title": "T",
        "abstract": "A",
        "references": [
            {
                "paperId": "refhash",
                "title": "Ref",
                "abstract": "ref abstract",
                "externalIds": {"ArXiv": "1999.00001"},
                "citationCount": 5,
            },
            {"paperId": "bad", "title": "No abstract", "abstract": None},
        ],
    }
    refs = reference_papers(item)
    assert len(refs) == 1
    assert refs[0].paper_id == "arxiv:1999.00001"
    assert refs[0].citation_count == 5


def test_search_parses_and_caches(tmp_path):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "paperId": "hash1",
                        "title": "Dense Passage Retrieval",
                        "abstract": "We introduce DPR.",
                        "year": 2020,
                        "externalIds": {"ArXiv": "2004.04906"},
                        "citationCount": 50,
                    },
                    {"paperId": "hash2", "title": "No Abstract", "abstract": None},
                ]
            },
        )

    client = make_client(tmp_path, handler)

    papers = client.search("dense retrieval", limit=10)
    papers_again = client.search("dense retrieval", limit=10)

    assert len(papers) == 1
    assert papers[0].paper_id == "arxiv:2004.04906"
    assert papers == papers_again
    assert len(calls) == 1


def test_http_client_sends_api_key_header_when_configured(tmp_path, monkeypatch):
    from landscape.config import settings

    monkeypatch.setattr(settings, "s2_api_key", "secret-key")
    client = SemanticScholarClient(cache=DiskCache(tmp_path))

    assert client.http_client.headers.get("x-api-key") == "secret-key"


def test_batch_returns_raw_items_and_caches(tmp_path):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        body = json.loads(request.content)
        assert body["ids"] == ["ARXIV:2005.11401", "DOI:10.1/x"]
        return httpx.Response(
            200,
            json=[
                {"paperId": "h1", "title": "P1", "abstract": "a1"},
                None,
            ],
        )

    client = make_client(tmp_path, handler)

    items = client.batch(["ARXIV:2005.11401", "DOI:10.1/x"])
    items_again = client.batch(["ARXIV:2005.11401", "DOI:10.1/x"])

    assert items[0]["title"] == "P1"
    assert items[1] == {}
    assert items == items_again
    assert len(calls) == 1


def test_batch_empty_ids_makes_no_call(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("should not be called")

    client = make_client(tmp_path, handler)
    assert client.batch([]) == []


def test_batch_bisects_on_400_and_isolates_the_bad_id(tmp_path):
    from unittest.mock import patch

    calls = []
    all_ids = ["ARXIV:1", "BAD:1", "ARXIV:2", "ARXIV:3"]

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        ids = json.loads(request.content)["ids"]
        if "BAD:1" in ids:
            return httpx.Response(400, json={"message": "bad id"})
        return httpx.Response(200, json=[{"paperId": i, "title": i, "abstract": "a"} for i in ids])

    client = make_client(tmp_path, handler)

    with patch("landscape.sources._http.time.sleep"):
        items = client.batch(all_ids)

    bad_index = all_ids.index("BAD:1")
    assert items[bad_index] == {}
    assert all(items[i]["title"] == all_ids[i] for i in range(4) if i != bad_index)
    assert len(calls) > 1  # the top-level 400 forced at least one bisection


def test_batch_falls_back_to_placeholders_on_a_persistent_error_without_bisecting(tmp_path):
    from unittest.mock import patch

    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(500, json={"message": "server error"})

    client = make_client(tmp_path, handler)

    with patch("landscape.sources._http.time.sleep"):
        items = client.batch(["ARXIV:1", "ARXIV:2"])

    assert items == [{}, {}]  # the whole call doesn't fail; this chunk just comes back empty
    assert len(calls) == 5  # S2 retries a 500 up to 5 attempts, no bisection


def test_batch_keeps_a_succeeding_chunks_results_when_another_chunk_fails(tmp_path, monkeypatch):
    from unittest.mock import patch

    from landscape.config import settings

    # Force the unauthenticated chunk-size path regardless of a real S2_API_KEY
    # in this repo's .env, and make it small enough to produce two chunks.
    monkeypatch.setattr(settings, "s2_api_key", "")
    monkeypatch.setattr(settings, "s2_unauthenticated_batch_chunk_size", 2)
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        ids = json.loads(request.content)["ids"]
        if ids == ["BAD:1", "BAD:2"]:
            return httpx.Response(500, json={"message": "server error"})
        return httpx.Response(200, json=[{"paperId": i, "title": i, "abstract": "a"} for i in ids])

    client = make_client(tmp_path, handler)

    with patch("landscape.sources._http.time.sleep"):
        items = client.batch(["GOOD:1", "GOOD:2", "BAD:1", "BAD:2"])

    assert items[0]["title"] == "GOOD:1"
    assert items[1]["title"] == "GOOD:2"
    assert items[2] == {}
    assert items[3] == {}

    # the failed chunk wasn't cached, so a later call retries it, not the successful one
    calls.clear()
    with patch("landscape.sources._http.time.sleep"):
        client.batch(["GOOD:1", "GOOD:2", "BAD:1", "BAD:2"])
    retried_ids = [json.loads(c.content)["ids"] for c in calls]
    assert ["GOOD:1", "GOOD:2"] not in retried_ids
    assert retried_ids == [["BAD:1", "BAD:2"]] * 5


def test_search_backs_off_longer_on_429_than_the_default(tmp_path):
    from unittest.mock import patch

    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) < 4:
            return httpx.Response(429, json={"message": "Too Many Requests"})
        return httpx.Response(200, json={"data": []})

    client = make_client(tmp_path, handler)

    with patch("landscape.sources._http.time.sleep") as sleep:
        client.search("rag")

    assert len(calls) == 4  # survives three 429s, which the 3-attempt default would not
    assert [c.args[0] for c in sleep.call_args_list] == [2.0, 4.0, 8.0]
