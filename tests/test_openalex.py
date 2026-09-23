import httpx

from landscape.cache import DiskCache
from landscape.ratelimit import RateLimiter
from landscape.sources.openalex import OpenAlexClient, canonical_id, to_paper


def make_client(tmp_path, handler):
    transport = httpx.MockTransport(handler)
    return OpenAlexClient(
        http_client=httpx.Client(transport=transport),
        cache=DiskCache(tmp_path),
        rate_limiter=RateLimiter(0),
    )


def test_canonical_id_recovers_arxiv_id_from_arxiv_doi():
    assert (
        canonical_id("https://openalex.org/W123", "https://doi.org/10.48550/arXiv.2005.11401")
        == "arxiv:2005.11401"
    )


def test_canonical_id_uses_doi_when_not_arxiv():
    assert canonical_id("https://openalex.org/W123", "https://doi.org/10.1145/x") == "doi:10.1145/x"


def test_canonical_id_falls_back_to_openalex_id():
    assert canonical_id("https://openalex.org/W123", None) == "openalex:W123"


def test_to_paper_reconstructs_abstract_and_parses_fields():
    item = {
        "id": "https://openalex.org/W2741809807",
        "doi": "https://doi.org/10.48550/arXiv.2004.04906",
        "title": "Dense Passage Retrieval",
        "abstract_inverted_index": {"We": [0], "introduce": [1], "DPR.": [2]},
        "publication_year": 2020,
        "primary_location": {
            "source": {"display_name": "EMNLP"},
            "landing_page_url": "https://example.com/paper",
        },
        "authorships": [{"author": {"display_name": "Vladimir Karpukhin"}}],
        "cited_by_count": 500,
    }
    paper = to_paper(item)
    assert paper.paper_id == "arxiv:2004.04906"
    assert paper.abstract == "We introduce DPR."
    assert paper.authors == ["Vladimir Karpukhin"]
    assert paper.venue == "EMNLP"
    assert paper.citation_count == 500
    assert paper.url == "https://example.com/paper"
    assert paper.sources == ["openalex"]


def test_to_paper_drops_items_with_no_abstract():
    assert to_paper({"title": "T", "abstract_inverted_index": None}) is None
    assert to_paper({"title": "T"}) is None


def test_search_parses_results_and_caches(tmp_path):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "id": "https://openalex.org/W1",
                        "doi": None,
                        "title": "A Paper",
                        "abstract_inverted_index": {"Hello": [0], "world.": [1]},
                        "publication_year": 2022,
                        "cited_by_count": 3,
                    },
                    {"id": "https://openalex.org/W2", "title": "No Abstract"},
                ]
            },
        )

    client = make_client(tmp_path, handler)

    papers = client.search("retrieval", limit=5)
    papers_again = client.search("retrieval", limit=5)

    assert len(papers) == 1
    assert papers[0].paper_id == "openalex:W1"
    assert papers == papers_again
    assert len(calls) == 1


def test_search_sends_api_key_when_configured(tmp_path, monkeypatch):
    from landscape.config import settings

    monkeypatch.setattr(settings, "openalex_api_key", "secret-key")
    seen_params = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_params.append(dict(request.url.params))
        return httpx.Response(200, json={"results": []})

    client = make_client(tmp_path, handler)
    client.search("x")

    assert seen_params[0]["api_key"] == "secret-key"
