from unittest.mock import MagicMock

import httpx

from landscape.config import settings
from landscape.models import Paper
from landscape.pipeline.retrieve import (
    enrich_with_semantic_scholar,
    merge_papers,
    retrieve_candidates,
    snowball_references,
)


def make_paper(paper_id, title, abstract="some abstract", **kwargs):
    return Paper(
        paper_id=paper_id, title=title, abstract=abstract, url=f"https://x/{paper_id}", **kwargs
    )


def make_sources(arxiv=None, s2=None, openalex=None):
    arxiv_client = MagicMock()
    arxiv_client.search.side_effect = arxiv if arxiv is not None else (lambda q: [])
    s2_client = MagicMock()
    s2_client.search.side_effect = s2 if s2 is not None else (lambda q: [])
    s2_client.batch.side_effect = lambda ids: [{} for _ in ids]
    openalex_client = MagicMock()
    openalex_client.search.side_effect = openalex if openalex is not None else (lambda q: [])
    return arxiv_client, s2_client, openalex_client


def make_llm(embedding=None):
    llm = MagicMock()
    llm.embed.side_effect = lambda texts: [embedding or [1.0, 0.0] for _ in texts]
    return llm


def test_retrieve_dedupes_across_sources_sharing_a_canonical_id():
    arxiv_client, s2_client, openalex_client = make_sources(
        arxiv=lambda q: [make_paper("arxiv:1", "A Great Paper", sources=["arxiv"])],
        s2=lambda q: [
            make_paper("arxiv:1", "A Great Paper", citation_count=42, sources=["semantic_scholar"])
        ],
    )
    llm = make_llm()

    candidates = retrieve_candidates("topic", ["q1"], arxiv_client, s2_client, openalex_client, llm)

    assert len(candidates) == 1
    assert candidates[0].paper_id == "arxiv:1"
    assert candidates[0].citation_count == 42
    assert set(candidates[0].sources) == {"arxiv", "semantic_scholar"}


def test_retrieve_dedupes_by_normalized_title_across_schemes():
    arxiv_client, s2_client, openalex_client = make_sources(
        arxiv=lambda q: [make_paper("arxiv:1", "A Great Paper", sources=["arxiv"])],
        openalex=lambda q: [make_paper("openalex:W1", "A Great Paper!", sources=["openalex"])],
    )
    llm = make_llm()

    candidates = retrieve_candidates("topic", ["q1"], arxiv_client, s2_client, openalex_client, llm)

    assert len(candidates) == 1
    assert candidates[0].paper_id == "arxiv:1"  # arXiv id wins over openalex id
    assert set(candidates[0].sources) == {"arxiv", "openalex"}


def test_retrieve_drops_candidates_with_no_abstract():
    arxiv_client, s2_client, openalex_client = make_sources(
        arxiv=lambda q: [
            make_paper("arxiv:1", "Has Abstract", abstract="text"),
            make_paper("arxiv:2", "No Abstract", abstract=""),
        ]
    )
    llm = make_llm()

    candidates = retrieve_candidates("topic", ["q1"], arxiv_client, s2_client, openalex_client, llm)

    assert [p.paper_id for p in candidates] == ["arxiv:1"]


def test_retrieve_caps_at_max_candidate_pool(monkeypatch):
    monkeypatch.setattr(settings, "max_candidate_pool", 3)
    arxiv_client, s2_client, openalex_client = make_sources(
        arxiv=lambda q: [make_paper(f"arxiv:{i}", f"Title {i}") for i in range(10)]
    )
    llm = make_llm()

    candidates = retrieve_candidates("topic", ["q1"], arxiv_client, s2_client, openalex_client, llm)

    assert len(candidates) == 3


def test_enrich_with_semantic_scholar_backfills_and_builds_reference_pool():
    candidates = [make_paper("arxiv:1", "P1", citation_count=None)]
    s2_client = MagicMock()
    s2_client.batch.return_value = [
        {
            "paperId": "h1",
            "title": "P1",
            "abstract": "some abstract",
            "citationCount": 7,
            "venue": "NeurIPS",
            "externalIds": {"ArXiv": "1"},
            "references": [
                {
                    "paperId": "refhash",
                    "title": "Foundational Paper",
                    "abstract": "ref abstract",
                    "externalIds": {"ArXiv": "0001"},
                }
            ],
        }
    ]

    enriched, reference_pool = enrich_with_semantic_scholar(candidates, s2_client)

    assert enriched[0].citation_count == 7
    assert enriched[0].venue == "NeurIPS"
    assert enriched[0].reference_ids == ["arxiv:0001"]
    assert "arxiv:0001" in reference_pool
    assert reference_pool["arxiv:0001"].title == "Foundational Paper"


def test_enrich_skips_candidates_s2_cannot_look_up():
    candidates = [make_paper("openalex:W1", "P1")]
    s2_client = MagicMock()

    enriched, reference_pool = enrich_with_semantic_scholar(candidates, s2_client)

    assert enriched == candidates
    assert reference_pool == {}
    s2_client.batch.assert_not_called()


def test_snowball_adds_references_shared_by_enough_top_candidates(monkeypatch):
    monkeypatch.setattr(settings, "snowball_top_n_candidates", 10)
    monkeypatch.setattr(settings, "snowball_min_shared_references", 2)
    monkeypatch.setattr(settings, "snowball_max_extra_papers", 30)

    shared_ref = "arxiv:0001"
    candidates = [
        make_paper("arxiv:1", "P1", citation_count=10, reference_ids=[shared_ref]),
        make_paper("arxiv:2", "P2", citation_count=10, reference_ids=[shared_ref]),
        make_paper("arxiv:3", "P3", citation_count=10, reference_ids=["arxiv:0002"]),
    ]
    reference_pool = {
        shared_ref: make_paper(shared_ref, "Foundational Paper"),
        "arxiv:0002": make_paper("arxiv:0002", "Rarely Cited Paper"),
    }
    llm = make_llm()

    extra = snowball_references(candidates, reference_pool, "topic", ["topic"], llm)

    assert [p.paper_id for p in extra] == [shared_ref]
    assert "snowball" in extra[0].sources


def test_snowball_excludes_references_already_in_candidates():
    candidates = [
        make_paper("arxiv:1", "P1", citation_count=10, reference_ids=["arxiv:2"]),
        make_paper("arxiv:2", "P2", citation_count=10, reference_ids=["arxiv:1"]),
    ]
    reference_pool = {"arxiv:1": candidates[0], "arxiv:2": candidates[1]}
    llm = make_llm()

    extra = snowball_references(candidates, reference_pool, "topic", ["topic"], llm)

    assert extra == []


def _rate_limited_response() -> httpx.Response:
    return httpx.Response(429, request=httpx.Request("GET", "https://x"))


def test_retrieve_degrades_gracefully_when_s2_search_is_rate_limited():
    arxiv_client, s2_client, openalex_client = make_sources(
        arxiv=lambda q: [make_paper("arxiv:1", "P1", sources=["arxiv"])],
    )
    s2_client.search.side_effect = httpx.HTTPStatusError(
        "429", request=httpx.Request("GET", "https://x"), response=_rate_limited_response()
    )
    s2_client.batch.side_effect = lambda ids: [{} for _ in ids]
    llm = make_llm()

    candidates = retrieve_candidates("topic", ["q1"], arxiv_client, s2_client, openalex_client, llm)

    assert [p.paper_id for p in candidates] == ["arxiv:1"]


def test_retrieve_degrades_gracefully_when_s2_batch_is_rate_limited():
    arxiv_client, s2_client, openalex_client = make_sources(
        arxiv=lambda q: [make_paper("arxiv:1", "P1", sources=["arxiv"])],
    )
    s2_client.batch.side_effect = httpx.HTTPStatusError(
        "429", request=httpx.Request("POST", "https://x"), response=_rate_limited_response()
    )
    llm = make_llm()

    candidates = retrieve_candidates("topic", ["q1"], arxiv_client, s2_client, openalex_client, llm)

    assert [p.paper_id for p in candidates] == ["arxiv:1"]
    assert candidates[0].citation_count is None  # enrichment was skipped, not crashed


def test_enrich_returns_unenriched_candidates_when_batch_fails():
    candidates = [make_paper("arxiv:1", "P1")]
    s2_client = MagicMock()
    s2_client.batch.side_effect = httpx.HTTPStatusError(
        "429", request=httpx.Request("POST", "https://x"), response=_rate_limited_response()
    )

    enriched, reference_pool = enrich_with_semantic_scholar(candidates, s2_client)

    assert enriched == candidates
    assert reference_pool == {}


# --- merge_papers ------------------------------------------------------------------


def test_merge_papers_keeps_the_better_precedence_id_whichever_side_it_is_on():
    doi_first = make_paper("doi:10.1/x", "Title", sources=["openalex"])
    arxiv_second = make_paper("arxiv:1", "Title", sources=["arxiv"])

    merged = merge_papers(doi_first, arxiv_second)

    assert merged.paper_id == "arxiv:1"
    assert merged.sources == ["arxiv", "openalex"]
    assert merge_papers(arxiv_second, doi_first).paper_id == "arxiv:1"


def test_merge_papers_fills_gaps_and_takes_the_larger_citation_count():
    a = make_paper("arxiv:1", "Title", year=2020, citation_count=10, reference_ids=["arxiv:9"])
    b = make_paper(
        "arxiv:1",
        "Title",
        venue="NeurIPS",
        citation_count=50,
        influential_citation_count=5,
        reference_ids=["arxiv:9", "arxiv:8"],
    )

    merged = merge_papers(a, b)

    assert (merged.year, merged.venue) == (2020, "NeurIPS")
    assert (merged.citation_count, merged.influential_citation_count) == (50, 5)
    assert merged.reference_ids == ["arxiv:9", "arxiv:8"]


def test_merge_papers_never_overwrites_a_known_count_with_a_missing_one():
    known = make_paper("arxiv:1", "Title", citation_count=7)
    unknown = make_paper("arxiv:1", "Title")

    assert merge_papers(known, unknown).citation_count == 7
    assert merge_papers(unknown, known).citation_count == 7
    assert merge_papers(unknown, unknown).citation_count is None
