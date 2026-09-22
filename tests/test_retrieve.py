from unittest.mock import MagicMock

from landscape.config import settings
from landscape.models import Paper
from landscape.pipeline.retrieve import retrieve_candidates


def make_paper(paper_id, title, abstract="some abstract"):
    return Paper(paper_id=paper_id, title=title, abstract=abstract, url=f"https://x/{paper_id}")


def test_retrieve_dedupes_by_paper_id_and_normalized_title():
    client = MagicMock()
    client.search.side_effect = [
        [make_paper("arxiv:1", "A Great Paper")],
        [make_paper("arxiv:1", "A Great Paper"), make_paper("arxiv:2", "A Great Paper!")],
    ]

    candidates = retrieve_candidates(["q1", "q2"], client)

    assert [p.paper_id for p in candidates] == ["arxiv:1"]


def test_retrieve_drops_candidates_with_no_abstract():
    client = MagicMock()
    client.search.return_value = [
        make_paper("arxiv:1", "Has Abstract", abstract="text"),
        make_paper("arxiv:2", "No Abstract", abstract=""),
    ]

    candidates = retrieve_candidates(["q1"], client)

    assert [p.paper_id for p in candidates] == ["arxiv:1"]


def test_retrieve_caps_at_max_candidate_pool(monkeypatch):
    monkeypatch.setattr(settings, "max_candidate_pool", 3)
    client = MagicMock()
    client.search.return_value = [make_paper(f"arxiv:{i}", f"Title {i}") for i in range(10)]

    candidates = retrieve_candidates(["q1"], client)

    assert len(candidates) == 3
