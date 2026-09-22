from unittest.mock import MagicMock

from landscape.models import Paper
from landscape.pipeline.rank import rank_by_embedding


def make_paper(paper_id, title):
    return Paper(paper_id=paper_id, title=title, abstract="abstract", url=f"https://x/{paper_id}")


def test_rank_by_embedding_sorts_by_similarity_and_caps_top_n():
    papers = [make_paper("arxiv:1", "A"), make_paper("arxiv:2", "B"), make_paper("arxiv:3", "C")]
    llm = MagicMock()
    # query embedding, then candidate embeddings (in that call order)
    llm.embed.side_effect = [
        [[1.0, 0.0]],  # topic query vector
        [[1.0, 0.0], [0.0, 1.0], [0.9, 0.1]],  # candidate vectors, in `papers` order
    ]

    ranked, embeddings = rank_by_embedding("topic", ["topic"], papers, llm, top_n=2)

    assert [p.paper_id for p, _score in ranked] == ["arxiv:1", "arxiv:3"]
    assert set(embeddings) == {"arxiv:1", "arxiv:2", "arxiv:3"}


def test_rank_by_embedding_returns_empty_for_no_candidates():
    llm = MagicMock()

    ranked, embeddings = rank_by_embedding("topic", ["topic"], [], llm, top_n=5)

    assert ranked == []
    assert embeddings == {}
    llm.embed.assert_not_called()
