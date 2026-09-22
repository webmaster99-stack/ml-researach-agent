from types import SimpleNamespace
from unittest.mock import MagicMock

from landscape.cache import DiskCache
from landscape.llm import CostTracker, LLMClient
from landscape.models import Extraction, Paper
from landscape.pipeline.synthesize import _ClusterLabel, build_themes


def fake_parse_response(parsed):
    message = SimpleNamespace(parsed=parsed, refusal=None)
    choice = SimpleNamespace(message=message)
    usage = SimpleNamespace(prompt_tokens=50, completion_tokens=30)
    return SimpleNamespace(choices=[choice], usage=usage)


def make_llm(tmp_path, label: _ClusterLabel):
    openai_mock = MagicMock()
    openai_mock.chat.completions.parse.return_value = fake_parse_response(label)
    return LLMClient(client=openai_mock, cache=DiskCache(tmp_path), tracker=CostTracker())


def make_paper(paper_id, title):
    return Paper(paper_id=paper_id, title=title, abstract="abstract", url=f"https://x/{paper_id}")


def make_extraction(paper_id):
    return Extraction(paper_id=paper_id, problem="p", method="m", results="r", contribution="c")


def test_build_themes_empty_papers_returns_no_themes(tmp_path):
    llm = make_llm(tmp_path, _ClusterLabel(name="n", description="d", anchor_paper_ids=[]))

    themes = build_themes([], {}, {}, llm)

    assert themes == []


def test_build_themes_single_cluster_falls_back_to_first_paper_as_anchor(tmp_path):
    # Only two papers -> max_k < 2, so everything lands in one cluster.
    papers = [make_paper("arxiv:1", "A"), make_paper("arxiv:2", "B")]
    extractions = {"arxiv:1": make_extraction("arxiv:1"), "arxiv:2": make_extraction("arxiv:2")}
    embeddings = {"arxiv:1": [1.0, 0.0], "arxiv:2": [0.9, 0.1]}
    # The model hallucinates an anchor id that doesn't exist in the cluster.
    llm = make_llm(
        tmp_path, _ClusterLabel(name="Theme", description="desc", anchor_paper_ids=["arxiv:99"])
    )

    themes = build_themes(papers, extractions, embeddings, llm)

    assert len(themes) == 1
    assert set(themes[0].paper_ids) == {"arxiv:1", "arxiv:2"}
    assert themes[0].anchor_paper_ids == ["arxiv:1"]


def test_build_themes_keeps_valid_anchor_ids(tmp_path):
    papers = [make_paper("arxiv:1", "A"), make_paper("arxiv:2", "B")]
    extractions = {"arxiv:1": make_extraction("arxiv:1"), "arxiv:2": make_extraction("arxiv:2")}
    embeddings = {"arxiv:1": [1.0, 0.0], "arxiv:2": [0.9, 0.1]}
    llm = make_llm(
        tmp_path, _ClusterLabel(name="Theme", description="desc", anchor_paper_ids=["arxiv:2"])
    )

    themes = build_themes(papers, extractions, embeddings, llm)

    assert themes[0].anchor_paper_ids == ["arxiv:2"]
