import logging
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from landscape.cache import DiskCache
from landscape.config import settings
from landscape.llm import CostTracker, LLMClient
from landscape.models import Extraction, Paper, RankedPaper, Theme
from landscape.pipeline.synthesize import (
    _choose_k,
    _ClusterLabel,
    _Overview,
    _ReadingPathResponse,
    _StepFields,
    build_edges,
    build_reading_path,
    build_themes,
    synthesize_landscape,
    write_overview,
)


def fake_parse_response(parsed):
    message = SimpleNamespace(parsed=parsed, refusal=None)
    choice = SimpleNamespace(message=message)
    usage = SimpleNamespace(prompt_tokens=50, completion_tokens=30)
    return SimpleNamespace(choices=[choice], usage=usage)


def make_llm(tmp_path, label: _ClusterLabel):
    openai_mock = MagicMock()
    openai_mock.chat.completions.parse.return_value = fake_parse_response(label)
    return LLMClient(client=openai_mock, cache=DiskCache(tmp_path), tracker=CostTracker())


def make_llm_with(tmp_path, *responses):
    """LLM whose successive OpenAI calls return `responses` in order."""
    openai_mock = MagicMock()
    openai_mock.chat.completions.parse.side_effect = [fake_parse_response(r) for r in responses]
    llm = LLMClient(client=openai_mock, cache=DiskCache(tmp_path), tracker=CostTracker())
    return llm, openai_mock


def make_paper(paper_id, title="T", **kwargs):
    return Paper(
        paper_id=paper_id, title=title, abstract="abstract", url=f"https://x/{paper_id}", **kwargs
    )


def make_extraction(paper_id):
    return Extraction(paper_id=paper_id, problem="p", method="m", results="r", contribution="c")


def make_ranked(paper_id, role="core_method"):
    return RankedPaper(paper_id=paper_id, relevance=8.0, role=role, reason="ok", final_score=0.5)


# --- themes -----------------------------------------------------------------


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


def _three_cluster_setup():
    """7 papers in three tight clusters (min_theme_clusters is 3): a-papers
    near the x axis, b near y, c near z. a3 is an a-paper that leans toward
    the b cluster, so b is its next-closest cluster."""
    embeddings = {
        "arxiv:a1": [1.0, 0.0, 0.0],
        "arxiv:a2": [0.99, 0.01, 0.0],
        "arxiv:a3": [0.95, 0.3, 0.0],
        "arxiv:b1": [0.0, 1.0, 0.0],
        "arxiv:b2": [0.01, 0.99, 0.0],
        "arxiv:c1": [0.0, 0.0, 1.0],
        "arxiv:c2": [0.0, 0.01, 0.99],
    }
    papers = [make_paper(i) for i in embeddings]
    extractions = {i: make_extraction(i) for i in embeddings}
    return papers, extractions, embeddings


def test_build_themes_reassigns_a_misplaced_paper_to_the_closest_other_cluster(tmp_path):
    papers, extractions, embeddings = _three_cluster_setup()

    # Flag arxiv:a3 in whichever cluster it lands; other clusters get no flags.
    def respond(*, model, messages, response_format):
        flagged = ["arxiv:a3"] if "(arxiv:a3)" in messages[-1]["content"] else []
        return fake_parse_response(
            _ClusterLabel(
                name="T", description="d", anchor_paper_ids=[], misplaced_paper_ids=flagged
            )
        )

    openai_mock = MagicMock()
    openai_mock.chat.completions.parse.side_effect = respond
    llm = LLMClient(client=openai_mock, cache=DiskCache(tmp_path), tracker=CostTracker())

    themes = build_themes(papers, extractions, embeddings, llm)

    by_paper = {pid: i for i, t in enumerate(themes) for pid in t.paper_ids}
    assert len(themes) == 3
    # a3 was flagged, so it left the a cluster for the b cluster (its next-closest).
    assert by_paper["arxiv:a3"] == by_paper["arxiv:b1"] == by_paper["arxiv:b2"]
    assert by_paper["arxiv:a1"] == by_paper["arxiv:a2"] != by_paper["arxiv:a3"]
    # Every paper is still in exactly one theme.
    assert sorted(pid for t in themes for pid in t.paper_ids) == sorted(p.paper_id for p in papers)


def test_build_themes_never_empties_a_cluster_via_misplaced_flags(tmp_path):
    papers, extractions, embeddings = _three_cluster_setup()

    # The model flags every paper in every cluster as misplaced.
    def respond(*, model, messages, response_format):
        listing = messages[-1]["content"]
        flagged = [p.paper_id for p in papers if f"({p.paper_id})" in listing]
        return fake_parse_response(
            _ClusterLabel(
                name="T", description="d", anchor_paper_ids=[], misplaced_paper_ids=flagged
            )
        )

    openai_mock = MagicMock()
    openai_mock.chat.completions.parse.side_effect = respond
    llm = LLMClient(client=openai_mock, cache=DiskCache(tmp_path), tracker=CostTracker())

    themes = build_themes(papers, extractions, embeddings, llm)

    assert all(t.paper_ids for t in themes)
    assert all(t.anchor_paper_ids and set(t.anchor_paper_ids) <= set(t.paper_ids) for t in themes)
    assert sorted(pid for t in themes for pid in t.paper_ids) == sorted(p.paper_id for p in papers)


def test_build_themes_ignores_misplaced_ids_not_in_the_cluster(tmp_path):
    papers = [make_paper("arxiv:1"), make_paper("arxiv:2")]
    extractions = {p.paper_id: make_extraction(p.paper_id) for p in papers}
    embeddings = {"arxiv:1": [1.0, 0.0], "arxiv:2": [0.9, 0.1]}
    llm = make_llm(
        tmp_path,
        _ClusterLabel(
            name="T", description="d", anchor_paper_ids=[], misplaced_paper_ids=["arxiv:404"]
        ),
    )

    themes = build_themes(papers, extractions, embeddings, llm)

    assert set(themes[0].paper_ids) == {"arxiv:1", "arxiv:2"}


# --- overview ---------------------------------------------------------------


def test_write_overview_returns_the_llm_paragraph(tmp_path):
    llm, openai_mock = make_llm_with(tmp_path, _Overview(overview="  A field overview.  "))
    themes = [Theme(name="Dense retrieval", description="d", paper_ids=["a"], anchor_paper_ids=[])]

    overview = write_overview("RAG", themes, llm)

    assert overview == "A field overview."
    user_prompt = openai_mock.chat.completions.parse.call_args.kwargs["messages"][-1]["content"]
    assert "RAG" in user_prompt
    assert "Dense retrieval" in user_prompt


def test_write_overview_without_themes_makes_no_llm_call(tmp_path):
    llm, openai_mock = make_llm_with(tmp_path)

    assert write_overview("RAG", [], llm) == ""
    openai_mock.chat.completions.parse.assert_not_called()


# --- reading path -----------------------------------------------------------


def _path_setup():
    papers = [make_paper("arxiv:1", "Survey", year=2023), make_paper("arxiv:2", "Base", year=2019)]
    papers.append(make_paper("arxiv:3", "New", year=2025))
    extractions = {p.paper_id: make_extraction(p.paper_id) for p in papers}
    ranked = [
        make_ranked("arxiv:1", "survey"),
        make_ranked("arxiv:2", "foundational"),
        make_ranked("arxiv:3", "recent_advance"),
    ]
    themes = [
        Theme(
            name="Core",
            description="d",
            paper_ids=["arxiv:1", "arxiv:2", "arxiv:3"],
            anchor_paper_ids=["arxiv:2"],
        )
    ]
    return papers, ranked, extractions, themes


def step(paper_id, track="Foundations", prereqs=()):
    return _StepFields(
        paper_id=paper_id, track=track, why_now="because", prerequisite_paper_ids=list(prereqs)
    )


def test_build_reading_path_orders_steps_and_uses_the_strong_tier(tmp_path):
    papers, ranked, extractions, themes = _path_setup()
    llm, openai_mock = make_llm_with(
        tmp_path,
        _ReadingPathResponse(
            steps=[
                step("arxiv:1", "Start here"),
                step("arxiv:2", "Foundations", ["arxiv:1"]),
                step("arxiv:3", "Recent", ["arxiv:2"]),
            ]
        ),
    )

    path = build_reading_path("RAG", papers, ranked, extractions, themes, llm)

    assert [s.order for s in path] == [1, 2, 3]
    assert [s.paper_id for s in path] == ["arxiv:1", "arxiv:2", "arxiv:3"]
    assert [s.track for s in path] == ["Start here", "Foundations", "Recent"]
    assert path[2].prerequisite_paper_ids == ["arxiv:2"]
    assert openai_mock.chat.completions.parse.call_count == 1
    assert openai_mock.chat.completions.parse.call_args.kwargs["model"] == "gpt-5-mini"


def test_build_reading_path_regenerates_once_when_an_id_is_not_in_the_selected_set(tmp_path):
    papers, ranked, extractions, themes = _path_setup()
    llm, openai_mock = make_llm_with(
        tmp_path,
        _ReadingPathResponse(steps=[step("arxiv:1", "Start here"), step("arxiv:999")]),
        _ReadingPathResponse(steps=[step("arxiv:1", "Start here"), step("arxiv:2")]),
    )

    path = build_reading_path("RAG", papers, ranked, extractions, themes, llm)

    assert [s.paper_id for s in path] == ["arxiv:1", "arxiv:2"]
    calls = openai_mock.chat.completions.parse.call_args_list
    assert len(calls) == 2
    # The retry must differ from the first prompt (else the disk cache would
    # just replay the bad answer) and name the offending id.
    first_user = calls[0].kwargs["messages"][-1]["content"]
    second_user = calls[1].kwargs["messages"][-1]["content"]
    assert first_user != second_user
    assert "arxiv:999" in second_user


def test_build_reading_path_drops_invalid_ids_and_warns_after_second_failure(tmp_path, caplog):
    papers, ranked, extractions, themes = _path_setup()
    bad = _ReadingPathResponse(
        steps=[
            step("arxiv:1", "Start here"),
            step("arxiv:999"),
            step("arxiv:2", "Foundations", ["arxiv:1", "arxiv:888"]),
        ]
    )
    llm, openai_mock = make_llm_with(tmp_path, bad, bad)

    with caplog.at_level(logging.WARNING, logger="landscape.pipeline.synthesize"):
        path = build_reading_path("RAG", papers, ranked, extractions, themes, llm)

    assert openai_mock.chat.completions.parse.call_count == 2  # regenerate once, not more
    assert [s.paper_id for s in path] == ["arxiv:1", "arxiv:2"]
    assert [s.order for s in path] == [1, 2]  # renumbered after the drop
    assert path[1].prerequisite_paper_ids == ["arxiv:1"]  # invalid prerequisite dropped
    assert "dropping" in caplog.text
    assert "arxiv:999" in caplog.text


def test_build_reading_path_is_empty_and_warns_when_no_step_survives_grounding(tmp_path, caplog):
    papers, ranked, extractions, themes = _path_setup()
    bad = _ReadingPathResponse(steps=[step("arxiv:998"), step("arxiv:999")])
    llm, _openai_mock = make_llm_with(tmp_path, bad, bad)

    with caplog.at_level(logging.WARNING, logger="landscape.pipeline.synthesize"):
        path = build_reading_path("RAG", papers, ranked, extractions, themes, llm)

    assert path == []
    assert "empty" in caplog.text


def test_build_reading_path_does_not_regenerate_when_every_id_is_valid(tmp_path):
    papers, ranked, extractions, themes = _path_setup()
    llm, openai_mock = make_llm_with(
        tmp_path, _ReadingPathResponse(steps=[step("arxiv:1", "Start here")])
    )

    build_reading_path("RAG", papers, ranked, extractions, themes, llm)

    assert openai_mock.chat.completions.parse.call_count == 1


def test_build_reading_path_repairs_tracks_duplicates_and_forward_prerequisites(tmp_path):
    papers, ranked, extractions, themes = _path_setup()
    llm, _ = make_llm_with(
        tmp_path,
        _ReadingPathResponse(
            steps=[
                # "recent" differs only in case -> normalised to "Recent".
                step("arxiv:3", "recent", ["arxiv:2"]),  # arxiv:2 comes later: not a prerequisite
                # Unknown track -> falls back to the paper's own theme name.
                step("arxiv:2", "Made-up track", ["arxiv:2", "arxiv:3"]),  # self-reference dropped
                step("arxiv:2", "Foundations"),  # duplicate paper -> dropped
            ]
        ),
    )

    path = build_reading_path("RAG", papers, ranked, extractions, themes, llm)

    assert [s.paper_id for s in path] == ["arxiv:3", "arxiv:2"]
    assert path[0].track == "Recent"
    assert path[0].prerequisite_paper_ids == []
    assert path[1].track == "Core"
    assert path[1].prerequisite_paper_ids == ["arxiv:3"]


def test_build_reading_path_no_papers_makes_no_llm_call(tmp_path):
    llm, openai_mock = make_llm_with(tmp_path)

    assert build_reading_path("RAG", [], [], {}, [], llm) == []
    openai_mock.chat.completions.parse.assert_not_called()


# --- edges ------------------------------------------------------------------


def test_build_edges_only_links_selected_papers_from_real_reference_data():
    papers = [
        make_paper("arxiv:1", reference_ids=["arxiv:2", "arxiv:2", "arxiv:404", "arxiv:1"]),
        make_paper("arxiv:2", reference_ids=[]),
        make_paper("arxiv:3", reference_ids=["arxiv:1", "arxiv:2"]),
    ]

    edges = build_edges(papers)

    # (citing, cited); duplicates, self-citations and non-selected refs dropped.
    assert edges == [("arxiv:1", "arxiv:2"), ("arxiv:3", "arxiv:1"), ("arxiv:3", "arxiv:2")]


def test_build_edges_without_reference_data_is_empty():
    assert build_edges([make_paper("arxiv:1"), make_paper("arxiv:2")]) == []


# --- orchestration ----------------------------------------------------------


def test_synthesize_landscape_assembles_all_parts(tmp_path):
    papers, ranked, extractions, _themes = _path_setup()
    papers[2] = papers[2].model_copy(update={"reference_ids": ["arxiv:2"]})

    # Dispatch on the schema rather than call order: the number of cluster
    # labelling calls depends on how many clusters the 3 papers fall into.
    def respond(*, model, messages, response_format):
        if response_format is _ClusterLabel:
            return fake_parse_response(
                _ClusterLabel(name="Core", description="d", anchor_paper_ids=[])
            )
        if response_format is _Overview:
            return fake_parse_response(_Overview(overview="The overview."))
        return fake_parse_response(_ReadingPathResponse(steps=[step("arxiv:1", "Start here")]))

    openai_mock = MagicMock()
    openai_mock.chat.completions.parse.side_effect = respond
    llm = LLMClient(client=openai_mock, cache=DiskCache(tmp_path), tracker=CostTracker())
    embeddings = {"arxiv:1": [1.0, 0.0], "arxiv:2": [0.9, 0.1], "arxiv:3": [0.8, 0.2]}

    landscape = synthesize_landscape(
        "RAG", papers, ranked, extractions, embeddings, llm, created_at=datetime.now(UTC)
    )

    assert landscape.overview == "The overview."
    assert landscape.themes
    assert sorted(pid for t in landscape.themes for pid in t.paper_ids) == [
        "arxiv:1",
        "arxiv:2",
        "arxiv:3",
    ]
    assert [s.paper_id for s in landscape.reading_path] == ["arxiv:1"]
    assert landscape.edges == [("arxiv:3", "arxiv:2")]


# --- choosing the number of clusters ----------------------------------------


def test_choose_k_is_one_when_there_are_too_few_papers_to_cluster():
    assert _choose_k(2, np.array([[0.0, 0.0], [1.0, 1.0]])) == 1


def test_choose_k_finds_the_natural_number_of_clusters():
    rng = np.random.default_rng(0)
    centers = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0]])
    matrix = np.vstack([c + rng.normal(scale=0.1, size=(6, 2)) for c in centers])

    assert _choose_k(len(matrix), matrix) == 4


@pytest.mark.filterwarnings("ignore")
def test_choose_k_falls_back_to_the_minimum_when_every_embedding_is_identical():
    # KMeans can't split identical points, so no k has a silhouette score.
    matrix = np.ones((8, 2))

    assert _choose_k(len(matrix), matrix) == settings.min_theme_clusters
