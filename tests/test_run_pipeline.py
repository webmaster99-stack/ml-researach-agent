"""End-to-end tests of the pipeline: expand -> retrieve (mocked sources) ->
rank -> extract -> synthesize, with a fully mocked OpenAI client, plus the M5
behavior: saving each stage, resuming from a stage, and refreshing a topic.
"""

from collections import Counter
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from sqlmodel import Session, select

from landscape.cache import DiskCache
from landscape.db import ExtractionRow, PaperRow, RunRow, Store
from landscape.llm import CostTracker, LLMClient
from landscape.models import Paper
from landscape.pipeline.expand import _QueryExpansion
from landscape.pipeline.extract import _ExtractionFields
from landscape.pipeline.rank import _RerankBatch, _RerankItem
from landscape.pipeline.run import (
    STAGES,
    MissingStageError,
    refresh_topic,
    run_pipeline,
)
from landscape.pipeline.synthesize import (
    _ClusterLabel,
    _Overview,
    _ReadingPathResponse,
    _StepFields,
)


def fake_parse_response(parsed):
    message = SimpleNamespace(parsed=parsed, refusal=None)
    choice = SimpleNamespace(message=message)
    usage = SimpleNamespace(prompt_tokens=40, completion_tokens=20)
    return SimpleNamespace(choices=[choice], usage=usage)


def make_paper(paper_id, title):
    return Paper(
        paper_id=paper_id,
        title=title,
        abstract=f"Abstract for {title}.",
        url=f"https://arxiv.org/abs/{paper_id}",
        year=2021,
    )


def make_papers(n):
    return [make_paper(f"arxiv:{i}", f"Paper {i}") for i in range(n)]


class Env:
    """Mocked sources and OpenAI. `papers` is what the sources return and what
    the mocked LLM knows about; change it between runs to simulate a refresh.
    `calls` counts chat calls by response schema name (embeddings aren't counted)."""

    def __init__(self, papers, fail_extraction=False):
        self.papers = papers
        self.fail_extraction = fail_extraction
        self.calls = Counter()
        self.rerank_batches = []

        self.arxiv_client = MagicMock()
        self.arxiv_client.search.side_effect = lambda *a, **kw: list(self.papers)
        self.s2_client = MagicMock()
        self.s2_client.search.return_value = []
        self.s2_client.batch.side_effect = lambda ids: [{} for _ in ids]
        self.openalex_client = MagicMock()
        self.openalex_client.search.return_value = []

        self.openai = MagicMock()
        self.openai.chat.completions.parse.side_effect = self._parse
        self.openai.embeddings.create.side_effect = lambda model, input: SimpleNamespace(
            data=[SimpleNamespace(embedding=[float(i), 1.0]) for i, _ in enumerate(input)],
            usage=SimpleNamespace(prompt_tokens=10 * len(input)),
        )

    def _parse(self, *, model, messages, response_format):
        self.calls[response_format.__name__] += 1
        if response_format is _QueryExpansion:
            return fake_parse_response(_QueryExpansion(queries=["dense retrieval"]))
        if response_format is _RerankBatch:
            # Rate exactly the papers named in the prompt, like the real model.
            user = messages[1]["content"]
            batch = [p for p in self.papers if f"({p.paper_id})" in user]
            self.rerank_batches.append([p.paper_id for p in batch])
            return fake_parse_response(
                _RerankBatch(
                    papers=[
                        _RerankItem(
                            paper_id=p.paper_id, relevance=8.0, role="core_method", reason="ok"
                        )
                        for p in batch
                    ]
                )
            )
        if response_format is _ExtractionFields:
            if self.fail_extraction:
                raise RuntimeError("OpenAI is down")
            return fake_parse_response(
                _ExtractionFields(
                    problem="p", method="m", results="Not stated in abstract", contribution="c"
                )
            )
        if response_format is _ClusterLabel:
            return fake_parse_response(
                _ClusterLabel(name="Theme", description="desc", anchor_paper_ids=[])
            )
        if response_format is _Overview:
            return fake_parse_response(_Overview(overview="A field overview."))
        if response_format is _ReadingPathResponse:
            return fake_parse_response(
                _ReadingPathResponse(
                    steps=[
                        _StepFields(
                            paper_id=p.paper_id,
                            track="Foundations",
                            why_now="read it",
                            prerequisite_paper_ids=[],
                        )
                        for p in self.papers[:3]
                    ]
                )
            )
        raise AssertionError(f"unexpected response_format: {response_format}")

    def llm(self, tmp_path):
        """A fresh LLM client with its own empty disk cache, so a call the
        pipeline skips is skipped because of persistence, not the cache."""
        return LLMClient(client=self.openai, cache=DiskCache(tmp_path), tracker=CostTracker())

    def run(self, tmp_path, topic="RAG", **kwargs):
        return run_pipeline(
            topic,
            llm=self.llm(tmp_path),
            arxiv_client=self.arxiv_client,
            s2_client=self.s2_client,
            openalex_client=self.openalex_client,
            **kwargs,
        )


@pytest.fixture
def store():
    return Store("sqlite://")


# --- without persistence -------------------------------------------------------------


def test_run_pipeline_produces_a_landscape_with_themes_under_budget(tmp_path):
    n_papers = 6
    env = Env(make_papers(n_papers))

    landscape, papers_by_id, extractions, run = env.run(tmp_path)

    assert landscape.topic == "RAG"
    assert len(papers_by_id) == n_papers
    assert set(extractions) == set(papers_by_id)
    assert landscape.themes
    assert sum(len(t.paper_ids) for t in landscape.themes) == n_papers
    assert landscape.overview == "A field overview."
    assert [step.order for step in landscape.reading_path] == [1, 2, 3]
    assert {step.paper_id for step in landscape.reading_path} <= set(papers_by_id)
    assert {rp.paper_id for rp in landscape.ranked} == set(papers_by_id)
    assert run.status == "completed"
    assert run.id is None  # nothing persisted without a store
    assert run.cost_usd < 0.05


def test_from_stage_and_unknown_stage_are_validated(tmp_path):
    env = Env(make_papers(3))

    with pytest.raises(ValueError, match="Unknown stage"):
        env.run(tmp_path, store=Store("sqlite://"), from_stage="nonsense")
    with pytest.raises(ValueError, match="needs a store"):
        env.run(tmp_path, from_stage="rank")


# --- persistence ----------------------------------------------------------------------


def test_a_run_saves_every_stage_the_landscape_and_its_cost(tmp_path, store):
    env = Env(make_papers(6))

    landscape, _papers, _extractions, run = env.run(tmp_path, store=store)

    assert landscape.id is not None and landscape.version == 1
    assert store.load_stage("RAG", "expand") == {"queries": ["RAG", "dense retrieval"]}
    assert len(store.load_stage("RAG", "retrieve")["paper_ids"]) == 6
    rank_payload = store.load_stage("RAG", "rank")
    assert len(rank_payload["selected"]) == 6 and len(rank_payload["scored"]) == 6
    assert set(rank_payload["embeddings"]) == {f"arxiv:{i}" for i in range(6)}
    assert len(store.load_extractions([f"arxiv:{i}" for i in range(6)])) == 6

    assert run.id is not None and run.status == "completed" and run.finished_at is not None
    assert store.total_spend() == pytest.approx(run.cost_usd)
    saved = store.load_landscape(landscape.id)
    assert saved.landscape == landscape
    assert saved.run.cost_usd == pytest.approx(run.cost_usd)
    assert len(saved.papers) == 6


def test_progress_events_report_each_stage_and_the_running_cost(tmp_path, store):
    env = Env(make_papers(4))
    events = []

    env.run(tmp_path, store=store, on_progress=events.append)

    started = [e.stage for e in events if e.status == "started"]
    done = [e.stage for e in events if e.status == "done"]
    assert started == done == list(STAGES)
    extraction_progress = [e.detail for e in events if e.status == "progress"]
    assert extraction_progress == ["1/4 papers", "2/4 papers", "3/4 papers", "4/4 papers"]
    costs = [e.cost_usd for e in events]
    assert costs == sorted(costs) and costs[-1] > 0


def test_a_failed_run_is_recorded_with_its_stage_error_and_the_cost_it_incurred(tmp_path, store):
    env = Env(make_papers(4), fail_extraction=True)

    with pytest.raises(RuntimeError, match="OpenAI is down"):
        env.run(tmp_path, store=store)

    with Session(store.engine) as session:
        (row,) = session.exec(select(RunRow)).all()
    assert row.status == "failed"
    assert row.stage == "extract"
    assert "OpenAI is down" in row.error
    assert row.finished_at is not None
    assert row.cost_usd > 0  # expand, embeddings and rating were paid for before it failed
    assert store.total_spend() == pytest.approx(row.cost_usd)
    assert store.list_landscapes() == []


# --- resuming from a stage -------------------------------------------------------------


def test_from_stage_synthesize_reruns_only_synthesis_and_adds_a_version(
    tmp_path, tmp_path_factory, store
):
    env = Env(make_papers(6))
    first, *_ = env.run(tmp_path, store=store)
    env.calls.clear()
    env.arxiv_client.search.reset_mock()

    events = []
    second, papers, extractions, run = env.run(
        tmp_path_factory.mktemp("cache2"),
        store=store,
        from_stage="synthesize",
        on_progress=events.append,
    )

    assert (first.version, second.version) == (1, 2)
    assert set(env.calls) <= {"_ClusterLabel", "_Overview", "_ReadingPathResponse"}
    assert env.calls["_QueryExpansion"] == env.calls["_RerankBatch"] == 0
    assert env.calls["_ExtractionFields"] == 0
    env.arxiv_client.search.assert_not_called()
    assert [e.stage for e in events if e.status == "skipped"] == list(STAGES[:4])
    assert len(papers) == len(extractions) == 6
    assert second.overview == first.overview


def test_from_stage_extract_reuses_saved_ratings_but_reextracts_nothing_already_saved(
    tmp_path, tmp_path_factory, store
):
    env = Env(make_papers(5))
    env.run(tmp_path, store=store)
    env.calls.clear()

    env.run(tmp_path_factory.mktemp("cache2"), store=store, from_stage="extract")

    assert env.calls["_RerankBatch"] == 0 and env.calls["_QueryExpansion"] == 0
    assert env.calls["_ExtractionFields"] == 0  # extractions were saved by the first run


def test_from_stage_without_saved_earlier_output_fails_clearly(tmp_path, store):
    env = Env(make_papers(3))

    with pytest.raises(MissingStageError, match="No saved 'expand'"):
        env.run(tmp_path, store=store, from_stage="rank")

    with pytest.raises(MissingStageError, match="No saved 'rank'"):
        env.run(tmp_path, store=store, from_stage="synthesize")


def test_from_stage_rank_reloads_the_saved_candidates_instead_of_searching_again(
    tmp_path, tmp_path_factory, store
):
    env = Env(make_papers(6))
    first, *_ = env.run(tmp_path, store=store)
    env.calls.clear()
    env.arxiv_client.search.reset_mock()

    events = []
    second, papers, *_ = env.run(
        tmp_path_factory.mktemp("cache2"), store=store, from_stage="rank", on_progress=events.append
    )

    env.arxiv_client.search.assert_not_called()
    assert env.calls["_QueryExpansion"] == 0
    assert [e.stage for e in events if e.status == "skipped"] == list(STAGES[:2])
    assert (first.version, second.version) == (1, 2)
    assert len(papers) == 6


def test_from_stage_synthesize_fails_clearly_if_a_selected_paper_is_no_longer_saved(
    tmp_path, tmp_path_factory, store
):
    env = Env(make_papers(4))
    env.run(tmp_path, store=store)
    with Session(store.engine) as session:
        session.delete(session.get(PaperRow, "arxiv:0"))
        session.commit()

    with pytest.raises(MissingStageError, match="Saved papers missing.*arxiv:0"):
        env.run(tmp_path_factory.mktemp("cache2"), store=store, from_stage="synthesize")


def test_from_stage_synthesize_fails_clearly_if_a_selected_paper_has_no_saved_extraction(
    tmp_path, tmp_path_factory, store
):
    env = Env(make_papers(4))
    env.run(tmp_path, store=store)
    with Session(store.engine) as session:
        session.delete(session.get(ExtractionRow, "arxiv:1"))
        session.commit()

    with pytest.raises(MissingStageError, match="No saved extraction for 1 selected papers"):
        env.run(tmp_path_factory.mktemp("cache2"), store=store, from_stage="synthesize")


# --- refresh ---------------------------------------------------------------------------


def test_refresh_with_nothing_new_pays_for_no_rating_or_extraction(
    tmp_path, tmp_path_factory, store
):
    env = Env(make_papers(6))
    env.run(tmp_path, store=store)
    env.calls.clear()

    refreshed, *_ = refresh_topic(
        "RAG",
        store,
        llm=env.llm(tmp_path_factory.mktemp("cache2")),
        arxiv_client=env.arxiv_client,
        s2_client=env.s2_client,
        openalex_client=env.openalex_client,
    )

    assert refreshed.version == 2
    assert env.calls["_QueryExpansion"] == 0  # saved queries are reused
    assert env.calls["_RerankBatch"] == 0
    assert env.calls["_ExtractionFields"] == 0


def test_refresh_rates_and_extracts_only_the_new_papers_and_keeps_old_versions(
    tmp_path, tmp_path_factory, store
):
    env = Env(make_papers(6))
    first, *_ = env.run(tmp_path, store=store)
    env.calls.clear()
    env.rerank_batches.clear()

    env.papers = make_papers(7)  # one paper the first run never saw: arxiv:6
    events = []
    refreshed, papers, extractions, _run = refresh_topic(
        "RAG",
        store,
        llm=env.llm(tmp_path_factory.mktemp("cache2")),
        arxiv_client=env.arxiv_client,
        s2_client=env.s2_client,
        openalex_client=env.openalex_client,
        on_progress=events.append,
    )

    assert env.rerank_batches == [["arxiv:6"]]
    assert env.calls["_ExtractionFields"] == 1
    assert "arxiv:6" in papers and len(papers) == 7 and set(extractions) == set(papers)
    rank_done = next(e for e in events if e.stage == "rank" and e.status == "done")
    assert "1 papers rated, 6 ratings reused" in rank_done.detail
    extract_done = next(e for e in events if e.stage == "extract" and e.status == "done")
    assert "1 papers extracted, 6 reused" in extract_done.detail

    # The old version is untouched; the new one is saved alongside it.
    assert refreshed.version == 2
    old = store.load_landscape(first.id)
    assert old.landscape.version == 1 and len(old.papers) == 6
    assert len(store.load_landscape(refreshed.id).papers) == 7


def test_a_changed_rerank_prompt_or_model_invalidates_saved_ratings(
    tmp_path, tmp_path_factory, store, monkeypatch
):
    env = Env(make_papers(6))
    env.run(tmp_path, store=store)
    env.calls.clear()
    env.rerank_batches.clear()

    # Simulate `rerank.md` or `ModelPrices.cheap_model` changing since the
    # saved run: the saved ratings no longer match the current fingerprint.
    monkeypatch.setattr("landscape.pipeline.run.rating_version", lambda: "changed-version")

    refreshed, *_ = refresh_topic(
        "RAG",
        store,
        llm=env.llm(tmp_path_factory.mktemp("cache2")),
        arxiv_client=env.arxiv_client,
        s2_client=env.s2_client,
        openalex_client=env.openalex_client,
    )

    assert refreshed.version == 2
    # None of the 6 previously-rated papers were reused; all were re-sent.
    assert sum(len(batch) for batch in env.rerank_batches) == 6
    assert store.load_stage("RAG", "rank")["rating_version"] == "changed-version"


def test_a_new_topic_does_not_reuse_another_topics_ratings_but_does_reuse_extractions(
    tmp_path, tmp_path_factory, store
):
    env = Env(make_papers(5))
    env.run(tmp_path, store=store, topic="RAG")
    env.calls.clear()

    env.run(tmp_path_factory.mktemp("cache2"), store=store, topic="Dense retrieval")

    assert env.calls["_RerankBatch"] > 0  # ratings are per topic
    assert env.calls["_ExtractionFields"] == 0  # extractions are per paper, across topics
    assert {s.topic for s in store.list_landscapes()} == {"RAG", "Dense retrieval"}
