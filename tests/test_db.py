import threading
from datetime import UTC, datetime

import pytest
from sqlmodel import Session, select

from landscape.config import settings
from landscape.db import RunRow, Store, topic_key
from landscape.models import (
    Extraction,
    Landscape,
    Paper,
    RankedPaper,
    ReadingStep,
    Run,
    Theme,
)


@pytest.fixture
def store():
    return Store("sqlite://")  # in-memory


def make_paper(paper_id="arxiv:1", **overrides):
    fields = {
        "paper_id": paper_id,
        "title": f"Title {paper_id}",
        "abstract": "An abstract.",
        "authors": ["A. Author", "B. Author"],
        "year": 2020,
        "url": f"https://arxiv.org/abs/{paper_id}",
        "reference_ids": ["arxiv:9"],
        "sources": ["arxiv"],
    }
    return Paper(**{**fields, **overrides})


def make_extraction(paper_id="arxiv:1"):
    return Extraction(
        paper_id=paper_id,
        problem="p",
        method="m",
        results="Not stated in abstract",
        contribution="c",
        key_terms=["k1", "k2"],
        prerequisites=["req"],
    )


def make_landscape(topic="RAG", paper_ids=("arxiv:1", "arxiv:2")):
    return Landscape(
        topic=topic,
        created_at=datetime(2026, 9, 24, 12, 30, tzinfo=UTC),
        overview="An overview.",
        themes=[
            Theme(
                name="T",
                description="d",
                paper_ids=list(paper_ids),
                anchor_paper_ids=[paper_ids[0]],
            )
        ],
        reading_path=[
            ReadingStep(
                order=1,
                paper_id=paper_ids[0],
                why_now="start",
                track="Start here",
                prerequisite_paper_ids=[],
            ),
            ReadingStep(
                order=2,
                paper_id=paper_ids[1],
                why_now="then",
                track="T",
                prerequisite_paper_ids=[paper_ids[0]],
            ),
        ],
        edges=[(paper_ids[1], paper_ids[0])],
        ranked=[
            RankedPaper(
                paper_id=pid, relevance=8.0, role="foundational", reason="r", final_score=0.7
            )
            for pid in paper_ids
        ],
    )


# --- topics ------------------------------------------------------------------


def test_topic_key_ignores_case_and_whitespace():
    assert topic_key("  Retrieval   Augmented GENERATION ") == "retrieval augmented generation"


# --- papers and extractions ----------------------------------------------------


def test_papers_round_trip_including_list_fields(store):
    paper = make_paper(venue="NeurIPS", citation_count=12)

    store.save_papers([paper])

    assert store.load_papers(["arxiv:1", "arxiv:404"]) == {"arxiv:1": paper}


def test_saving_a_paper_again_merges_instead_of_erasing_enrichment(store):
    enriched = make_paper(citation_count=500, influential_citation_count=40, venue="ICLR")
    store.save_papers([enriched])

    # A later run whose Semantic Scholar enrichment failed: no counts, no venue.
    store.save_papers([make_paper(title="Title arxiv:1 (v2)", year=2021)])

    saved = store.load_papers(["arxiv:1"])["arxiv:1"]
    assert saved.citation_count == 500
    assert saved.influential_citation_count == 40
    assert saved.venue == "ICLR"
    assert saved.title == "Title arxiv:1 (v2)"  # new non-empty values win
    assert saved.year == 2021


def test_load_papers_handles_more_ids_than_one_chunk(store):
    papers = [make_paper(f"arxiv:{i}") for i in range(1200)]

    store.save_papers(papers)

    assert len(store.load_papers([p.paper_id for p in papers])) == 1200


def test_extractions_round_trip_and_are_replaced_on_save(store):
    store.save_extractions({"arxiv:1": make_extraction()})
    assert store.load_extractions(["arxiv:1"]) == {"arxiv:1": make_extraction()}

    updated = make_extraction().model_copy(update={"problem": "new problem"})
    store.save_extractions({"arxiv:1": updated})

    assert store.load_extractions(["arxiv:1"])["arxiv:1"].problem == "new problem"


# --- stage outputs -------------------------------------------------------------


def test_stage_output_round_trips_and_is_keyed_by_normalized_topic(store):
    store.save_stage("RAG", "expand", {"queries": ["a", "b"]}, run_id=1)

    assert store.load_stage(" rag ", "expand") == {"queries": ["a", "b"]}
    assert store.load_stage("RAG", "retrieve") is None
    assert store.load_stage("other topic", "expand") is None


def test_saving_a_stage_again_replaces_the_previous_output(store):
    store.save_stage("RAG", "expand", {"queries": ["old"]})
    store.save_stage("RAG", "expand", {"queries": ["new"]})

    assert store.load_stage("RAG", "expand") == {"queries": ["new"]}


# --- landscapes ------------------------------------------------------------------


def test_landscape_versions_increment_per_topic_and_earlier_ones_are_kept(store):
    first = store.save_landscape(make_landscape("RAG"))
    second = store.save_landscape(make_landscape("rag"))  # same topic, different case
    other = store.save_landscape(make_landscape("LoRA"))

    assert (first.version, second.version, other.version) == (1, 2, 1)
    assert first.id != second.id
    summaries = store.list_landscapes()
    assert {(s.topic, s.version) for s in summaries} == {("RAG", 1), ("rag", 2), ("LoRA", 1)}


def test_list_landscapes_is_newest_first_with_paper_counts(store):
    older = make_landscape("RAG").model_copy(
        update={"created_at": datetime(2026, 1, 1, tzinfo=UTC)}
    )
    newer = make_landscape("LoRA").model_copy(
        update={"created_at": datetime(2026, 6, 1, tzinfo=UTC)}
    )
    store.save_landscape(older)
    store.save_landscape(newer)

    summaries = store.list_landscapes()

    assert [s.topic for s in summaries] == ["LoRA", "RAG"]
    assert summaries[0].n_papers == 2
    assert summaries[0].created_at.tzinfo is not None


def test_load_landscape_returns_everything_needed_to_render_it(store):
    store.save_papers([make_paper("arxiv:1"), make_paper("arxiv:2")])
    store.save_extractions(
        {"arxiv:1": make_extraction("arxiv:1"), "arxiv:2": make_extraction("arxiv:2")}
    )
    run = store.save_run(
        Run(
            topic="RAG",
            status="completed",
            stage="synthesize",
            cost_usd=0.05,
            started_at=datetime.now(UTC),
        )
    )
    saved_landscape = store.save_landscape(make_landscape(), run_id=run.id)

    saved = store.load_landscape(saved_landscape.id)

    assert saved is not None
    assert saved.landscape == saved_landscape
    assert saved.landscape.edges == [("arxiv:2", "arxiv:1")]
    assert saved.landscape.reading_path[1].prerequisite_paper_ids == ["arxiv:1"]
    assert saved.landscape.created_at == datetime(2026, 9, 24, 12, 30, tzinfo=UTC)
    assert set(saved.papers) == {"arxiv:1", "arxiv:2"}
    assert set(saved.extractions) == {"arxiv:1", "arxiv:2"}
    assert saved.run is not None and saved.run.cost_usd == 0.05


def test_load_landscape_returns_none_for_an_unknown_id(store):
    assert store.load_landscape(999) is None


# --- runs and spend ----------------------------------------------------------------


def test_save_run_inserts_then_updates_the_same_row(store):
    run = store.save_run(
        Run(topic="RAG", status="running", stage="expand", started_at=datetime.now(UTC))
    )
    assert run.id is not None

    run.status, run.stage, run.cost_usd, run.finished_at = (
        "completed",
        "synthesize",
        0.04,
        datetime.now(UTC),
    )
    updated = store.save_run(run)

    assert updated.id == run.id
    assert (updated.status, updated.cost_usd) == ("completed", 0.04)
    assert updated.finished_at is not None and updated.finished_at.tzinfo is not None
    assert store.total_spend() == pytest.approx(0.04)


def test_reopening_the_store_fails_a_run_left_running_by_a_killed_process(tmp_path):
    db_url = f"sqlite:///{tmp_path / 'landscape.db'}"
    first = Store(db_url)
    running = first.save_run(
        Run(topic="RAG", status="running", stage="rank", started_at=datetime.now(UTC))
    )
    finished = first.save_run(
        Run(
            topic="PEFT",
            status="completed",
            stage="synthesize",
            started_at=datetime.now(UTC),
            finished_at=datetime.now(UTC),
        )
    )

    reopened = Store(db_url)  # simulates the process restarting

    with Session(reopened.engine) as session:
        rows = {row.id: row for row in session.exec(select(RunRow)).all()}
    assert rows[running.id].status == "failed"
    assert rows[running.id].finished_at is not None
    assert "killed" in rows[running.id].error.lower()
    assert rows[finished.id].status == "completed"  # untouched
    assert rows[finished.id].error is None


def test_total_spend_sums_every_run_including_failed_ones(store):
    assert store.total_spend() == 0.0
    for status, cost in [("completed", 0.05), ("failed", 0.02), ("completed", 0.03)]:
        store.save_run(
            Run(topic="t", status=status, stage="rank", cost_usd=cost, started_at=datetime.now(UTC))
        )

    assert store.total_spend() == pytest.approx(0.10)


def test_spend_warning_appears_only_once_total_passes_the_threshold(store):
    def spend(amount):
        store.save_run(
            Run(
                topic="t",
                status="completed",
                stage="synthesize",
                cost_usd=amount,
                started_at=datetime.now(UTC),
            )
        )

    spend(settings.warn_total_spend_usd - 0.01)
    assert store.spend_warning() is None

    spend(0.02)
    warning = store.spend_warning()
    assert warning is not None and f"${settings.warn_total_spend_usd:.2f}" in warning


# --- persistence and threads -----------------------------------------------------------


def test_data_survives_reopening_a_file_database(tmp_path):
    url = f"sqlite:///{(tmp_path / 'landscape.db').as_posix()}"
    Store(url).save_papers([make_paper()])

    assert set(Store(url).load_papers(["arxiv:1"])) == {"arxiv:1"}


def test_store_can_be_used_from_a_background_thread(tmp_path):
    store = Store(f"sqlite:///{(tmp_path / 'landscape.db').as_posix()}")
    errors = []

    def worker():
        try:
            store.save_papers([make_paper("arxiv:7")])
        except Exception as exc:  # pragma: no cover - only on failure
            errors.append(exc)

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()

    assert not errors
    assert "arxiv:7" in store.load_papers(["arxiv:7"])


def test_postgres_engine_pre_pings_connections_without_connecting():
    from landscape.db import make_engine

    engine = make_engine("postgresql+psycopg://u:pw@localhost:5432/db")  # lazy: no connection made

    assert engine.dialect.driver == "psycopg"
    assert engine.pool._pre_ping is True
