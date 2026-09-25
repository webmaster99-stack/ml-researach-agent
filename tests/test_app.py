"""Smoke tests for the Streamlit app, run headlessly with Streamlit's AppTest
against an in-memory store (no server, no live API)."""

import time
from datetime import UTC, datetime
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from landscape.db import Store
from landscape.models import (
    Extraction,
    Landscape,
    Paper,
    RankedPaper,
    ReadingStep,
    Run,
    Theme,
)

APP = str(Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py")
NOW_YEAR = datetime.now(UTC).year


@pytest.fixture
def store(monkeypatch):
    store = Store("sqlite://")
    monkeypatch.setattr("landscape.db.get_store", lambda: store)
    st.cache_resource.clear()  # get_jobs() is cached for the life of the process
    yield store
    st.cache_resource.clear()


def seed(store, topic="RAG", cost=0.0512, spent=None):
    """Save a small two-paper landscape the way the pipeline would."""
    papers = [
        Paper(
            paper_id="arxiv:1",
            title="Foundational Paper",
            abstract="a",
            url="https://arxiv.org/abs/1",
            year=2020,
            citation_count=12345,
        ),
        Paper(
            paper_id="arxiv:2",
            title="Recent Paper",
            abstract="a",
            url="https://arxiv.org/abs/2",
            year=NOW_YEAR,
        ),
    ]
    store.save_papers(papers)
    store.save_extractions(
        {
            p.paper_id: Extraction(
                paper_id=p.paper_id,
                problem=f"problem of {p.paper_id}",
                method="m",
                results="Not stated in abstract",
                contribution="c",
            )
            for p in papers
        }
    )
    run = store.save_run(
        Run(
            topic=topic,
            status="completed",
            stage="synthesize",
            cost_usd=spent if spent is not None else cost,
            started_at=datetime.now(UTC),
        )
    )
    return store.save_landscape(
        Landscape(
            topic=topic,
            created_at=datetime.now(UTC),
            overview="A field overview.",
            themes=[
                Theme(
                    name="Retrieval",
                    description="How retrieval works.",
                    paper_ids=["arxiv:1", "arxiv:2"],
                    anchor_paper_ids=["arxiv:1"],
                )
            ],
            reading_path=[
                ReadingStep(
                    order=1, paper_id="arxiv:1", why_now="Start here.", track="Foundations"
                ),
                ReadingStep(
                    order=2,
                    paper_id="arxiv:2",
                    why_now="Then this.",
                    track="Recent",
                    prerequisite_paper_ids=["arxiv:1"],
                ),
            ],
            edges=[("arxiv:2", "arxiv:1")],
            ranked=[
                RankedPaper(
                    paper_id="arxiv:1",
                    relevance=9,
                    role="foundational",
                    reason="r",
                    final_score=0.9,
                ),
                RankedPaper(
                    paper_id="arxiv:2", relevance=8, role="core_method", reason="r", final_score=0.8
                ),
            ],
        ),
        run_id=run.id,
    )


def new_app():
    return AppTest.from_file(APP, default_timeout=30)


def all_markdown(at):
    return "\n".join(m.value for m in at.markdown)


def test_empty_database_shows_the_welcome_and_no_saved_landscapes(store):
    at = new_app().run()

    assert not at.exception
    assert any("Enter an ML topic" in m.value for m in at.markdown)
    assert any("Nothing saved yet" in c.value for c in at.sidebar.caption)


def test_shows_the_latest_landscape_with_overview_reading_path_and_themes(store):
    seed(store)

    at = new_app().run()

    assert not at.exception
    assert at.main.title[0].value == "RAG"
    markdown = all_markdown(at)
    assert "A field overview." in markdown
    assert [h.value for h in at.main.header] == ["Reading path", "Themes", "Citation graph"]
    assert [s.value for s in at.main.subheader] == ["Foundations", "Recent"]  # grouped by track
    labels = [e.label for e in at.expander]
    assert labels == [
        "1. Foundational Paper (2020)",
        f"2. Recent Paper ({NOW_YEAR})",
        "Retrieval (2 papers)",
    ]
    # Paper cards: linked title, role badge, citations, and the extraction fields.
    assert "[Foundational Paper](https://arxiv.org/abs/1)" in markdown
    assert ":violet-badge[foundational]" in markdown
    assert "12,345 citations" in markdown
    assert ":green-badge[recent]" in markdown  # published this year
    assert "**Problem:** problem of arxiv:1" in markdown
    assert "**Results:** Not stated in abstract" in markdown
    assert "**Why now:** Then this." in markdown
    assert "**Read first:** Foundational Paper" in markdown
    assert (
        "Version 1" in at.main.caption[0].value and "$0.0512 to build" in at.main.caption[0].value
    )


def test_citation_graph_section_has_a_legend_and_link_count(store):
    seed(store)

    at = new_app().run()

    assert not at.exception
    assert any("2 papers, 1 citation links" in c.value for c in at.main.caption)
    legend = next(m.value for m in at.markdown if "Retrieval" in m.value and "color:" in m.value)
    assert "●" in legend
    assert not any("no citation link" in c.value.lower() for c in at.main.caption)


def test_citation_graph_explains_itself_when_no_links_were_saved(store):
    saved = seed(store)
    store.save_landscape(saved.model_copy(update={"id": None, "edges": []}))

    at = new_app().run()

    assert not at.exception
    assert any("No citation links were saved" in c.value for c in at.main.caption)


def test_buttons_offer_refresh_and_export(store):
    seed(store)

    at = new_app().run()

    assert [b.label for b in at.button if b.label == "Refresh topic"] == ["Refresh topic"]
    downloads = at.get("download_button")
    assert [d.proto.label for d in downloads] == ["Export as Markdown"]


def test_sidebar_lists_every_saved_version_and_the_total_spend(store):
    seed(store, "RAG", spent=1.25)
    seed(store, "RAG", spent=0.75)
    seed(store, "LoRA", spent=0.5)

    at = new_app().run()

    labels = [b.label for b in at.sidebar.button if "·" in b.label]
    assert len(labels) == 3
    assert sorted(label.split(" · ")[1] for label in labels) == ["v1", "v1", "v2"]
    assert any(label.startswith("RAG · v2") for label in labels)
    assert at.sidebar.metric[0].value == "$2.5000"
    assert not at.sidebar.warning  # under the $7 warning threshold


def test_clicking_a_saved_landscape_shows_it(store):
    seed(store, "RAG")
    seed(store, "LoRA")  # newest, so it's shown first

    at = new_app().run()
    assert at.main.title[0].value == "LoRA"
    at.sidebar.button(
        key=next(b.key for b in at.sidebar.button if b.label.startswith("RAG"))
    ).click()
    at.run()

    assert at.main.title[0].value == "RAG"


def test_sidebar_warns_once_total_spend_passes_the_threshold(store):
    seed(store, spent=7.5)

    at = new_app().run()

    assert len(at.sidebar.warning) == 1
    assert "$7.50" in at.sidebar.warning[0].value


def test_new_topic_form_starts_a_run(store, monkeypatch):
    started = []
    monkeypatch.setattr(
        "landscape.jobs.JobManager.start",
        lambda self, topic, refresh=False: started.append((topic, refresh)),
    )

    at = new_app().run()
    at.sidebar.text_input[0].input("  diffusion models ")
    at.sidebar.button[0].click()  # the form's submit button
    at.run()

    assert started == [("diffusion models", False)]


def test_refresh_button_starts_a_refresh_of_that_topic(store, monkeypatch):
    seed(store, "RAG")
    started = []
    monkeypatch.setattr(
        "landscape.jobs.JobManager.start",
        lambda self, topic, refresh=False: started.append((topic, refresh)),
    )

    at = new_app().run()
    next(b for b in at.button if b.label == "Refresh topic").click()
    at.run()

    assert started == [("RAG", True)]


def test_a_failed_run_shows_its_error_with_a_dismiss_button(store, monkeypatch):
    def boom(topic, *, store, on_progress):
        raise RuntimeError("OpenAI is down")

    monkeypatch.setattr("landscape.jobs.run_pipeline", boom)

    at = new_app().run()
    at.sidebar.text_input[0].input("RAG")
    at.sidebar.button[0].click()
    at.run()
    for _ in range(100):  # the run fails in a background thread
        if at.error:
            break
        time.sleep(0.05)
        at.run()

    assert at.error, "the failed run's error was never shown"
    assert "OpenAI is down" in at.error[0].value
    dismiss = next(b for b in at.button if b.label == "Dismiss")
    dismiss.click()
    at.run()
    assert not at.error
    assert any("Enter an ML topic" in m.value for m in at.markdown)
