from datetime import UTC, datetime

from landscape.export import default_output_path, render_markdown, slugify
from landscape.models import Extraction, Landscape, Paper, ReadingStep, Run, Theme


def test_slugify():
    assert slugify("Retrieval-Augmented Generation!") == "retrieval-augmented-generation"


def test_default_output_path_is_under_output_dir():
    assert default_output_path("RAG") == default_output_path("RAG").parent / "rag.md"
    assert str(default_output_path("RAG")).replace("\\", "/") == "output/rag.md"


def test_render_markdown_includes_theme_and_paper_card():
    paper = Paper(
        paper_id="arxiv:1", title="A Paper", abstract="an abstract", url="https://x/1", year=2020
    )
    extraction = Extraction(
        paper_id="arxiv:1",
        problem="the problem",
        method="the method",
        results="Not stated in abstract",
        contribution="the contribution",
    )
    theme = Theme(
        name="Core Method",
        description="papers about the core method",
        paper_ids=["arxiv:1"],
        anchor_paper_ids=["arxiv:1"],
    )
    now = datetime.now(UTC)
    landscape = Landscape(topic="RAG", created_at=now, themes=[theme])
    run = Run(topic="RAG", status="completed", stage="synthesize", cost_usd=0.01, started_at=now)

    markdown = render_markdown("RAG", landscape, {"arxiv:1": paper}, {"arxiv:1": extraction}, run)

    assert "# Research Landscape: RAG" in markdown
    assert "### Core Method" in markdown
    assert "[A Paper](https://x/1)" in markdown
    assert "anchor paper" in markdown
    assert "the problem" in markdown
    assert "Not stated in abstract" in markdown
    assert "$0.0100" in markdown


def test_render_markdown_includes_overview_and_reading_path_grouped_by_track():
    papers = {
        pid: Paper(paper_id=pid, title=title, abstract="a", url=f"https://x/{pid}", year=year)
        for pid, title, year in [
            ("arxiv:1", "The Survey", 2023),
            ("arxiv:2", "The Base Paper", 2019),
            ("arxiv:3", "Another Base", None),
        ]
    }
    extractions = {
        pid: Extraction(paper_id=pid, problem="p", method="m", results="r", contribution="c")
        for pid in papers
    }
    theme = Theme(
        name="Core", description="d", paper_ids=list(papers), anchor_paper_ids=["arxiv:2"]
    )
    reading_path = [
        ReadingStep(order=1, paper_id="arxiv:1", why_now="Broad orientation.", track="Start here"),
        ReadingStep(
            order=2,
            paper_id="arxiv:2",
            why_now="The idea everything builds on.",
            track="Foundations",
            prerequisite_paper_ids=["arxiv:1"],
        ),
        ReadingStep(order=3, paper_id="arxiv:3", why_now="More basics.", track="Foundations"),
    ]
    now = datetime.now(UTC)
    landscape = Landscape(
        topic="RAG",
        created_at=now,
        overview="RAG grounds language models in retrieved documents.",
        themes=[theme],
        reading_path=reading_path,
        edges=[("arxiv:2", "arxiv:1")],
    )
    run = Run(topic="RAG", status="completed", stage="synthesize", cost_usd=0.02, started_at=now)

    markdown = render_markdown("RAG", landscape, papers, extractions, run)

    assert "RAG grounds language models in retrieved documents." in markdown
    assert "1 citation links" in markdown
    # Overview, then reading path, then themes.
    assert markdown.index("RAG grounds") < markdown.index("## Reading path")
    assert markdown.index("## Reading path") < markdown.index("## Themes")
    # Grouped by track, in order of first appearance, with global numbering.
    assert markdown.index("### Start here") < markdown.index("### Foundations")
    assert markdown.count("### Foundations") == 1
    assert "1. [The Survey](https://x/arxiv:1) (2023) — Broad orientation." in markdown
    assert (
        "2. [The Base Paper](https://x/arxiv:2) (2019) — The idea everything builds on." in markdown
    )
    assert "3. [Another Base](https://x/arxiv:3) — More basics." in markdown  # no year -> no "()"
    assert "*Read first:* The Survey" in markdown


def test_render_markdown_without_a_reading_path_omits_that_section():
    now = datetime.now(UTC)
    landscape = Landscape(topic="RAG", created_at=now)
    run = Run(topic="RAG", status="completed", stage="synthesize", started_at=now)

    markdown = render_markdown("RAG", landscape, {}, {}, run)

    assert "## Reading path" not in markdown
