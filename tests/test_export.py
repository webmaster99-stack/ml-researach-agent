from datetime import UTC, datetime

from landscape.export import default_output_path, render_markdown, slugify
from landscape.models import Extraction, Landscape, Paper, Run, Theme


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
