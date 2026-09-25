from datetime import UTC, datetime

from landscape.graph import NO_THEME_COLOR, NO_THEME_NAME, THEME_COLORS, build_graph
from landscape.models import Landscape, Paper, Theme


def paper(pid, title="A Paper", year=2020, citations=100):
    return Paper(
        paper_id=pid,
        title=title,
        abstract="a",
        url=f"https://x/{pid}",
        year=year,
        citation_count=citations,
    )


def landscape(themes, edges):
    return Landscape(topic="T", created_at=datetime.now(UTC), themes=themes, edges=edges)


def theme(name, ids):
    return Theme(name=name, description="d", paper_ids=ids, anchor_paper_ids=[])


def test_nodes_are_coloured_by_theme_and_the_legend_matches():
    papers = {p: paper(p) for p in ["a", "b", "c"]}
    graph = build_graph(landscape([theme("One", ["a", "b"]), theme("Two", ["c"])], []), papers)

    colors = {n.id: n.color for n in graph.nodes}
    assert colors["a"] == colors["b"] == THEME_COLORS[0]
    assert colors["c"] == THEME_COLORS[1]
    assert graph.legend == [("One", THEME_COLORS[0]), ("Two", THEME_COLORS[1])]


def test_edges_keep_direction_and_drop_unknown_self_and_duplicate_links():
    papers = {p: paper(p) for p in ["a", "b"]}
    edges = [("a", "b"), ("a", "b"), ("b", "b"), ("a", "zzz"), ("zzz", "a")]

    graph = build_graph(landscape([theme("One", ["a", "b"])], edges), papers)

    assert graph.edges == [("a", "b")]


def test_papers_outside_every_theme_still_appear_in_a_grey_no_theme_group():
    papers = {p: paper(p) for p in ["a", "orphan"]}

    graph = build_graph(landscape([theme("One", ["a"])], []), papers)

    orphan = next(n for n in graph.nodes if n.id == "orphan")
    assert (orphan.theme, orphan.color) == (NO_THEME_NAME, NO_THEME_COLOR)
    assert graph.legend[-1] == (NO_THEME_NAME, NO_THEME_COLOR)


def test_a_theme_paper_missing_from_papers_is_skipped_not_a_crash():
    graph = build_graph(landscape([theme("One", ["a", "gone"])], []), {"a": paper("a")})

    assert [n.id for n in graph.nodes] == ["a"]


def test_a_paper_listed_in_two_themes_is_one_node_in_its_first_theme():
    papers = {p: paper(p) for p in ["a", "b"]}

    graph = build_graph(landscape([theme("One", ["a"]), theme("Two", ["a", "b"])], []), papers)

    assert sorted(n.id for n in graph.nodes) == ["a", "b"]
    assert next(n for n in graph.nodes if n.id == "a").theme == "One"


def test_size_scales_with_citations_between_a_min_and_max():
    papers = {
        "big": paper("big", citations=100_000),
        "mid": paper("mid", citations=300),
        "none": paper("none", citations=None),
    }

    graph = build_graph(landscape([theme("One", list(papers))], []), papers)

    size = {n.id: n.size for n in graph.nodes}
    assert size["none"] < size["mid"] < size["big"]
    assert size["none"] == 12 and size["big"] == 34


def test_size_is_uniform_when_no_paper_has_citation_data():
    papers = {p: paper(p, citations=None) for p in ["a", "b"]}

    graph = build_graph(landscape([theme("One", ["a", "b"])], []), papers)

    assert graph.nodes[0].size == graph.nodes[1].size


def test_tooltip_and_label_carry_the_paper_facts_and_long_titles_are_shortened():
    long_title = "A Very Long Paper Title That Would Never Fit Inside A Graph Node"
    papers = {"a": paper("a", long_title, year=2021, citations=1234), "b": paper("b", "Short")}

    graph = build_graph(landscape([theme("One", ["a", "b"])], [("b", "a")]), papers)

    a, b = graph.nodes
    assert a.label.endswith("…") and len(a.label) <= 28
    assert b.label == "Short"
    assert a.tooltip == f"{long_title}\n2021 · One · 1,234 citations · cited by 1 paper here"
    assert "cited by" not in b.tooltip


def test_year_and_citations_are_optional_in_the_tooltip():
    p = Paper(paper_id="a", title="T", abstract="a", url="u")

    graph = build_graph(landscape([theme("One", ["a"])], []), {"a": p})

    assert graph.nodes[0].tooltip == "T\nyear n/a · One"


def test_isolated_count_is_papers_with_no_link_to_another_selected_paper():
    papers = {p: paper(p) for p in ["a", "b", "c"]}

    graph = build_graph(landscape([theme("One", ["a", "b", "c"])], [("a", "b")]), papers)

    assert graph.isolated_count == 1


def test_more_themes_than_colours_reuse_colours_rather_than_fail():
    themes = [theme(f"T{i}", [f"p{i}"]) for i in range(len(THEME_COLORS) + 1)]
    papers = {f"p{i}": paper(f"p{i}") for i in range(len(THEME_COLORS) + 1)}

    graph = build_graph(landscape(themes, []), papers)

    assert graph.legend[-1][1] == THEME_COLORS[0]
