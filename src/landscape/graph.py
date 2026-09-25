"""Citation-graph data for the UI (spec §8 stretch goal, M7).

Pure data, no Streamlit: nodes are the landscape's papers coloured by theme,
edges are the landscape's real citation links (Semantic Scholar reference data,
never LLM-generated). `app/streamlit_app.py` turns this into a `streamlit-agraph`
component.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from landscape.models import Landscape, Paper

# One colour per theme (there are at most `settings.max_theme_clusters` = 7).
# Mid-saturation hues that stay legible on both a light and a dark canvas.
THEME_COLORS = [
    "#4C78A8",  # blue
    "#F58518",  # orange
    "#54A24B",  # green
    "#B279A2",  # violet
    "#E45756",  # red
    "#72B7B2",  # teal
    "#EECA3B",  # yellow
]
NO_THEME_COLOR = "#9D9D9D"
NO_THEME_NAME = "No theme"
_LABEL_CHARS = 28
_MIN_SIZE, _MAX_SIZE = 12.0, 34.0


@dataclass
class GraphNode:
    id: str
    label: str
    tooltip: str
    color: str
    size: float
    theme: str


@dataclass
class LandscapeGraph:
    nodes: list[GraphNode] = field(default_factory=list)
    edges: list[tuple[str, str]] = field(default_factory=list)  # (citing, cited)
    legend: list[tuple[str, str]] = field(default_factory=list)  # (theme name, colour)

    @property
    def isolated_count(self) -> int:
        """Papers with no citation link to any other selected paper."""
        linked = {pid for edge in self.edges for pid in edge}
        return sum(1 for node in self.nodes if node.id not in linked)


def _short(title: str) -> str:
    return title if len(title) <= _LABEL_CHARS else title[: _LABEL_CHARS - 1].rstrip() + "…"


def _sizes(papers: list[Paper]) -> dict[str, float]:
    """Node size by log citation count, scaled to the landscape's own range so
    the biggest paper is always `_MAX_SIZE` and a paper with no data is smallest."""
    logs = {p.paper_id: math.log1p(p.citation_count or 0) for p in papers}
    top = max(logs.values(), default=0.0)
    if top == 0:
        return dict.fromkeys(logs, (_MIN_SIZE + _MAX_SIZE) / 2)
    return {pid: _MIN_SIZE + (_MAX_SIZE - _MIN_SIZE) * v / top for pid, v in logs.items()}


def build_graph(landscape: Landscape, papers: dict[str, Paper]) -> LandscapeGraph:
    """The landscape's papers as nodes (in theme order) and its citation edges
    among them. Edges whose endpoints aren't both in `papers` are dropped, as
    are self-citations and duplicates."""
    theme_of: dict[str, str] = {}
    colors: dict[str, str] = {}
    for i, theme in enumerate(landscape.themes):
        colors[theme.name] = THEME_COLORS[i % len(THEME_COLORS)]
        for pid in theme.paper_ids:
            theme_of.setdefault(pid, theme.name)

    # Every selected paper is in some theme; anything else still gets drawn.
    ordered = [pid for theme in landscape.themes for pid in theme.paper_ids if pid in papers]
    ordered += [pid for pid in papers if pid not in theme_of]
    unique_ids = list(dict.fromkeys(ordered))

    edges = list(
        dict.fromkeys(
            (citing, cited)
            for citing, cited in landscape.edges
            if citing != cited and citing in papers and cited in papers
        )
    )
    cited_by_count: dict[str, int] = {}
    for _, cited in edges:
        cited_by_count[cited] = cited_by_count.get(cited, 0) + 1

    sizes = _sizes([papers[pid] for pid in unique_ids])
    nodes = []
    for pid in unique_ids:
        paper = papers[pid]
        theme = theme_of.get(pid, NO_THEME_NAME)
        facts = [str(paper.year) if paper.year is not None else "year n/a", theme]
        if paper.citation_count is not None:
            facts.append(f"{paper.citation_count:,} citations")
        if n := cited_by_count.get(pid):
            facts.append(f"cited by {n} paper{'s' if n != 1 else ''} here")
        nodes.append(
            GraphNode(
                id=pid,
                label=_short(paper.title),
                tooltip=f"{paper.title}\n{' · '.join(facts)}",
                color=colors.get(theme, NO_THEME_COLOR),
                size=sizes[pid],
                theme=theme,
            )
        )

    legend = list(colors.items())
    if any(node.theme == NO_THEME_NAME for node in nodes):
        legend.append((NO_THEME_NAME, NO_THEME_COLOR))
    return LandscapeGraph(nodes=nodes, edges=edges, legend=legend)
