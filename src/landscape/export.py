"""Markdown export of a Landscape: overview, reading path (grouped by track),
then themes with paper cards. The full interactive layout from spec §8 lands
with the Streamlit UI in M5.
"""

from __future__ import annotations

import re
from pathlib import Path

from landscape.models import Extraction, Landscape, Paper, ReadingStep, Run


def slugify(topic: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", topic.lower()).strip("-")
    return slug or "topic"


def default_output_path(topic: str) -> Path:
    return Path("output") / f"{slugify(topic)}.md"


def _link(paper: Paper) -> str:
    return f"[{paper.title}]({paper.url})"


def reading_path_by_track(landscape: Landscape) -> dict[str, list[ReadingStep]]:
    """The reading path grouped by track, tracks in the order they first appear
    in the path. Step numbering (`ReadingStep.order`) stays global."""
    tracks: dict[str, list[ReadingStep]] = {}
    for step in landscape.reading_path:
        tracks.setdefault(step.track, []).append(step)
    return tracks


def _reading_path_lines(landscape: Landscape, papers: dict[str, Paper]) -> list[str]:
    lines = ["## Reading path", ""]
    for track, steps in reading_path_by_track(landscape).items():
        lines += [f"### {track}", ""]
        for step in steps:
            paper = papers[step.paper_id]
            year = f" ({paper.year})" if paper.year is not None else ""
            lines.append(f"{step.order}. {_link(paper)}{year} — {step.why_now}")
            if step.prerequisite_paper_ids:
                names = ", ".join(papers[pid].title for pid in step.prerequisite_paper_ids)
                lines.append(f"   - *Read first:* {names}")
        lines.append("")
    return lines


def render_markdown(
    topic: str,
    landscape: Landscape,
    papers: dict[str, Paper],
    extractions: dict[str, Extraction],
    run: Run,
) -> str:
    lines = [f"# Research Landscape: {topic}", ""]

    if landscape.overview:
        lines += [landscape.overview, ""]

    lines.append(
        f"*{len(papers)} papers selected · {len(landscape.edges)} citation links among them · "
        f"${run.cost_usd:.4f}*"
    )
    lines.append("")

    if landscape.reading_path:
        lines += _reading_path_lines(landscape, papers)

    lines.append("## Themes")
    lines.append("")
    for theme in landscape.themes:
        lines.append(f"### {theme.name}")
        lines.append("")
        lines.append(theme.description)
        lines.append("")
        for paper_id in theme.paper_ids:
            paper = papers[paper_id]
            extraction = extractions[paper_id]
            anchor = " — anchor paper" if paper_id in theme.anchor_paper_ids else ""
            year = paper.year if paper.year is not None else "n/a"
            lines.append(f"#### {_link(paper)}{anchor}")
            lines.append(f"*{year}*")
            lines.append("")
            lines.append(f"- **Problem:** {extraction.problem}")
            lines.append(f"- **Method:** {extraction.method}")
            lines.append(f"- **Results:** {extraction.results}")
            lines.append(f"- **Contribution:** {extraction.contribution}")
            lines.append("")

    return "\n".join(lines)
