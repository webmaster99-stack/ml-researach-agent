"""Markdown export of a Landscape (M1 acceptance criterion). The full paper
card / reading path layout from spec §8 lands with the Streamlit UI in M5;
this covers themes + paper cards, which is all M1 produces.
"""

from __future__ import annotations

import re
from pathlib import Path

from landscape.models import Extraction, Landscape, Paper, Run


def slugify(topic: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", topic.lower()).strip("-")
    return slug or "topic"


def default_output_path(topic: str) -> Path:
    return Path("output") / f"{slugify(topic)}.md"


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

    lines.append(f"*{len(papers)} papers selected · ${run.cost_usd:.4f}*")
    lines.append("")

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
            lines.append(f"#### [{paper.title}]({paper.url}){anchor}")
            lines.append(f"*{year}*")
            lines.append("")
            lines.append(f"- **Problem:** {extraction.problem}")
            lines.append(f"- **Method:** {extraction.method}")
            lines.append(f"- **Results:** {extraction.results}")
            lines.append(f"- **Contribution:** {extraction.contribution}")
            lines.append("")

    return "\n".join(lines)
