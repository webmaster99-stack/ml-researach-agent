"""Command-line entry point. `landscape eval` lands in M3."""

from __future__ import annotations

from pathlib import Path

import click

from landscape.export import default_output_path, render_markdown
from landscape.pipeline.run import run_pipeline


@click.group()
def main() -> None:
    """Research Landscape Agent."""


@main.command()
@click.argument("topic")
@click.option("--from-stage", default=None, help="Resume the pipeline from this stage.")
@click.option(
    "--output", "-o", "output", default=None, help="Path to write the Markdown landscape to."
)
def run(topic: str, from_stage: str | None, output: str | None) -> None:
    """Build a research landscape for TOPIC."""
    if from_stage is not None:
        raise NotImplementedError(
            "--from-stage needs per-stage DB persistence, which lands in M5. Every "
            "HTTP/LLM call is disk-cached, so re-running the whole pipeline for the "
            "same topic already costs nothing."
        )

    landscape, papers, extractions, run_record = run_pipeline(topic)
    markdown = render_markdown(topic, landscape, papers, extractions, run_record)

    output_path = Path(output) if output else default_output_path(topic)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(markdown, encoding="utf-8")

    click.echo(f"Wrote {output_path} — {len(papers)} papers, ${run_record.cost_usd:.4f}")


@main.command()
@click.option("--grounding", is_flag=True, help="Also run the grounding spot-check.")
def eval(grounding: bool) -> None:
    """Report gold-list recall, cost and runtime for the fixed eval topics."""
    raise NotImplementedError("landscape eval: lands in M3 (see research-landscape-plan.md)")


if __name__ == "__main__":
    main()
