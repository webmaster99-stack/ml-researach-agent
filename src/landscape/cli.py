"""Command-line entry point."""

from __future__ import annotations

import sys
from pathlib import Path

import click

from landscape.db import get_store
from landscape.export import default_output_path, render_markdown
from landscape.llm import LLMClient
from landscape.pipeline.run import STAGES, MissingStageError, StageEvent, run_pipeline


@click.group()
def main() -> None:
    """Research Landscape Agent."""


def _echo_progress(event: StageEvent) -> None:
    line = f"[{event.stage}] {event.status}"
    click.echo(f"{line}: {event.detail}" if event.detail else line, err=True)


@main.command()
@click.argument("topic")
@click.option(
    "--from-stage",
    type=click.Choice(STAGES),
    default=None,
    help="Re-run this stage and the ones after it, using the topic's saved earlier stages.",
)
@click.option(
    "--output", "-o", "output", default=None, help="Path to write the Markdown landscape to."
)
def run(topic: str, from_stage: str | None, output: str | None) -> None:
    """Build a research landscape for TOPIC and save it to the database.

    Running a topic that was run before only rates and extracts papers that are
    new, and saves the result as a new version of its landscape.
    """
    store = get_store()
    try:
        landscape, papers, extractions, run_record = run_pipeline(
            topic, store=store, from_stage=from_stage, on_progress=_echo_progress
        )
    except MissingStageError as exc:
        raise click.ClickException(str(exc)) from exc
    markdown = render_markdown(topic, landscape, papers, extractions, run_record)

    output_path = Path(output) if output else default_output_path(topic)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(markdown, encoding="utf-8")

    click.echo(
        f"Wrote {output_path} - {len(papers)} papers, ${run_record.cost_usd:.4f} "
        f"(saved as version {landscape.version})"
    )
    if warning := store.spend_warning():
        click.echo(f"Warning: {warning}", err=True)


@main.command()
@click.option("--grounding", is_flag=True, help="Also run the grounding spot-check.")
def eval(grounding: bool) -> None:
    """Report gold-list recall, cost and runtime for the fixed eval topics."""
    # eval/ lives at the repo root, alongside src/, not inside the installed
    # `landscape` package — add the repo root to sys.path to import it.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from eval.run_eval import report_eval, report_grounding

    llm = LLMClient()
    results = report_eval(llm)
    for topic_key, r in results.items():
        click.echo(
            f"{topic_key}: candidate {r['candidate_recall']:.0%} ({r['n_candidates']} "
            f"candidates) · selected {r['selected_recall']:.0%} ({r['n_selected']} selected, "
            f"{r['n_gold']} gold) · ${r['cost_usd']:.4f} · {r['runtime_s']:.1f}s"
        )

    if grounding:
        checks = report_grounding(llm, results)
        for topic_key, g in checks.items():
            click.echo(
                f"{topic_key} grounding: {g['pass_rate']:.0%} "
                f"({g['n_supported']}/{g['n_checked']} extractions supported by their abstract)"
            )
            for failure in g["failures"]:
                click.echo(f"  unsupported: {failure['paper_id']}: {'; '.join(failure['claims'])}")

    click.echo(f"total cost: ${llm.tracker.cost_usd:.4f}")


if __name__ == "__main__":
    main()
