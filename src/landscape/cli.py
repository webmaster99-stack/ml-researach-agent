"""Command-line entry point. `landscape run "<topic>"` and `landscape eval`
land in M1/M3; for now this only proves the package installs and runs."""

from __future__ import annotations

import click


@click.group()
def main() -> None:
    """Research Landscape Agent."""


@main.command()
@click.argument("topic")
@click.option("--from-stage", default=None, help="Resume the pipeline from this stage.")
def run(topic: str, from_stage: str | None) -> None:
    """Build a research landscape for TOPIC."""
    raise NotImplementedError("landscape run: pipeline lands in M1 (see the build plan)")


@main.command()
@click.option("--grounding", is_flag=True, help="Also run the grounding spot-check.")
def eval(grounding: bool) -> None:
    """Report gold-list recall, cost and runtime for the fixed eval topics."""
    raise NotImplementedError("landscape eval: lands in M3 (see research-landscape-plan.md)")


if __name__ == "__main__":
    main()
