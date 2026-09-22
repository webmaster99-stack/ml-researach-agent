from datetime import UTC, datetime
from unittest.mock import patch

from click.testing import CliRunner

from landscape.cli import main
from landscape.models import Landscape, Run


def test_run_writes_markdown_and_reports_cost(tmp_path):
    now = datetime.now(UTC)
    landscape = Landscape(topic="RAG", created_at=now, themes=[])
    run_record = Run(
        topic="RAG", status="completed", stage="synthesize", cost_usd=0.01, started_at=now
    )
    output_path = tmp_path / "rag.md"

    with patch(
        "landscape.cli.run_pipeline", return_value=(landscape, {}, {}, run_record)
    ) as mock_run_pipeline:
        result = CliRunner().invoke(main, ["run", "RAG", "--output", str(output_path)])

    assert result.exit_code == 0, result.output
    mock_run_pipeline.assert_called_once_with("RAG")
    assert output_path.exists()
    assert "# Research Landscape: RAG" in output_path.read_text(encoding="utf-8")
    assert "$0.0100" in result.output


def test_run_with_from_stage_is_not_implemented_yet():
    result = CliRunner().invoke(main, ["run", "RAG", "--from-stage", "extract"])

    assert result.exit_code != 0
    assert isinstance(result.exception, NotImplementedError)


def test_eval_is_not_implemented_yet():
    result = CliRunner().invoke(main, ["eval"])

    assert result.exit_code != 0
    assert isinstance(result.exception, NotImplementedError)
