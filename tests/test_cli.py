from datetime import UTC, datetime
from unittest.mock import MagicMock, patch

from click.testing import CliRunner

from landscape.cli import main
from landscape.models import Landscape, Run
from landscape.pipeline.run import MissingStageError, StageEvent


def make_result():
    now = datetime.now(UTC)
    landscape = Landscape(topic="RAG", created_at=now, version=3, themes=[])
    run_record = Run(
        topic="RAG", status="completed", stage="synthesize", cost_usd=0.01, started_at=now
    )
    return landscape, {}, {}, run_record


def test_run_saves_to_the_store_writes_markdown_and_reports_cost_and_version(tmp_path):
    output_path = tmp_path / "rag.md"
    store = MagicMock()
    store.spend_warning.return_value = None

    with (
        patch("landscape.cli.get_store", return_value=store),
        patch("landscape.cli.run_pipeline", return_value=make_result()) as mock_run_pipeline,
    ):
        result = CliRunner().invoke(main, ["run", "RAG", "--output", str(output_path)])

    assert result.exit_code == 0, result.output
    args, kwargs = mock_run_pipeline.call_args
    assert args == ("RAG",)
    assert kwargs["store"] is store and kwargs["from_stage"] is None
    assert output_path.exists()
    assert "# Research Landscape: RAG" in output_path.read_text(encoding="utf-8")
    assert "$0.0100" in result.output
    assert "saved as version 3" in result.output
    assert "Warning" not in result.output


def test_run_passes_from_stage_through_and_echoes_progress(tmp_path):
    store = MagicMock()
    store.spend_warning.return_value = None

    def fake_run_pipeline(topic, *, store, from_stage, on_progress):
        on_progress(StageEvent("rank", "done", "30 selected", 0.004))
        return make_result()

    with (
        patch("landscape.cli.get_store", return_value=store),
        patch("landscape.cli.run_pipeline", side_effect=fake_run_pipeline),
    ):
        result = CliRunner().invoke(
            main, ["run", "RAG", "--from-stage", "extract", "-o", str(tmp_path / "rag.md")]
        )

    assert result.exit_code == 0, result.output
    assert "[rank] done: 30 selected" in result.output


def test_run_rejects_an_unknown_stage_name():
    result = CliRunner().invoke(main, ["run", "RAG", "--from-stage", "nonsense"])

    assert result.exit_code == 2
    assert "nonsense" in result.output


def test_run_reports_a_missing_saved_stage_as_a_clean_error():
    with (
        patch("landscape.cli.get_store", return_value=MagicMock()),
        patch(
            "landscape.cli.run_pipeline",
            side_effect=MissingStageError("No saved 'expand' output for 'RAG' to resume from."),
        ),
    ):
        result = CliRunner().invoke(main, ["run", "RAG", "--from-stage", "rank"])

    assert result.exit_code == 1
    assert "No saved 'expand' output" in result.output
    assert result.exception is None or isinstance(result.exception, SystemExit)


def test_run_warns_once_total_spend_passes_the_threshold(tmp_path):
    store = MagicMock()
    store.spend_warning.return_value = "Total OpenAI spend is $7.10 of the $10.00 budget."

    with (
        patch("landscape.cli.get_store", return_value=store),
        patch("landscape.cli.run_pipeline", return_value=make_result()),
    ):
        result = CliRunner().invoke(main, ["run", "RAG", "-o", str(tmp_path / "rag.md")])

    assert result.exit_code == 0, result.output
    assert "Warning: Total OpenAI spend is $7.10" in result.output


def test_eval_reports_recall_cost_and_runtime():
    fake_results = {
        "rag": {
            "candidate_recall": 0.9,
            "selected_recall": 0.7,
            "n_candidates": 150,
            "n_selected": 28,
            "n_gold": 10,
            "cost_usd": 0.01,
            "runtime_s": 12.3,
        }
    }

    with patch("eval.run_eval.report_eval", return_value=fake_results) as mock_report_eval:
        result = CliRunner().invoke(main, ["eval"])

    assert result.exit_code == 0, result.output
    mock_report_eval.assert_called_once()
    assert "rag" in result.output
    assert "70%" in result.output
    assert "total cost" in result.output


def test_eval_with_grounding_reports_pass_rate_and_unsupported_claims():
    fake_results = {
        "rag": {
            "candidate_recall": 0.9,
            "selected_recall": 0.7,
            "n_candidates": 150,
            "n_selected": 28,
            "n_gold": 10,
            "selected": [],
            "cost_usd": 0.01,
            "runtime_s": 12.3,
        }
    }
    fake_grounding = {
        "rag": {
            "n_checked": 10,
            "n_supported": 9,
            "pass_rate": 0.9,
            "failures": [{"paper_id": "arxiv:1", "claims": ["invented 12% gain"]}],
        }
    }

    with (
        patch("eval.run_eval.report_eval", return_value=fake_results),
        patch("eval.run_eval.report_grounding", return_value=fake_grounding) as mock_grounding,
    ):
        result = CliRunner().invoke(main, ["eval", "--grounding"])

    assert result.exit_code == 0, result.output
    mock_grounding.assert_called_once()
    assert mock_grounding.call_args.args[1] == fake_results  # reuses the eval's selected papers
    assert "rag grounding: 90% (9/10" in result.output
    assert "arxiv:1: invented 12% gain" in result.output


def test_eval_without_grounding_does_not_run_the_spot_check():
    with (
        patch("eval.run_eval.report_eval", return_value={}),
        patch("eval.run_eval.report_grounding") as mock_grounding,
    ):
        result = CliRunner().invoke(main, ["eval"])

    assert result.exit_code == 0, result.output
    mock_grounding.assert_not_called()
