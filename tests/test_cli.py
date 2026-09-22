from click.testing import CliRunner

from landscape.cli import main


def test_run_is_not_implemented_yet():
    result = CliRunner().invoke(main, ["run", "RAG"])

    assert result.exit_code != 0
    assert isinstance(result.exception, NotImplementedError)


def test_eval_is_not_implemented_yet():
    result = CliRunner().invoke(main, ["eval"])

    assert result.exit_code != 0
    assert isinstance(result.exception, NotImplementedError)
