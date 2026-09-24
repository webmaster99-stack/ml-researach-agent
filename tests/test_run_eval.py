"""Unit tests for the parts of eval/run_eval.py that don't call a live API
(spec §4: tests never call OpenAI or any other live API). `report_candidate_
recall` itself is exercised by actually running it, per topic, and recorded
in DECISIONS.md — the same pattern M1 used for its live verification run.
"""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).parent.parent))

from eval.run_eval import (  # noqa: E402
    TOPICS,
    _GroundingVerdict,
    candidate_recall,
    grounding_spot_check,
    load_gold,
    report_grounding,
)
from landscape.cache import DiskCache  # noqa: E402
from landscape.llm import CostTracker, LLMClient  # noqa: E402
from landscape.models import Paper  # noqa: E402
from landscape.pipeline.extract import _ExtractionFields  # noqa: E402


def test_candidate_recall_counts_overlap():
    gold = {"arxiv:1", "arxiv:2", "arxiv:3"}
    candidates = {"arxiv:1", "arxiv:2", "arxiv:99"}

    assert candidate_recall(gold, candidates) == 2 / 3


def test_candidate_recall_empty_gold_is_zero():
    assert candidate_recall(set(), {"arxiv:1"}) == 0.0


def test_candidate_recall_no_overlap_is_zero():
    assert candidate_recall({"arxiv:1"}, {"arxiv:2"}) == 0.0


def test_load_gold_matches_topics_dict():
    for topic_key in TOPICS:
        gold = load_gold(topic_key)
        assert isinstance(gold, list)
        assert all("paper_id" in entry for entry in gold)


def _parse_response(parsed):
    message = SimpleNamespace(parsed=parsed, refusal=None)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        usage=SimpleNamespace(prompt_tokens=20, completion_tokens=10),
    )


def _grounding_llm(tmp_path, unsupported_titles=()):
    """Mock LLM: extraction returns fixed fields; the judge fails any paper
    whose title is in `unsupported_titles`."""

    def respond(*, model, messages, response_format):
        if response_format is _ExtractionFields:
            return _parse_response(
                _ExtractionFields(
                    problem="p", method="m", results="Not stated in abstract", contribution="c"
                )
            )
        assert response_format is _GroundingVerdict
        # "\n" after the title so "Paper 3" doesn't also match "Paper 30".
        prompt = messages[-1]["content"]
        bad = any(f"Title: {t}\n" in prompt for t in unsupported_titles)
        claims = ["invented number"] if bad else []
        return _parse_response(_GroundingVerdict(supported=not bad, unsupported_claims=claims))

    openai_mock = MagicMock()
    openai_mock.chat.completions.parse.side_effect = respond
    return (
        LLMClient(client=openai_mock, cache=DiskCache(tmp_path), tracker=CostTracker()),
        openai_mock,
    )


def _papers(n):
    return [
        Paper(paper_id=f"arxiv:{i}", title=f"Paper {i}", abstract="abs", url=f"https://x/{i}")
        for i in range(n)
    ]


def test_grounding_spot_check_samples_ten_and_reports_pass_rate(tmp_path):
    llm, openai_mock = _grounding_llm(tmp_path)

    result = grounding_spot_check(_papers(30), llm)

    assert result["n_checked"] == 10
    assert result["pass_rate"] == 1.0
    assert result["failures"] == []
    # One extraction call + one judge call per sampled paper.
    assert openai_mock.chat.completions.parse.call_count == 20


def test_grounding_spot_check_reports_unsupported_extractions(tmp_path):
    # With <= 10 papers everything is sampled, so the failing one is always checked.
    llm, _ = _grounding_llm(tmp_path, unsupported_titles=["Paper 3"])

    result = grounding_spot_check(_papers(5), llm)

    assert result["n_checked"] == 5
    assert result["n_supported"] == 4
    assert result["pass_rate"] == 0.8
    assert result["failures"] == [{"paper_id": "arxiv:3", "claims": ["invented number"]}]


def test_grounding_spot_check_sample_is_reproducible(tmp_path):
    llm, _ = _grounding_llm(tmp_path / "a")
    llm2, _ = _grounding_llm(tmp_path / "b")
    papers = _papers(30)

    first = grounding_spot_check(papers, llm)
    second = grounding_spot_check(papers, llm2)

    assert first == second
    # Same sample -> same judged papers: the second call is served from a warm cache for free.
    llm_cached, openai_mock = _grounding_llm(tmp_path / "a")
    grounding_spot_check(papers, llm_cached)
    openai_mock.chat.completions.parse.assert_not_called()


def test_grounding_spot_check_with_no_papers_is_zero_not_a_crash(tmp_path):
    llm, _ = _grounding_llm(tmp_path)

    result = grounding_spot_check([], llm)

    assert result == {"n_checked": 0, "n_supported": 0, "pass_rate": 0.0, "failures": []}


def test_report_grounding_runs_per_topic_on_the_evals_selected_papers(tmp_path):
    llm, _ = _grounding_llm(tmp_path)
    eval_results = {"rag": {"selected": _papers(3)}, "peft": {"selected": _papers(2)}}

    checks = report_grounding(llm, eval_results)

    assert set(checks) == {"rag", "peft"}
    assert checks["rag"]["n_checked"] == 3
    assert checks["peft"]["n_checked"] == 2
