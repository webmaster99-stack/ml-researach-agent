"""Unit tests for the parts of eval/run_eval.py that don't call a live API
(spec §4: tests never call OpenAI or any other live API). `report_candidate_
recall` itself is exercised by actually running it, per topic, and recorded
in DECISIONS.md — the same pattern M1 used for its live verification run.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from eval.run_eval import TOPICS, candidate_recall, load_gold  # noqa: E402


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
