import re
from pathlib import Path

import pytest
import yaml

GOLD_DIR = Path(__file__).parent.parent / "eval" / "gold"
TOPICS = ["rag", "peft", "diffusion"]

PAPER_ID_RE = re.compile(r"^(arxiv|doi|s2):\S+$")


@pytest.mark.parametrize("topic", TOPICS)
def test_gold_file_exists_and_parses(topic):
    path = GOLD_DIR / f"{topic}.yaml"
    assert path.exists(), f"missing {path}"

    papers = yaml.safe_load(path.read_text(encoding="utf-8"))

    assert isinstance(papers, list)
    assert 8 <= len(papers) <= 10, f"{topic} has {len(papers)} gold papers, expected 8-10"


@pytest.mark.parametrize("topic", TOPICS)
def test_gold_entries_have_required_fields(topic):
    path = GOLD_DIR / f"{topic}.yaml"
    papers = yaml.safe_load(path.read_text(encoding="utf-8"))

    for entry in papers:
        assert entry.get("title"), f"{topic}: entry missing title: {entry}"
        assert isinstance(entry.get("year"), int), f"{topic}: bad year: {entry}"
        assert PAPER_ID_RE.match(entry.get("paper_id", "")), f"{topic}: bad paper_id: {entry}"


def test_no_duplicate_paper_ids_within_a_topic():
    for topic in TOPICS:
        path = GOLD_DIR / f"{topic}.yaml"
        papers = yaml.safe_load(path.read_text(encoding="utf-8"))
        ids = [p["paper_id"] for p in papers]

        assert len(ids) == len(set(ids)), f"{topic} has duplicate paper_id entries"
