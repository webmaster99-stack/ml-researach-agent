from types import SimpleNamespace
from unittest.mock import MagicMock

from landscape.cache import DiskCache
from landscape.llm import CostTracker, LLMClient
from landscape.models import Extraction, Paper
from landscape.pipeline.extract import _ExtractionFields, extract_paper, extract_papers


def fake_parse_response(parsed):
    message = SimpleNamespace(parsed=parsed, refusal=None)
    choice = SimpleNamespace(message=message)
    usage = SimpleNamespace(prompt_tokens=50, completion_tokens=30)
    return SimpleNamespace(choices=[choice], usage=usage)


def make_llm(tmp_path, fields):
    openai_mock = MagicMock()
    openai_mock.chat.completions.parse.return_value = fake_parse_response(fields)
    return LLMClient(client=openai_mock, cache=DiskCache(tmp_path), tracker=CostTracker())


def make_paper(paper_id="arxiv:1", title="A Paper"):
    return Paper(paper_id=paper_id, title=title, abstract="an abstract", url="https://x")


def test_extract_paper_returns_extraction_with_paper_id(tmp_path):
    fields = _ExtractionFields(
        problem="p", method="m", results="Not stated in abstract", contribution="c"
    )
    llm = make_llm(tmp_path, fields)
    paper = make_paper()

    extraction = extract_paper(paper, llm)

    assert extraction.paper_id == "arxiv:1"
    assert extraction.problem == "p"
    assert extraction.results == "Not stated in abstract"


def test_extract_paper_is_cached_by_paper_id_regardless_of_topic(tmp_path):
    fields = _ExtractionFields(problem="p", method="m", results="r", contribution="c")
    llm = make_llm(tmp_path, fields)
    paper = make_paper()

    extract_paper(paper, llm)
    extract_paper(paper, llm)

    llm.client.chat.completions.parse.assert_called_once()


def test_extract_papers_returns_dict_keyed_by_paper_id(tmp_path):
    fields = _ExtractionFields(problem="p", method="m", results="r", contribution="c")
    llm = make_llm(tmp_path, fields)
    papers = [make_paper("arxiv:1", "A"), make_paper("arxiv:2", "B")]

    extractions = extract_papers(papers, llm)

    assert set(extractions) == {"arxiv:1", "arxiv:2"}


def test_extract_papers_reuses_known_extractions_and_reports_progress(tmp_path):
    fields = _ExtractionFields(problem="p", method="m", results="r", contribution="c")
    llm = make_llm(tmp_path, fields)
    papers = [make_paper("arxiv:1", "A"), make_paper("arxiv:2", "B")]
    known = {
        "arxiv:1": Extraction(
            paper_id="arxiv:1", problem="old", method="m", results="r", contribution="c"
        )
    }
    seen = []

    extractions = extract_papers(
        papers, llm, known=known, progress=lambda d, t: seen.append((d, t))
    )

    assert extractions["arxiv:1"].problem == "old"  # reused, not re-extracted
    assert extractions["arxiv:2"].problem == "p"
    llm.client.chat.completions.parse.assert_called_once()  # only the unknown paper
    assert seen == [(1, 2), (2, 2)]


LONG_ABSTRACT = "We study retrieval-augmented generation and evaluate it on QA. " * 6
NOT_STATED = _ExtractionFields(
    problem="Not stated in abstract",
    method="Not stated in abstract",
    results="Not stated in abstract.",
    contribution="not stated in abstract",
)
GOOD = _ExtractionFields(problem="p", method="m", results="r", contribution="c")


def make_full_paper(paper_id="arxiv:1"):
    return Paper(paper_id=paper_id, title="T", abstract=LONG_ABSTRACT, url="https://x")


def make_llm_sequence(tmp_path, *responses):
    openai_mock = MagicMock()
    openai_mock.chat.completions.parse.side_effect = [fake_parse_response(r) for r in responses]
    return LLMClient(client=openai_mock, cache=DiskCache(tmp_path), tracker=CostTracker())


def test_all_not_stated_with_full_abstract_is_retried_once(tmp_path):
    llm = make_llm_sequence(tmp_path, NOT_STATED, GOOD)

    extraction = extract_paper(make_full_paper(), llm)

    assert extraction.problem == "p"
    calls = llm.client.chat.completions.parse.call_args_list
    assert len(calls) == 2
    retry_user = calls[1].kwargs["messages"][1]["content"]
    assert retry_user != calls[0].kwargs["messages"][1]["content"]  # not a cache replay
    assert "complete and does state" in retry_user


def test_all_not_stated_after_retry_is_kept_not_raised(tmp_path):
    llm = make_llm_sequence(tmp_path, NOT_STATED, NOT_STATED)

    extraction = extract_paper(make_full_paper(), llm)

    assert extraction.problem == "Not stated in abstract"
    assert llm.client.chat.completions.parse.call_count == 2  # one retry, no loop


def test_all_not_stated_with_short_abstract_is_not_retried(tmp_path):
    llm = make_llm_sequence(tmp_path, NOT_STATED)

    extract_paper(make_paper(), llm)  # abstract is "an abstract"

    llm.client.chat.completions.parse.assert_called_once()


def test_partial_not_stated_is_not_retried(tmp_path):
    partial = GOOD.model_copy(update={"results": "Not stated in abstract"})
    llm = make_llm_sequence(tmp_path, partial)

    extract_paper(make_full_paper(), llm)

    llm.client.chat.completions.parse.assert_called_once()


def test_extract_papers_redoes_saved_all_not_stated_extraction(tmp_path):
    llm = make_llm_sequence(tmp_path, GOOD)
    known = {"arxiv:1": Extraction(paper_id="arxiv:1", **NOT_STATED.model_dump())}

    extractions = extract_papers([make_full_paper()], llm, known=known)

    assert extractions["arxiv:1"].problem == "p"
    llm.client.chat.completions.parse.assert_called_once()
