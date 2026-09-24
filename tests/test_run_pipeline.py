"""End-to-end test of the pipeline: expand -> retrieve (arXiv, mocked) ->
rank -> extract -> synthesize, with a fully mocked OpenAI client.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

from landscape.cache import DiskCache
from landscape.llm import CostTracker, LLMClient
from landscape.models import Paper
from landscape.pipeline.expand import _QueryExpansion
from landscape.pipeline.extract import _ExtractionFields
from landscape.pipeline.rank import _RerankBatch, _RerankItem
from landscape.pipeline.run import run_pipeline
from landscape.pipeline.synthesize import (
    _ClusterLabel,
    _Overview,
    _ReadingPathResponse,
    _StepFields,
)


def fake_parse_response(parsed):
    message = SimpleNamespace(parsed=parsed, refusal=None)
    choice = SimpleNamespace(message=message)
    usage = SimpleNamespace(prompt_tokens=40, completion_tokens=20)
    return SimpleNamespace(choices=[choice], usage=usage)


def make_paper(paper_id, title):
    return Paper(
        paper_id=paper_id,
        title=title,
        abstract=f"Abstract for {title}.",
        url=f"https://arxiv.org/abs/{paper_id}",
        year=2021,
    )


def test_run_pipeline_produces_a_landscape_with_themes_under_budget(tmp_path):
    n_papers = 6
    papers = [make_paper(f"arxiv:{i}", f"Paper {i}") for i in range(n_papers)]

    arxiv_client = MagicMock()
    arxiv_client.search.return_value = papers
    s2_client = MagicMock()
    s2_client.search.return_value = []
    s2_client.batch.side_effect = lambda ids: [{} for _ in ids]
    openalex_client = MagicMock()
    openalex_client.search.return_value = []

    openai_mock = MagicMock()

    def parse_side_effect(*, model, messages, response_format):
        if response_format is _QueryExpansion:
            return fake_parse_response(_QueryExpansion(queries=["dense retrieval"]))
        if response_format is _RerankBatch:
            return fake_parse_response(
                _RerankBatch(
                    papers=[
                        _RerankItem(
                            paper_id=p.paper_id, relevance=8.0, role="core_method", reason="ok"
                        )
                        for p in papers
                    ]
                )
            )
        if response_format is _ExtractionFields:
            return fake_parse_response(
                _ExtractionFields(
                    problem="p", method="m", results="Not stated in abstract", contribution="c"
                )
            )
        if response_format is _ClusterLabel:
            return fake_parse_response(
                _ClusterLabel(name="Theme", description="desc", anchor_paper_ids=[])
            )
        if response_format is _Overview:
            return fake_parse_response(_Overview(overview="A field overview."))
        if response_format is _ReadingPathResponse:
            return fake_parse_response(
                _ReadingPathResponse(
                    steps=[
                        _StepFields(
                            paper_id=p.paper_id,
                            track="Foundations",
                            why_now="read it",
                            prerequisite_paper_ids=[],
                        )
                        for p in papers[:3]
                    ]
                )
            )
        raise AssertionError(f"unexpected response_format: {response_format}")

    openai_mock.chat.completions.parse.side_effect = parse_side_effect
    openai_mock.embeddings.create.side_effect = lambda model, input: SimpleNamespace(
        data=[SimpleNamespace(embedding=[float(i), 1.0]) for i, _ in enumerate(input)],
        usage=SimpleNamespace(prompt_tokens=10 * len(input)),
    )

    llm = LLMClient(client=openai_mock, cache=DiskCache(tmp_path), tracker=CostTracker())

    landscape, papers_by_id, extractions, run = run_pipeline(
        "RAG",
        llm=llm,
        arxiv_client=arxiv_client,
        s2_client=s2_client,
        openalex_client=openalex_client,
    )

    assert landscape.topic == "RAG"
    assert len(papers_by_id) == n_papers
    assert set(extractions) == set(papers_by_id)
    assert landscape.themes
    assert sum(len(t.paper_ids) for t in landscape.themes) == n_papers
    assert landscape.overview == "A field overview."
    assert [step.order for step in landscape.reading_path] == [1, 2, 3]
    assert {step.paper_id for step in landscape.reading_path} <= set(papers_by_id)
    assert run.cost_usd == llm.tracker.cost_usd
    assert run.cost_usd < 0.05
