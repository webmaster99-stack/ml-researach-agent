"""Pipeline orchestrator. M2: expand -> retrieve (arXiv + Semantic Scholar +
OpenAlex, deduped/enriched/snowballed) -> rank (embedding top 20) -> extract
-> synthesize (simple clustering). Persistence (saving each stage to the
DB, `--from-stage` resumption) lands in M5 — see DECISIONS.md. Every
HTTP/LLM call is disk-cached regardless, so re-running the same topic still
costs nothing.
"""

from __future__ import annotations

from datetime import UTC, datetime

from landscape.llm import LLMClient
from landscape.models import Extraction, Landscape, Paper, Run
from landscape.pipeline.expand import expand_queries
from landscape.pipeline.extract import extract_papers
from landscape.pipeline.rank import rank_by_embedding
from landscape.pipeline.retrieve import retrieve_candidates
from landscape.pipeline.synthesize import build_themes
from landscape.sources.arxiv import ArxivClient
from landscape.sources.openalex import OpenAlexClient
from landscape.sources.semantic_scholar import SemanticScholarClient

PipelineResult = tuple[Landscape, dict[str, Paper], dict[str, Extraction], Run]


def run_pipeline(
    topic: str,
    llm: LLMClient | None = None,
    arxiv_client: ArxivClient | None = None,
    s2_client: SemanticScholarClient | None = None,
    openalex_client: OpenAlexClient | None = None,
    top_n: int = 20,
) -> PipelineResult:
    llm = llm or LLMClient()
    arxiv_client = arxiv_client or ArxivClient()
    s2_client = s2_client or SemanticScholarClient()
    openalex_client = openalex_client or OpenAlexClient()
    started_at = datetime.now(UTC)

    queries = expand_queries(topic, llm)
    candidates = retrieve_candidates(topic, queries, arxiv_client, s2_client, openalex_client, llm)
    ranked, embeddings = rank_by_embedding(topic, queries, candidates, llm, top_n=top_n)
    selected = [paper for paper, _score in ranked]

    extractions = extract_papers(selected, llm)
    themes = build_themes(selected, extractions, embeddings, llm)

    landscape = Landscape(
        topic=topic,
        created_at=started_at,
        version=1,
        overview="",
        themes=themes,
        reading_path=[],
        edges=[],
    )
    run = Run(
        topic=topic,
        status="completed",
        stage="synthesize",
        tokens_in=llm.tracker.tokens_in,
        tokens_out=llm.tracker.tokens_out,
        cost_usd=llm.tracker.cost_usd,
        started_at=started_at,
        finished_at=datetime.now(UTC),
    )
    papers_by_id = {p.paper_id: p for p in selected}

    return landscape, papers_by_id, extractions, run
