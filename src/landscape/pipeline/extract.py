"""Stage 4: extraction (spec §5.4)."""

from __future__ import annotations

from pydantic import BaseModel

from landscape.llm import LLMClient
from landscape.models import Extraction, Paper
from landscape.prompts import load as load_prompt

_SYSTEM = (
    "You extract structured information from an ML paper abstract. Only use "
    "what the abstract states; never invent numbers or results."
)
_TEMPLATE = load_prompt("extract.md")


class _ExtractionFields(BaseModel):
    problem: str
    method: str
    results: str
    contribution: str
    key_terms: list[str] = []
    prerequisites: list[str] = []


def extract_paper(paper: Paper, llm: LLMClient) -> Extraction:
    """One structured-output LLM call per paper. Cached by `paper_id` alone —
    the prompt only depends on the paper's own title/abstract, so the same
    paper is never re-extracted across different topics or runs.
    """
    user = _TEMPLATE.format(title=paper.title, abstract=paper.abstract)
    fields = llm.complete_structured(
        tier="cheap",
        system=_SYSTEM,
        user=user,
        response_model=_ExtractionFields,
        cache_key_extra=paper.paper_id,
    )
    return Extraction(paper_id=paper.paper_id, **fields.model_dump())


def extract_papers(papers: list[Paper], llm: LLMClient) -> dict[str, Extraction]:
    return {paper.paper_id: extract_paper(paper, llm) for paper in papers}
