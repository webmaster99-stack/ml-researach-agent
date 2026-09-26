"""Stage 4: extraction (spec §5.4)."""

from __future__ import annotations

import logging
from collections.abc import Callable

from pydantic import BaseModel

from landscape.llm import LLMClient
from landscape.models import Extraction, Paper
from landscape.prompts import load as load_prompt

logger = logging.getLogger(__name__)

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


_NOT_STATED = "Not stated in abstract"
# Below this the abstract may genuinely state nothing, so an all-"Not stated"
# answer is legitimate rather than a model overcorrection.
_MIN_ABSTRACT_CHARS = 200
_RETRY_NUDGE = (
    "\n\nNote: the abstract above is complete and does state this paper's problem, "
    "method and findings. Fill each field from it, and use "
    f'"{_NOT_STATED}" only for a field the abstract really does not cover.'
)


def is_all_not_stated(extraction: Extraction | _ExtractionFields) -> bool:
    """True when every prose field is "Not stated in abstract" — the model
    over-applying the never-invent rule (seen once with `gpt-5-nano`)."""
    return all(
        getattr(extraction, name).strip().rstrip(".").lower() == _NOT_STATED.lower()
        for name in ("problem", "method", "results", "contribution")
    )


def _looks_degenerate(paper: Paper, extraction: Extraction | _ExtractionFields) -> bool:
    return len(paper.abstract) >= _MIN_ABSTRACT_CHARS and is_all_not_stated(extraction)


def extract_paper(paper: Paper, llm: LLMClient) -> Extraction:
    """One structured-output LLM call per paper. Cached by `paper_id` alone —
    the prompt only depends on the paper's own title/abstract, so the same
    paper is never re-extracted across different topics or runs.

    If a full abstract still yields "Not stated in abstract" for every field,
    retry once with a nudge appended (a different prompt, so not a cache
    replay); if that fails too, keep the result rather than fail the run.
    """
    user = _TEMPLATE.format(title=paper.title, abstract=paper.abstract)

    def call(prompt: str) -> _ExtractionFields:
        return llm.complete_structured(
            tier="cheap",
            system=_SYSTEM,
            user=prompt,
            response_model=_ExtractionFields,
            cache_key_extra=paper.paper_id,
        )

    fields = call(user)
    if _looks_degenerate(paper, fields):
        logger.warning("All-'Not stated' extraction for %s; retrying once", paper.paper_id)
        fields = call(user + _RETRY_NUDGE)
    return Extraction(paper_id=paper.paper_id, **fields.model_dump())


def extract_papers(
    papers: list[Paper],
    llm: LLMClient,
    known: dict[str, Extraction] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Extraction]:
    """Extract every paper, reusing `known` extractions (from earlier runs, any
    topic) instead of calling the LLM — except all-"Not stated" ones for papers
    with a full abstract, which are redone so old bad extractions heal on the
    next run. `progress(done, total)` is called after each paper."""
    known = known or {}
    extractions: dict[str, Extraction] = {}
    for done, paper in enumerate(papers, start=1):
        saved = known.get(paper.paper_id)
        if saved is not None and not _looks_degenerate(paper, saved):
            extractions[paper.paper_id] = saved
        else:
            extractions[paper.paper_id] = extract_paper(paper, llm)
        if progress:
            progress(done, len(papers))
    return extractions
