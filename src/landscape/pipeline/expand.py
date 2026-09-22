"""Stage 1: topic -> 5-6 search queries (spec §5.1)."""

from __future__ import annotations

from pydantic import BaseModel

from landscape.llm import LLMClient
from landscape.prompts import load as load_prompt

_SYSTEM = (
    "You are a research assistant that expands an ML topic into a small set "
    "of search queries for academic paper databases."
)
_TEMPLATE = load_prompt("expand.md")


class _QueryExpansion(BaseModel):
    queries: list[str]


def expand_queries(topic: str, llm: LLMClient) -> list[str]:
    """Topic -> deduped list of search queries, always including the raw topic."""
    user = _TEMPLATE.format(topic=topic)
    result = llm.complete_structured(
        tier="cheap",
        system=_SYSTEM,
        user=user,
        response_model=_QueryExpansion,
        cache_key_extra=topic,
    )

    queries = [topic, *(q.strip() for q in result.queries if q.strip())]
    seen: set[str] = set()
    deduped: list[str] = []
    for query in queries:
        key = query.lower()
        if key not in seen:
            seen.add(key)
            deduped.append(query)
    return deduped
