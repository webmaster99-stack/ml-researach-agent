"""Stage 3: ranking (spec §5.3).

M1 only implements the embedding pre-filter (§5.3.1), capped at the top 20
(the M1 acceptance criterion) instead of the full top ~60. The LLM re-rank
(§5.3.2), weighted final score (§5.3.3) and quota-based selection (§5.3.4)
that produce a full `RankedPaper` land in M3 — see DECISIONS.md.
"""

from __future__ import annotations

import numpy as np

from landscape.llm import LLMClient
from landscape.models import Paper


def _cosine(a: list[float], b: list[float]) -> float:
    va, vb = np.array(a), np.array(b)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    if denom == 0:
        return 0.0
    return float(np.dot(va, vb) / denom)


def rank_by_embedding(
    topic: str,
    queries: list[str],
    candidates: list[Paper],
    llm: LLMClient,
    top_n: int = 20,
) -> tuple[list[tuple[Paper, float]], dict[str, list[float]]]:
    """Score each candidate by its max cosine similarity to the topic or any
    expanded query, and return the top `top_n` alongside every candidate's
    embedding (so later stages, e.g. clustering, can reuse it without paying
    for the embedding call again).
    """
    if not candidates:
        return [], {}

    query_texts = [topic, *(q for q in queries if q != topic)]
    candidate_texts = [f"{p.title}. {p.abstract}" for p in candidates]

    query_vectors = llm.embed(query_texts)
    candidate_vectors = llm.embed(candidate_texts)

    embeddings_by_id = {p.paper_id: v for p, v in zip(candidates, candidate_vectors, strict=True)}

    scored = [
        (paper, max(_cosine(vector, qv) for qv in query_vectors))
        for paper, vector in zip(candidates, candidate_vectors, strict=True)
    ]
    scored.sort(key=lambda pair: pair[1], reverse=True)

    return scored[:top_n], embeddings_by_id
