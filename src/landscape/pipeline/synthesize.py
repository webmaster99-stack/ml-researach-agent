"""Stage 5: synthesis (spec §5.5).

M1 only builds themes via clustering + LLM labeling ("simple clustering",
the M1 acceptance criterion). Reading path, overview, citation edges and the
grounding-retry-then-drop behavior land in M4 — see DECISIONS.md. Anchor
papers are still validated against the cluster's own paper ids (falling back
to the first paper) since that check is cheap and keeps the output honest.
"""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from landscape.config import settings
from landscape.llm import LLMClient
from landscape.models import Extraction, Paper, Theme
from landscape.prompts import load as load_prompt

_SYSTEM = "You name and describe a cluster of related ML papers."
_TEMPLATE = load_prompt("theme_label.md")


class _ClusterLabel(BaseModel):
    name: str
    description: str
    anchor_paper_ids: list[str]


def _choose_k(n_papers: int, matrix: np.ndarray) -> int:
    max_k = min(settings.max_theme_clusters, n_papers - 1)
    if max_k < 2:
        return 1
    min_k = min(settings.min_theme_clusters, max_k)

    best_k, best_score = min_k, -1.0
    for k in range(min_k, max_k + 1):
        labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(matrix)
        if len(set(labels)) < 2:
            continue
        score = silhouette_score(matrix, labels)
        if score > best_score:
            best_score, best_k = score, k
    return best_k


def _label_cluster(
    cluster_papers: list[Paper], extractions: dict[str, Extraction], llm: LLMClient
) -> Theme:
    listing = "\n".join(
        f"- ({p.paper_id}) {p.title}: {extractions[p.paper_id].contribution}"
        for p in cluster_papers
    )
    user = _TEMPLATE.format(papers=listing)
    label = llm.complete_structured(
        tier="cheap",
        system=_SYSTEM,
        user=user,
        response_model=_ClusterLabel,
        cache_key_extra=[p.paper_id for p in cluster_papers],
    )

    valid_ids = {p.paper_id for p in cluster_papers}
    anchors = [pid for pid in label.anchor_paper_ids if pid in valid_ids]
    anchors = anchors or [cluster_papers[0].paper_id]

    return Theme(
        name=label.name,
        description=label.description,
        paper_ids=[p.paper_id for p in cluster_papers],
        anchor_paper_ids=anchors[:2],
    )


def build_themes(
    papers: list[Paper],
    extractions: dict[str, Extraction],
    embeddings: dict[str, list[float]],
    llm: LLMClient,
) -> list[Theme]:
    if not papers:
        return []

    matrix = np.array([embeddings[p.paper_id] for p in papers])
    k = _choose_k(len(papers), matrix)
    if k <= 1:
        labels = [0] * len(papers)
    else:
        labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(matrix)

    themes = []
    for cluster_id in sorted(set(labels)):
        cluster_papers = [p for p, label in zip(papers, labels, strict=True) if label == cluster_id]
        themes.append(_label_cluster(cluster_papers, extractions, llm))
    return themes
