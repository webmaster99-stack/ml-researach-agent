"""Stage 5: synthesis (spec §5.5).

Themes come from clustering paper embeddings (the LLM only labels clusters
and may flag a paper as misplaced — it doesn't invent the structure). The
overview is one cheap-tier call over the theme descriptions; the reading path
is one strong-tier call over every paper card. Citation edges come only from
real Semantic Scholar reference data, never from the LLM. Every paper id in
LLM output is grounding-checked against the selected set — see DECISIONS.md.
"""

from __future__ import annotations

import logging
from datetime import datetime

import numpy as np
from pydantic import BaseModel
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from landscape.config import settings
from landscape.llm import LLMClient
from landscape.models import Extraction, Landscape, Paper, RankedPaper, ReadingStep, Theme
from landscape.prompts import load as load_prompt

logger = logging.getLogger(__name__)

_LABEL_SYSTEM = "You name and describe a cluster of related ML papers."
_LABEL_TEMPLATE = load_prompt("theme_label.md")
_OVERVIEW_SYSTEM = "You write a concise overview of an ML research field from its themes."
_OVERVIEW_TEMPLATE = load_prompt("overview.md")
_PATH_SYSTEM = (
    "You order ML papers into a reading path for a newcomer to a research field. "
    "Use only the paper ids you are given; never invent ones."
)
_PATH_TEMPLATE = load_prompt("reading_path.md")

_FIXED_TRACKS = ("Start here", "Foundations", "Recent")


class _ClusterLabel(BaseModel):
    name: str
    description: str
    anchor_paper_ids: list[str]
    misplaced_paper_ids: list[str] = []


class _Overview(BaseModel):
    overview: str


class _StepFields(BaseModel):
    paper_id: str
    track: str
    why_now: str
    prerequisite_paper_ids: list[str] = []


class _ReadingPathResponse(BaseModel):
    steps: list[_StepFields]


# --- themes -----------------------------------------------------------------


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
) -> tuple[Theme, list[str]]:
    """Label one cluster. Returns the theme plus the ids the LLM flagged as
    misplaced (restricted to ids actually in this cluster)."""
    listing = "\n".join(
        f"- ({p.paper_id}) {p.title}: {extractions[p.paper_id].contribution}"
        for p in cluster_papers
    )
    label = llm.complete_structured(
        tier="cheap",
        system=_LABEL_SYSTEM,
        user=_LABEL_TEMPLATE.format(papers=listing),
        response_model=_ClusterLabel,
        cache_key_extra=[p.paper_id for p in cluster_papers],
    )

    valid_ids = {p.paper_id for p in cluster_papers}
    anchors = [pid for pid in label.anchor_paper_ids if pid in valid_ids]
    anchors = anchors or [cluster_papers[0].paper_id]
    misplaced = [pid for pid in dict.fromkeys(label.misplaced_paper_ids) if pid in valid_ids]

    theme = Theme(
        name=label.name,
        description=label.description,
        paper_ids=[p.paper_id for p in cluster_papers],
        anchor_paper_ids=anchors[:2],
    )
    return theme, misplaced


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom else 0.0


def _reassign_misplaced(
    themes: list[Theme], misplaced: list[list[str]], embeddings: dict[str, list[float]]
) -> None:
    """Move each paper the LLM flagged as misplaced to the next-closest
    cluster (by cosine similarity to the other clusters' centroids), in place.

    Centroids are computed once from the original clustering, so the result
    doesn't depend on the order papers are moved in. A move that would leave
    its source cluster empty is skipped, and moved papers are not re-labelled
    (no extra LLM call) — see DECISIONS.md.
    """
    if len(themes) < 2:
        return
    centroids = [np.mean([embeddings[pid] for pid in t.paper_ids], axis=0) for t in themes]

    for source_idx, paper_ids in enumerate(misplaced):
        source = themes[source_idx]
        for pid in paper_ids:
            if len(source.paper_ids) <= 1:
                break
            vector = np.array(embeddings[pid])
            target_idx = max(
                (i for i in range(len(themes)) if i != source_idx),
                key=lambda i: _cosine(vector, centroids[i]),
            )
            source.paper_ids.remove(pid)
            themes[target_idx].paper_ids.append(pid)
            if pid in source.anchor_paper_ids:
                source.anchor_paper_ids.remove(pid)
                if not source.anchor_paper_ids:
                    source.anchor_paper_ids.append(source.paper_ids[0])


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

    themes: list[Theme] = []
    misplaced: list[list[str]] = []
    for cluster_id in sorted(set(labels)):
        cluster_papers = [p for p, label in zip(papers, labels, strict=True) if label == cluster_id]
        theme, flagged = _label_cluster(cluster_papers, extractions, llm)
        themes.append(theme)
        misplaced.append(flagged)

    _reassign_misplaced(themes, misplaced, embeddings)
    return themes


# --- overview ---------------------------------------------------------------


def write_overview(topic: str, themes: list[Theme], llm: LLMClient) -> str:
    """One paragraph summarising the field, from the theme descriptions."""
    if not themes:
        return ""
    listing = "\n".join(f"- {t.name}: {t.description}" for t in themes)
    response = llm.complete_structured(
        tier="cheap",
        system=_OVERVIEW_SYSTEM,
        user=_OVERVIEW_TEMPLATE.format(topic=topic, themes=listing),
        response_model=_Overview,
        cache_key_extra=[topic, *(t.name for t in themes)],
    )
    return response.overview.strip()


# --- reading path -----------------------------------------------------------


def _invalid_ids(response: _ReadingPathResponse, valid_ids: set[str]) -> list[str]:
    """Every paper id in the LLM output (steps and their prerequisites) that
    isn't in the selected set, in first-seen order."""
    used = [pid for step in response.steps for pid in (step.paper_id, *step.prerequisite_paper_ids)]
    return [pid for pid in dict.fromkeys(used) if pid not in valid_ids]


def _clean_steps(
    response: _ReadingPathResponse,
    valid_ids: set[str],
    theme_by_paper: dict[str, str],
    theme_names: list[str],
) -> list[ReadingStep]:
    """Turn the LLM's steps into `ReadingStep`s, deterministically repairing
    what can be repaired without another LLM call: invalid ids are dropped,
    each paper appears once, `order` is the step's position (not the model's
    say-so), an unrecognised track falls back to the paper's own theme, and
    prerequisites must be earlier steps in the path.
    """
    tracks = {name.lower(): name for name in (*_FIXED_TRACKS, *theme_names)}
    steps: list[ReadingStep] = []
    placed: set[str] = set()
    for raw in response.steps:
        if raw.paper_id not in valid_ids or raw.paper_id in placed:
            continue
        track = tracks.get(raw.track.strip().lower()) or theme_by_paper.get(raw.paper_id, raw.track)
        prerequisites = [
            pid
            for pid in dict.fromkeys(raw.prerequisite_paper_ids)
            if pid in placed and pid != raw.paper_id
        ]
        steps.append(
            ReadingStep(
                order=len(steps) + 1,
                paper_id=raw.paper_id,
                why_now=raw.why_now,
                track=track,
                prerequisite_paper_ids=prerequisites,
            )
        )
        placed.add(raw.paper_id)
    return steps


def build_reading_path(
    topic: str,
    papers: list[Paper],
    ranked: list[RankedPaper],
    extractions: dict[str, Extraction],
    themes: list[Theme],
    llm: LLMClient,
) -> list[ReadingStep]:
    """One strong-tier call over all paper cards and themes, with a grounding
    check (spec §5.5): if the output references a paper id that isn't in the
    selected set, regenerate once (telling the model which ids were bad — an
    identical prompt would just hit the disk cache); if it still does, drop
    the invalid references and log a warning.
    """
    if not papers:
        return []

    roles = {rp.paper_id: rp.role for rp in ranked}
    theme_by_paper = {pid: t.name for t in themes for pid in t.paper_ids}
    valid_ids = {p.paper_id for p in papers}

    cards = []
    for p in papers:
        e = extractions[p.paper_id]
        prereqs = f"; prerequisites: {', '.join(e.prerequisites)}" if e.prerequisites else ""
        cards.append(
            f"- ({p.paper_id}) {p.title} [{p.year or 'year n/a'}, "
            f"role: {roles.get(p.paper_id, 'unknown')}, "
            f"theme: {theme_by_paper.get(p.paper_id, 'none')}] "
            f"contribution: {e.contribution}{prereqs}"
        )
    theme_listing = "\n".join(f"- {t.name}: {t.description}" for t in themes)

    def generate(feedback: str) -> _ReadingPathResponse:
        return llm.complete_structured(
            tier="strong",
            system=_PATH_SYSTEM,
            user=_PATH_TEMPLATE.format(
                topic=topic, themes=theme_listing, papers="\n".join(cards), feedback=feedback
            ),
            response_model=_ReadingPathResponse,
            cache_key_extra=[topic, *sorted(valid_ids)],
        )

    response = generate("")
    invalid = _invalid_ids(response, valid_ids)
    if invalid:
        logger.warning("Reading path used ids outside the selected set (%s); regenerating", invalid)
        response = generate(
            "\nYour previous answer used paper ids that are not in the list above: "
            f"{', '.join(invalid)}. Use only ids from the list above.\n"
        )
        invalid = _invalid_ids(response, valid_ids)
        if invalid:
            logger.warning(
                "Reading path still used ids outside the selected set (%s); dropping them", invalid
            )

    steps = _clean_steps(response, valid_ids, theme_by_paper, [t.name for t in themes])
    if not steps:
        logger.warning("Reading path is empty after grounding check")
    return steps


# --- edges ------------------------------------------------------------------


def build_edges(papers: list[Paper]) -> list[tuple[str, str]]:
    """(citing, cited) pairs among the selected papers, from real citation
    data only (`Paper.reference_ids`, which comes from Semantic Scholar) —
    never from the LLM (spec §4)."""
    selected_ids = {p.paper_id for p in papers}
    edges: list[tuple[str, str]] = []
    for paper in papers:
        for ref_id in dict.fromkeys(paper.reference_ids):
            if ref_id in selected_ids and ref_id != paper.paper_id:
                edges.append((paper.paper_id, ref_id))
    return edges


# --- orchestration ----------------------------------------------------------


def synthesize_landscape(
    topic: str,
    papers: list[Paper],
    ranked: list[RankedPaper],
    extractions: dict[str, Extraction],
    embeddings: dict[str, list[float]],
    llm: LLMClient,
    created_at: datetime,
) -> Landscape:
    themes = build_themes(papers, extractions, embeddings, llm)
    return Landscape(
        topic=topic,
        created_at=created_at,
        version=1,
        overview=write_overview(topic, themes, llm),
        themes=themes,
        reading_path=build_reading_path(topic, papers, ranked, extractions, themes, llm),
        edges=build_edges(papers),
        ranked=ranked,
    )
