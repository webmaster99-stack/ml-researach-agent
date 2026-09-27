"""Pipeline orchestrator: expand -> retrieve (arXiv + Semantic Scholar +
OpenAlex, deduped/enriched/snowballed) -> rank (embedding pre-filter + LLM
re-rank + weighted final score + quota selection) -> extract -> synthesize
(themes, overview, reading path, citation edges, with grounding checks).

With a `Store`, each stage saves its output, so `from_stage` can re-run one
stage and everything after it without paying for the earlier ones, and a
repeat run of a topic only rates and extracts papers it hasn't seen (spec
§5.6) — see DECISIONS.md. Without a store nothing is persisted (used by tests
and one-off scripts). Every HTTP/LLM call is disk-cached either way.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from landscape.db import Store
from landscape.llm import LLMClient
from landscape.models import Extraction, Landscape, Paper, RankedPaper, Run
from landscape.pipeline.expand import expand_queries
from landscape.pipeline.extract import extract_papers
from landscape.pipeline.rank import Rating, rank, rating_version
from landscape.pipeline.retrieve import retrieve_candidates
from landscape.pipeline.synthesize import synthesize_landscape
from landscape.sources.arxiv import ArxivClient
from landscape.sources.openalex import OpenAlexClient
from landscape.sources.semantic_scholar import SemanticScholarClient

STAGES = ("expand", "retrieve", "rank", "extract", "synthesize")

PipelineResult = tuple[Landscape, dict[str, Paper], dict[str, Extraction], Run]


class MissingStageError(RuntimeError):
    """`from_stage` needs an earlier stage's saved output that isn't there."""


StageStatus = Literal["started", "progress", "done", "skipped"]


@dataclass(frozen=True)
class StageEvent:
    """One progress notification. `cost_usd` is the run's spend so far."""

    stage: str
    status: StageStatus
    detail: str = ""
    cost_usd: float = 0.0


ProgressCallback = Callable[[StageEvent], None]


class _RunRecorder:
    """Owns the `Run` record: keeps its stage/cost current, saves it when there
    is a store, and forwards progress events to the caller."""

    def __init__(
        self,
        topic: str,
        first_stage: str,
        llm: LLMClient,
        store: Store | None,
        on_progress: ProgressCallback | None,
    ) -> None:
        self.llm = llm
        self.store = store
        self.on_progress = on_progress
        self.run = Run(
            topic=topic, status="running", stage=first_stage, started_at=datetime.now(UTC)
        )
        self._save()

    def _save(self) -> None:
        tracker = self.llm.tracker
        self.run.tokens_in = tracker.tokens_in
        self.run.tokens_out = tracker.tokens_out
        self.run.cost_usd = tracker.cost_usd
        if self.store is not None:
            self.run = self.store.save_run(self.run)

    def event(self, stage: str, status: StageStatus, detail: str = "") -> None:
        if status in ("started", "done"):
            self.run.stage = stage
            self._save()
        if self.on_progress is not None:
            self.on_progress(StageEvent(stage, status, detail, self.llm.tracker.cost_usd))

    def finish(self, status: str, error: str | None = None) -> Run:
        self.run.status = status
        self.run.error = error
        self.run.finished_at = datetime.now(UTC)
        self._save()
        return self.run


def _saved_stage(store: Store | None, topic: str, stage: str) -> dict[str, Any]:
    payload = store.load_stage(topic, stage) if store is not None else None
    if payload is None:
        raise MissingStageError(
            f"No saved '{stage}' output for {topic!r} to resume from. "
            "Run the pipeline from an earlier stage first."
        )
    return payload


def _known_ratings(store: Store | None, topic: str) -> dict[str, Rating]:
    """Ratings from the topic's previous rank stage, for reuse (spec §5.6) —
    but only if they were produced by the re-rank prompt/model this run is
    still using. A changed prompt or model can rate the same paper
    differently, so a version mismatch discards all of them rather than
    silently mixing old and new ratings (see DECISIONS.md)."""
    payload = store.load_stage(topic, "rank") if store is not None else None
    if not payload or payload.get("rating_version") != rating_version():
        return {}
    return {
        d["paper_id"]: Rating(
            paper_id=d["paper_id"], relevance=d["relevance"], role=d["role"], reason=d["reason"]
        )
        for d in payload["scored"]
    }


def _dump(ranked: list[RankedPaper]) -> list[dict[str, Any]]:
    return [rp.model_dump(mode="json") for rp in ranked]


def run_pipeline(
    topic: str,
    llm: LLMClient | None = None,
    arxiv_client: ArxivClient | None = None,
    s2_client: SemanticScholarClient | None = None,
    openalex_client: OpenAlexClient | None = None,
    *,
    store: Store | None = None,
    from_stage: str | None = None,
    on_progress: ProgressCallback | None = None,
) -> PipelineResult:
    """Run the pipeline for `topic`, optionally resuming at `from_stage` (which
    then needs a `store` holding the earlier stages' output for this topic)."""
    if from_stage is not None:
        if from_stage not in STAGES:
            raise ValueError(f"Unknown stage {from_stage!r}; expected one of {', '.join(STAGES)}")
        if store is None:
            raise ValueError("Resuming from a stage needs a store with the earlier stages' output")
    start = STAGES.index(from_stage) if from_stage else 0

    llm = llm or LLMClient()
    recorder = _RunRecorder(topic, STAGES[start], llm, store, on_progress)
    try:
        landscape, papers_by_id, extractions = _run_stages(
            topic, start, llm, recorder, store, arxiv_client, s2_client, openalex_client
        )
    except BaseException as exc:
        recorder.finish("failed", f"{type(exc).__name__}: {exc}")
        raise
    return landscape, papers_by_id, extractions, recorder.finish("completed")


def refresh_topic(topic: str, store: Store, **kwargs: Any) -> PipelineResult:
    """Refresh a saved topic (spec §5.6): reuse its saved queries, re-run
    retrieval, rate and extract only papers not seen before, and save a new
    landscape version alongside the old ones."""
    return run_pipeline(topic, store=store, from_stage="retrieve", **kwargs)


def _run_stages(
    topic: str,
    start: int,
    llm: LLMClient,
    recorder: _RunRecorder,
    store: Store | None,
    arxiv_client: ArxivClient | None,
    s2_client: SemanticScholarClient | None,
    openalex_client: OpenAlexClient | None,
) -> tuple[Landscape, dict[str, Paper], dict[str, Extraction]]:
    event = recorder.event
    run_id = recorder.run.id
    for stage in STAGES[:start]:
        event(stage, "skipped", "using saved output")

    # 1. expand
    queries: list[str] = []
    if start == 0:
        event("expand", "started")
        queries = expand_queries(topic, llm)
        if store:
            store.save_stage(topic, "expand", {"queries": queries}, run_id)
        event("expand", "done", f"{len(queries)} queries")
    elif start <= 2:  # retrieve and rank both use the queries
        queries = _saved_stage(store, topic, "expand")["queries"]

    # 2. retrieve
    candidates: list[Paper] = []
    if start <= 1:
        event("retrieve", "started")
        candidates = retrieve_candidates(
            topic,
            queries,
            arxiv_client or ArxivClient(),
            s2_client or SemanticScholarClient(),
            openalex_client or OpenAlexClient(),
            llm,
        )
        if store:
            store.save_papers(candidates)
            store.save_stage(
                topic, "retrieve", {"paper_ids": [p.paper_id for p in candidates]}, run_id
            )
        event("retrieve", "done", f"{len(candidates)} candidates")
    elif start == 2:
        ids = _saved_stage(store, topic, "retrieve")["paper_ids"]
        stored = store.load_papers(ids)
        candidates = [stored[pid] for pid in ids if pid in stored]

    # 3. rank
    ranked: list[RankedPaper]
    embeddings: dict[str, list[float]]
    if start <= 2:
        event("rank", "started")
        known = _known_ratings(store, topic)
        result = rank(topic, queries, candidates, llm, known)
        ranked, embeddings = result.selected, result.embeddings
        by_id = {p.paper_id: p for p in candidates}
        selected = [by_id[rp.paper_id] for rp in ranked]
        if store:
            store.save_stage(
                topic,
                "rank",
                {
                    "selected": _dump(ranked),
                    "scored": _dump(result.scored),
                    # Only the selected papers' vectors: that's all synthesis
                    # clusters, and every candidate's would be megabytes.
                    "embeddings": {p.paper_id: embeddings[p.paper_id] for p in selected},
                    "rating_version": rating_version(),
                },
                run_id,
            )
        reused = sum(1 for rp in result.scored if rp.paper_id in known)
        event(
            "rank",
            "done",
            f"{len(selected)} selected; {len(result.scored) - reused} papers rated, "
            f"{reused} ratings reused",
        )
    else:
        payload = _saved_stage(store, topic, "rank")
        ranked = [RankedPaper.model_validate(d) for d in payload["selected"]]
        embeddings = payload["embeddings"]
        stored = store.load_papers([rp.paper_id for rp in ranked])
        missing = [rp.paper_id for rp in ranked if rp.paper_id not in stored]
        if missing:
            raise MissingStageError(f"Saved papers missing for the selection: {missing}")
        selected = [stored[rp.paper_id] for rp in ranked]

    # 4. extract
    selected_ids = [p.paper_id for p in selected]
    saved_extractions = store.load_extractions(selected_ids) if store else {}
    if start <= 3:
        event("extract", "started")
        extractions = extract_papers(
            selected,
            llm,
            known=saved_extractions,
            progress=lambda done, total: event("extract", "progress", f"{done}/{total} papers"),
        )
        new = {pid: e for pid, e in extractions.items() if pid not in saved_extractions}
        if store:
            store.save_extractions(new)
        event(
            "extract",
            "done",
            f"{len(new)} papers extracted, {len(extractions) - len(new)} reused",
        )
    else:
        extractions = saved_extractions
        missing = [pid for pid in selected_ids if pid not in extractions]
        if missing:
            raise MissingStageError(
                f"No saved extraction for {len(missing)} selected papers; "
                "re-run from the extract stage."
            )

    # 5. synthesize (+ persist the landscape as a new version)
    event("synthesize", "started")
    landscape = synthesize_landscape(
        topic, selected, ranked, extractions, embeddings, llm, created_at=recorder.run.started_at
    )
    if store:
        landscape = store.save_landscape(landscape, run_id)
    event("synthesize", "done", f"{len(landscape.themes)} themes")

    return landscape, {p.paper_id: p for p in selected}, extractions
