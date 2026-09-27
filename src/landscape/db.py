"""Persistence (spec §5.6, §6): SQLModel over SQLite, or any SQLAlchemy URL
(e.g. Postgres) via `DATABASE_URL`.

The table classes here mirror the Pydantic models in `models.py` rather than
replacing them — SQLModel `table=True` classes skip validation, and nested
models (themes, reading steps) need JSON columns either way — and `Store`
converts between the two, so the pipeline never sees a table class. List and
nested fields are stored as generic JSON columns to stay portable.

What is stored:
- `paper`, `extraction`: global, keyed by `paper_id`, reused across topics.
- `stage_output`: each pipeline stage's output for a topic (latest run wins),
  so a stage can be re-run alone (`--from-stage`) and a refresh can reuse the
  previous run's ratings.
- `landscape`: every synthesized landscape, versioned per topic and never
  overwritten (spec §5.6).
- `run`: one row per pipeline run with its token/cost totals; the sum of
  `cost_usd` is the running total of all spend (spec §7).

There are no migrations: tables are created if missing, and a schema change
needs the DB file deleted (or a manual ALTER) — see DECISIONS.md.
"""

import functools
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel
from sqlalchemy import JSON, Column, UniqueConstraint, func
from sqlalchemy.engine import Engine
from sqlalchemy.pool import StaticPool
from sqlmodel import Field, Session, SQLModel, create_engine, select

from landscape.config import settings
from landscape.models import Extraction, Landscape, Paper, Run
from landscape.pipeline.retrieve import merge_papers

_CHUNK = 500  # keeps `IN (...)` lists well under SQLite's bound-variable limit


def topic_key(topic: str) -> str:
    """Case- and whitespace-insensitive identity of a topic ("RAG" == " rag ")."""
    return " ".join(topic.lower().split())


# --- tables -----------------------------------------------------------------


class PaperRow(SQLModel, table=True):
    __tablename__ = "paper"

    paper_id: str = Field(primary_key=True)
    title: str
    abstract: str
    authors: list = Field(default_factory=list, sa_column=Column(JSON))
    year: int | None = None
    venue: str | None = None
    url: str
    citation_count: int | None = None
    influential_citation_count: int | None = None
    reference_ids: list = Field(default_factory=list, sa_column=Column(JSON))
    sources: list = Field(default_factory=list, sa_column=Column(JSON))


class ExtractionRow(SQLModel, table=True):
    __tablename__ = "extraction"

    paper_id: str = Field(primary_key=True)
    problem: str
    method: str
    results: str
    contribution: str
    key_terms: list = Field(default_factory=list, sa_column=Column(JSON))
    prerequisites: list = Field(default_factory=list, sa_column=Column(JSON))


class RunRow(SQLModel, table=True):
    __tablename__ = "run"

    id: int | None = Field(default=None, primary_key=True)
    topic: str
    status: str
    stage: str
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    started_at: datetime
    finished_at: datetime | None = None
    error: str | None = None


class StageOutputRow(SQLModel, table=True):
    __tablename__ = "stage_output"

    topic_key: str = Field(primary_key=True)
    stage: str = Field(primary_key=True)
    run_id: int | None = None
    saved_at: datetime
    payload: dict = Field(default_factory=dict, sa_column=Column(JSON))


class LandscapeRow(SQLModel, table=True):
    __tablename__ = "landscape"
    __table_args__ = (UniqueConstraint("topic_key", "version"),)

    id: int | None = Field(default=None, primary_key=True)
    topic: str
    topic_key: str = Field(index=True)
    created_at: datetime
    version: int
    overview: str = ""
    themes: list = Field(default_factory=list, sa_column=Column(JSON))
    reading_path: list = Field(default_factory=list, sa_column=Column(JSON))
    edges: list = Field(default_factory=list, sa_column=Column(JSON))
    ranked: list = Field(default_factory=list, sa_column=Column(JSON))
    run_id: int | None = None


# --- what the Store hands back -----------------------------------------------


class LandscapeSummary(BaseModel):
    """One row of the saved-landscapes list."""

    id: int
    topic: str
    version: int
    created_at: datetime
    n_papers: int


class SavedLandscape(BaseModel):
    """A landscape with everything needed to render or export it."""

    landscape: Landscape
    papers: dict[str, Paper]
    extractions: dict[str, Extraction]
    run: Run | None = None


# --- helpers ----------------------------------------------------------------


def _naive_utc(dt: datetime) -> datetime:
    """SQLite drops tzinfo, so store naive UTC and re-attach it on the way out."""
    return dt.astimezone(UTC).replace(tzinfo=None) if dt.tzinfo else dt


def _aware(dt: datetime | None) -> datetime | None:
    return dt.replace(tzinfo=UTC) if dt is not None and dt.tzinfo is None else dt


def _chunks(items: list[str]) -> list[list[str]]:
    return [items[i : i + _CHUNK] for i in range(0, len(items), _CHUNK)]


def make_engine(url: str) -> Engine:
    if not url.startswith("sqlite"):
        # pre_ping: hosted Postgres (Neon, Supabase, ...) closes idle connections,
        # and a long-lived Streamlit server would otherwise hit a dead one.
        return create_engine(url, pool_pre_ping=True)
    # The pipeline runs in a background thread while the UI reads, so the
    # connection must be usable across threads, and a writer briefly holding
    # the file lock should make a reader wait rather than error.
    connect_args: dict[str, Any] = {"check_same_thread": False, "timeout": 30}
    if url in ("sqlite://", "sqlite:///:memory:"):
        # One shared connection, or every session would see its own empty DB.
        return create_engine(url, connect_args=connect_args, poolclass=StaticPool)
    return create_engine(url, connect_args=connect_args)


def _paper_from_row(row: PaperRow) -> Paper:
    return Paper.model_validate(row.model_dump())


def _run_from_row(row: RunRow) -> Run:
    data = row.model_dump()
    data["started_at"] = _aware(row.started_at)
    data["finished_at"] = _aware(row.finished_at)
    return Run.model_validate(data)


# --- the store --------------------------------------------------------------


class Store:
    def __init__(self, url: str | None = None) -> None:
        self.engine = make_engine(url or settings.database_url)
        SQLModel.metadata.create_all(self.engine)
        self._reap_stale_runs()

    def _reap_stale_runs(self) -> None:
        """Fail any run still marked "running" from a previous process.

        Only one run happens at a time per process (`JobManager`'s "one run at
        a time" rule, or a single CLI invocation), and a freshly constructed
        `Store` never has one of its own in flight yet, so a "running" row
        already on disk at startup can only be left over from a process that
        was killed before it could call `finish()` — never a run genuinely
        still in progress in this process. (A run in a *different*, still-live
        process sharing this DATABASE_URL would also get reaped here; this
        tool is single-user and documented as one-run-at-a-time, so that's an
        accepted, narrow edge case rather than one worth guarding against.)
        """
        now = _naive_utc(datetime.now(UTC))
        with Session(self.engine) as session:
            stale = session.exec(select(RunRow).where(RunRow.status == "running")).all()
            for row in stale:
                row.status = "failed"
                row.error = "Process was killed or restarted while this run was in progress."
                row.finished_at = now
            if stale:
                session.commit()

    # runs and spend

    def save_run(self, run: Run) -> Run:
        """Insert the run (assigning its id) or update it if it already has one."""
        data = run.model_dump(exclude={"id"})
        data["started_at"] = _naive_utc(run.started_at)
        data["finished_at"] = _naive_utc(run.finished_at) if run.finished_at else None
        with Session(self.engine) as session:
            row = session.get(RunRow, run.id) if run.id is not None else None
            if row is None:
                row = RunRow(**data)
                session.add(row)
            else:
                for key, value in data.items():
                    setattr(row, key, value)
            session.commit()
            session.refresh(row)
            return _run_from_row(row)

    def total_spend(self) -> float:
        """Running total of every run's cost, failed and partial ones included."""
        with Session(self.engine) as session:
            return float(session.exec(select(func.coalesce(func.sum(RunRow.cost_usd), 0.0))).one())

    def spend_warning(self) -> str | None:
        """A message once total spend has passed `warn_total_spend_usd` (spec §7)."""
        total = self.total_spend()
        if total < settings.warn_total_spend_usd:
            return None
        return (
            f"Total OpenAI spend is ${total:.2f} of the ${settings.total_budget_usd:.2f} budget "
            f"(warning threshold ${settings.warn_total_spend_usd:.2f})."
        )

    # papers and extractions

    def save_papers(self, papers: list[Paper]) -> None:
        """Upsert. A paper already stored is merged with the new record (new
        values win, gaps are filled from the old one), so a run whose Semantic
        Scholar enrichment failed can't erase citation data an earlier run got."""
        unique = {p.paper_id: p for p in papers}
        with Session(self.engine) as session:
            existing = {
                row.paper_id: row
                for chunk in _chunks(list(unique))
                for row in session.exec(select(PaperRow).where(PaperRow.paper_id.in_(chunk)))
            }
            for paper_id, paper in unique.items():
                row = existing.get(paper_id)
                if row is None:
                    session.add(PaperRow(**paper.model_dump()))
                    continue
                for key, value in merge_papers(paper, _paper_from_row(row)).model_dump().items():
                    setattr(row, key, value)
            session.commit()

    def load_papers(self, paper_ids: list[str]) -> dict[str, Paper]:
        with Session(self.engine) as session:
            return {
                row.paper_id: _paper_from_row(row)
                for chunk in _chunks(paper_ids)
                for row in session.exec(select(PaperRow).where(PaperRow.paper_id.in_(chunk)))
            }

    def save_extractions(self, extractions: dict[str, Extraction]) -> None:
        with Session(self.engine) as session:
            for extraction in extractions.values():
                session.merge(ExtractionRow(**extraction.model_dump()))
            session.commit()

    def load_extractions(self, paper_ids: list[str]) -> dict[str, Extraction]:
        with Session(self.engine) as session:
            return {
                row.paper_id: Extraction.model_validate(row.model_dump())
                for chunk in _chunks(paper_ids)
                for row in session.exec(
                    select(ExtractionRow).where(ExtractionRow.paper_id.in_(chunk))
                )
            }

    # stage outputs

    def save_stage(
        self, topic: str, stage: str, payload: dict[str, Any], run_id: int | None = None
    ) -> None:
        with Session(self.engine) as session:
            session.merge(
                StageOutputRow(
                    topic_key=topic_key(topic),
                    stage=stage,
                    run_id=run_id,
                    saved_at=_naive_utc(datetime.now(UTC)),
                    payload=payload,
                )
            )
            session.commit()

    def load_stage(self, topic: str, stage: str) -> dict[str, Any] | None:
        with Session(self.engine) as session:
            row = session.get(StageOutputRow, (topic_key(topic), stage))
            return row.payload if row is not None else None

    # landscapes

    def save_landscape(self, landscape: Landscape, run_id: int | None = None) -> Landscape:
        """Store `landscape` as the next version of its topic and return it with
        its `id` and `version` filled in. Earlier versions are left untouched."""
        key = topic_key(landscape.topic)
        with Session(self.engine) as session:
            latest = session.exec(
                select(func.max(LandscapeRow.version)).where(LandscapeRow.topic_key == key)
            ).one()
            version = (latest or 0) + 1
            dumped = landscape.model_dump(mode="json")
            row = LandscapeRow(
                topic=landscape.topic,
                topic_key=key,
                created_at=_naive_utc(landscape.created_at),
                version=version,
                overview=landscape.overview,
                themes=dumped["themes"],
                reading_path=dumped["reading_path"],
                edges=dumped["edges"],
                ranked=dumped["ranked"],
                run_id=run_id,
            )
            session.add(row)
            session.commit()
            session.refresh(row)
            return self._landscape_from_row(row)

    @staticmethod
    def _landscape_from_row(row: LandscapeRow) -> Landscape:
        return Landscape(
            id=row.id,
            topic=row.topic,
            created_at=_aware(row.created_at),
            version=row.version,
            overview=row.overview,
            themes=row.themes,
            reading_path=row.reading_path,
            edges=row.edges,
            ranked=row.ranked,
        )

    def list_landscapes(self) -> list[LandscapeSummary]:
        """Every saved landscape (all versions), newest first."""
        with Session(self.engine) as session:
            rows = session.exec(
                select(LandscapeRow).order_by(
                    LandscapeRow.created_at.desc(), LandscapeRow.id.desc()
                )
            ).all()
            return [
                LandscapeSummary(
                    id=row.id,
                    topic=row.topic,
                    version=row.version,
                    created_at=_aware(row.created_at),
                    n_papers=len(row.ranked),
                )
                for row in rows
            ]

    def load_landscape(self, landscape_id: int) -> SavedLandscape | None:
        with Session(self.engine) as session:
            row = session.get(LandscapeRow, landscape_id)
            if row is None:
                return None
            landscape = self._landscape_from_row(row)
            run_row = session.get(RunRow, row.run_id) if row.run_id is not None else None
            run = _run_from_row(run_row) if run_row is not None else None

        paper_ids = list(
            dict.fromkeys(pid for theme in landscape.themes for pid in theme.paper_ids)
        )
        return SavedLandscape(
            landscape=landscape,
            papers=self.load_papers(paper_ids),
            extractions=self.load_extractions(paper_ids),
            run=run,
        )


@functools.lru_cache(maxsize=1)
def get_store() -> Store:
    """The process-wide store for `DATABASE_URL`."""
    return Store()
