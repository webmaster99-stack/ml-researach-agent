"""Data schemas (spec §6).

`Paper`, `Landscape` and `Run` are marked as SQLModel tables in the spec's
starting point. They stay plain Pydantic models (SQLModel `table=True`
classes skip validation); `db.py` has the matching table classes and converts
to and from these — see DECISIONS.md.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel


class Paper(BaseModel):
    paper_id: str  # canonical: "arxiv:XXXX" > "doi:..." > "s2:..."
    title: str
    abstract: str
    authors: list[str] = []
    year: int | None = None
    venue: str | None = None
    url: str
    citation_count: int | None = None
    influential_citation_count: int | None = None
    reference_ids: list[str] = []
    sources: list[str] = []  # which APIs returned it


class RankedPaper(BaseModel):
    paper_id: str
    relevance: float  # 0-10
    role: Literal[
        "foundational", "core_method", "survey", "benchmark_eval", "recent_advance", "tangential"
    ]
    reason: str
    final_score: float


class Extraction(BaseModel):
    paper_id: str
    problem: str
    method: str
    results: str  # "Not stated in abstract" allowed
    contribution: str
    key_terms: list[str] = []
    prerequisites: list[str] = []  # concepts a reader should know first


class Theme(BaseModel):
    name: str
    description: str
    paper_ids: list[str]
    anchor_paper_ids: list[str]


class ReadingStep(BaseModel):
    order: int
    paper_id: str
    why_now: str
    track: str  # "Start here", "Foundations", theme name, "Recent"
    # Earlier steps in the path worth reading first (spec §5.5: "lists its
    # prerequisites"); always ids of selected papers, see DECISIONS.md.
    prerequisite_paper_ids: list[str] = []


class Landscape(BaseModel):
    id: int | None = None
    topic: str
    created_at: datetime
    version: int = 1
    overview: str = ""
    themes: list[Theme] = []
    reading_path: list[ReadingStep] = []
    edges: list[tuple[str, str]] = []  # (citing, cited)
    # The selected papers with their role/relevance/reason, so a saved landscape
    # can show role badges without re-deriving them; not in spec §6 (DECISIONS.md).
    ranked: list[RankedPaper] = []


class Run(BaseModel):
    id: int | None = None
    topic: str
    status: str
    stage: str
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    started_at: datetime
    finished_at: datetime | None = None
    error: str | None = None  # set when status == "failed"
