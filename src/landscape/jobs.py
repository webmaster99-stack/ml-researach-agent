"""Background pipeline runs for the Streamlit app (spec §8: the pipeline runs
in a background thread so the UI stays responsive).

Streamlit re-executes the whole script on every interaction, so a run can't
live in the script; the app keeps one `JobManager` for the life of the server
process, starts runs on it, and polls `Job.snapshot()` to draw progress. The
worker thread never touches Streamlit — it only updates the `Job`.

One run at a time: this is a single-user tool with a small budget, and two
concurrent runs of the same topic would race on its landscape version.
"""

import threading
import time
from dataclasses import dataclass, field
from typing import Literal

from landscape.db import Store
from landscape.pipeline.run import STAGES, StageEvent, refresh_topic, run_pipeline

StageState = Literal["pending", "running", "done", "skipped"]
JobStatus = Literal["running", "done", "failed"]


class JobBusyError(RuntimeError):
    """A run is already in progress."""


@dataclass(frozen=True)
class JobSnapshot:
    """A consistent copy of a job's state, safe to read from the UI thread."""

    topic: str
    refresh: bool
    status: JobStatus
    stages: dict[str, tuple[StageState, str]]  # stage -> (state, detail)
    cost_usd: float
    elapsed_s: float
    landscape_id: int | None
    error: str | None


@dataclass
class Job:
    topic: str
    refresh: bool = False
    status: JobStatus = "running"
    cost_usd: float = 0.0
    landscape_id: int | None = None
    error: str | None = None
    stages: dict[str, tuple[StageState, str]] = field(
        default_factory=lambda: {stage: ("pending", "") for stage in STAGES}
    )
    _started: float = field(default_factory=time.monotonic)
    _ended: float | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def apply(self, event: StageEvent) -> None:
        """Progress callback for `run_pipeline`."""
        state: StageState = "running" if event.status in ("started", "progress") else event.status
        with self._lock:
            self.stages[event.stage] = (state, event.detail)
            self.cost_usd = event.cost_usd

    def succeed(self, landscape_id: int | None, cost_usd: float) -> None:
        with self._lock:
            self.status, self.landscape_id, self.cost_usd = "done", landscape_id, cost_usd
            self._ended = time.monotonic()

    def fail(self, error: str) -> None:
        with self._lock:
            self.status, self.error = "failed", error
            self._ended = time.monotonic()

    def snapshot(self) -> JobSnapshot:
        with self._lock:
            end = self._ended if self._ended is not None else time.monotonic()
            return JobSnapshot(
                topic=self.topic,
                refresh=self.refresh,
                status=self.status,
                stages=dict(self.stages),
                cost_usd=self.cost_usd,
                elapsed_s=end - self._started,
                landscape_id=self.landscape_id,
                error=self.error,
            )


class JobManager:
    def __init__(self, store: Store) -> None:
        self.store = store
        self._lock = threading.Lock()
        self._job: Job | None = None

    @property
    def job(self) -> Job | None:
        """The current (or most recently finished) job."""
        return self._job

    def start(self, topic: str, refresh: bool = False) -> Job:
        """Start a run in a background thread. `refresh=True` reuses the topic's
        saved queries and only rates/extracts new papers (`refresh_topic`)."""
        with self._lock:
            if self._job is not None and self._job.status == "running":
                raise JobBusyError(f"A run for {self._job.topic!r} is still in progress")
            job = Job(topic=topic, refresh=refresh)
            self._job = job
        threading.Thread(target=self._run, args=(job,), name=f"run-{topic}", daemon=True).start()
        return job

    def dismiss(self) -> None:
        """Forget a finished job (e.g. after showing its error)."""
        with self._lock:
            if self._job is not None and self._job.status != "running":
                self._job = None

    def _run(self, job: Job) -> None:
        try:
            if job.refresh:
                landscape, _papers, _extractions, run = refresh_topic(
                    job.topic, self.store, on_progress=job.apply
                )
            else:
                landscape, _papers, _extractions, run = run_pipeline(
                    job.topic, store=self.store, on_progress=job.apply
                )
        except BaseException as exc:
            job.fail(f"{type(exc).__name__}: {exc}")
            return
        job.succeed(landscape.id, run.cost_usd)
