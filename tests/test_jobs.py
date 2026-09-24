import threading
import time
from datetime import UTC, datetime
from unittest.mock import MagicMock

import pytest

from landscape.jobs import JobBusyError, JobManager
from landscape.models import Landscape, Run
from landscape.pipeline.run import STAGES, StageEvent


def wait_until_finished(job, timeout=5.0):
    deadline = time.monotonic() + timeout
    while job.snapshot().status == "running":
        assert time.monotonic() < deadline, "job did not finish"
        time.sleep(0.01)
    return job.snapshot()


def fake_result(landscape_id=7, cost=0.042):
    now = datetime.now(UTC)
    landscape = Landscape(id=landscape_id, topic="RAG", created_at=now)
    run = Run(topic="RAG", status="completed", stage="synthesize", cost_usd=cost, started_at=now)
    return landscape, {}, {}, run


def test_a_successful_job_reports_progress_cost_and_the_saved_landscape(monkeypatch):
    def fake_run_pipeline(topic, *, store, on_progress):
        on_progress(StageEvent("expand", "started"))
        on_progress(StageEvent("expand", "done", "6 queries", 0.001))
        on_progress(StageEvent("retrieve", "started", "", 0.001))
        return fake_result()

    monkeypatch.setattr("landscape.jobs.run_pipeline", fake_run_pipeline)
    store = MagicMock()

    job = JobManager(store).start("RAG")
    snap = wait_until_finished(job)

    assert snap.status == "done"
    assert snap.landscape_id == 7
    assert snap.cost_usd == 0.042  # the final run cost replaces the last progress value
    assert snap.error is None
    assert snap.stages["expand"] == ("done", "6 queries")
    assert snap.stages["retrieve"] == ("running", "")
    assert snap.stages["synthesize"] == ("pending", "")
    assert list(snap.stages) == list(STAGES)


def test_a_failing_job_records_the_error_instead_of_raising_in_the_thread(monkeypatch):
    def boom(topic, *, store, on_progress):
        raise RuntimeError("OpenAI is down")

    monkeypatch.setattr("landscape.jobs.run_pipeline", boom)

    snap = wait_until_finished(JobManager(MagicMock()).start("RAG"))

    assert snap.status == "failed"
    assert snap.error == "RuntimeError: OpenAI is down"
    assert snap.landscape_id is None


def test_refresh_jobs_use_refresh_topic_with_the_store(monkeypatch):
    calls = []

    def fake_refresh(topic, store, *, on_progress):
        calls.append((topic, store))
        return fake_result()

    monkeypatch.setattr("landscape.jobs.refresh_topic", fake_refresh)
    store = MagicMock()

    job = JobManager(store).start("RAG", refresh=True)
    wait_until_finished(job)

    assert calls == [("RAG", store)]
    assert job.snapshot().refresh is True


def test_only_one_job_runs_at_a_time_and_a_finished_one_can_be_replaced(monkeypatch):
    release = threading.Event()

    def slow(topic, *, store, on_progress):
        release.wait(timeout=5)
        return fake_result()

    monkeypatch.setattr("landscape.jobs.run_pipeline", slow)
    manager = JobManager(MagicMock())

    first = manager.start("RAG")
    with pytest.raises(JobBusyError, match="RAG"):
        manager.start("LoRA")
    manager.dismiss()  # a running job can't be dismissed
    assert manager.job is first

    release.set()
    wait_until_finished(first)
    second = manager.start("LoRA")

    assert manager.job is second
    wait_until_finished(second)
    manager.dismiss()
    assert manager.job is None


def test_snapshot_elapsed_time_stops_when_the_job_finishes(monkeypatch):
    monkeypatch.setattr("landscape.jobs.run_pipeline", lambda topic, **kw: fake_result())

    job = JobManager(MagicMock()).start("RAG")
    first = wait_until_finished(job)
    time.sleep(0.05)

    assert job.snapshot().elapsed_s == first.elapsed_s
