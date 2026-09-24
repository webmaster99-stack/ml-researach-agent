"""Streamlit UI (spec §8).

    uv run streamlit run app/streamlit_app.py

Sidebar: total spend, a "New topic" form, and every saved landscape (topic,
date, version). Main area: a live run view while a pipeline run is in
progress, otherwise the selected landscape. Runs happen in a background
thread (`landscape.jobs`), so the UI stays responsive.
"""

from datetime import UTC, datetime

import streamlit as st

from landscape.config import settings
from landscape.db import SavedLandscape, Store, get_store
from landscape.export import reading_path_by_track, render_markdown, slugify
from landscape.jobs import JobBusyError, JobManager, JobSnapshot
from landscape.models import Extraction, Paper, Run
from landscape.pipeline.rank import recent_cutoff_year
from landscape.pipeline.run import STAGES

ROLE_LABELS = {
    "foundational": ("foundational", "violet"),
    "core_method": ("core method", "blue"),
    "survey": ("survey", "orange"),
    "benchmark_eval": ("benchmark / eval", "gray"),
    "recent_advance": ("recent advance", "green"),
}
STAGE_ICONS = {
    "pending": ":material/radio_button_unchecked:",
    "running": ":material/progress_activity:",
    "done": ":material/check_circle:",
    "skipped": ":material/skip_next:",
}

st.set_page_config(page_title="Research Landscape", layout="centered")


@st.cache_resource
def get_jobs() -> JobManager:
    """One job manager for the life of the server process (see `landscape.jobs`)."""
    return JobManager(get_store())


# --- run view ---------------------------------------------------------------


def _fmt_elapsed(seconds: float) -> str:
    return f"{int(seconds // 60)}m {int(seconds % 60):02d}s"


def draw_job(snap: JobSnapshot) -> None:
    verb = "Refreshing" if snap.refresh else "Building"
    st.subheader(f"{verb} landscape: {snap.topic}")
    cost_col, time_col = st.columns(2)
    cost_col.metric(
        "Cost so far",
        f"${snap.cost_usd:.4f}",
        help=f"Each run is capped at ${settings.max_cost_per_run_usd:.2f}.",
    )
    time_col.metric("Elapsed", _fmt_elapsed(snap.elapsed_s))

    for stage in STAGES:
        state, detail = snap.stages[stage]
        line = f"{STAGE_ICONS[state]} **{stage}**"
        st.markdown(f"{line} — {detail}" if detail else line)

    if snap.status == "failed":
        st.error(f"The run failed: {snap.error}")


@st.fragment(run_every=1)
def live_job(jobs: JobManager) -> None:
    """Redraws the run view every second, on its own, without rerunning the app."""
    if jobs.job is not None:
        draw_job(jobs.job.snapshot())


@st.fragment(run_every=2)
def sidebar_status(jobs: JobManager) -> None:
    """Compact run status in the sidebar; reruns the whole app when the run ends
    so the result (or the error) shows up without the user touching anything."""
    job = jobs.job
    snap = job.snapshot() if job is not None else None
    if snap is None or snap.status != "running":
        st.rerun()
        return
    st.caption(f"Running: **{snap.topic}** · ${snap.cost_usd:.4f} · {_fmt_elapsed(snap.elapsed_s)}")


# --- landscape view ---------------------------------------------------------


def _fmt_role_badges(paper: Paper, role: str | None) -> str:
    badges = []
    if role in ROLE_LABELS:
        label, color = ROLE_LABELS[role]
        badges.append(f":{color}-badge[{label}]")
    if paper.year is not None and paper.year >= recent_cutoff_year() and role != "recent_advance":
        badges.append(":green-badge[recent]")
    return " ".join(badges)


def paper_card(paper: Paper, extraction: Extraction, role: str | None) -> None:
    with st.container(border=True):
        st.markdown(f"**[{paper.title}]({paper.url})**")
        facts = [str(paper.year) if paper.year is not None else "year n/a"]
        if paper.citation_count is not None:
            facts.append(f"{paper.citation_count:,} citations")
        st.markdown(f"{_fmt_role_badges(paper, role)} {' · '.join(facts)}")
        st.markdown(f"**Problem:** {extraction.problem}")
        st.markdown(f"**Method:** {extraction.method}")
        st.markdown(f"**Results:** {extraction.results}")
        st.markdown(f"**Contribution:** {extraction.contribution}")


def _start(jobs: JobManager, topic: str, refresh: bool) -> None:
    try:
        jobs.start(topic, refresh=refresh)
    except JobBusyError as exc:
        st.error(str(exc))
        return
    st.session_state.show_progress = True
    st.rerun()


def render_landscape(saved: SavedLandscape, jobs: JobManager) -> None:
    landscape, papers, extractions = saved.landscape, saved.papers, saved.extractions
    roles = {rp.paper_id: rp.role for rp in landscape.ranked}
    busy = jobs.job is not None and jobs.job.snapshot().status == "running"

    st.title(landscape.topic)
    facts = [
        f"Version {landscape.version}",
        f"{landscape.created_at:%Y-%m-%d %H:%M} UTC",
        f"{len(papers)} papers",
        f"{len(landscape.edges)} citation links",
    ]
    if saved.run is not None:
        facts.append(f"${saved.run.cost_usd:.4f} to build")
    st.caption(" · ".join(facts))

    refresh_col, export_col = st.columns(2)
    if refresh_col.button(
        "Refresh topic",
        disabled=busy,
        use_container_width=True,
        help="Re-run retrieval; only new papers are rated and extracted. "
        "Saved as a new version; earlier versions are kept.",
    ):
        _start(jobs, landscape.topic, refresh=True)
    run = saved.run or Run(
        topic=landscape.topic, status="completed", stage="synthesize", started_at=datetime.now(UTC)
    )
    export_col.download_button(
        "Export as Markdown",
        data=render_markdown(landscape.topic, landscape, papers, extractions, run),
        file_name=f"{slugify(landscape.topic)}-v{landscape.version}.md",
        mime="text/markdown",
        use_container_width=True,
    )

    if landscape.overview:
        st.markdown(landscape.overview)

    st.header("Reading path")
    if not landscape.reading_path:
        st.caption("No reading path was generated.")
    for track, steps in reading_path_by_track(landscape).items():
        st.subheader(track)
        for step in steps:
            paper = papers[step.paper_id]
            year = f" ({paper.year})" if paper.year is not None else ""
            with st.expander(f"{step.order}. {paper.title}{year}"):
                st.markdown(f"**Why now:** {step.why_now}")
                if step.prerequisite_paper_ids:
                    names = ", ".join(papers[pid].title for pid in step.prerequisite_paper_ids)
                    st.markdown(f"**Read first:** {names}")
                paper_card(paper, extractions[step.paper_id], roles.get(step.paper_id))

    st.header("Themes")
    for theme in landscape.themes:
        with st.expander(f"{theme.name} ({len(theme.paper_ids)} papers)"):
            st.markdown(theme.description)
            for paper_id in theme.paper_ids:
                paper_card(papers[paper_id], extractions[paper_id], roles.get(paper_id))


# --- page -------------------------------------------------------------------


def render_sidebar(store: Store, jobs: JobManager, selected_id: int | None) -> None:
    with st.sidebar:
        st.title("Research Landscape")
        st.metric(
            "Total spend",
            f"${store.total_spend():.4f}",
            help=f"Of the ${settings.total_budget_usd:.2f} OpenAI budget.",
        )
        if warning := store.spend_warning():
            st.warning(warning)

        job = jobs.job
        running = job is not None and job.snapshot().status == "running"
        with st.form("new_topic", clear_on_submit=True):
            topic = st.text_input("New topic", placeholder="e.g. retrieval-augmented generation")
            submitted = st.form_submit_button("Build landscape", disabled=running)
            st.caption("A new topic usually costs $0.05-0.10 and takes several minutes.")
        if submitted and topic.strip():
            _start(jobs, topic.strip(), refresh=False)

        if running:
            sidebar_status(jobs)
        if job is not None and not st.session_state.get("show_progress", True):
            if st.button("Show run" if running else "Show failed run"):
                st.session_state.show_progress = True
                st.rerun()

        st.subheader("Saved landscapes")
        summaries = store.list_landscapes()
        if not summaries:
            st.caption("Nothing saved yet.")
        for summary in summaries:
            label = f"{summary.topic} · v{summary.version} · {summary.created_at:%b %d, %Y}"
            is_selected = summary.id == selected_id and not (
                running and st.session_state.get("show_progress", True)
            )
            if st.button(
                label,
                key=f"landscape-{summary.id}",
                type="primary" if is_selected else "secondary",
                use_container_width=True,
            ):
                st.session_state.selected_id = summary.id
                st.session_state.show_progress = False
                st.rerun()


def main() -> None:
    store, jobs = get_store(), get_jobs()

    # A finished run: jump to its landscape and forget the job. A failed run
    # stays (dismissable) so its error can be read.
    job = jobs.job
    if job is not None and job.snapshot().status == "done":
        finished = job.snapshot()
        st.session_state.selected_id = finished.landscape_id
        st.session_state.show_progress = False
        st.toast(f"Landscape ready: {finished.topic}")
        jobs.dismiss()
        job = None

    summaries = store.list_landscapes()
    selected_id = st.session_state.get("selected_id")
    if selected_id is None and summaries:
        selected_id = st.session_state.selected_id = summaries[0].id

    render_sidebar(store, jobs, selected_id)

    if job is not None and st.session_state.get("show_progress", True):
        snap = job.snapshot()
        if snap.status == "running":
            live_job(jobs)
        else:
            draw_job(snap)
            if st.button("Dismiss"):
                jobs.dismiss()
                st.rerun()
        return

    saved = store.load_landscape(selected_id) if selected_id is not None else None
    if saved is None:
        st.title("Research Landscape")
        st.markdown(
            "Enter an ML topic in the sidebar to build a research landscape: its themes, "
            "an ordered reading path, and a card for every paper."
        )
        return
    render_landscape(saved, jobs)


main()
