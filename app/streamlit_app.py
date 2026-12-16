"""Minimal Streamlit UI for the Talent Market Scout Agent."""

from __future__ import annotations

import asyncio
import os
import sys
import uuid
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langgraph.types import Command

# Ensure src/ is importable when launched via `streamlit run app/streamlit_app.py`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from scout.config import MAX_CONCURRENCY
from scout.graph import open_async_graph
from scout.memory import aget_user_preferences, open_async_store

MAX_RUNS_PER_SESSION = 5


def _sync_streamlit_secrets() -> None:
    """Copy Streamlit Cloud st.secrets into os.environ when .env is absent."""
    try:
        for key in (
            "ADZUNA_APP_ID",
            "ADZUNA_APP_KEY",
            "GROQ_API_KEY",
            "GOOGLE_API_KEY",
            "EXA_API_KEY",
            "ENABLE_EXA",
        ):
            if not os.getenv(key) and key in st.secrets:
                os.environ[key] = str(st.secrets[key])
    except Exception:
        pass


def _load_prefs(user_id: str) -> dict:
    """Load saved preferences from AsyncSqliteStore for sidebar display."""
    async def _inner() -> dict:
        try:
            async with open_async_store() as store:
                return await aget_user_preferences(store, user_id)
        except Exception:
            return {}

    return asyncio.run(_inner())


def _restore_thread_state(thread_id: str) -> dict | None:
    """Restore a paused or completed run from AsyncSqliteSaver after a refresh/restart."""
    async def _inner() -> dict | None:
        try:
            async with open_async_graph() as graph:
                snapshot = await graph.aget_state({"configurable": {"thread_id": thread_id}})
        except Exception:
            return None
        if not snapshot or not snapshot.values:
            return None
        restored = dict(snapshot.values)
        pending_interrupts = []
        for task in getattr(snapshot, "tasks", ()) or ():
            for intr in getattr(task, "interrupts", ()) or ():
                pending_interrupts.append(intr)
        if pending_interrupts:
            restored["__interrupt__"] = pending_interrupts
        return restored

    return asyncio.run(_inner())


def _run_step(payload: dict | Command, thread_id: str) -> dict | None:
    """Stream graph execution end-to-end on a single async loop with live node progress."""
    config = {
        "configurable": {"thread_id": thread_id},
        "max_concurrency": MAX_CONCURRENCY,
    }

    async def _inner() -> dict:
        latest_values: dict = {}
        async with open_async_graph() as graph:
            async for mode, chunk in graph.astream(
                payload, config=config, stream_mode=["updates", "values"]
            ):
                if mode == "updates" and isinstance(chunk, dict):
                    for node_name in chunk:
                        if node_name == "__interrupt__":
                            st.write("Paused — waiting for your input")
                        else:
                            st.write(f"Completed `{node_name}`")
                elif mode == "values" and isinstance(chunk, dict):
                    latest_values = chunk
        return latest_values

    with st.status("Running Talent Market Scout...", expanded=True) as status:
        try:
            latest_values = asyncio.run(_inner())
        except Exception as exc:
            status.update(label="Run failed", state="error")
            st.error(f"Agent execution failed: {exc}")
            return None

        if latest_values.get("__interrupt__"):
            status.update(label="Paused for your input", state="running")
        else:
            status.update(label="Market brief ready", state="complete")
    return latest_values


def main() -> None:
    load_dotenv()
    _sync_streamlit_secrets()
    st.set_page_config(page_title="Talent Market Scout", layout="wide")
    st.title("Talent Market Scout Agent")
    st.caption("Evidence-backed hiring market briefs powered by LangGraph, Adzuna, Groq, and Gemini.")

    if "runs_count" not in st.session_state:
        st.session_state.runs_count = 0
    query_thread = st.query_params.get("thread_id")
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(query_thread) if query_thread else str(uuid.uuid4())
    if "last_result" not in st.session_state:
        st.session_state.last_result = (
            _restore_thread_state(st.session_state.thread_id) if query_thread else None
        )

    with st.sidebar:
        st.subheader("Session Controls")
        st.write(f"Runs used: {st.session_state.runs_count} / {MAX_RUNS_PER_SESSION}")
        auto_approve = st.checkbox("Auto-approve search plan", value=False)
        use_cache = st.checkbox("Use on-disk API cache", value=True)
        user_id = st.text_input("User ID (for preferences)", value="default").strip() or "default"
        st.caption("Saved SQLite preferences:")
        prefs_placeholder = st.empty()

    with st.form("request_form"):
        col1, col2 = st.columns(2)
        role = col1.text_input("Role", placeholder="e.g. Data Analyst or Engineer")
        location = col2.text_input("Location", placeholder="e.g. Bangalore or Texas")
        col3, col4, col5 = st.columns(3)
        seniority = col3.text_input("Seniority (optional)", placeholder="e.g. Senior")
        work_mode = col4.selectbox("Work mode (optional)", ["", "remote", "hybrid", "onsite"])
        currency = col5.text_input("Currency (optional)", placeholder="e.g. INR, USD")
        submitted = st.form_submit_button("Run Market Scout")

    if submitted:
        if not role.strip() and not location.strip():
            st.warning("Please enter at least a role and location.")
        elif st.session_state.runs_count >= MAX_RUNS_PER_SESSION:
            st.error("Per-session run limit reached to protect API quotas.")
        else:
            parts = [p.strip() for p in (seniority, role, work_mode, location, currency) if p.strip()]
            raw_request = ", ".join(parts)
            st.session_state.thread_id = str(uuid.uuid4())
            st.query_params["thread_id"] = st.session_state.thread_id
            st.session_state.runs_count += 1
            st.session_state.last_result = _run_step(
                {
                    "raw_request": raw_request,
                    "auto_approve": auto_approve,
                    "use_cache": use_cache,
                    "user_id": user_id,
                },
                st.session_state.thread_id,
            )

    prefs_placeholder.json(_load_prefs(user_id) or {"status": "none saved yet"})

    result = st.session_state.last_result
    if not result:
        return

    interrupts = result.get("__interrupt__")
    if interrupts:
        payload = interrupts[0].value if hasattr(interrupts[0], "value") else interrupts[0]
        if isinstance(payload, dict) and payload.get("type") == "approve_plan":
            plan = payload.get("plan", {})
            st.subheader("Approve or Edit Search Plan")
            with st.form(f"approve_plan_form_{st.session_state.thread_id}"):
                titles_str = st.text_input(
                    "Title variants (comma-separated)",
                    value=", ".join(plan.get("title_variants", [])),
                )
                loc_str = st.text_input("Location", value=plan.get("location", ""))
                days_val = st.number_input(
                    "Max days old", min_value=1, max_value=90, value=int(plan.get("max_days_old", 30))
                )
                approve_btn = st.form_submit_button("Approve & Fetch Postings")
            if approve_btn:
                parsed_titles = [t.strip() for t in titles_str.split(",") if t.strip()]
                edits = {
                    "title_variants": parsed_titles or plan.get("title_variants", []),
                    "location": loc_str.strip(),
                    "max_days_old": int(days_val),
                }
                st.session_state.last_result = _run_step(
                    Command(resume={"approved": True, "plan": edits}),
                    st.session_state.thread_id,
                )
                st.rerun()
        elif isinstance(payload, dict) and payload.get("questions"):
            questions = payload["questions"]
            clar_round = len(result.get("clarifications") or [])
            st.subheader("Clarifying Questions")
            with st.form(f"clarify_form_{st.session_state.thread_id}_{clar_round}"):
                answers = {}
                for idx, q in enumerate(questions):
                    answers[q] = st.text_input(
                        q,
                        key=f"q_{st.session_state.thread_id}_{clar_round}_{idx}",
                    )
                resume_btn = st.form_submit_button("Submit Answers")
            if resume_btn:
                st.session_state.last_result = _run_step(
                    Command(resume=answers),
                    st.session_state.thread_id,
                )
                st.rerun()
        return

    brief = result.get("brief")
    brief_md = result.get("brief_markdown", "")
    if brief_md:
        st.markdown(brief_md)
    if brief is not None:
        dl1, dl2 = st.columns(2)
        dl1.download_button(
            "Download brief.json",
            data=brief.model_dump_json(indent=2),
            file_name="brief.json",
            mime="application/json",
        )
        dl2.download_button(
            "Download brief.md",
            data=brief_md,
            file_name="brief.md",
            mime="text/markdown",
        )
        with st.expander("View structured JSON (brief.json)"):
            st.json(brief.model_dump())


if __name__ == "__main__":
    main()
