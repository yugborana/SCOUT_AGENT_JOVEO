"""Async fetch agent and tool execution nodes with call cap and deterministic fallback."""

from __future__ import annotations

import logging
from typing import Any, Literal

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from scout.config import ASSESSMENT_TEMPERATURE, HTTP_TIMEOUT_SECONDS, MAX_TOOL_CALLS_PER_ATTEMPT
from scout.llm import get_reasoning_llm, wait_for_provider
from scout.prompts.fetch import FETCH_SYSTEM_PROMPT
from scout.schemas import JobPosting
from scout.state import ScoutState
from scout.tools.adzuna import AdzunaAuthError, AdzunaError, search_adzuna
from scout.tools.jobs_tool import USE_CACHE_CTX, search_jobs

logger = logging.getLogger(__name__)


async def _deterministic_fallback(state: ScoutState) -> dict[str, Any]:
    """Run the search plan directly if the LLM made no tool calls or failed."""
    plan = state.get("plan")
    if plan is None:
        return {}

    use_cache = state.get("use_cache", True)
    postings_map: dict[str, JobPosting] = {}
    total_matches = state.get("total_matches", 0)
    errors: list[str] = []

    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT_SECONDS) as client:
        for title in plan.title_variants[:2]:
            try:
                count, items = await search_adzuna(
                    title=title,
                    location=plan.location,
                    country=plan.country,
                    max_days_old=plan.max_days_old,
                    page=1,
                    use_cache=use_cache,
                    client=client,
                )
                total_matches = max(total_matches, count)
                for item in items:
                    if item.posting_id:
                        postings_map[item.posting_id] = item
            except AdzunaAuthError as exc:
                errors.append(str(exc))
                break
            except AdzunaError as exc:
                errors.append(str(exc))

    updates: dict[str, Any] = {
        "postings": postings_map,
        "total_matches": total_matches,
    }
    if errors:
        updates["errors"] = errors
    return updates


async def fetch_agent_node(
    state: ScoutState,
    *,
    llm: BaseChatModel | None = None,
) -> dict[str, Any]:
    """Ask the tool-bound LLM asynchronously to call search_jobs for the SearchPlan."""
    plan = state.get("plan")
    if plan is None:
        return {}

    prior_errors = state.get("errors") or []
    if any("Adzuna authentication failed" in e or "ADZUNA_APP_ID" in e for e in prior_errors):
        return {"messages": [AIMessage(content="Adzuna auth error; stopping fetch.")]}

    calls_used = state.get("tool_calls_count", 0)
    if calls_used >= MAX_TOOL_CALLS_PER_ATTEMPT:
        return {"messages": [AIMessage(content="Tool call cap reached; proceeding to dedupe.")]}

    existing_messages = state.get("messages") or []
    prompt_messages = [SystemMessage(content=FETCH_SYSTEM_PROMPT)]
    if not existing_messages:
        prompt_messages.append(
            HumanMessage(
                content=(
                    f"SearchPlan: {plan.model_dump_json()}\n"
                    f"Remaining tool-call budget: {MAX_TOOL_CALLS_PER_ATTEMPT - calls_used}."
                )
            )
        )
    else:
        prompt_messages.extend(existing_messages)

    try:
        if llm is None:
            await wait_for_provider("reasoning")
        model = llm if llm is not None else get_reasoning_llm(temperature=ASSESSMENT_TEMPERATURE)
        bound = model.bind_tools([search_jobs])
        response = await bound.ainvoke(prompt_messages)
    except Exception as exc:
        logger.warning("fetch_agent LLM failed (%s); running deterministic fallback.", exc)
        fallback = await _deterministic_fallback(state)
        fallback["errors"] = [*(fallback.get("errors") or []), f"fetch_agent: {exc}"]
        fallback["messages"] = [AIMessage(content="Fallback deterministic fetch completed.")]
        return fallback

    # If the model produced no tool calls on the first step of this fetch pass, fall back deterministically.
    if not getattr(response, "tool_calls", None) and calls_used == 0:
        logger.info("fetch_agent made no tool calls on step 0; running deterministic fallback.")
        fallback = await _deterministic_fallback(state)
        fallback["messages"] = [response]
        return fallback

    return {"messages": [response]}


async def run_tools_node(state: ScoutState) -> dict[str, Any]:
    """Asynchronously execute tool calls from the last AIMessage and store postings."""
    messages = state.get("messages") or []
    if not messages:
        return {}
    last = messages[-1]
    tool_calls = getattr(last, "tool_calls", None) or []
    if not tool_calls:
        return {}

    use_cache = state.get("use_cache", True)
    token = USE_CACHE_CTX.set(use_cache)
    calls_used = state.get("tool_calls_count", 0)
    new_messages: list[ToolMessage] = []
    postings_map: dict[str, JobPosting] = {}
    total_matches = state.get("total_matches", 0)
    errors: list[str] = []

    try:
        for tc in tool_calls:
            if calls_used >= MAX_TOOL_CALLS_PER_ATTEMPT:
                new_messages.append(
                    ToolMessage(
                        content="Tool call cap reached; skipping remaining calls.",
                        tool_call_id=tc["id"],
                    )
                )
                continue

            calls_used += 1
            try:
                tool_msg = await search_jobs.ainvoke(tc)
                new_messages.append(tool_msg)
                artifact = getattr(tool_msg, "artifact", None) or {}
                total_matches = max(total_matches, int(artifact.get("total_matches") or 0))
                for raw_p in artifact.get("postings", []):
                    posting = JobPosting.model_validate(raw_p)
                    if posting.posting_id:
                        postings_map[posting.posting_id] = posting
            except AdzunaAuthError as exc:
                errors.append(str(exc))
                new_messages.append(
                    ToolMessage(content=f"Auth error: {exc}", tool_call_id=tc["id"])
                )
                break
            except Exception as exc:
                logger.warning("Tool call failed: %s", exc)
                errors.append(f"search_jobs: {exc}")
                new_messages.append(
                    ToolMessage(content=f"Error: {exc}", tool_call_id=tc["id"])
                )
    finally:
        USE_CACHE_CTX.reset(token)

    updates: dict[str, Any] = {
        "messages": new_messages,
        "postings": postings_map,
        "total_matches": total_matches,
        "tool_calls_count": calls_used,
    }
    if errors:
        updates["errors"] = errors
    return updates


def route_after_fetch(state: ScoutState) -> Literal["run_tools", "dedupe_filter"]:
    """Continue to run_tools if the last message requested tools within budget."""
    messages = state.get("messages") or []
    calls_used = state.get("tool_calls_count", 0)
    if messages and calls_used < MAX_TOOL_CALLS_PER_ATTEMPT:
        last = messages[-1]
        if getattr(last, "tool_calls", None):
            return "run_tools"
    return "dedupe_filter"
