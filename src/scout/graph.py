"""LangGraph StateGraph definition and async runtime lifecycle."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from functools import partial
from pathlib import Path
from typing import Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore

from scout.config import MAX_BROADEN_ROUNDS, MAX_CLARIFY_ROUNDS, MIN_RELEVANT_POSTINGS
from scout.memory import (
    load_preferences_node,
    open_async_checkpointer,
    open_async_store,
    save_preferences_node,
)
from scout.nodes.analyse import analyse_batch_node, make_batches_send
from scout.nodes.assess import ask_user_node, assess_request_node, merge_answers_node
from scout.nodes.brief import route_after_validate, validate_brief_node, write_brief_node
from scout.nodes.broaden import broaden_search_node, write_insufficient_brief_node
from scout.nodes.dedupe import dedupe_filter_node
from scout.nodes.enrich import enrich_descriptions_node
from scout.nodes.fetch import fetch_agent_node, route_after_fetch, run_tools_node
from scout.nodes.intake import intake_node
from scout.nodes.merge import merge_analysis_node
from scout.nodes.metrics import compute_metrics_node
from scout.nodes.plan import approve_plan_node, plan_search_node
from scout.render import render_node
from scout.state import ScoutState


def route_after_intake(state: ScoutState) -> Literal["assess_request", "render"]:
    """Skip assessment and exit cleanly if the request is empty or unsupported."""
    req = state.get("request")
    if req is None or not req.is_supported:
        return "render"
    return "assess_request"


def route_after_assess(state: ScoutState) -> Literal["ask_user", "plan_search"]:
    """Pause for user clarification when questions exist and rounds remain."""
    questions = state.get("questions") or []
    clarify_round = state.get("clarify_round", 0)
    if questions and clarify_round < MAX_CLARIFY_ROUNDS:
        return "ask_user"
    return "plan_search"


def route_after_dedupe(
    state: ScoutState,
) -> Literal["broaden_search", "write_insufficient_brief", "enrich_descriptions"]:
    """Broaden search if too few postings (max 2); otherwise enrich snippets before batching."""
    postings = state.get("postings") or {}
    broaden_count = state.get("broaden_count", 0)
    if len(postings) < MIN_RELEVANT_POSTINGS and broaden_count < MAX_BROADEN_ROUNDS:
        return "broaden_search"
    if len(postings) == 0:
        return "write_insufficient_brief"
    return "enrich_descriptions"


def _allowed_msgpack_serde() -> JsonPlusSerializer:
    """Register scout.schemas Pydantic models with LangGraph's msgpack serializer."""
    return JsonPlusSerializer(
        allowed_msgpack_modules=[
            ("scout.schemas", "ParsedRequest"),
            ("scout.schemas", "SearchPlan"),
            ("scout.schemas", "JobPosting"),
            ("scout.schemas", "ClarificationQA"),
            ("scout.schemas", "BatchPostingResult"),
            ("scout.schemas", "MarketBrief"),
            ("scout.schemas", "Insight"),
            ("scout.schemas", "Recommendations"),
            ("scout.schemas", "SalaryBand"),
            ("scout.schemas", "HiringOutlook"),
            ("scout.schemas", "RunNotes"),
        ]
    )


def compile_graph(
    *,
    checkpointer: BaseCheckpointSaver,
    store: BaseStore | None = None,
    llm: BaseChatModel | None = None,
) -> CompiledStateGraph:
    """Construct and compile the Talent Market Scout StateGraph."""
    builder = StateGraph(ScoutState)

    builder.add_node("load_preferences", partial(load_preferences_node, store=store))
    builder.add_node("intake", partial(intake_node, llm=llm))
    builder.add_node("assess_request", partial(assess_request_node, llm=llm))
    builder.add_node("ask_user", ask_user_node)
    builder.add_node("merge_answers", partial(merge_answers_node, llm=llm))
    builder.add_node("plan_search", partial(plan_search_node, llm=llm))
    builder.add_node("approve_plan", approve_plan_node)
    builder.add_node("fetch_agent", partial(fetch_agent_node, llm=llm))
    builder.add_node("run_tools", run_tools_node)
    builder.add_node("dedupe_filter", dedupe_filter_node)
    builder.add_node("broaden_search", partial(broaden_search_node, llm=llm))
    builder.add_node("write_insufficient_brief", write_insufficient_brief_node)
    builder.add_node("enrich_descriptions", enrich_descriptions_node)
    builder.add_node("analyse_batch", partial(analyse_batch_node, llm=llm))
    builder.add_node("merge_analysis", merge_analysis_node)
    builder.add_node("compute_metrics", compute_metrics_node)
    builder.add_node("write_brief", partial(write_brief_node, llm=llm))
    builder.add_node("validate_brief", validate_brief_node)
    builder.add_node("render", render_node)
    builder.add_node("save_preferences", partial(save_preferences_node, store=store))

    builder.add_edge(START, "load_preferences")
    builder.add_edge("load_preferences", "intake")
    builder.add_conditional_edges(
        "intake",
        route_after_intake,
        {"assess_request": "assess_request", "render": "render"},
    )
    builder.add_conditional_edges(
        "assess_request",
        route_after_assess,
        {"ask_user": "ask_user", "plan_search": "plan_search"},
    )
    builder.add_edge("ask_user", "merge_answers")
    builder.add_edge("merge_answers", "assess_request")
    builder.add_edge("plan_search", "approve_plan")
    builder.add_edge("approve_plan", "fetch_agent")
    builder.add_conditional_edges(
        "fetch_agent",
        route_after_fetch,
        {"run_tools": "run_tools", "dedupe_filter": "dedupe_filter"},
    )
    builder.add_edge("run_tools", "fetch_agent")
    builder.add_conditional_edges(
        "dedupe_filter",
        route_after_dedupe,
        {
            "broaden_search": "broaden_search",
            "write_insufficient_brief": "write_insufficient_brief",
            "enrich_descriptions": "enrich_descriptions",
        },
    )
    builder.add_edge("broaden_search", "fetch_agent")
    builder.add_edge("write_insufficient_brief", "render")
    builder.add_conditional_edges(
        "enrich_descriptions",
        make_batches_send,
        ["analyse_batch"],
    )
    builder.add_edge("analyse_batch", "merge_analysis")
    builder.add_edge("merge_analysis", "compute_metrics")
    builder.add_edge("compute_metrics", "write_brief")
    builder.add_edge("write_brief", "validate_brief")
    builder.add_conditional_edges(
        "validate_brief",
        route_after_validate,
        {"write_brief": "write_brief", "render": "render"},
    )
    builder.add_edge("render", "save_preferences")
    builder.add_edge("save_preferences", END)

    return builder.compile(checkpointer=checkpointer, store=store)


@asynccontextmanager
async def open_async_graph(
    *,
    checkpointer: BaseCheckpointSaver | None = None,
    store: BaseStore | None = None,
    llm: BaseChatModel | None = None,
) -> AsyncIterator[CompiledStateGraph]:
    """Open durable AsyncSqliteSaver + AsyncSqliteStore and yield the compiled async graph."""
    serde = _allowed_msgpack_serde()
    async with AsyncExitStack() as stack:
        active_saver: BaseCheckpointSaver | None = checkpointer
        active_store: BaseStore | None = store
        if active_saver is None:
            try:
                active_saver = await stack.enter_async_context(
                    open_async_checkpointer(serde=serde)
                )
            except Exception:
                active_saver = MemorySaver(serde=serde)
        if active_store is None:
            try:
                active_store = await stack.enter_async_context(open_async_store())
            except Exception:
                active_store = None
        yield compile_graph(checkpointer=active_saver, store=active_store, llm=llm)


def export_mermaid(graph: CompiledStateGraph, output_path: Path | None = None) -> str:
    """Return the Mermaid diagram of the compiled graph, optionally saving it."""
    mermaid = graph.get_graph().draw_mermaid()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(mermaid, encoding="utf-8")
    return mermaid
