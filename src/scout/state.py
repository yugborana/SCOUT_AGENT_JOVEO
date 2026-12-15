"""Typed LangGraph state schema and custom reducers.

Every node receives ScoutState and returns a partial dict update;
state is never mutated in place.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from scout.schemas import (
    BatchPostingResult,
    ClarificationQA,
    JobPosting,
    MarketBrief,
    ParsedRequest,
    SearchPlan,
)


def merge_postings(
    existing: dict[str, JobPosting] | None,
    updates: dict[str, Any] | None,
) -> dict[str, JobPosting]:
    """Merge job postings keyed by posting_id without mutating inputs.

    If updates contains '__replace__': True (used by dedupe_filter),
    the filtered dict replaces existing postings.
    """
    if updates and updates.get("__replace__"):
        return {k: v for k, v in updates.items() if k != "__replace__"}
    merged: dict[str, JobPosting] = dict(existing or {})
    if updates:
        merged.update(updates)
    return merged


class ScoutState(TypedDict, total=False):
    """Shared state passed across all nodes in the Talent Market Scout graph."""

    raw_request: str
    user_id: str
    request: ParsedRequest | None
    preferences: dict[str, Any]
    ambiguities: list[str]
    questions: list[str]
    clarifications: Annotated[list[ClarificationQA], operator.add]
    clarify_round: int
    plan: SearchPlan | None
    auto_approve: bool
    use_cache: bool
    messages: Annotated[list[AnyMessage], add_messages]
    tool_calls_count: int
    postings: Annotated[dict[str, JobPosting], merge_postings]
    total_matches: int
    duplicates_removed: int
    irrelevant_removed: int
    broaden_count: int
    broaden_log: Annotated[list[str], operator.add]
    batch_results: Annotated[list[BatchPostingResult], operator.add]
    metrics: dict[str, Any]
    brief: MarketBrief | None
    brief_markdown: str
    brief_attempts: int
    assumptions: Annotated[list[str], operator.add]
    errors: Annotated[list[str], operator.add]
