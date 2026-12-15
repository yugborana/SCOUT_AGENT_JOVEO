"""Search planning node."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from scout.config import (
    ASSESSMENT_TEMPERATURE,
    DEFAULT_MAX_DAYS_OLD,
    DEFAULT_TARGET_POSTINGS,
    MAX_TARGET_POSTINGS,
)
from scout.llm import ainvoke_structured
from scout.prompts.plan import PLAN_SYSTEM_PROMPT
from scout.schemas import SearchPlan
from scout.state import ScoutState

logger = logging.getLogger(__name__)


async def plan_search_node(
    state: ScoutState,
    *,
    llm: BaseChatModel | None = None,
) -> dict[str, Any]:
    """Draft a SearchPlan (title variants, location, country, date window)."""
    req = state.get("request")
    if req is None:
        return {}

    messages = [
        SystemMessage(content=PLAN_SYSTEM_PROMPT),
        HumanMessage(content=f"<request_data>\n{req.model_dump_json()}\n</request_data>"),
    ]
    try:
        plan = await ainvoke_structured(
            SearchPlan,
            messages,
            temperature=ASSESSMENT_TEMPERATURE,
            llm=llm,
        )
        if not plan.title_variants:
            plan = plan.model_copy(update={"title_variants": [req.role]})
        plan = plan.model_copy(
            update={
                "location": req.location,
                "country": req.country,
                "max_days_old": req.max_days_old or DEFAULT_MAX_DAYS_OLD,
                "target_count": min(
                    plan.target_count or DEFAULT_TARGET_POSTINGS,
                    MAX_TARGET_POSTINGS,
                ),
            }
        )
    except Exception as exc:
        logger.warning("plan_search LLM failed (%s); using deterministic plan.", exc)
        plan = SearchPlan(
            title_variants=[req.role],
            location=req.location,
            country=req.country,
            max_days_old=req.max_days_old or DEFAULT_MAX_DAYS_OLD,
            target_count=DEFAULT_TARGET_POSTINGS,
        )

    return {"plan": plan, "tool_calls_count": 0}


def approve_plan_node(state: ScoutState) -> dict[str, Any]:
    """Pause with interrupt() so the user can approve or edit SearchPlan."""
    plan = state.get("plan")
    if plan is None or state.get("auto_approve", False):
        return {}

    decision = interrupt({"type": "approve_plan", "plan": plan.model_dump()})
    if isinstance(decision, dict):
        edited_raw = decision.get("plan") if "plan" in decision else decision
        if isinstance(edited_raw, dict) and any(
            k in edited_raw for k in ("title_variants", "location", "max_days_old", "target_count")
        ):
            merged = {**plan.model_dump(), **edited_raw}
            if not merged.get("title_variants"):
                merged["title_variants"] = plan.title_variants
            try:
                validated = SearchPlan.model_validate(merged)
                return {"plan": validated}
            except Exception as exc:
                return {"errors": [f"approve_plan invalid edit ({exc}); kept original plan."]}
    return {}
