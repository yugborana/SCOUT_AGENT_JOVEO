"""Clarification nodes: assess_request, ask_user (interrupt), and merge_answers."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from scout.config import ASSESSMENT_TEMPERATURE, MAX_CLARIFY_ROUNDS
from scout.llm import ainvoke_structured
from scout.nodes.intake import extract_days_window
from scout.prompts.assess import ASSESS_SYSTEM_PROMPT
from scout.prompts.intake import INTAKE_SYSTEM_PROMPT
from scout.schemas import Assessment, ClarificationQA, ParsedRequest
from scout.state import ScoutState

logger = logging.getLogger(__name__)

_VAGUE_ANSWERS = {"any", "anything", "not sure", "unsure", "whatever", "no preference", "n/a", "na"}


async def assess_request_node(
    state: ScoutState,
    *,
    llm: BaseChatModel | None = None,
) -> dict[str, Any]:
    """Evaluate whether the parsed request is clear enough to search."""
    req = state.get("request")
    if req is None or not req.is_supported:
        return {"ambiguities": [], "questions": []}

    clarifications = state.get("clarifications") or []
    clarify_round = state.get("clarify_round", 0)

    if clarify_round >= MAX_CLARIFY_ROUNDS:
        return {
            "ambiguities": [],
            "questions": [],
            "assumptions": [
                f"Proceeding after {clarify_round} clarification round(s) with role='{req.role}', location='{req.location}'."
            ],
        }

    qa_text = "\n".join(f"- Q: {qa.question}\n  A: {qa.answer}" for qa in clarifications)
    payload = (
        f"<request_data>\n"
        f"ParsedRequest: {req.model_dump_json()}\n"
        f"Prior clarifications:\n{qa_text or 'None'}\n"
        f"</request_data>"
    )
    messages = [
        SystemMessage(content=ASSESS_SYSTEM_PROMPT),
        HumanMessage(content=payload),
    ]
    try:
        assessment = await ainvoke_structured(
            Assessment,
            messages,
            temperature=ASSESSMENT_TEMPERATURE,
            llm=llm,
        )
    except Exception as exc:
        logger.exception("Assessment failed; proceeding without clarification")
        return {
            "ambiguities": [],
            "questions": [],
            "errors": [f"assess_request: {exc}"],
        }

    if assessment.is_clear:
        return {"ambiguities": [], "questions": []}

    return {
        "ambiguities": assessment.ambiguities,
        "questions": assessment.questions[:3],
    }


def ask_user_node(state: ScoutState) -> dict[str, Any]:
    """Pause the graph with interrupt() to collect user answers.

    No LLM call happens here because LangGraph re-executes this node from
    its start when resumed via Command(resume=...).
    """
    questions = state.get("questions") or []
    resume_value = interrupt({"questions": questions})

    qa_pairs: list[ClarificationQA] = []
    if isinstance(resume_value, dict):
        for q in questions:
            ans = str(resume_value.get(q, "")).strip()
            qa_pairs.append(ClarificationQA(question=q, answer=ans))
    elif isinstance(resume_value, list):
        for idx, q in enumerate(questions):
            ans = str(resume_value[idx]).strip() if idx < len(resume_value) else ""
            qa_pairs.append(ClarificationQA(question=q, answer=ans))
    else:
        ans = str(resume_value).strip()
        for q in questions:
            qa_pairs.append(ClarificationQA(question=q, answer=ans))

    return {
        "clarifications": qa_pairs,
        "clarify_round": state.get("clarify_round", 0) + 1,
    }


async def merge_answers_node(
    state: ScoutState,
    *,
    llm: BaseChatModel | None = None,
) -> dict[str, Any]:
    """Fold user clarification answers back into ParsedRequest."""
    req = state.get("request")
    clarifications = state.get("clarifications") or []
    if req is None or not clarifications:
        return {}

    raw = state.get("raw_request") or ""
    qa_lines = "\n".join(f"Q: {qa.question}\nA: {qa.answer}" for qa in clarifications)
    vague_detected = any(qa.answer.lower().strip() in _VAGUE_ANSWERS for qa in clarifications)

    messages = [
        SystemMessage(content=INTAKE_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"<user_input>\n"
                f"Original request: {raw}\n"
                f"Current parsed request: {req.model_dump_json()}\n"
                f"Clarifications:\n{qa_lines}\n"
                f"Update the ParsedRequest incorporating these clarifications. "
                f"If an answer is vague (e.g. 'any'), keep a sensible default.\n"
                f"</user_input>"
            )
        ),
    ]
    updates: dict[str, Any] = {}
    try:
        updated = await ainvoke_structured(
            ParsedRequest,
            messages,
            temperature=ASSESSMENT_TEMPERATURE,
            llm=llm,
        )
        explicit_days = extract_days_window(f"{raw}\n{qa_lines}")
        if explicit_days is not None:
            updated = updated.model_copy(update={"max_days_old": explicit_days})
        if updated.currency is None and req.currency is not None:
            updated = updated.model_copy(update={"currency": req.currency})
        if updated.work_mode is None and req.work_mode is not None:
            updated = updated.model_copy(update={"work_mode": req.work_mode})
        updates["request"] = updated
    except Exception as exc:
        logger.exception("merge_answers failed; keeping prior ParsedRequest")
        updates["errors"] = [f"merge_answers: {exc}"]

    if vague_detected:
        updates["assumptions"] = [
            "User gave a non-specific clarification answer; kept broad default scope."
        ]
    return updates
