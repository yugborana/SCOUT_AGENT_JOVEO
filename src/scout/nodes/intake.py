"""Intake node: parse raw hiring request into a normalized ParsedRequest."""

from __future__ import annotations

import logging
import re
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from scout.config import ASSESSMENT_TEMPERATURE
from scout.llm import ainvoke_structured
from scout.prompts.intake import INTAKE_SYSTEM_PROMPT
from scout.schemas import ParsedRequest
from scout.state import ScoutState

logger = logging.getLogger(__name__)

_LOCATION_ALIASES: dict[str, str] = {
    "bangalore": "Bengaluru",
    "bombay": "Mumbai",
    "madras": "Chennai",
    "calcutta": "Kolkata",
    "nyc": "New York",
}


def _normalize_location(location: str) -> str:
    """Apply deterministic city-name normalization."""
    cleaned = location.strip()
    return _LOCATION_ALIASES.get(cleaned.lower(), cleaned)


def extract_days_window(text: str) -> int | None:
    """Extract the latest explicit 'last/past N days/weeks' timeframe from text."""
    tokens = re.findall(
        r"\b(?:last|past|within)?\s*(\d{1,2})\s*(days?|weeks?)\b",
        text,
        re.IGNORECASE,
    )
    if not tokens:
        return None
    raw_num, unit = tokens[-1]
    days = int(raw_num) * (7 if unit.lower().startswith("week") else 1)
    return max(1, min(days, 90))


async def intake_node(
    state: ScoutState,
    *,
    llm: BaseChatModel | None = None,
) -> dict[str, Any]:
    """Parse raw_request into a structured ParsedRequest."""
    raw = (state.get("raw_request") or "").strip()
    if not raw:
        return {
            "request": ParsedRequest(
                is_supported=False,
                unsupported_reason="Empty hiring request. Please provide a role and location.",
            ),
            "clarify_round": 0,
            "broaden_count": 0,
            "brief_attempts": 0,
        }

    messages = [
        SystemMessage(content=INTAKE_SYSTEM_PROMPT),
        HumanMessage(content=f"<user_input>\n{raw}\n</user_input>"),
    ]
    try:
        parsed = await ainvoke_structured(
            ParsedRequest,
            messages,
            temperature=ASSESSMENT_TEMPERATURE,
            llm=llm,
        )
        if parsed.location:
            parsed = parsed.model_copy(update={"location": _normalize_location(parsed.location)})
        explicit_days = extract_days_window(raw)
        if explicit_days is not None:
            parsed = parsed.model_copy(update={"max_days_old": explicit_days})
    except Exception as exc:
        logger.exception("Intake parsing failed")
        return {
            "request": ParsedRequest(
                is_supported=False,
                unsupported_reason=f"Could not parse hiring request: {exc}",
            ),
            "errors": [f"intake: {exc}"],
            "clarify_round": 0,
            "broaden_count": 0,
            "brief_attempts": 0,
        }

    updates: dict[str, Any] = {
        "request": parsed,
        "clarify_round": 0,
        "broaden_count": 0,
        "brief_attempts": 0,
    }
    prefs = state.get("preferences") or {}
    assumptions: list[str] = []
    if parsed.is_supported:
        if parsed.currency is None and prefs.get("currency"):
            parsed = parsed.model_copy(update={"currency": prefs["currency"]})
            assumptions.append(f"Applied remembered currency preference: {prefs['currency']}.")
        if parsed.work_mode is None and prefs.get("work_mode"):
            parsed = parsed.model_copy(update={"work_mode": prefs["work_mode"]})
            assumptions.append(f"Applied remembered work_mode preference: {prefs['work_mode']}.")
        updates["request"] = parsed
    if assumptions:
        updates["assumptions"] = assumptions
    return updates
