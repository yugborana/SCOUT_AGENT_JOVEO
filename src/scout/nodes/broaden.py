"""Bounded search broadening and zero-postings fallback brief."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from scout.config import ASSESSMENT_TEMPERATURE, BROADEN_MAX_DAYS_OLD
from scout.llm import ainvoke_structured
from scout.schemas import (
    HiringOutlook,
    JobPosting,
    MarketBrief,
    Recommendations,
    RunNotes,
    SearchPlan,
)
from scout.state import ScoutState
from scout.tools.exa_search import is_exa_enabled, search_exa_ats

logger = logging.getLogger(__name__)

# Minimal city -> broader state/region fallback when LLM is unavailable.
_CITY_TO_REGION: dict[str, str] = {
    "shimla": "Himachal Pradesh",
    "bengaluru": "Karnataka",
    "bangalore": "Karnataka",
    "mumbai": "Maharashtra",
    "pune": "Maharashtra",
    "austin": "Texas",
    "dallas": "Texas",
    "houston": "Texas",
}


class _SynonymExpansion(BaseModel):
    """Additional role-family title synonyms for Broaden 1."""

    synonyms: list[str] = Field(default_factory=list, max_length=2)


async def _expand_title_synonyms(
    role: str,
    existing_variants: list[str],
    llm: BaseChatModel | None = None,
) -> list[str]:
    """Generate 1–2 closely related title synonyms within the same role family."""
    prompt = [
        HumanMessage(
            content=(
                f"Give 1 or 2 closely related job title synonyms for '{role}' "
                f"in the same role family, excluding {existing_variants}. "
                f"Never change the role family."
            )
        )
    ]
    try:
        res = await ainvoke_structured(
            _SynonymExpansion,
            prompt,
            temperature=ASSESSMENT_TEMPERATURE,
            llm=llm,
        )
        merged = list(dict.fromkeys([*existing_variants, *res.synonyms]))
        return merged[:4]
    except Exception as exc:
        logger.warning("Synonym expansion failed (%s); keeping existing variants.", exc)
        return existing_variants


async def broaden_search_node(
    state: ScoutState,
    *,
    llm: BaseChatModel | None = None,
) -> dict[str, Any]:
    """Relax search constraints up to MAX_BROADEN_ROUNDS times without changing country/role."""
    plan = state.get("plan")
    req = state.get("request")
    if plan is None or req is None:
        return {}

    broaden_count = state.get("broaden_count", 0)
    next_round = broaden_count + 1

    if broaden_count == 0:
        # Broaden 1: widen date window 30 -> 60 days and add title synonyms.
        new_variants = await _expand_title_synonyms(req.role, plan.title_variants, llm=llm)
        new_plan = plan.model_copy(
            update={
                "max_days_old": max(plan.max_days_old, BROADEN_MAX_DAYS_OLD),
                "title_variants": new_variants,
            }
        )
        step_desc = (
            f"Broaden 1: widened date window to {new_plan.max_days_old} days "
            f"and expanded title variants to {new_plan.title_variants}."
        )
    else:
        # Broaden 2: drop seniority constraint and widen location (city -> region/country).
        cur_loc = plan.location.strip()
        wider_loc = _CITY_TO_REGION.get(cur_loc.lower(), "")
        if not wider_loc:
            # If already a state/region or unknown city, search country-wide (empty 'where').
            wider_loc = ""
        new_plan = plan.model_copy(update={"location": wider_loc})
        loc_label = wider_loc if wider_loc else f"all of {plan.country.upper()}"
        exa_postings: dict[str, JobPosting] = {}
        exa_note = ""
        if is_exa_enabled():
            exa_results = await asyncio.to_thread(
                search_exa_ats,
                role=req.role,
                location=wider_loc or cur_loc,
                max_days_old=new_plan.max_days_old,
            )
            for ep in exa_results:
                exa_postings[ep.posting_id] = ep
            exa_note = f" Added {len(exa_postings)} Exa ATS posting(s)."
        step_desc = (
            f"Broaden 2: dropped seniority filter and widened location "
            f"from '{cur_loc}' to '{loc_label}' (country unchanged: {plan.country}).{exa_note}"
        )

    updates: dict[str, Any] = {
        "plan": new_plan,
        "broaden_count": next_round,
        "broaden_log": [step_desc],
        "tool_calls_count": 0,
        "messages": [
            HumanMessage(
                content=(
                    f"{step_desc}\n"
                    f"Updated SearchPlan: {new_plan.model_dump_json()}\n"
                    f"Call search_jobs for the updated plan."
                )
            )
        ],
    }
    if broaden_count > 0 and exa_postings:
        updates["postings"] = exa_postings
    return updates


def write_insufficient_brief_node(state: ScoutState) -> dict[str, Any]:
    """Produce an honest MarketBrief when 0 relevant postings remain after broadening."""
    req = state.get("request")
    role = req.role if req else "Unknown role"
    location = req.location if req else "Unknown location"
    country = req.country.upper() if req and req.country else "N/A"
    broaden_log = state.get("broaden_log") or []
    clarifications = state.get("clarifications") or []
    assumptions = state.get("assumptions") or []
    errors = state.get("errors") or []
    dups = state.get("duplicates_removed", 0)
    irrel = state.get("irrelevant_removed", 0)

    summary = (
        f"No relevant job postings were found for '{role}' in '{location}' ({country}) "
        f"even after {len(broaden_log)} search broadening step(s). "
        f"Because there is zero posting evidence, no salary band or skill recommendations are published."
    )
    brief = MarketBrief(
        summary=summary,
        insights=[],
        recommendations=Recommendations(job_title=role, salary_band=None, top_skills=[]),
        hiring_outlook=HiringOutlook(
            rating="Hard to fill",
            reason=(
                "Low confidence: zero relevant postings found on Adzuna after broadening; "
                "cannot assess active employer competition."
            ),
        ),
        run_notes=RunNotes(
            questions_and_answers=clarifications,
            postings_fetched=dups + irrel,
            duplicates_removed=dups,
            postings_analysed=0,
            salaries_disclosed=0,
            predicted_salaries_excluded=0,
            broadening_steps=broaden_log,
            sources=["Adzuna"],
            assumptions=assumptions,
            errors=errors,
            limitations=[
                "Zero relevant postings matched after broadening; market brief is empty.",
                "Adzuna covers a subset of employers and does not capture unposted/offline hiring.",
            ],
        ),
    )
    return {"brief": brief}
