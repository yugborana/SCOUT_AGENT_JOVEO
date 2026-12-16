"""Brief generation and validation nodes with 1 rewrite + deterministic fallback."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from scout.config import BRIEF_TEMPERATURE, MIN_RELEVANT_POSTINGS
from scout.llm import ainvoke_structured
from scout.prompts.brief import BRIEF_SYSTEM_PROMPT
from scout.schemas import (
    HiringOutlook,
    Insight,
    MarketBrief,
    Recommendations,
    RunNotes,
    SalaryBand,
)
from scout.state import ScoutState

logger = logging.getLogger(__name__)


class _NarrativeInsight(BaseModel):
    text: str
    dimension: Literal["demand", "compensation", "skills"]
    metric_id: Literal["demand_volume", "demand_employers", "compensation_band", "skills_top"]


class _BriefNarrative(BaseModel):
    summary: str
    insights: list[_NarrativeInsight] = Field(default_factory=list, max_length=5)
    outlook_reason: str
    suggested_job_title: str


def _format_evidence(evidence_ids: list[str], postings: dict[str, Any]) -> list[str]:
    out: list[str] = []
    for pid in evidence_ids[:3]:
        p = postings.get(pid)
        url = getattr(p, "url", None) if p else None
        out.append(f"{pid} ({url})" if url else pid)
    return out


def _build_deterministic_brief(
    state: ScoutState,
    *,
    extra_errors: list[str] | None = None,
) -> MarketBrief:
    """Deterministic fallback template built 100% from computed Python metrics."""
    req = state.get("request")
    role = req.role if req else "Target Role"
    loc = req.location if req else "Target Location"
    metrics = state.get("metrics") or {}
    postings = state.get("postings") or {}
    registry = metrics.get("metric_registry") or {}

    total_matches = metrics.get("total_matches", 0)
    analysed = metrics.get("postings_analysed", 0)
    share_7d = metrics.get("share_last_7_days_pct", 0.0)
    top_emp = metrics.get("top_employers") or []
    sb = metrics.get("salary_band")
    n_disclosed = metrics.get("salaries_disclosed", 0)
    predicted_excl = metrics.get("predicted_salaries_excluded", 0)
    top_skills = metrics.get("top_skills") or []
    outlook_rating = metrics.get("outlook_rating", "Competitive")

    shortfall_note = (
        f" Only {analysed} relevant postings were available (below the {MIN_RELEVANT_POSTINGS}-posting target)."
        if 0 < analysed < MIN_RELEVANT_POSTINGS
        else ""
    )
    lpa_note = (
        f" ({sb['lpa_low']}–{sb['lpa_high']} LPA, median {sb['lpa_median']} LPA)"
        if sb and sb.get("currency") == "INR" and "lpa_median" in sb
        else ""
    )
    pay_sentence = (
        f"Disclosed annual pay across {n_disclosed} postings has a median of "
        f"{int(sb['median']):,} {sb['currency']} (middle 50%: {int(sb['low']):,}–{int(sb['high']):,}){lpa_note}."
        if sb
        else f"Only {n_disclosed} posting(s) disclosed non-predicted pay, which is insufficient to publish a salary band."
    )
    skills_str = ", ".join(s["skill"] for s in top_skills[:5]) if top_skills else "none extracted"
    summary = (
        f"Adzuna lists {total_matches} total matches for {role} in {loc}, "
        f"with {analysed} unique relevant postings analysed ({share_7d}% posted in the last 7 days).{shortfall_note} "
        f"{pay_sentence} Top requested skills include {skills_str}."
    )

    insights: list[Insight] = []
    dv = registry.get("demand_volume", {})
    insights.append(
        Insight(
            text=f"{analysed} unique relevant postings analysed out of {total_matches} total Adzuna matches ({share_7d}% posted within 7 days).",
            dimension="demand",
            confidence=dv.get("confidence", "Low"),
            n_postings=dv.get("n_postings", analysed),
            metric_id="demand_volume",
            evidence_ids=_format_evidence(dv.get("evidence_ids", []), postings),
        )
    )
    if top_emp:
        de = registry.get("demand_employers", {})
        emp_str = ", ".join(f"{e['company']} ({e['count']})" for e in top_emp[:3])
        insights.append(
            Insight(
                text=f"Top hiring employers include {emp_str} across {metrics.get('distinct_employers', 0)} distinct employers.",
                dimension="demand",
                confidence=de.get("confidence", "Low"),
                n_postings=de.get("n_postings", analysed),
                metric_id="demand_employers",
                evidence_ids=_format_evidence(de.get("evidence_ids", []), postings),
            )
        )
    cb = registry.get("compensation_band", {})
    insights.append(
        Insight(
            text=pay_sentence,
            dimension="compensation",
            confidence=cb.get("confidence", "Low"),
            n_postings=cb.get("n_postings", n_disclosed),
            metric_id="compensation_band",
            evidence_ids=_format_evidence(cb.get("evidence_ids", []), postings),
        )
    )
    if top_skills:
        st = registry.get("skills_top", {})
        top_s = ", ".join(f"{s['skill']} ({s['count']}, {s['pct']}%)" for s in top_skills[:5])
        insights.append(
            Insight(
                text=f"Most frequently requested skills: {top_s}.",
                dimension="skills",
                confidence=st.get("confidence", "Medium"),
                n_postings=st.get("n_postings", analysed),
                metric_id="skills_top",
                evidence_ids=_format_evidence(st.get("evidence_ids", []), postings),
            )
        )

    salary_model = (
        SalaryBand(
            low=sb["low"],
            high=sb["high"],
            median=sb["median"],
            currency=sb["currency"],
            period=sb.get("period", "annual"),
        )
        if sb
        else None
    )
    dups = state.get("duplicates_removed", 0)
    irrel = state.get("irrelevant_removed", 0)
    assumptions = list(state.get("assumptions") or [])
    if irrel > 0:
        assumptions.append(f"Filtered out {irrel} off-target posting(s) before batch analysis.")

    top_cats = metrics.get("skill_categories") or []
    cat_labels = [f"{c['category']} ({c['count']}, {c['pct']}%)" for c in top_cats]
    limitations = ["Adzuna measures active job demand, not candidate talent supply."]
    if metrics.get("descriptions_truncated", True):
        limitations.insert(
            0, "Adzuna provides truncated description snippets, so skills may be undercounted."
        )

    return MarketBrief(
        summary=summary,
        insights=insights,
        recommendations=Recommendations(
            job_title=role,
            salary_band=salary_model,
            top_skills=[s["skill"] for s in top_skills[:5]],
            skill_categories=cat_labels,
        ),
        hiring_outlook=HiringOutlook(
            rating=outlook_rating,
            reason=(
                f"Rated {outlook_rating} based on {analysed} active postings across "
                f"{metrics.get('distinct_employers', 0)} employers (Adzuna demand proxy only, not candidate supply)."
            ),
        ),
        run_notes=RunNotes(
            questions_and_answers=state.get("clarifications") or [],
            postings_fetched=len(postings) + dups + irrel,
            duplicates_removed=dups,
            postings_analysed=analysed,
            salaries_disclosed=n_disclosed,
            predicted_salaries_excluded=predicted_excl,
            broadening_steps=state.get("broaden_log") or [],
            sources=metrics.get("sources") or ["Adzuna"],
            assumptions=assumptions,
            errors=[*(state.get("errors") or []), *(extra_errors or [])],
            limitations=limitations,
        ),
    )


async def write_brief_node(
    state: ScoutState,
    *,
    llm: BaseChatModel | None = None,
) -> dict[str, Any]:
    """Generate narrative brief from computed metrics; Python attaches all numbers/tags."""
    attempts = state.get("brief_attempts", 0) + 1
    metrics = state.get("metrics") or {}
    postings = state.get("postings") or {}
    req = state.get("request")
    registry = metrics.get("metric_registry") or {}

    # On 2nd+ attempt after validation failure, use deterministic template directly.
    if attempts > 2:
        return {
            "brief": _build_deterministic_brief(state),
            "brief_attempts": attempts,
        }

    prior_errors = state.get("errors") or []
    retry_feedback = ""
    if attempts == 2 and prior_errors and prior_errors[-1].startswith("validate_brief attempt 1:"):
        retry_feedback = (
            f"\nPrevious attempt failed validation ({prior_errors[-1]}). "
            f"Use ONLY exact numbers from <metrics_data>."
        )

    messages = [
        SystemMessage(content=BRIEF_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Role: {req.role if req else 'Unknown'}, Location: {req.location if req else 'Unknown'}"
                f"{retry_feedback}\n"
                f"<metrics_data>\n{json.dumps(metrics, indent=2)}\n</metrics_data>"
            )
        ),
    ]
    try:
        narrative = await ainvoke_structured(
            _BriefNarrative,
            messages,
            temperature=BRIEF_TEMPERATURE,
            llm=llm,
            role="reasoning",
        )
    except Exception as exc:
        logger.warning("write_brief LLM failed (%s); using deterministic template.", exc)
        return {
            "brief": _build_deterministic_brief(state),
            "brief_attempts": attempts,
            "errors": [f"write_brief: {exc}"],
        }

    base = _build_deterministic_brief(state)
    attached_insights: list[Insight] = []
    for item in narrative.insights:
        meta = registry.get(item.metric_id, {})
        attached_insights.append(
            Insight(
                text=item.text,
                dimension=item.dimension,
                confidence=meta.get("confidence", "Low"),
                n_postings=meta.get("n_postings", metrics.get("postings_analysed", 0)),
                metric_id=item.metric_id,
                evidence_ids=_format_evidence(meta.get("evidence_ids", []), postings),
            )
        )

    brief = base.model_copy(
        update={
            "summary": narrative.summary,
            "insights": attached_insights or base.insights,
            "recommendations": base.recommendations.model_copy(
                update={"job_title": narrative.suggested_job_title or base.recommendations.job_title}
            ),
            "hiring_outlook": base.hiring_outlook.model_copy(
                update={"reason": narrative.outlook_reason}
            ),
        }
    )
    return {"brief": brief, "brief_attempts": attempts}


def _extract_numbers(text: str) -> list[str]:
    """Extract numeric tokens (removing commas) from prose."""
    return [m.replace(",", "") for m in re.findall(r"\b\d[\d,]*(?:\.\d+)?\b", text)]


def _metrics_number_pool(metrics: dict[str, Any]) -> set[float]:
    """Collect all numeric values present anywhere in computed metrics."""
    raw = json.dumps(metrics)
    pool: set[float] = set()
    for tok in re.findall(r"\b\d+(?:\.\d+)?\b", raw):
        try:
            pool.add(float(tok))
        except ValueError:
            pass
    # Common structural constants explicitly allowed in prose (e.g. 7-day, 30-day, 50%, 100%)
    pool.update({7.0, 21.0, 30.0, 50.0, 60.0, 100.0})
    return pool


def validate_brief_node(state: ScoutState) -> dict[str, Any]:
    """Verify every number in brief prose exists in metrics; fall back on 2nd failure."""
    brief = state.get("brief")
    metrics = state.get("metrics") or {}
    attempts = state.get("brief_attempts", 1)
    if brief is None:
        return {"brief": _build_deterministic_brief(state)}

    pool = _metrics_number_pool(metrics)
    prose = " ".join(
        [brief.summary, brief.hiring_outlook.reason, *(i.text for i in brief.insights)]
    )
    unknown_nums = []
    for num_str in _extract_numbers(prose):
        try:
            val = float(num_str)
        except ValueError:
            continue
        if val not in pool:
            unknown_nums.append(num_str)

    registry = metrics.get("metric_registry") or {}
    invalid_ids = [i.metric_id for i in brief.insights if i.metric_id not in registry]

    if not unknown_nums and not invalid_ids:
        return {}

    msg = f"validate_brief attempt {attempts}: unknown_nums={unknown_nums}, invalid_ids={invalid_ids}"
    logger.warning(msg)
    if attempts >= 2:
        # Second failure -> replace with deterministic template guaranteed to match metrics.
        fallback_msg = f"{msg} (fell back to deterministic template)"
        return {
            "brief": _build_deterministic_brief(state, extra_errors=[fallback_msg]),
            "errors": [fallback_msg],
        }
    return {"errors": [msg]}


def route_after_validate(state: ScoutState) -> Literal["write_brief", "render"]:
    """Rewrite once on validation error; otherwise proceed to render."""
    attempts = state.get("brief_attempts", 1)
    errors = state.get("errors") or []
    if attempts == 1 and errors and errors[-1].startswith("validate_brief attempt 1:"):
        return "write_brief"
    return "render"
