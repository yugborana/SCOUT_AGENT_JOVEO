"""Render MarketBrief JSON to readable Markdown.

Markdown is derived strictly from the validated MarketBrief model so JSON
and Markdown outputs can never disagree.
"""

from __future__ import annotations

from typing import Any

from scout.schemas import HiringOutlook, MarketBrief, Recommendations, RunNotes
from scout.state import ScoutState


def brief_to_markdown(
    brief: MarketBrief,
    *,
    salary_band_extra: dict[str, Any] | None = None,
) -> str:
    """Convert a validated MarketBrief into formatted Markdown."""
    lines: list[str] = ["# Talent Market Brief", ""]

    lines.append("## Summary")
    lines.append(brief.summary)
    lines.append("")

    lines.append("## Hiring Outlook")
    lines.append(f"**{brief.hiring_outlook.rating}** — {brief.hiring_outlook.reason}")
    lines.append("")

    lines.append("## Key Insights")
    if brief.insights:
        for ins in brief.insights:
            ev = ", ".join(ins.evidence_ids) if ins.evidence_ids else "none"
            lines.append(
                f"- **[{ins.dimension.title()} | Confidence: {ins.confidence} | n={ins.n_postings} | `{ins.metric_id}`]** "
                f"{ins.text} *(Evidence: {ev})*"
            )
    else:
        lines.append("- No insights available.")
    lines.append("")

    lines.append("## Recommendations")
    lines.append(f"- **Suggested Job Title:** {brief.recommendations.job_title}")
    sb = brief.recommendations.salary_band
    if sb is not None:
        lpa_str = ""
        if sb.currency == "INR" and salary_band_extra and "lpa_median" in salary_band_extra:
            lpa_str = (
                f" ({salary_band_extra['lpa_low']}–{salary_band_extra['lpa_high']} LPA, "
                f"median {salary_band_extra['lpa_median']} LPA)"
            )
        lines.append(
            f"- **Salary Band ({sb.period}):** {int(sb.low):,}–{int(sb.high):,} {sb.currency} "
            f"(median {int(sb.median):,} {sb.currency}){lpa_str}"
        )
    else:
        lines.append("- **Salary Band:** Insufficient disclosed salary data (< 5 non-predicted postings).")
    skills_str = ", ".join(brief.recommendations.top_skills) if brief.recommendations.top_skills else "None"
    lines.append(f"- **Top Skills to Lead With:** {skills_str}")
    if brief.recommendations.skill_categories:
        lines.append(
            f"- **Skill Categories (Taxonomy):** {', '.join(brief.recommendations.skill_categories)}"
        )
    lines.append("")

    rn = brief.run_notes
    lines.append("## Run Notes")
    lines.append(f"- **Postings Fetched:** {rn.postings_fetched} (duplicates removed: {rn.duplicates_removed})")
    lines.append(f"- **Postings Analysed:** {rn.postings_analysed}")
    lines.append(
        f"- **Salaries Disclosed:** {rn.salaries_disclosed} "
        f"(predicted salaries excluded: {rn.predicted_salaries_excluded})"
    )
    if rn.questions_and_answers:
        lines.append("- **Clarifications:**")
        for qa in rn.questions_and_answers:
            lines.append(f"  - Q: {qa.question} → A: {qa.answer}")
    if rn.broadening_steps:
        lines.append("- **Broadening Steps:**")
        for step in rn.broadening_steps:
            lines.append(f"  - {step}")
    if rn.assumptions:
        lines.append("- **Assumptions:**")
        for a in rn.assumptions:
            lines.append(f"  - {a}")
    if rn.errors:
        lines.append("- **Errors / Warnings:**")
        for e in rn.errors:
            lines.append(f"  - {e}")
    if rn.limitations:
        lines.append("- **Known Limitations:**")
        for lim in rn.limitations:
            lines.append(f"  - {lim}")
    if rn.sources:
        sources = ", ".join(rn.sources)
        attr = " — *Jobs by Adzuna*" if "Adzuna" in rn.sources else ""
        lines.append(f"- **Sources:** {sources}{attr}")
    else:
        lines.append("- **Sources:** None")
    lines.append("")
    return "\n".join(lines)


def render_node(state: ScoutState) -> dict[str, Any]:
    """Render state['brief'] to Markdown (handles unsupported/empty early exits cleanly)."""
    brief = state.get("brief")
    if brief is None:
        req = state.get("request")
        reason = (
            req.unsupported_reason
            if req is not None and req.unsupported_reason
            else "Unsupported or invalid hiring request."
        )
        role = req.role if req and req.role else "N/A"
        brief = MarketBrief(
            summary=f"Request could not be processed: {reason}",
            insights=[],
            recommendations=Recommendations(job_title=role),
            hiring_outlook=HiringOutlook(
                rating="Hard to fill",
                reason="Request unsupported or missing required details; no market data gathered.",
            ),
            run_notes=RunNotes(
                questions_and_answers=state.get("clarifications") or [],
                assumptions=state.get("assumptions") or [],
                errors=state.get("errors") or [],
                sources=[],
            ),
        )
        return {"brief": brief, "brief_markdown": brief_to_markdown(brief)}

    metrics = state.get("metrics") or {}
    md = brief_to_markdown(
        brief,
        salary_band_extra=metrics.get("salary_band"),
    )
    return {"brief_markdown": md}
