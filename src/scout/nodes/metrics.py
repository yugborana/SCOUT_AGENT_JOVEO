"""LangGraph node that computes all market metrics in pure Python."""

from __future__ import annotations

from typing import Any

from scout.analysis.metrics import compute_all_metrics
from scout.state import ScoutState


async def compute_metrics_node(state: ScoutState) -> dict[str, Any]:
    """Compute demand, compensation, skill, confidence, and outlook metrics."""
    postings = state.get("postings") or {}
    prior_metrics = state.get("metrics") or {}
    req = state.get("request")

    relevant_ids = list(prior_metrics.get("relevant_ids") or [])
    skill_counts = list(prior_metrics.get("skill_counts") or [])
    total_matches = state.get("total_matches", 0)
    country = req.country if req and req.country else "us"
    requested_currency = req.currency if req else None
    batch_results = state.get("batch_results") or []

    computed, new_assumptions = await compute_all_metrics(
        postings=postings,
        relevant_ids=relevant_ids,
        postings_analysed=int(prior_metrics.get("postings_analysed") or 0),
        total_matches=total_matches,
        country=country,
        requested_currency=requested_currency,
        skill_counts=skill_counts,
        skill_categories=list(prior_metrics.get("skill_categories") or []),
        batch_results=batch_results,
    )

    merged_metrics = dict(prior_metrics)
    merged_metrics.update(computed)

    updates: dict[str, Any] = {"metrics": merged_metrics}
    if new_assumptions:
        updates["assumptions"] = new_assumptions
    return updates
