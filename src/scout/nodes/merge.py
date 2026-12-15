"""Merge node: aggregate per-posting batch extractions in pure Python."""

from __future__ import annotations

from collections import Counter
from typing import Any

from scout.analysis.skills import categorize_skill, merge_similar_skills, normalize_skill
from scout.state import ScoutState


def merge_analysis_node(state: ScoutState) -> dict[str, Any]:
    """Aggregate batch_results, normalize skills/categories, and count once per posting."""
    batch_results = state.get("batch_results") or []
    postings = state.get("postings") or {}

    seen_postings: set[str] = set()
    relevant_ids: list[str] = []
    raw_skill_counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()
    seniority_counts: Counter[str] = Counter()
    work_mode_counts: Counter[str] = Counter()

    for res in batch_results:
        if res.posting_id in seen_postings or res.posting_id not in postings:
            continue
        seen_postings.add(res.posting_id)

        if not res.is_relevant:
            continue
        relevant_ids.append(res.posting_id)

        # Count each normalized skill and category at most once per posting.
        per_posting_skills: set[str] = set()
        per_posting_cats: set[str] = set()
        for raw_skill in res.skills:
            norm = normalize_skill(raw_skill)
            if norm:
                per_posting_skills.add(norm)
                per_posting_cats.add(categorize_skill(norm))
        for skill in per_posting_skills:
            raw_skill_counts[skill] += 1
        for cat in per_posting_cats:
            category_counts[cat] += 1

        if res.seniority:
            seniority_counts[res.seniority.strip()] += 1
        if res.work_mode:
            work_mode_counts[res.work_mode.strip().lower()] += 1

    merged_skills = merge_similar_skills(dict(raw_skill_counts))
    top_skills = sorted(merged_skills.items(), key=lambda kv: (-kv[1], kv[0]))
    top_categories = sorted(category_counts.items(), key=lambda kv: (-kv[1], kv[0]))

    existing_metrics = dict(state.get("metrics") or {})
    existing_metrics.update(
        {
            "postings_analysed": len(seen_postings),
            "relevant_analysed": len(relevant_ids),
            "relevant_ids": relevant_ids,
            "skill_counts": top_skills,
            "skill_categories": top_categories,
            "seniority_counts": dict(seniority_counts),
            "work_mode_counts": dict(work_mode_counts),
        }
    )
    return {"metrics": existing_metrics}
