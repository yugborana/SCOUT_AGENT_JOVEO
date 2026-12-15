"""Deduplication and rule-based title relevance filtering."""

from __future__ import annotations

import re
from typing import Any

from rapidfuzz import fuzz

from scout.config import FUZZY_DEDUPE_THRESHOLD
from scout.schemas import JobPosting
from scout.state import ScoutState

_STOPWORDS = {"a", "an", "the", "and", "or", "of", "in", "for", "to", "with", "at", "on"}


def _norm_text(value: str | None) -> str:
    return re.sub(r"\s+", " ", (value or "").lower().strip())


def _is_relevant(posting: JobPosting, title_variants: list[str]) -> bool:
    """Keep postings whose title shares at least one meaningful token with planned variants."""
    if not title_variants:
        return True
    posting_tokens = set(re.findall(r"[a-z0-9]+", posting.title.lower())) - _STOPWORDS
    for variant in title_variants:
        variant_tokens = set(re.findall(r"[a-z0-9]+", variant.lower())) - _STOPWORDS
        if variant_tokens and (posting_tokens & variant_tokens):
            return True
    return False


def dedupe_filter_node(state: ScoutState) -> dict[str, Any]:
    """Remove exact/fuzzy duplicates and irrelevant titles from fetched postings."""
    postings = state.get("postings") or {}
    plan = state.get("plan")
    title_variants = plan.title_variants if plan else []

    seen_exact: set[tuple[str, str, str]] = set()
    kept_list: list[JobPosting] = []
    duplicates_removed = 0
    irrelevant_removed = 0

    for posting in postings.values():
        exact_key = (
            _norm_text(posting.title),
            _norm_text(posting.company),
            _norm_text(posting.location),
        )
        if exact_key in seen_exact:
            duplicates_removed += 1
            continue

        # Fuzzy dedupe against kept postings when company is known on both (or same location).
        is_fuzzy_dup = False
        if posting.company:
            candidate_sig = f"{_norm_text(posting.title)} | {_norm_text(posting.company)}"
            for existing in kept_list:
                if not existing.company:
                    continue
                existing_sig = f"{_norm_text(existing.title)} | {_norm_text(existing.company)}"
                if fuzz.token_sort_ratio(candidate_sig, existing_sig) >= FUZZY_DEDUPE_THRESHOLD:
                    is_fuzzy_dup = True
                    break
        if is_fuzzy_dup:
            duplicates_removed += 1
            continue

        if not _is_relevant(posting, title_variants):
            irrelevant_removed += 1
            continue

        seen_exact.add(exact_key)
        kept_list.append(posting)

    kept_map: dict[str, Any] = {"__replace__": True}
    for item in kept_list:
        kept_map[item.posting_id] = item

    return {
        "postings": kept_map,
        "duplicates_removed": duplicates_removed,
        "irrelevant_removed": irrelevant_removed,
    }
