"""Async LangChain @tool wrapper around the Adzuna client using content_and_artifact."""

from __future__ import annotations

import contextvars
from typing import Any

from langchain_core.tools import tool

from scout.tools.adzuna import search_adzuna

# Lets graph/CLI pass --no-cache without exposing use_cache as an LLM tool parameter.
USE_CACHE_CTX: contextvars.ContextVar[bool] = contextvars.ContextVar("use_cache", default=True)


@tool(response_format="content_and_artifact")
async def search_jobs(
    title: str,
    location: str,
    country: str,
    max_days_old: int = 30,
    page: int = 1,
) -> tuple[str, dict[str, Any]]:
    """Search Adzuna job postings for a title and location.

    Returns a short summary for the LLM context and stores full postings in artifact.
    """
    use_cache = USE_CACHE_CTX.get()
    total_matches, postings = await search_adzuna(
        title=title,
        location=location,
        country=country,
        max_days_old=max_days_old,
        page=page,
        use_cache=use_cache,
    )
    sample_titles = [p.title for p in postings[:5] if p.title]
    sample_str = "; ".join(sample_titles) if sample_titles else "none"
    summary = (
        f"Query title='{title}', location='{location}', country='{country}', "
        f"max_days_old={max_days_old}, page={page}: "
        f"total_matches={total_matches}, returned={len(postings)}. "
        f"Sample titles: {sample_str}."
    )
    artifact = {
        "total_matches": total_matches,
        "postings": [p.model_dump() for p in postings],
    }
    return summary, artifact
