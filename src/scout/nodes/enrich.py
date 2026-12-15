"""Async enrichment node for truncated job snippets using public ATS JSON endpoints."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx

from scout.config import ATS_TIMEOUT_SECONDS, MAX_ATS_ENRICH, SNIPPET_TRUNCATION_CHARS
from scout.schemas import JobPosting
from scout.state import ScoutState
from scout.tools.ats_enrichment import enrich_posting_from_ats


async def enrich_descriptions_node(state: ScoutState) -> dict[str, Any]:
    """Recover full job descriptions concurrently via httpx.AsyncClient."""
    postings = state.get("postings") or {}
    if not postings:
        return {}

    use_cache = state.get("use_cache", True)
    candidates = [
        p
        for p in postings.values()
        if len(p.description or "") <= SNIPPET_TRUNCATION_CHARS and (p.company or p.source == "exa")
    ][:MAX_ATS_ENRICH]
    if not candidates:
        return {}

    semaphore = asyncio.Semaphore(4)
    cache_lock = asyncio.Lock()
    enriched_updates: dict[str, JobPosting] = {}

    async with httpx.AsyncClient(timeout=ATS_TIMEOUT_SECONDS) as client:
        async def _probe(posting: JobPosting) -> JobPosting | None:
            async with semaphore:
                return await enrich_posting_from_ats(
                    posting,
                    client=client,
                    use_cache=use_cache,
                    cache_lock=cache_lock,
                )

        results = await asyncio.gather(*(_probe(p) for p in candidates))

    for updated in results:
        if updated is not None:
            enriched_updates[updated.posting_id] = updated

    if not enriched_updates:
        return {}

    return {
        "postings": enriched_updates,
        "assumptions": [
            f"Recovered full descriptions via public ATS endpoints for {len(enriched_updates)} truncated posting(s)."
        ],
    }
