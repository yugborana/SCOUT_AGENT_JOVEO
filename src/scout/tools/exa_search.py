"""Optional Exa ATS-board fallback (supporting role on Broaden 2 only)."""

from __future__ import annotations

import hashlib
import logging
import os
from datetime import datetime, timedelta, timezone
from urllib.parse import urlparse

from scout.schemas import JobPosting

logger = logging.getLogger(__name__)

ALLOWED_ATS_DOMAINS = [
    "boards.greenhouse.io",
    "job-boards.greenhouse.io",
    "jobs.lever.co",
    "jobs.ashbyhq.com",
]


def is_exa_enabled() -> bool:
    """Feature flag: enabled only when ENABLE_EXA=true and EXA_API_KEY is set."""
    flag = os.getenv("ENABLE_EXA", "false").strip().lower() in {"1", "true", "yes"}
    key = os.getenv("EXA_API_KEY", "").strip()
    return flag and bool(key)


def _extract_company_from_ats_url(url: str) -> str | None:
    """Extract company slug from Greenhouse/Lever/Ashby URLs."""
    try:
        parts = [p for p in urlparse(url).path.split("/") if p]
        if parts:
            return parts[0].replace("-", " ").title()
    except Exception:
        pass
    return None


def _is_recent(published_date: str | None, cutoff: datetime) -> bool:
    """Keep items with no published_date or published_date >= cutoff."""
    if not published_date:
        return True
    try:
        dt = datetime.fromisoformat(published_date.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt >= cutoff
    except ValueError:
        return True


def search_exa_ats(
    *,
    role: str,
    location: str,
    max_days_old: int = 60,
    num_results: int = 10,
) -> list[JobPosting]:
    """Search public ATS boards via Exa as a Broaden-2 fallback."""
    if not is_exa_enabled():
        return []

    api_key = os.getenv("EXA_API_KEY", "").strip()
    cutoff = datetime.now(timezone.utc) - timedelta(days=max_days_old)
    start_iso = cutoff.strftime("%Y-%m-%dT%H:%M:%SZ")

    try:
        from exa_py import Exa

        client = Exa(api_key=api_key)
        query = f"{role} {location}".strip()
        res = client.search(
            query,
            num_results=num_results,
            include_domains=ALLOWED_ATS_DOMAINS,
            start_published_date=start_iso,
            contents={"text": {"max_characters": 800}},
        )
    except Exception as exc:
        logger.warning("Exa fallback search failed: %s", exc)
        return []

    postings: list[JobPosting] = []
    loc_lower = location.lower().strip()
    for item in getattr(res, "results", []) or []:
        url = getattr(item, "url", "") or ""
        title = (getattr(item, "title", "") or "").strip()
        text = (getattr(item, "text", "") or "").strip()
        published_date = getattr(item, "published_date", None)
        if not title or not url:
            continue
        if not _is_recent(published_date, cutoff):
            continue
        if loc_lower and loc_lower not in f"{title} {text}".lower():
            continue
        pid = "exa-" + hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]
        postings.append(
            JobPosting(
                posting_id=pid,
                title=title,
                company=_extract_company_from_ats_url(url),
                location=location or None,
                description=text,
                created=published_date,
                url=url,
                source="exa",
            )
        )
    return postings
