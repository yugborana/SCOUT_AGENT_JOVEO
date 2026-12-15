"""Async public ATS JSON API enrichment for truncated Adzuna snippets.

Uses official public JSON job-board APIs (Greenhouse, Lever, Ashby) only —
never HTML scraping of restricted sites. Failures degrade quietly to the
original Adzuna snippet.
"""

from __future__ import annotations

import asyncio
import hashlib
import html
import json
import logging
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from rapidfuzz import fuzz

from scout.config import (
    ATS_TITLE_MATCH_THRESHOLD,
    CACHE_DIR,
    SNIPPET_TRUNCATION_CHARS,
)
from scout.schemas import JobPosting

logger = logging.getLogger(__name__)


def _html_to_text(raw: str) -> str:
    """Strip HTML tags and unescape entities into clean plain text."""
    unescaped = html.unescape(raw or "")
    no_tags = re.sub(r"<[^>]+>", " ", unescaped)
    return re.sub(r"\s+", " ", no_tags).strip()


def _company_slugs(company: str) -> list[str]:
    """Generate likely ATS board slugs from a company display name."""
    cleaned = re.sub(r"\b(inc|llc|ltd|pvt|private|limited|corp|corporation)\b\.?", "", company.lower())
    words = re.findall(r"[a-z0-9]+", cleaned)
    if not words:
        return []
    joined = "".join(words)
    hyphen = "-".join(words)
    return list(dict.fromkeys([joined, hyphen]))


async def _cached_get_json(
    url: str,
    *,
    client: httpx.AsyncClient,
    use_cache: bool,
    cache_lock: asyncio.Lock | None = None,
) -> dict[str, Any] | list[Any] | None:
    """Asynchronously fetch JSON from a public ATS API with disk caching."""
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:24]
    cache_file: Path = CACHE_DIR / "ats" / f"{digest}.json"
    if use_cache and cache_file.exists():
        try:
            if cache_lock is not None:
                async with cache_lock:
                    cached = json.loads(cache_file.read_text(encoding="utf-8"))
            else:
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and cached.get("_not_found"):
                return None
            return cached
        except Exception:
            pass

    try:
        resp = await client.get(url)
        if resp.status_code != 200:
            if use_cache and resp.status_code == 404:
                if cache_lock is not None:
                    async with cache_lock:
                        cache_file.parent.mkdir(parents=True, exist_ok=True)
                        cache_file.write_text(json.dumps({"_not_found": True}), encoding="utf-8")
                else:
                    cache_file.parent.mkdir(parents=True, exist_ok=True)
                    cache_file.write_text(json.dumps({"_not_found": True}), encoding="utf-8")
            return None
        data = resp.json()
        if use_cache:
            if cache_lock is not None:
                async with cache_lock:
                    cache_file.parent.mkdir(parents=True, exist_ok=True)
                    cache_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            else:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return data
    except Exception as exc:
        logger.debug("ATS lookup failed for %s: %s", url, exc)
        return None


def _match_board_jobs(
    posting_title: str,
    jobs: list[tuple[str, str]],
    min_len: int,
) -> str | None:
    """Return the fullest matching description among (title, description) tuples."""
    best_score = 0.0
    best_desc: str | None = None
    target = posting_title.lower().strip()
    for job_title, job_desc in jobs:
        if len(job_desc) <= min_len:
            continue
        score = fuzz.token_sort_ratio(target, job_title.lower().strip())
        if score >= ATS_TITLE_MATCH_THRESHOLD and score > best_score:
            best_score = score
            best_desc = job_desc
    return best_desc


async def _from_direct_ats_url(
    posting: JobPosting,
    *,
    client: httpx.AsyncClient,
    use_cache: bool,
    cache_lock: asyncio.Lock | None,
) -> str | None:
    """Fetch a single job JSON directly when posting.url points to Greenhouse/Lever/Ashby."""
    if not posting.url:
        return None
    parsed = urlparse(posting.url)
    host = parsed.netloc.lower()
    parts = [p for p in parsed.path.split("/") if p]

    if "greenhouse.io" in host and len(parts) >= 3 and parts[1] == "jobs":
        board, job_id = parts[0], parts[2]
        data = await _cached_get_json(
            f"https://boards-api.greenhouse.io/v1/boards/{board}/jobs/{job_id}",
            client=client,
            use_cache=use_cache,
            cache_lock=cache_lock,
        )
        if isinstance(data, dict) and data.get("content"):
            return _html_to_text(str(data["content"]))

    if "lever.co" in host and len(parts) >= 2:
        company, job_id = parts[0], parts[1]
        data = await _cached_get_json(
            f"https://api.lever.co/v0/postings/{company}/{job_id}",
            client=client,
            use_cache=use_cache,
            cache_lock=cache_lock,
        )
        if isinstance(data, dict) and (data.get("descriptionPlain") or data.get("description")):
            return _html_to_text(str(data.get("descriptionPlain") or data.get("description")))

    if "ashbyhq.com" in host and len(parts) >= 1:
        company = parts[0]
        data = await _cached_get_json(
            f"https://api.ashbyhq.com/posting-api/job-board/{company}",
            client=client,
            use_cache=use_cache,
            cache_lock=cache_lock,
        )
        if isinstance(data, dict) and isinstance(data.get("jobs"), list):
            pairs = [
                (
                    str(j.get("title") or ""),
                    _html_to_text(str(j.get("descriptionHtml") or j.get("descriptionPlain") or "")),
                )
                for j in data["jobs"]
                if isinstance(j, dict)
            ]
            return _match_board_jobs(posting.title, pairs, len(posting.description))
    return None


async def enrich_posting_from_ats(
    posting: JobPosting,
    *,
    client: httpx.AsyncClient,
    use_cache: bool = True,
    cache_lock: asyncio.Lock | None = None,
) -> JobPosting | None:
    """Try to recover a full job description from public ATS APIs if snippet is truncated."""
    if len(posting.description or "") > SNIPPET_TRUNCATION_CHARS:
        return None

    direct_desc = await _from_direct_ats_url(
        posting, client=client, use_cache=use_cache, cache_lock=cache_lock
    )
    if direct_desc and len(direct_desc) > len(posting.description or ""):
        return posting.model_copy(update={"description": direct_desc[:4000]})

    if not posting.company:
        return None

    slugs = _company_slugs(posting.company)
    for slug in slugs[:2]:
        gh_data = await _cached_get_json(
            f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs?content=true",
            client=client,
            use_cache=use_cache,
            cache_lock=cache_lock,
        )
        if isinstance(gh_data, dict) and isinstance(gh_data.get("jobs"), list):
            pairs = [
                (str(j.get("title") or ""), _html_to_text(str(j.get("content") or "")))
                for j in gh_data["jobs"]
                if isinstance(j, dict)
            ]
            matched = _match_board_jobs(posting.title, pairs, len(posting.description))
            if matched:
                return posting.model_copy(update={"description": matched[:4000]})

        lv_data = await _cached_get_json(
            f"https://api.lever.co/v0/postings/{slug}?mode=json",
            client=client,
            use_cache=use_cache,
            cache_lock=cache_lock,
        )
        if isinstance(lv_data, list):
            pairs = [
                (
                    str(j.get("text") or ""),
                    _html_to_text(str(j.get("descriptionPlain") or j.get("description") or "")),
                )
                for j in lv_data
                if isinstance(j, dict)
            ]
            matched = _match_board_jobs(posting.title, pairs, len(posting.description))
            if matched:
                return posting.model_copy(update={"description": matched[:4000]})

    return None
