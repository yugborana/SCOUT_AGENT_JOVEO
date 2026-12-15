"""Async Adzuna Jobs API client with disk cache, 15s timeout, and backoff."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import random
from contextlib import asynccontextmanager
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx

from scout.config import (
    ADZUNA_BASE_URL,
    ADZUNA_RESULTS_PER_PAGE,
    CACHE_DIR,
    HTTP_TIMEOUT_SECONDS,
    MAX_HTTP_RETRIES,
)
from scout.schemas import JobPosting

logger = logging.getLogger(__name__)


class AdzunaError(RuntimeError):
    """Raised when an Adzuna API call fails after retries or returns bad JSON."""


class AdzunaAuthError(AdzunaError):
    """Raised immediately on 401/403 so bad credentials fail fast."""


def _cache_path(params: dict[str, Any], country: str, page: int) -> Path:
    """Compute a deterministic cache file path from query parameters."""
    key_payload = json.dumps({"country": country, "page": page, **params}, sort_keys=True)
    digest = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()[:24]
    return CACHE_DIR / "adzuna" / f"{digest}.json"


def _normalize_posting(raw: dict[str, Any]) -> JobPosting:
    """Convert a raw Adzuna result dict into a validated JobPosting."""
    company_raw = raw.get("company")
    company = (
        company_raw.get("display_name")
        if isinstance(company_raw, dict)
        else (str(company_raw) if company_raw else None)
    )
    loc_raw = raw.get("location")
    location = (
        loc_raw.get("display_name")
        if isinstance(loc_raw, dict)
        else (str(loc_raw) if loc_raw else None)
    )
    predicted_raw = raw.get("salary_is_predicted", 0)
    salary_is_predicted = str(predicted_raw).strip() == "1"
    raw_id = str(raw.get("id") or "").strip()
    if not raw_id:
        sig = f"{raw.get('title','')}|{company or ''}|{raw.get('redirect_url','')}"
        raw_id = "adz-" + hashlib.sha256(sig.encode("utf-8")).hexdigest()[:12]

    return JobPosting(
        posting_id=raw_id,
        title=str(raw.get("title") or "").strip(),
        company=company.strip() if isinstance(company, str) and company.strip() else None,
        location=location.strip() if isinstance(location, str) and location.strip() else None,
        description=str(raw.get("description") or "").strip(),
        created=str(raw.get("created")) if raw.get("created") else None,
        salary_min=float(raw["salary_min"]) if raw.get("salary_min") is not None else None,
        salary_max=float(raw["salary_max"]) if raw.get("salary_max") is not None else None,
        salary_is_predicted=salary_is_predicted,
        url=str(raw.get("redirect_url")) if raw.get("redirect_url") else None,
        source="adzuna",
    )


def _retry_delay(attempt: int, response: httpx.Response | None = None) -> float:
    """Honor Retry-After header on 429; otherwise exponential backoff + jitter."""
    if response is not None:
        retry_after = response.headers.get("Retry-After")
        if retry_after:
            try:
                return max(0.5, min(float(retry_after), 60.0))
            except ValueError:
                pass
    base = 1.5 * (2**attempt)
    return base + random.uniform(0.1, 0.8)


@asynccontextmanager
async def _get_client(client: httpx.AsyncClient | None) -> AsyncIterator[httpx.AsyncClient]:
    if client is not None:
        yield client
    else:
        async with httpx.AsyncClient(timeout=HTTP_TIMEOUT_SECONDS) as owned:
            yield owned


async def search_adzuna(
    *,
    title: str,
    location: str,
    country: str,
    max_days_old: int = 30,
    page: int = 1,
    results_per_page: int = ADZUNA_RESULTS_PER_PAGE,
    use_cache: bool = True,
    client: httpx.AsyncClient | None = None,
) -> tuple[int, list[JobPosting]]:
    """Asynchronously fetch one page of Adzuna job postings with disk caching and retries."""
    app_id = os.getenv("ADZUNA_APP_ID", "").strip()
    app_key = os.getenv("ADZUNA_APP_KEY", "").strip()
    if not app_id or not app_key:
        raise AdzunaAuthError("ADZUNA_APP_ID or ADZUNA_APP_KEY is not set.")

    query_params: dict[str, Any] = {
        "what": title,
        "max_days_old": max_days_old,
        "results_per_page": results_per_page,
    }
    if location.strip():
        query_params["where"] = location.strip()
    cache_file = _cache_path(query_params, country.lower(), page)
    if use_cache and cache_file.exists():
        try:
            logger.info("Adzuna cache hit: %s", cache_file.name)
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            total_matches = int(data.get("count") or 0)
            postings = [_normalize_posting(item) for item in data.get("results", [])]
            return total_matches, postings
        except Exception as exc:
            logger.warning("Corrupted Adzuna cache %s (%s); re-fetching.", cache_file.name, exc)

    url = f"{ADZUNA_BASE_URL}/{country.lower()}/search/{page}"
    request_params = {"app_id": app_id, "app_key": app_key, **query_params}

    last_exc: Exception | None = None
    async with _get_client(client) as http:
        for attempt in range(MAX_HTTP_RETRIES):
            try:
                resp = await http.get(url, params=request_params)
                if resp.status_code in (401, 403):
                    raise AdzunaAuthError(
                        f"Adzuna authentication failed ({resp.status_code}). Check ADZUNA_APP_ID/KEY."
                    )
                if resp.status_code == 429 or resp.status_code >= 500:
                    delay = _retry_delay(attempt, resp)
                    logger.warning(
                        "Adzuna HTTP %s on attempt %d/%d; retrying in %.1fs",
                        resp.status_code,
                        attempt + 1,
                        MAX_HTTP_RETRIES,
                        delay,
                    )
                    await asyncio.sleep(delay)
                    last_exc = AdzunaError(f"Adzuna HTTP {resp.status_code}")
                    continue
                resp.raise_for_status()
                data = resp.json()
                if not isinstance(data, dict) or "results" not in data:
                    raise AdzunaError("Malformed Adzuna JSON: missing 'results' key.")

                if use_cache:
                    cache_file.parent.mkdir(parents=True, exist_ok=True)
                    cache_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

                total_matches = int(data.get("count") or 0)
                postings = [_normalize_posting(item) for item in data.get("results", [])]
                return total_matches, postings

            except AdzunaAuthError:
                raise
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                delay = _retry_delay(attempt)
                logger.warning(
                    "Adzuna network error on attempt %d/%d (%s); retrying in %.1fs",
                    attempt + 1,
                    MAX_HTTP_RETRIES,
                    exc,
                    delay,
                )
                last_exc = exc
                await asyncio.sleep(delay)
            except ValueError as exc:
                raise AdzunaError(f"Invalid JSON from Adzuna: {exc}") from exc

    raise AdzunaError(f"Adzuna request failed after {MAX_HTTP_RETRIES} attempts: {last_exc}")
