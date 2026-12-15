"""Pure-Python market metrics, salary normalization, confidence tags, and outlook."""

from __future__ import annotations

import logging
import statistics
from collections import Counter
from datetime import datetime, timezone
from typing import Any

import httpx

from scout.config import (
    ANNUAL_SALARY_BOUNDS,
    CONFIDENCE_HIGH_MIN_POSTINGS,
    CONFIDENCE_MEDIUM_MIN_POSTINGS,
    CONFIDENCE_SALARY_IQR_MEDIAN_MAX,
    CONFIDENCE_SKILL_MIN_SHARE,
    COUNTRY_CURRENCIES,
    HOURLY_SALARY_BOUNDS,
    HOURS_PER_YEAR,
    HTTP_TIMEOUT_SECONDS,
    MIN_DISCLOSED_SALARIES,
    MONTHLY_SALARY_BOUNDS,
    MONTHS_PER_YEAR,
    OUTLOOK_HIGH_EMPLOYERS,
    OUTLOOK_HIGH_TOTAL_MATCHES,
    OUTLOOK_HIGH_VOLUME_POSTINGS,
    OUTLOOK_NICHE_MAX_POSTINGS,
    OUTLOOK_STALE_DAYS,
    OUTLOOK_STALE_SHARE,
    SNIPPET_TRUNCATION_CHARS,
)
from scout.analysis.skills import normalize_skill
from scout.schemas import JobPosting

logger = logging.getLogger(__name__)


def _percentile(sorted_vals: list[float], p: float) -> float:
    """Compute linear-interpolated percentile (0 <= p <= 1) on a sorted list."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = p * (len(sorted_vals) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _parse_age_days(created: str | None, now: datetime) -> int | None:
    if not created:
        return None
    try:
        dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0, (now - dt).days)
    except ValueError:
        return None


def _convert_currency(amount: float, rate: float) -> float:
    return round(amount * rate, 2)


async def _fetch_fx_rate(base: str, target: str) -> tuple[float, str] | None:
    """Asynchronously fetch spot FX rate from Frankfurter API (free, no key)."""
    try:
        async with httpx.AsyncClient(timeout=HTTP_TIMEOUT_SECONDS) as client:
            resp = await client.get(
                "https://api.frankfurter.app/latest",
                params={"from": base, "to": target},
            )
            resp.raise_for_status()
            data = resp.json()
        rate = float(data["rates"][target])
        date_str = str(data.get("date") or "")
        return rate, date_str
    except Exception as exc:
        logger.warning("Frankfurter FX lookup failed (%s -> %s): %s", base, target, exc)
        return None


async def compute_all_metrics(
    *,
    postings: dict[str, JobPosting],
    relevant_ids: list[str],
    postings_analysed: int = 0,
    total_matches: int,
    country: str,
    requested_currency: str | None,
    skill_counts: list[tuple[str, int]],
    skill_categories: list[tuple[str, int]] | None = None,
    batch_results: list[Any],
) -> tuple[dict[str, Any], list[str]]:
    """Compute all demand, salary, skill, confidence, and outlook metrics in Python."""
    assumptions: list[str] = []
    now = datetime.now(timezone.utc)

    # Use relevant postings from batch analysis; only fall back to all postings if extraction failed completely.
    if postings_analysed > 0:
        target_postings = [postings[pid] for pid in relevant_ids if pid in postings]
    else:
        target_postings = list(postings.values())
        if target_postings:
            assumptions.append("Batch skill extraction failed; metrics computed over all deduplicated postings.")
    n_relevant = len(target_postings)

    # 1. Demand & Recency
    ages = [d for p in target_postings if (d := _parse_age_days(p.created, now)) is not None]
    last_7 = sum(1 for d in ages if d <= 7)
    last_30 = sum(1 for d in ages if d <= 30)
    older_21 = sum(1 for d in ages if d > OUTLOOK_STALE_DAYS)

    share_7d = round((last_7 / len(ages)) * 100, 1) if ages else 0.0
    share_30d = round((last_30 / len(ages)) * 100, 1) if ages else 0.0
    share_stale = (older_21 / len(ages)) if ages else 0.0

    employer_counter: Counter[str] = Counter()
    employer_evidence: dict[str, list[str]] = {}
    for p in target_postings:
        if p.company:
            comp = p.company.strip()
            employer_counter[comp] += 1
            employer_evidence.setdefault(comp, []).append(p.posting_id)

    top_employers = [
        {"company": comp, "count": cnt, "evidence_ids": employer_evidence[comp][:3]}
        for comp, cnt in employer_counter.most_common(5)
    ]
    distinct_employers = len(employer_counter)

    # 2. Compensation (strict salary rules)
    predicted_excluded = 0
    hourly_annualized = 0
    monthly_annualized = 0
    single_bound_used = 0
    implausible_excluded = 0
    disclosed_midpoints: list[float] = []
    salary_evidence_ids: list[str] = []

    c_code = country.lower()
    annual_bounds = ANNUAL_SALARY_BOUNDS.get(c_code, (10_000.0, 20_000_000.0))
    hourly_bounds = HOURLY_SALARY_BOUNDS.get(c_code)
    monthly_bounds = MONTHLY_SALARY_BOUNDS.get(c_code)

    for p in target_postings:
        if p.salary_is_predicted:
            predicted_excluded += 1
            continue
        if p.salary_min is None and p.salary_max is None:
            continue

        lo = p.salary_min
        hi = p.salary_max
        if lo is None:
            lo = hi
            single_bound_used += 1
        elif hi is None:
            hi = lo
            single_bound_used += 1

        assert lo is not None and hi is not None
        if lo > hi:
            lo, hi = hi, lo

        mid = (lo + hi) / 2.0
        if hourly_bounds and hourly_bounds[0] <= mid <= hourly_bounds[1]:
            mid *= HOURS_PER_YEAR
            hourly_annualized += 1
        elif monthly_bounds and monthly_bounds[0] <= mid <= monthly_bounds[1]:
            mid *= MONTHS_PER_YEAR
            monthly_annualized += 1

        if not (annual_bounds[0] <= mid <= annual_bounds[1]):
            implausible_excluded += 1
            continue

        disclosed_midpoints.append(mid)
        salary_evidence_ids.append(p.posting_id)

    if single_bound_used:
        assumptions.append(f"Single salary bound used as midpoint for {single_bound_used} posting(s).")
    if hourly_annualized:
        assumptions.append(f"Annualized {hourly_annualized} hourly salary record(s) using x{HOURS_PER_YEAR}.")
    if monthly_annualized:
        assumptions.append(f"Annualized {monthly_annualized} monthly salary record(s) using x{MONTHS_PER_YEAR}.")
    if implausible_excluded:
        assumptions.append(f"Excluded {implausible_excluded} salary record(s) outside country plausibility bounds.")

    local_currency = COUNTRY_CURRENCIES.get(c_code, "USD")
    output_currency = local_currency
    fx_rate = 1.0
    if requested_currency and requested_currency.upper() != local_currency:
        fx = await _fetch_fx_rate(local_currency, requested_currency.upper())
        if fx is not None:
            fx_rate, fx_date = fx
            output_currency = requested_currency.upper()
            assumptions.append(
                f"Converted salaries from {local_currency} to {output_currency} at rate {fx_rate} (Frankfurter, {fx_date})."
            )
        else:
            assumptions.append(
                f"Currency conversion to {requested_currency.upper()} unavailable; kept {local_currency}."
            )

    n_disclosed = len(disclosed_midpoints)
    disclosure_rate = round((n_disclosed / n_relevant) * 100, 1) if n_relevant else 0.0

    salary_band: dict[str, Any] | None = None
    iqr_median_ratio: float | None = None
    if n_disclosed >= MIN_DISCLOSED_SALARIES:
        sorted_mids = sorted(_convert_currency(v, fx_rate) for v in disclosed_midpoints)
        p25 = round(_percentile(sorted_mids, 0.25), 0)
        median = round(statistics.median(sorted_mids), 0)
        p75 = round(_percentile(sorted_mids, 0.75), 0)
        iqr_median_ratio = ((p75 - p25) / median) if median > 0 else 1.0
        salary_band = {
            "low": p25,
            "high": p75,
            "median": median,
            "currency": output_currency,
            "period": "annual",
        }
        if output_currency == "INR":
            salary_band["lpa_low"] = round(p25 / 100_000, 2)
            salary_band["lpa_high"] = round(p75 / 100_000, 2)
            salary_band["lpa_median"] = round(median / 100_000, 2)

    # 3. Skills & Truncation check
    desc_lengths = [len(p.description or "") for p in target_postings]
    median_desc_len = statistics.median(desc_lengths) if desc_lengths else 0
    descriptions_truncated = median_desc_len <= SNIPPET_TRUNCATION_CHARS

    # Map normalized skills -> evidence_ids from batch_results
    skill_evidence: dict[str, list[str]] = {}
    for res in batch_results:
        if not getattr(res, "is_relevant", False):
            continue
        pid = getattr(res, "posting_id", "")
        for s in getattr(res, "skills", []):
            key = normalize_skill(s).lower()
            if pid and key:
                skill_evidence.setdefault(key, []).append(pid)

    top_skills_data = []
    for skill, cnt in skill_counts[:10]:
        pct = round((cnt / n_relevant) * 100, 1) if n_relevant else 0.0
        ev = skill_evidence.get(skill.lower(), [p.posting_id for p in target_postings[:3]])[:3]
        top_skills_data.append({"skill": skill, "count": cnt, "pct": pct, "evidence_ids": ev})

    top_categories_data = [
        {
            "category": cat,
            "count": cnt,
            "pct": round((cnt / n_relevant) * 100, 1) if n_relevant else 0.0,
        }
        for cat, cnt in (skill_categories or [])[:6]
    ]

    # 4. Confidence tags (Python-only)
    if n_relevant >= CONFIDENCE_HIGH_MIN_POSTINGS:
        demand_conf = "High"
    elif n_relevant >= CONFIDENCE_MEDIUM_MIN_POSTINGS:
        demand_conf = "Medium"
    else:
        demand_conf = "Low"

    if (
        n_disclosed >= CONFIDENCE_HIGH_MIN_POSTINGS
        and iqr_median_ratio is not None
        and iqr_median_ratio <= CONFIDENCE_SALARY_IQR_MEDIAN_MAX
    ):
        comp_conf = "High"
    elif n_disclosed >= CONFIDENCE_MEDIUM_MIN_POSTINGS:
        comp_conf = "Medium"
    else:
        comp_conf = "Low"

    top_skill_share = (top_skills_data[0]["count"] / n_relevant) if (top_skills_data and n_relevant) else 0.0
    if n_relevant >= CONFIDENCE_HIGH_MIN_POSTINGS and top_skill_share >= CONFIDENCE_SKILL_MIN_SHARE:
        skills_conf = "Medium" if descriptions_truncated else "High"
    elif n_relevant >= CONFIDENCE_MEDIUM_MIN_POSTINGS:
        skills_conf = "Medium"
    else:
        skills_conf = "Low"

    if descriptions_truncated and top_skills_data:
        assumptions.append(
            f"Adzuna descriptions are truncated snippets (median {int(median_desc_len)} chars); skill confidence capped at Medium."
        )

    # 5. Hiring outlook (Python rule; Adzuna measures demand, not talent supply)
    high_vol = n_relevant >= OUTLOOK_HIGH_VOLUME_POSTINGS or total_matches >= OUTLOOK_HIGH_TOTAL_MATCHES
    many_employers = distinct_employers >= OUTLOOK_HIGH_EMPLOYERS
    if high_vol and many_employers and share_stale >= OUTLOOK_STALE_SHARE:
        outlook_rating = "Hard to fill"
    elif n_relevant < OUTLOOK_NICHE_MAX_POSTINGS and share_stale >= OUTLOOK_STALE_SHARE:
        outlook_rating = "Hard to fill"
    elif high_vol and many_employers:
        outlook_rating = "Competitive"
    elif distinct_employers >= 5 and n_relevant >= 15:
        outlook_rating = "Competitive"
    else:
        outlook_rating = "Favourable"

    if n_relevant < OUTLOOK_NICHE_MAX_POSTINGS:
        assumptions.append(
            f"Fewer than {OUTLOOK_NICHE_MAX_POSTINGS} postings analysed ({n_relevant}); hiring outlook is low confidence."
        )

    sources: list[str] = []
    if any(p.source == "adzuna" for p in postings.values()):
        sources.append("Adzuna")
    if any(p.source == "exa" for p in postings.values()):
        sources.append("Exa")

    # Collect allowed numeric literals for validation
    sample_demand_ids = [p.posting_id for p in target_postings[:3]]
    metrics_dict: dict[str, Any] = {
        "sources": sources or ["Adzuna"],
        "total_matches": total_matches,
        "postings_analysed": n_relevant,
        "share_last_7_days_pct": share_7d,
        "share_last_30_days_pct": share_30d,
        "share_older_21_days_pct": round(share_stale * 100, 1),
        "distinct_employers": distinct_employers,
        "top_employers": top_employers,
        "salaries_disclosed": n_disclosed,
        "disclosure_rate_pct": disclosure_rate,
        "predicted_salaries_excluded": predicted_excluded,
        "salary_band": salary_band,
        "top_skills": top_skills_data,
        "skill_categories": top_categories_data,
        "descriptions_truncated": descriptions_truncated,
        "outlook_rating": outlook_rating,
        "confidence": {
            "demand": demand_conf,
            "compensation": comp_conf,
            "skills": skills_conf,
        },
        "metric_registry": {
            "demand_volume": {
                "confidence": demand_conf,
                "n_postings": n_relevant,
                "evidence_ids": sample_demand_ids,
            },
            "demand_employers": {
                "confidence": demand_conf,
                "n_postings": n_relevant,
                "evidence_ids": top_employers[0]["evidence_ids"] if top_employers else sample_demand_ids,
            },
            "compensation_band": {
                "confidence": comp_conf,
                "n_postings": n_disclosed,
                "evidence_ids": salary_evidence_ids[:3],
            },
            "skills_top": {
                "confidence": skills_conf,
                "n_postings": n_relevant,
                "evidence_ids": top_skills_data[0]["evidence_ids"] if top_skills_data else sample_demand_ids,
            },
        },
    }
    return metrics_dict, assumptions
