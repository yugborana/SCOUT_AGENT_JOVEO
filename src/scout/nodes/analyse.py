"""Async parallel batch extraction using LangGraph's Send API."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.types import Send

from scout.config import BATCH_SIZE, CACHE_DIR, EXTRACTION_TEMPERATURE
from scout.llm import ainvoke_structured
from scout.prompts.analyse import ANALYSE_SYSTEM_PROMPT
from scout.schemas import BatchExtraction, BatchPostingResult, JobPosting
from scout.state import ScoutState

logger = logging.getLogger(__name__)


def make_batches_send(state: ScoutState) -> list[Send]:
    """Split deduplicated postings into BATCH_SIZE chunks for parallel Send fan-out."""
    postings = state.get("postings") or {}
    req = state.get("request")
    target_role = req.role if req else ""
    use_cache = state.get("use_cache", True)

    items = list(postings.values())
    sends: list[Send] = []
    for i in range(0, len(items), BATCH_SIZE):
        chunk = [p.model_dump() for p in items[i : i + BATCH_SIZE]]
        sends.append(
            Send(
                "analyse_batch",
                {
                    "batch_postings": chunk,
                    "target_role": target_role,
                    "use_cache": use_cache,
                },
            )
        )
    return sends


def _batch_cache_path(target_role: str, batch_postings: list[JobPosting]) -> Path:
    payload = json.dumps(
        {
            "role": target_role,
            "items": [
                {"id": p.posting_id, "title": p.title, "desc": p.description}
                for p in batch_postings
            ],
        },
        sort_keys=True,
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
    return CACHE_DIR / "analysis" / f"{digest}.json"


def _is_daily_quota_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "daily" in msg or "per day" in msg or "quota exceeded" in msg


def _prepare_batch(
    batch_state: dict[str, Any],
) -> tuple[list[JobPosting], set[str], bool, Path, list[BaseMessage]]:
    """Parse batch inputs, compute cache path, and build prompt messages."""
    raw_items = batch_state.get("batch_postings") or []
    batch_postings = [
        p if isinstance(p, JobPosting) else JobPosting.model_validate(p) for p in raw_items
    ]
    target_role = str(batch_state.get("target_role") or "")
    use_cache = bool(batch_state.get("use_cache", True))
    valid_ids = {p.posting_id for p in batch_postings}
    cache_file = _batch_cache_path(target_role, batch_postings)

    records_text = "\n".join(
        f"- posting_id={p.posting_id!r} | title={p.title!r} | "
        f"description={p.description[:2500]!r}"
        for p in batch_postings
    )
    messages: list[BaseMessage] = [
        SystemMessage(content=ANALYSE_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Target role: {target_role}\n"
                f"<postings_data>\n{records_text}\n</postings_data>"
            )
        ),
    ]
    return batch_postings, valid_ids, use_cache, cache_file, messages


def _read_batch_cache(cache_file: Path, valid_ids: set[str]) -> list[BatchPostingResult] | None:
    if not cache_file.exists():
        return None
    try:
        logger.info("Analysis cache hit: %s", cache_file.name)
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        return [
            BatchPostingResult.model_validate(item)
            for item in cached
            if item.get("posting_id") in valid_ids
        ]
    except Exception as exc:
        logger.warning("Corrupted analysis cache %s (%s); re-running.", cache_file.name, exc)
        return None


def _write_batch_cache(cache_file: Path, results: list[BatchPostingResult]) -> None:
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(
        json.dumps([r.model_dump() for r in results], ensure_ascii=False),
        encoding="utf-8",
    )


async def analyse_batch_node(
    batch_state: dict[str, Any],
    *,
    llm: BaseChatModel | None = None,
) -> dict[str, Any]:
    """Asynchronously extract skills, relevance, seniority, and work mode for one batch."""
    batch_postings, valid_ids, use_cache, cache_file, messages = _prepare_batch(batch_state)
    if not batch_postings:
        return {"batch_results": []}

    if use_cache:
        cached = _read_batch_cache(cache_file, valid_ids)
        if cached is not None:
            return {"batch_results": cached}

    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            extraction = await ainvoke_structured(
                BatchExtraction,
                messages,
                temperature=EXTRACTION_TEMPERATURE,
                llm=llm,
                role="extraction",
            )
            filtered = [r for r in extraction.results if r.posting_id in valid_ids]
            if use_cache:
                _write_batch_cache(cache_file, filtered)
            return {"batch_results": filtered}
        except Exception as exc:
            last_exc = exc
            logger.warning("analyse_batch attempt %d/2 failed: %s", attempt + 1, exc)
            if attempt == 0 and not _is_daily_quota_error(exc):
                await asyncio.sleep(2.0)

    return {
        "batch_results": [],
        "errors": [f"analyse_batch failed for {len(batch_postings)} postings: {last_exc}"],
    }
