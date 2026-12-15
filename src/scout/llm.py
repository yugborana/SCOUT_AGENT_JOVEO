"""Async LLM client factory with rate limiting and cross-provider fallback support.

Groq handles reasoning/assessment/planning/brief writing; Gemini handles
high-volume batch extraction. Each role can fall back to the other provider
if credentials are present.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from typing import TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from pydantic import BaseModel

from scout.config import (
    ASSESSMENT_TEMPERATURE,
    EXTRACTION_MODEL,
    EXTRACTION_TEMPERATURE,
    GROQ_RPM,
    HTTP_TIMEOUT_SECONDS,
    REASONING_MODEL,
)

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class _AsyncRateLimiter:
    """Thread-safe and event-loop-safe async rate limiter using slot reservation."""

    def __init__(self, rpm: int) -> None:
        self._min_interval = 60.0 / max(rpm, 1)
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    async def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            scheduled = max(now, self._next_allowed)
            self._next_allowed = scheduled + self._min_interval
            delay = scheduled - now
        if delay > 0:
            await asyncio.sleep(delay)


_ASYNC_GROQ_LIMITER = _AsyncRateLimiter(GROQ_RPM)
_ASYNC_GEMINI_LIMITER = _AsyncRateLimiter(15)


async def wait_for_provider(role: str = "reasoning") -> None:
    """Respect free-tier RPM budgets before calling an LLM provider."""
    if role == "extraction":
        await _ASYNC_GEMINI_LIMITER.wait()
    else:
        await _ASYNC_GROQ_LIMITER.wait()


def get_reasoning_llm(
    temperature: float = ASSESSMENT_TEMPERATURE,
    *,
    use_fallback: bool = True,
) -> BaseChatModel:
    """Return the primary reasoning LLM (Groq) with Gemini fallback if configured."""
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    google_key = os.getenv("GOOGLE_API_KEY", "").strip()

    primary: BaseChatModel | None = None
    fallback: BaseChatModel | None = None

    if groq_key:
        from langchain_groq import ChatGroq

        primary = ChatGroq(
            model=REASONING_MODEL,
            temperature=temperature,
            timeout=HTTP_TIMEOUT_SECONDS,
        )
    if google_key:
        from langchain_google_genai import ChatGoogleGenerativeAI

        fallback = ChatGoogleGenerativeAI(
            model=EXTRACTION_MODEL,
            temperature=temperature,
            timeout=HTTP_TIMEOUT_SECONDS,
        )

    if primary and fallback and use_fallback:
        return primary.with_fallbacks([fallback])
    if primary:
        return primary
    if fallback:
        logger.warning("GROQ_API_KEY not set; using Gemini as reasoning model.")
        return fallback
    raise RuntimeError("No LLM API keys found. Set GROQ_API_KEY or GOOGLE_API_KEY in .env.")


def get_extraction_llm(
    temperature: float = EXTRACTION_TEMPERATURE,
    *,
    use_fallback: bool = True,
) -> BaseChatModel:
    """Return the bulk extraction LLM (Gemini Flash-Lite) with Groq fallback."""
    google_key = os.getenv("GOOGLE_API_KEY", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()

    primary: BaseChatModel | None = None
    fallback: BaseChatModel | None = None

    if google_key:
        from langchain_google_genai import ChatGoogleGenerativeAI

        primary = ChatGoogleGenerativeAI(
            model=EXTRACTION_MODEL,
            temperature=temperature,
            timeout=HTTP_TIMEOUT_SECONDS,
        )
    if groq_key:
        from langchain_groq import ChatGroq

        fallback = ChatGroq(
            model=REASONING_MODEL,
            temperature=temperature,
            timeout=HTTP_TIMEOUT_SECONDS,
        )

    if primary and fallback and use_fallback:
        return primary.with_fallbacks([fallback])
    if primary:
        return primary
    if fallback:
        logger.warning("GOOGLE_API_KEY not set; using Groq for extraction.")
        return fallback
    raise RuntimeError("No LLM API keys found. Set GOOGLE_API_KEY or GROQ_API_KEY in .env.")


async def ainvoke_structured(
    schema: type[T],
    messages: list[BaseMessage],
    temperature: float = ASSESSMENT_TEMPERATURE,
    llm: BaseChatModel | None = None,
    *,
    role: str = "reasoning",
) -> T:
    """Asynchronously invoke an LLM with Pydantic structured output and rate limiting."""
    if llm is not None:
        model = llm
    elif role == "extraction":
        await wait_for_provider("extraction")
        model = get_extraction_llm(temperature=temperature)
    else:
        await wait_for_provider("reasoning")
        model = get_reasoning_llm(temperature=temperature)

    structured = model.with_structured_output(schema)
    result = await structured.ainvoke(messages)
    if isinstance(result, schema):
        return result
    return schema.model_validate(result)
