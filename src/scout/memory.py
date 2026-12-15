"""Durable async checkpointer (AsyncSqliteSaver) and user preference store (AsyncSqliteStore)."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import aiosqlite
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.serde.base import SerializerProtocol
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.store.base import BaseStore
from langgraph.store.sqlite import AsyncSqliteStore

from scout.config import PROJECT_ROOT
from scout.state import ScoutState

logger = logging.getLogger(__name__)

_DEFAULT_STORE_PATH = PROJECT_ROOT / "scout_memory.sqlite"
_DEFAULT_CHECKPOINT_PATH = PROJECT_ROOT / "scout_checkpoints.sqlite"


@asynccontextmanager
async def open_async_checkpointer(
    db_path: Path = _DEFAULT_CHECKPOINT_PATH,
    *,
    serde: SerializerProtocol | None = None,
) -> AsyncIterator[BaseCheckpointSaver]:
    """Open and initialize an AsyncSqliteSaver checkpointer for durable pause/resume."""
    async with aiosqlite.connect(str(db_path), isolation_level=None) as conn:
        saver = AsyncSqliteSaver(conn, serde=serde)
        await saver.setup()
        yield saver


@asynccontextmanager
async def open_async_store(
    db_path: Path = _DEFAULT_STORE_PATH,
) -> AsyncIterator[AsyncSqliteStore]:
    """Open and initialize an AsyncSqliteStore for cross-run user preferences."""
    async with aiosqlite.connect(str(db_path), isolation_level=None) as conn:
        store = AsyncSqliteStore(conn)
        await store.setup()
        yield store


def _clean_user_id(raw_id: str | None) -> str:
    cleaned = (raw_id or "").strip()
    return cleaned or "default"


async def aget_user_preferences(store: BaseStore | None, user_id: str | None) -> dict[str, Any]:
    """Read stored preferences dict for a user_id from AsyncSqliteStore."""
    if store is None:
        return {}
    uid = _clean_user_id(user_id)
    try:
        item = await store.aget(("preferences", uid), "profile")
        return dict(item.value) if item and isinstance(item.value, dict) else {}
    except Exception as exc:
        logger.warning("Failed to load preferences from AsyncSqliteStore: %s", exc)
        return {}


async def load_preferences_node(
    state: ScoutState,
    *,
    store: BaseStore | None = None,
) -> dict[str, Any]:
    """Load remembered currency and work_mode preferences for user_id."""
    prefs = await aget_user_preferences(store, state.get("user_id"))
    return {"preferences": prefs}


async def save_preferences_node(
    state: ScoutState,
    *,
    store: BaseStore | None = None,
) -> dict[str, Any]:
    """Persist user preferences and profile metadata for future runs."""
    if store is None:
        return {}

    req = state.get("request")
    if req is None or not req.is_supported:
        return {}

    uid = _clean_user_id(state.get("user_id"))
    existing = await aget_user_preferences(store, uid)
    updated = dict(existing)
    if req.currency:
        updated["currency"] = req.currency.strip().upper()
    if req.work_mode:
        updated["work_mode"] = req.work_mode.strip().lower()
    if req.role:
        updated["last_role"] = req.role
    if req.location:
        updated["last_location"] = req.location

    if updated and updated != existing:
        try:
            await store.aput(("preferences", uid), "profile", updated)
        except Exception as exc:
            logger.warning("Failed to save preferences to AsyncSqliteStore: %s", exc)
    return {}
