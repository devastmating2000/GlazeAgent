"""A tiny JSON-file store shared by the notes, tasks and contacts skills.

These three skills need the same thing: a small, human-readable, local
collection of records that survives restarts and that a user can open in a text
editor or sync with their own tooling. That is a JSON file, not a database.

Writes are atomic (write to a temporary file, then rename) so an interrupted
write cannot leave a truncated store behind, and every write is serialised
through an asyncio lock so two concurrent tool calls cannot clobber each other.
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from glaze.core.errors import ToolExecutionError
from glaze.core.types import new_id, utc_now
from glaze.core.utils.asyncio_utils import to_thread


class JsonStore:
    """An ordered collection of dict records persisted to one JSON file."""

    def __init__(self, path: Path, *, prefix: str = "rec") -> None:
        self.path = path
        self._prefix = prefix
        self._lock = asyncio.Lock()

    # -- reading ----------------------------------------------------------- #
    def _load_sync(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8") or "[]")
        except json.JSONDecodeError as exc:
            raise ToolExecutionError(
                f"{self.path} is corrupt and could not be parsed ({exc}). "
                "Move it aside to start fresh."
            ) from exc
        return data if isinstance(data, list) else []

    async def all(self) -> list[dict[str, Any]]:
        return await to_thread(self._load_sync)

    async def get(self, record_id: str) -> dict[str, Any] | None:
        records = await self.all()
        return next((r for r in records if r.get("id") == record_id), None)

    async def find(self, **criteria: Any) -> list[dict[str, Any]]:
        records = await self.all()
        return [
            record
            for record in records
            if all(record.get(key) == value for key, value in criteria.items())
        ]

    # -- writing ----------------------------------------------------------- #
    def _save_sync(self, records: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Atomic replace: a crash mid-write leaves the previous file intact.
        handle = tempfile.NamedTemporaryFile(  # noqa: SIM115 — closed by the `with` below
            "w", encoding="utf-8", dir=self.path.parent, delete=False, suffix=".tmp"
        )
        try:
            with handle:
                json.dump(records, handle, indent=2, ensure_ascii=False, default=str)
            os.replace(handle.name, self.path)
        except BaseException:
            Path(handle.name).unlink(missing_ok=True)
            raise

    async def save(self, records: list[dict[str, Any]]) -> None:
        async with self._lock:
            await to_thread(self._save_sync, records)

    async def add(self, record: dict[str, Any]) -> dict[str, Any]:
        """Insert a record, assigning an id and timestamps."""
        async with self._lock:
            records = await to_thread(self._load_sync)
            record.setdefault("id", new_id(self._prefix))
            record.setdefault("created_at", utc_now().isoformat())
            record["updated_at"] = utc_now().isoformat()
            records.append(record)
            await to_thread(self._save_sync, records)
        return record

    async def update(self, record_id: str, changes: dict[str, Any]) -> dict[str, Any]:
        async with self._lock:
            records = await to_thread(self._load_sync)
            for record in records:
                if record.get("id") == record_id:
                    record.update({k: v for k, v in changes.items() if v is not None})
                    record["updated_at"] = utc_now().isoformat()
                    await to_thread(self._save_sync, records)
                    return record
            raise ToolExecutionError(f"no record with id {record_id!r}")

    async def delete(self, record_id: str) -> bool:
        async with self._lock:
            records = await to_thread(self._load_sync)
            remaining = [r for r in records if r.get("id") != record_id]
            if len(remaining) == len(records):
                return False
            await to_thread(self._save_sync, remaining)
        return True

    async def count(self) -> int:
        return len(await self.all())


def match_text(record: dict[str, Any], query: str, fields: tuple[str, ...]) -> bool:
    """Case-insensitive substring match across the given fields."""
    needle = query.lower().strip()
    if not needle:
        return True
    for field in fields:
        value = record.get(field)
        if isinstance(value, str) and needle in value.lower():
            return True
        if isinstance(value, list) and any(needle in str(v).lower() for v in value):
            return True
    return False


def resolve_store_path(ctx: Any, settings: dict[str, Any], filename: str) -> Path:
    """Pick the store location: an explicit setting, else the Glaze data dir."""
    configured = settings.get("path")
    if configured:
        return Path(str(configured)).expanduser()
    if getattr(ctx, "config", None) is not None:
        return Path(ctx.config.paths.data_dir) / filename
    return ctx.ensure_data_dir() / filename


__all__ = ["JsonStore", "match_text", "resolve_store_path"]
