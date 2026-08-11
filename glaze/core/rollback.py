"""Rollback: undoing what the agent did.

Confirmation prompts stop the obviously destructive action.  They do nothing
about the action that looked fine and turned out wrong — the tidy-up that moved
the wrong folder, the rewrite that clobbered a file the user had not saved.

The journal is the answer.  Anything mutating takes a snapshot first; the
snapshot is a real copy in a real directory, so undo is a file move and not a
replay of the agent's reasoning.  Entries are ordered, so "undo the last three
things" and "roll back to before you started" are both a single call.

Snapshots are capped by count *and* by total bytes: a journal that fills the
disk defending against data loss has caused the problem it exists to prevent.
"""

from __future__ import annotations

import shutil
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from glaze.core.errors import GlazeError
from glaze.core.types import JSONObject, new_id, utc_now
from glaze.core.utils.asyncio_utils import to_thread
from glaze.observability.logging import get_logger

_log = get_logger("core.rollback")

UndoFn = Callable[[], Awaitable[None] | None]

#: Files larger than this are journalled as "not recoverable" rather than copied.
MAX_SNAPSHOT_BYTES = 64 * 1024 * 1024


class RollbackError(GlazeError):
    code = "rollback_failed"


@dataclass(slots=True)
class UndoEntry:
    """One reversible action."""

    description: str
    id: str = field(default_factory=lambda: new_id("undo"))
    tool: str | None = None
    kind: str = "action"
    at: datetime = field(default_factory=utc_now)
    #: Backing snapshot on disk, if any — kept for reporting and cleanup.
    snapshot: Path | None = None
    target: Path | None = None
    size: int = 0
    undone: bool = False
    _undo: UndoFn | None = None

    @property
    def reversible(self) -> bool:
        return self._undo is not None and not self.undone

    def render(self) -> str:
        state = "undone" if self.undone else ("reversible" if self.reversible else "permanent")
        stamp = self.at.astimezone().strftime("%H:%M:%S")
        origin = f" [{self.tool}]" if self.tool else ""
        return f"{stamp}{origin} {self.description} ({state})"

    def to_dict(self) -> JSONObject:
        return {
            "id": self.id,
            "description": self.description,
            "tool": self.tool,
            "kind": self.kind,
            "at": self.at.isoformat(),
            "target": str(self.target) if self.target else None,
            "reversible": self.reversible,
            "undone": self.undone,
            "size": self.size,
        }


class RollbackJournal:
    """An ordered, bounded log of undoable actions."""

    def __init__(
        self,
        directory: Path | str,
        *,
        limit: int = 100,
        max_bytes: int = 512 * 1024 * 1024,
    ) -> None:
        self.directory = Path(directory).expanduser()
        self.limit = limit
        self.max_bytes = max_bytes
        self._entries: list[UndoEntry] = []
        self._checkpoints: dict[str, int] = {}

    # -- recording ---------------------------------------------------------- #
    def record(
        self,
        description: str,
        undo: UndoFn | None = None,
        *,
        tool: str | None = None,
        kind: str = "action",
        target: Path | str | None = None,
    ) -> UndoEntry:
        """Log an action, with an optional way to reverse it.

        Actions with no ``undo`` are still worth logging: "what did you just do
        to my machine?" is a question the journal should be able to answer even
        when the answer is "that one cannot be taken back".
        """
        entry = UndoEntry(
            description=description,
            tool=tool,
            kind=kind,
            target=Path(target) if target else None,
            _undo=undo,
        )
        self._entries.append(entry)
        self._prune()
        return entry

    async def snapshot_file(
        self,
        path: Path | str,
        *,
        tool: str | None = None,
        description: str | None = None,
    ) -> UndoEntry:
        """Copy a file aside so a later mutation can be reversed.

        Call this *before* writing, moving or deleting.  A path that does not
        exist yet is journalled as a creation, whose undo is deletion — which is
        what makes "undo" work for a file the agent created.
        """
        target = Path(path).expanduser()
        exists = await to_thread(target.exists)

        if not exists:
            async def _remove() -> None:
                await to_thread(_unlink_quietly, target)

            return self.record(
                description or f"created {target}",
                _remove,
                tool=tool,
                kind="create",
                target=target,
            )

        if await to_thread(target.is_dir):
            return self.record(
                description or f"modified directory {target}",
                None,
                tool=tool,
                kind="directory",
                target=target,
            )

        size = await to_thread(lambda: target.stat().st_size)
        if size > MAX_SNAPSHOT_BYTES:
            return self.record(
                description or f"modified {target} (too large to snapshot)",
                None,
                tool=tool,
                kind="modify",
                target=target,
            )

        entry_id = new_id("undo")
        snapshot = self.directory / entry_id[-8:] / target.name
        await to_thread(_copy_aside, target, snapshot)

        async def _restore() -> None:
            await to_thread(_restore_file, snapshot, target)

        entry = self.record(
            description or f"modified {target}",
            _restore,
            tool=tool,
            kind="modify",
            target=target,
        )
        entry.id = entry_id
        entry.snapshot = snapshot
        entry.size = size
        await self._enforce_budget()
        return entry

    # -- undoing ------------------------------------------------------------ #
    async def undo_last(self, count: int = 1) -> list[str]:
        """Reverse the most recent ``count`` reversible actions, newest first."""
        done: list[str] = []
        for entry in reversed(self._entries):
            if len(done) >= count:
                break
            if not entry.reversible:
                continue
            done.append(await self.undo_entry(entry))
        if not done:
            raise RollbackError("nothing to undo")
        return done

    async def undo_entry(self, entry: UndoEntry | str) -> str:
        target = self._resolve(entry)
        if target.undone:
            raise RollbackError(f"already undone: {target.description}")
        if target._undo is None:
            raise RollbackError(f"not reversible: {target.description}")
        try:
            result = target._undo()
            if result is not None:
                await result
        except Exception as exc:
            raise RollbackError(f"could not undo {target.description}: {exc}") from exc
        target.undone = True
        _log.info("undid action", extra={"action": target.description, "tool": target.tool})
        return target.description

    # -- checkpoints --------------------------------------------------------- #
    def checkpoint(self, label: str) -> str:
        """Mark the current position so a whole sequence can be rolled back."""
        self._checkpoints[label] = len(self._entries)
        return label

    async def rollback_to(self, label: str) -> list[str]:
        """Undo everything recorded after ``label``, newest first."""
        if label not in self._checkpoints:
            raise RollbackError(f"unknown checkpoint {label!r}")
        index = self._checkpoints[label]
        undone: list[str] = []
        for entry in reversed(self._entries[index:]):
            if entry.reversible:
                undone.append(await self.undo_entry(entry))
        return undone

    # -- inspection ----------------------------------------------------------- #
    def entries(self, *, limit: int = 50, reversible_only: bool = False) -> list[UndoEntry]:
        items = [e for e in self._entries if e.reversible] if reversible_only else self._entries
        return list(reversed(items[-limit:]))

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def bytes_held(self) -> int:
        return sum(e.size for e in self._entries if e.snapshot and not e.undone)

    def render(self, *, limit: int = 20) -> str:
        recent = self.entries(limit=limit)
        if not recent:
            return "Nothing recorded."
        return "\n".join(entry.render() for entry in recent)

    def to_dict(self) -> JSONObject:
        return {
            "count": len(self._entries),
            "bytes_held": self.bytes_held,
            "entries": [entry.to_dict() for entry in self.entries()],
        }

    # -- housekeeping --------------------------------------------------------- #
    async def purge(self, *, keep: int = 0) -> int:
        """Delete snapshots, keeping the newest ``keep`` entries."""
        removed = 0
        victims = self._entries[: max(0, len(self._entries) - keep)]
        for entry in victims:
            if entry.snapshot is not None:
                await to_thread(shutil.rmtree, entry.snapshot.parent, ignore_errors=True)
                entry.snapshot = None
                entry._undo = None
                removed += 1
        self._entries = self._entries[-keep:] if keep else []
        self._checkpoints.clear()
        return removed

    def _prune(self) -> None:
        overflow = len(self._entries) - self.limit
        if overflow <= 0:
            return
        for entry in self._entries[:overflow]:
            if entry.snapshot is not None:
                shutil.rmtree(entry.snapshot.parent, ignore_errors=True)
        self._entries = self._entries[overflow:]
        self._checkpoints = {
            label: max(0, index - overflow) for label, index in self._checkpoints.items()
        }

    async def _enforce_budget(self) -> None:
        """Drop the oldest snapshots once the journal exceeds its byte budget."""
        for entry in self._entries:
            if self.bytes_held <= self.max_bytes:
                return
            if entry.snapshot is None or entry.undone:
                continue
            await to_thread(shutil.rmtree, entry.snapshot.parent, ignore_errors=True)
            entry.snapshot = None
            entry._undo = None
            entry.size = 0

    def _resolve(self, entry: UndoEntry | str) -> UndoEntry:
        if isinstance(entry, UndoEntry):
            return entry
        found = next((e for e in self._entries if e.id == entry), None)
        if found is None:
            raise RollbackError(f"unknown undo entry {entry!r}")
        return found


class NullRollbackJournal(RollbackJournal):
    """Records nothing. Used when rollback is switched off in config."""

    def __init__(self) -> None:
        super().__init__(Path("."), limit=0)

    def record(self, description: str, undo: UndoFn | None = None, **kwargs: Any) -> UndoEntry:
        return UndoEntry(description=description)

    async def snapshot_file(self, path: Path | str, **kwargs: Any) -> UndoEntry:
        return UndoEntry(description=str(path))


def _copy_aside(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def _restore_file(snapshot: Path, target: Path) -> None:
    if not snapshot.exists():
        raise FileNotFoundError(f"snapshot missing: {snapshot}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(snapshot, target)


def _unlink_quietly(target: Path) -> None:
    if target.is_dir():
        shutil.rmtree(target, ignore_errors=True)
    else:
        target.unlink(missing_ok=True)


def summarise(entries: Sequence[UndoEntry]) -> str:
    """One line per distinct tool, for a confirmation prompt."""
    by_tool: dict[str, int] = {}
    for entry in entries:
        by_tool[entry.tool or "agent"] = by_tool.get(entry.tool or "agent", 0) + 1
    return ", ".join(f"{tool} ×{count}" for tool, count in sorted(by_tool.items()))


__all__ = [
    "MAX_SNAPSHOT_BYTES",
    "NullRollbackJournal",
    "RollbackError",
    "RollbackJournal",
    "UndoEntry",
    "summarise",
]
