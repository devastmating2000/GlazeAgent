"""Change sets: several edits that land together or not at all.

A refactor is never one edit. Rename a function and you touch its definition,
its declaration and nine call sites; apply those one at a time and any failure
in the middle leaves the tree in a state that compiles nowhere and that nobody
asked for. Half-applied is strictly worse than not applied, because the user
now has to work out which half.

So a :class:`ChangeSet` is a transaction:

* **Validate everything first.** Every anchor is resolved against the real file
  contents before a single byte is written. An unresolvable anchor in edit nine
  stops edit one.
* **Snapshot, then write.** Every touched file goes into the rollback journal
  under one checkpoint, so the whole set reverses with a single call — an hour
  later, from a different conversation.
* **Verify, then keep.** Where the language can be checked cheaply, a change set
  that breaks the syntax of a file it touched is rolled back automatically. The
  agent finds out immediately rather than three tool calls later.

Edits to the same file apply in sequence against the *evolving* buffer, so each
anchor resolves against what the previous edits produced. That is what makes
"replace this, then insert after that" behave the way it reads.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from glaze.core.errors import GlazeError
from glaze.core.types import JSONObject, new_id, utc_now
from glaze.core.utils.asyncio_utils import to_thread
from glaze.core.utils.text import truncate
from glaze.editing.patch import (
    Edit,
    EditError,
    EditKind,
    apply_edit,
    diff_stats,
    unified_diff,
)
from glaze.observability.logging import get_logger

_log = get_logger("editing.changeset")


class ChangeSetError(GlazeError):
    code = "changeset_failed"


@dataclass(slots=True)
class FileChange:
    """What one file looks like before and after."""

    path: Path
    before: str
    after: str
    created: bool = False
    edits: int = 1

    @property
    def changed(self) -> bool:
        return self.before != self.after

    def diff(self, *, context: int = 3) -> str:
        return unified_diff(str(self.path), self.before, self.after, context=context)

    def stats(self) -> dict[str, Any]:
        return diff_stats(self.before, self.after)

    def to_dict(self) -> JSONObject:
        return {
            "path": str(self.path),
            "created": self.created,
            "edits": self.edits,
            **self.stats(),
        }


@dataclass(slots=True)
class Preview:
    """The result of staging a change set without applying it."""

    label: str
    changes: list[FileChange] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    @property
    def files(self) -> int:
        return sum(1 for change in self.changes if change.changed or change.created)

    def stats(self) -> dict[str, int]:
        added = removed = 0
        for change in self.changes:
            counts = change.stats()
            added += counts["added"]
            removed += counts["removed"]
        return {"files": self.files, "added": added, "removed": removed}

    def render(self, *, context: int = 3, max_chars: int = 20_000) -> str:
        if self.problems:
            return "This change set cannot be applied:\n" + "\n".join(
                f"  - {problem}" for problem in self.problems
            )
        counts = self.stats()
        header = (
            f"{self.label}: {counts['files']} file(s), "
            f"+{counts['added']} −{counts['removed']}"
        )
        body = "\n".join(change.diff(context=context) for change in self.changes if change.changed)
        return truncate(f"{header}\n\n{body}", max_chars)

    def to_dict(self) -> JSONObject:
        return {
            "label": self.label,
            "ok": self.ok,
            "problems": self.problems,
            **self.stats(),
            "changes": [change.to_dict() for change in self.changes],
        }


@dataclass(slots=True)
class Applied:
    """What actually happened when a change set was written."""

    id: str
    label: str
    checkpoint: str
    changes: list[FileChange] = field(default_factory=list)
    verified: bool = True
    warnings: list[str] = field(default_factory=list)
    at: Any = field(default_factory=utc_now)

    def to_dict(self) -> JSONObject:
        return {
            "id": self.id,
            "label": self.label,
            "checkpoint": self.checkpoint,
            "files": [str(change.path) for change in self.changes],
            "verified": self.verified,
            "warnings": self.warnings,
            "at": self.at.isoformat(),
        }

    def render(self) -> str:
        counts = Preview(self.label, self.changes).stats()
        lines = [
            f"Applied {self.label}: {counts['files']} file(s), "
            f"+{counts['added']} −{counts['removed']}"
        ]
        lines += [f"  {change.path}" for change in self.changes]
        if self.warnings:
            lines.append("")
            lines += [f"  warning: {warning}" for warning in self.warnings]
        lines.append("")
        lines.append(f"Reverse the whole set with edit.revert {self.id}.")
        return "\n".join(lines)


class ChangeSet:
    """A staged, atomically-applied group of edits."""

    def __init__(
        self,
        label: str,
        *,
        workspace: Path | str = ".",
        journal: Any = None,
    ) -> None:
        self.label = label or "edit"
        self.id = new_id("cs")
        self.workspace = Path(workspace)
        self.journal = journal
        self._edits: list[Edit] = []

    # -- staging ------------------------------------------------------------ #
    def add(self, edit: Edit) -> ChangeSet:
        self._edits.append(edit.validate())
        return self

    def extend(self, edits: Iterable[Edit]) -> ChangeSet:
        for edit in edits:
            self.add(edit)
        return self

    def __len__(self) -> int:
        return len(self._edits)

    @property
    def paths(self) -> list[Path]:
        seen: list[Path] = []
        for edit in self._edits:
            path = self._resolve(edit.path)
            if path not in seen:
                seen.append(path)
        return seen

    def _resolve(self, path: str) -> Path:
        candidate = Path(path).expanduser()
        return candidate if candidate.is_absolute() else (self.workspace / candidate).resolve()

    # -- preview ------------------------------------------------------------- #
    async def preview(self) -> Preview:
        """Apply every edit in memory and report what would change.

        Never writes.  Collects *all* problems rather than stopping at the
        first, because a model that gets one failure at a time takes one round
        trip per mistake.
        """
        preview = Preview(label=self.label)
        if not self._edits:
            preview.problems.append("the change set is empty")
            return preview

        buffers: dict[Path, str] = {}
        originals: dict[Path, str] = {}
        created: set[Path] = set()
        counts: dict[Path, int] = {}

        for index, edit in enumerate(self._edits, start=1):
            path = self._resolve(edit.path)
            if path not in buffers:
                exists = await to_thread(path.is_file)
                if edit.kind is EditKind.CREATE and exists:
                    preview.problems.append(
                        f"edit {index}: {path} already exists — use replace, or "
                        "delete it first if you meant to start over"
                    )
                    continue
                if not exists and edit.kind not in {EditKind.CREATE, EditKind.APPEND}:
                    preview.problems.append(f"edit {index}: no such file: {path}")
                    continue
                text = await to_thread(_read, path) if exists else ""
                buffers[path] = text
                originals[path] = text
                if not exists:
                    created.add(path)

            try:
                buffers[path] = apply_edit(buffers[path], edit)
                counts[path] = counts.get(path, 0) + 1
            except EditError as exc:
                preview.problems.append(f"edit {index} ({edit.describe()}): {exc.message}")

        preview.changes = [
            FileChange(
                path=path,
                before=originals[path],
                after=text,
                created=path in created,
                edits=counts.get(path, 0),
            )
            for path, text in buffers.items()
        ]
        return preview

    # -- apply ---------------------------------------------------------------- #
    async def apply(self, *, verify: bool = True) -> Applied:
        """Write the change set, or write nothing.

        ``verify`` syntax-checks the languages that can be checked cheaply and
        rolls the whole set back if one of the touched files stopped parsing.
        """
        preview = await self.preview()
        if not preview.ok:
            raise ChangeSetError(
                "change set not applied — nothing was written:\n"
                + "\n".join(f"  - {problem}" for problem in preview.problems),
                details={"problems": preview.problems},
            )

        touched = [change for change in preview.changes if change.changed or change.created]
        if not touched:
            raise ChangeSetError("the edits produced no change")

        checkpoint = f"{self.label}:{self.id}"
        if self.journal is not None:
            self.journal.checkpoint(checkpoint)
            for change in touched:
                await self.journal.snapshot_file(
                    change.path,
                    tool="edit",
                    description=f"{self.label} — {change.path.name}",
                )

        written: list[FileChange] = []
        try:
            for change in touched:
                await to_thread(_write, change.path, change.after)
                written.append(change)
        except OSError as exc:
            await self._rollback(checkpoint)
            raise ChangeSetError(
                f"writing {exc.filename or '?'} failed ({exc.strerror}); "
                f"the {len(written)} file(s) already written were rolled back"
            ) from exc

        applied = Applied(
            id=self.id, label=self.label, checkpoint=checkpoint, changes=written
        )

        if verify:
            broken = await _verify(written)
            if broken:
                await self._rollback(checkpoint)
                raise ChangeSetError(
                    "the change set broke a file and was rolled back:\n"
                    + "\n".join(f"  - {problem}" for problem in broken),
                    details={"problems": broken},
                )

        _log.info(
            "change set applied",
            extra={"label": self.label, "files": len(written), "id": self.id},
        )
        return applied

    async def _rollback(self, checkpoint: str) -> None:
        if self.journal is None:
            _log.warning(
                "cannot roll back — no journal is configured",
                extra={"label": self.label},
            )
            return
        try:
            await self.journal.rollback_to(checkpoint)
        except Exception as exc:  # noqa: BLE001 - the original error is the story
            _log.error("rollback failed", extra={"error": str(exc)})

    def to_dict(self) -> JSONObject:
        return {
            "id": self.id,
            "label": self.label,
            "edits": [edit.to_dict() for edit in self._edits],
        }


# --------------------------------------------------------------------------- #
# Verification
# --------------------------------------------------------------------------- #
async def _verify(changes: Sequence[FileChange]) -> list[str]:
    """Syntax-check what can be checked cheaply and offline.

    Only languages with a parser already in the standard library are checked.
    Shelling out to a compiler here would make every edit slow and would fail
    for reasons unrelated to the edit — a missing header is not this change
    set's fault.
    """
    problems: list[str] = []
    for change in changes:
        if change.path.suffix not in {".py", ".pyi"}:
            continue
        # A file that was already broken is not made worse by this edit.
        if change.before.strip() and not _parses(change.before):
            continue
        error = await to_thread(_python_error, change.after)
        if error:
            problems.append(f"{change.path}: {error}")
    return problems


def _parses(text: str) -> bool:
    try:
        ast.parse(text)
    except SyntaxError:
        return False
    return True


def _python_error(text: str) -> str | None:
    try:
        ast.parse(text)
    except SyntaxError as exc:
        return f"line {exc.lineno}: {exc.msg}"
    return None


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


__all__ = ["Applied", "ChangeSet", "ChangeSetError", "FileChange", "Preview"]
