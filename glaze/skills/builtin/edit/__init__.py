"""Editing code: the tools that change files rather than describe them.

Everything here goes through :mod:`glaze.editing`, so every edit inherits the
same three properties:

* It is located by an anchor you have read, not by a line number that may have
  moved since you read it.
* An ambiguous anchor is an error with instructions, not a guess.
* It lands inside a change set with a rollback checkpoint, so ``edit.revert``
  reverses the whole thing later — including the parts you have forgotten about.

The distinction between `edit.replace` and `edit.apply` is worth knowing: the
first is one change, the second is a transaction. Use `apply` for anything that
must be consistent across files, because a rename applied to eight of nine call
sites is a broken tree.
"""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.types import Permission, RiskLevel
from glaze.core.utils.asyncio_utils import to_thread
from glaze.editing import (
    Applied,
    ChangeSet,
    ChangeSetError,
    Edit,
    EditError,
    EditKind,
)
from glaze.skills.base import Skill, SkillManifest
from glaze.tools.base import Tool, ToolArgs, ToolContext

#: Applied change sets, so a later turn can reverse one by id.
_APPLIED: dict[str, Applied] = {}
_HISTORY_LIMIT = 50

SKIP_DIRS = frozenset(
    {
        ".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv",
        ".tox", ".mypy_cache", ".pytest_cache", ".ruff_cache", "dist", "build",
        "out", "target", "vendor", "third_party",
    }
)

TEXT_SUFFIXES = frozenset(
    {
        ".py", ".pyi", ".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh", ".hxx",
        ".inl", ".ipp", ".js", ".mjs", ".jsx", ".ts", ".tsx", ".java", ".cs",
        ".go", ".rs", ".rb", ".php", ".swift", ".kt", ".m", ".mm", ".sh",
        ".lua", ".zig", ".sql", ".toml", ".yaml", ".yml", ".json", ".md",
        ".rst", ".txt", ".cfg", ".ini", ".cmake", ".mk",
    }
)


def _remember(applied: Applied) -> Applied:
    _APPLIED[applied.id] = applied
    for stale in list(_APPLIED)[:-_HISTORY_LIMIT]:
        _APPLIED.pop(stale, None)
    return applied


class _EditTool(Tool):
    tags = ("edit", "code", "refactor", "development")
    permissions = frozenset({Permission.FILESYSTEM_WRITE})
    risk = RiskLevel.MEDIUM
    #: Two edits racing on one file interleave into nonsense.
    parallel_safe = False

    def _changeset(self, label: str, ctx: ToolContext) -> ChangeSet:
        return ChangeSet(label, workspace=ctx.workspace, journal=ctx.journal)

    async def _run(self, changeset: ChangeSet, ctx: ToolContext, *, verify: bool) -> Applied:
        try:
            applied = await changeset.apply(verify=verify)
        except (ChangeSetError, EditError) as exc:
            raise ToolExecutionError(exc.message) from exc
        if ctx.working is not None:
            for change in applied.changes:
                ctx.working.add_artifact(
                    str(change.path), kind="edited file", description=applied.label
                )
        return _remember(applied)


class ReplaceTool(_EditTool):
    name = "replace"
    description = (
        "Replace a snippet in a file with new text. Find the target by pasting "
        "the exact code you read; the anchor must identify one place."
    )
    examples = (
        "change that function to return early",
        "fix the off-by-one in this loop",
    )

    class Args(ToolArgs):
        path: str
        find: str = Field(
            description="The exact text to replace, copied from what you read. "
            "Include enough surrounding lines to be unique."
        )
        replace: str = Field(description="What to put in its place.")
        occurrence: int | None = Field(
            default=None,
            ge=1,
            description="Which occurrence, when the snippet legitimately repeats.",
        )
        verify: bool = Field(
            default=True, description="Roll back if the file stops parsing."
        )

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        changeset = self._changeset(f"replace in {Path(args.path).name}", ctx)
        changeset.add(
            Edit(
                path=args.path,
                kind=EditKind.REPLACE,
                anchor=args.find,
                content=args.replace,
                occurrence=args.occurrence,
            )
        )
        applied = await self._run(changeset, ctx, verify=args.verify)
        return {**applied.to_dict(), "summary": applied.render()}


class InsertTool(_EditTool):
    name = "insert"
    description = (
        "Insert new code before or after an existing snippet. The inserted "
        "block is re-indented to match where it lands."
    )
    examples = ("add a null check before that call", "add an import at the top")

    class Args(ToolArgs):
        path: str
        anchor: str = Field(description="Existing text to insert relative to.")
        content: str
        position: str = Field(default="after", pattern="^(before|after)$")
        occurrence: int | None = Field(default=None, ge=1)
        verify: bool = True

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        changeset = self._changeset(f"insert into {Path(args.path).name}", ctx)
        changeset.add(
            Edit(
                path=args.path,
                kind=EditKind.INSERT_BEFORE if args.position == "before" else EditKind.INSERT_AFTER,
                anchor=args.anchor,
                content=args.content,
                occurrence=args.occurrence,
            )
        )
        applied = await self._run(changeset, ctx, verify=args.verify)
        return {**applied.to_dict(), "summary": applied.render()}


class DeleteTool(_EditTool):
    name = "delete"
    description = "Remove a block of code, identified by pasting it exactly."
    risk = RiskLevel.HIGH
    examples = ("remove that dead function", "delete the commented-out block")

    class Args(ToolArgs):
        path: str
        find: str = Field(description="The exact text to remove.")
        occurrence: int | None = Field(default=None, ge=1)
        verify: bool = True

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        changeset = self._changeset(f"delete from {Path(args.path).name}", ctx)
        changeset.add(
            Edit(
                path=args.path,
                kind=EditKind.DELETE,
                anchor=args.find,
                content="",
                occurrence=args.occurrence,
            )
        )
        applied = await self._run(changeset, ctx, verify=args.verify)
        return {**applied.to_dict(), "summary": applied.render()}


class CreateFileTool(_EditTool):
    name = "create"
    description = (
        "Create a new file with the given contents. Fails if it already exists, "
        "so nothing is silently overwritten."
    )
    examples = ("create a test file for this module",)

    class Args(ToolArgs):
        path: str
        content: str
        verify: bool = True

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        changeset = self._changeset(f"create {Path(args.path).name}", ctx)
        changeset.add(Edit(path=args.path, kind=EditKind.CREATE, content=args.content))
        applied = await self._run(changeset, ctx, verify=args.verify)
        return {**applied.to_dict(), "summary": applied.render()}


class AppendTool(_EditTool):
    name = "append"
    description = "Add text to the end of a file, creating it if it does not exist."
    risk = RiskLevel.LOW

    class Args(ToolArgs):
        path: str
        content: str

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        changeset = self._changeset(f"append to {Path(args.path).name}", ctx)
        changeset.add(Edit(path=args.path, kind=EditKind.APPEND, content=args.content))
        applied = await self._run(changeset, ctx, verify=False)
        return {**applied.to_dict(), "summary": applied.render()}


class _BatchArgs(ToolArgs):
    label: str = Field(
        default="edit",
        description="What this change is, in a few words. Shown when reverting.",
    )
    edits: list[dict[str, Any]] = Field(
        description="Each: {path, kind, anchor, content, occurrence}. "
        "kind is replace | insert_before | insert_after | delete | create | append.",
    )
    verify: bool = True


class PreviewTool(_EditTool):
    name = "preview"
    description = (
        "Show the diff a set of edits would produce, without writing anything. "
        "Reports every problem at once rather than stopping at the first."
    )
    risk = RiskLevel.SAFE
    permissions = frozenset({Permission.FILESYSTEM_READ})
    parallel_safe = True
    examples = ("show me what that change would look like first",)

    args_model = _BatchArgs

    async def execute(self, args: _BatchArgs, ctx: ToolContext) -> dict[str, Any]:
        changeset = self._changeset(args.label, ctx)
        changeset.extend(_parse_edits(args.edits))
        preview = await changeset.preview()
        return {**preview.to_dict(), "summary": preview.render()}


class ApplyTool(_EditTool):
    name = "apply"
    description = (
        "Apply several edits as one transaction: all of them land, or none do. "
        "Use this for anything that must stay consistent across files."
    )
    risk = RiskLevel.HIGH
    examples = ("rename that across the codebase", "apply this refactor")

    args_model = _BatchArgs

    async def execute(self, args: _BatchArgs, ctx: ToolContext) -> dict[str, Any]:
        changeset = self._changeset(args.label, ctx)
        changeset.extend(_parse_edits(args.edits))
        applied = await self._run(changeset, ctx, verify=args.verify)
        return {**applied.to_dict(), "summary": applied.render()}


class RenameSymbolTool(_EditTool):
    name = "rename_symbol"
    description = (
        "Rename an identifier across a tree, matching whole words only. Textual, "
        "so preview it first — it cannot tell two same-named symbols apart."
    )
    risk = RiskLevel.HIGH
    timeout = 300.0
    examples = ("rename that function everywhere", "rename this variable")

    class Args(ToolArgs):
        old: str = Field(min_length=2, description="The current identifier.")
        new: str = Field(min_length=1, description="What to call it.")
        directory: str = Field(default=".")
        suffixes: list[str] = Field(
            default_factory=list,
            description="Limit to these file extensions, e.g. ['.py']. "
            "Defaults to the common source types.",
        )
        preview_only: bool = Field(
            default=True,
            description="Show the diff without writing. Set false once it looks right.",
        )

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        if not re.fullmatch(r"[A-Za-z_][\w:]*", args.old):
            raise ToolExecutionError(
                f"{args.old!r} is not an identifier — use edit.apply for free-text changes"
            )
        root = ctx.resolve_path(args.directory)
        if not await to_thread(root.exists):
            raise ToolExecutionError(f"no such path: {root}")

        wanted = {s.lower() if s.startswith(".") else f".{s.lower()}" for s in args.suffixes}
        pattern = re.compile(rf"\b{re.escape(args.old)}\b")

        def _scan() -> list[tuple[Path, int]]:
            hits: list[tuple[Path, int]] = []
            for path in _walk(root, wanted or TEXT_SUFFIXES):
                try:
                    text = path.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    continue
                count = len(pattern.findall(text))
                if count:
                    hits.append((path, count))
            return hits

        hits = await to_thread(_scan)
        if not hits:
            raise ToolExecutionError(
                f"{args.old!r} does not appear as a whole word under {root}"
            )

        changeset = self._changeset(f"rename {args.old} → {args.new}", ctx)
        for path, _count in hits:
            text = await to_thread(lambda p=path: p.read_text(encoding="utf-8"))
            changeset.add(
                Edit(
                    path=str(path),
                    kind=EditKind.REPLACE,
                    anchor=text,
                    content=pattern.sub(args.new, text),
                )
            )

        total = sum(count for _, count in hits)
        if args.preview_only:
            preview = await changeset.preview()
            return {
                **preview.to_dict(),
                "occurrences": total,
                "summary": (
                    f"{total} occurrence(s) of {args.old!r} in {len(hits)} file(s). "
                    "Nothing written — set preview_only=false to apply.\n\n"
                    + preview.render()
                ),
            }

        applied = await self._run(changeset, ctx, verify=True)
        return {
            **applied.to_dict(),
            "occurrences": total,
            "summary": f"Renamed {total} occurrence(s).\n" + applied.render(),
        }


class RevertTool(_EditTool):
    name = "revert"
    description = (
        "Reverse an applied change set in full, restoring every file it touched "
        "from the snapshots taken before it was written."
    )
    risk = RiskLevel.HIGH
    permissions = frozenset({Permission.FILESYSTEM_WRITE})
    examples = ("undo that refactor", "put those files back")

    class Args(ToolArgs):
        id: str = Field(default="", description="Change set id; empty reverts the most recent.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        if ctx.journal is None:
            raise ToolExecutionError(
                "rollback is switched off — set agent.rollback: true to make edits reversible"
            )
        if not _APPLIED:
            raise ToolExecutionError("no change sets have been applied in this session")

        applied = _APPLIED.get(args.id) if args.id else list(_APPLIED.values())[-1]
        if applied is None:
            raise ToolExecutionError(
                f"unknown change set {args.id!r} — use edit.history to list them"
            )
        undone = await ctx.journal.rollback_to(applied.checkpoint)
        _APPLIED.pop(applied.id, None)
        return (
            f"Reverted '{applied.label}' — {len(undone)} file(s) restored:\n"
            + "\n".join(f"  {item}" for item in undone)
        )


class HistoryTool(_EditTool):
    name = "history"
    description = "List the change sets applied this session and which are still reversible."
    risk = RiskLevel.SAFE
    permissions = frozenset()
    parallel_safe = True

    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> dict[str, Any]:
        entries = list(_APPLIED.values())
        return {
            "count": len(entries),
            "changesets": [entry.to_dict() for entry in entries],
            "summary": "\n".join(
                f"{entry.id}  {entry.label}  ({len(entry.changes)} file(s))" for entry in entries
            )
            or "No edits applied yet in this session.",
        }


def _parse_edits(raw: Sequence[dict[str, Any]]) -> list[Edit]:
    if not raw:
        raise ToolExecutionError("no edits given")
    edits: list[Edit] = []
    for index, item in enumerate(raw, start=1):
        try:
            edits.append(Edit.from_dict(item))
        except (EditError, ValueError) as exc:
            raise ToolExecutionError(f"edit {index}: {exc}") from exc
    return edits


def _walk(root: Path, suffixes: frozenset[str] | set[str]):
    if root.is_file():
        yield root
        return
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
        for filename in filenames:
            path = Path(dirpath) / filename
            if path.suffix.lower() in suffixes:
                yield path


class EditSkill(Skill):
    """Change code: anchored, atomic and reversible."""

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="edit",
            description="Modify source files by anchored snippet rather than line "
            "number, as atomic change sets that can be reverted whole.",
            version="1.0.0",
            permissions=frozenset({Permission.FILESYSTEM_WRITE}),
            examples=(
                "fix that off-by-one",
                "add a null check before the call",
                "rename this function everywhere",
                "undo that refactor",
            ),
            tags=("code", "edit", "refactor", "development"),
            builtin=True,
        )

    def build_tools(self) -> Sequence[Tool]:
        return [
            ReplaceTool(),
            InsertTool(),
            DeleteTool(),
            CreateFileTool(),
            AppendTool(),
            PreviewTool(),
            ApplyTool(),
            RenameSymbolTool(),
            RevertTool(),
            HistoryTool(),
        ]


SKILL = EditSkill()

__all__ = ["SKILL", "TEXT_SUFFIXES", "EditSkill"]
