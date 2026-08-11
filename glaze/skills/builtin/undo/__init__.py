"""Undo: taking back what the assistant just did.

Confirmation prompts guard the action that *looks* dangerous.  This guards the
one that looked fine and was not — the tidy-up that moved the wrong folder, the
rewrite that clobbered unsaved work.

The tools read the rollback journal that mutating tools write to; nothing here
reconstructs anything by reasoning about it.  If a snapshot exists, undo is a
file copy.  If it does not, these tools say so plainly rather than pretending.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.types import Permission, RiskLevel
from glaze.skills.base import Skill, SkillManifest
from glaze.tools.base import Tool, ToolArgs, ToolContext


class _UndoTool(Tool):
    tags = ("undo", "safety", "history")

    @staticmethod
    def _journal(ctx: ToolContext) -> Any:
        if ctx.journal is None:
            raise ToolExecutionError(
                "rollback is switched off — set agent.rollback: true to record undo history"
            )
        return ctx.journal


class ListUndoTool(_UndoTool):
    name = "list"
    description = (
        "Show what the assistant has changed recently and which of those changes "
        "can still be reversed."
    )
    risk = RiskLevel.SAFE
    examples = ("what did you just change?", "can you undo that?")

    class Args(ToolArgs):
        limit: int = Field(default=20, ge=1, le=200)
        reversible_only: bool = False

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        journal = self._journal(ctx)
        entries = journal.entries(limit=args.limit, reversible_only=args.reversible_only)
        return {
            "count": len(entries),
            "held_bytes": journal.bytes_held,
            "entries": [entry.to_dict() for entry in entries],
            "summary": "\n".join(entry.render() for entry in entries) or "Nothing recorded.",
        }


class RevertTool(_UndoTool):
    name = "revert"
    description = (
        "Undo the most recent reversible changes, newest first. Restores files "
        "from the snapshots taken before they were modified."
    )
    risk = RiskLevel.MEDIUM
    parallel_safe = False
    examples = ("undo that", "put that file back")

    class Args(ToolArgs):
        count: int = Field(default=1, ge=1, le=50, description="How many changes to reverse.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        journal = self._journal(ctx)
        undone = await journal.undo_last(args.count)
        return {
            "count": len(undone),
            "undone": undone,
            "summary": "Reverted:\n" + "\n".join(f"- {item}" for item in undone),
        }


class RevertEntryTool(_UndoTool):
    name = "revert_one"
    description = "Undo one specific change by its id, leaving everything else alone."
    risk = RiskLevel.MEDIUM
    parallel_safe = False

    class Args(ToolArgs):
        id: str = Field(description="Entry id from undo.list.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        journal = self._journal(ctx)
        return f"Reverted: {await journal.undo_entry(args.id)}"


class ClearUndoTool(_UndoTool):
    name = "clear"
    description = (
        "Delete stored undo snapshots to reclaim disk space. Reverting those "
        "changes stops being possible afterwards."
    )
    risk = RiskLevel.HIGH
    permissions = frozenset({Permission.FILESYSTEM_WRITE})

    class Args(ToolArgs):
        keep: int = Field(default=0, ge=0, le=100, description="Newest entries to preserve.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        journal = self._journal(ctx)
        removed = await journal.purge(keep=args.keep)
        return f"Cleared {removed} snapshot(s); kept the newest {args.keep}."


class UndoSkill(Skill):
    """Reverse recent changes using the snapshots taken before them."""

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="undo",
            description="Inspect and reverse changes the assistant made to files.",
            version="1.0.0",
            permissions=frozenset(),
            examples=("undo that", "what did you change?", "put my file back"),
            tags=("safety", "history"),
            builtin=True,
        )

    def build_tools(self) -> Sequence[Tool]:
        return [ListUndoTool(), RevertTool(), RevertEntryTool(), ClearUndoTool()]


SKILL = UndoSkill()

__all__ = ["SKILL", "UndoSkill"]
