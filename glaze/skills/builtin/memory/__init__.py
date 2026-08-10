"""Explicit memory control for the agent.

The agent writes to memory automatically (episodes after each task, facts it
infers), but the user also needs a direct handle: "remember that I prefer
Firefox", "what do you know about me?", "forget that".  These tools are that
handle, and they are the only way memory is *deleted*.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.types import Permission, RiskLevel
from glaze.memory.base import MemoryKind
from glaze.skills.base import Skill, SkillManifest
from glaze.tools.base import Tool, ToolArgs, ToolContext


def _memory(ctx: ToolContext) -> Any:
    if ctx.memory is None:
        raise ToolExecutionError("memory is disabled in this configuration")
    return ctx.memory


class RememberTool(Tool):
    name = "remember"
    description = (
        "Store something durably. Use kind='preference' with a key for settings "
        "(browser, editor, work hours), kind='fact' for things learned about the "
        "user, kind='note' for anything else they ask you to keep."
    )
    permissions = frozenset({Permission.MEMORY_WRITE})
    risk = RiskLevel.LOW
    examples = ("remember that I prefer Firefox", "note that the deploy key expires in June")

    class Args(ToolArgs):
        content: str = Field(description="What to remember, in full sentences.")
        kind: Literal["preference", "fact", "note"] = "note"
        key: str | None = Field(
            default=None,
            description="Stable identifier for preferences, e.g. 'browser'. Upserts.",
        )
        importance: float = Field(default=0.6, ge=0.0, le=1.0)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        memory = _memory(ctx)
        if args.kind == "preference":
            if not args.key:
                raise ToolExecutionError("preferences need a `key`, e.g. key='browser'")
            record = await memory.set_preference(args.key, args.content, importance=args.importance)
        else:
            record = await memory.remember(
                args.content,
                kind=MemoryKind.parse(args.kind),
                key=args.key,
                importance=args.importance,
                session_id=ctx.session_id,
            )
        return {
            "id": record.id,
            "kind": record.kind.value,
            "key": record.key,
            "summary": f"Remembered: {args.content}",
        }


class RecallTool(Tool):
    name = "recall"
    description = (
        "Search memory for anything relevant to a query. Use this before saying "
        "you don't know something about the user."
    )
    risk = RiskLevel.SAFE
    examples = ("what do you know about my music taste?", "what did we do last time?")

    class Args(ToolArgs):
        query: str
        kinds: list[Literal["preference", "fact", "note", "episode", "summary"]] = Field(
            default_factory=list, description="Restrict to these kinds; empty means all."
        )
        limit: int = Field(default=6, ge=1, le=30)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        memory = _memory(ctx)
        kinds = [MemoryKind.parse(k) for k in args.kinds] if args.kinds else None
        results = await memory.recall(args.query, kinds=kinds, limit=args.limit)
        if not results:
            return {"query": args.query, "results": [], "summary": "Nothing relevant in memory."}
        return {
            "query": args.query,
            "count": len(results),
            "results": [
                {
                    "id": r.record.id,
                    "kind": r.record.kind.value,
                    "key": r.record.key,
                    "content": r.record.content,
                    "score": r.score,
                }
                for r in results
            ],
            "summary": "\n".join(f"• {r.record.render()}" for r in results),
        }


class ListPreferencesTool(Tool):
    name = "preferences"
    description = "List every stored user preference."
    risk = RiskLevel.SAFE

    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> dict[str, Any]:
        preferences = await _memory(ctx).all_preferences()
        return {
            "count": len(preferences),
            "preferences": preferences,
            "summary": "\n".join(f"• {k}: {v}" for k, v in sorted(preferences.items()))
            or "No preferences stored yet.",
        }


class ForgetTool(Tool):
    name = "forget"
    description = "Delete a memory by id, or a preference by key. Not reversible."
    permissions = frozenset({Permission.MEMORY_WRITE})
    risk = RiskLevel.MEDIUM

    class Args(ToolArgs):
        record_id: str | None = Field(default=None, description="Memory id from recall.")
        preference_key: str | None = Field(default=None, description="Preference key to remove.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        memory = _memory(ctx)
        if args.preference_key:
            removed = await memory.forget_preference(args.preference_key)
            return (
                f"Forgot preference '{args.preference_key}'."
                if removed
                else f"No preference called '{args.preference_key}'."
            )
        if args.record_id:
            removed = await memory.forget(args.record_id)
            return "Forgotten." if removed else f"No memory with id {args.record_id}."
        raise ToolExecutionError("pass either record_id or preference_key")


class HabitsTool(Tool):
    name = "habits"
    description = (
        "Patterns noticed across past tasks — which tools get used, when the user "
        "is active. Useful for proactive suggestions."
    )
    risk = RiskLevel.SAFE

    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> dict[str, Any]:
        observations = await _memory(ctx).habits()
        return {
            "observations": observations,
            "summary": "\n".join(f"• {o}" for o in observations)
            or "Not enough history to spot patterns yet.",
        }


class MemorySkill(Skill):
    """Let the user drive what the assistant remembers."""

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="memory",
            description="Remember, recall and forget preferences, facts and past tasks.",
            version="1.0.0",
            permissions=frozenset({Permission.MEMORY_WRITE}),
            examples=(
                "remember that I prefer dark mode",
                "what do you know about me?",
                "forget my home address",
            ),
            tags=("core",),
            builtin=True,
        )

    def build_tools(self) -> Sequence[Tool]:
        return [RememberTool(), RecallTool(), ListPreferencesTool(), ForgetTool(), HabitsTool()]


SKILL = MemorySkill()

__all__ = ["SKILL", "MemorySkill"]
