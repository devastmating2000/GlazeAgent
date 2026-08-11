"""What Glaze noticed without being asked.

The trigger engine raises suggestions; these tools are how they reach the
conversation. Nothing here acts on its own — accepting a suggestion returns the
prompt for the agent to run, and the agent runs it the way it runs anything the
user typed.

Dismissal is the important half. Declining suppresses that trigger for hours and
repeated declines switch it off, so an assistant that guesses wrong about what
you want to hear gets quieter on its own.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.types import RiskLevel
from glaze.skills.base import Skill, SkillManifest
from glaze.tools.base import Tool, ToolArgs, ToolContext


class _SuggestionTool(Tool):
    tags = ("suggestions", "proactive", "assistant")
    risk = RiskLevel.SAFE

    @staticmethod
    def _engine(ctx: ToolContext) -> Any:
        engine = getattr(ctx, "triggers", None)
        if engine is None:
            raise ToolExecutionError(
                "proactivity is switched off — set triggers.enabled: true to let "
                "Glaze raise things you did not ask about"
            )
        return engine


class ListSuggestionsTool(_SuggestionTool):
    name = "list"
    description = (
        "Anything Glaze has noticed and not yet mentioned — failed jobs, a "
        "filling disk, work that is not committed."
    )
    examples = ("anything I should know?", "what have you noticed?")

    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> dict[str, Any]:
        engine = self._engine(ctx)
        pending = engine.pending
        return {
            "count": len(pending),
            "suggestions": [item.to_dict() for item in pending],
            "summary": "\n\n".join(
                f"[{item.id}] {item.render()}" for item in pending
            )
            or "Nothing to mention.",
        }


class AcceptSuggestionTool(_SuggestionTool):
    name = "accept"
    description = (
        "Act on a suggestion. Returns what to do, which the agent then carries "
        "out as if the user had asked for it."
    )
    risk = RiskLevel.LOW
    examples = ("yes, do that", "go ahead with that suggestion")

    class Args(ToolArgs):
        id: str = Field(description="Suggestion id from suggestions.list.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        accepted = self._engine(ctx).accept(args.id)
        if accepted is None:
            raise ToolExecutionError(
                f"no pending suggestion {args.id!r} — use suggestions.list to see them"
            )
        return {
            "id": accepted.id,
            "prompt": accepted.prompt,
            "summary": accepted.prompt
            or f"Nothing to run — {accepted.text} was information only.",
        }


class DismissSuggestionTool(_SuggestionTool):
    name = "dismiss"
    description = (
        "Decline a suggestion. That kind of suggestion goes quiet for hours, and "
        "stops entirely if declined repeatedly."
    )
    risk = RiskLevel.LOW
    examples = ("no thanks", "stop telling me that")

    class Args(ToolArgs):
        id: str

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        if not self._engine(ctx).dismiss(args.id):
            raise ToolExecutionError(f"no pending suggestion {args.id!r}")
        return "Dismissed. I will not raise that again for a while."


class TriggersTool(_SuggestionTool):
    name = "rules"
    description = (
        "The rules that decide what Glaze mentions unprompted, and whether each "
        "is currently enabled, suppressed or switched off."
    )
    examples = ("what do you watch for?", "why did you tell me that?")

    class Args(ToolArgs):
        enable: str = Field(default="", description="Turn this rule back on.")
        disable: str = Field(default="", description="Turn this rule off.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        engine = self._engine(ctx)
        for name, state in ((args.enable, True), (args.disable, False)):
            if not name:
                continue
            trigger = engine.get(name)
            if trigger is None:
                raise ToolExecutionError(f"no rule named {name!r}")
            trigger.enabled = state
            if state:
                trigger.dismissals = 0
                trigger.suppressed_until = None

        rules = engine.triggers
        return {
            "count": len(rules),
            "rules": [rule.to_dict() for rule in rules],
            "quiet_hours": engine.quiet_hours.active(),
            "summary": "\n".join(
                f"{'on ' if rule.enabled else 'off'}  {rule.name:<24} {rule.description}"
                + (f"  (fired {rule.fire_count}×)" if rule.fire_count else "")
                for rule in rules
            ),
        }


class SuggestionsSkill(Skill):
    """Surface and act on what Glaze noticed unprompted."""

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="suggestions",
            description="See, accept and dismiss the things Glaze noticed "
            "without being asked, and manage the rules behind them.",
            version="1.0.0",
            permissions=frozenset(),
            examples=(
                "anything I should know?",
                "what do you watch for?",
                "stop telling me about that",
            ),
            tags=("assistant", "proactive"),
            builtin=True,
        )

    def build_tools(self) -> Sequence[Tool]:
        return [
            ListSuggestionsTool(),
            AcceptSuggestionTool(),
            DismissSuggestionTool(),
            TriggersTool(),
        ]


SKILL = SuggestionsSkill()

__all__ = ["SKILL", "SuggestionsSkill"]
