"""Reflection: deciding whether to continue, replan or stop.

Without reflection a ReAct loop has exactly two failure modes: stopping as soon
as a tool succeeds (declaring victory on a partial answer), and looping forever
on an approach that cannot work.  The reflector is the check against both.

It is skipped when the signal is unambiguous — the model produced a final answer,
or nothing has happened yet — so it costs a model call only when the decision is
genuinely open.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

from glaze import prompts
from glaze.core.utils.text import truncate
from glaze.llm.base import ChatMessage
from glaze.observability.logging import get_logger

_log = get_logger("agent.reflection")


class NextAction(str, Enum):
    CONTINUE = "continue"
    REPLAN = "replan"
    FINISH = "finish"

    @classmethod
    def parse(cls, value: Any) -> NextAction:
        try:
            return cls(str(value).strip().lower())
        except ValueError:
            return cls.CONTINUE


@dataclass(slots=True)
class Reflection:
    assessment: str
    next_action: NextAction
    reason: str = ""
    blocked_by: str | None = None

    @property
    def should_finish(self) -> bool:
        return self.next_action is NextAction.FINISH

    @property
    def should_replan(self) -> bool:
        return self.next_action is NextAction.REPLAN

    def to_dict(self) -> dict[str, Any]:
        return {
            "assessment": self.assessment,
            "next_action": self.next_action.value,
            "reason": self.reason,
            "blocked_by": self.blocked_by,
        }


class Reflector:
    """Asks the model to assess progress after an observation."""

    def __init__(self, llm: Any, *, assistant_name: str = "Glaze", enabled: bool = True) -> None:
        self.llm = llm
        self.assistant_name = assistant_name
        self.enabled = enabled

    async def reflect(
        self,
        goal: str,
        *,
        observation: str,
        history: Sequence[str] = (),
        consecutive_failures: int = 0,
    ) -> Reflection:
        """Decide what to do next."""
        # Cheap structural checks first: several of these are more reliable
        # than asking the model.
        if consecutive_failures >= 3:
            return Reflection(
                assessment="repeated tool failures",
                next_action=NextAction.REPLAN,
                reason=f"{consecutive_failures} consecutive failures with the current approach",
            )
        if not self.enabled:
            return Reflection(assessment="reflection disabled", next_action=NextAction.CONTINUE)

        system = prompts.render(
            "reflection",
            assistant_name=self.assistant_name,
            goal=goal,
            history="\n".join(f"- {truncate(h, 300)}" for h in list(history)[-8:]) or "(nothing yet)",
            observation=truncate(observation, 2000),
        )
        payload = await self.llm.complete_json(
            [ChatMessage.system(system), ChatMessage.user("What should happen next?")],
            role="agent",
            temperature=0.1,
            retries=1,
        )
        if not isinstance(payload, dict):
            _log.debug("reflection produced no JSON; continuing")
            return Reflection(assessment="unclear", next_action=NextAction.CONTINUE)

        reflection = Reflection(
            assessment=str(payload.get("assessment") or "").strip(),
            next_action=NextAction.parse(payload.get("next_action")),
            reason=str(payload.get("reason") or "").strip(),
            blocked_by=payload.get("blocked_by") or None,
        )
        _log.debug("reflection", extra=reflection.to_dict())
        return reflection


__all__ = ["NextAction", "Reflection", "Reflector"]
