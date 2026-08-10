"""Plan construction.

Two decisions live here:

1. **Whether to plan at all.**  Planning costs a model call and adds latency.
   In ``auto`` mode :meth:`Planner.should_plan` estimates request complexity from
   linguistic signals (conjunctions, enumerations, sequencing words, length) and
   skips planning for the many requests that are a single tool call.

2. **How to recover.**  :meth:`Planner.replan` feeds the failed plan and the
   failure back to the model and asks for a different approach — not a retry of
   the same steps, which is the common failure mode of naive replanning.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from glaze import prompts
from glaze.config.schema import PlannerConfig
from glaze.core.errors import PlanValidationError
from glaze.core.types import TaskStatus
from glaze.llm.base import ChatMessage, FunctionSchema
from glaze.observability.logging import get_logger
from glaze.observability.tracing import Tracer, get_tracer
from glaze.planner.models import Plan

_log = get_logger("planner")

#: Signals that a request needs more than one action.
_SEQUENCING = re.compile(
    r"\b(then|after that|afterwards|next|finally|first|second|third|"
    r"once you|when you're done|followed by|and then)\b",
    re.IGNORECASE,
)
_CONJUNCTIONS = re.compile(r"\b(and also|as well as|plus|along with|both .* and)\b", re.IGNORECASE)
_MULTI_VERB = re.compile(
    r"\b(organi[sz]e|summari[sz]e|compare|analy[sz]e|plan|prepare|research|"
    r"review|migrate|refactor|clean up|set up|automate|schedule)\b",
    re.IGNORECASE,
)


class Planner:
    """Turns a goal into a validated :class:`Plan`."""

    def __init__(
        self,
        llm: Any,
        config: PlannerConfig | None = None,
        *,
        assistant_name: str = "Glaze",
        tracer: Tracer | None = None,
    ) -> None:
        self.llm = llm
        self.config = config or PlannerConfig()
        self.assistant_name = assistant_name
        self._tracer = tracer or get_tracer()

    # -- policy ------------------------------------------------------------ #
    def should_plan(self, goal: str) -> bool:
        """Decide whether this request is worth planning."""
        if self.config.mode == "never":
            return False
        if self.config.mode == "always":
            return True
        return self.estimate_complexity(goal) >= self.config.complexity_threshold

    @staticmethod
    def estimate_complexity(goal: str) -> int:
        """Rough number of steps a request implies (1 = single action).

        Cheap and syntactic on purpose: spending a model call to decide whether
        to spend a model call is self-defeating.
        """
        text = goal.strip()
        if not text:
            return 1
        score = 1
        score += len(_SEQUENCING.findall(text))
        score += len(_CONJUNCTIONS.findall(text))
        # Enumerations: "do X, Y and Z"
        if text.count(",") >= 2:
            score += 1
        if re.search(r"\b\d\.\s", text) or text.count("\n-") >= 2:
            score += 2
        if _MULTI_VERB.search(text):
            score += 1
        if len(text.split()) > 40:
            score += 1
        # A bare question is almost never a multi-step task.
        if text.endswith("?") and len(text.split()) < 12:
            score = max(1, score - 1)
        return score

    # -- planning ---------------------------------------------------------- #
    async def plan(
        self,
        goal: str,
        *,
        tools: Sequence[FunctionSchema] = (),
        context: str = "",
    ) -> Plan:
        """Produce a plan for ``goal``.

        Falls back to a single-step plan whenever the model cannot produce valid
        JSON — a degraded plan still lets the ReAct loop do the work, whereas an
        exception ends the user's request.
        """
        with self._tracer.span("planner.plan", goal=goal[:120]) as span:
            catalogue = _render_tools(tools)
            system = prompts.render(
                "planner",
                assistant_name=self.assistant_name,
                max_steps=self.config.max_steps,
                tools=catalogue or "(no tools available)",
            )
            messages = [ChatMessage.system(system)]
            if context:
                messages.append(ChatMessage.system(f"Relevant context:\n{context}"))
            messages.append(ChatMessage.user(goal))

            payload = await self.llm.complete_json(messages, role="planner", temperature=0.2)
            if payload is None:
                span.set(outcome="fallback")
                _log.warning("planner produced no valid JSON; using a single-step plan")
                return Plan.single_step(goal)

            try:
                plan = Plan.from_dict(payload, max_steps=self.config.max_steps)
            except PlanValidationError as exc:
                span.set(outcome="invalid", error=str(exc))
                _log.warning("planner produced an invalid plan", extra={"error": str(exc)})
                return Plan.single_step(goal)

            for step in plan.steps:
                step.max_attempts = max(1, self.config.step_retries + 1)
            span.set(steps=len(plan.steps), outcome="ok")
            _log.info(
                "plan created",
                extra={"goal": goal[:120], "steps": len(plan.steps), "plan_id": plan.id},
            )
            return plan

    async def replan(
        self,
        plan: Plan,
        *,
        failure: str,
        tools: Sequence[FunctionSchema] = (),
        context: str = "",
    ) -> Plan:
        """Revise a failed plan.

        Completed steps are carried over as context so the new plan does not
        redo work that already succeeded.
        """
        with self._tracer.span("planner.replan", plan=plan.id, revision=plan.revision + 1):
            completed = [s for s in plan.steps if s.status is TaskStatus.SUCCEEDED]
            done_block = (
                "Steps already completed successfully (do not repeat them):\n"
                + "\n".join(f"- {s.title}: {str(s.result)[:200]}" for s in completed)
                if completed
                else "No steps completed successfully."
            )
            system = prompts.render(
                "planner",
                assistant_name=self.assistant_name,
                max_steps=self.config.max_steps,
                tools=_render_tools(tools) or "(no tools available)",
            )
            messages = [
                ChatMessage.system(system),
                ChatMessage.system(
                    "The previous plan did not work. Produce a DIFFERENT approach — "
                    "do not simply repeat the failed steps.\n\n"
                    f"Previous plan:\n{plan.summary_for_model()}\n\n"
                    f"What went wrong: {failure}\n\n{done_block}"
                ),
            ]
            if context:
                messages.append(ChatMessage.system(f"Relevant context:\n{context}"))
            messages.append(ChatMessage.user(plan.goal))

            payload = await self.llm.complete_json(messages, role="planner", temperature=0.4)
            if payload is None:
                _log.warning("replanning failed to produce valid JSON")
                revised = Plan.single_step(plan.goal)
            else:
                try:
                    revised = Plan.from_dict(payload, max_steps=self.config.max_steps)
                except PlanValidationError as exc:
                    _log.warning("replan produced an invalid plan", extra={"error": str(exc)})
                    revised = Plan.single_step(plan.goal)

            revised.revision = plan.revision + 1
            revised.metadata["previous_plan"] = plan.id
            revised.metadata["failure"] = failure[:500]
            for step in revised.steps:
                step.max_attempts = max(1, self.config.step_retries + 1)
            return revised


def _render_tools(tools: Sequence[FunctionSchema]) -> str:
    lines = []
    for tool in tools:
        description = (tool.description or "").strip().splitlines()
        lines.append(f"- {tool.name}: {description[0] if description else ''}")
    return "\n".join(lines)


__all__ = ["Planner"]
