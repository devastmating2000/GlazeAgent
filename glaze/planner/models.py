"""Plan data structures and the dependency graph.

A :class:`Plan` is a small DAG of :class:`PlanStep` nodes.  The graph is what
enables two things the agent needs: **parallelism** (independent steps run at
once) and **recovery** (when a step fails, the scheduler knows exactly which
downstream steps to skip and which are unaffected).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from glaze.core.errors import PlanValidationError
from glaze.core.types import JSONObject, TaskStatus, new_id, utc_now


@dataclass
class PlanStep:
    """One unit of work in a plan."""

    title: str
    description: str = ""
    id: str = field(default_factory=lambda: new_id("step"))
    #: Suggested tool; the executor may choose differently.
    tool: str | None = None
    arguments: JSONObject = field(default_factory=dict)
    depends_on: list[str] = field(default_factory=list)
    status: TaskStatus = TaskStatus.PENDING
    result: Any = None
    error: str | None = None
    attempts: int = 0
    max_attempts: int = 2
    started_at: datetime | None = None
    finished_at: datetime | None = None

    @property
    def duration_s(self) -> float:
        if self.started_at is None:
            return 0.0
        end = self.finished_at or utc_now()
        return (end - self.started_at).total_seconds()

    @property
    def can_retry(self) -> bool:
        return self.attempts < self.max_attempts

    def mark_running(self) -> None:
        self.status = TaskStatus.RUNNING
        self.attempts += 1
        self.started_at = self.started_at or utc_now()

    def mark_succeeded(self, result: Any = None) -> None:
        self.status = TaskStatus.SUCCEEDED
        self.result = result
        self.error = None
        self.finished_at = utc_now()

    def mark_failed(self, error: str) -> None:
        self.status = TaskStatus.FAILED
        self.error = error
        self.finished_at = utc_now()

    def mark_skipped(self, reason: str = "") -> None:
        self.status = TaskStatus.SKIPPED
        self.error = reason or "skipped"
        self.finished_at = utc_now()

    def to_dict(self) -> JSONObject:
        return {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "tool": self.tool,
            "depends_on": list(self.depends_on),
            "status": self.status.value,
            "attempts": self.attempts,
            "error": self.error,
            "duration_s": round(self.duration_s, 2),
        }

    def render(self) -> str:
        marker = {
            TaskStatus.PENDING: "○",
            TaskStatus.RUNNING: "◐",
            TaskStatus.SUCCEEDED: "●",
            TaskStatus.FAILED: "✕",
            TaskStatus.SKIPPED: "–",
            TaskStatus.BLOCKED: "◌",
            TaskStatus.CANCELLED: "⊘",
        }[self.status]
        suffix = f"  ({self.error})" if self.error and self.status is TaskStatus.FAILED else ""
        return f"{marker} {self.title}{suffix}"


@dataclass
class Plan:
    """An ordered, dependency-aware set of steps toward one goal."""

    goal: str
    steps: list[PlanStep] = field(default_factory=list)
    id: str = field(default_factory=lambda: new_id("plan"))
    reasoning: str = ""
    created_at: datetime = field(default_factory=utc_now)
    metadata: JSONObject = field(default_factory=dict)
    #: How many times this plan has been revised after a failure.
    revision: int = 0

    # -- graph ------------------------------------------------------------- #
    def step(self, step_id: str) -> PlanStep | None:
        return next((s for s in self.steps if s.id == step_id), None)

    def validate(self) -> "Plan":
        """Check ids are unique, dependencies exist and the graph is acyclic."""
        seen: set[str] = set()
        for step in self.steps:
            if step.id in seen:
                raise PlanValidationError(f"duplicate step id {step.id!r}")
            seen.add(step.id)
        for step in self.steps:
            for dependency in step.depends_on:
                if dependency not in seen:
                    raise PlanValidationError(
                        f"step {step.id!r} depends on unknown step {dependency!r}"
                    )
                if dependency == step.id:
                    raise PlanValidationError(f"step {step.id!r} depends on itself")
        self.topological_order()  # raises on a cycle
        return self

    def topological_order(self) -> list[PlanStep]:
        """Steps in a valid execution order; raises on cycles."""
        indegree = {s.id: len(set(s.depends_on)) for s in self.steps}
        dependents: dict[str, list[str]] = {s.id: [] for s in self.steps}
        for step in self.steps:
            for dependency in set(step.depends_on):
                dependents.setdefault(dependency, []).append(step.id)

        # Preserve authored order among equally-ready steps: plans read better
        # when the model's sequence is respected where it does not matter.
        ready = [s.id for s in self.steps if indegree[s.id] == 0]
        ordered: list[PlanStep] = []
        while ready:
            current = ready.pop(0)
            step = self.step(current)
            if step is not None:
                ordered.append(step)
            for dependent in dependents.get(current, []):
                indegree[dependent] -= 1
                if indegree[dependent] == 0:
                    ready.append(dependent)

        if len(ordered) != len(self.steps):
            stuck = [s.id for s in self.steps if s not in ordered]
            raise PlanValidationError(
                "plan contains a dependency cycle", details={"steps": stuck}
            )
        return ordered

    def ready_steps(self) -> list[PlanStep]:
        """Pending steps whose dependencies have all succeeded."""
        done = {s.id for s in self.steps if s.status is TaskStatus.SUCCEEDED}
        return [
            step
            for step in self.steps
            if step.status is TaskStatus.PENDING and set(step.depends_on) <= done
        ]

    def blocked_steps(self) -> list[PlanStep]:
        """Pending steps that can never run because a dependency failed."""
        dead = {
            s.id
            for s in self.steps
            if s.status in (TaskStatus.FAILED, TaskStatus.SKIPPED, TaskStatus.CANCELLED)
        }
        if not dead:
            return []
        blocked: list[PlanStep] = []
        # Failure propagates transitively, so iterate to a fixed point.
        changed = True
        while changed:
            changed = False
            for step in self.steps:
                if step.status is not TaskStatus.PENDING or step in blocked:
                    continue
                if set(step.depends_on) & dead:
                    blocked.append(step)
                    dead.add(step.id)
                    changed = True
        return blocked

    # -- status ------------------------------------------------------------ #
    @property
    def complete(self) -> bool:
        return all(s.status.terminal for s in self.steps)

    @property
    def succeeded(self) -> bool:
        return bool(self.steps) and all(
            s.status is TaskStatus.SUCCEEDED for s in self.steps
        )

    @property
    def failed_steps(self) -> list[PlanStep]:
        return [s for s in self.steps if s.status is TaskStatus.FAILED]

    @property
    def progress(self) -> tuple[int, int]:
        done = sum(1 for s in self.steps if s.status.terminal)
        return (done, len(self.steps))

    def cancel_pending(self) -> None:
        for step in self.steps:
            if not step.status.terminal:
                step.status = TaskStatus.CANCELLED

    # -- rendering --------------------------------------------------------- #
    def render(self) -> str:
        header = f"Plan: {self.goal}"
        if self.reasoning:
            header += f"\n{self.reasoning}"
        lines = [f"  {index}. {step.render()}" for index, step in enumerate(self.steps, 1)]
        return "\n".join([header, *lines])

    def summary_for_model(self) -> str:
        """Compact status block injected into the agent's context."""
        done, total = self.progress
        lines = [f"Plan ({done}/{total} steps complete): {self.goal}"]
        for index, step in enumerate(self.steps, 1):
            detail = ""
            if step.status is TaskStatus.SUCCEEDED and step.result is not None:
                detail = f" → {str(step.result)[:200]}"
            elif step.status is TaskStatus.FAILED:
                detail = f" → failed: {step.error}"
            lines.append(f"  {index}. [{step.status.value}] {step.title}{detail}")
        return "\n".join(lines)

    def to_dict(self) -> JSONObject:
        return {
            "id": self.id,
            "goal": self.goal,
            "reasoning": self.reasoning,
            "revision": self.revision,
            "created_at": self.created_at.isoformat(),
            "steps": [s.to_dict() for s in self.steps],
            "complete": self.complete,
            "succeeded": self.succeeded,
        }

    # -- construction ------------------------------------------------------ #
    @classmethod
    def from_dict(cls, payload: JSONObject, *, max_steps: int = 20) -> "Plan":
        """Build a plan from model JSON, tolerating the usual sloppiness.

        Models return step ids as ints, ``depends_on`` as a string, or omit
        fields entirely.  Rather than reject the plan (and burn another call),
        normalise what is recoverable and validate the result.
        """
        if not isinstance(payload, dict):
            raise PlanValidationError("plan payload must be a JSON object")

        raw_steps = payload.get("steps")
        if not isinstance(raw_steps, list) or not raw_steps:
            raise PlanValidationError("plan must contain a non-empty 'steps' array")

        steps: list[PlanStep] = []
        id_map: dict[str, str] = {}
        for index, raw in enumerate(raw_steps[:max_steps], 1):
            if isinstance(raw, str):
                raw = {"title": raw}
            if not isinstance(raw, dict):
                continue
            declared = str(raw.get("id") or f"step-{index}")
            step = PlanStep(
                id=declared,
                title=str(raw.get("title") or raw.get("name") or raw.get("description") or f"Step {index}")[:200],
                description=str(raw.get("description") or raw.get("title") or ""),
                tool=(str(raw["tool"]) if raw.get("tool") else None),
                arguments=raw.get("arguments") if isinstance(raw.get("arguments"), dict) else {},
                depends_on=_as_id_list(raw.get("depends_on") or raw.get("dependencies")),
            )
            id_map[declared] = step.id
            id_map[str(index)] = step.id  # tolerate 1-based numeric references
            steps.append(step)

        for step in steps:
            step.depends_on = [
                id_map[d] for d in step.depends_on if d in id_map and id_map[d] != step.id
            ]

        plan = cls(
            goal=str(payload.get("goal") or "").strip() or "unspecified goal",
            reasoning=str(payload.get("reasoning") or "").strip(),
            steps=steps,
        )
        return plan.validate()

    @classmethod
    def single_step(cls, goal: str, *, tool: str | None = None) -> "Plan":
        """A trivial plan — used when planning is disabled or unnecessary."""
        return cls(
            goal=goal,
            reasoning="direct execution",
            steps=[PlanStep(title=goal, description=goal, tool=tool)],
        )


def _as_id_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [v.strip() for v in value.split(",") if v.strip()]
    if isinstance(value, (list, tuple, set)):
        return [str(v).strip() for v in value if str(v).strip()]
    return [str(value)]


__all__ = ["Plan", "PlanStep"]
