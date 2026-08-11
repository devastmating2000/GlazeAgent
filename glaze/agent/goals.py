"""Goal tracking: what the agent is trying to achieve, and whether it has.

A plan says *how*.  A goal says *what for*, and — crucially — what would count
as done.  Keeping them apart is what stops an agent declaring victory because
its last tool call returned successfully: the tool succeeded, but the goal has
acceptance criteria, and criteria are checked against evidence.

Goals nest.  "Organise my day" spawns "read the calendar" and "check the
weather"; each is satisfied independently, and the parent is only achieved when
its children are.  The tracker keeps that tree, so a run that wanders can always
answer "what was I doing?" — including after a replan, which changes the plan
but never the goal.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

from glaze.core.types import JSONObject, new_id, utc_now
from glaze.core.utils.text import truncate


class GoalStatus(str, Enum):
    ACTIVE = "active"
    ACHIEVED = "achieved"
    FAILED = "failed"
    BLOCKED = "blocked"
    ABANDONED = "abandoned"

    @property
    def terminal(self) -> bool:
        return self in {GoalStatus.ACHIEVED, GoalStatus.FAILED, GoalStatus.ABANDONED}

    @property
    def icon(self) -> str:
        return {
            GoalStatus.ACTIVE: "→",
            GoalStatus.ACHIEVED: "✓",
            GoalStatus.FAILED: "✗",
            GoalStatus.BLOCKED: "⊘",
            GoalStatus.ABANDONED: "·",
        }[self]


@dataclass(slots=True)
class Goal:
    """One objective, with the criteria that would settle it."""

    text: str
    id: str = field(default_factory=lambda: new_id("goal"))
    parent_id: str | None = None
    status: GoalStatus = GoalStatus.ACTIVE
    #: Observable conditions that together mean the goal is met.
    criteria: list[str] = field(default_factory=list)
    #: What was observed — tool outputs, facts, files — that supports the verdict.
    evidence: list[str] = field(default_factory=list)
    reason: str = ""
    created_at: datetime = field(default_factory=utc_now)
    settled_at: datetime | None = None

    @property
    def open(self) -> bool:
        return not self.status.terminal

    def add_evidence(self, text: str) -> None:
        cleaned = truncate(text.strip(), 300)
        if cleaned and cleaned not in self.evidence:
            self.evidence.append(cleaned)
            del self.evidence[: max(0, len(self.evidence) - 10)]

    def settle(self, status: GoalStatus, reason: str = "") -> Goal:
        self.status = status
        self.reason = reason
        self.settled_at = utc_now()
        return self

    def render(self, *, depth: int = 0) -> str:
        indent = "  " * depth
        line = f"{indent}{self.status.icon} {self.text}"
        if self.reason:
            line += f" ({self.reason})"
        return line

    def to_dict(self) -> JSONObject:
        return {
            "id": self.id,
            "text": self.text,
            "parent_id": self.parent_id,
            "status": self.status.value,
            "criteria": self.criteria,
            "evidence": self.evidence,
            "reason": self.reason,
            "created_at": self.created_at.isoformat(),
            "settled_at": self.settled_at.isoformat() if self.settled_at else None,
        }

    @classmethod
    def from_dict(cls, payload: JSONObject) -> Goal:
        return cls(
            text=str(payload.get("text", "")),
            id=str(payload.get("id") or new_id("goal")),
            parent_id=payload.get("parent_id") or None,
            status=GoalStatus(str(payload.get("status", "active"))),
            criteria=[str(c) for c in payload.get("criteria", [])],
            evidence=[str(e) for e in payload.get("evidence", [])],
            reason=str(payload.get("reason", "")),
        )


class GoalTracker:
    """The goal tree for one run.

    Ordinary requests have exactly one goal and this costs nothing.  It earns
    its keep on the multi-step ones, where the difference between "the last
    tool worked" and "the user's request is satisfied" is the difference
    between a useful assistant and a plausible one.
    """

    def __init__(self, root: str | None = None) -> None:
        self._goals: dict[str, Goal] = {}
        self._order: list[str] = []
        self.root_id: str | None = None
        if root:
            self.root_id = self.add(root).id

    # -- building ----------------------------------------------------------- #
    def add(
        self,
        text: str,
        *,
        parent: str | Goal | None = None,
        criteria: Sequence[str] = (),
    ) -> Goal:
        parent_id = parent.id if isinstance(parent, Goal) else parent
        if parent_id is not None and parent_id not in self._goals:
            raise KeyError(f"unknown parent goal {parent_id!r}")
        goal = Goal(
            text=text.strip(),
            parent_id=parent_id,
            criteria=[c.strip() for c in criteria if c.strip()],
        )
        self._goals[goal.id] = goal
        self._order.append(goal.id)
        if self.root_id is None and parent_id is None:
            self.root_id = goal.id
        return goal

    def decompose(self, parent: str | Goal, subgoals: Iterable[str]) -> list[Goal]:
        """Break a goal into the sub-goals that would satisfy it."""
        return [self.add(text, parent=parent) for text in subgoals if text.strip()]

    # -- lookup ------------------------------------------------------------- #
    def get(self, goal_id: str) -> Goal | None:
        return self._goals.get(goal_id)

    @property
    def root(self) -> Goal | None:
        return self._goals.get(self.root_id) if self.root_id else None

    def children(self, goal: str | Goal) -> list[Goal]:
        goal_id = goal.id if isinstance(goal, Goal) else goal
        return [g for g in self if g.parent_id == goal_id]

    def open_goals(self) -> list[Goal]:
        return [goal for goal in self if goal.open]

    def current(self) -> Goal | None:
        """The deepest open goal — what the agent should be working on now."""
        leaves = [goal for goal in self.open_goals() if not any(c.open for c in self.children(goal))]
        return leaves[-1] if leaves else None

    def __iter__(self) -> Iterator[Goal]:
        return (self._goals[gid] for gid in self._order)

    def __len__(self) -> int:
        return len(self._goals)

    # -- settling ----------------------------------------------------------- #
    def achieve(self, goal: str | Goal, evidence: str = "") -> Goal:
        target = self._resolve(goal)
        if evidence:
            target.add_evidence(evidence)
        target.settle(GoalStatus.ACHIEVED)
        self._settle_parents(target)
        return target

    def fail(self, goal: str | Goal, reason: str = "") -> Goal:
        target = self._resolve(goal)
        target.settle(GoalStatus.FAILED, reason)
        # A failed sub-goal does not automatically fail its parent: the parent
        # may still be reachable another way, and deciding that is the planner's
        # job, not the tracker's.
        return target

    def block(self, goal: str | Goal, reason: str = "") -> Goal:
        target = self._resolve(goal)
        target.status = GoalStatus.BLOCKED
        target.reason = reason
        return target

    def unblock(self, goal: str | Goal) -> Goal:
        target = self._resolve(goal)
        if target.status is GoalStatus.BLOCKED:
            target.status = GoalStatus.ACTIVE
            target.reason = ""
        return target

    def abandon_open(self, reason: str = "run ended") -> int:
        count = 0
        for goal in self.open_goals():
            goal.settle(GoalStatus.ABANDONED, reason)
            count += 1
        return count

    def _settle_parents(self, goal: Goal) -> None:
        """A parent whose children are all achieved is achieved too."""
        parent_id = goal.parent_id
        while parent_id:
            parent = self._goals.get(parent_id)
            if parent is None or not parent.open:
                return
            siblings = self.children(parent)
            if not siblings or any(child.status is not GoalStatus.ACHIEVED for child in siblings):
                return
            parent.settle(GoalStatus.ACHIEVED, "all sub-goals achieved")
            parent_id = parent.parent_id

    def _resolve(self, goal: str | Goal) -> Goal:
        if isinstance(goal, Goal):
            return goal
        found = self._goals.get(goal)
        if found is None:
            raise KeyError(f"unknown goal {goal!r}")
        return found

    # -- reporting ----------------------------------------------------------- #
    @property
    def achieved(self) -> bool:
        root = self.root
        return root is not None and root.status is GoalStatus.ACHIEVED

    def progress(self) -> tuple[int, int]:
        done = sum(1 for goal in self if goal.status is GoalStatus.ACHIEVED)
        return done, len(self._goals)

    def render(self) -> str:
        if not self._goals:
            return "No goals tracked."
        lines: list[str] = []

        def walk(goal: Goal, depth: int) -> None:
            lines.append(goal.render(depth=depth))
            for child in self.children(goal):
                walk(child, depth + 1)

        roots = [goal for goal in self if goal.parent_id is None]
        for goal in roots:
            walk(goal, 0)
        return "\n".join(lines)

    def summary_for_model(self) -> str:
        """A compact reminder of the objective, for the system prompt."""
        root = self.root
        if root is None:
            return ""
        open_goals = [goal for goal in self.open_goals() if goal.id != root.id]
        parts = [f"Objective: {root.text}"]
        if root.criteria:
            parts.append("Done when: " + "; ".join(root.criteria))
        if open_goals:
            parts.append("Still open: " + "; ".join(goal.text for goal in open_goals[:6]))
        done, total = self.progress()
        if total > 1:
            parts.append(f"Progress: {done}/{total} goals achieved")
        return "\n".join(parts)

    def to_dict(self) -> JSONObject:
        return {
            "root_id": self.root_id,
            "goals": [goal.to_dict() for goal in self],
            "achieved": self.achieved,
        }

    @classmethod
    def from_dict(cls, payload: JSONObject) -> GoalTracker:
        tracker = cls()
        for entry in payload.get("goals", []):
            goal = Goal.from_dict(entry)
            tracker._goals[goal.id] = goal
            tracker._order.append(goal.id)
        tracker.root_id = payload.get("root_id") or (tracker._order[0] if tracker._order else None)
        return tracker


__all__ = ["Goal", "GoalStatus", "GoalTracker"]
