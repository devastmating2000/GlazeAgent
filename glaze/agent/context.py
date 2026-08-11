"""Per-run agent state.

:class:`AgentContext` is the long-lived wiring (config, LLM, tools, memory);
:class:`RunState` is the short-lived record of one request — its plan,
iterations, tool calls, tokens and outcome.  Keeping them separate is what makes
concurrent runs on one agent possible, and gives the CLI something concrete to
render.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any

from glaze.agent.goals import GoalTracker
from glaze.agent.working_memory import WorkingMemory
from glaze.core.types import JSONObject, Modality, TaskStatus, new_id, utc_now
from glaze.core.utils.asyncio_utils import CancellationToken
from glaze.observability.metrics import TokenUsage

if TYPE_CHECKING:  # pragma: no cover - typing only
    from glaze.agent.verification import Verdict
    from glaze.config.schema import AppConfig
    from glaze.core.events import EventBus
    from glaze.core.rollback import RollbackJournal
    from glaze.llm.router import LLMRouter
    from glaze.memory.manager import MemoryManager
    from glaze.planner.models import Plan
    from glaze.runtime.jobs import JobManager
    from glaze.safety.policy import SafetyPolicy
    from glaze.tools.executor import ToolExecutor
    from glaze.tools.registry import ToolRegistry
    from glaze.tools.router import ToolRouter


@dataclass
class AgentContext:
    """Services the agent needs, injected once at construction."""

    config: AppConfig
    llm: LLMRouter
    tools: ToolRegistry
    executor: ToolExecutor
    memory: MemoryManager
    events: EventBus | None = None
    policy: SafetyPolicy | None = None
    http: Any = None
    session_id: str = field(default_factory=lambda: new_id("sess"))
    #: Shortlists the catalogue when it is too large to offer in full.
    router: ToolRouter | None = None
    #: Snapshots taken before destructive tool calls, so they can be undone.
    journal: RollbackJournal | None = None
    #: Long-running work started by tools and awaited outside the turn.
    jobs: JobManager | None = None
    #: Raises suggestions from things nobody asked about.
    triggers: Any = None

    def granted_permissions(self) -> set[Any]:
        return self.config.safety.granted_permissions()


@dataclass
class ToolInvocation:
    """One tool call within a run, kept for the transcript and for episodes."""

    name: str
    arguments: JSONObject
    ok: bool
    output: str
    duration_s: float
    error: str | None = None
    at: datetime = field(default_factory=utc_now)

    def to_dict(self) -> JSONObject:
        return {
            "tool": self.name,
            "ok": self.ok,
            "duration_s": round(self.duration_s, 3),
            "error": self.error,
            "at": self.at.isoformat(),
        }


@dataclass
class RunState:
    """Everything that happened during one request."""

    goal: str
    id: str = field(default_factory=lambda: new_id("run"))
    session_id: str | None = None
    modality: Modality = Modality.TEXT
    status: TaskStatus = TaskStatus.PENDING
    iterations: int = 0
    plan: Plan | None = None
    tool_calls: list[ToolInvocation] = field(default_factory=list)
    usage: TokenUsage = field(default_factory=TokenUsage)
    answer: str = ""
    error: str | None = None
    started_at: datetime = field(default_factory=utc_now)
    finished_at: datetime | None = None
    cancellation: CancellationToken = field(default_factory=CancellationToken)
    #: Free-form scratch shared with tools during this run.
    scratch: JSONObject = field(default_factory=dict)
    #: Distilled facts and artifacts from this run, so bulky observations can be
    #: dropped from the prompt without losing what they told us.
    working: WorkingMemory = field(default_factory=WorkingMemory)
    #: What this run is trying to achieve, and whether it has.
    goals: GoalTracker = field(default_factory=GoalTracker)
    #: How much the run's own shape supports its answer, 0..1.
    confidence: float = 1.0
    #: The verifier's audit of the answer, when one was run.
    verdict: Verdict | None = None

    @property
    def duration_s(self) -> float:
        end = self.finished_at or utc_now()
        return (end - self.started_at).total_seconds()

    @property
    def tools_used(self) -> list[str]:
        seen: list[str] = []
        for call in self.tool_calls:
            if call.name not in seen:
                seen.append(call.name)
        return seen

    @property
    def consecutive_failures(self) -> int:
        count = 0
        for call in reversed(self.tool_calls):
            if call.ok:
                break
            count += 1
        return count

    def record(self, invocation: ToolInvocation) -> None:
        self.tool_calls.append(invocation)

    def finish(self, answer: str, *, status: TaskStatus = TaskStatus.SUCCEEDED) -> RunState:
        self.answer = answer
        self.status = status
        self.finished_at = utc_now()
        return self

    def fail(self, error: str) -> RunState:
        self.error = error
        self.status = TaskStatus.FAILED
        self.finished_at = utc_now()
        return self

    def cancel(self, reason: str = "cancelled") -> RunState:
        self.cancellation.cancel(reason)
        self.status = TaskStatus.CANCELLED
        self.error = reason
        self.finished_at = utc_now()
        return self

    @property
    def cancelled(self) -> bool:
        return self.cancellation.cancelled

    def to_dict(self) -> JSONObject:
        return {
            "id": self.id,
            "goal": self.goal,
            "status": self.status.value,
            "iterations": self.iterations,
            "duration_s": round(self.duration_s, 2),
            "tools_used": self.tools_used,
            "tool_calls": len(self.tool_calls),
            "tokens": self.usage.to_dict(),
            "answer": self.answer,
            "error": self.error,
            "confidence": round(self.confidence, 2),
            "plan": self.plan.to_dict() if self.plan else None,
            "goals": self.goals.to_dict() if len(self.goals) else None,
            "verdict": self.verdict.to_dict() if self.verdict else None,
        }


__all__ = ["AgentContext", "RunState", "ToolInvocation"]
