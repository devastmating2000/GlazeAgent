"""Dependency-aware plan execution.

The scheduler walks the plan's DAG in waves: it takes every step whose
dependencies have succeeded, runs them (in parallel, up to a limit), then
recomputes.  Failure handling is explicit — a step retries up to its budget,
then its dependents are marked *skipped* rather than left pending forever, and
the run reports precisely which parts of the goal were not reached.

Executing a step means asking the agent's own tool-calling loop to accomplish
it; the scheduler does not call tools directly.  That keeps one place where
tools are invoked and lets a step be satisfied by reasoning when no tool applies.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from glaze.core.events import EventBus
from glaze.core.types import TaskStatus
from glaze.core.utils.asyncio_utils import CancellationToken
from glaze.observability.logging import get_logger
from glaze.observability.tracing import Tracer, get_tracer
from glaze.planner.models import Plan, PlanStep

_log = get_logger("planner.scheduler")

#: Executes one step and returns ``(success, result_or_error)``.
StepExecutor = Callable[[PlanStep, Plan], Awaitable[tuple[bool, Any]]]


@dataclass(slots=True)
class ExecutionReport:
    plan: Plan
    succeeded: bool
    completed: int = 0
    failed: int = 0
    skipped: int = 0
    duration_s: float = 0.0
    errors: list[str] = field(default_factory=list)

    @property
    def summary(self) -> str:
        if self.succeeded:
            return f"Completed all {self.completed} step(s)."
        parts = [f"{self.completed} completed"]
        if self.failed:
            parts.append(f"{self.failed} failed")
        if self.skipped:
            parts.append(f"{self.skipped} skipped")
        detail = f" ({'; '.join(self.errors[:3])})" if self.errors else ""
        return ", ".join(parts) + detail

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan.id,
            "succeeded": self.succeeded,
            "completed": self.completed,
            "failed": self.failed,
            "skipped": self.skipped,
            "duration_s": round(self.duration_s, 2),
            "errors": self.errors,
        }


class PlanScheduler:
    """Runs a :class:`Plan` respecting dependencies, parallelism and retries."""

    def __init__(
        self,
        executor: StepExecutor,
        *,
        max_parallel: int = 3,
        allow_parallel: bool = True,
        events: EventBus | None = None,
        tracer: Tracer | None = None,
    ) -> None:
        self._execute_step = executor
        self.max_parallel = max(1, max_parallel)
        self.allow_parallel = allow_parallel
        self._events = events
        self._tracer = tracer or get_tracer()

    async def run(
        self, plan: Plan, *, cancellation: CancellationToken | None = None
    ) -> ExecutionReport:
        """Execute ``plan`` to completion (or to the first unrecoverable failure)."""
        from glaze.core.utils.timing import Stopwatch

        watch = Stopwatch()
        plan.validate()
        await self._emit("plan.started", plan_id=plan.id, goal=plan.goal, steps=len(plan.steps))

        with self._tracer.span("plan.run", plan=plan.id, steps=len(plan.steps)):
            while True:
                if cancellation is not None and cancellation.cancelled:
                    plan.cancel_pending()
                    break

                ready = plan.ready_steps()
                if not ready:
                    # Nothing runnable: either finished, or blocked behind failures.
                    blocked = plan.blocked_steps()
                    for step in blocked:
                        step.mark_skipped("a step it depended on did not succeed")
                        await self._emit("plan.step.skipped", plan_id=plan.id, step=step.id)
                    if not blocked:
                        break
                    continue

                batch = ready if self.allow_parallel else ready[:1]
                batch = batch[: self.max_parallel]

                if len(batch) == 1:
                    await self._run_step(batch[0], plan, cancellation)
                else:
                    await asyncio.gather(
                        *(self._run_step(step, plan, cancellation) for step in batch)
                    )

        report = ExecutionReport(
            plan=plan,
            succeeded=plan.succeeded,
            completed=sum(1 for s in plan.steps if s.status is TaskStatus.SUCCEEDED),
            failed=sum(1 for s in plan.steps if s.status is TaskStatus.FAILED),
            skipped=sum(1 for s in plan.steps if s.status is TaskStatus.SKIPPED),
            duration_s=watch.stop(),
            errors=[f"{s.title}: {s.error}" for s in plan.failed_steps],
        )
        await self._emit("plan.finished", **report.to_dict())
        _log.info("plan finished", extra=report.to_dict())
        return report

    async def _run_step(
        self, step: PlanStep, plan: Plan, cancellation: CancellationToken | None
    ) -> None:
        with self._tracer.span("plan.step", step=step.id, title=step.title[:80]) as span:
            step.mark_running()
            await self._emit(
                "plan.step.started",
                plan_id=plan.id,
                step=step.id,
                title=step.title,
                attempt=step.attempts,
            )
            try:
                ok, result = await self._execute_step(step, plan)
            except asyncio.CancelledError:
                step.status = TaskStatus.CANCELLED
                raise
            except Exception as exc:  # noqa: BLE001 - a step failure is data, not a crash
                span.record_error(exc)
                ok, result = False, f"{type(exc).__name__}: {exc}"

            if ok:
                step.mark_succeeded(result)
                span.set(outcome="succeeded")
                await self._emit(
                    "plan.step.finished", plan_id=plan.id, step=step.id, ok=True
                )
                return

            error = str(result)
            if step.can_retry and not (cancellation is not None and cancellation.cancelled):
                # Retry: put the step back to PENDING so the next wave picks it up.
                step.status = TaskStatus.PENDING
                step.error = error
                span.set(outcome="retrying", attempt=step.attempts)
                _log.info(
                    "retrying plan step",
                    extra={"step": step.id, "attempt": step.attempts, "error": error[:200]},
                )
                await self._emit(
                    "plan.step.retry", plan_id=plan.id, step=step.id, attempt=step.attempts
                )
                # Small backoff so a rate-limited or racing step is not hammered.
                await asyncio.sleep(min(2.0 * step.attempts, 5.0))
                return

            step.mark_failed(error)
            span.set(outcome="failed")
            await self._emit(
                "plan.step.finished", plan_id=plan.id, step=step.id, ok=False, error=error
            )

    async def _emit(self, name: str, **payload: Any) -> None:
        if self._events is not None:
            await self._events.emit(name, source="planner", **payload)


__all__ = ["ExecutionReport", "PlanScheduler", "StepExecutor"]
