"""Background routines: scheduled and autonomous tasks.

Lets Glaze act without being asked — a morning brief at 08:00, inbox triage
every thirty minutes.  Tasks are ordinary agent runs, so they get the same
planning, tools and safety policy; a scheduled task cannot do anything the user
could not have asked for interactively.

Scheduling is deliberately simple (fixed interval or a daily wall-clock time)
rather than full cron: the complexity of cron buys very little for a personal
assistant, and interval/daily covers what people actually configure.
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from glaze.config.schema import ScheduledTaskConfig, SchedulerConfig
from glaze.core.events import EventBus
from glaze.core.lifecycle import BaseService
from glaze.core.types import utc_now
from glaze.observability.logging import get_logger

_log = get_logger("runtime.scheduler")


def parse_interval(text: str) -> float:
    """Parse ``"30m"``, ``"2h"``, ``"1d"`` into seconds."""
    from glaze.skills.builtin.datetime import parse_duration

    return parse_duration(text)


@dataclass
class ScheduledTask:
    """A routine and its next fire time."""

    config: ScheduledTaskConfig
    next_run: datetime
    last_run: datetime | None = None
    runs: int = 0
    failures: int = 0
    last_result: str = ""

    @property
    def name(self) -> str:
        return self.config.name

    def schedule_next(self, *, now: datetime | None = None) -> None:
        now = now or utc_now()
        if self.config.every:
            self.next_run = now + timedelta(seconds=parse_interval(self.config.every))
            return
        if self.config.at:
            hour, _, minute = self.config.at.partition(":")
            target = now.replace(
                hour=int(hour), minute=int(minute or 0), second=0, microsecond=0
            )
            if target <= now:
                target += timedelta(days=1)
            self.next_run = target
            return
        # Neither interval nor time: never run again.
        self.next_run = now + timedelta(days=365 * 10)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "enabled": self.config.enabled,
            "schedule": self.config.every or self.config.at or "manual",
            "next_run": self.next_run.isoformat(),
            "last_run": self.last_run.isoformat() if self.last_run else None,
            "runs": self.runs,
            "failures": self.failures,
        }


class TaskScheduler(BaseService):
    """Runs configured routines on a timer."""

    name = "scheduler"

    def __init__(
        self,
        agent: Any,
        config: SchedulerConfig | None = None,
        *,
        events: EventBus | None = None,
        tick_seconds: float = 30.0,
        announce: Any = None,
    ) -> None:
        super().__init__()
        self.agent = agent
        self.config = config or SchedulerConfig()
        self._events = events
        self._tick = tick_seconds
        #: Optional coroutine called with (task, answer) for `announce: true`.
        self._announce = announce
        self.tasks: dict[str, ScheduledTask] = {}

    async def _on_start(self) -> None:
        now = utc_now()
        for entry in self.config.tasks:
            if not entry.enabled:
                continue
            task = ScheduledTask(config=entry, next_run=now)
            task.schedule_next(now=now)
            self.tasks[entry.name] = task
        if not self.tasks:
            _log.debug("no scheduled tasks configured")
            return
        self.spawn(self._loop(), name="glaze-scheduler")
        _log.info(
            "scheduler started",
            extra={"tasks": [t.to_dict() for t in self.tasks.values()]},
        )

    async def _loop(self) -> None:
        while True:
            await asyncio.sleep(self._tick)
            now = utc_now()
            due = [t for t in self.tasks.values() if t.config.enabled and t.next_run <= now]
            for task in due:
                # Sequential on purpose: two background agent runs racing for
                # the mouse or the same file is not worth the throughput.
                with contextlib.suppress(asyncio.CancelledError):
                    await self.run_task(task)

    async def run_task(self, task: ScheduledTask | str) -> str:
        """Execute one routine now."""
        if isinstance(task, str):
            resolved = self.tasks.get(task)
            if resolved is None:
                raise KeyError(f"no scheduled task called {task!r}")
            task = resolved

        _log.info("running scheduled task", extra={"task": task.name})
        await self._emit("scheduler.task.started", task=task.name)
        task.last_run = utc_now()
        task.runs += 1
        try:
            state = await self.agent.run(task.config.prompt)
            answer = state.answer or state.error or ""
            task.last_result = answer[:500]
            if state.status.value != "succeeded":
                task.failures += 1
        except Exception as exc:  # noqa: BLE001 - a bad routine must not stop the loop
            task.failures += 1
            answer = f"failed: {exc}"
            task.last_result = answer
            _log.warning("scheduled task failed", extra={"task": task.name, "error": str(exc)})
        finally:
            task.schedule_next()

        await self._emit("scheduler.task.finished", task=task.name, result=task.last_result)
        if task.config.announce and answer and self._announce is not None:
            with contextlib.suppress(Exception):
                await self._announce(task, answer)
        return answer

    def add_task(self, config: ScheduledTaskConfig) -> ScheduledTask:
        """Register a routine at runtime."""
        task = ScheduledTask(config=config, next_run=utc_now())
        task.schedule_next()
        self.tasks[config.name] = task
        return task

    def remove_task(self, name: str) -> bool:
        return self.tasks.pop(name, None) is not None

    def describe(self) -> list[dict[str, Any]]:
        return [t.to_dict() for t in self.tasks.values()]

    async def _emit(self, name: str, **payload: Any) -> None:
        if self._events is not None:
            await self._events.emit(name, source="scheduler", **payload)


__all__ = ["ScheduledTask", "TaskScheduler", "parse_interval"]
