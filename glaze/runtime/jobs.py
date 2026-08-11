"""Background jobs: work that outlives the turn that started it.

The scheduler answers "run this at 08:00 every weekday".  This answers something
different and just as necessary: "start indexing my documents, tell me when it's
done, and let me keep talking to you meanwhile".

A desktop assistant that blocks its conversation on a five-minute job is not a
desktop assistant.  Jobs run detached, report progress, survive being ignored,
and publish an event when they land so the agent can mention it at a natural
moment rather than interrupting mid-sentence.

Every job holds a strong reference in :attr:`JobManager._jobs`; a fire-and-forget
``create_task`` is how background work silently vanishes under garbage
collection, and that bug is very hard to see from a transcript.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

from glaze.core.errors import GlazeError
from glaze.core.events import EventBus
from glaze.core.lifecycle import BaseService
from glaze.core.types import JSONObject, new_id, utc_now
from glaze.core.utils.text import truncate
from glaze.observability.logging import get_logger

_log = get_logger("runtime.jobs")

JobFactory = Callable[[], Awaitable[Any]]


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def finished(self) -> bool:
        return self in {JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED}


class JobError(GlazeError):
    code = "job_failed"


@dataclass
class Job:
    """One unit of background work."""

    name: str
    id: str = field(default_factory=lambda: new_id("job"))
    status: JobStatus = JobStatus.QUEUED
    description: str = ""
    progress: float = 0.0
    message: str = ""
    result: Any = None
    error: str | None = None
    created_at: datetime = field(default_factory=utc_now)
    started_at: datetime | None = None
    finished_at: datetime | None = None
    task: asyncio.Task[Any] | None = field(default=None, repr=False)

    @property
    def duration_s(self) -> float:
        if self.started_at is None:
            return 0.0
        return ((self.finished_at or utc_now()) - self.started_at).total_seconds()

    def report(self, progress: float, message: str = "") -> None:
        """Called by the job body to say how far along it is."""
        self.progress = max(0.0, min(1.0, progress))
        if message:
            self.message = message

    def render(self) -> str:
        bar = f"{self.progress:.0%}" if self.status is JobStatus.RUNNING else self.status.value
        line = f"{self.name} [{bar}]"
        if self.message:
            line += f" — {self.message}"
        if self.error:
            line += f" — {truncate(self.error, 120)}"
        return line

    def to_dict(self) -> JSONObject:
        return {
            "id": self.id,
            "name": self.name,
            "status": self.status.value,
            "description": self.description,
            "progress": round(self.progress, 2),
            "message": self.message,
            "error": self.error,
            "duration_s": round(self.duration_s, 2),
            "created_at": self.created_at.isoformat(),
            "finished_at": self.finished_at.isoformat() if self.finished_at else None,
        }


class JobManager(BaseService):
    """Runs, tracks and reports background work.

    Concurrency is capped: a desktop assistant sharing a laptop with the user's
    actual work has no business saturating it.
    """

    name = "jobs"

    def __init__(
        self,
        *,
        events: EventBus | None = None,
        max_concurrent: int = 3,
        history: int = 50,
    ) -> None:
        super().__init__()
        self._events = events
        self._history = history
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []
        self._semaphore = asyncio.Semaphore(max_concurrent)

    # -- submission --------------------------------------------------------- #
    def submit(
        self,
        name: str,
        factory: JobFactory,
        *,
        description: str = "",
    ) -> Job:
        """Start work in the background and return its handle immediately.

        ``factory`` is a zero-argument callable returning an awaitable, not a
        coroutine object — so the coroutine is only created once a concurrency
        slot is free, and an unstarted job never leaves an un-awaited coroutine
        warning behind if the manager shuts down first.
        """
        job = Job(name=name, description=description)
        self._jobs[job.id] = job
        self._order.append(job.id)
        self._trim()
        job.task = self.spawn(self._run(job, factory), name=f"job:{name}")
        return job

    async def _run(self, job: Job, factory: JobFactory) -> None:
        async with self._semaphore:
            job.status = JobStatus.RUNNING
            job.started_at = utc_now()
            await self._emit("job.started", job=job.name, id=job.id)
            try:
                job.result = await factory()
            except asyncio.CancelledError:
                job.status = JobStatus.CANCELLED
                job.finished_at = utc_now()
                await self._emit("job.cancelled", job=job.name, id=job.id)
                raise
            except Exception as exc:  # noqa: BLE001 - reported, never propagated
                job.status = JobStatus.FAILED
                job.error = f"{type(exc).__name__}: {exc}"
                job.finished_at = utc_now()
                _log.warning("background job failed", extra={"job": job.name, "error": job.error})
                await self._emit("job.failed", job=job.name, id=job.id, error=job.error)
                return
            job.status = JobStatus.SUCCEEDED
            job.progress = 1.0
            job.finished_at = utc_now()
            _log.info(
                "background job finished",
                extra={"job": job.name, "duration_s": round(job.duration_s, 2)},
            )
            await self._emit(
                "job.finished",
                job=job.name,
                id=job.id,
                duration_s=round(job.duration_s, 2),
                summary=truncate(str(job.result), 300) if job.result is not None else "",
            )

    # -- inspection ---------------------------------------------------------- #
    def get(self, job_id: str) -> Job | None:
        if job_id in self._jobs:
            return self._jobs[job_id]
        # Names are what a user will actually say; resolve the newest match.
        matches = [job for job in self.all() if job.name == job_id]
        return matches[-1] if matches else None

    def all(self) -> list[Job]:
        return [self._jobs[jid] for jid in self._order if jid in self._jobs]

    def running(self) -> list[Job]:
        return [job for job in self.all() if job.status is JobStatus.RUNNING]

    def pending_results(self) -> list[Job]:
        """Finished jobs whose outcome has not been reported to the user yet."""
        return [job for job in self.all() if job.status.finished and not job.message.startswith("✓")]

    def render(self, *, limit: int = 20) -> str:
        jobs = self.all()[-limit:]
        return "\n".join(job.render() for job in jobs) if jobs else "No background jobs."

    def to_dict(self) -> JSONObject:
        return {
            "running": len(self.running()),
            "total": len(self._jobs),
            "jobs": [job.to_dict() for job in self.all()],
        }

    # -- control ------------------------------------------------------------- #
    async def cancel(self, job_id: str) -> bool:
        job = self.get(job_id)
        if job is None or job.task is None or job.status.finished:
            return False
        job.task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await job.task
        job.status = JobStatus.CANCELLED
        job.finished_at = job.finished_at or utc_now()
        return True

    async def wait(self, job_id: str, *, timeout: float | None = None) -> Job:
        """Block until a job finishes. Raises :class:`JobError` if it failed."""
        job = self.get(job_id)
        if job is None:
            raise JobError(f"unknown job {job_id!r}")
        if job.task is not None and not job.status.finished:
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait_for(asyncio.shield(job.task), timeout)
        if job.status is JobStatus.FAILED:
            raise JobError(f"{job.name} failed: {job.error}")
        return job

    async def drain(self, *, timeout: float = 30.0) -> list[Job]:
        """Wait for everything in flight — used on shutdown."""
        pending = [job.task for job in self.running() if job.task is not None]
        if pending:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait(pending, timeout=timeout)
        return self.all()

    def _trim(self) -> None:
        overflow = len(self._order) - self._history
        for job_id in self._order[:overflow] if overflow > 0 else []:
            job = self._jobs.get(job_id)
            if job is not None and not job.status.finished:
                continue  # never evict something still running
            self._jobs.pop(job_id, None)
        self._order = [jid for jid in self._order if jid in self._jobs]

    async def _emit(self, name: str, **payload: Any) -> None:
        if self._events is not None:
            await self._events.emit(name, source="jobs", **payload)

    async def _on_stop(self) -> None:
        for job in self.running():
            job.status = JobStatus.CANCELLED
            job.finished_at = utc_now()


def summarise(jobs: Sequence[Job]) -> str:
    """One line for the CLI status bar."""
    running = sum(1 for job in jobs if job.status is JobStatus.RUNNING)
    failed = sum(1 for job in jobs if job.status is JobStatus.FAILED)
    if not running and not failed:
        return ""
    parts = []
    if running:
        parts.append(f"{running} running")
    if failed:
        parts.append(f"{failed} failed")
    return "background: " + ", ".join(parts)


__all__ = ["Job", "JobError", "JobManager", "JobStatus", "summarise"]
