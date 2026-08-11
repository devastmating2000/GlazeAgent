"""Background jobs: work the assistant keeps doing while you carry on talking.

A five-minute index rebuild should not hold the conversation hostage.  These
tools let the model start something detached, check on it later, and report the
result at a natural moment instead of blocking on it.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.types import RiskLevel
from glaze.skills.base import Skill, SkillManifest
from glaze.tools.base import Tool, ToolArgs, ToolContext


class _JobTool(Tool):
    tags = ("jobs", "background", "async")

    @staticmethod
    def _manager(ctx: ToolContext) -> Any:
        if ctx.jobs is None:
            raise ToolExecutionError("background jobs are not available in this session")
        return ctx.jobs


class ListJobsTool(_JobTool):
    name = "list"
    description = "Show background work: what is running, what finished, what failed."
    risk = RiskLevel.SAFE
    examples = ("is that still running?", "what are you working on in the background?")

    class Args(ToolArgs):
        running_only: bool = False

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        manager = self._manager(ctx)
        jobs = manager.running() if args.running_only else manager.all()
        return {
            "count": len(jobs),
            "jobs": [job.to_dict() for job in jobs],
            "summary": "\n".join(job.render() for job in jobs) or "No background jobs.",
        }


class JobStatusTool(_JobTool):
    name = "status"
    description = "Check one background job by id or name, including its result if it finished."
    risk = RiskLevel.SAFE

    class Args(ToolArgs):
        id: str = Field(description="Job id or name.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        job = self._manager(ctx).get(args.id)
        if job is None:
            raise ToolExecutionError(f"no job matching {args.id!r} — use jobs.list to see them")
        payload = job.to_dict()
        if job.result is not None:
            payload["result"] = str(job.result)[:2000]
        payload["summary"] = job.render()
        return payload


class WaitForJobTool(_JobTool):
    name = "wait"
    description = (
        "Block until a background job finishes and return its result. Use only "
        "when the user is waiting on that specific outcome."
    )
    risk = RiskLevel.LOW
    timeout = 600.0

    class Args(ToolArgs):
        id: str
        timeout: float = Field(default=120.0, gt=0, le=600)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        manager = self._manager(ctx)
        try:
            job = await manager.wait(args.id, timeout=args.timeout)
        except TimeoutError as exc:
            raise ToolExecutionError(
                f"{args.id} is still running after {args.timeout:.0f}s — check back with jobs.status"
            ) from exc
        return {
            "id": job.id,
            "status": job.status.value,
            "duration_s": round(job.duration_s, 2),
            "result": str(job.result)[:2000] if job.result is not None else None,
            "summary": job.render(),
        }


class CancelJobTool(_JobTool):
    name = "cancel"
    description = "Stop a background job that is still running."
    risk = RiskLevel.MEDIUM
    parallel_safe = False

    class Args(ToolArgs):
        id: str

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        if not await self._manager(ctx).cancel(args.id):
            raise ToolExecutionError(f"{args.id} is not running — nothing to cancel")
        return f"Cancelled {args.id}."


class SleepTool(_JobTool):
    name = "wait_seconds"
    description = (
        "Pause for a short while before the next step. For letting an "
        "application finish launching or a download settle — not for polling."
    )
    risk = RiskLevel.SAFE
    tags = ("jobs", "timing")

    class Args(ToolArgs):
        seconds: float = Field(default=1.0, gt=0, le=60)
        reason: str = Field(default="", description="Why the pause is needed.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        await asyncio.sleep(args.seconds)
        return f"Waited {args.seconds:g}s" + (f" ({args.reason})" if args.reason else "") + "."


class JobsSkill(Skill):
    """Track and control work running in the background."""

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="jobs",
            description="Inspect, wait on and cancel background work.",
            version="1.0.0",
            permissions=frozenset(),
            examples=("is the backup finished?", "cancel that indexing job"),
            tags=("system", "background"),
            builtin=True,
        )

    def build_tools(self) -> Sequence[Tool]:
        return [
            ListJobsTool(),
            JobStatusTool(),
            WaitForJobTool(),
            CancelJobTool(),
            SleepTool(),
        ]


SKILL = JobsSkill()

__all__ = ["SKILL", "JobsSkill"]
