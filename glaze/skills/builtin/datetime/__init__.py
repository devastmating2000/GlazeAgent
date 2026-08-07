"""Time, dates, timers and reminders.

Deliberately the smallest skill in the tree — it doubles as the worked example
in ``docs/skills.md``.
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Sequence
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from glaze.core.types import Permission, RiskLevel, new_id
from glaze.skills.base import Skill, SkillManifest
from glaze.skills.context import SkillContext
from glaze.tools.base import Tool, ToolArgs, ToolContext
from pydantic import Field

_DURATION = re.compile(r"(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>ms|s|sec|secs|seconds?|m|min|mins|minutes?|h|hr|hrs|hours?|d|days?)")


def parse_duration(text: str) -> float:
    """Parse ``"5m"``, ``"1h30m"``, ``"90 seconds"`` into seconds.

    Raises ``ValueError`` when nothing parses, so a typo surfaces as a tool
    error the model can correct rather than a silent zero-second timer.
    """
    total = 0.0
    matched = False
    for match in _DURATION.finditer(text.lower()):
        matched = True
        value = float(match.group("value"))
        unit = match.group("unit")
        if unit == "ms":
            total += value / 1000
        elif unit.startswith("s"):
            total += value
        elif unit.startswith("m") and not unit.startswith("ms"):
            total += value * 60
        elif unit.startswith("h"):
            total += value * 3600
        elif unit.startswith("d"):
            total += value * 86400
    if not matched:
        raise ValueError(f"could not understand the duration {text!r} (try '5m', '90s', '1h30m')")
    return total


def resolve_timezone(name: str | None) -> Any:
    if not name:
        return datetime.now().astimezone().tzinfo
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError(f"unknown timezone {name!r}") from exc


@dataclass
class _Timer:
    id: str
    label: str
    fires_at: datetime
    task: asyncio.Task[None] | None = None


class _TimerRegistry:
    """In-process timers; survives for the life of the session."""

    def __init__(self) -> None:
        self.timers: dict[str, _Timer] = {}

    def active(self) -> list[_Timer]:
        now = datetime.now(UTC)
        return sorted(
            (t for t in self.timers.values() if t.fires_at > now), key=lambda t: t.fires_at
        )


_timers = _TimerRegistry()


class NowTool(Tool):
    name = "now"
    description = (
        "Current date and time. Use this before any reasoning about 'today', "
        "'tomorrow', deadlines or schedules — never guess the date."
    )
    risk = RiskLevel.SAFE
    examples = ("what time is it?", "what's today's date?")

    class Args(ToolArgs):
        timezone: str | None = Field(
            default=None, description="IANA timezone, e.g. 'Europe/Lisbon'. Defaults to local."
        )

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        zone_name = args.timezone or (ctx.config.general.timezone if ctx.config else None)
        moment = datetime.now(resolve_timezone(zone_name))
        return {
            "iso": moment.isoformat(),
            "date": moment.strftime("%Y-%m-%d"),
            "time": moment.strftime("%H:%M:%S"),
            "day_of_week": moment.strftime("%A"),
            "timezone": str(moment.tzinfo),
            "utc_offset": moment.strftime("%z"),
            "summary": moment.strftime("%A, %d %B %Y at %H:%M"),
        }


class ConvertTimezoneTool(Tool):
    name = "convert_timezone"
    description = "Convert a date/time between timezones."
    risk = RiskLevel.SAFE

    class Args(ToolArgs):
        moment: str = Field(description="ISO-8601 timestamp, or 'now'.")
        to_timezone: str = Field(description="Target IANA timezone.")
        from_timezone: str | None = Field(
            default=None, description="Source timezone when `moment` has no offset."
        )

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, str]:
        if args.moment.strip().lower() == "now":
            source = datetime.now(resolve_timezone(args.from_timezone))
        else:
            source = datetime.fromisoformat(args.moment)
            if source.tzinfo is None:
                source = source.replace(tzinfo=resolve_timezone(args.from_timezone))
        target = source.astimezone(resolve_timezone(args.to_timezone))
        return {
            "source": source.isoformat(),
            "converted": target.isoformat(),
            "summary": f"{source.strftime('%H:%M %Z')} is {target.strftime('%H:%M %Z')}",
        }


class SetTimerTool(Tool):
    name = "set_timer"
    description = (
        "Start a countdown timer. Emits a `timer.elapsed` event and a desktop "
        "notification when it finishes."
    )
    risk = RiskLevel.LOW
    permissions = frozenset({Permission.NOTIFICATIONS})
    examples = ("set a 10 minute timer", "remind me in 2 hours to stretch")

    class Args(ToolArgs):
        duration: str = Field(description="How long, e.g. '5m', '90s', '1h30m'.")
        label: str = Field(default="timer", description="What the timer is for.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        seconds = parse_duration(args.duration)
        timer = _Timer(
            id=new_id("timer"),
            label=args.label,
            fires_at=datetime.now(UTC) + timedelta(seconds=seconds),
        )

        async def _fire() -> None:
            try:
                await asyncio.sleep(seconds)
            except asyncio.CancelledError:
                return
            await ctx.emit("timer.elapsed", timer_id=timer.id, label=timer.label, seconds=seconds)

        timer.task = asyncio.create_task(_fire(), name=f"glaze-timer-{timer.id}")
        _timers.timers[timer.id] = timer
        return {
            "timer_id": timer.id,
            "label": timer.label,
            "seconds": seconds,
            "fires_at": timer.fires_at.isoformat(),
            "summary": f"Timer '{timer.label}' set for {args.duration}.",
        }


class ListTimersTool(Tool):
    name = "list_timers"
    description = "List timers that have not fired yet."
    risk = RiskLevel.SAFE
    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> list[dict[str, Any]]:
        now = datetime.now(UTC)
        return [
            {
                "timer_id": t.id,
                "label": t.label,
                "fires_at": t.fires_at.isoformat(),
                "remaining_s": round((t.fires_at - now).total_seconds(), 1),
            }
            for t in _timers.active()
        ]


class CancelTimerTool(Tool):
    name = "cancel_timer"
    description = "Cancel a timer by id."
    risk = RiskLevel.LOW

    class Args(ToolArgs):
        timer_id: str

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        timer = _timers.timers.pop(args.timer_id, None)
        if timer is None:
            return f"No timer with id {args.timer_id}."
        if timer.task is not None:
            timer.task.cancel()
        return f"Cancelled timer '{timer.label}'."


class DateMathTool(Tool):
    name = "date_math"
    description = "Add or subtract a duration from a date, or measure the gap between two dates."
    risk = RiskLevel.SAFE

    class Args(ToolArgs):
        start: str = Field(default="now", description="ISO-8601 date/time, or 'now'.")
        add: str | None = Field(default=None, description="Duration to add, e.g. '3d', '-2h'.")
        until: str | None = Field(
            default=None, description="Measure the interval from `start` to this date instead."
        )

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        base = (
            datetime.now(resolve_timezone(ctx.config.general.timezone if ctx.config else None))
            if args.start.strip().lower() == "now"
            else datetime.fromisoformat(args.start)
        )
        if args.until:
            target = datetime.fromisoformat(args.until)
            if (target.tzinfo is None) != (base.tzinfo is None):
                target = target.replace(tzinfo=base.tzinfo) if target.tzinfo is None else target
            delta = target - base
            return {
                "from": base.isoformat(),
                "to": target.isoformat(),
                "days": delta.days,
                "seconds": delta.total_seconds(),
                "summary": f"{abs(delta.days)} days ({abs(delta.total_seconds()) / 3600:.1f} hours)",
            }
        if not args.add:
            return {"result": base.isoformat(), "summary": base.strftime("%A, %d %B %Y at %H:%M")}
        negative = args.add.strip().startswith("-")
        seconds = parse_duration(args.add.lstrip("+-"))
        result = base + timedelta(seconds=-seconds if negative else seconds)
        return {
            "result": result.isoformat(),
            "summary": result.strftime("%A, %d %B %Y at %H:%M"),
        }


class DateTimeSkill(Skill):
    """Dates, times, timezone conversion and timers."""

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="datetime",
            description="Current time and date, timezone conversion, date arithmetic and timers.",
            version="1.0.0",
            permissions=frozenset({Permission.NOTIFICATIONS}),
            examples=(
                "what time is it in Tokyo?",
                "set a 10 minute timer for the pasta",
                "how many days until 25 December?",
            ),
            tags=("core", "time"),
            builtin=True,
        )

    def build_tools(self) -> Sequence[Tool]:
        return [
            NowTool(),
            ConvertTimezoneTool(),
            DateMathTool(),
            SetTimerTool(),
            ListTimersTool(),
            CancelTimerTool(),
        ]

    async def teardown(self) -> None:
        for timer in list(_timers.timers.values()):
            if timer.task is not None:
                timer.task.cancel()
        _timers.timers.clear()


SKILL = DateTimeSkill()

__all__ = ["SKILL", "DateTimeSkill", "parse_duration"]
