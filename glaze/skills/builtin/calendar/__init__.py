"""Calendar backed by a local iCalendar file.

Deliberately local-first: events live in a plain ``.ics`` under the Glaze data
directory, which means the skill works with no accounts, no OAuth and no network
— and the file can be imported into Google Calendar, Apple Calendar or Thunderbird
whenever the user wants it elsewhere.

The iCalendar reader/writer here is minimal but standards-shaped (VEVENT with
DTSTART/DTEND/SUMMARY/UID); it round-trips its own output and reads the common
subset other tools emit.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.types import Permission, RiskLevel, new_id
from glaze.core.utils.asyncio_utils import to_thread
from glaze.skills.base import Skill, SkillManifest
from glaze.skills.context import SkillContext
from glaze.tools.base import Tool, ToolArgs, ToolContext

ICS_TIME = "%Y%m%dT%H%M%SZ"


@dataclass(slots=True)
class Event:
    summary: str
    start: datetime
    end: datetime
    uid: str = field(default_factory=lambda: new_id("evt"))
    description: str = ""
    location: str = ""
    reminder_minutes: int | None = None

    def to_ics(self) -> str:
        lines = [
            "BEGIN:VEVENT",
            f"UID:{self.uid}",
            f"DTSTAMP:{datetime.now(UTC).strftime(ICS_TIME)}",
            f"DTSTART:{self.start.astimezone(UTC).strftime(ICS_TIME)}",
            f"DTEND:{self.end.astimezone(UTC).strftime(ICS_TIME)}",
            f"SUMMARY:{_escape(self.summary)}",
        ]
        if self.description:
            lines.append(f"DESCRIPTION:{_escape(self.description)}")
        if self.location:
            lines.append(f"LOCATION:{_escape(self.location)}")
        if self.reminder_minutes is not None:
            lines.extend(
                [
                    "BEGIN:VALARM",
                    "ACTION:DISPLAY",
                    f"DESCRIPTION:{_escape(self.summary)}",
                    f"TRIGGER:-PT{self.reminder_minutes}M",
                    "END:VALARM",
                ]
            )
        lines.append("END:VEVENT")
        return "\r\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        duration = (self.end - self.start).total_seconds() / 60
        return {
            "uid": self.uid,
            "summary": self.summary,
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "duration_minutes": int(duration),
            "location": self.location,
            "description": self.description,
        }

    def render(self) -> str:
        when = self.start.astimezone().strftime("%a %d %b %H:%M")
        until = self.end.astimezone().strftime("%H:%M")
        where = f" @ {self.location}" if self.location else ""
        return f"{when}–{until}  {self.summary}{where}"


class CalendarStore:
    """Reads and writes a single ``.ics`` file."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def _read_sync(self) -> list[Event]:
        if not self.path.exists():
            return []
        text = self.path.read_text(encoding="utf-8")
        events: list[Event] = []
        for block in re.findall(r"BEGIN:VEVENT(.*?)END:VEVENT", text, re.DOTALL):
            fields = dict(_parse_block(block))
            start = _parse_time(fields.get("DTSTART"))
            end = _parse_time(fields.get("DTEND")) or (
                start + timedelta(hours=1) if start else None
            )
            if start is None or end is None:
                continue
            events.append(
                Event(
                    uid=fields.get("UID") or new_id("evt"),
                    summary=_unescape(fields.get("SUMMARY", "(untitled)")),
                    description=_unescape(fields.get("DESCRIPTION", "")),
                    location=_unescape(fields.get("LOCATION", "")),
                    start=start,
                    end=end,
                )
            )
        return sorted(events, key=lambda e: e.start)

    def _write_sync(self, events: Sequence[Event]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        body = "\r\n".join(
            [
                "BEGIN:VCALENDAR",
                "VERSION:2.0",
                "PRODID:-//Glaze//Agent//EN",
                "CALSCALE:GREGORIAN",
                *[e.to_ics() for e in events],
                "END:VCALENDAR",
                "",
            ]
        )
        self.path.write_text(body, encoding="utf-8")

    async def all(self) -> list[Event]:
        return await to_thread(self._read_sync)

    async def save(self, events: Sequence[Event]) -> None:
        await to_thread(self._write_sync, list(events))

    async def add(self, event: Event) -> Event:
        events = await self.all()
        events.append(event)
        await self.save(sorted(events, key=lambda e: e.start))
        return event

    async def remove(self, uid: str) -> bool:
        events = await self.all()
        remaining = [e for e in events if e.uid != uid]
        if len(remaining) == len(events):
            return False
        await self.save(remaining)
        return True


def parse_when(text: str, *, default_duration_minutes: int = 60) -> tuple[datetime, datetime]:
    """Parse a start time from ISO-8601 or a small set of natural phrases.

    Anything more elaborate is the model's job — it can compute an exact ISO
    timestamp with ``datetime.now``/``datetime.date_math`` and pass that in.
    """
    raw = text.strip().lower()
    now = datetime.now().astimezone()

    try:
        start = datetime.fromisoformat(text.strip())
        if start.tzinfo is None:
            start = start.replace(tzinfo=now.tzinfo)
        return start, start + timedelta(minutes=default_duration_minutes)
    except ValueError:
        pass

    time_match = re.search(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)?", raw)
    hour, minute = 9, 0
    if time_match:
        hour = int(time_match.group(1))
        minute = int(time_match.group(2) or 0)
        meridiem = time_match.group(3)
        if meridiem == "pm" and hour < 12:
            hour += 12
        elif meridiem == "am" and hour == 12:
            hour = 0

    day = now
    if "tomorrow" in raw:
        day = now + timedelta(days=1)
    elif "today" in raw or "tonight" in raw:
        day = now
    else:
        weekdays = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
        for index, name in enumerate(weekdays):
            if name in raw:
                ahead = (index - now.weekday()) % 7 or 7
                day = now + timedelta(days=ahead)
                break

    start = day.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if start < now and "tomorrow" not in raw and not time_match:
        start += timedelta(days=1)
    return start, start + timedelta(minutes=default_duration_minutes)


class CreateEventTool(Tool):
    name = "create_event"
    description = (
        "Add an event to the calendar. Prefer an exact ISO-8601 `start` — call "
        "datetime.now first if you need to resolve 'tomorrow'."
    )
    permissions = frozenset({Permission.CALENDAR})
    risk = RiskLevel.MEDIUM
    examples = ("put dentist at 3pm tomorrow in my calendar",)

    class Args(ToolArgs):
        summary: str = Field(description="Event title.")
        start: str = Field(description="ISO-8601 timestamp, or a phrase like 'tomorrow 15:00'.")
        duration_minutes: int = Field(default=60, ge=5, le=1440)
        location: str = ""
        description: str = ""
        reminder_minutes: int | None = Field(
            default=None, description="Alarm this many minutes before the start."
        )

    args_model = Args

    def __init__(self, store: CalendarStore) -> None:
        super().__init__()
        self._store = store

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        start, _ = parse_when(args.start, default_duration_minutes=args.duration_minutes)
        event = Event(
            summary=args.summary,
            start=start,
            end=start + timedelta(minutes=args.duration_minutes),
            location=args.location,
            description=args.description,
            reminder_minutes=args.reminder_minutes,
        )
        await self._store.add(event)
        return {**event.to_dict(), "summary_text": f"Added: {event.render()}"}


class ListEventsTool(Tool):
    name = "list_events"
    description = "List upcoming calendar events."
    permissions = frozenset({Permission.CALENDAR})
    risk = RiskLevel.SAFE
    examples = ("what's on my calendar today?", "am I free on Friday?")

    class Args(ToolArgs):
        days: int = Field(default=7, ge=1, le=365, description="Look this far ahead.")
        include_past: bool = False
        limit: int = Field(default=50, ge=1, le=200)

    args_model = Args

    def __init__(self, store: CalendarStore) -> None:
        super().__init__()
        self._store = store

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        now = datetime.now().astimezone()
        horizon = now + timedelta(days=args.days)
        events = [
            e
            for e in await self._store.all()
            if (args.include_past or e.end >= now) and e.start <= horizon
        ][: args.limit]
        return {
            "count": len(events),
            "events": [e.to_dict() for e in events],
            "summary": "\n".join(e.render() for e in events)
            or f"Nothing scheduled in the next {args.days} day(s).",
        }


class UpdateEventTool(Tool):
    name = "update_event"
    description = "Change an existing event, identified by uid."
    permissions = frozenset({Permission.CALENDAR})
    risk = RiskLevel.MEDIUM

    class Args(ToolArgs):
        uid: str
        summary: str | None = None
        start: str | None = None
        duration_minutes: int | None = Field(default=None, ge=5, le=1440)
        location: str | None = None
        description: str | None = None

    args_model = Args

    def __init__(self, store: CalendarStore) -> None:
        super().__init__()
        self._store = store

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        events = await self._store.all()
        target = next((e for e in events if e.uid == args.uid), None)
        if target is None:
            raise ToolExecutionError(f"no event with uid {args.uid}")
        if args.summary is not None:
            target.summary = args.summary
        if args.location is not None:
            target.location = args.location
        if args.description is not None:
            target.description = args.description
        duration = args.duration_minutes or int((target.end - target.start).total_seconds() // 60)
        if args.start is not None:
            target.start, _ = parse_when(args.start, default_duration_minutes=duration)
        target.end = target.start + timedelta(minutes=duration)
        await self._store.save(sorted(events, key=lambda e: e.start))
        return {**target.to_dict(), "summary_text": f"Updated: {target.render()}"}


class DeleteEventTool(Tool):
    name = "delete_event"
    description = "Remove an event by uid."
    permissions = frozenset({Permission.CALENDAR})
    risk = RiskLevel.HIGH

    class Args(ToolArgs):
        uid: str

    args_model = Args

    def __init__(self, store: CalendarStore) -> None:
        super().__init__()
        self._store = store

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        removed = await self._store.remove(args.uid)
        if not removed:
            raise ToolExecutionError(f"no event with uid {args.uid}")
        return "Event deleted."


class FreeBusyTool(Tool):
    name = "free_slots"
    description = "Find free time slots on a given day."
    permissions = frozenset({Permission.CALENDAR})
    risk = RiskLevel.SAFE
    examples = ("when am I free tomorrow?",)

    class Args(ToolArgs):
        date: str = Field(default="today", description="ISO date, 'today' or 'tomorrow'.")
        day_start: str = Field(default="09:00")
        day_end: str = Field(default="18:00")
        minimum_minutes: int = Field(default=30, ge=5, le=480)

    args_model = Args

    def __init__(self, store: CalendarStore) -> None:
        super().__init__()
        self._store = store

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        now = datetime.now().astimezone()
        if args.date.lower() == "today":
            day = now.date()
        elif args.date.lower() == "tomorrow":
            day = (now + timedelta(days=1)).date()
        else:
            day = datetime.fromisoformat(args.date).date()

        start_hour, start_minute = (int(p) for p in args.day_start.split(":"))
        end_hour, end_minute = (int(p) for p in args.day_end.split(":"))
        window_start = datetime.combine(day, datetime.min.time()).replace(
            hour=start_hour, minute=start_minute, tzinfo=now.tzinfo
        )
        window_end = window_start.replace(hour=end_hour, minute=end_minute)

        busy = sorted(
            (
                (max(e.start, window_start), min(e.end, window_end))
                for e in await self._store.all()
                if e.start < window_end and e.end > window_start
            ),
            key=lambda span: span[0],
        )

        free: list[dict[str, str]] = []
        cursor = window_start
        for busy_start, busy_end in busy:
            if (busy_start - cursor).total_seconds() >= args.minimum_minutes * 60:
                free.append({"from": cursor.isoformat(), "to": busy_start.isoformat()})
            cursor = max(cursor, busy_end)
        if (window_end - cursor).total_seconds() >= args.minimum_minutes * 60:
            free.append({"from": cursor.isoformat(), "to": window_end.isoformat()})

        return {
            "date": str(day),
            "free_slots": free,
            "summary": "\n".join(
                f"• {datetime.fromisoformat(s['from']).strftime('%H:%M')}–"
                f"{datetime.fromisoformat(s['to']).strftime('%H:%M')}"
                for s in free
            )
            or "No free slots in that window.",
        }


def _parse_block(block: str) -> list[tuple[str, str]]:
    """Parse VEVENT properties, handling RFC 5545 line folding."""
    unfolded = re.sub(r"\r?\n[ \t]", "", block)
    pairs: list[tuple[str, str]] = []
    for line in unfolded.splitlines():
        if ":" not in line:
            continue
        name, _, value = line.partition(":")
        pairs.append((name.split(";")[0].strip().upper(), value.strip()))
    return pairs


def _parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    cleaned = value.strip()
    for fmt in (ICS_TIME, "%Y%m%dT%H%M%S", "%Y%m%d"):
        try:
            parsed = datetime.strptime(cleaned, fmt)
            return parsed.replace(tzinfo=UTC) if fmt == ICS_TIME else parsed.astimezone()
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(cleaned)
    except ValueError:
        return None


def _escape(text: str) -> str:
    return (
        text.replace("\\", "\\\\").replace(";", r"\;").replace(",", r"\,").replace("\n", r"\n")
    )


def _unescape(text: str) -> str:
    return (
        text.replace(r"\n", "\n").replace(r"\,", ",").replace(r"\;", ";").replace("\\\\", "\\")
    )


class CalendarSkill(Skill):
    """A calendar that works offline."""

    def __init__(self) -> None:
        super().__init__()
        self._store: CalendarStore | None = None

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="calendar",
            description="Create, list, update and delete events in a local iCalendar file.",
            version="1.0.0",
            permissions=frozenset({Permission.CALENDAR}),
            examples=(
                "what's on my calendar today?",
                "book a dentist appointment for Friday at 3",
                "when am I free tomorrow?",
            ),
            tags=("personal",),
            builtin=True,
        )

    async def setup(self, ctx: SkillContext) -> None:
        await super().setup(ctx)
        configured = self.settings.get("path")
        if configured:
            path = Path(str(configured)).expanduser()
        elif ctx.config is not None:
            path = Path(ctx.config.paths.data_dir) / "calendar.ics"
        else:
            path = ctx.ensure_data_dir() / "calendar.ics"
        self._store = CalendarStore(path)

    def build_tools(self) -> Sequence[Tool]:
        assert self._store is not None  # noqa: S101
        return [
            ListEventsTool(self._store),
            CreateEventTool(self._store),
            UpdateEventTool(self._store),
            DeleteEventTool(self._store),
            FreeBusyTool(self._store),
        ]

    async def health(self) -> tuple[bool, str]:
        if self._store is None:
            return False, "not initialised"
        return True, f"calendar file: {self._store.path}"


SKILL = CalendarSkill()

__all__ = ["SKILL", "CalendarSkill", "CalendarStore", "Event", "parse_when"]
