"""A to-do list that survives restarts.

Distinct from :mod:`glaze.skills.builtin.memory`, which stores facts, and from
``datetime.set_timer``, which fires once in this session. A task is a piece of
work with a state: it is added, it sits there, and eventually it is done.

Stored as plain JSON in Glaze's data directory, so it is inspectable, editable
and syncable with whatever the user already uses.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.types import Permission, RiskLevel
from glaze.skills.base import Skill, SkillManifest
from glaze.skills.builtin._store import JsonStore, match_text, resolve_store_path
from glaze.skills.context import SkillContext
from glaze.tools.base import Tool, ToolArgs, ToolContext

PRIORITIES = {"low": 0, "normal": 1, "high": 2, "urgent": 3}


def _parse_due(text: str | None) -> str | None:
    """Accept ISO dates plus the handful of phrases people actually type."""
    if not text:
        return None
    raw = text.strip().lower()
    now = datetime.now().astimezone()
    shortcuts = {
        "today": now,
        "tomorrow": now + timedelta(days=1),
        "next week": now + timedelta(weeks=1),
        "next month": now + timedelta(days=30),
    }
    if raw in shortcuts:
        return shortcuts[raw].replace(hour=17, minute=0, second=0, microsecond=0).isoformat()
    weekdays = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
    if raw in weekdays:
        ahead = (weekdays.index(raw) - now.weekday()) % 7 or 7
        return (now + timedelta(days=ahead)).replace(
            hour=17, minute=0, second=0, microsecond=0
        ).isoformat()
    try:
        parsed = datetime.fromisoformat(text.strip())
    except ValueError as exc:
        raise ToolExecutionError(
            f"could not understand the due date {text!r}. Use an ISO date "
            "(2026-03-14 or 2026-03-14T17:00), or 'today', 'tomorrow', 'next week', "
            "or a weekday name."
        ) from exc
    return (parsed if parsed.tzinfo else parsed.replace(tzinfo=now.tzinfo)).isoformat()


def _overdue(task: dict[str, Any], now: datetime) -> bool:
    due = task.get("due")
    if not due or task.get("done"):
        return False
    try:
        return datetime.fromisoformat(due) < now
    except ValueError:
        return False


def _render(task: dict[str, Any], now: datetime) -> str:
    mark = "✓" if task.get("done") else "○"
    flags = []
    if task.get("priority") and task["priority"] != "normal":
        flags.append(task["priority"])
    if task.get("due"):
        due = task["due"][:16].replace("T", " ")
        flags.append(("OVERDUE " if _overdue(task, now) else "due ") + due)
    if task.get("tags"):
        flags.extend(f"#{t}" for t in task["tags"])
    suffix = f"  [{', '.join(flags)}]" if flags else ""
    return f"{mark} {task.get('title', '')}{suffix}  ({task.get('id', '')})"


class _TaskTool(Tool):
    permissions = frozenset({Permission.TASKS})
    tags = ("tasks", "personal")

    def __init__(self, store: JsonStore) -> None:
        super().__init__()
        self.store = store


class AddTaskTool(_TaskTool):
    name = "add"
    description = "Add a to-do item, optionally with a due date, priority and tags."
    risk = RiskLevel.LOW
    examples = ("remind me to call the dentist", "add 'file taxes' due next week")

    class Args(ToolArgs):
        title: str = Field(description="What needs doing.")
        due: str | None = Field(
            default=None, description="ISO date, or 'today'/'tomorrow'/'next week'/a weekday."
        )
        priority: Literal["low", "normal", "high", "urgent"] = "normal"
        tags: list[str] = Field(default_factory=list)
        notes: str = ""

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        if not args.title.strip():
            raise ToolExecutionError("a task needs a title")
        task = await self.store.add(
            {
                "title": args.title.strip(),
                "due": _parse_due(args.due),
                "priority": args.priority,
                "tags": [t.strip().lstrip("#") for t in args.tags if t.strip()],
                "notes": args.notes,
                "done": False,
                "completed_at": None,
            }
        )
        return {
            **task,
            "summary": f"Added: {_render(task, datetime.now().astimezone())}",
        }


class ListTasksTool(_TaskTool):
    name = "list"
    description = (
        "List tasks. Defaults to what is still outstanding, most urgent first, "
        "with overdue items flagged."
    )
    risk = RiskLevel.SAFE
    examples = ("what's on my list?", "what's overdue?")

    class Args(ToolArgs):
        status: Literal["open", "done", "all", "overdue", "today"] = "open"
        tag: str | None = None
        priority: Literal["low", "normal", "high", "urgent"] | None = None
        limit: int = Field(default=50, ge=1, le=500)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        now = datetime.now().astimezone()
        tasks = await self.store.all()

        if args.status == "open":
            tasks = [t for t in tasks if not t.get("done")]
        elif args.status == "done":
            tasks = [t for t in tasks if t.get("done")]
        elif args.status == "overdue":
            tasks = [t for t in tasks if _overdue(t, now)]
        elif args.status == "today":
            end = now.replace(hour=23, minute=59, second=59)
            tasks = [
                t
                for t in tasks
                if not t.get("done")
                and t.get("due")
                and datetime.fromisoformat(t["due"]) <= end
            ]

        if args.tag:
            needle = args.tag.lstrip("#").lower()
            tasks = [t for t in tasks if needle in [x.lower() for x in t.get("tags", [])]]
        if args.priority:
            tasks = [t for t in tasks if t.get("priority") == args.priority]

        # Overdue first, then by priority, then by due date.
        tasks.sort(
            key=lambda t: (
                not _overdue(t, now),
                -PRIORITIES.get(t.get("priority", "normal"), 1),
                t.get("due") or "9999",
            )
        )
        shown = tasks[: args.limit]
        overdue_count = sum(1 for t in tasks if _overdue(t, now))
        return {
            "count": len(tasks),
            "overdue": overdue_count,
            "tasks": shown,
            "summary": "\n".join(_render(t, now) for t in shown)
            or f"Nothing {args.status}.",
        }


class CompleteTaskTool(_TaskTool):
    name = "complete"
    description = "Mark a task as done (or reopen it)."
    risk = RiskLevel.LOW
    examples = ("mark the dentist task done",)

    class Args(ToolArgs):
        id: str | None = Field(default=None, description="Task id from tasks.list.")
        title: str | None = Field(
            default=None, description="Match by title instead, if the id is unknown."
        )
        reopen: bool = False

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        task = await _resolve(self.store, args.id, args.title)
        updated = await self.store.update(
            task["id"],
            {
                "done": not args.reopen,
                "completed_at": None if args.reopen else datetime.now(UTC).isoformat(),
            },
        )
        # `update` skips None values, so clear it explicitly when reopening.
        if args.reopen:
            records = await self.store.all()
            for record in records:
                if record["id"] == task["id"]:
                    record["completed_at"] = None
            await self.store.save(records)
        verb = "Reopened" if args.reopen else "Completed"
        return {**updated, "summary": f"{verb}: {updated['title']}"}


class UpdateTaskTool(_TaskTool):
    name = "update"
    description = "Change a task's title, due date, priority, tags or notes."
    risk = RiskLevel.LOW

    class Args(ToolArgs):
        id: str
        title: str | None = None
        due: str | None = None
        priority: Literal["low", "normal", "high", "urgent"] | None = None
        tags: list[str] | None = None
        notes: str | None = None

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        changes: dict[str, Any] = {
            "title": args.title,
            "priority": args.priority,
            "notes": args.notes,
        }
        if args.due is not None:
            changes["due"] = _parse_due(args.due)
        if args.tags is not None:
            changes["tags"] = [t.strip().lstrip("#") for t in args.tags]
        updated = await self.store.update(args.id, changes)
        return {**updated, "summary": f"Updated: {_render(updated, datetime.now().astimezone())}"}


class DeleteTaskTool(_TaskTool):
    name = "delete"
    description = "Remove a task permanently. Prefer tasks.complete for finished work."
    risk = RiskLevel.MEDIUM

    class Args(ToolArgs):
        id: str

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        task = await self.store.get(args.id)
        if task is None:
            raise ToolExecutionError(f"no task with id {args.id!r}")
        await self.store.delete(args.id)
        return f"Deleted: {task.get('title')}"


class SearchTasksTool(_TaskTool):
    name = "search"
    description = "Search tasks by title, notes or tag."
    risk = RiskLevel.SAFE

    class Args(ToolArgs):
        query: str
        include_done: bool = False
        limit: int = Field(default=25, ge=1, le=200)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        now = datetime.now().astimezone()
        tasks = [
            t
            for t in await self.store.all()
            if (args.include_done or not t.get("done"))
            and match_text(t, args.query, ("title", "notes", "tags"))
        ]
        return {
            "query": args.query,
            "count": len(tasks),
            "tasks": tasks[: args.limit],
            "summary": "\n".join(_render(t, now) for t in tasks[: args.limit]) or "No matches.",
        }


class TaskSummaryTool(_TaskTool):
    name = "summary"
    description = (
        "An overview of the list: how many are open, overdue, due today, and the "
        "breakdown by priority and tag."
    )
    risk = RiskLevel.SAFE
    examples = ("how am I doing on my tasks?",)

    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> dict[str, Any]:
        from collections import Counter

        now = datetime.now().astimezone()
        end_of_day = now.replace(hour=23, minute=59, second=59)
        tasks = await self.store.all()
        open_tasks = [t for t in tasks if not t.get("done")]
        overdue = [t for t in open_tasks if _overdue(t, now)]
        # Disjoint from `overdue`, so the two counts shown together add up.
        due_today = [
            t
            for t in open_tasks
            if t.get("due")
            and not _overdue(t, now)
            and datetime.fromisoformat(t["due"]) <= end_of_day
        ]
        by_priority = Counter(t.get("priority", "normal") for t in open_tasks)
        by_tag = Counter(tag for t in open_tasks for tag in t.get("tags", []))

        lines = [f"{len(open_tasks)} open, {len(tasks) - len(open_tasks)} completed"]
        if overdue:
            lines.append(f"⚠ {len(overdue)} overdue: " + ", ".join(t["title"] for t in overdue[:5]))
        if due_today:
            lines.append(f"{len(due_today)} due today")
        if by_priority:
            lines.append(
                "By priority: "
                + ", ".join(f"{k} {v}" for k, v in by_priority.most_common())
            )
        return {
            "total": len(tasks),
            "open": len(open_tasks),
            "completed": len(tasks) - len(open_tasks),
            "overdue": len(overdue),
            "due_today": len(due_today),
            "by_priority": dict(by_priority),
            "by_tag": dict(by_tag.most_common(10)),
            "summary": "\n".join(lines),
        }


class ClearCompletedTool(_TaskTool):
    name = "clear_completed"
    description = "Delete every completed task, tidying the list."
    risk = RiskLevel.MEDIUM
    parallel_safe = False

    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> str:
        tasks = await self.store.all()
        remaining = [t for t in tasks if not t.get("done")]
        removed = len(tasks) - len(remaining)
        if removed:
            await self.store.save(remaining)
        return f"Removed {removed} completed task(s); {len(remaining)} still open."


async def _resolve(store: JsonStore, task_id: str | None, title: str | None) -> dict[str, Any]:
    """Find a task by id, or by a unique title match."""
    if task_id:
        task = await store.get(task_id)
        if task is None:
            raise ToolExecutionError(f"no task with id {task_id!r}")
        return task
    if not title:
        raise ToolExecutionError("pass either `id` or `title`")

    needle = title.lower().strip()
    candidates = [
        t for t in await store.all() if needle in str(t.get("title", "")).lower()
    ]
    open_candidates = [t for t in candidates if not t.get("done")] or candidates
    if not open_candidates:
        raise ToolExecutionError(f"no task matching {title!r}")
    if len(open_candidates) > 1:
        listing = "; ".join(f"{t['title']} ({t['id']})" for t in open_candidates[:5])
        raise ToolExecutionError(
            f"{len(open_candidates)} tasks match {title!r} — pass an id. Candidates: {listing}"
        )
    return open_candidates[0]


class TasksSkill(Skill):
    """A durable to-do list."""

    def __init__(self) -> None:
        super().__init__()
        self._store: JsonStore | None = None

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="tasks",
            description="A persistent to-do list with due dates, priorities and tags.",
            version="1.0.0",
            permissions=frozenset({Permission.TASKS}),
            examples=(
                "add 'call the dentist' due tomorrow",
                "what's on my list?",
                "what's overdue?",
                "mark the taxes task done",
            ),
            tags=("personal", "tasks"),
            builtin=True,
        )

    async def setup(self, ctx: SkillContext) -> None:
        await super().setup(ctx)
        self._store = JsonStore(resolve_store_path(ctx, self.settings, "tasks.json"), prefix="task")

    def build_tools(self) -> Sequence[Tool]:
        assert self._store is not None  # noqa: S101
        return [
            AddTaskTool(self._store),
            ListTasksTool(self._store),
            CompleteTaskTool(self._store),
            UpdateTaskTool(self._store),
            DeleteTaskTool(self._store),
            SearchTasksTool(self._store),
            TaskSummaryTool(self._store),
            ClearCompletedTool(self._store),
        ]

    async def health(self) -> tuple[bool, str]:
        if self._store is None:
            return False, "not initialised"
        return True, f"task list: {self._store.path}"


SKILL = TasksSkill()

__all__ = ["SKILL", "TasksSkill"]
