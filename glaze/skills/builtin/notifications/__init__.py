"""Desktop notifications and reminders.

Uses whatever the platform provides — ``notify-send`` (Linux), ``osascript``
(macOS), PowerShell toasts (Windows) — and always falls back to publishing a
``notification.shown`` event so a headless install still surfaces the message
through the CLI or the voice pipeline.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import Field

from glaze.core.optional import platform_name, which
from glaze.core.types import Permission, RiskLevel
from glaze.observability.logging import get_logger
from glaze.skills.base import Skill, SkillManifest
from glaze.tools.base import Tool, ToolArgs, ToolContext

_log = get_logger("skills.notifications")

URGENCY_MAP = {"low": "low", "normal": "normal", "critical": "critical"}

#: Strong references to in-flight reminder tasks (see ReminderTool).
_pending_reminders: set[asyncio.Task[None]] = set()


async def send_notification(
    title: str, message: str, *, urgency: str = "normal", timeout_ms: int = 6000
) -> str:
    """Post a system notification; returns the backend that handled it."""
    system = platform_name()
    command: list[str] | None = None

    if system == "linux" and which("notify-send"):
        command = [
            "notify-send",
            "--app-name=Glaze",
            f"--urgency={URGENCY_MAP.get(urgency, 'normal')}",
            f"--expire-time={timeout_ms}",
            title,
            message,
        ]
    elif system == "macos" and which("osascript"):
        script = (
            f'display notification {_applescript_quote(message)} '
            f'with title {_applescript_quote(title)}'
        )
        command = ["osascript", "-e", script]
    elif system == "windows":
        script = (
            "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications,"
            " ContentType = WindowsRuntime] | Out-Null; "
            f"Write-Output '{title}: {message}'"
        )
        command = ["powershell", "-NoProfile", "-Command", script]

    if command is None:
        return "event-only"

    try:
        process = await asyncio.create_subprocess_exec(
            *command, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE
        )
        _out, err = await asyncio.wait_for(process.communicate(), timeout=10)
        if process.returncode != 0:
            _log.debug(
                "notification backend failed",
                extra={"backend": command[0], "error": err.decode(errors="replace")[:200]},
            )
            return "event-only"
        return command[0]
    except (OSError, TimeoutError) as exc:
        _log.debug("notification failed", extra={"error": str(exc)})
        return "event-only"


class NotifyTool(Tool):
    name = "notify"
    description = (
        "Show a desktop notification. Use for things the user should see even if "
        "they are not looking at this terminal."
    )
    permissions = frozenset({Permission.NOTIFICATIONS})
    risk = RiskLevel.LOW
    examples = ("remind me the build is done", "tell me when the timer finishes")

    class Args(ToolArgs):
        title: str = Field(description="Short headline.")
        message: str = Field(default="", description="Body text.")
        urgency: Literal["low", "normal", "critical"] = "normal"
        timeout_ms: int = Field(default=6000, ge=500, le=60000)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        backend = await send_notification(
            args.title, args.message, urgency=args.urgency, timeout_ms=args.timeout_ms
        )
        await ctx.emit(
            "notification.shown",
            title=args.title,
            message=args.message,
            urgency=args.urgency,
            backend=backend,
        )
        return {
            "delivered": True,
            "backend": backend,
            "summary": f"Notified: {args.title}"
            + (" (no desktop backend, shown in-app)" if backend == "event-only" else ""),
        }


class ReminderTool(Tool):
    name = "remind"
    description = (
        "Schedule a reminder for later in this session. For anything that must "
        "survive a restart, create a calendar event instead."
    )
    permissions = frozenset({Permission.NOTIFICATIONS})
    risk = RiskLevel.LOW

    class Args(ToolArgs):
        message: str
        after: str = Field(description="Delay, e.g. '10m', '2h'.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        from glaze.skills.builtin.datetime import parse_duration

        seconds = parse_duration(args.after)

        async def _fire() -> None:
            await asyncio.sleep(seconds)
            await send_notification("Glaze reminder", args.message)
            await ctx.emit("reminder.fired", message=args.message)

        # Hold a strong reference: a task with no owner can be garbage-collected
        # before it fires, which would make the reminder silently never arrive.
        task = asyncio.create_task(_fire(), name="glaze-reminder")
        _pending_reminders.add(task)
        task.add_done_callback(_pending_reminders.discard)
        return {
            "message": args.message,
            "in_seconds": seconds,
            "summary": f"I'll remind you in {args.after}: {args.message}",
        }


def _applescript_quote(text: str) -> str:
    escaped = text.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


class NotificationsSkill(Skill):
    """Tell the user something, wherever they are."""

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="notifications",
            description="Desktop notifications and short-lived reminders.",
            version="1.0.0",
            permissions=frozenset({Permission.NOTIFICATIONS}),
            examples=("remind me in 20 minutes to check the oven",),
            tags=("desktop", "core"),
            builtin=True,
        )

    def build_tools(self) -> Sequence[Tool]:
        return [NotifyTool(), ReminderTool()]

    async def health(self) -> tuple[bool, str]:
        system = platform_name()
        if system == "linux" and which("notify-send"):
            return True, "notify-send"
        if system == "macos" and which("osascript"):
            return True, "osascript"
        if system == "windows":
            return True, "powershell"
        return True, "degraded: no desktop backend, notifications surface in-app only"


SKILL = NotificationsSkill()

__all__ = ["SKILL", "NotificationsSkill", "send_notification"]
