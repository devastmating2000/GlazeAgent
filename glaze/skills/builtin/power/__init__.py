"""Power: sleep, lock, shut down, and how much battery is left.

Every tool here that changes the machine's power state ends the user's session
in some way, so all of them are CRITICAL and confirmed — including the ones
that feel harmless. "Lock the screen" is recoverable; "shut down" loses
whatever was unsaved, and the model cannot tell which one the user meant from
a half-heard voice command.

The delay on shutdown and restart is deliberate: it gives a person who said the
wrong thing a window to cancel.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.optional import platform_name, which
from glaze.core.process import run
from glaze.core.types import Permission, RiskLevel
from glaze.skills.base import Skill, SkillManifest
from glaze.tools.base import Tool, ToolArgs, ToolContext


def _first_available(candidates: Sequence[list[str]]) -> list[str]:
    """The first command whose binary actually exists on this machine."""
    for command in candidates:
        if which(command[0]):
            return command
    raise ToolExecutionError(
        "no supported power command found (tried: "
        + ", ".join(command[0] for command in candidates)
        + ")"
    )


class _PowerTool(Tool):
    tags = ("power", "system")
    permissions = frozenset({Permission.SYSTEM_CONTROL})
    parallel_safe = False


class SleepTool(_PowerTool):
    name = "sleep"
    description = "Suspend the computer to RAM. Everything open stays open when it wakes."
    risk = RiskLevel.CRITICAL
    examples = ("put the computer to sleep", "suspend")

    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> str:
        system = platform_name()
        if system == "windows":
            command = ["rundll32.exe", "powrprof.dll,SetSuspendState", "0,1,0"]
        elif system == "darwin":
            command = ["pmset", "sleepnow"]
        else:
            command = _first_available([["systemctl", "suspend"], ["pm-suspend"]])
        result = await run(command, timeout=20)
        if not result.ok:
            raise ToolExecutionError((result.stderr or result.stdout).strip() or "suspend failed")
        return "Going to sleep."


class LockTool(_PowerTool):
    name = "lock"
    description = "Lock the screen, leaving everything running behind the lock screen."
    risk = RiskLevel.HIGH
    examples = ("lock my screen", "lock the computer")

    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> str:
        system = platform_name()
        if system == "windows":
            command = ["rundll32.exe", "user32.dll,LockWorkStation"]
        elif system == "darwin":
            command = ["pmset", "displaysleepnow"]
        else:
            command = _first_available(
                [
                    ["loginctl", "lock-session"],
                    ["xdg-screensaver", "lock"],
                    ["gnome-screensaver-command", "--lock"],
                ]
            )
        result = await run(command, timeout=15)
        if not result.ok:
            raise ToolExecutionError((result.stderr or result.stdout).strip() or "lock failed")
        return "Screen locked."


class ShutdownTool(_PowerTool):
    name = "shutdown"
    description = (
        "Shut the computer down after a short delay. Unsaved work in any open "
        "application is lost."
    )
    risk = RiskLevel.CRITICAL
    examples = ("shut down the computer", "power off in 5 minutes")

    class Args(ToolArgs):
        delay_minutes: int = Field(
            default=1,
            ge=0,
            le=1440,
            description="Grace period before the machine goes down, so a mistaken "
            "request can be cancelled.",
        )

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        system = platform_name()
        if system == "windows":
            command = ["shutdown", "/s", "/t", str(args.delay_minutes * 60)]
        elif system == "darwin":
            command = ["shutdown", "-h", f"+{args.delay_minutes}"]
        else:
            command = ["shutdown", "-h", f"+{args.delay_minutes}"]
        result = await run(command, timeout=20)
        if not result.ok:
            detail = (result.stderr or result.stdout).strip()
            if "must be root" in detail.lower() or "permission" in detail.lower():
                raise ToolExecutionError("shutting down requires administrator rights")
            raise ToolExecutionError(detail or "shutdown failed")
        return (
            f"Shutting down in {args.delay_minutes} minute(s). "
            "Use power.cancel to stop it."
        )


class RestartTool(_PowerTool):
    name = "restart"
    description = "Restart the computer after a short delay. Unsaved work is lost."
    risk = RiskLevel.CRITICAL
    examples = ("reboot the machine",)

    class Args(ToolArgs):
        delay_minutes: int = Field(default=1, ge=0, le=1440)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        system = platform_name()
        if system == "windows":
            command = ["shutdown", "/r", "/t", str(args.delay_minutes * 60)]
        else:
            command = ["shutdown", "-r", f"+{args.delay_minutes}"]
        result = await run(command, timeout=20)
        if not result.ok:
            raise ToolExecutionError((result.stderr or result.stdout).strip() or "restart failed")
        return f"Restarting in {args.delay_minutes} minute(s). Use power.cancel to stop it."


class CancelShutdownTool(_PowerTool):
    name = "cancel"
    description = "Cancel a scheduled shutdown or restart before it happens."
    risk = RiskLevel.LOW
    examples = ("cancel the shutdown", "stop the reboot")

    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> str:
        command = ["shutdown", "/a"] if platform_name() == "windows" else ["shutdown", "-c"]
        result = await run(command, timeout=15)
        if not result.ok:
            raise ToolExecutionError(
                (result.stderr or result.stdout).strip() or "nothing was scheduled"
            )
        return "Scheduled shutdown cancelled."


class PowerStatusTool(_PowerTool):
    name = "status"
    description = (
        "Battery charge, whether the machine is on mains power, and the active "
        "power profile."
    )
    risk = RiskLevel.SAFE
    permissions = frozenset({Permission.SYSTEM_INFO})
    parallel_safe = True
    examples = ("how much battery is left?", "am I plugged in?")

    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> dict[str, Any]:
        payload: dict[str, Any] = {"platform": platform_name()}

        try:
            psutil = __import__("psutil")
        except ImportError:
            psutil = None

        if psutil is not None and hasattr(psutil, "sensors_battery"):
            battery = psutil.sensors_battery()
            if battery is not None:
                payload["percent"] = round(battery.percent, 1)
                payload["plugged_in"] = bool(battery.power_plugged)
                if battery.secsleft and battery.secsleft > 0:
                    payload["minutes_remaining"] = battery.secsleft // 60

        if which("powerprofilesctl"):
            profile = await run(["powerprofilesctl", "get"], timeout=10)
            if profile.ok:
                payload["profile"] = profile.stdout.strip()

        if "percent" not in payload:
            payload["summary"] = "No battery detected — this looks like a desktop machine."
            return payload

        state = "on mains" if payload.get("plugged_in") else "on battery"
        remaining = (
            f", about {payload['minutes_remaining']} min left"
            if "minutes_remaining" in payload
            else ""
        )
        payload["summary"] = f"{payload['percent']}% {state}{remaining}."
        return payload


class PowerSkill(Skill):
    """Sleep, lock, shut down, restart, and report battery state."""

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="power",
            description="Control the machine's power state and read battery status.",
            version="1.0.0",
            permissions=frozenset({Permission.SYSTEM_CONTROL, Permission.SYSTEM_INFO}),
            examples=("lock my screen", "how much battery is left?", "shut down in 10 minutes"),
            tags=("system", "power"),
            builtin=True,
        )

    def build_tools(self) -> Sequence[Tool]:
        return [
            PowerStatusTool(),
            LockTool(),
            SleepTool(),
            ShutdownTool(),
            RestartTool(),
            CancelShutdownTool(),
        ]


SKILL = PowerSkill()

__all__ = ["SKILL", "PowerSkill"]
