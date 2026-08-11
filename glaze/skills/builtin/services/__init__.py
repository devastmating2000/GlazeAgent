"""System services: the daemons behind the applications.

"Why is Docker not responding?" and "restart the print spooler" are ordinary
requests, and answering them means talking to whatever service manager the
platform ships — systemd on most Linux, ``sc``/``net`` on Windows, ``launchctl``
on macOS. The differences are hidden here so the model asks for a service by
name and gets the same shape of answer everywhere.

Reading service state is safe. Starting, stopping and restarting are not: they
take capability away from whatever depended on the service, so they are HIGH
risk and require an explicit permission.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.optional import platform_name, which
from glaze.core.process import run
from glaze.core.types import Permission, RiskLevel
from glaze.skills.base import Skill, SkillManifest
from glaze.tools.base import Tool, ToolArgs, ToolContext

#: systemd list-units columns: UNIT LOAD ACTIVE SUB DESCRIPTION
_SYSTEMD_ROW = re.compile(r"^\s*(\S+\.\w+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(.*)$")


def _manager() -> str:
    """Which service manager this machine actually has."""
    system = platform_name()
    if system == "windows":
        return "sc"
    if system == "darwin":
        return "launchctl"
    if which("systemctl"):
        return "systemd"
    if which("service"):
        return "sysv"
    raise ToolExecutionError(
        "no supported service manager found (looked for systemctl and service)"
    )


class _ServiceTool(Tool):
    tags = ("services", "system", "daemon")

    async def health(self) -> tuple[bool, str]:
        try:
            return True, f"using {_manager()}"
        except ToolExecutionError as exc:
            return False, str(exc)


class ListServicesTool(_ServiceTool):
    name = "list"
    description = "List system services and whether each one is running."
    risk = RiskLevel.SAFE
    permissions = frozenset({Permission.SYSTEM_INFO})
    examples = ("what services are running?", "is postgres running?")

    class Args(ToolArgs):
        filter: str = Field(default="", description="Only services whose name contains this.")
        running_only: bool = False
        limit: int = Field(default=40, ge=1, le=300)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        manager = _manager()
        services = await _list_services(manager)

        needle = args.filter.lower()
        if needle:
            services = [s for s in services if needle in s["name"].lower()]
        if args.running_only:
            services = [s for s in services if s["running"]]

        shown = services[: args.limit]
        return {
            "manager": manager,
            "count": len(services),
            "services": shown,
            "summary": "\n".join(
                f"{'●' if s['running'] else '○'} {s['name']:<32} {s['state']}" for s in shown
            )
            or "No services matched.",
        }


class ServiceStatusTool(_ServiceTool):
    name = "status"
    description = (
        "Detailed status for one service: whether it is running, enabled at boot, "
        "and its most recent log lines if the platform provides them."
    )
    risk = RiskLevel.SAFE
    permissions = frozenset({Permission.SYSTEM_INFO})
    examples = ("why did nginx stop?", "is the ssh service enabled?")

    class Args(ToolArgs):
        name: str

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        manager = _manager()
        if manager == "systemd":
            result = await run(["systemctl", "status", args.name, "--no-pager", "--lines=15"])
            # systemctl exits 3 for "not running", which is an answer, not a failure.
            if result.exit_code not in (0, 3):
                raise ToolExecutionError(
                    result.stderr.strip() or f"could not read status for {args.name}"
                )
            enabled = await run(["systemctl", "is-enabled", args.name])
            active = await run(["systemctl", "is-active", args.name])
            return {
                "service": args.name,
                "state": active.stdout.strip() or "unknown",
                "running": active.stdout.strip() == "active",
                "enabled_at_boot": enabled.stdout.strip() == "enabled",
                "summary": result.stdout.strip() or result.stderr.strip(),
            }
        if manager == "sc":
            result = await run(["sc", "query", args.name])
            if not result.ok:
                raise ToolExecutionError(f"no service named {args.name!r}")
            running = "RUNNING" in result.stdout
            return {
                "service": args.name,
                "running": running,
                "state": "running" if running else "stopped",
                "summary": result.stdout.strip(),
            }
        result = await run(["launchctl", "list"] if manager == "launchctl" else ["service", args.name, "status"])
        return {
            "service": args.name,
            "running": args.name in result.stdout,
            "state": "running" if args.name in result.stdout else "stopped",
            "summary": result.stdout.strip() or result.stderr.strip(),
        }


class _ServiceControlTool(_ServiceTool):
    """Shared body for start/stop/restart — the only difference is the verb."""

    verb = "start"
    risk = RiskLevel.HIGH
    parallel_safe = False
    permissions = frozenset({Permission.SYSTEM_CONTROL})

    class Args(ToolArgs):
        name: str

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        manager = _manager()
        commands = {
            "systemd": ["systemctl", self.verb, args.name],
            "sysv": ["service", args.name, self.verb],
            "sc": (["sc", "start" if self.verb == "start" else "stop", args.name]),
            "launchctl": ["launchctl", "kickstart" if self.verb != "stop" else "kill", args.name],
        }
        command = commands[manager]
        result = await run(command, timeout=90)
        if not result.ok:
            detail = (result.stderr or result.stdout).strip()
            if "authentication" in detail.lower() or "permission" in detail.lower():
                raise ToolExecutionError(
                    f"not permitted to {self.verb} {args.name} — this needs administrator rights"
                )
            raise ToolExecutionError(detail or f"could not {self.verb} {args.name}")
        if ctx.journal is not None:
            ctx.journal.record(f"{self.verb}ed service {args.name}", tool=self.qualified_name)
        return f"{self.verb.capitalize()}ed {args.name}."


class StartServiceTool(_ServiceControlTool):
    name = "start"
    verb = "start"
    description = "Start a stopped system service."
    examples = ("start the docker service",)


class StopServiceTool(_ServiceControlTool):
    name = "stop"
    verb = "stop"
    description = (
        "Stop a running system service. Anything depending on it loses that "
        "capability until it is started again."
    )
    examples = ("stop the mysql service",)


class RestartServiceTool(_ServiceControlTool):
    name = "restart"
    verb = "restart"
    description = "Restart a service — stop it and start it again."
    examples = ("restart nginx",)


class ServiceLogsTool(_ServiceTool):
    name = "logs"
    description = "Recent log output for one service, newest last."
    risk = RiskLevel.SAFE
    permissions = frozenset({Permission.SYSTEM_INFO})
    examples = ("show me the nginx logs", "why did the service fail?")

    class Args(ToolArgs):
        name: str
        lines: int = Field(default=50, ge=1, le=1000)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        if not which("journalctl"):
            raise ToolExecutionError(
                "journalctl is not available — service logs are only readable on systemd systems"
            )
        result = await run(
            ["journalctl", "-u", args.name, "-n", str(args.lines), "--no-pager"], timeout=60
        )
        if not result.ok and not result.stdout:
            raise ToolExecutionError(result.stderr.strip() or "could not read the journal")
        return {
            "service": args.name,
            "lines": result.stdout.count("\n"),
            "summary": result.stdout.strip() or f"No log entries for {args.name}.",
        }


async def _list_services(manager: str) -> list[dict[str, Any]]:
    if manager == "systemd":
        result = await run(
            ["systemctl", "list-units", "--type=service", "--all", "--no-pager", "--plain"],
            timeout=60,
        )
        services = []
        for line in result.stdout.splitlines():
            match = _SYSTEMD_ROW.match(line)
            if not match or not match.group(1).endswith(".service"):
                continue
            unit, _load, active, sub, description = match.groups()
            services.append(
                {
                    "name": unit.removesuffix(".service"),
                    "state": f"{active}/{sub}",
                    "running": active == "active",
                    "description": description.strip(),
                }
            )
        return services

    if manager == "sc":
        result = await run(["sc", "query", "state=", "all"], timeout=60)
        services, current = [], {}
        for line in result.stdout.splitlines():
            if line.startswith("SERVICE_NAME:"):
                current = {"name": line.split(":", 1)[1].strip(), "description": ""}
            elif "STATE" in line and current:
                running = "RUNNING" in line
                current["state"] = "running" if running else "stopped"
                current["running"] = running
                services.append(current)
                current = {}
        return services

    if manager == "launchctl":
        result = await run(["launchctl", "list"], timeout=60)
        services = []
        for line in result.stdout.splitlines()[1:]:
            parts = line.split(maxsplit=2)
            if len(parts) == 3:
                services.append(
                    {
                        "name": parts[2],
                        "state": "running" if parts[0] != "-" else "stopped",
                        "running": parts[0] != "-",
                        "description": "",
                    }
                )
        return services

    result = await run(["service", "--status-all"], timeout=60)
    services = []
    for line in result.stdout.splitlines():
        stripped = line.strip()
        if len(stripped) > 4 and stripped[0] == "[":
            services.append(
                {
                    "name": stripped[4:].strip(),
                    "state": "running" if stripped[1] == "+" else "stopped",
                    "running": stripped[1] == "+",
                    "description": "",
                }
            )
    return services


class ServicesSkill(Skill):
    """Inspect and control the daemons behind the applications."""

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="services",
            description="List, inspect, start, stop and restart system services.",
            version="1.0.0",
            permissions=frozenset({Permission.SYSTEM_INFO, Permission.SYSTEM_CONTROL}),
            examples=(
                "is postgres running?",
                "restart nginx",
                "why did the docker service stop?",
            ),
            tags=("system", "services"),
            builtin=True,
        )

    def build_tools(self) -> Sequence[Tool]:
        return [
            ListServicesTool(),
            ServiceStatusTool(),
            StartServiceTool(),
            StopServiceTool(),
            RestartServiceTool(),
            ServiceLogsTool(),
        ]

    async def health(self) -> tuple[bool, str]:
        try:
            return True, f"service manager: {_manager()}"
        except ToolExecutionError as exc:
            return False, str(exc)


SKILL = ServicesSkill()

__all__ = ["SKILL", "ServicesSkill"]
