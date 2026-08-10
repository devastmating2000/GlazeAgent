"""Machine telemetry: CPU, memory, disks, battery, network, processes, sensors.

Uses ``psutil`` when installed and falls back to ``/proc`` and shell utilities
otherwise, so the skill is useful on a bare Linux box with nothing extra
installed — which is exactly where you most want to ask "why is this slow?".
"""

from __future__ import annotations

import os
import platform
import shutil
import socket
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import Field

from glaze.core.optional import have, platform_name
from glaze.core.types import Permission, RiskLevel
from glaze.core.utils.asyncio_utils import to_thread
from glaze.core.utils.timing import humanize_bytes, humanize_duration
from glaze.skills.base import Skill, SkillManifest
from glaze.tools.base import Tool, ToolArgs, ToolContext


def _psutil() -> Any | None:
    if not have("psutil"):
        return None
    import psutil  # noqa: PLC0415

    return psutil


class SystemInfoTool(Tool):
    name = "info"
    description = "Operating system, hostname, architecture, Python version and uptime."
    permissions = frozenset({Permission.SYSTEM_INFO})
    risk = RiskLevel.SAFE

    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> dict[str, Any]:
        def _collect() -> dict[str, Any]:
            data: dict[str, Any] = {
                "platform": platform_name(),
                "system": platform.system(),
                "release": platform.release(),
                "machine": platform.machine(),
                "hostname": socket.gethostname(),
                "python": platform.python_version(),
                "cpu_count": os.cpu_count(),
            }
            ps = _psutil()
            if ps is not None:
                import time

                data["uptime"] = humanize_duration(time.time() - ps.boot_time())
                data["users"] = [u.name for u in ps.users()]
            elif Path("/proc/uptime").exists():
                seconds = float(Path("/proc/uptime").read_text().split()[0])
                data["uptime"] = humanize_duration(seconds)
            return data

        return await to_thread(_collect)


class ResourceUsageTool(Tool):
    name = "resources"
    description = (
        "Current CPU, memory and swap usage. Ask this first when the user says "
        "the machine feels slow."
    )
    permissions = frozenset({Permission.SYSTEM_INFO})
    risk = RiskLevel.SAFE
    examples = ("how much RAM am I using?", "why is my computer slow?")

    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> dict[str, Any]:
        def _collect() -> dict[str, Any]:
            ps = _psutil()
            if ps is not None:
                memory = ps.virtual_memory()
                swap = ps.swap_memory()
                return {
                    "cpu_percent": ps.cpu_percent(interval=0.3),
                    "cpu_per_core": ps.cpu_percent(interval=0.1, percpu=True),
                    "load_average": list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
                    "memory": {
                        "total": humanize_bytes(memory.total),
                        "used": humanize_bytes(memory.used),
                        "available": humanize_bytes(memory.available),
                        "percent": memory.percent,
                    },
                    "swap": {
                        "total": humanize_bytes(swap.total),
                        "used": humanize_bytes(swap.used),
                        "percent": swap.percent,
                    },
                }
            return _linux_resources()

        return await to_thread(_collect)


class DiskUsageTool(Tool):
    name = "disks"
    description = "Free and used space for mounted filesystems."
    permissions = frozenset({Permission.SYSTEM_INFO})
    risk = RiskLevel.SAFE

    class Args(ToolArgs):
        path: str | None = Field(default=None, description="Report a single path instead of all mounts.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> Any:
        def _collect() -> Any:
            if args.path:
                usage = shutil.disk_usage(str(ctx.resolve_path(args.path)))
                return {
                    "path": args.path,
                    "total": humanize_bytes(usage.total),
                    "used": humanize_bytes(usage.used),
                    "free": humanize_bytes(usage.free),
                    "percent": round(usage.used / usage.total * 100, 1) if usage.total else 0,
                }
            ps = _psutil()
            mounts = []
            if ps is not None:
                for partition in ps.disk_partitions(all=False):
                    try:
                        usage = ps.disk_usage(partition.mountpoint)
                    except (PermissionError, OSError):
                        continue
                    mounts.append(
                        {
                            "device": partition.device,
                            "mountpoint": partition.mountpoint,
                            "fstype": partition.fstype,
                            "total": humanize_bytes(usage.total),
                            "used": humanize_bytes(usage.used),
                            "free": humanize_bytes(usage.free),
                            "percent": usage.percent,
                        }
                    )
            else:
                usage = shutil.disk_usage("/")
                mounts.append(
                    {
                        "mountpoint": "/",
                        "total": humanize_bytes(usage.total),
                        "used": humanize_bytes(usage.used),
                        "free": humanize_bytes(usage.free),
                        "percent": round(usage.used / usage.total * 100, 1) if usage.total else 0,
                    }
                )
            return {"mounts": mounts}

        return await to_thread(_collect)


class BatteryTool(Tool):
    name = "battery"
    description = "Battery charge, time remaining and whether the machine is plugged in."
    permissions = frozenset({Permission.SYSTEM_INFO})
    risk = RiskLevel.SAFE

    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> dict[str, Any]:
        def _collect() -> dict[str, Any]:
            ps = _psutil()
            if ps is not None and hasattr(ps, "sensors_battery"):
                battery = ps.sensors_battery()
                if battery is not None:
                    remaining = (
                        None
                        if battery.secsleft in (getattr(ps, "POWER_TIME_UNLIMITED", -1), getattr(ps, "POWER_TIME_UNKNOWN", -2))
                        else humanize_duration(battery.secsleft)
                    )
                    return {
                        "percent": round(battery.percent, 1),
                        "plugged_in": battery.power_plugged,
                        "time_remaining": remaining,
                        "summary": f"{battery.percent:.0f}% "
                        + ("(charging)" if battery.power_plugged else f"({remaining or 'unknown'} left)"),
                    }
            # Linux sysfs fallback.
            for base in Path("/sys/class/power_supply").glob("BAT*"):
                try:
                    capacity = int((base / "capacity").read_text().strip())
                    status = (base / "status").read_text().strip()
                    return {
                        "percent": capacity,
                        "plugged_in": status.lower() in ("charging", "full"),
                        "status": status,
                        "summary": f"{capacity}% ({status})",
                    }
                except (OSError, ValueError):
                    continue
            return {"available": False, "summary": "No battery detected (desktop or VM)."}

        return await to_thread(_collect)


class NetworkTool(Tool):
    name = "network"
    description = "Network interfaces, addresses and throughput counters."
    permissions = frozenset({Permission.SYSTEM_INFO})
    risk = RiskLevel.SAFE

    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> dict[str, Any]:
        def _collect() -> dict[str, Any]:
            ps = _psutil()
            result: dict[str, Any] = {"hostname": socket.gethostname()}
            if ps is not None:
                interfaces: dict[str, list[str]] = {}
                for name, addresses in ps.net_if_addrs().items():
                    interfaces[name] = [
                        a.address for a in addresses if a.family in (socket.AF_INET, socket.AF_INET6)
                    ]
                counters = ps.net_io_counters()
                result["interfaces"] = interfaces
                result["sent"] = humanize_bytes(counters.bytes_sent)
                result["received"] = humanize_bytes(counters.bytes_recv)
                result["connections"] = len(ps.net_connections(kind="inet"))
            else:
                try:
                    result["ip"] = socket.gethostbyname(socket.gethostname())
                except OSError:
                    result["ip"] = None
            return result

        return await to_thread(_collect)


class TemperatureTool(Tool):
    name = "temperatures"
    description = "CPU and component temperatures, plus fan speeds where exposed."
    permissions = frozenset({Permission.SYSTEM_INFO})
    risk = RiskLevel.SAFE

    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> dict[str, Any]:
        def _collect() -> dict[str, Any]:
            ps = _psutil()
            readings: dict[str, Any] = {}
            if ps is not None and hasattr(ps, "sensors_temperatures"):
                for name, entries in (ps.sensors_temperatures() or {}).items():
                    readings[name] = [
                        {"label": e.label or name, "current": e.current, "high": e.high}
                        for e in entries
                    ]
                if hasattr(ps, "sensors_fans"):
                    fans = ps.sensors_fans() or {}
                    if fans:
                        readings["fans"] = {
                            k: [e.current for e in v] for k, v in fans.items()
                        }
            if not readings:
                for zone in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
                    try:
                        milli = int((zone / "temp").read_text().strip())
                        kind = (zone / "type").read_text().strip()
                        readings.setdefault("thermal", []).append(
                            {"label": kind, "current": milli / 1000}
                        )
                    except (OSError, ValueError):
                        continue
            return readings or {"available": False, "summary": "No temperature sensors exposed."}

        return await to_thread(_collect)


class ProcessesTool(Tool):
    name = "processes"
    description = "Top processes by CPU or memory, optionally filtered by name."
    permissions = frozenset({Permission.SYSTEM_INFO})
    risk = RiskLevel.SAFE
    examples = ("what's eating my CPU?", "is Spotify running?")

    class Args(ToolArgs):
        sort_by: str = Field(default="cpu", description="'cpu' or 'memory'.")
        limit: int = Field(default=10, ge=1, le=100)
        name_contains: str | None = None

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        def _collect() -> dict[str, Any]:
            ps = _psutil()
            if ps is None:
                return {
                    "available": False,
                    "summary": "Process listing needs psutil: pip install 'glaze-agent[system]'",
                }
            processes = []
            for proc in ps.process_iter(["pid", "name", "username", "cpu_percent", "memory_percent"]):
                try:
                    info = proc.info
                    if args.name_contains and args.name_contains.lower() not in (info.get("name") or "").lower():
                        continue
                    processes.append(
                        {
                            "pid": info["pid"],
                            "name": info.get("name"),
                            "user": info.get("username"),
                            "cpu_percent": round(info.get("cpu_percent") or 0.0, 1),
                            "memory_percent": round(info.get("memory_percent") or 0.0, 2),
                        }
                    )
                except (ps.NoSuchProcess, ps.AccessDenied):
                    continue
            key = "memory_percent" if args.sort_by.startswith("mem") else "cpu_percent"
            processes.sort(key=lambda p: p[key], reverse=True)
            return {"count": len(processes), "processes": processes[: args.limit]}

        return await to_thread(_collect)


class KillProcessTool(Tool):
    name = "kill_process"
    description = "Terminate a process by PID. Always asks for confirmation."
    permissions = frozenset({Permission.PROCESS_CONTROL})
    risk = RiskLevel.HIGH
    parallel_safe = False

    class Args(ToolArgs):
        pid: int = Field(gt=0)
        force: bool = Field(default=False, description="SIGKILL instead of SIGTERM.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        def _kill() -> dict[str, Any]:
            ps = _psutil()
            if ps is None:
                import signal

                os.kill(args.pid, signal.SIGKILL if args.force else signal.SIGTERM)
                return {"pid": args.pid, "summary": f"Signalled process {args.pid}."}
            process = ps.Process(args.pid)
            name = process.name()
            process.kill() if args.force else process.terminate()
            return {"pid": args.pid, "name": name, "summary": f"Terminated {name} ({args.pid})."}

        return await to_thread(_kill)


def _linux_resources() -> dict[str, Any]:
    """CPU/memory from ``/proc`` when psutil is unavailable."""
    result: dict[str, Any] = {}
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        values: dict[str, int] = {}
        for line in meminfo.read_text().splitlines():
            key, _, rest = line.partition(":")
            parts = rest.split()
            if parts and parts[0].isdigit():
                values[key] = int(parts[0]) * 1024
        total = values.get("MemTotal", 0)
        available = values.get("MemAvailable", 0)
        result["memory"] = {
            "total": humanize_bytes(total),
            "available": humanize_bytes(available),
            "used": humanize_bytes(total - available),
            "percent": round((total - available) / total * 100, 1) if total else 0,
        }
    if hasattr(os, "getloadavg"):
        load = os.getloadavg()
        result["load_average"] = list(load)
        cores = os.cpu_count() or 1
        result["cpu_percent"] = round(min(100.0, load[0] / cores * 100), 1)
    result["note"] = "install psutil for richer telemetry: pip install 'glaze-agent[system]'"
    return result


class SystemSkill(Skill):
    """Know what the machine is doing."""

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="system",
            description="CPU, memory, disks, battery, network, temperatures and processes.",
            version="1.0.0",
            permissions=frozenset({Permission.SYSTEM_INFO, Permission.PROCESS_CONTROL}),
            examples=(
                "how much battery do I have left?",
                "what's using all my CPU?",
                "am I running out of disk space?",
            ),
            requires=("psutil",),
            extra="system",
            tags=("system", "core"),
            builtin=True,
        )

    def build_tools(self) -> Sequence[Tool]:
        return [
            SystemInfoTool(),
            ResourceUsageTool(),
            DiskUsageTool(),
            BatteryTool(),
            NetworkTool(),
            TemperatureTool(),
            ProcessesTool(),
            KillProcessTool(),
        ]

    async def health(self) -> tuple[bool, str]:
        if have("psutil"):
            return True, "psutil available"
        return True, "degraded: psutil not installed, using /proc fallbacks"


SKILL = SystemSkill()

__all__ = ["SKILL", "SystemSkill"]
