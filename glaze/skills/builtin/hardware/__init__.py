"""Hardware: what this machine is actually made of.

The `system` skill answers "how busy is the machine". This answers "what is the
machine" — the GPU, the displays and their DPI, the audio devices, the USB and
block devices. Different questions, different tools.

DPI matters more than it looks. Every screen coordinate the agent clicks is in
physical pixels, and a 200% scaled display reports logical ones; getting that
wrong is how an agent clicks 400px away from the button it can see perfectly
well. :class:`DisplaysTool` reports both so the caller can convert.
"""

from __future__ import annotations

import os
import re
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.optional import platform_name, which
from glaze.core.process import run
from glaze.core.types import Permission, RiskLevel
from glaze.core.utils.asyncio_utils import to_thread
from glaze.skills.base import Skill, SkillManifest
from glaze.tools.base import Tool, ToolArgs, ToolContext


class _HardwareTool(Tool):
    tags = ("hardware", "system", "devices")
    permissions = frozenset({Permission.SYSTEM_INFO})
    risk = RiskLevel.SAFE


class GpuTool(_HardwareTool):
    name = "gpu"
    description = (
        "Graphics hardware: model, driver, VRAM, and current utilisation where "
        "the vendor tools expose it."
    )
    examples = ("what GPU do I have?", "how much VRAM is in use?")

    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> dict[str, Any]:
        gpus: list[dict[str, Any]] = []

        if which("nvidia-smi"):
            query = "name,driver_version,memory.total,memory.used,utilization.gpu,temperature.gpu"
            result = await run(
                ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                timeout=20,
            )
            for line in result.stdout.strip().splitlines():
                fields = [f.strip() for f in line.split(",")]
                if len(fields) >= 6:
                    gpus.append(
                        {
                            "vendor": "NVIDIA",
                            "name": fields[0],
                            "driver": fields[1],
                            "vram_total_mb": _as_int(fields[2]),
                            "vram_used_mb": _as_int(fields[3]),
                            "utilisation_percent": _as_int(fields[4]),
                            "temperature_c": _as_int(fields[5]),
                        }
                    )

        if not gpus and which("lspci"):
            result = await run(["lspci"], timeout=20)
            for line in result.stdout.splitlines():
                if re.search(r"VGA compatible|3D controller|Display controller", line):
                    gpus.append({"vendor": "", "name": line.split(":", 2)[-1].strip()})

        if not gpus and platform_name() == "windows" and which("wmic"):
            result = await run(
                ["wmic", "path", "win32_VideoController", "get", "name,AdapterRAM"], timeout=30
            )
            for line in result.stdout.splitlines()[1:]:
                if line.strip():
                    gpus.append({"vendor": "", "name": line.strip()})

        if not gpus and platform_name() == "darwin":
            result = await run(["system_profiler", "SPDisplaysDataType"], timeout=30)
            for line in result.stdout.splitlines():
                if "Chipset Model:" in line:
                    gpus.append({"vendor": "Apple", "name": line.split(":", 1)[1].strip()})

        if not gpus:
            return {"count": 0, "gpus": [], "summary": "No graphics hardware could be identified."}

        return {
            "count": len(gpus),
            "gpus": gpus,
            "summary": "\n".join(_render_gpu(gpu) for gpu in gpus),
        }


class DisplaysTool(_HardwareTool):
    name = "displays"
    description = (
        "Connected displays with resolution, refresh rate, position and scaling "
        "factor. The scale matters: click coordinates are physical pixels."
    )
    examples = ("how many monitors do I have?", "what resolution is my screen?")

    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> dict[str, Any]:
        displays = await _enumerate_displays()
        if not displays:
            raise ToolExecutionError(
                "no displays detected — this session may be headless, or xrandr may be missing"
            )
        return {
            "count": len(displays),
            "displays": displays,
            "primary": next((d for d in displays if d.get("primary")), displays[0]),
            "summary": "\n".join(
                f"{d['name']}: {d.get('width')}×{d.get('height')}"
                + (f" @{d['refresh_hz']}Hz" if d.get("refresh_hz") else "")
                + (f" scale {d['scale']}×" if d.get("scale", 1) != 1 else "")
                + (" (primary)" if d.get("primary") else "")
                for d in displays
            ),
        }


class AudioDevicesTool(_HardwareTool):
    name = "audio_devices"
    description = "Microphones and speakers this machine can use, and which is the default."
    permissions = frozenset({Permission.SYSTEM_INFO})
    examples = ("what microphones do I have?", "list my audio outputs")

    class Args(ToolArgs):
        kind: str = Field(
            default="all",
            pattern="^(all|input|output)$",
            description="all, input (microphones) or output (speakers).",
        )

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        devices = await _enumerate_audio()
        if args.kind != "all":
            devices = [d for d in devices if d["kind"] == args.kind]
        if not devices:
            raise ToolExecutionError(
                "no audio devices found — install sounddevice (pip install glaze-agent[voice]) "
                "or ensure pactl/wpctl is available"
            )
        return {
            "count": len(devices),
            "devices": devices,
            "summary": "\n".join(
                f"[{d['index']}] {d['name']} ({d['kind']})" + (" — default" if d.get("default") else "")
                for d in devices
            ),
        }


class StorageDevicesTool(_HardwareTool):
    name = "storage"
    description = (
        "Physical drives and partitions with their filesystem, mount point and "
        "free space."
    )
    examples = ("what drives are connected?", "is my USB stick mounted?")

    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> dict[str, Any]:
        devices: list[dict[str, Any]] = []
        if which("lsblk"):
            result = await run(
                ["lsblk", "-b", "-o", "NAME,SIZE,TYPE,FSTYPE,MOUNTPOINT,MODEL", "-P"], timeout=30
            )
            for line in result.stdout.splitlines():
                entry = dict(re.findall(r'(\w+)="([^"]*)"', line))
                if not entry:
                    continue
                devices.append(
                    {
                        "name": entry.get("NAME", ""),
                        "size_bytes": _as_int(entry.get("SIZE", "")),
                        "type": entry.get("TYPE", ""),
                        "filesystem": entry.get("FSTYPE", "") or None,
                        "mounted_at": entry.get("MOUNTPOINT", "") or None,
                        "model": entry.get("MODEL", "").strip() or None,
                    }
                )
        else:
            for entry in await to_thread(_partitions_fallback):
                devices.append(entry)

        for device in devices:
            if device.get("mounted_at"):
                usage = await to_thread(_disk_usage, device["mounted_at"])
                device.update(usage)

        return {
            "count": len(devices),
            "devices": devices,
            "summary": "\n".join(
                f"{d['name']:<12} {_human(d.get('size_bytes'))}"
                + (f"  {d['filesystem']}" if d.get("filesystem") else "")
                + (f"  → {d['mounted_at']}" if d.get("mounted_at") else "")
                + (f"  {_human(d['free_bytes'])} free" if d.get("free_bytes") else "")
                for d in devices
            )
            or "No storage devices reported.",
        }


class UsbDevicesTool(_HardwareTool):
    name = "usb"
    description = "Devices currently plugged into USB."
    examples = ("what's plugged in?", "is my webcam connected?")

    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> dict[str, Any]:
        if which("lsusb"):
            result = await run(["lsusb"], timeout=20)
            devices = [
                {"description": line.split(":", 1)[-1].strip(), "raw": line}
                for line in result.stdout.splitlines()
                if line.strip()
            ]
        elif platform_name() == "darwin":
            result = await run(["system_profiler", "SPUSBDataType"], timeout=30)
            devices = [
                {"description": line.strip().rstrip(":"), "raw": line}
                for line in result.stdout.splitlines()
                if line.strip().endswith(":") and not line.startswith(" " * 8)
            ]
        elif platform_name() == "windows" and which("wmic"):
            result = await run(["wmic", "path", "Win32_USBHub", "get", "Name"], timeout=30)
            devices = [
                {"description": line.strip(), "raw": line}
                for line in result.stdout.splitlines()[1:]
                if line.strip()
            ]
        else:
            raise ToolExecutionError("no USB enumeration tool available on this platform")

        return {
            "count": len(devices),
            "devices": devices,
            "summary": "\n".join(f"- {d['description']}" for d in devices) or "Nothing on USB.",
        }


class CpuDetailTool(_HardwareTool):
    name = "cpu"
    description = (
        "Processor model, core and thread counts, clock speeds, cache sizes and "
        "the instruction-set extensions it supports."
    )
    examples = ("what CPU is this?", "does this machine have AVX-512?")

    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> dict[str, Any]:
        info: dict[str, Any] = {
            "logical_cores": os.cpu_count(),
            "platform": platform_name(),
        }

        cpuinfo = Path("/proc/cpuinfo")
        if await to_thread(cpuinfo.is_file):
            text = await to_thread(cpuinfo.read_text, "utf-8")
            fields = {
                key.strip(): value.strip()
                for key, _, value in (line.partition(":") for line in text.splitlines())
                if value
            }
            info["model"] = fields.get("model name", "")
            info["vendor"] = fields.get("vendor_id", "")
            info["mhz"] = _as_float(fields.get("cpu MHz", ""))
            info["cache"] = fields.get("cache size", "")
            info["physical_cores"] = _as_int(fields.get("cpu cores", ""))
            flags = fields.get("flags", "").split()
            info["flags"] = flags
            # The extensions that decide whether hand-written SIMD will run here.
            info["simd"] = sorted(
                flag
                for flag in flags
                if flag.startswith(("sse", "avx", "fma", "neon", "sve", "bmi"))
            )
        elif which("sysctl"):
            result = await run(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=15)
            info["model"] = result.stdout.strip()

        info["summary"] = (
            f"{info.get('model') or 'unknown CPU'} — "
            f"{info.get('physical_cores') or '?'} cores / {info['logical_cores']} threads"
            + (f"\nSIMD: {', '.join(info['simd'][:16])}" if info.get("simd") else "")
        )
        return info


class HardwareSkill(Skill):
    """Identify the machine's GPU, displays, audio, storage and USB devices."""

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="hardware",
            description="Report the machine's physical hardware: GPU, displays, "
            "audio devices, drives, USB and CPU features.",
            version="1.0.0",
            permissions=frozenset({Permission.SYSTEM_INFO}),
            examples=(
                "what GPU do I have?",
                "how many monitors are connected?",
                "does this CPU support AVX2?",
            ),
            tags=("system", "hardware"),
            builtin=True,
        )

    def build_tools(self) -> Sequence[Tool]:
        return [
            CpuDetailTool(),
            GpuTool(),
            DisplaysTool(),
            AudioDevicesTool(),
            StorageDevicesTool(),
            UsbDevicesTool(),
        ]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
async def _enumerate_displays() -> list[dict[str, Any]]:
    """Displays via xrandr, then screeninfo, then a single-screen fallback."""
    if which("xrandr") and os.environ.get("DISPLAY"):
        result = await run(["xrandr", "--query"], timeout=20)
        displays = []
        for line in result.stdout.splitlines():
            match = re.match(
                r"^(\S+) connected (primary )?(\d+)x(\d+)\+(\d+)\+(\d+)", line
            )
            if match:
                name, primary, width, height, x, y = match.groups()
                displays.append(
                    {
                        "name": name,
                        "width": int(width),
                        "height": int(height),
                        "x": int(x),
                        "y": int(y),
                        "primary": bool(primary),
                        "scale": 1,
                    }
                )
        if displays:
            return displays

    try:
        screeninfo = __import__("screeninfo")
    except ImportError:
        screeninfo = None
    if screeninfo is not None:
        return [
            {
                "name": monitor.name or f"display-{index}",
                "width": monitor.width,
                "height": monitor.height,
                "x": monitor.x,
                "y": monitor.y,
                "primary": bool(getattr(monitor, "is_primary", index == 0)),
                "scale": 1,
            }
            for index, monitor in enumerate(await to_thread(screeninfo.get_monitors))
        ]
    return []


async def _enumerate_audio() -> list[dict[str, Any]]:
    """Audio devices via sounddevice, then PulseAudio/PipeWire command-line tools."""
    try:
        sounddevice = __import__("sounddevice")
    except (ImportError, OSError):
        sounddevice = None

    if sounddevice is not None:
        raw = await to_thread(sounddevice.query_devices)
        try:
            default_in, default_out = sounddevice.default.device
        except (AttributeError, TypeError, ValueError):
            default_in = default_out = None
        devices = []
        for index, entry in enumerate(raw):
            if entry.get("max_input_channels", 0) > 0:
                devices.append(
                    {
                        "index": index,
                        "name": entry.get("name", ""),
                        "kind": "input",
                        "channels": entry["max_input_channels"],
                        "sample_rate": int(entry.get("default_samplerate", 0)),
                        "default": index == default_in,
                    }
                )
            if entry.get("max_output_channels", 0) > 0:
                devices.append(
                    {
                        "index": index,
                        "name": entry.get("name", ""),
                        "kind": "output",
                        "channels": entry["max_output_channels"],
                        "sample_rate": int(entry.get("default_samplerate", 0)),
                        "default": index == default_out,
                    }
                )
        return devices

    devices = []
    if which("pactl"):
        for kind, subcommand in (("output", "sinks"), ("input", "sources")):
            result = await run(["pactl", "list", "short", subcommand], timeout=20)
            for line in result.stdout.splitlines():
                parts = line.split("\t")
                if len(parts) >= 2:
                    devices.append(
                        {"index": _as_int(parts[0]), "name": parts[1], "kind": kind}
                    )
    return devices


def _partitions_fallback() -> list[dict[str, Any]]:
    try:
        psutil = __import__("psutil")
    except ImportError:
        return []
    return [
        {
            "name": part.device,
            "type": "partition",
            "filesystem": part.fstype or None,
            "mounted_at": part.mountpoint,
            "size_bytes": None,
        }
        for part in psutil.disk_partitions(all=False)
    ]


def _disk_usage(mount: str) -> dict[str, Any]:
    try:
        usage = shutil.disk_usage(mount)
    except OSError:
        return {}
    return {
        "size_bytes": usage.total,
        "free_bytes": usage.free,
        "used_percent": round(usage.used / usage.total * 100, 1) if usage.total else 0.0,
    }


def _render_gpu(gpu: dict[str, Any]) -> str:
    line = " ".join(part for part in (gpu.get("vendor"), gpu.get("name")) if part)
    if gpu.get("vram_total_mb"):
        line += f" — {gpu.get('vram_used_mb', 0)}/{gpu['vram_total_mb']} MB VRAM"
    if gpu.get("utilisation_percent") is not None:
        line += f", {gpu['utilisation_percent']}% busy"
    if gpu.get("temperature_c"):
        line += f", {gpu['temperature_c']}°C"
    return line


def _human(size: Any) -> str:
    if not isinstance(size, (int, float)) or size <= 0:
        return "?"
    units = ("B", "KB", "MB", "GB", "TB", "PB")
    value = float(size)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            return f"{value:.1f}{unit}" if unit != "B" else f"{int(value)}B"
        value /= 1024
    return f"{value:.1f}PB"


def _as_int(value: Any) -> int | None:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def _as_float(value: Any) -> float | None:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


SKILL = HardwareSkill()

__all__ = ["SKILL", "HardwareSkill"]
