"""Launch, list and close applications.

Application naming is the hard part: users say "Spotify", not
``/usr/bin/spotify`` or ``com.spotify.Client``.  :func:`_resolve` normalises
common names per platform and falls back to the platform launcher
(``xdg-open``/``open``/``start``), which handles desktop entries and bundles.
"""

from __future__ import annotations

import asyncio
import shutil
from collections.abc import Sequence
from typing import Any

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.optional import have, platform_name, which
from glaze.core.types import Permission, RiskLevel
from glaze.core.utils.asyncio_utils import to_thread
from glaze.skills.base import Skill, SkillManifest
from glaze.tools.base import Tool, ToolArgs, ToolContext

#: Friendly name → platform-specific command.
ALIASES: dict[str, dict[str, str]] = {
    "linux": {
        "vscode": "code", "vs code": "code", "visual studio code": "code",
        "browser": "xdg-open https://", "chrome": "google-chrome", "firefox": "firefox",
        "terminal": "x-terminal-emulator", "files": "xdg-open .", "spotify": "spotify",
        "calculator": "gnome-calculator", "text editor": "gedit",
    },
    "macos": {
        "vscode": "Visual Studio Code", "vs code": "Visual Studio Code",
        "browser": "Safari", "chrome": "Google Chrome", "firefox": "Firefox",
        "terminal": "Terminal", "files": "Finder", "spotify": "Spotify",
        "calculator": "Calculator", "text editor": "TextEdit", "notes": "Notes",
    },
    "windows": {
        "vscode": "code", "vs code": "code", "browser": "start https://",
        "chrome": "chrome", "firefox": "firefox", "terminal": "wt",
        "files": "explorer", "spotify": "spotify", "calculator": "calc",
        "text editor": "notepad",
    },
}


def _resolve(name: str) -> str:
    system = platform_name()
    key = name.strip().lower()
    return ALIASES.get(system, {}).get(key, name.strip())


class OpenAppTool(Tool):
    name = "open"
    description = (
        "Launch an application by name. Common names ('vscode', 'spotify', "
        "'browser') are mapped to the right binary for this platform."
    )
    permissions = frozenset({Permission.APP_CONTROL})
    risk = RiskLevel.MEDIUM
    parallel_safe = False
    examples = ("open Spotify", "launch VS Code", "open my browser")

    class Args(ToolArgs):
        name: str = Field(description="Application name.")
        arguments: list[str] = Field(default_factory=list, description="Extra CLI arguments.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        target = _resolve(args.name)
        system = platform_name()

        if system == "macos":
            command = ["open", "-a", target, *args.arguments]
        elif system == "windows":
            command = ["cmd", "/c", "start", "", target, *args.arguments]
        else:
            binary = shutil.which(target.split()[0]) if target else None
            if binary:
                command = [*target.split(), *args.arguments]
            elif which("xdg-open"):
                command = ["xdg-open", target, *args.arguments]
            else:
                raise ToolExecutionError(
                    f"could not find an application called {args.name!r} on this system"
                )

        try:
            process = await asyncio.create_subprocess_exec(
                *command,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,  # detach: closing Glaze must not kill the app
            )
        except FileNotFoundError as exc:
            raise ToolExecutionError(f"{args.name!r} is not installed or not on PATH") from exc

        # Give it a moment to fail loudly (bad name, missing display).
        try:
            await asyncio.wait_for(process.wait(), timeout=1.0)
            if process.returncode not in (0, None):
                stderr = (await process.stderr.read()).decode(errors="replace") if process.stderr else ""
                raise ToolExecutionError(
                    f"launching {args.name!r} failed: {stderr.strip()[:200] or f'exit {process.returncode}'}"
                )
        except TimeoutError:
            pass  # still running: that is the normal, successful case

        return {
            "application": args.name,
            "command": " ".join(command),
            "summary": f"Opened {args.name}.",
        }


class ListAppsTool(Tool):
    name = "running"
    description = "List currently running applications (deduplicated by name)."
    permissions = frozenset({Permission.SYSTEM_INFO})
    risk = RiskLevel.SAFE

    class Args(ToolArgs):
        filter: str | None = Field(default=None, description="Only names containing this text.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        def _collect() -> list[dict[str, Any]]:
            if not have("psutil"):
                return []
            import psutil  # noqa: PLC0415

            seen: dict[str, dict[str, Any]] = {}
            for process in psutil.process_iter(["pid", "name", "memory_percent"]):
                try:
                    name = process.info.get("name") or ""
                    if not name or (args.filter and args.filter.lower() not in name.lower()):
                        continue
                    entry = seen.setdefault(
                        name, {"name": name, "instances": 0, "pids": [], "memory_percent": 0.0}
                    )
                    entry["instances"] += 1
                    if len(entry["pids"]) < 5:
                        entry["pids"].append(process.info["pid"])
                    entry["memory_percent"] += process.info.get("memory_percent") or 0.0
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            return sorted(seen.values(), key=lambda a: a["memory_percent"], reverse=True)

        apps = await to_thread(_collect)
        if not apps:
            return {
                "count": 0,
                "applications": [],
                "summary": "Process listing needs psutil: pip install 'glaze-agent[system]'",
            }
        return {
            "count": len(apps),
            "applications": apps[:50],
            "summary": "\n".join(
                f"• {a['name']} ({a['instances']}x, {a['memory_percent']:.1f}% RAM)"
                for a in apps[:20]
            ),
        }


class CloseAppTool(Tool):
    name = "close"
    description = "Close an application by name. Asks for confirmation first."
    permissions = frozenset({Permission.APP_CONTROL, Permission.PROCESS_CONTROL})
    risk = RiskLevel.HIGH
    parallel_safe = False

    class Args(ToolArgs):
        name: str
        force: bool = Field(default=False, description="SIGKILL instead of a graceful close.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        def _close() -> dict[str, Any]:
            if not have("psutil"):
                raise ToolExecutionError(
                    "closing applications needs psutil: pip install 'glaze-agent[system]'"
                )
            import psutil  # noqa: PLC0415

            needle = args.name.lower()
            closed = []
            for process in psutil.process_iter(["pid", "name"]):
                try:
                    name = process.info.get("name") or ""
                    if needle in name.lower():
                        process.kill() if args.force else process.terminate()
                        closed.append({"pid": process.info["pid"], "name": name})
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            if not closed:
                raise ToolExecutionError(f"no running application matching {args.name!r}")
            return {
                "closed": closed,
                "summary": f"Closed {len(closed)} process(es) matching {args.name!r}.",
            }

        return await to_thread(_close)


class AppsSkill(Skill):
    """Open and close applications."""

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="apps",
            description="Launch, list and close desktop applications.",
            version="1.0.0",
            permissions=frozenset(
                {Permission.APP_CONTROL, Permission.PROCESS_CONTROL, Permission.SYSTEM_INFO}
            ),
            examples=("open Spotify", "what apps are running?", "close Slack"),
            tags=("desktop",),
            builtin=True,
        )

    def build_tools(self) -> Sequence[Tool]:
        return [OpenAppTool(), ListAppsTool(), CloseAppTool()]


SKILL = AppsSkill()

__all__ = ["SKILL", "AppsSkill"]
