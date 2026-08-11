"""Package managers: what is installed, what is outdated, what could be added.

Listing and searching are read-only and need only ``system.info``. Installing
and removing need ``package.manage`` and are HIGH risk — they change what runs
on the machine, and an install script is arbitrary code.

The manager is auto-detected from what exists on the system, so "is requests
installed?" works without the user naming pip.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.optional import platform_name
from glaze.core.process import run
from glaze.core.types import Permission, RiskLevel
from glaze.skills.base import Skill, SkillManifest
from glaze.tools.base import Tool, ToolArgs, ToolContext

Manager = Literal["auto", "pip", "npm", "brew", "apt", "cargo"]


def _detect(preferred: str = "auto") -> str:
    """Pick a manager: the requested one, or the most likely for this system."""
    if preferred != "auto":
        if not shutil.which(preferred if preferred != "pip" else "pip3") and not shutil.which(preferred):
            raise ToolExecutionError(f"{preferred} is not installed")
        return preferred
    system = platform_name()
    order = ["pip", "npm"]
    if system == "macos":
        order.insert(0, "brew")
    elif system == "linux":
        order.insert(0, "apt")
    for candidate in order:
        if shutil.which(candidate) or (candidate == "pip" and shutil.which("pip3")):
            return candidate
    raise ToolExecutionError("no supported package manager found")


def _pip() -> list[str]:
    return ["pip3"] if shutil.which("pip3") else ["pip"]


class ListPackagesTool(Tool):
    name = "list"
    description = "List installed packages for a package manager."
    permissions = frozenset({Permission.SYSTEM_INFO})
    risk = RiskLevel.SAFE
    tags = ("development", "system")
    examples = ("is requests installed?", "what python packages do I have?")

    class Args(ToolArgs):
        manager: Manager = "auto"
        filter: str | None = Field(default=None, description="Only names containing this.")
        limit: int = Field(default=100, ge=1, le=1000)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        manager = _detect(args.manager)
        packages: list[dict[str, str]] = []

        if manager == "pip":
            result = (await run([*_pip(), "list", "--format=json"], timeout=120)).check()
            packages = [
                {"name": p["name"], "version": p["version"]} for p in json.loads(result.stdout or "[]")
            ]
        elif manager == "npm":
            result = await run(["npm", "list", "--global", "--depth=0", "--json"], timeout=120)
            data = json.loads(result.stdout or "{}")
            packages = [
                {"name": name, "version": info.get("version", "?")}
                for name, info in (data.get("dependencies") or {}).items()
            ]
        elif manager == "brew":
            result = (await run(["brew", "list", "--versions"], timeout=120)).check()
            for line in result.stdout.splitlines():
                parts = line.split()
                if parts:
                    packages.append({"name": parts[0], "version": parts[1] if len(parts) > 1 else "?"})
        elif manager == "apt":
            result = (await run(["dpkg-query", "-W", "-f=${Package}\\t${Version}\\n"], timeout=120)).check()
            for line in result.stdout.splitlines():
                name, _, version = line.partition("\t")
                if name:
                    packages.append({"name": name, "version": version})
        elif manager == "cargo":
            result = (await run(["cargo", "install", "--list"], timeout=120)).check()
            for line in result.stdout.splitlines():
                if line and not line.startswith(" "):
                    name, _, version = line.partition(" ")
                    packages.append({"name": name, "version": version.strip(" v:")})

        if args.filter:
            needle = args.filter.lower()
            packages = [p for p in packages if needle in p["name"].lower()]
        packages.sort(key=lambda p: p["name"].lower())

        return {
            "manager": manager,
            "count": len(packages),
            "packages": packages[: args.limit],
            "summary": f"{len(packages)} package(s) via {manager}\n"
            + "\n".join(f"  {p['name']} {p['version']}" for p in packages[:30]),
        }


class PackageInfoTool(Tool):
    name = "info"
    description = "Details of one installed package: version, location, dependencies."
    permissions = frozenset({Permission.SYSTEM_INFO})
    risk = RiskLevel.SAFE
    tags = ("development", "system")

    class Args(ToolArgs):
        name: str
        manager: Manager = "auto"

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        manager = _detect(args.manager)
        commands = {
            "pip": [*_pip(), "show", args.name],
            "npm": ["npm", "view", args.name],
            "brew": ["brew", "info", args.name],
            "apt": ["apt-cache", "show", args.name],
            "cargo": ["cargo", "search", args.name, "--limit", "1"],
        }
        result = await run(commands[manager], timeout=120)
        if not result.ok:
            raise ToolExecutionError(f"{args.name} is not installed or not found via {manager}")
        return {"manager": manager, "name": args.name, "details": result.stdout[:4000]}


class OutdatedPackagesTool(Tool):
    name = "outdated"
    description = "Packages with a newer version available."
    permissions = frozenset({Permission.SYSTEM_INFO})
    risk = RiskLevel.SAFE
    timeout = 300.0
    tags = ("development", "system")
    examples = ("do I have any outdated packages?",)

    class Args(ToolArgs):
        manager: Manager = "auto"
        limit: int = Field(default=50, ge=1, le=500)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        manager = _detect(args.manager)
        outdated: list[dict[str, str]] = []

        if manager == "pip":
            result = await run([*_pip(), "list", "--outdated", "--format=json"], timeout=300)
            outdated = [
                {"name": p["name"], "installed": p["version"], "latest": p.get("latest_version", "?")}
                for p in json.loads(result.stdout or "[]")
            ]
        elif manager == "npm":
            result = await run(["npm", "outdated", "--global", "--json"], timeout=300)
            for name, info in (json.loads(result.stdout or "{}") or {}).items():
                outdated.append(
                    {"name": name, "installed": info.get("current", "?"), "latest": info.get("latest", "?")}
                )
        elif manager == "brew":
            result = await run(["brew", "outdated", "--json=v2"], timeout=300)
            data = json.loads(result.stdout or "{}")
            for entry in data.get("formulae", []):
                outdated.append(
                    {
                        "name": entry.get("name", "?"),
                        "installed": ", ".join(entry.get("installed_versions", [])),
                        "latest": entry.get("current_version", "?"),
                    }
                )
        else:
            raise ToolExecutionError(f"outdated is not supported for {manager}")

        return {
            "manager": manager,
            "count": len(outdated),
            "packages": outdated[: args.limit],
            "summary": "\n".join(
                f"{p['name']}: {p['installed']} → {p['latest']}" for p in outdated[:30]
            )
            or "Everything is up to date.",
        }


class SearchPackagesTool(Tool):
    name = "search"
    description = "Search a package registry for something to install."
    permissions = frozenset({Permission.NETWORK})
    risk = RiskLevel.SAFE
    timeout = 120.0
    tags = ("development",)

    class Args(ToolArgs):
        query: str
        manager: Manager = "auto"
        limit: int = Field(default=10, ge=1, le=50)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        manager = _detect(args.manager)
        if manager == "pip":
            # `pip search` was retired; query the PyPI JSON API directly.
            if ctx.http is None:
                raise ToolExecutionError("no HTTP client available")
            response = await ctx.http.get(f"https://pypi.org/pypi/{args.query}/json", timeout=20)
            if response.status == 404:
                return {
                    "manager": "pip",
                    "results": [],
                    "summary": f"No PyPI package named exactly {args.query!r}. "
                    "Try browser.search for a fuzzy search.",
                }
            info = response.raise_for_status().json().get("info", {})
            return {
                "manager": "pip",
                "results": [
                    {
                        "name": info.get("name"),
                        "version": info.get("version"),
                        "summary": info.get("summary"),
                        "home_page": info.get("home_page") or info.get("project_url"),
                    }
                ],
                "summary": f"{info.get('name')} {info.get('version')} — {info.get('summary')}",
            }

        commands = {
            "npm": ["npm", "search", args.query, "--json"],
            "brew": ["brew", "search", args.query],
            "apt": ["apt-cache", "search", args.query],
            "cargo": ["cargo", "search", args.query, "--limit", str(args.limit)],
        }
        result = (await run(commands[manager], timeout=120)).check()
        lines = result.stdout.splitlines()[: args.limit]
        return {"manager": manager, "results": lines, "summary": "\n".join(lines) or "No results."}


class InstallPackageTool(Tool):
    name = "install"
    description = (
        "Install a package. This runs third-party install scripts and changes "
        "what executes on this machine — always confirm with the user first."
    )
    permissions = frozenset({Permission.PACKAGE_MANAGE})
    risk = RiskLevel.HIGH
    parallel_safe = False
    timeout = 600.0
    tags = ("development", "system")

    class Args(ToolArgs):
        name: str
        manager: Manager = "auto"
        version: str | None = Field(default=None, description="Pin a specific version.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        manager = _detect(args.manager)
        spec = f"{args.name}=={args.version}" if args.version and manager == "pip" else (
            f"{args.name}@{args.version}" if args.version and manager == "npm" else args.name
        )
        commands = {
            "pip": [*_pip(), "install", spec],
            "npm": ["npm", "install", "--global", spec],
            "brew": ["brew", "install", spec],
            "apt": ["apt-get", "install", "-y", spec],
            "cargo": ["cargo", "install", spec],
        }
        result = await run(commands[manager], timeout=600)
        if not result.ok:
            raise ToolExecutionError(
                f"installing {args.name} failed: {result.stderr.strip()[:400] or result.stdout[-400:]}"
            )
        return {
            "manager": manager,
            "package": args.name,
            "summary": f"Installed {spec} via {manager}.",
            "output": result.stdout[-2000:],
        }


class UninstallPackageTool(Tool):
    name = "uninstall"
    description = "Remove an installed package. Other software may depend on it."
    permissions = frozenset({Permission.PACKAGE_MANAGE})
    risk = RiskLevel.HIGH
    parallel_safe = False
    timeout = 300.0
    tags = ("development", "system")

    class Args(ToolArgs):
        name: str
        manager: Manager = "auto"

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        manager = _detect(args.manager)
        commands = {
            "pip": [*_pip(), "uninstall", "-y", args.name],
            "npm": ["npm", "uninstall", "--global", args.name],
            "brew": ["brew", "uninstall", args.name],
            "apt": ["apt-get", "remove", "-y", args.name],
            "cargo": ["cargo", "uninstall", args.name],
        }
        (await run(commands[manager], timeout=300)).check()
        return {"manager": manager, "package": args.name, "summary": f"Removed {args.name}."}


class PackagesSkill(Skill):
    """What is installed, and what could be."""

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="packages",
            description="Inspect, search, install and remove packages via pip, npm, "
            "brew, apt or cargo.",
            version="1.0.0",
            permissions=frozenset(
                {Permission.SYSTEM_INFO, Permission.NETWORK, Permission.PACKAGE_MANAGE}
            ),
            examples=(
                "is pandas installed?",
                "do I have any outdated packages?",
                "install httpx",
            ),
            tags=("development", "system"),
            builtin=True,
        )

    def build_tools(self) -> Sequence[Tool]:
        return [
            ListPackagesTool(),
            PackageInfoTool(),
            OutdatedPackagesTool(),
            SearchPackagesTool(),
            InstallPackageTool(),
            UninstallPackageTool(),
        ]

    async def health(self) -> tuple[bool, str]:
        available = [
            name
            for name in ("pip3", "pip", "npm", "brew", "apt", "cargo")
            if shutil.which(name)
        ]
        return (bool(available), f"managers: {', '.join(available)}" if available else "none found")


SKILL = PackagesSkill()

__all__ = ["SKILL", "PackagesSkill"]
