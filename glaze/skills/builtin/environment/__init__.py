"""The shell environment: variables, PATH, interpreters and dotfiles.

Answers "why is the wrong Python being used?" and "is that variable actually
set?" — the questions that precede half of all debugging.

Environment variable *values* are treated as sensitive: :func:`_mask` redacts
anything whose name looks like a credential, so listing the environment cannot
leak a token into a transcript or a log.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.optional import platform_name
from glaze.core.process import run
from glaze.core.types import Permission, RiskLevel
from glaze.core.utils.asyncio_utils import to_thread
from glaze.skills.base import Skill, SkillManifest
from glaze.tools.base import Tool, ToolArgs, ToolContext

SENSITIVE = re.compile(
    r"(?i)(key|secret|token|password|passwd|credential|auth|api|private|session|cookie)"
)

SHELL_CONFIGS = (
    ".bashrc", ".bash_profile", ".zshrc", ".zprofile", ".profile",
    ".config/fish/config.fish", ".inputrc",
)


def _mask(name: str, value: str) -> str:
    """Redact values whose *name* suggests a credential."""
    if SENSITIVE.search(name) and value:
        return f"«redacted, {len(value)} chars»"
    return value


class EnvVarsTool(Tool):
    name = "variables"
    description = (
        "List environment variables. Values that look like credentials are "
        "redacted; the name and length are still shown so you can confirm one is set."
    )
    permissions = frozenset({Permission.SYSTEM_INFO})
    risk = RiskLevel.SAFE
    tags = ("system", "development")
    examples = ("is OPENAI_API_KEY set?", "what's my EDITOR?")

    class Args(ToolArgs):
        filter: str | None = Field(default=None, description="Only names containing this.")
        name: str | None = Field(default=None, description="Look up one exact variable.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        if args.name:
            raw = os.environ.get(args.name)
            return {
                "name": args.name,
                "set": raw is not None,
                "value": _mask(args.name, raw or ""),
                "summary": f"{args.name} is "
                + (f"set to {_mask(args.name, raw)}" if raw is not None else "not set"),
            }

        needle = (args.filter or "").lower()
        variables = {
            key: _mask(key, value)
            for key, value in sorted(os.environ.items())
            if not needle or needle in key.lower()
        }
        return {
            "count": len(variables),
            "variables": variables,
            "summary": "\n".join(f"{k}={v}" for k, v in list(variables.items())[:40]),
        }


class PathTool(Tool):
    name = "path"
    description = (
        "The PATH search order, flagging entries that do not exist and duplicates. "
        "Use this when the wrong version of a program is being found."
    )
    permissions = frozenset({Permission.SYSTEM_INFO})
    risk = RiskLevel.SAFE
    tags = ("system", "development")

    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> dict[str, Any]:
        raw = os.environ.get("PATH", "")
        entries = [e for e in raw.split(os.pathsep) if e]
        seen: set[str] = set()
        annotated = []
        for index, entry in enumerate(entries, 1):
            path = Path(entry)
            annotated.append(
                {
                    "order": index,
                    "path": entry,
                    "exists": path.is_dir(),
                    "duplicate": entry in seen,
                }
            )
            seen.add(entry)

        missing = [e["path"] for e in annotated if not e["exists"]]
        duplicates = [e["path"] for e in annotated if e["duplicate"]]
        notes = []
        if missing:
            notes.append(f"{len(missing)} entries do not exist")
        if duplicates:
            notes.append(f"{len(duplicates)} duplicates")
        return {
            "count": len(entries),
            "entries": annotated,
            "missing": missing,
            "duplicates": duplicates,
            "summary": f"{len(entries)} PATH entries"
            + (f" ({'; '.join(notes)})" if notes else "")
            + "\n"
            + "\n".join(f"{e['order']:>3}. {e['path']}" for e in annotated[:25]),
        }


class WhichTool(Tool):
    name = "which"
    description = (
        "Where a command resolves to, and whether other versions are shadowed "
        "further down PATH."
    )
    permissions = frozenset({Permission.SYSTEM_INFO})
    risk = RiskLevel.SAFE
    tags = ("system", "development")
    examples = ("which python am I using?",)

    class Args(ToolArgs):
        command: str

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        primary = shutil.which(args.command)
        # Everything else on PATH with the same name — the usual cause of
        # "but I installed it!" confusion.
        others = []
        for entry in os.environ.get("PATH", "").split(os.pathsep):
            candidate = Path(entry) / args.command
            if candidate.is_file() and os.access(candidate, os.X_OK):
                resolved = str(candidate)
                if resolved != primary:
                    others.append(resolved)

        version = ""
        if primary:
            result = await run([primary, "--version"], timeout=10)
            version = (result.stdout or result.stderr).strip().splitlines()[:1]
            version = version[0] if version else ""

        return {
            "command": args.command,
            "found": primary is not None,
            "path": primary,
            "version": version,
            "shadowed": others,
            "summary": (
                f"{args.command} → {primary}" + (f" ({version})" if version else "")
                + (f"\nAlso on PATH: {', '.join(others)}" if others else "")
            )
            if primary
            else f"{args.command} is not installed",
        }


class PythonEnvTool(Tool):
    name = "python"
    description = "Which Python is running, whether it is a virtualenv, and where packages come from."
    permissions = frozenset({Permission.SYSTEM_INFO})
    risk = RiskLevel.SAFE
    tags = ("system", "development", "python")
    examples = ("am I in a virtualenv?",)

    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> dict[str, Any]:
        venv = os.environ.get("VIRTUAL_ENV") or os.environ.get("CONDA_PREFIX")
        in_venv = bool(venv) or sys.prefix != sys.base_prefix
        return {
            "executable": sys.executable,
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "in_virtualenv": in_venv,
            "virtualenv": venv or (sys.prefix if in_venv else None),
            "base_prefix": sys.base_prefix,
            "site_packages": [p for p in sys.path if "site-packages" in p][:5],
            "summary": f"Python {platform.python_version()} at {sys.executable}"
            + (f"\nVirtualenv: {venv or sys.prefix}" if in_venv else "\nNot in a virtualenv"),
        }


class ShellConfigTool(Tool):
    name = "shell_config"
    description = "Which shell is in use and which of its config files exist."
    permissions = frozenset({Permission.FILESYSTEM_READ})
    risk = RiskLevel.SAFE
    tags = ("system",)

    class Args(ToolArgs):
        read: str | None = Field(
            default=None, description="Also return the contents of this config file."
        )

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        home = Path.home()

        def _collect() -> dict[str, Any]:
            files = []
            for name in SHELL_CONFIGS:
                path = home / name
                if path.is_file():
                    files.append({"name": name, "path": str(path), "size": path.stat().st_size})
            payload: dict[str, Any] = {
                "shell": os.environ.get("SHELL", "unknown"),
                "home": str(home),
                "platform": platform_name(),
                "config_files": files,
            }
            if args.read:
                target = home / args.read if not args.read.startswith("/") else Path(args.read)
                if not target.is_file():
                    raise ToolExecutionError(f"{target} does not exist")
                payload["contents"] = target.read_text(encoding="utf-8", errors="replace")[:20000]
            return payload

        result = await to_thread(_collect)
        result["summary"] = (
            f"Shell: {result['shell']}\nConfig files: "
            + (", ".join(f["name"] for f in result["config_files"]) or "none found")
        )
        return result


class EnvironmentSkill(Skill):
    """Answer "why is it picking that one?"."""

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="environment",
            description="Environment variables, PATH resolution, interpreter and "
            "shell configuration.",
            version="1.0.0",
            permissions=frozenset({Permission.SYSTEM_INFO, Permission.FILESYSTEM_READ}),
            examples=(
                "is my API key set?",
                "which python is being used?",
                "why is the wrong version of node running?",
            ),
            tags=("system", "development"),
            builtin=True,
        )

    def build_tools(self) -> Sequence[Tool]:
        return [
            EnvVarsTool(),
            PathTool(),
            WhichTool(),
            PythonEnvTool(),
            ShellConfigTool(),
        ]


SKILL = EnvironmentSkill()

__all__ = ["SKILL", "EnvironmentSkill"]
