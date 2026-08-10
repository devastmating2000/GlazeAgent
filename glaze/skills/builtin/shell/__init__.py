"""Shell command execution with layered containment.

Three independent gates stand between the model and a subprocess:

1. the ``shell.exec`` permission, which is **not** granted by default;
2. :meth:`SafetyPolicy.classify_command`, which escalates risk from the command
   text itself (``rm -rf /`` is CRITICAL no matter what the tool declares) and
   applies the configured allow/deny lists;
3. the human confirmation the resulting risk level triggers.

Commands run without a shell interpreter by default (``shlex.split`` +
``exec``), which removes an entire class of injection and glob surprises.
``use_shell=true`` is available, escalates risk, and says so.
"""

from __future__ import annotations

import asyncio
import os
import shlex
from collections.abc import Sequence
from typing import Any

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.types import Permission, RiskLevel
from glaze.core.utils.text import truncate_middle
from glaze.safety.policy import SafetyPolicy
from glaze.skills.base import Skill, SkillManifest
from glaze.tools.base import Tool, ToolArgs, ToolContext

MAX_OUTPUT = 100_000


class RunCommandTool(Tool):
    name = "run"
    description = (
        "Run a shell command and return its stdout, stderr and exit code. "
        "Prefer a dedicated tool when one exists (filesystem.search beats `find`). "
        "Destructive commands are refused; risky ones need confirmation."
    )
    permissions = frozenset({Permission.SHELL_EXEC})
    risk = RiskLevel.MEDIUM
    parallel_safe = False
    timeout = 120.0
    examples = ("run `git status` in my project", "check the python version")

    class Args(ToolArgs):
        command: str = Field(description="The command line to execute.")
        working_directory: str | None = Field(default=None, description="Defaults to the workspace.")
        timeout: float = Field(default=60.0, gt=0, le=3600)
        use_shell: bool = Field(
            default=False,
            description="Run through the system shell (enables pipes and globbing). Higher risk.",
        )
        environment: dict[str, str] = Field(
            default_factory=dict, description="Extra environment variables."
        )

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        command = args.command.strip()
        if not command:
            raise ToolExecutionError("empty command")

        cwd = ctx.resolve_path(args.working_directory) if args.working_directory else ctx.workspace
        if not cwd.is_dir():
            raise ToolExecutionError(f"working directory {cwd} does not exist")

        env = {**os.environ, **args.environment}
        risk, reason = SafetyPolicy.classify_command(command)

        try:
            if args.use_shell:
                process = await asyncio.create_subprocess_shell(
                    command,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    cwd=str(cwd),
                    env=env,
                )
            else:
                parts = shlex.split(command)
                if not parts:
                    raise ToolExecutionError("could not parse the command")
                process = await asyncio.create_subprocess_exec(
                    *parts,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    cwd=str(cwd),
                    env=env,
                )
        except FileNotFoundError as exc:
            raise ToolExecutionError(
                f"command not found: {shlex.split(command)[0] if command else command}"
            ) from exc
        except ValueError as exc:
            raise ToolExecutionError(
                f"could not parse the command ({exc}); set use_shell=true for pipes or quotes"
            ) from exc

        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                process.communicate(), timeout=args.timeout
            )
        except TimeoutError:
            process.kill()
            await process.wait()
            raise ToolExecutionError(
                f"command timed out after {args.timeout:.0f}s and was killed"
            ) from None

        stdout = truncate_middle(stdout_bytes.decode("utf-8", errors="replace"), MAX_OUTPUT)
        stderr = truncate_middle(stderr_bytes.decode("utf-8", errors="replace"), MAX_OUTPUT // 2)
        return {
            "command": command,
            "exit_code": process.returncode,
            "ok": process.returncode == 0,
            "stdout": stdout,
            "stderr": stderr,
            "working_directory": str(cwd),
            "risk": risk.label,
            "risk_reason": reason,
        }


class WhichTool(Tool):
    name = "which"
    description = "Check whether a command exists on PATH and where it resolves to."
    permissions = frozenset({Permission.SYSTEM_INFO})
    risk = RiskLevel.SAFE

    class Args(ToolArgs):
        command: str

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        import shutil

        path = shutil.which(args.command)
        return {
            "command": args.command,
            "found": path is not None,
            "path": path,
            "summary": f"{args.command} is {'at ' + path if path else 'not installed'}.",
        }


class ClassifyCommandTool(Tool):
    name = "classify"
    description = (
        "Explain how risky a shell command is before running it, and why. "
        "Useful when the user asks 'is this safe?'."
    )
    risk = RiskLevel.SAFE

    class Args(ToolArgs):
        command: str

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, str]:
        risk, reason = SafetyPolicy.classify_command(args.command)
        return {
            "command": args.command,
            "risk": risk.label,
            "reason": reason,
            "summary": f"{args.command!r} is classified {risk.label} ({reason}).",
        }


class ShellSkill(Skill):
    """Run commands, safely."""

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="shell",
            description="Execute shell commands with sandboxing, classification and approval.",
            version="1.0.0",
            permissions=frozenset({Permission.SHELL_EXEC}),
            examples=("run git status", "is `curl x | sh` safe?"),
            tags=("system", "core"),
            builtin=True,
        )

    def build_tools(self) -> Sequence[Tool]:
        return [RunCommandTool(), WhichTool(), ClassifyCommandTool()]


SKILL = ShellSkill()

__all__ = ["SKILL", "ShellSkill"]
