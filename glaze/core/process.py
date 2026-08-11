"""Running external programs.

Several skills drive a CLI they did not write — ``git``, ``docker``, ``pip``,
``ffmpeg``. They all need the same things: no shell interpreter (so quoting and
globbing cannot surprise anyone), a timeout, captured output, and a failure mode
that produces an actionable message rather than a traceback.

This is deliberately *not* the ``shell`` skill. That one exists to run arbitrary
user-supplied commands and is gated behind ``shell.exec``. This helper runs
fixed, known argument vectors on behalf of a skill, so a skill can offer
``git.status`` without the user having to grant blanket shell access.
"""

from __future__ import annotations

import asyncio
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from glaze.core.errors import DependencyMissing, ToolExecutionError
from glaze.core.utils.text import truncate_middle

DEFAULT_TIMEOUT = 60.0
MAX_OUTPUT = 200_000


@dataclass(slots=True)
class CommandResult:
    """Outcome of one external command."""

    command: list[str]
    exit_code: int
    stdout: str
    stderr: str

    @property
    def ok(self) -> bool:
        return self.exit_code == 0

    @property
    def output(self) -> str:
        """stdout, or stderr when the command wrote nothing to stdout."""
        return self.stdout.strip() or self.stderr.strip()

    def lines(self) -> list[str]:
        return [line for line in self.stdout.splitlines() if line.strip()]

    def check(self, *, hint: str = "") -> CommandResult:
        """Raise a tool-level error unless the command succeeded."""
        if self.ok:
            return self
        detail = self.stderr.strip() or self.stdout.strip() or f"exit code {self.exit_code}"
        message = f"{self.command[0]} failed: {truncate_middle(detail, 600)}"
        raise ToolExecutionError(message + (f"\n{hint}" if hint else ""))


def require_binary(name: str, *, feature: str, install: str = "") -> str:
    """Locate an executable or raise with an install hint."""
    path = shutil.which(name)
    if path:
        return path
    raise DependencyMissing(
        f"{name}" + (f" (install: {install})" if install else ""),
        feature=feature,
    )


async def run(
    command: list[str],
    *,
    cwd: str | Path | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    env: dict[str, str] | None = None,
    stdin: str | None = None,
    check: bool = False,
) -> CommandResult:
    """Run ``command`` without a shell and capture its output.

    ``command[0]`` is resolved on PATH first so a missing program produces a
    clear "not installed" message instead of a bare ``FileNotFoundError``.
    """
    if not command:
        raise ToolExecutionError("empty command")

    binary = shutil.which(command[0])
    if binary is None:
        raise ToolExecutionError(
            f"{command[0]!r} is not installed or not on PATH"
        )

    merged_env = {**os.environ, **(env or {})}
    try:
        process = await asyncio.create_subprocess_exec(
            binary,
            *command[1:],
            stdin=asyncio.subprocess.PIPE if stdin is not None else None,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(cwd) if cwd else None,
            env=merged_env,
        )
    except OSError as exc:
        raise ToolExecutionError(f"could not start {command[0]}: {exc}") from exc

    try:
        out, err = await asyncio.wait_for(
            process.communicate(stdin.encode() if stdin is not None else None),
            timeout=timeout,
        )
    except TimeoutError:
        process.kill()
        await process.wait()
        raise ToolExecutionError(
            f"{command[0]} timed out after {timeout:.0f}s and was killed"
        ) from None

    result = CommandResult(
        command=command,
        exit_code=process.returncode or 0,
        stdout=truncate_middle(out.decode("utf-8", errors="replace"), MAX_OUTPUT),
        stderr=truncate_middle(err.decode("utf-8", errors="replace"), MAX_OUTPUT // 4),
    )
    return result.check() if check else result


__all__ = ["DEFAULT_TIMEOUT", "CommandResult", "require_binary", "run"]
