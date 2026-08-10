"""Clipboard read/write with session history.

Backends are probed in order — ``pyperclip`` if installed, then the platform
CLI (``wl-copy``/``xclip``/``xsel`` on Linux, ``pbcopy`` on macOS, ``clip`` on
Windows).  History is kept in-process only and never written to disk: clipboards
routinely contain passwords.
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.optional import have, platform_name, which
from glaze.core.types import Permission, RiskLevel, utc_now
from glaze.skills.base import Skill, SkillManifest
from glaze.tools.base import Tool, ToolArgs, ToolContext

#: Bounded, in-memory only.
_history: deque[tuple[datetime, str]] = deque(maxlen=50)


async def _run(command: list[str], *, stdin: str | None = None) -> tuple[int, str, str]:
    process = await asyncio.create_subprocess_exec(
        *command,
        stdin=asyncio.subprocess.PIPE if stdin is not None else None,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    out, err = await process.communicate(stdin.encode() if stdin is not None else None)
    return process.returncode or 0, out.decode(errors="replace"), err.decode(errors="replace")


def _copy_command() -> list[str] | None:
    system = platform_name()
    if system == "macos":
        return ["pbcopy"] if which("pbcopy") else None
    if system == "windows":
        return ["clip"]
    for candidate in (["wl-copy"], ["xclip", "-selection", "clipboard"], ["xsel", "--clipboard", "--input"]):
        if which(candidate[0]):
            return candidate
    return None


def _paste_command() -> list[str] | None:
    system = platform_name()
    if system == "macos":
        return ["pbpaste"] if which("pbpaste") else None
    if system == "windows":
        return ["powershell", "-NoProfile", "-Command", "Get-Clipboard"]
    for candidate in (
        ["wl-paste", "--no-newline"],
        ["xclip", "-selection", "clipboard", "-o"],
        ["xsel", "--clipboard", "--output"],
    ):
        if which(candidate[0]):
            return candidate
    return None


class ReadClipboardTool(Tool):
    name = "read"
    description = "Read the current clipboard contents."
    permissions = frozenset({Permission.CLIPBOARD})
    risk = RiskLevel.LOW
    examples = ("what's on my clipboard?", "summarise what I just copied")

    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> dict[str, Any]:
        text = ""
        if have("pyperclip"):
            import pyperclip  # noqa: PLC0415

            text = await asyncio.to_thread(pyperclip.paste)
        else:
            command = _paste_command()
            if command is None:
                raise ToolExecutionError(
                    "no clipboard backend available. Install pyperclip "
                    "(pip install 'glaze-agent[clipboard]') or xclip/wl-clipboard."
                )
            code, out, err = await _run(command)
            if code != 0:
                raise ToolExecutionError(f"clipboard read failed: {err.strip() or code}")
            text = out
        if text:
            _history.append((utc_now(), text))
        return {"content": text, "length": len(text), "empty": not text.strip()}


class WriteClipboardTool(Tool):
    name = "write"
    description = "Replace the clipboard contents with the given text."
    permissions = frozenset({Permission.CLIPBOARD})
    risk = RiskLevel.LOW
    parallel_safe = False

    class Args(ToolArgs):
        content: str = Field(description="Text to place on the clipboard.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        if have("pyperclip"):
            import pyperclip  # noqa: PLC0415

            await asyncio.to_thread(pyperclip.copy, args.content)
        else:
            command = _copy_command()
            if command is None:
                raise ToolExecutionError(
                    "no clipboard backend available. Install pyperclip or xclip/wl-clipboard."
                )
            code, _out, err = await _run(command, stdin=args.content)
            if code != 0:
                raise ToolExecutionError(f"clipboard write failed: {err.strip() or code}")
        _history.append((utc_now(), args.content))
        return f"Copied {len(args.content)} characters to the clipboard."


class ClipboardHistoryTool(Tool):
    name = "history"
    description = (
        "Recent clipboard entries seen during this session. "
        "History lives in memory only and is discarded when Glaze exits."
    )
    permissions = frozenset({Permission.CLIPBOARD})
    risk = RiskLevel.LOW

    class Args(ToolArgs):
        limit: int = Field(default=10, ge=1, le=50)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> list[dict[str, str]]:
        entries = list(_history)[-args.limit :]
        return [
            {
                "when": stamp.isoformat(),
                "preview": text[:200] + ("…" if len(text) > 200 else ""),
                "length": str(len(text)),
            }
            for stamp, text in reversed(entries)
        ]


class ClipboardSkill(Skill):
    """Read and write the system clipboard."""

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="clipboard",
            description="Read, write and review the system clipboard.",
            version="1.0.0",
            permissions=frozenset({Permission.CLIPBOARD}),
            examples=("what did I just copy?", "put this address on my clipboard"),
            requires=("pyperclip",),
            extra="clipboard",
            tags=("desktop",),
            builtin=True,
        )

    def build_tools(self) -> Sequence[Tool]:
        return [ReadClipboardTool(), WriteClipboardTool(), ClipboardHistoryTool()]

    async def health(self) -> tuple[bool, str]:
        if have("pyperclip"):
            return True, "pyperclip"
        command = _paste_command()
        if command:
            return True, f"cli backend: {command[0]}"
        return False, "no clipboard backend (install pyperclip, xclip or wl-clipboard)"


SKILL = ClipboardSkill()

__all__ = ["SKILL", "ClipboardSkill"]
