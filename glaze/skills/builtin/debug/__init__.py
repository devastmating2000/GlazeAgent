"""Debugging: run the repro and look at what actually happened.

The rest of the developer tooling reasons about code that is not running.
This runs it, stops it where you asked, and reads the real values — which is
the difference between "this could be null here" and "this is null here".

Two design choices carry it:

**Breakpoints are named, not numbered.** ``main.py:process_order`` resolves to
the first line of that function's body. A line number read three tool calls ago
may not be that line any more, and a breakpoint on a ``def`` line never fires.

**The session is stateful across tool calls.** Starting a program, stepping and
reading a variable are separate calls, and they would all be meaningless if the
process died between them. One session is live at a time; ``debug.stop`` ends it,
and so does the skill shutting down.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.types import Permission, RiskLevel
from glaze.core.utils.asyncio_utils import to_thread
from glaze.debugger import (
    DebuggerError,
    DebugSession,
    adapter_for,
    describe_adapters,
    missing_hint,
    resolve_location,
)
from glaze.skills.base import Skill, SkillManifest
from glaze.skills.context import SkillContext
from glaze.tools.base import Tool, ToolArgs, ToolContext


class SessionHolder:
    """The one live debug session, shared by every tool in this skill."""

    def __init__(self) -> None:
        self.session: DebugSession | None = None
        #: Breakpoints requested before a program was started.
        self.pending: dict[str, list[tuple[int, str]]] = {}

    def require(self) -> DebugSession:
        if self.session is None or not self.session.running:
            raise ToolExecutionError(
                "no debug session is running — start one with debug.start"
            )
        return self.session

    async def close(self) -> None:
        if self.session is not None:
            await self.session.stop()
            self.session = None


class _DebugTool(Tool):
    tags = ("debug", "debugger", "development")
    permissions = frozenset({Permission.FILESYSTEM_READ, Permission.SHELL_EXEC})
    risk = RiskLevel.MEDIUM
    #: One debuggee, one instruction pointer.
    parallel_safe = False
    timeout = 180.0

    def __init__(self, holder: SessionHolder) -> None:
        super().__init__()
        self.holder = holder

    async def health(self) -> tuple[bool, str]:
        installed = [entry["name"] for entry in describe_adapters() if entry["installed"]]
        if not installed:
            return False, "no debug adapter installed — see debug.adapters"
        return True, "adapters: " + ", ".join(installed)


class StartTool(_DebugTool):
    name = "start"
    description = (
        "Run a program under the debugger, stopping at the breakpoints you set. "
        "Reports where it stopped and why, or that it ran to completion."
    )
    risk = RiskLevel.HIGH
    timeout = 300.0
    examples = (
        "run this under the debugger and stop at the crash",
        "debug this script with a breakpoint in process_order",
    )

    class Args(ToolArgs):
        program: str = Field(description="The script or executable to run.")
        args: list[str] = Field(default_factory=list, description="Arguments for the program.")
        breakpoints: list[str] = Field(
            default_factory=list,
            description="Locations as 'file.py:42' or 'file.py:function_name'.",
        )
        stop_on_entry: bool = Field(
            default=False, description="Break at the first line rather than running."
        )
        timeout_s: float = Field(default=60.0, gt=0, le=600)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        program = ctx.resolve_path(args.program)
        if not await to_thread(program.exists):
            raise ToolExecutionError(f"no such program: {program}")
        spec = adapter_for(program)
        if spec is None:
            raise ToolExecutionError(missing_hint(program))

        await self.holder.close()
        by_file: dict[str, list[tuple[int, str]]] = dict(self.holder.pending)
        for location in args.breakpoints:
            try:
                path, line = await resolve_location(location, workspace=ctx.workspace)
            except DebuggerError as exc:
                raise ToolExecutionError(exc.message) from exc
            by_file.setdefault(str(path), []).append((line, ""))

        session = DebugSession(spec, cwd=ctx.workspace)
        try:
            await session.start()
            stop = await session.launch(
                str(program),
                args=args.args,
                breakpoints=by_file,
                stop_on_entry=args.stop_on_entry,
                timeout=args.timeout_s,
            )
        except DebuggerError as exc:
            await session.stop()
            raise ToolExecutionError(exc.message) from exc

        self.holder.session = session
        self.holder.pending.clear()
        return await _report(session, stop, header=f"Started {program.name} under {spec.name}")


class BreakpointTool(_DebugTool):
    name = "breakpoint"
    description = (
        "Set, list or clear breakpoints. Locations may name a function, which "
        "survives the file being edited."
    )
    examples = ("break when it enters process_order", "clear the breakpoints")

    class Args(ToolArgs):
        action: str = Field(default="set", pattern="^(set|list|clear)$")
        location: str = Field(
            default="", description="'file.py:42' or 'file.py:function_name'."
        )
        condition: str = Field(
            default="", description="Only break when this expression is true."
        )

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        if args.action == "list":
            session = self.holder.session
            live = (
                [bp for group in session.breakpoints.values() for bp in group] if session else []
            )
            pending = [
                f"{path}:{line}" for path, entries in self.holder.pending.items() for line, _ in entries
            ]
            return {
                "count": len(live) + len(pending),
                "breakpoints": [bp.to_dict() for bp in live],
                "pending": pending,
                "summary": "\n".join(bp.render() for bp in live)
                + ("\nPending (no session yet): " + ", ".join(pending) if pending else "")
                or "No breakpoints set.",
            }

        if args.action == "clear":
            self.holder.pending.clear()
            session = self.holder.session
            if session is not None and session.running:
                for path in list(session.breakpoints):
                    await session.set_breakpoints(path, [])
            return {"action": "clear", "summary": "Cleared all breakpoints."}

        if not args.location:
            raise ToolExecutionError("pass a location, e.g. 'main.py:handle_request'")
        try:
            path, line = await resolve_location(args.location, workspace=ctx.workspace)
        except DebuggerError as exc:
            raise ToolExecutionError(exc.message) from exc

        session = self.holder.session
        if session is None or not session.running:
            # Remember it so debug.start applies it — breakpoints set after
            # launch are honoured by fewer adapters than you would hope.
            self.holder.pending.setdefault(str(path), []).append((line, args.condition))
            return {
                "path": str(path),
                "line": line,
                "pending": True,
                "summary": f"Breakpoint noted at {path.name}:{line}; "
                "it will be set when you run debug.start.",
            }

        existing = [
            (bp.line, bp.condition) for bp in session.breakpoints.get(str(path), [])
        ]
        existing.append((line, args.condition))
        try:
            result = await session.set_breakpoints(str(path), existing)
        except DebuggerError as exc:
            raise ToolExecutionError(exc.message) from exc
        return {
            "path": str(path),
            "count": len(result),
            "breakpoints": [bp.to_dict() for bp in result],
            "summary": "\n".join(bp.render() for bp in result),
        }


class ContinueTool(_DebugTool):
    name = "resume"
    description = (
        "Continue, or step: over the next line, into a call, or out of the "
        "current function. Reports where it stops next."
    )
    examples = ("continue", "step into that call", "step over")

    class Args(ToolArgs):
        action: str = Field(default="continue", pattern="^(continue|over|into|out)$")
        times: int = Field(default=1, ge=1, le=100, description="Repeat the step.")
        timeout_s: float = Field(default=60.0, gt=0, le=600)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        session = self.holder.require()
        stop = None
        try:
            for _ in range(args.times):
                stop = await session.resume(args.action, timeout=args.timeout_s)
                if session.terminated:
                    break
        except DebuggerError as exc:
            raise ToolExecutionError(exc.message) from exc
        return await _report(session, stop, header=f"{args.action} ×{args.times}")


class StackTool(_DebugTool):
    name = "stack"
    description = "The call stack where the program is currently stopped."
    risk = RiskLevel.SAFE
    examples = ("where are we?", "show me the stack")

    class Args(ToolArgs):
        limit: int = Field(default=30, ge=1, le=200)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        session = self.holder.require()
        try:
            frames = await session.stack(limit=args.limit)
        except DebuggerError as exc:
            raise ToolExecutionError(exc.message) from exc
        return {
            "count": len(frames),
            "frames": [frame.to_dict() for frame in frames],
            "summary": "\n".join(
                f"#{index}  {frame.render()}" for index, frame in enumerate(frames)
            )
            or "No frames.",
        }


class VariablesTool(_DebugTool):
    name = "variables"
    description = (
        "The local variables and arguments in a stack frame, with their real "
        "runtime values."
    )
    risk = RiskLevel.SAFE
    examples = ("what are the locals here?", "what is that variable set to?")

    class Args(ToolArgs):
        frame: int = Field(
            default=0, ge=0, description="Stack frame index; 0 is where it stopped."
        )

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        session = self.holder.require()
        try:
            frames = await session.stack(limit=args.frame + 1)
            if args.frame >= len(frames):
                raise ToolExecutionError(
                    f"no frame {args.frame} — the stack is {len(frames)} deep"
                )
            scopes = await session.variables(frames[args.frame].id)
        except DebuggerError as exc:
            raise ToolExecutionError(exc.message) from exc

        lines = []
        for scope, entries in scopes.items():
            lines.append(f"{scope}:")
            lines += [
                f"  {entry['name']} = {entry['value']}"
                + (f"   ({entry['type']})" if entry["type"] else "")
                for entry in entries
            ]
        return {
            "frame": frames[args.frame].to_dict(),
            "scopes": scopes,
            "summary": "\n".join(lines) or "No variables in scope.",
        }


class EvaluateTool(_DebugTool):
    name = "evaluate"
    description = (
        "Evaluate an expression in the stopped frame — read a field, call a "
        "function, check a condition against the real state."
    )
    examples = ("what is order.total right now?", "evaluate len(items)")

    class Args(ToolArgs):
        expression: str
        frame: int = Field(default=0, ge=0)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        session = self.holder.require()
        try:
            frames = await session.stack(limit=args.frame + 1) if session.paused else []
            frame_id = frames[args.frame].id if args.frame < len(frames) else None
            value = await session.evaluate(args.expression, frame_id=frame_id)
        except DebuggerError as exc:
            raise ToolExecutionError(exc.message) from exc
        return {
            "expression": args.expression,
            "value": value,
            "summary": f"{args.expression} = {value}",
        }


class StatusTool(_DebugTool):
    name = "status"
    description = (
        "Whether a program is being debugged, whether it is stopped, and what "
        "it has printed so far."
    )
    risk = RiskLevel.SAFE
    permissions = frozenset()
    parallel_safe = True

    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> dict[str, Any]:
        session = self.holder.session
        if session is None or not session.running:
            return {"running": False, "summary": "No debug session is running."}
        state = (
            "stopped" if session.paused else "terminated" if session.terminated else "running"
        )
        lines = [f"{Path(session.program).name} under {session.spec.name}: {state}"]
        if session.stopped:
            lines.append(session.stopped.render())
        if session.exit_code is not None:
            lines.append(f"exit code {session.exit_code}")
        output = session.render_output()
        if output:
            lines.append("")
            lines.append("Program output:")
            lines.append(output)
        return {
            "running": True,
            "state": state,
            "program": session.program,
            "adapter": session.spec.name,
            "exit_code": session.exit_code,
            "output": output,
            "summary": "\n".join(lines),
        }


class StopTool(_DebugTool):
    name = "stop"
    description = "End the debug session and terminate the program being debugged."
    examples = ("stop debugging",)

    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> str:
        if self.holder.session is None:
            return "No debug session was running."
        program = Path(self.holder.session.program).name or "the program"
        await self.holder.close()
        return f"Stopped debugging {program}."


class AdaptersTool(_DebugTool):
    name = "adapters"
    description = (
        "Which debug adapters are installed, what they can debug, and how to "
        "install the missing ones."
    )
    risk = RiskLevel.SAFE
    permissions = frozenset()
    parallel_safe = True
    examples = ("can you debug C++?", "what debuggers do I have?")

    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> dict[str, Any]:
        entries = describe_adapters()
        return {
            "adapters": entries,
            "installed": sum(1 for entry in entries if entry["installed"]),
            "summary": "\n".join(
                f"{'yes' if entry['installed'] else ' no'}  {entry['name']:<12} "
                f"{', '.join(entry['languages'])}"
                + ("" if entry["installed"] else f"   → {entry['install']}")
                for entry in entries
            ),
        }


async def _report(session: DebugSession, stop: Any, *, header: str) -> dict[str, Any]:
    """One shape for every result that changes where the program is."""
    output = session.render_output()
    if session.terminated or stop is None:
        lines = [f"{header}: the program ran to completion."]
        if session.exit_code is not None:
            lines.append(f"Exit code {session.exit_code}.")
        if output:
            lines += ["", "Program output:", output]
        return {
            "stopped": False,
            "terminated": True,
            "exit_code": session.exit_code,
            "output": output,
            "summary": "\n".join(lines),
        }

    frames = await session.stack(limit=8)
    lines = [f"{header}: {stop.render()}"]
    if frames:
        lines.append("")
        lines += [f"#{index}  {frame.render()}" for index, frame in enumerate(frames)]
    if output:
        lines += ["", "Program output so far:", output]
    return {
        "stopped": True,
        "terminated": False,
        "reason": stop.reason,
        "frames": [frame.to_dict() for frame in frames],
        "output": output,
        "summary": "\n".join(lines),
    }


class DebugSkill(Skill):
    """Run programs under a debugger and inspect their real state."""

    def __init__(self) -> None:
        super().__init__()
        self._holder: SessionHolder | None = None

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="debug",
            description="Run a program under a debugger: breakpoints, stepping, "
            "stack frames, variables and expression evaluation.",
            version="1.0.0",
            permissions=frozenset({Permission.FILESYSTEM_READ, Permission.SHELL_EXEC}),
            examples=(
                "run this and break where it crashes",
                "what is that variable when it fails?",
                "step into that call",
            ),
            tags=("debug", "development", "c++", "python"),
            builtin=True,
        )

    async def setup(self, ctx: SkillContext) -> None:
        await super().setup(ctx)
        self._holder = SessionHolder()

    async def teardown(self) -> None:
        if self._holder is not None:
            await self._holder.close()

    def build_tools(self) -> Sequence[Tool]:
        assert self._holder is not None  # noqa: S101 - setup() always runs first
        holder = self._holder
        return [
            StartTool(holder),
            BreakpointTool(holder),
            ContinueTool(holder),
            StackTool(holder),
            VariablesTool(holder),
            EvaluateTool(holder),
            StatusTool(holder),
            StopTool(holder),
            AdaptersTool(holder),
        ]

    async def health(self) -> tuple[bool, str]:
        installed = [entry["name"] for entry in describe_adapters() if entry["installed"]]
        if not installed:
            return False, "no debug adapter installed — debug.adapters lists the options"
        return True, "adapters available: " + ", ".join(installed)


SKILL = DebugSkill()

__all__ = ["SKILL", "DebugSkill", "SessionHolder"]
