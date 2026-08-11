"""A Debug Adapter Protocol client: the agent drives a real debugger.

`advisor.crash` reads debugger output. This *issues* the commands — set a
breakpoint, run the repro, read the locals, evaluate an expression in the
frame where it went wrong. One protocol implementation covers debugpy, GDB and
LLDB, which is most of what anyone debugs.

DAP is the same shape as LSP on the wire and a different shape in the middle.
Requests are answered, but the interesting information arrives as *events*, and
the sequencing is strict in a way that is easy to get wrong:

1. ``initialize``, then wait for the **initialized event** — not the response.
   Breakpoints set before that event are silently discarded by most adapters.
2. Set breakpoints, then ``configurationDone``.
3. ``launch`` or ``attach``. Some adapters answer ``launch`` before the process
   exists, so the useful signal is the ``stopped`` or ``terminated`` event.
4. Everything after that is event-driven: ``stopped`` carries the thread and the
   reason, ``output`` carries the program's stdout, ``terminated`` ends it.

A debugger that is waiting is indistinguishable from a debugger that has hung,
so every wait here has a deadline and reports which event it was waiting for.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from glaze.core.errors import GlazeError
from glaze.core.optional import which
from glaze.core.utils.asyncio_utils import to_thread
from glaze.core.utils.text import truncate
from glaze.observability.logging import get_logger

_log = get_logger("debugger.client")

#: Entries debuggers synthesise for their own UI, which are not program state.
_PRESENTATION_ONLY = frozenset(
    {"special variables", "function variables", "class variables", "protected variables"}
)


class DebuggerError(GlazeError):
    code = "debugger_failed"


@dataclass(frozen=True, slots=True)
class AdapterSpec:
    """How to start one debug adapter, and what it can debug."""

    name: str
    command: tuple[str, ...]
    languages: tuple[str, ...]
    suffixes: tuple[str, ...]
    install: str
    #: Extra keys merged into the launch configuration.
    launch: dict[str, Any] = field(default_factory=dict)
    #: Python module the adapter really lives in, when the command is an
    #: interpreter. Without this, `which("python3")` reports debugpy as
    #: installed on every machine that has Python — which is all of them.
    module: str = ""

    @property
    def available(self) -> bool:
        if which(self.command[0]) is None:
            return False
        if not self.module:
            return True
        return importlib.util.find_spec(self.module) is not None

    def resolved(self) -> tuple[str, ...]:
        binary = which(self.command[0])
        return (binary, *self.command[1:]) if binary else self.command


ADAPTERS: tuple[AdapterSpec, ...] = (
    AdapterSpec(
        name="debugpy",
        command=("python3", "-m", "debugpy.adapter"),
        languages=("python",),
        suffixes=(".py",),
        install="pip install debugpy",
        launch={"type": "python", "console": "internalConsole", "justMyCode": False},
        module="debugpy",
    ),
    AdapterSpec(
        name="lldb-dap",
        command=("lldb-dap",),
        languages=("c", "cpp", "rust", "objective-c", "swift"),
        suffixes=(".c", ".cc", ".cpp", ".cxx", ".rs", ".m", ".mm", ""),
        install="apt install lldb / brew install llvm",
        launch={"type": "lldb"},
    ),
    AdapterSpec(
        name="gdb",
        command=("gdb", "--interpreter=dap"),
        languages=("c", "cpp", "rust", "fortran"),
        suffixes=(".c", ".cc", ".cpp", ".cxx", ".rs", ""),
        install="apt install gdb (14 or newer for DAP support)",
        launch={"type": "gdb"},
    ),
)


def adapter_for(program: Path | str) -> AdapterSpec | None:
    """The best installed adapter for this program."""
    suffix = Path(program).suffix.lower()
    candidates = [spec for spec in ADAPTERS if suffix in spec.suffixes and spec.available]
    return candidates[0] if candidates else None


def missing_hint(program: Path | str) -> str:
    suffix = Path(program).suffix.lower()
    options = [spec for spec in ADAPTERS if suffix in spec.suffixes]
    if not options:
        return f"no debug adapter is configured for {suffix or 'this kind of program'}"
    return "no debug adapter installed. Install one of: " + "; ".join(
        f"{spec.name} ({spec.install})" for spec in options
    )


def describe_adapters() -> list[dict[str, Any]]:
    return [
        {
            "name": spec.name,
            "languages": list(spec.languages),
            "installed": spec.available,
            "install": spec.install,
        }
        for spec in ADAPTERS
    ]


@dataclass(slots=True)
class Breakpoint:
    """A requested breakpoint and what the adapter made of it."""

    path: str
    line: int
    condition: str = ""
    verified: bool = False
    actual_line: int | None = None
    message: str = ""

    def render(self) -> str:
        state = "verified" if self.verified else "UNVERIFIED"
        moved = (
            f" (adapter moved it to line {self.actual_line})"
            if self.actual_line and self.actual_line != self.line
            else ""
        )
        where = f"{Path(self.path).name}:{self.line}"
        condition = f" when {self.condition}" if self.condition else ""
        return f"{where}{condition} — {state}{moved}" + (
            f": {self.message}" if self.message else ""
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "line": self.line,
            "condition": self.condition,
            "verified": self.verified,
            "actual_line": self.actual_line,
            "message": self.message,
        }


@dataclass(slots=True)
class Frame:
    """One stack frame."""

    id: int
    name: str
    path: str = ""
    line: int = 0

    def render(self) -> str:
        where = f"  at {Path(self.path).name}:{self.line}" if self.path else ""
        return f"{self.name}{where}"

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "path": self.path, "line": self.line}


@dataclass(slots=True)
class StopInfo:
    """Why the program is not running."""

    reason: str = ""
    thread_id: int = 0
    description: str = ""
    text: str = ""
    hit_breakpoints: list[int] = field(default_factory=list)

    def render(self) -> str:
        parts = [self.description or self.reason or "stopped"]
        if self.text:
            parts.append(self.text)
        return " — ".join(parts)


class DebugSession:
    """One debugged program, driven over DAP."""

    def __init__(self, spec: AdapterSpec, *, cwd: Path | None = None) -> None:
        self.spec = spec
        self.cwd = cwd
        self._process: asyncio.subprocess.Process | None = None
        self._reader: asyncio.Task[None] | None = None
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._events: dict[str, asyncio.Event] = {}
        self._seq = 0
        self.capabilities: dict[str, Any] = {}
        self.output: list[str] = []
        self.stopped: StopInfo | None = None
        self.terminated = False
        self.exit_code: int | None = None
        self.program: str = ""
        self.breakpoints: dict[str, list[Breakpoint]] = {}

    # -- lifecycle ---------------------------------------------------------- #
    @property
    def running(self) -> bool:
        return self._process is not None and self._process.returncode is None

    @property
    def paused(self) -> bool:
        return self.stopped is not None and not self.terminated

    def _event(self, name: str) -> asyncio.Event:
        return self._events.setdefault(name, asyncio.Event())

    async def start(self) -> DebugSession:
        try:
            self._process = await asyncio.create_subprocess_exec(
                *self.spec.resolved(),
                cwd=str(self.cwd) if self.cwd else None,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
        except OSError as exc:
            raise DebuggerError(
                f"could not start {self.spec.name}: {exc}. Install it with: {self.spec.install}"
            ) from exc
        self._reader = asyncio.create_task(self._read_loop(), name=f"dap:{self.spec.name}")
        response = await self._request(
            "initialize",
            {
                "clientID": "glaze",
                "adapterID": self.spec.name,
                "linesStartAt1": True,
                "columnsStartAt1": True,
                "pathFormat": "path",
                "supportsRunInTerminalRequest": False,
                "supportsVariableType": True,
            },
        )
        self.capabilities = response.get("body") or {}
        return self

    async def launch(
        self,
        program: str,
        *,
        args: list[str] | None = None,
        breakpoints: dict[str, list[tuple[int, str]]] | None = None,
        stop_on_entry: bool = False,
        timeout: float = 60.0,
    ) -> StopInfo | None:
        """Start the program under the debugger and run until it stops or ends.

        Breakpoints are set between the ``initialized`` event and
        ``configurationDone``, which is the only window most adapters honour.
        """
        self.program = program
        configuration = {
            **self.spec.launch,
            "request": "launch",
            "name": "glaze",
            "program": program,
            "args": args or [],
            "stopOnEntry": stop_on_entry,
            "cwd": str(self.cwd) if self.cwd else str(Path(program).parent),
        }

        launch_task = asyncio.create_task(self._request("launch", configuration, timeout=timeout))
        try:
            await asyncio.wait_for(self._event("initialized").wait(), 20)
        except TimeoutError as exc:
            await self.stop()
            raise DebuggerError(
                f"{self.spec.name} never sent the initialized event — it may not "
                f"support launching {Path(program).name}"
            ) from exc

        for path, entries in (breakpoints or {}).items():
            await self.set_breakpoints(path, entries)
        with contextlib.suppress(DebuggerError):
            await self._request("configurationDone", {})

        with contextlib.suppress(Exception):
            await launch_task

        return await self.wait_for_stop(timeout=timeout)

    async def stop(self) -> None:
        if self._process is None:
            return
        with contextlib.suppress(Exception):
            await asyncio.wait_for(self._request("disconnect", {"terminateDebuggee": True}), 5)
        if self._reader is not None:
            self._reader.cancel()
            await asyncio.gather(self._reader, return_exceptions=True)
            self._reader = None
        if self._process.returncode is None:
            self._process.terminate()
            with contextlib.suppress(TimeoutError, ProcessLookupError):
                await asyncio.wait_for(self._process.wait(), 5)
        self._process = None
        for future in self._pending.values():
            if not future.done():
                future.cancel()
        self._pending.clear()

    async def __aenter__(self) -> DebugSession:
        return await self.start()

    async def __aexit__(self, *exc: object) -> None:
        await self.stop()

    # -- transport ----------------------------------------------------------- #
    async def _request(
        self, command: str, arguments: dict[str, Any], *, timeout: float = 30.0
    ) -> dict[str, Any]:
        if self._process is None or self._process.stdin is None:
            raise DebuggerError(f"{self.spec.name} is not running")
        self._seq += 1
        seq = self._seq
        future: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._pending[seq] = future

        body = json.dumps(
            {"seq": seq, "type": "request", "command": command, "arguments": arguments}
        ).encode("utf-8")
        self._process.stdin.write(f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body)
        with contextlib.suppress(ConnectionResetError, BrokenPipeError):
            await self._process.stdin.drain()

        try:
            response = await asyncio.wait_for(future, timeout)
        except TimeoutError as exc:
            self._pending.pop(seq, None)
            raise DebuggerError(
                f"{self.spec.name} did not answer {command} within {timeout:.0f}s"
            ) from exc
        if not response.get("success", True):
            raise DebuggerError(
                f"{command} failed: {response.get('message') or 'no reason given'}"
            )
        return response

    async def _read_loop(self) -> None:
        stream = self._process.stdout if self._process else None
        if stream is None:
            return
        try:
            while True:
                headers: dict[str, str] = {}
                while True:
                    line = await stream.readline()
                    if not line:
                        self._finish()
                        return
                    text = line.decode("utf-8", "replace").strip()
                    if not text:
                        break
                    key, _, value = text.partition(":")
                    headers[key.strip().lower()] = value.strip()
                length = int(headers.get("content-length", 0))
                if not length:
                    continue
                self._dispatch(json.loads((await stream.readexactly(length)).decode("utf-8")))
        except (asyncio.IncompleteReadError, asyncio.CancelledError):
            self._finish()
        except Exception as exc:  # noqa: BLE001
            _log.warning("dap reader stopped", extra={"adapter": self.spec.name, "error": str(exc)})
            self._finish()

    def _finish(self) -> None:
        self.terminated = True
        self._event("terminated").set()
        self._event("stopped").set()

    def _dispatch(self, message: dict[str, Any]) -> None:
        kind = message.get("type")
        if kind == "response":
            future = self._pending.pop(message.get("request_seq", -1), None)
            if future is not None and not future.done():
                future.set_result(message)
            return
        if kind != "event":
            return

        event = message.get("event", "")
        body = message.get("body") or {}
        if event == "stopped":
            self.stopped = StopInfo(
                reason=str(body.get("reason", "")),
                thread_id=int(body.get("threadId", 0) or 0),
                description=str(body.get("description", "")),
                text=str(body.get("text", "")),
                hit_breakpoints=list(body.get("hitBreakpointIds") or []),
            )
            self._event("stopped").set()
        elif event == "continued":
            self.stopped = None
            self._event("stopped").clear()
        elif event == "output":
            # Only what the program itself printed. debugpy emits its own
            # handshake on the "console" category and telemetry alongside it;
            # both would otherwise appear as the program's output.
            category = str(body.get("category", "stdout"))
            text = str(body.get("output", ""))
            if text and category in {"stdout", "stderr"}:
                self.output.append(text)
                del self.output[:-500]
        elif event in {"terminated", "exited"}:
            self.exit_code = body.get("exitCode", self.exit_code)
            self._finish()
        self._event(event).set()

    async def wait_for_stop(self, *, timeout: float = 60.0) -> StopInfo | None:
        """Wait until the program stops or ends. None means it ran to completion.

        Settled state is checked before waiting. An adapter is free to send
        ``stopped`` while we are still sending ``configurationDone`` — debugpy
        routinely does — and a wait that cleared the event first would discard
        the very notification it is about to wait for, then block until the
        timeout on a program already sitting at the breakpoint. Clearing belongs
        to :meth:`resume`, which does it *before* asking the program to move.
        """
        if self.terminated:
            return None
        if self.stopped is not None:
            return self.stopped

        stopped, terminated = self._event("stopped"), self._event("terminated")
        waiters = [asyncio.create_task(stopped.wait()), asyncio.create_task(terminated.wait())]
        try:
            done, pending = await asyncio.wait(
                waiters, timeout=timeout, return_when=asyncio.FIRST_COMPLETED
            )
            for task in pending:
                task.cancel()
            if not done:
                raise DebuggerError(
                    f"the program neither stopped nor exited within {timeout:.0f}s — "
                    "it may be waiting for input, or looping"
                )
        finally:
            for task in waiters:
                if not task.done():
                    task.cancel()
        return None if self.terminated else self.stopped

    # -- inspection ----------------------------------------------------------- #
    async def set_breakpoints(
        self, path: str, entries: list[tuple[int, str]]
    ) -> list[Breakpoint]:
        """Replace the breakpoints in one file. DAP has no incremental API."""
        response = await self._request(
            "setBreakpoints",
            {
                "source": {"path": str(Path(path).resolve())},
                "breakpoints": [
                    {"line": line, **({"condition": condition} if condition else {})}
                    for line, condition in entries
                ],
            },
        )
        verified = (response.get("body") or {}).get("breakpoints") or []
        result = []
        for (line, condition), actual in zip(entries, verified, strict=False):
            result.append(
                Breakpoint(
                    path=str(path),
                    line=line,
                    condition=condition,
                    verified=bool(actual.get("verified")),
                    actual_line=actual.get("line"),
                    message=str(actual.get("message", "")),
                )
            )
        self.breakpoints[str(Path(path).resolve())] = result
        return result

    async def stack(self, *, limit: int = 30) -> list[Frame]:
        if not self.paused:
            raise DebuggerError("the program is not stopped — there is no stack to read")
        thread = self.stopped.thread_id if self.stopped else 0
        response = await self._request(
            "stackTrace", {"threadId": thread, "startFrame": 0, "levels": limit}
        )
        frames = (response.get("body") or {}).get("stackFrames") or []
        return [
            Frame(
                id=int(frame.get("id", 0)),
                name=str(frame.get("name", "?")),
                path=str((frame.get("source") or {}).get("path", "")),
                line=int(frame.get("line", 0)),
            )
            for frame in frames
        ]

    async def variables(self, frame_id: int | None = None) -> dict[str, list[dict[str, Any]]]:
        """Locals and arguments in a frame, grouped by scope."""
        if not self.paused:
            raise DebuggerError("the program is not stopped — there are no variables to read")
        if frame_id is None:
            frames = await self.stack(limit=1)
            if not frames:
                raise DebuggerError("no stack frames available")
            frame_id = frames[0].id

        scopes = (
            await self._request("scopes", {"frameId": frame_id})
        ).get("body", {}).get("scopes") or []
        result: dict[str, list[dict[str, Any]]] = {}
        for scope in scopes:
            if scope.get("expensive"):
                # Globals on a large program can be thousands of entries.
                continue
            reference = scope.get("variablesReference", 0)
            if not reference:
                continue
            body = (
                await self._request("variables", {"variablesReference": reference})
            ).get("body", {})
            entries = [
                {
                    "name": str(entry.get("name", "")),
                    "value": truncate(str(entry.get("value", "")), 300),
                    "type": str(entry.get("type", "")),
                }
                for entry in body.get("variables") or []
                if str(entry.get("name", "")) not in _PRESENTATION_ONLY
            ]
            if entries:
                result[str(scope.get("name", "scope"))] = entries
        return result

    async def evaluate(self, expression: str, *, frame_id: int | None = None) -> str:
        if frame_id is None and self.paused:
            frames = await self.stack(limit=1)
            frame_id = frames[0].id if frames else None
        response = await self._request(
            "evaluate",
            {
                "expression": expression,
                "frameId": frame_id,
                "context": "repl" if frame_id is None else "watch",
            },
        )
        body = response.get("body") or {}
        value = str(body.get("result", ""))
        kind = str(body.get("type", ""))
        return f"{value}" + (f"   ({kind})" if kind else "")

    async def resume(self, action: str = "continue", *, timeout: float = 60.0) -> StopInfo | None:
        """continue | next | stepIn | stepOut, then wait for the next stop."""
        if not self.paused:
            raise DebuggerError("the program is already running")
        thread = self.stopped.thread_id if self.stopped else 0
        command = {
            "continue": "continue",
            "over": "next",
            "into": "stepIn",
            "out": "stepOut",
        }.get(action, action)
        self.stopped = None
        self._event("stopped").clear()
        await self._request(command, {"threadId": thread})
        return await self.wait_for_stop(timeout=timeout)

    def render_output(self, *, limit: int = 100) -> str:
        return "".join(self.output[-limit:]).strip()


#: file.py:42 or file.py:function_name
_LOCATION = re.compile(r"^(?P<path>.+?):(?P<target>[^:]+)$")


async def resolve_location(location: str, *, workspace: Path | None = None) -> tuple[Path, int]:
    """Turn ``file:line`` or ``file:function`` into a real (path, line).

    Naming the function is what a person does, and it survives the file being
    edited between reading it and setting the breakpoint — which a line number
    does not.
    """
    match = _LOCATION.match(location.strip())
    if not match:
        raise DebuggerError(
            f"{location!r} is not a location — use 'file.py:42' or 'file.py:function_name'"
        )
    raw_path, target = match.group("path"), match.group("target").strip()
    path = Path(raw_path).expanduser()
    if not path.is_absolute() and workspace is not None:
        path = (workspace / path).resolve()
    if not await to_thread(path.is_file):
        raise DebuggerError(f"no such file: {path}")

    if target.isdigit():
        return path, int(target)

    text = await to_thread(lambda: path.read_text(encoding="utf-8", errors="replace"))
    pattern = re.compile(
        rf"^\s*(?:async\s+)?(?:def|fn|func|void|int|static|public|private|[\w:<>*&]+)\s+"
        rf"[\w:*&]*\b{re.escape(target)}\s*\("
    )
    for number, line in enumerate(text.splitlines(), start=1):
        if pattern.match(line):
            # The body, not the signature: a breakpoint on the `def` line never
            # fires in Python and is ambiguous everywhere else.
            return path, number + 1
    raise DebuggerError(
        f"no function named {target!r} in {path.name} — pass a line number instead"
    )


__all__ = [
    "ADAPTERS",
    "AdapterSpec",
    "Breakpoint",
    "DebugSession",
    "DebuggerError",
    "Frame",
    "StopInfo",
    "adapter_for",
    "describe_adapters",
    "missing_hint",
    "resolve_location",
]
