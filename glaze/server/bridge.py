"""The bridge: one desktop client, one running agent.

This is the only place that knows about both sides. It owns nothing the agent
owns — no planning, no tool selection, no memory — and it makes no decisions the
UI should make. It moves messages, and it does three things that are harder than
they look.

**Streaming without losing the events.** ``Agent.stream()`` yields assistant
text; everything else the agent does — tools starting, plans forming, jobs
finishing — arrives on the event bus, asynchronously and out of band. The bridge
subscribes to the bus for the whole connection and interleaves both into one
ordered stream, so the UI can render "thinking, then a tool, then more text" in
the order it actually happened.

**Approvals that block the agent and not the server.** When a tool needs
confirmation, the executor awaits the broker. The broker here sends a message
and waits on a future; the connection keeps reading, so the UI stays live while
that one tool call is suspended. A timeout resolves to *denied*, because a
dialog nobody answered is not consent.

**Cancellation that means it.** Ctrl-C in the CLI and the stop button in the UI
reach the same :meth:`Agent.cancel`.
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from glaze.core.errors import GlazeError
from glaze.core.events import Event
from glaze.core.types import JSONObject, new_id, utc_now
from glaze.core.utils.text import truncate
from glaze.observability.logging import get_logger
from glaze.safety.approvals import ApprovalRequest, ApprovalResponse
from glaze.server import protocol
from glaze.server.transport import WebSocket

_log = get_logger("server.bridge")

#: An approval dialog nobody answers is not consent.
APPROVAL_TIMEOUT = 300.0


class BridgeError(GlazeError):
    code = "bridge_error"


@dataclass(slots=True)
class Turn:
    """One prompt and everything that came back."""

    prompt: str
    id: str = field(default_factory=lambda: new_id("turn"))
    answer: str = ""
    at: Any = field(default_factory=utc_now)
    events: list[JSONObject] = field(default_factory=list)
    status: str = "running"

    def to_dict(self) -> JSONObject:
        return {
            "id": self.id,
            "prompt": self.prompt,
            "answer": self.answer,
            "status": self.status,
            "at": self.at.isoformat(),
            "events": len(self.events),
        }


@dataclass(slots=True)
class Session:
    """A conversation, as the sidebar shows it."""

    id: str = field(default_factory=lambda: new_id("sess"))
    title: str = "New session"
    project: str = ""
    turns: list[Turn] = field(default_factory=list)
    created_at: Any = field(default_factory=utc_now)

    def summarise(self, prompt: str) -> None:
        """The first prompt names the session — a list of 'New session' is useless."""
        if self.title == "New session" and prompt.strip():
            self.title = truncate(prompt.strip().splitlines()[0], 60)

    def to_dict(self, *, full: bool = False) -> JSONObject:
        payload: JSONObject = {
            "id": self.id,
            "title": self.title,
            "project": self.project,
            "turns": len(self.turns),
            "created_at": self.created_at.isoformat(),
            "updated_at": (self.turns[-1].at if self.turns else self.created_at).isoformat(),
        }
        if full:
            payload["history"] = [turn.to_dict() for turn in self.turns]
            payload["messages"] = [
                message
                for turn in self.turns
                for message in (
                    {"role": "user", "text": turn.prompt, "at": turn.at.isoformat()},
                    {"role": "assistant", "text": turn.answer, "at": turn.at.isoformat()},
                )
                if message["text"]
            ]
        return payload


class DesktopApprovalBroker:
    """Asks the desktop UI, and treats silence as refusal."""

    def __init__(self, bridge: Bridge) -> None:
        self._bridge = bridge
        self._pending: dict[str, asyncio.Future[ApprovalResponse]] = {}
        self._remembered: dict[str, bool] = {}

    async def request(self, request: ApprovalRequest) -> ApprovalResponse:
        remembered = self._remembered.get(request.tool)
        if remembered is not None:
            return ApprovalResponse(approved=remembered, note="remembered")

        if not self._bridge.connected:
            # Nobody is watching. Refusing is the only safe answer, and saying
            # why beats a silent denial the user later has to reverse-engineer.
            return ApprovalResponse(
                approved=False, note="no desktop client connected to approve this"
            )

        future: asyncio.Future[ApprovalResponse] = asyncio.get_running_loop().create_future()
        self._pending[request.id] = future
        await self._bridge.send(
            protocol.approval_request(
                request_id=request.id,
                tool=request.tool,
                summary=request.summary,
                risk=request.risk.label,
                reason=request.reason,
                arguments=_safe_arguments(request.arguments),
            )
        )
        try:
            return await asyncio.wait_for(future, APPROVAL_TIMEOUT)
        except TimeoutError:
            return ApprovalResponse(approved=False, note="no answer within 5 minutes")
        finally:
            self._pending.pop(request.id, None)

    def resolve(self, request_id: str, *, approved: bool, remember: bool = False) -> bool:
        future = self._pending.get(request_id)
        if future is None or future.done():
            return False
        future.set_result(ApprovalResponse(approved=approved, remember=remember))
        return True

    def remember(self, tool: str, approved: bool) -> None:
        self._remembered[tool] = approved

    def recall(self, tool: str) -> bool | None:
        return self._remembered.get(tool)

    def forget_all(self) -> None:
        self._remembered.clear()

    @property
    def pending(self) -> list[str]:
        return list(self._pending)


class Bridge:
    """Connects one desktop client to the running agent."""

    def __init__(self, app: Any) -> None:
        self.app = app
        self.socket: WebSocket | None = None
        self.sessions: dict[str, Session] = {}
        self.current: Session = self._new_session()
        self.approvals = DesktopApprovalBroker(self)
        self._subscription: Any = None
        self._active_turn: Turn | None = None
        self._run_task: asyncio.Task[None] | None = None

    # -- sessions ------------------------------------------------------------ #
    def _new_session(self) -> Session:
        session = Session(project=str(self.project))
        self.sessions[session.id] = session
        return session

    def start_session(self) -> Session:
        self.current = self._new_session()
        return self.current

    def select_session(self, session_id: str) -> Session:
        session = self.sessions.get(session_id)
        if session is None:
            raise BridgeError(f"unknown session {session_id!r}")
        self.current = session
        return session

    @property
    def project(self) -> Path:
        return Path(self.app.config.paths.workspace)

    # -- connection ---------------------------------------------------------- #
    @property
    def connected(self) -> bool:
        return self.socket is not None and not self.socket.closed

    async def attach(self, socket: WebSocket) -> None:
        """Take over as the connected client and start forwarding events."""
        self.socket = socket
        if self.app.events is not None and self._subscription is None:
            self._subscription = self.app.events.subscribe("*", self._on_event)
        llm = self.app.config.llm
        active = llm.providers.get(llm.default)
        await self.send(
            protocol.hello(
                session_id=self.current.id,
                project=str(self.project),
                assistant=self.app.config.general.assistant_name,
                # The model is what the user chose; the provider is what it runs
                # on. Showing "gpt-4o" without saying whether that is OpenAI or
                # a local endpoint pretending to be it is a way to lose an
                # afternoon.
                model=active.model if active else llm.default,
                provider=llm.default,
                skills=len(self.app.skills.loaded),
                tools=len(self.app.registry),
                capabilities={
                    "rollback": self.app.config.agent.rollback,
                    "triggers": getattr(self.app, "triggers", None) is not None,
                    "voice": self.app.config.voice.enabled,
                    "planning": self.app.config.agent.planner.mode != "never",
                    "git": True,
                    "settings": True,
                },
            )
        )

    async def detach(self) -> None:
        if self._subscription is not None:
            with contextlib.suppress(Exception):
                self._subscription.cancel()
            self._subscription = None
        self.socket = None
        await self.cancel()

    async def send(self, envelope: protocol.Envelope) -> None:
        if self.socket is None or self.socket.closed:
            return
        with contextlib.suppress(Exception):
            await self.socket.send_json(envelope.to_dict())

    async def _on_event(self, event: Event) -> None:
        """Forward one bus event, and keep it on the turn for the transcript."""
        if self._active_turn is not None and event.name in protocol.ACTIVITY_EVENTS:
            self._active_turn.events.append({"name": event.name, "payload": event.payload})
            del self._active_turn.events[:-200]
        await self.send(protocol.event(event.name, event.payload, source=event.source))

    # -- turns ----------------------------------------------------------------- #
    async def submit(self, text: str) -> None:
        """Run a prompt, streaming the answer back as it is produced."""
        prompt = text.strip()
        if not prompt:
            return
        if self._run_task is not None and not self._run_task.done():
            await self.send(protocol.error("already working on the previous request"))
            return

        turn = Turn(prompt=prompt)
        self.current.summarise(prompt)
        self.current.turns.append(turn)
        self._active_turn = turn
        self._run_task = asyncio.create_task(self._drive(turn), name=f"desktop-run:{turn.id}")

    async def _drive(self, turn: Turn) -> None:
        await self.send(protocol.run_started(turn.id, turn.prompt))
        chunks: list[str] = []
        try:
            async for chunk in self.app.stream(turn.prompt):
                chunks.append(chunk)
                await self.send(protocol.token(turn.id, chunk))
            turn.status = "done"
        except asyncio.CancelledError:
            turn.status = "cancelled"
            raise
        except Exception as exc:  # noqa: BLE001 - reported to the UI, never raised at it
            _log.exception("desktop run failed")
            turn.status = "failed"
            await self.send(protocol.error("the request failed", detail=str(exc)))
        finally:
            turn.answer = "".join(chunks).strip()
            state = self._run_state()
            self._active_turn = None
            await self.send(
                protocol.run_finished(turn.id, {"status": turn.status, **state})
            )

    def _run_state(self) -> JSONObject:
        """The agent's own account of the turn, when it kept one."""
        agent = getattr(self.app, "agent", None)
        run = getattr(agent, "current_run", None) if agent else None
        if run is None:
            return {}
        with contextlib.suppress(Exception):
            payload = run.to_dict()
            return {
                "confidence": payload.get("confidence"),
                "iterations": payload.get("iterations"),
                "tools_used": payload.get("tools_used", []),
                "tokens": payload.get("tokens"),
                "duration_s": payload.get("duration_s"),
            }
        return {}

    async def cancel(self) -> bool:
        """Stop the current turn. Safe to call when nothing is running."""
        agent = getattr(self.app, "agent", None)
        stopped = bool(agent and agent.cancel("stopped from the desktop app"))
        if self._run_task is not None and not self._run_task.done():
            self._run_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._run_task
            stopped = True
        self._run_task = None
        self._active_turn = None
        return stopped

    @property
    def busy(self) -> bool:
        return self._run_task is not None and not self._run_task.done()

    # -- project ---------------------------------------------------------------- #
    async def open_project(self, path: str) -> Path:
        """Point the agent at a different folder.

        The workspace is what every file and shell tool resolves relative paths
        against, so this is the single switch that moves the agent to another
        project — not a UI-only notion of "current folder".
        """
        target = Path(path).expanduser()
        if not target.is_dir():
            raise BridgeError(f"not a directory: {target}")
        resolved = target.resolve()
        self.app.config.paths.workspace = resolved
        self.current.project = str(resolved)
        await self.send(protocol.project_changed(str(resolved), resolved.name))
        _log.info("project changed", extra={"project": str(resolved)})
        return resolved

    # -- incoming --------------------------------------------------------------- #
    async def handle(self, message: JSONObject) -> None:
        """Dispatch one client message. Unknown types are reported, not ignored."""
        kind = str(message.get("type", ""))
        if kind == protocol.ClientMessage.PROMPT.value:
            await self.submit(str(message.get("text", "")))
        elif kind == protocol.ClientMessage.CANCEL.value:
            await self.cancel()
        elif kind == protocol.ClientMessage.APPROVAL.value:
            approved = bool(message.get("approved"))
            remember = bool(message.get("remember"))
            request_id = str(message.get("request", ""))
            if remember and message.get("tool"):
                self.approvals.remember(str(message["tool"]), approved)
            if not self.approvals.resolve(request_id, approved=approved, remember=remember):
                await self.send(protocol.error(f"approval {request_id} is no longer waiting"))
        elif kind == protocol.ClientMessage.OPEN_PROJECT.value:
            try:
                await self.open_project(str(message.get("path", "")))
            except BridgeError as exc:
                await self.send(protocol.error(exc.message))
        elif kind == protocol.ClientMessage.PING.value:
            await self.send(protocol.pong())
        else:
            await self.send(protocol.error(f"unknown message type {kind!r}"))


def _safe_arguments(arguments: JSONObject) -> JSONObject:
    """Trim arguments for display without hiding what the tool will do."""
    trimmed: JSONObject = {}
    for key, value in list(arguments.items())[:20]:
        if isinstance(value, str) and len(value) > 2000:
            trimmed[key] = value[:2000] + f"… ({len(value)} chars)"
        else:
            trimmed[key] = value
    return trimmed


__all__ = [
    "APPROVAL_TIMEOUT",
    "Bridge",
    "BridgeError",
    "DesktopApprovalBroker",
    "Session",
    "Turn",
]
