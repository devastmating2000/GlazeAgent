"""The contract between the desktop UI and the agent.

This module is the whole interface. The UI knows these message shapes and
nothing else about Python; the agent knows these message shapes and nothing at
all about React. Everything that crosses the boundary is JSON described here,
which is what keeps agent logic out of the interface and rendering logic out of
the agent.

Two directions, deliberately asymmetric:

**Client → server** is small and imperative — send a prompt, cancel it, answer
an approval, open a project. Five verbs. A UI that needs a sixth is a UI that
has started making decisions the agent should be making.

**Server → client** is a stream of facts: tokens as they are generated, every
event the agent's own bus publishes, approval requests that block until
answered, and lifecycle notifications. The UI subscribes to what happened
rather than asking what is true, which is what makes the activity panel live
rather than polled.

The event names are not re-invented here. ``tool.started``, ``agent.plan``,
``job.finished`` and the rest are the names the agent already publishes
internally; the bridge forwards them verbatim. One vocabulary, not two.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from glaze.core.types import JSONObject, new_id, utc_now

#: Bumped when a message shape changes incompatibly. The desktop shell checks
#: this on connect and refuses to run against a version it does not know, which
#: is better than silently mis-rendering a half-understood stream.
#:
#: 2 — the handshake carries the provider behind the model, and settings changes
#: are announced rather than polled.
PROTOCOL_VERSION = 2


class ClientMessage(str, Enum):
    """What the UI may ask for."""

    PROMPT = "prompt"
    CANCEL = "cancel"
    APPROVAL = "approval"
    OPEN_PROJECT = "open_project"
    PING = "ping"


class ServerMessage(str, Enum):
    """What the agent reports."""

    #: Handshake, sent once on connect.
    HELLO = "hello"
    #: A chunk of assistant text.
    TOKEN = "token"
    #: Anything the agent's own event bus published.
    EVENT = "event"
    #: A turn began / ended.
    RUN_STARTED = "run.started"
    RUN_FINISHED = "run.finished"
    #: A tool needs a human decision before it runs.
    APPROVAL_REQUEST = "approval.request"
    #: The project root changed.
    PROJECT = "project"
    #: Configuration changed — the model, a provider, or a section of settings.
    SETTINGS = "settings"
    #: Something went wrong that is not a tool failure.
    ERROR = "error"
    PONG = "pong"


#: Events worth surfacing in the activity panel, in the order they matter.
#: Everything else still reaches the UI — this is what the panel highlights.
ACTIVITY_EVENTS = (
    "tool.started",
    "tool.finished",
    "tool.retry",
    "tool.denied",
    "tool.declined",
    "tool.rejected",
    "agent.plan",
    "agent.reflection",
    "agent.verified",
    "agent.clarification",
    "job.started",
    "job.finished",
    "job.failed",
    "trigger.suggestion",
)


@dataclass(slots=True)
class Envelope:
    """Every server-to-client message has this shape."""

    type: str
    payload: JSONObject = field(default_factory=dict)
    id: str = field(default_factory=lambda: new_id("msg"))
    at: Any = field(default_factory=utc_now)

    def to_dict(self) -> JSONObject:
        return {
            "type": self.type,
            "id": self.id,
            "at": self.at.isoformat() if hasattr(self.at, "isoformat") else str(self.at),
            **self.payload,
        }


def hello(
    *,
    session_id: str,
    project: str,
    assistant: str,
    model: str,
    skills: int,
    tools: int,
    provider: str = "",
    capabilities: dict[str, bool] | None = None,
) -> Envelope:
    """The first message on every connection: what this agent is and can do.

    The UI renders from this rather than from compiled-in assumptions, so a
    build with no voice, or no rollback, shows a shell without those affordances
    instead of buttons that fail.
    """
    return Envelope(
        type=ServerMessage.HELLO.value,
        payload={
            "protocol": PROTOCOL_VERSION,
            "session": session_id,
            "project": project,
            "assistant": assistant,
            "model": model,
            "provider": provider,
            "skills": skills,
            "tools": tools,
            "capabilities": capabilities or {},
        },
    )


def settings_changed(scope: str, summary: JSONObject) -> Envelope:
    """Configuration moved under the UI's feet.

    Settings are edited over HTTP — a request that can fail and needs a reply is
    a request, not a stream — but the *result* is broadcast, because a second
    window, a `glaze` command in a terminal, or the agent editing its own config
    all change what the status bar should say. Announcing it is what keeps every
    open view honest without any of them polling.
    """
    return Envelope(
        type=ServerMessage.SETTINGS.value, payload={"scope": scope, "summary": summary}
    )


def token(run_id: str, text: str) -> Envelope:
    return Envelope(type=ServerMessage.TOKEN.value, payload={"run": run_id, "text": text})


def event(name: str, payload: JSONObject, *, source: str | None = None) -> Envelope:
    return Envelope(
        type=ServerMessage.EVENT.value,
        payload={
            "event": name,
            "source": source,
            "activity": name in ACTIVITY_EVENTS,
            "data": payload,
        },
    )


def run_started(run_id: str, prompt: str) -> Envelope:
    return Envelope(
        type=ServerMessage.RUN_STARTED.value, payload={"run": run_id, "prompt": prompt}
    )


def run_finished(run_id: str, state: JSONObject) -> Envelope:
    return Envelope(type=ServerMessage.RUN_FINISHED.value, payload={"run": run_id, **state})


def approval_request(
    *,
    request_id: str,
    tool: str,
    summary: str,
    risk: str,
    reason: str,
    arguments: JSONObject,
) -> Envelope:
    return Envelope(
        type=ServerMessage.APPROVAL_REQUEST.value,
        payload={
            "request": request_id,
            "tool": tool,
            "summary": summary,
            "risk": risk,
            "reason": reason,
            "arguments": arguments,
        },
    )


def project_changed(path: str, name: str) -> Envelope:
    return Envelope(type=ServerMessage.PROJECT.value, payload={"path": path, "name": name})


def error(message: str, *, detail: str = "") -> Envelope:
    return Envelope(
        type=ServerMessage.ERROR.value, payload={"message": message, "detail": detail}
    )


def pong() -> Envelope:
    return Envelope(type=ServerMessage.PONG.value)


__all__ = [
    "ACTIVITY_EVENTS",
    "PROTOCOL_VERSION",
    "ClientMessage",
    "Envelope",
    "ServerMessage",
    "approval_request",
    "error",
    "event",
    "hello",
    "pong",
    "project_changed",
    "run_finished",
    "run_started",
    "settings_changed",
    "token",
]
