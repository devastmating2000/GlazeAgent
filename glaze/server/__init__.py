"""The Agent API: one boundary between the agent and any interface.

    Desktop UI  →  Agent API (this)  →  Agent runtime  →  Planner / model
                                                       →  Tools → Skills
                                                       →  Computer / files / shell

The CLI talks to :class:`~glaze.runtime.app.GlazeApp` directly because it lives
in the same process. Anything that does not — the desktop shell today, a mobile
companion or an editor plugin later — talks to it through here: JSON over HTTP
for reads, JSON over a WebSocket for the conversation and the event stream.

The contract is :mod:`.protocol` and nothing else. :mod:`.bridge` moves messages
between that contract and the running agent; :mod:`.app` projects read-only
views of state the agent already owns; :mod:`.transport` is the plumbing, on
the standard library, because a desktop app is not a reason for the CLI to grow
a web framework.
"""

from __future__ import annotations

from glaze.server.app import DesktopServer
from glaze.server.bridge import Bridge, BridgeError, DesktopApprovalBroker, Session, Turn
from glaze.server.protocol import PROTOCOL_VERSION, ClientMessage, Envelope, ServerMessage
from glaze.server.transport import Request, Response, Server, TransportError, WebSocket

__all__ = [
    "PROTOCOL_VERSION",
    "Bridge",
    "BridgeError",
    "ClientMessage",
    "DesktopApprovalBroker",
    "DesktopServer",
    "Envelope",
    "Request",
    "Response",
    "Server",
    "ServerMessage",
    "Session",
    "TransportError",
    "Turn",
    "WebSocket",
]
