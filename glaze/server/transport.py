"""HTTP and WebSocket over asyncio, with no third-party dependency.

Glaze ships with two runtime dependencies and the CLI has no business growing a
web framework because a *desktop app* wants one. So this is a small HTTP/1.1
server and an RFC 6455 WebSocket implementation, in the same spirit as the
urllib HTTP fallback and the pure-Python ELF parser: the boring protocol work is
done once, here, and nothing above it has to care.

It is deliberately not a general-purpose server. It serves one desktop client on
loopback: no TLS, no virtual hosts, no keep-alive pipelining games. What it does
handle is the part that bites — correct frame masking, fragmentation
reassembly, control frames interleaved with data, and a close handshake that
does not leave the UI hanging.

Security is not optional here. This process can run shell commands, so the
server binds to loopback only and every request carries a token minted at
startup. A local port that executes commands without authentication is a
serious hole, not a convenience.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import json
import os
import struct
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from glaze.core.errors import GlazeError
from glaze.observability.logging import get_logger

_log = get_logger("server.transport")

#: From RFC 6455 §4.2.2. Concatenated with the client key to compute the accept
#: value. Every character matters and a wrong one is invisible from the inside:
#: the server and a client that share the mistake agree perfectly, and only a
#: real browser refuses the handshake. :func:`accept_key` is pinned against the
#: worked example published in the RFC for exactly that reason.
_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

_OPCODE_CONTINUATION = 0x0
_OPCODE_TEXT = 0x1
_OPCODE_BINARY = 0x2
_OPCODE_CLOSE = 0x8
_OPCODE_PING = 0x9
_OPCODE_PONG = 0xA

#: A desktop client sending more than this in one frame is confused or hostile.
MAX_FRAME_BYTES = 8 * 1024 * 1024
MAX_BODY_BYTES = 32 * 1024 * 1024

#: The scheme the desktop shell serves its interface from. It must match
#: ``SCHEME`` in ``desktop/electron/main.ts``: that page is the client, and its
#: origin is what the browser puts on every request it makes here.
DESKTOP_ORIGIN = "glaze://app"

#: Origins allowed to talk to the agent. The built interface, and the Vite dev
#: server when someone is working on it. Everything else — a page in a browser
#: that found the port — is refused before the token is even considered.
ALLOWED_ORIGINS = frozenset(
    {
        DESKTOP_ORIGIN,
        "http://localhost:5273",
        "http://127.0.0.1:5273",
    }
)


def _cors(origin: str) -> dict[str, str]:
    """Headers letting the desktop page read the reply.

    The allowed origin is echoed rather than ``*`` because these responses carry
    the contents of the user's files, and it is never ``null``: that was correct
    only while the interface loaded over ``file://``, and stopped being correct
    the moment it got a real origin.
    """
    if origin not in ALLOWED_ORIGINS:
        return {}
    return {
        "Access-Control-Allow-Origin": origin,
        "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
        "Access-Control-Allow-Headers": "Authorization, Content-Type",
        "Access-Control-Max-Age": "600",
        "Vary": "Origin",
    }


class TransportError(GlazeError):
    code = "transport_error"


class Refused(GlazeError):
    """A request the caller is not allowed to make, as opposed to a bad one.

    Separate from :class:`TransportError` so the status code is decided by the
    type raised rather than by matching on the message — a rule that quietly
    stops applying the first time someone rewords an error string.
    """

    code = "refused"


@dataclass(slots=True)
class Request:
    """One parsed HTTP request."""

    method: str
    path: str
    query: dict[str, str]
    headers: dict[str, str]
    body: bytes = b""

    def json(self) -> Any:
        if not self.body:
            return None
        try:
            return json.loads(self.body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise TransportError(f"body is not valid JSON: {exc}") from exc

    def param(self, name: str, default: str = "") -> str:
        return self.query.get(name, default)

    @property
    def wants_upgrade(self) -> bool:
        return (
            self.headers.get("upgrade", "").lower() == "websocket"
            and "upgrade" in self.headers.get("connection", "").lower()
        )


@dataclass(slots=True)
class Response:
    """One HTTP response."""

    status: int = 200
    body: bytes = b""
    content_type: str = "application/json"
    headers: dict[str, str] = field(default_factory=dict)

    @classmethod
    def json(cls, payload: Any, *, status: int = 200) -> Response:
        return cls(
            status=status,
            body=json.dumps(payload, default=str).encode("utf-8"),
            content_type="application/json",
        )

    @classmethod
    def text(cls, body: str, *, status: int = 200, content_type: str = "text/plain") -> Response:
        return cls(status=status, body=body.encode("utf-8"), content_type=content_type)

    @classmethod
    def error(cls, status: int, message: str) -> Response:
        return cls.json({"error": message, "status": status}, status=status)

    def render(self) -> bytes:
        reason = {
            200: "OK", 201: "Created", 204: "No Content", 400: "Bad Request",
            401: "Unauthorized", 403: "Forbidden", 404: "Not Found",
            405: "Method Not Allowed", 413: "Payload Too Large",
            500: "Internal Server Error",
        }.get(self.status, "OK")
        headers = {
            "Content-Type": self.content_type,
            "Content-Length": str(len(self.body)),
            "Connection": "close",
            # Cross-origin headers are added per request by the server, which is
            # the only place that knows who asked. A response has no default
            # here on purpose: a stray browser tab that finds this port gets no
            # permission to read the reply.
            "X-Content-Type-Options": "nosniff",
            **self.headers,
        }
        head = f"HTTP/1.1 {self.status} {reason}\r\n" + "".join(
            f"{key}: {value}\r\n" for key, value in headers.items()
        )
        return (head + "\r\n").encode("utf-8") + self.body


class WebSocket:
    """One accepted WebSocket connection."""

    def __init__(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        self._reader = reader
        self._writer = writer
        self._closed = False
        self._send_lock = asyncio.Lock()

    @property
    def closed(self) -> bool:
        return self._closed or self._writer.is_closing()

    # -- receiving ---------------------------------------------------------- #
    async def receive(self) -> str | None:
        """The next text message, or None when the peer closes.

        Control frames are answered here rather than surfaced: a caller that had
        to handle pings would get it wrong, and a missed ping looks exactly like
        a hung agent.
        """
        buffer = bytearray()
        message_opcode: int | None = None

        while not self._closed:
            try:
                fin, opcode, payload = await self._read_frame()
            except (asyncio.IncompleteReadError, ConnectionError):
                self._closed = True
                return None

            if opcode == _OPCODE_CLOSE:
                await self._close_frame()
                self._closed = True
                return None
            if opcode == _OPCODE_PING:
                await self._send_frame(_OPCODE_PONG, payload)
                continue
            if opcode == _OPCODE_PONG:
                continue

            if opcode in (_OPCODE_TEXT, _OPCODE_BINARY):
                message_opcode = opcode
                buffer = bytearray(payload)
            elif opcode == _OPCODE_CONTINUATION:
                buffer.extend(payload)
            else:
                raise TransportError(f"unsupported websocket opcode 0x{opcode:x}")

            if len(buffer) > MAX_FRAME_BYTES:
                await self.close(1009, "message too large")
                return None
            if fin:
                if message_opcode == _OPCODE_BINARY:
                    continue  # the desktop protocol is JSON text only
                return buffer.decode("utf-8", "replace")
        return None

    async def _read_frame(self) -> tuple[bool, int, bytes]:
        header = await self._reader.readexactly(2)
        fin = bool(header[0] & 0x80)
        opcode = header[0] & 0x0F
        masked = bool(header[1] & 0x80)
        length = header[1] & 0x7F

        if length == 126:
            length = struct.unpack(">H", await self._reader.readexactly(2))[0]
        elif length == 127:
            length = struct.unpack(">Q", await self._reader.readexactly(8))[0]
        if length > MAX_FRAME_BYTES:
            raise TransportError(f"frame of {length} bytes exceeds the limit")

        # RFC 6455: every client-to-server frame must be masked. An unmasked one
        # is either a broken client or something pretending to be one.
        if not masked:
            raise TransportError("client frame was not masked")
        mask = await self._reader.readexactly(4)
        payload = bytearray(await self._reader.readexactly(length))
        for index in range(length):
            payload[index] ^= mask[index % 4]
        return fin, opcode, bytes(payload)

    # -- sending -------------------------------------------------------------- #
    async def send(self, message: str) -> None:
        await self._send_frame(_OPCODE_TEXT, message.encode("utf-8"))

    async def send_json(self, payload: Any) -> None:
        await self.send(json.dumps(payload, default=str))

    async def _send_frame(self, opcode: int, payload: bytes) -> None:
        if self.closed:
            return
        header = bytearray([0x80 | opcode])
        length = len(payload)
        # Server-to-client frames are never masked.
        if length < 126:
            header.append(length)
        elif length < 1 << 16:
            header.append(126)
            header.extend(struct.pack(">H", length))
        else:
            header.append(127)
            header.extend(struct.pack(">Q", length))

        async with self._send_lock:
            try:
                self._writer.write(bytes(header) + payload)
                await self._writer.drain()
            except (ConnectionError, RuntimeError):
                self._closed = True

    async def close(self, code: int = 1000, reason: str = "") -> None:
        if self._closed:
            return
        with contextlib.suppress(Exception):
            await self._send_frame(
                _OPCODE_CLOSE, struct.pack(">H", code) + reason.encode("utf-8")[:120]
            )
        self._closed = True
        with contextlib.suppress(Exception):
            self._writer.close()

    async def _close_frame(self) -> None:
        with contextlib.suppress(Exception):
            await self._send_frame(_OPCODE_CLOSE, struct.pack(">H", 1000))


Handler = Callable[[Request], Awaitable[Response]]
SocketHandler = Callable[[WebSocket, Request], Awaitable[None]]


def accept_key(client_key: str) -> str:
    """The Sec-WebSocket-Accept value for a client's key."""
    digest = hashlib.sha1((client_key + _WS_GUID).encode("utf-8")).digest()  # noqa: S324
    return base64.b64encode(digest).decode("ascii")


def new_token() -> str:
    """A fresh bearer token for this server instance."""
    return base64.urlsafe_b64encode(os.urandom(24)).decode("ascii").rstrip("=")


class Server:
    """A loopback HTTP + WebSocket server for exactly one desktop client."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        token: str | None = None,
    ) -> None:
        if host not in {"127.0.0.1", "::1", "localhost"}:
            raise TransportError(
                f"refusing to bind to {host!r} — this server can run shell "
                "commands and must stay on loopback"
            )
        self.host = host
        self.requested_port = port
        self.token = token or new_token()
        self.port = port
        self._routes: dict[tuple[str, str], Handler] = {}
        self._socket_handler: SocketHandler | None = None
        self._server: asyncio.AbstractServer | None = None
        self._connections: set[asyncio.Task[None]] = set()

    # -- routing ------------------------------------------------------------- #
    def route(self, method: str, path: str) -> Callable[[Handler], Handler]:
        def register(handler: Handler) -> Handler:
            self._routes[(method.upper(), path)] = handler
            return handler

        return register

    def websocket(self, handler: SocketHandler) -> SocketHandler:
        self._socket_handler = handler
        return handler

    # -- lifecycle ------------------------------------------------------------ #
    async def start(self) -> Server:
        self._server = await asyncio.start_server(
            self._handle, self.host, self.requested_port
        )
        sockets = self._server.sockets or ()
        self.port = sockets[0].getsockname()[1] if sockets else self.requested_port
        _log.info("desktop server listening", extra={"host": self.host, "port": self.port})
        return self

    async def stop(self) -> None:
        for task in list(self._connections):
            task.cancel()
        if self._connections:
            await asyncio.gather(*self._connections, return_exceptions=True)
            self._connections.clear()
        if self._server is not None:
            self._server.close()
            with contextlib.suppress(Exception):
                await self._server.wait_closed()
            self._server = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    async def serve_forever(self) -> None:
        if self._server is None:
            await self.start()
        assert self._server is not None  # noqa: S101
        async with self._server:
            await self._server.serve_forever()

    # -- connection handling --------------------------------------------------- #
    async def _handle(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        task = asyncio.current_task()
        if task is not None:
            self._connections.add(task)
        try:
            request = await self._read_request(reader)
            if request is None:
                return

            origin = request.headers.get("origin", "")
            if origin and origin not in ALLOWED_ORIGINS:
                # A page in a browser can reach a loopback port, and the token
                # is the real defence — but refusing an unknown origin outright
                # means a stray tab cannot even provoke a reply. Non-browser
                # callers send no Origin at all and are unaffected.
                await self._respond(
                    writer, Response.error(403, f"origin {origin!r} is not allowed")
                )
                return

            if request.method == "OPTIONS":
                # The interface is served from its own scheme, so every request
                # to the agent is cross-origin and anything with a JSON body or
                # an Authorization header is preflighted first. An agent that
                # never answers OPTIONS is an agent whose every POST fails.
                await self._respond(writer, Response(status=204, headers=_cors(origin)))
                return

            if not self._authorised(request):
                await self._respond(writer, Response.error(401, "missing or bad token"))
                return
            if request.wants_upgrade:
                await self._upgrade(request, reader, writer)
                return

            response = await self._dispatch(request)
            response.headers.update(_cors(origin))
            await self._respond(writer, response)
        except TransportError as exc:
            with contextlib.suppress(Exception):
                await self._respond(writer, Response.error(400, exc.message))
        except (ConnectionError, asyncio.IncompleteReadError, asyncio.CancelledError):
            pass
        except Exception as exc:  # noqa: BLE001 - one bad request must not stop the server
            _log.exception("request failed")
            with contextlib.suppress(Exception):
                await self._respond(writer, Response.error(500, str(exc)))
        finally:
            if task is not None:
                self._connections.discard(task)
            with contextlib.suppress(Exception):
                writer.close()

    def _authorised(self, request: Request) -> bool:
        if request.path == "/api/health":
            return True  # the desktop shell probes this before it has the token
        supplied = request.headers.get("authorization", "")
        if supplied.lower().startswith("bearer "):
            supplied = supplied[7:]
        return _constant_time_equal(supplied or request.param("token"), self.token)

    async def _read_request(self, reader: asyncio.StreamReader) -> Request | None:
        try:
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 30)
        except (asyncio.IncompleteReadError, TimeoutError, asyncio.LimitOverrunError):
            return None

        lines = head.decode("latin-1").split("\r\n")
        parts = lines[0].split(" ")
        if len(parts) < 2:
            raise TransportError("malformed request line")
        method, target = parts[0].upper(), parts[1]

        headers: dict[str, str] = {}
        for line in lines[1:]:
            if not line:
                continue
            key, _, value = line.partition(":")
            headers[key.strip().lower()] = value.strip()

        length = int(headers.get("content-length", 0) or 0)
        if length > MAX_BODY_BYTES:
            raise TransportError("request body too large")
        body = await reader.readexactly(length) if length else b""

        parsed = urlparse(target)
        query = {key: values[0] for key, values in parse_qs(parsed.query).items()}
        return Request(
            method=method,
            path=unquote(parsed.path),
            query=query,
            headers=headers,
            body=body,
        )

    async def _dispatch(self, request: Request) -> Response:
        handler = self._routes.get((request.method, request.path))
        if handler is None:
            allowed = {m for m, p in self._routes if p == request.path}
            if allowed:
                return Response.error(405, f"{request.path} accepts {', '.join(sorted(allowed))}")
            return Response.error(404, f"no route for {request.method} {request.path}")
        try:
            return await handler(request)
        except GlazeError as exc:
            # A refused path or a bad argument is the caller's problem, not a
            # server fault. Returning 500 for it makes a UI show "something went
            # wrong" where it should show what was actually refused.
            status = 403 if isinstance(exc, Refused) else 400
            return Response.error(status, exc.message)

    async def _upgrade(
        self, request: Request, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        if self._socket_handler is None:
            await self._respond(writer, Response.error(404, "no websocket endpoint"))
            return
        key = request.headers.get("sec-websocket-key", "")
        if not key:
            await self._respond(writer, Response.error(400, "missing Sec-WebSocket-Key"))
            return

        handshake = (
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept_key(key)}\r\n\r\n"
        )
        writer.write(handshake.encode("ascii"))
        await writer.drain()

        socket = WebSocket(reader, writer)
        try:
            await self._socket_handler(socket, request)
        finally:
            await socket.close()

    async def _respond(self, writer: asyncio.StreamWriter, response: Response) -> None:
        writer.write(response.render())
        await writer.drain()


def _constant_time_equal(left: str, right: str) -> bool:
    import hmac

    return hmac.compare_digest(left.encode("utf-8"), right.encode("utf-8"))


__all__ = [
    "ALLOWED_ORIGINS",
    "DESKTOP_ORIGIN",
    "MAX_BODY_BYTES",
    "MAX_FRAME_BYTES",
    "Refused",
    "Request",
    "Response",
    "Server",
    "TransportError",
    "WebSocket",
    "accept_key",
    "new_token",
]
