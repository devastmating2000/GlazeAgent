"""The Agent API: transport, protocol and bridge.

The desktop UI is only as trustworthy as this boundary, so the tests lean on the
parts that would fail quietly: token checks, path traversal, WebSocket framing
with real masked frames, and approvals that must never default to yes.

Everything runs against a real socket on a real ephemeral port — a mocked
transport would not have caught the masking or the handshake.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import struct
from pathlib import Path
from typing import Any

import pytest

from glaze.core.events import EventBus
from glaze.core.types import RiskLevel
from glaze.safety.approvals import ApprovalRequest
from glaze.server import protocol
from glaze.server.app import DesktopServer, _read_text, _walk_tree
from glaze.server.bridge import Bridge, BridgeError, Session, Turn
from glaze.server.transport import Response, Server, TransportError, accept_key, new_token


# --------------------------------------------------------------------------- #
# A stand-in for GlazeApp: the bridge only needs this much of it.
# --------------------------------------------------------------------------- #
class FakeConfig:
    def __init__(self, workspace: Path):
        self.paths = type("P", (), {"workspace": workspace})()
        self.general = type("G", (), {"assistant_name": "Glaze"})()
        self.llm = type("L", (), {"default": "test-model"})()
        self.voice = type("V", (), {"enabled": False})()
        self.agent = type(
            "A", (), {"rollback": True, "planner": type("PL", (), {"mode": "auto"})()}
        )()
        self.safety = type("S", (), {"granted_permissions": lambda self=None: set()})()


class FakeApp:
    def __init__(self, workspace: Path, *, chunks: list[str] | None = None):
        self.config = FakeConfig(workspace)
        self.events = EventBus()
        self.skills = type("S", (), {"loaded": {"a": 1, "b": 2}, "failures": []})()
        self.registry = _FakeRegistry()
        self.executor = type("E", (), {"approvals": None})()
        self.agent = _FakeAgent()
        self._chunks = chunks if chunks is not None else ["Hello", " there"]
        self.prompts: list[str] = []

    async def stream(self, text: str):
        self.prompts.append(text)
        for chunk in self._chunks:
            await asyncio.sleep(0)
            yield chunk


class _FakeRegistry:
    def __len__(self):
        return 3

    def all(self):
        class _T:
            qualified_name = "fs.read"
            skill = "fs"
            description = "Read a file."
            risk = RiskLevel.SAFE
            permissions: frozenset = frozenset()
            tags = ("files",)

        return [_T()]

    def for_skill(self, _name):
        return []


class _FakeAgent:
    def __init__(self):
        self.current_run = None
        self.cancelled = False

    def cancel(self, _reason=""):
        self.cancelled = True
        return True


@pytest.fixture
def workspace(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("print('hi')\n")
    (tmp_path / "README.md").write_text("# demo\n")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("secret")
    (tmp_path / "node_modules").mkdir()
    return tmp_path


@pytest.fixture
async def server(workspace):
    desktop = DesktopServer(FakeApp(workspace), port=0)
    await desktop.start()
    yield desktop
    await desktop.stop()


# --------------------------------------------------------------------------- #
# A tiny HTTP/WS client. Writing one is how the framing gets tested.
# --------------------------------------------------------------------------- #
async def request(
    server: DesktopServer,
    method: str,
    path: str,
    *,
    token: str | None = "auto",
    body: Any = None,
) -> tuple[int, Any]:
    reader, writer = await asyncio.open_connection("127.0.0.1", server.transport.port)
    payload = json.dumps(body).encode() if body is not None else b""
    lines = [f"{method} {path} HTTP/1.1", "Host: localhost"]
    if token == "auto":
        lines.append(f"Authorization: Bearer {server.token}")
    elif token:
        lines.append(f"Authorization: Bearer {token}")
    if payload:
        lines.append("Content-Type: application/json")
    lines.append(f"Content-Length: {len(payload)}")
    writer.write(("\r\n".join(lines) + "\r\n\r\n").encode() + payload)
    await writer.drain()

    head = await reader.readuntil(b"\r\n\r\n")
    status = int(head.split(b" ")[1])
    headers = dict(
        line.split(b": ", 1)
        for line in head.split(b"\r\n")[1:]
        if b": " in line
    )
    length = int(headers.get(b"Content-Length", b"0"))
    raw = await reader.readexactly(length) if length else b""
    writer.close()
    return status, (json.loads(raw) if raw else None)


class SocketClient:
    """A WebSocket client that masks its frames, as the RFC requires."""

    def __init__(self, reader, writer):
        self.reader, self.writer = reader, writer

    @classmethod
    async def connect(cls, server: DesktopServer, *, token: str | None = None):
        reader, writer = await asyncio.open_connection("127.0.0.1", server.transport.port)
        key = base64.b64encode(os.urandom(16)).decode()
        writer.write(
            (
                f"GET /ws?token={token or server.token} HTTP/1.1\r\n"
                "Host: localhost\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
            ).encode()
        )
        await writer.drain()
        head = await reader.readuntil(b"\r\n\r\n")
        assert b"101" in head, head
        assert accept_key(key).encode() in head
        return cls(reader, writer)

    async def send(self, payload: dict) -> None:
        data = json.dumps(payload).encode()
        mask = os.urandom(4)
        masked = bytes(byte ^ mask[i % 4] for i, byte in enumerate(data))
        header = bytearray([0x81])
        if len(data) < 126:
            header.append(0x80 | len(data))
        else:
            header.append(0x80 | 126)
            header.extend(struct.pack(">H", len(data)))
        self.writer.write(bytes(header) + mask + masked)
        await self.writer.drain()

    async def receive(self, *, timeout: float = 5.0) -> dict:
        async def _read():
            header = await self.reader.readexactly(2)
            length = header[1] & 0x7F
            if length == 126:
                length = struct.unpack(">H", await self.reader.readexactly(2))[0]
            elif length == 127:
                length = struct.unpack(">Q", await self.reader.readexactly(8))[0]
            return json.loads(await self.reader.readexactly(length))

        return await asyncio.wait_for(_read(), timeout)

    async def until(self, kind: str, *, limit: int = 40) -> dict:
        for _ in range(limit):
            message = await self.receive()
            if message.get("type") == kind:
                return message
        raise AssertionError(f"never saw a {kind} message")

    async def close(self):
        self.writer.close()


# --------------------------------------------------------------------------- #
# Transport
# --------------------------------------------------------------------------- #
class TestTransport:
    def test_refuses_to_bind_off_loopback(self):
        with pytest.raises(TransportError, match="loopback"):
            Server(host="0.0.0.0")  # noqa: S104 - the point of the test

    def test_tokens_are_unguessable_and_unique(self):
        tokens = {new_token() for _ in range(50)}
        assert len(tokens) == 50
        assert all(len(token) >= 30 for token in tokens)

    def test_accept_key_is_the_specified_computation(self):
        """base64(sha1(key + GUID)) over the key *as received*, not decoded.

        Correctness against a real peer is covered by the handshake tests below,
        which fail if a browser or Electron would reject the response.
        """
        import base64
        import hashlib

        key = "dGhlIHNhbXBsZSBub25jZQ=="
        guid = "258EAFA5-E914-47DA-95CA-5AB0DC85B11D"
        expected = base64.b64encode(hashlib.sha1((key + guid).encode()).digest()).decode()  # noqa: S324
        assert accept_key(key) == expected
        assert len(accept_key(key)) == 28  # base64 of 20 sha1 bytes

    def test_accept_key_is_deterministic_and_key_dependent(self):
        assert accept_key("aaaa") == accept_key("aaaa")
        assert accept_key("aaaa") != accept_key("bbbb")

    def test_a_response_renders_a_valid_status_line(self):
        rendered = Response.json({"ok": True}).render()
        assert rendered.startswith(b"HTTP/1.1 200 OK\r\n")
        assert b"Content-Length: 12" in rendered
        assert rendered.endswith(b'{"ok": true}')

    async def test_health_needs_no_token(self, server):
        status, body = await request(server, "GET", "/api/health", token=None)
        assert status == 200 and body["ok"]

    async def test_everything_else_needs_one(self, server):
        status, body = await request(server, "GET", "/api/state", token=None)
        assert status == 401
        assert "token" in body["error"]

    async def test_a_wrong_token_is_refused(self, server):
        status, _ = await request(server, "GET", "/api/state", token="not-the-token")
        assert status == 401

    async def test_an_unknown_route_is_404(self, server):
        status, _ = await request(server, "GET", "/api/nope")
        assert status == 404

    async def test_a_wrong_method_says_what_is_allowed(self, server):
        status, body = await request(server, "DELETE", "/api/state")
        assert status == 405
        assert "GET" in body["error"]


# --------------------------------------------------------------------------- #
# Read routes
# --------------------------------------------------------------------------- #
class TestRoutes:
    async def test_state_describes_the_agent(self, server):
        _status, body = await request(server, "GET", "/api/state")
        assert body["assistant"] == "Glaze"
        assert body["tools"] == 3
        assert body["skills"] == 2

    async def test_the_tree_omits_noise(self, server):
        _status, body = await request(server, "GET", "/api/tree")
        names = {entry["name"] for entry in body["entries"]}
        assert "src" in names and "README.md" in names
        assert ".git" not in names and "node_modules" not in names

    async def test_reading_a_file(self, server, workspace):
        _status, body = await request(
            server, "GET", f"/api/file?path={workspace / 'src' / 'main.py'}"
        )
        assert body["content"] == "print('hi')\n"
        assert body["language"] == "python"

    async def test_path_traversal_is_refused(self, server):
        status, body = await request(server, "GET", "/api/file?path=../../etc/passwd")
        assert status == 403
        assert "outside the open project" in body["error"]

    async def test_an_absolute_path_outside_the_project_is_refused(self, server):
        status, _ = await request(server, "GET", "/api/file?path=/etc/hostname")
        assert status == 403

    async def test_a_missing_file_is_404(self, server):
        status, _ = await request(server, "GET", "/api/file?path=ghost.py")
        assert status == 404

    async def test_tools_can_be_searched(self, server):
        _status, body = await request(server, "GET", "/api/tools?q=read")
        assert body["count"] == 1

    async def test_sessions_start_with_one(self, server):
        _status, body = await request(server, "GET", "/api/sessions")
        assert len(body["sessions"]) == 1
        assert body["current"] == body["sessions"][0]["id"]

    async def test_opening_a_project_moves_the_workspace(self, server, tmp_path):
        other = tmp_path / "other"
        other.mkdir()
        status, body = await request(server, "POST", "/api/project", body={"path": str(other)})
        assert status == 200
        assert body["path"] == str(other.resolve())
        assert Path(server.app.config.paths.workspace) == other.resolve()

    async def test_opening_something_that_is_not_a_directory(self, server, workspace):
        status, body = await request(
            server, "POST", "/api/project", body={"path": str(workspace / "README.md")}
        )
        assert status == 400
        assert "not a directory" in body["error"]


class TestProjection:
    def test_walk_skips_hidden_and_build_directories(self, workspace):
        names = {entry["name"] for entry in _walk_tree(workspace, 2)}
        assert names == {"src", "README.md"}

    def test_walk_puts_directories_first(self, workspace):
        kinds = [entry["kind"] for entry in _walk_tree(workspace, 1)]
        assert kinds == sorted(kinds, key=lambda kind: kind != "directory")

    def test_binary_files_read_as_none(self, tmp_path):
        blob = tmp_path / "a.bin"
        blob.write_bytes(b"\x00\x01\x02")
        assert _read_text(blob) is None

    def test_text_survives_bad_bytes(self, tmp_path):
        path = tmp_path / "a.txt"
        path.write_bytes(b"caf\xe9")
        assert _read_text(path) is not None


# --------------------------------------------------------------------------- #
# WebSocket
# --------------------------------------------------------------------------- #
class TestSocket:
    async def test_hello_arrives_first(self, server):
        client = await SocketClient.connect(server)
        hello = await client.receive()
        assert hello["type"] == "hello"
        assert hello["protocol"] == protocol.PROTOCOL_VERSION
        assert hello["tools"] == 3
        await client.close()

    async def test_a_bad_token_is_refused_before_the_upgrade(self, server):
        reader, writer = await asyncio.open_connection("127.0.0.1", server.transport.port)
        writer.write(
            b"GET /ws?token=wrong HTTP/1.1\r\nHost: localhost\r\n"
            b"Upgrade: websocket\r\nConnection: Upgrade\r\n"
            b"Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n"
        )
        await writer.drain()
        head = await reader.readuntil(b"\r\n\r\n")
        assert b"401" in head
        writer.close()

    async def test_a_prompt_streams_back(self, server):
        client = await SocketClient.connect(server)
        await client.receive()  # hello
        await client.send({"type": "prompt", "text": "say hello"})

        await client.until("run.started")
        tokens = []
        while True:
            message = await client.receive()
            if message["type"] == "token":
                tokens.append(message["text"])
            elif message["type"] == "run.finished":
                break
        assert "".join(tokens) == "Hello there"
        await client.close()

    async def test_bus_events_are_forwarded(self, server):
        client = await SocketClient.connect(server)
        await client.receive()
        await server.app.events.emit("tool.started", source="tool", tool="fs.read")
        message = await client.until("event")
        assert message["event"] == "tool.started"
        assert message["activity"] is True
        await client.close()

    async def test_ping_is_answered(self, server):
        client = await SocketClient.connect(server)
        await client.receive()
        await client.send({"type": "ping"})
        assert (await client.until("pong"))["type"] == "pong"
        await client.close()

    async def test_an_unknown_message_is_reported(self, server):
        client = await SocketClient.connect(server)
        await client.receive()
        await client.send({"type": "nonsense"})
        assert "unknown message type" in (await client.until("error"))["message"]
        await client.close()

    async def test_malformed_json_does_not_kill_the_connection(self, server):
        client = await SocketClient.connect(server)
        await client.receive()
        data = b"{not json"
        mask = os.urandom(4)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
        client.writer.write(bytes([0x81, 0x80 | len(data)]) + mask + masked)
        await client.writer.drain()
        assert "not valid JSON" in (await client.until("error"))["message"]
        # Still usable afterwards.
        await client.send({"type": "ping"})
        assert (await client.until("pong"))["type"] == "pong"
        await client.close()

    async def test_opening_a_project_over_the_socket(self, server, tmp_path):
        other = tmp_path / "elsewhere"
        other.mkdir()
        client = await SocketClient.connect(server)
        await client.receive()
        await client.send({"type": "open_project", "path": str(other)})
        message = await client.until("project")
        assert message["name"] == "elsewhere"
        await client.close()


# --------------------------------------------------------------------------- #
# Bridge and approvals
# --------------------------------------------------------------------------- #
class TestBridge:
    async def test_a_session_is_named_by_its_first_prompt(self, workspace):
        bridge = Bridge(FakeApp(workspace))
        bridge.current.summarise("refactor the parser please")
        assert bridge.current.title == "refactor the parser please"

    async def test_the_title_does_not_change_on_the_second_prompt(self, workspace):
        session = Session()
        session.summarise("first")
        session.summarise("second")
        assert session.title == "first"

    async def test_selecting_an_unknown_session(self, workspace):
        with pytest.raises(BridgeError, match="unknown session"):
            Bridge(FakeApp(workspace)).select_session("sess_nope")

    async def test_opening_a_missing_directory(self, workspace):
        with pytest.raises(BridgeError, match="not a directory"):
            await Bridge(FakeApp(workspace)).open_project(str(workspace / "ghost"))

    async def test_a_turn_records_the_answer(self, workspace):
        turn = Turn(prompt="x")
        turn.answer = "done"
        assert turn.to_dict()["answer"] == "done"

    async def test_cancel_reaches_the_agent(self, workspace):
        app = FakeApp(workspace)
        bridge = Bridge(app)
        await bridge.cancel()
        assert app.agent.cancelled


class TestApprovals:
    async def test_nothing_is_approved_with_no_client_connected(self, workspace):
        bridge = Bridge(FakeApp(workspace))
        response = await bridge.approvals.request(
            ApprovalRequest(tool="shell.run", summary="rm -rf /", risk=RiskLevel.CRITICAL)
        )
        assert not response.approved
        assert "no desktop client" in (response.note or "")

    async def test_the_ui_is_asked_and_its_answer_is_used(self, server):
        client = await SocketClient.connect(server)
        await client.receive()

        asked = asyncio.create_task(
            server.bridge.approvals.request(
                ApprovalRequest(
                    tool="filesystem.delete",
                    summary="delete report.pdf",
                    risk=RiskLevel.HIGH,
                    arguments={"path": "/tmp/report.pdf"},
                )
            )
        )
        message = await client.until("approval.request")
        assert message["tool"] == "filesystem.delete"
        assert message["risk"] == "high"

        await client.send({"type": "approval", "request": message["request"], "approved": True})
        assert (await asked).approved
        await client.close()

    async def test_declining_is_honoured(self, server):
        client = await SocketClient.connect(server)
        await client.receive()
        asked = asyncio.create_task(
            server.bridge.approvals.request(
                ApprovalRequest(tool="shell.run", summary="run it", risk=RiskLevel.HIGH)
            )
        )
        message = await client.until("approval.request")
        await client.send({"type": "approval", "request": message["request"], "approved": False})
        assert not (await asked).approved
        await client.close()

    async def test_remembering_skips_the_next_dialog(self, workspace):
        bridge = Bridge(FakeApp(workspace))
        bridge.approvals.remember("git.commit", True)
        response = await bridge.approvals.request(
            ApprovalRequest(tool="git.commit", summary="commit", risk=RiskLevel.MEDIUM)
        )
        assert response.approved and response.note == "remembered"

    async def test_answering_an_expired_request_is_reported(self, server):
        client = await SocketClient.connect(server)
        await client.receive()
        await client.send({"type": "approval", "request": "apr_gone", "approved": True})
        assert "no longer waiting" in (await client.until("error"))["message"]
        await client.close()

    async def test_serving_redirects_approvals_away_from_the_terminal(self, server):
        assert server.app.executor.approvals is server.bridge.approvals

    async def test_long_arguments_are_trimmed_for_display(self, server):
        from glaze.server.bridge import _safe_arguments

        trimmed = _safe_arguments({"content": "x" * 5000})
        assert len(trimmed["content"]) < 2100
        assert "5000 chars" in trimmed["content"]


# --------------------------------------------------------------------------- #
# Protocol
# --------------------------------------------------------------------------- #
class TestProtocol:
    def test_every_envelope_carries_a_type_and_a_time(self):
        payload = protocol.token("run_1", "hi").to_dict()
        assert payload["type"] == "token"
        assert payload["run"] == "run_1"
        assert payload["at"]

    def test_activity_events_are_flagged(self):
        assert protocol.event("tool.started", {}).to_dict()["activity"] is True
        assert protocol.event("memory.saved", {}).to_dict()["activity"] is False

    def test_hello_reports_capabilities(self):
        payload = protocol.hello(
            session_id="s",
            project="/tmp",
            assistant="Glaze",
            model="m",
            skills=1,
            tools=2,
            capabilities={"rollback": True},
        ).to_dict()
        assert payload["capabilities"]["rollback"] is True
        assert payload["protocol"] == protocol.PROTOCOL_VERSION

    def test_the_client_verbs_are_a_short_list(self):
        """A growing client vocabulary means logic is leaking into the UI."""
        assert len(list(protocol.ClientMessage)) <= 6

    def test_an_error_carries_its_detail(self):
        payload = protocol.error("failed", detail="because").to_dict()
        assert payload["message"] == "failed" and payload["detail"] == "because"
