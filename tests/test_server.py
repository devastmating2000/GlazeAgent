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
from types import SimpleNamespace
from typing import Any

import pytest

from glaze.config.schema import AppConfig
from glaze.core.events import EventBus
from glaze.core.types import RiskLevel
from glaze.runtime.app import GlazeApp
from glaze.safety.approvals import ApprovalRequest
from glaze.server import protocol, vcs
from glaze.server.app import DesktopServer, _read_text, _search, _walk_tree
from glaze.server.bridge import Bridge, BridgeError, Session, Turn
from glaze.server.projects import MAX_RECENT, ProjectError, ProjectStore, describe
from glaze.server.settings import REDACTED, SettingsError, SettingsService
from glaze.server.transport import (
    DESKTOP_ORIGIN,
    Response,
    Server,
    TransportError,
    accept_key,
    new_token,
)
from glaze.tools.executor import ExecutionOptions


# --------------------------------------------------------------------------- #
# A stand-in for GlazeApp: the bridge only needs this much of it.
#
# The *configuration* is the real one, not a stub. Settings are validated
# against the same Pydantic models the config file uses, so a fake config would
# only prove that a fake accepts anything.
# --------------------------------------------------------------------------- #
def build_config(workspace: Path) -> AppConfig:
    return AppConfig.model_validate(
        {
            "paths": {"workspace": str(workspace), "data_dir": str(workspace / ".glaze")},
            "llm": {
                "default": "primary",
                "providers": {
                    "primary": {"type": "openai", "model": "gpt-4o-mini", "api_key": "sk-secret1234"},
                    "local": {"type": "ollama", "model": "llama3.1"},
                },
            },
        }
    )


class FakeApp:
    def __init__(self, workspace: Path, *, chunks: list[str] | None = None):
        self.config = build_config(workspace)
        self.events = EventBus()
        self.skills = type("S", (), {"loaded": {"a": 1, "b": 2}, "failures": []})()
        self.registry = _FakeRegistry()
        self.llm = _FakeRouter()
        self.policy = None
        self.executor = SimpleNamespace(
            approvals=None, options=ExecutionOptions(), policy=None
        )
        self.router = SimpleNamespace(limit=48)
        self.agent = _FakeAgent()
        self._chunks = chunks if chunks is not None else ["Hello", " there"]
        self.prompts: list[str] = []

    def rebuild_policy(self):
        self.policy = GlazeApp._build_policy(self.config)
        self.executor.policy = self.policy
        return self.policy

    async def stream(self, text: str):
        self.prompts.append(text)
        for chunk in self._chunks:
            await asyncio.sleep(0)
            yield chunk


class _FakeRouter:
    """Enough of LLMRouter to observe reloads and answer a probe."""

    def __init__(self):
        self.reloaded: list[str | None] = []
        self.reply = "ok"
        self.error: Exception | None = None

    async def reload(self, name: str | None = None) -> None:
        self.reloaded.append(name)

    async def complete(self, _messages, **_kwargs):
        if self.error is not None:
            raise self.error
        return SimpleNamespace(
            text=self.reply,
            model="gpt-4o-mini",
            usage=SimpleNamespace(total_tokens=7),
        )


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


@pytest.fixture(autouse=True)
def isolated_home(tmp_path_factory, monkeypatch):
    """Keep every test out of the real config and data directories.

    Saving settings writes to the config file the config came from, or to the
    standard location when there is none — which is correct behaviour and a
    catastrophe in a test suite. Redirecting HOME is the structural guarantee
    that no test can reach a developer's own configuration, rather than a rule
    each test has to remember.
    """
    # Its own directory, not a child of ``tmp_path``: the workspace fixture
    # lives there and a stray "home" folder would show up in every tree walk.
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(home / ".local" / "share"))
    return home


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
async def _exchange(
    server: DesktopServer,
    method: str,
    path: str,
    *,
    token: str | None = "auto",
    body: Any = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[bytes, bytes], Any]:
    reader, writer = await asyncio.open_connection("127.0.0.1", server.transport.port)
    payload = json.dumps(body).encode() if body is not None else b""
    lines = [f"{method} {path} HTTP/1.1", "Host: localhost"]
    if token == "auto":
        lines.append(f"Authorization: Bearer {server.token}")
    elif token:
        lines.append(f"Authorization: Bearer {token}")
    for name, value in (headers or {}).items():
        lines.append(f"{name}: {value}")
    if payload:
        lines.append("Content-Type: application/json")
    lines.append(f"Content-Length: {len(payload)}")
    writer.write(("\r\n".join(lines) + "\r\n\r\n").encode() + payload)
    await writer.drain()

    head = await reader.readuntil(b"\r\n\r\n")
    status = int(head.split(b" ")[1])
    received = dict(
        line.split(b": ", 1)
        for line in head.split(b"\r\n")[1:]
        if b": " in line
    )
    length = int(received.get(b"Content-Length", b"0"))
    raw = await reader.readexactly(length) if length else b""
    writer.close()
    return status, received, (json.loads(raw) if raw else None)


async def request(
    server: DesktopServer,
    method: str,
    path: str,
    *,
    token: str | None = "auto",
    body: Any = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, Any]:
    status, _received, payload = await _exchange(
        server, method, path, token=token, body=body, headers=headers
    )
    return status, payload


async def request_headers(
    server: DesktopServer,
    method: str,
    path: str,
    *,
    token: str | None = "auto",
    headers: dict[str, str] | None = None,
) -> dict[bytes, bytes]:
    _status, received, _payload = await _exchange(
        server, method, path, token=token, headers=headers
    )
    return received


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

    def test_accept_key_matches_the_published_example(self):
        """The worked example from RFC 6455, as a literal.

        This is the one test in the file that must not compute its own
        expectation. An earlier version derived it from the same GUID the
        implementation uses, which is a tautology: the server and a client built
        from the same constant agree perfectly, every test passes, and no
        browser will complete the handshake. Only a value copied from the
        specification catches a wrong magic string — and a wrong one is exactly
        what that test was hiding.
        """
        assert accept_key("dGhlIHNhbXBsZSBub25jZQ==") == "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
        assert len(accept_key("dGhlIHNhbXBsZSBub25jZQ==")) == 28  # base64 of 20 sha1 bytes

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


# --------------------------------------------------------------------------- #
# Settings: the model, the providers, and the config sections
# --------------------------------------------------------------------------- #
class TestSettings:
    @pytest.fixture
    def service(self, tmp_path):
        return SettingsService(FakeApp(tmp_path))

    def test_sections_carry_their_schema(self, service):
        sections = {section["name"]: section for section in service.sections()}
        agent = sections["agent"]
        assert agent["schema"]["properties"]["max_iterations"]["type"] == "integer"
        assert agent["values"]["max_iterations"] == 16

    def test_secrets_never_leave_the_process(self, service):
        payload = service.providers()
        primary = next(row for row in payload["providers"] if row["name"] == "primary")
        assert primary["has_key"] is True
        assert primary["key_hint"] == "…1234"
        assert "sk-secret1234" not in json.dumps(payload)

    def test_provider_types_declare_what_they_need(self, service):
        types = {entry["type"]: entry for entry in service.provider_types()}
        assert types["openai"]["requires_key"] is True
        assert types["ollama"]["requires_key"] is False
        assert types["ollama"]["local"] is True
        assert "scripted" not in types  # a test double is not something to configure

    async def test_selecting_a_provider_rebuilds_it(self, service):
        await service.select_provider("local")
        assert service.config.llm.default == "local"
        # Without this the router would answer from a provider built when the
        # old settings were live.
        assert "local" in service.app.llm.reloaded

    async def test_selecting_something_unconfigured_is_refused(self, service):
        with pytest.raises(SettingsError):
            await service.select_provider("nope")

    async def test_changing_the_model(self, service):
        await service.set_model("primary", "gpt-4o")
        assert service.config.llm.providers["primary"].model == "gpt-4o"

    async def test_an_empty_model_is_refused(self, service):
        with pytest.raises(SettingsError):
            await service.set_model("primary", "   ")

    async def test_adding_a_provider(self, service):
        await service.upsert_provider(
            "work", {"type": "anthropic", "model": "claude-sonnet-4-5", "api_key": "k-abcdefgh"}
        )
        spec = service.config.llm.providers["work"]
        assert spec.type == "anthropic" and spec.api_key == "k-abcdefgh"

    async def test_editing_without_a_key_keeps_the_stored_one(self, service):
        await service.upsert_provider("primary", {"model": "gpt-4o", "api_key": None})
        assert service.config.llm.providers["primary"].api_key == "sk-secret1234"
        assert service.config.llm.providers["primary"].model == "gpt-4o"

    async def test_an_unknown_provider_type_is_refused(self, service):
        with pytest.raises(SettingsError):
            await service.upsert_provider("x", {"type": "telepathy", "model": "m"})

    async def test_a_hostile_provider_name_is_refused(self, service):
        with pytest.raises(SettingsError):
            await service.upsert_provider("../../etc/passwd", {"model": "m"})

    async def test_removing_a_provider_cleans_up_after_it(self, service):
        await service.set_roles({"planner": "local"})
        await service.set_fallbacks(["local"])
        await service.remove_provider("local")
        assert "local" not in service.config.llm.providers
        assert service.config.llm.fallbacks == []
        assert "planner" not in service.config.llm.roles

    async def test_the_last_provider_cannot_be_removed(self, service):
        await service.remove_provider("local")
        with pytest.raises(SettingsError):
            await service.remove_provider("primary")

    async def test_removing_the_default_selects_another(self, service):
        await service.remove_provider("primary")
        assert service.config.llm.default == "local"

    async def test_clearing_a_role_falls_back_to_the_default(self, service):
        await service.set_roles({"planner": "local"})
        await service.set_roles({"planner": ""})
        assert "planner" not in service.config.llm.roles
        assert service.config.llm.for_role("planner") == "primary"

    async def test_an_unknown_role_is_refused(self, service):
        with pytest.raises(SettingsError):
            await service.set_roles({"astrology": "local"})

    def test_patching_a_section_applies_immediately(self, service):
        result = service.patch("agent", {"tool_timeout": 30.0, "max_parallel_tools": 2})
        assert result["applied"] is True
        assert service.app.executor.options.default_timeout == 30.0
        assert service.app.executor.options.max_parallel == 2

    def test_patching_safety_rebuilds_the_policy(self, service):
        service.patch("safety", {"permissions": ["filesystem.read", "shell.exec"]})
        granted = {p.value for p in service.app.executor.policy.granted}
        assert "shell.exec" in granted

    def test_an_invalid_value_is_refused_before_anything_changes(self, service):
        before = service.config.agent.max_iterations
        with pytest.raises(SettingsError) as caught:
            service.patch("agent", {"max_iterations": 9999})
        assert "max_iterations" in str(caught.value)
        assert service.config.agent.max_iterations == before

    def test_an_unknown_section_is_refused(self, service):
        with pytest.raises(SettingsError):
            service.patch("nonsense", {})

    def test_a_placeholder_never_overwrites_a_stored_secret(self, service):
        service.patch("voice", {"stt": {"api_key": REDACTED}, "enabled": True})
        assert service.config.voice.stt.api_key is None
        assert service.config.voice.enabled is True

    def test_voice_changes_say_they_need_a_restart(self, service):
        assert service.patch("voice", {"enabled": True})["restart_required"] is True

    def test_saving_writes_real_secrets_with_tight_permissions(self, service, tmp_path):
        target = tmp_path / "conf" / "glaze.yaml"
        written = service.save(path=target)
        text = written.read_text()
        assert "sk-secret1234" in text  # the user's own file, not a display
        assert oct(written.stat().st_mode)[-3:] == "600"

    def test_a_saved_config_loads_back(self, service, tmp_path):
        service.patch("agent", {"max_iterations": 9})
        written = service.save(path=tmp_path / "roundtrip.yaml")
        reloaded = AppConfig.model_validate(
            __import__("yaml").safe_load(written.read_text())
        )
        assert reloaded.agent.max_iterations == 9
        assert reloaded.llm.providers["primary"].api_key == "sk-secret1234"

    async def test_a_probe_reports_success(self, service):
        result = await service.probe("primary")
        assert result["ok"] is True and result["reply"] == "ok"

    async def test_a_probe_reports_the_failure_rather_than_raising(self, service):
        service.app.llm.error = RuntimeError("401 unauthorised")
        result = await service.probe("primary")
        assert result["ok"] is False and "401" in result["error"]


class TestSettingsRoutes:
    async def test_reading_the_config(self, server):
        _status, body = await request(server, "GET", "/api/config")
        names = {section["name"] for section in body["sections"]}
        assert {"agent", "safety", "general"} <= names

    async def test_changing_the_model_over_http(self, server):
        _status, body = await request(
            server,
            "POST",
            "/api/providers",
            body={"action": "model", "name": "primary", "model": "gpt-4o"},
        )
        active = next(row for row in body["providers"] if row["name"] == "primary")
        assert active["model"] == "gpt-4o"

    async def test_a_bad_provider_change_is_a_400(self, server):
        status, body = await request(
            server, "POST", "/api/providers", body={"action": "select", "name": "imaginary"}
        )
        assert status == 400 and "imaginary" in body["error"]

    async def test_an_unknown_action_is_a_400(self, server):
        status, _body = await request(
            server, "POST", "/api/providers", body={"action": "detonate"}
        )
        assert status == 400

    async def test_a_rejected_section_is_a_400(self, server):
        status, body = await request(
            server,
            "POST",
            "/api/config",
            body={"section": "agent", "values": {"max_iterations": -1}},
        )
        assert status == 400 and "max_iterations" in body["error"]

    async def test_a_settings_change_is_announced(self, server):
        client = await SocketClient.connect(server)
        await client.receive()  # hello
        await request(
            server,
            "POST",
            "/api/providers",
            body={"action": "select", "name": "local", "persist": False},
        )
        message = await client.until("settings")
        assert message["summary"]["provider"] == "local"
        await client.close()


# --------------------------------------------------------------------------- #
# Projects
# --------------------------------------------------------------------------- #
class TestProjects:
    @pytest.fixture
    def store(self, tmp_path):
        return ProjectStore(tmp_path / "state" / "projects.json")

    def test_remembering_orders_by_recency(self, store, tmp_path):
        for name in ("one", "two", "three"):
            (tmp_path / name).mkdir()
            store.remember(tmp_path / name)
        assert [entry["name"] for entry in store.all()] == ["three", "two", "one"]

    def test_pinned_projects_stay_on_top(self, store, tmp_path):
        for name in ("one", "two"):
            (tmp_path / name).mkdir()
            store.remember(tmp_path / name)
        store.pin(tmp_path / "one")
        assert store.all()[0]["name"] == "one"

    def test_reopening_moves_it_up_without_duplicating(self, store, tmp_path):
        for name in ("one", "two"):
            (tmp_path / name).mkdir()
            store.remember(tmp_path / name)
        store.remember(tmp_path / "one")
        listing = store.all()
        assert len(listing) == 2 and listing[0]["name"] == "one" and listing[0]["opens"] == 2

    def test_the_registry_survives_a_restart(self, store, tmp_path):
        (tmp_path / "kept").mkdir()
        store.remember(tmp_path / "kept")
        assert ProjectStore(store.path).all()[0]["name"] == "kept"

    def test_a_corrupt_registry_costs_the_list_and_nothing_else(self, tmp_path):
        path = tmp_path / "projects.json"
        path.write_text("{not json")
        assert ProjectStore(path).all() == []

    def test_unpinned_projects_are_pruned(self, store, tmp_path):
        for index in range(MAX_RECENT + 5):
            folder = tmp_path / f"p{index}"
            folder.mkdir()
            store.remember(folder)
        assert len(store.all()) == MAX_RECENT

    def test_creating_a_project(self, store, tmp_path):
        project = store.create(tmp_path, "demo app", template="python", git=False)
        root = Path(project.path)
        assert (root / "README.md").read_text() == "# demo app\n"
        assert (root / ".gitignore").exists()
        # The folder name is kept; the identifier is derived from it.
        assert (root / "src" / "demo_app" / "__init__.py").exists()
        assert 'name = "demo_app"' in (root / "pyproject.toml").read_text()

    def test_creating_into_a_non_empty_folder_is_refused(self, store, tmp_path):
        (tmp_path / "taken").mkdir()
        (tmp_path / "taken" / "work.txt").write_text("mine")
        with pytest.raises(ProjectError):
            store.create(tmp_path, "taken")

    def test_a_traversing_name_is_refused(self, store, tmp_path):
        with pytest.raises(ProjectError):
            store.create(tmp_path, "../escape")

    def test_an_unknown_template_is_refused(self, store, tmp_path):
        with pytest.raises(ProjectError):
            store.create(tmp_path, "demo", template="cobol")

    def test_describe_identifies_the_project(self, tmp_path):
        (tmp_path / "pyproject.toml").write_text("[project]\n")
        (tmp_path / "package.json").write_text("{}")
        described = describe(tmp_path)
        assert set(described["kinds"]) == {"python", "node"}

    async def test_the_projects_route_lists_and_creates(self, server, workspace):
        _status, body = await request(server, "GET", "/api/projects")
        assert body["current"] == str(workspace)

        _status, created = await request(
            server,
            "POST",
            "/api/projects",
            body={"action": "create", "parent": str(workspace), "name": "fresh", "git": False},
        )
        assert created["project"]["name"] == "fresh"
        assert (workspace / "fresh" / "README.md").exists()

    async def test_creating_over_something_is_a_400(self, server, workspace):
        status, _body = await request(
            server,
            "POST",
            "/api/projects",
            body={"action": "create", "parent": str(workspace), "name": "src"},
        )
        assert status == 400


# --------------------------------------------------------------------------- #
# Version control
# --------------------------------------------------------------------------- #
def git_available() -> bool:
    from shutil import which

    return which("git") is not None


@pytest.mark.skipif(not git_available(), reason="git is not installed")
class TestVcs:
    @pytest.fixture
    async def repo(self, tmp_path):
        await vcs.run(tmp_path, "init", "-q")
        await vcs.run(tmp_path, "config", "user.email", "test@example.com")
        await vcs.run(tmp_path, "config", "user.name", "Test")
        (tmp_path / "tracked.txt").write_text("one\ntwo\nthree\n")
        await vcs.run(tmp_path, "add", "-A")
        await vcs.run(tmp_path, "commit", "-qm", "first")
        return tmp_path

    async def test_a_plain_folder_is_not_a_repository(self, tmp_path):
        payload = await vcs.status(tmp_path)
        assert payload["repository"] is False and payload["files"] == []

    async def test_a_clean_repository_reports_its_branch(self, repo):
        payload = await vcs.status(repo)
        assert payload["repository"] is True
        assert payload["clean"] is True
        assert payload["branch"]
        assert payload["last_commit"].endswith("first")

    async def test_modifications_are_listed(self, repo):
        (repo / "tracked.txt").write_text("one\ntwo\nthree!\n")
        payload = await vcs.status(repo)
        assert payload["files"][0]["status"] == "modified"
        assert payload["clean"] is False

    async def test_untracked_files_are_listed(self, repo):
        (repo / "new.txt").write_text("hello\n")
        payload = await vcs.status(repo)
        assert any(entry["status"] == "untracked" for entry in payload["files"])

    async def test_a_diff_counts_both_sides(self, repo):
        (repo / "tracked.txt").write_text("one\ntwo\nfour\nfive\n")
        payload = await vcs.diff(repo)
        assert payload["added"] == 2 and payload["removed"] == 1
        assert payload["files"][0]["name"] == "tracked.txt"

    async def test_an_untracked_file_still_renders_as_a_patch(self, repo):
        (repo / "brand new.txt").write_text("a\nb\n")
        payload = await vcs.diff(repo)
        entry = next(item for item in payload["files"] if item["name"] == "brand new.txt")
        assert entry["created"] is True and entry["added"] == 2
        assert entry["diff"].startswith("@@ -0,0 +1,2 @@")

    async def test_staged_and_unstaged_are_separable(self, repo):
        (repo / "tracked.txt").write_text("one\ntwo\nchanged\n")
        await vcs.run(repo, "add", "tracked.txt")
        staged = await vcs.diff(repo, staged=True)
        assert staged["files"] and staged["files"][0]["added"] == 1
        unstaged = await vcs.diff(repo, staged=False)
        assert unstaged["files"] == []

    async def test_the_log_is_readable(self, repo):
        entries = await vcs.log(repo, 5)
        assert entries[0]["subject"] == "first" and entries[0]["author"] == "Test"


# --------------------------------------------------------------------------- #
# Search
# --------------------------------------------------------------------------- #
class TestSearch:
    def test_files_are_found_by_name(self, workspace):
        files, _matches = _search(workspace, "main", "files")
        assert [entry["name"] for entry in files] == ["main.py"]

    def test_content_is_found_with_its_line_number(self, workspace):
        _files, matches = _search(workspace, "print", "content")
        assert matches[0]["line"] == 1 and "print" in matches[0]["text"]

    def test_hidden_and_ignored_directories_are_skipped(self, workspace):
        (workspace / "node_modules" / "pkg.js").write_text("needle\n")
        (workspace / ".git" / "hidden.txt").write_text("needle\n")
        _files, matches = _search(workspace, "needle", "content")
        assert matches == []

    async def test_the_search_route_needs_two_characters(self, server):
        _status, body = await request(server, "GET", "/api/search?q=a")
        assert body["files"] == [] and body["matches"] == []


class TestPersistence:
    """Where a settings change ends up on disk."""

    async def test_a_provider_change_persists_by_default(self, server, isolated_home):
        _status, body = await request(
            server,
            "POST",
            "/api/providers",
            body={"action": "model", "name": "primary", "model": "gpt-4o"},
        )
        saved = Path(body["saved"])
        assert saved == isolated_home / ".config" / "glaze" / "config.yaml"
        assert "gpt-4o" in saved.read_text()

    async def test_persistence_can_be_declined(self, server, isolated_home):
        _status, body = await request(
            server,
            "POST",
            "/api/providers",
            body={"action": "select", "name": "local", "persist": False},
        )
        assert "saved" not in body
        assert not (isolated_home / ".config" / "glaze" / "config.yaml").exists()


class TestWriteSandbox:
    """Creating a project may leave the open project, but not the sandbox."""

    async def test_creating_outside_the_allowed_paths_is_refused(self, server, tmp_path):
        server.app.config.safety.allowed_paths = [tmp_path / "permitted"]
        server.app.rebuild_policy()
        status, body = await request(
            server,
            "POST",
            "/api/projects",
            body={"action": "create", "parent": "/etc", "name": "evil"},
        )
        assert status == 403
        assert "allowed_paths" in body["error"]
        assert not Path("/etc/evil").exists()

    async def test_creating_inside_the_allowed_paths_is_permitted(self, server, tmp_path):
        permitted = tmp_path / "permitted"
        permitted.mkdir()
        server.app.config.safety.allowed_paths = [permitted]
        server.app.rebuild_policy()
        status, _body = await request(
            server,
            "POST",
            "/api/projects",
            body={"action": "create", "parent": str(permitted), "name": "fine", "git": False},
        )
        assert status == 200
        assert (permitted / "fine" / "README.md").exists()


class TestOrigins:
    """The interface has a real origin now, so the agent has to speak CORS.

    It gained one when the shell stopped loading the built page over `file://`
    — which it had to, because a `file://` document cannot fetch ES modules and
    the window was simply black.
    """

    async def test_the_desktop_origin_may_read_the_reply(self, server):
        status, _body = await request(
            server, "GET", "/api/state", headers={"Origin": DESKTOP_ORIGIN}
        )
        assert status == 200

    async def test_the_allowed_origin_is_echoed_not_starred(self, server):
        """These responses carry file contents; `*` would hand them to any page."""
        headers = await request_headers(
            server, "GET", "/api/state", headers={"Origin": DESKTOP_ORIGIN}
        )
        assert headers[b"Access-Control-Allow-Origin"] == DESKTOP_ORIGIN.encode()
        assert headers.get(b"Vary") == b"Origin"

    async def test_a_stray_browser_tab_is_refused(self, server):
        status, body = await request(
            server, "GET", "/api/state", headers={"Origin": "https://evil.example"}
        )
        assert status == 403
        assert "not allowed" in body["error"]

    async def test_a_script_with_no_origin_still_works(self, server):
        """curl and the test suite send no Origin; only browsers do."""
        status, _body = await request(server, "GET", "/api/state")
        assert status == 200

    async def test_a_preflight_is_answered(self, server):
        """Without this every POST from the window fails before it is sent."""
        headers = await request_headers(
            server,
            "OPTIONS",
            "/api/config",
            token=None,
            headers={
                "Origin": DESKTOP_ORIGIN,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "authorization,content-type",
            },
        )
        allowed = headers[b"Access-Control-Allow-Headers"].decode().lower()
        assert b"POST" in headers[b"Access-Control-Allow-Methods"]
        assert "authorization" in allowed and "content-type" in allowed
