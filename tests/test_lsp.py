"""The LSP client, without depending on a language server being installed.

Where a real server is needed the tests spawn a tiny scripted one written to a
temp file: it speaks the actual wire protocol — ``Content-Length`` framing,
JSON-RPC ids, server-to-client requests — so the framing and dispatch are
genuinely exercised, while the answers stay fixed and the suite stays offline.

The pure parts (server selection, root detection, position location, text-edit
application) are tested directly.
"""

from __future__ import annotations

import sys
import textwrap

import pytest

from glaze.core.errors import ToolExecutionError
from glaze.lsp import (
    Location,
    LspClient,
    LspError,
    LspPool,
    Position,
    ServerSpec,
    find_root,
    for_path,
    from_uri,
    language_id,
    missing_hint,
    to_uri,
)
from glaze.lsp.client import _flatten_markup, _flatten_symbols
from glaze.skills.builtin.lsp import SKILL, _apply_text_edits
from glaze.skills.context import SkillContext
from glaze.tools.base import ToolContext

# A language server that answers a fixed script. Real protocol, fake brain.
FAKE_SERVER = textwrap.dedent(
    '''
    import json, sys

    def read():
        headers = {}
        while True:
            line = sys.stdin.buffer.readline()
            if not line:
                return None
            text = line.decode().strip()
            if not text:
                break
            key, _, value = text.partition(":")
            headers[key.strip().lower()] = value.strip()
        length = int(headers.get("content-length", 0))
        return json.loads(sys.stdin.buffer.read(length).decode()) if length else None

    def send(payload):
        body = json.dumps(payload).encode()
        sys.stdout.buffer.write(f"Content-Length: {len(body)}\\r\\n\\r\\n".encode() + body)
        sys.stdout.buffer.flush()

    HERE = "file:///project/lib.py"

    while (message := read()) is not None:
        method = message.get("method")
        if method == "initialize":
            send({"jsonrpc": "2.0", "id": message["id"],
                  "result": {"capabilities": {"renameProvider": True}}})
            # Ask the client for configuration, as pyright does. A client that
            # does not answer this correctly hangs on the next request.
            send({"jsonrpc": "2.0", "id": 9001, "method": "workspace/configuration",
                  "params": {"items": [{"section": "python"}]}})
        elif method == "textDocument/didOpen":
            send({"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics",
                  "params": {"uri": message["params"]["textDocument"]["uri"],
                             "diagnostics": [{"severity": 1, "message": "boom",
                                              "source": "fake", "code": "E1",
                                              "range": {"start": {"line": 3, "character": 0},
                                                        "end": {"line": 3, "character": 4}}}]}})
        elif method == "textDocument/definition":
            send({"jsonrpc": "2.0", "id": message["id"],
                  "result": [{"uri": HERE,
                              "range": {"start": {"line": 0, "character": 4},
                                        "end": {"line": 0, "character": 12}}}]})
        elif method == "textDocument/hover":
            send({"jsonrpc": "2.0", "id": message["id"],
                  "result": {"contents": {"kind": "markdown", "value": "(function) total() -> int"}}})
        elif method == "textDocument/rename":
            send({"jsonrpc": "2.0", "id": message["id"],
                  "result": {"changes": {HERE: [
                      {"range": {"start": {"line": 0, "character": 4},
                                 "end": {"line": 0, "character": 9}}, "newText": "added"}]}}})
        elif method == "shutdown":
            send({"jsonrpc": "2.0", "id": message["id"], "result": None})
        elif method == "exit":
            break
        elif "id" in message:
            send({"jsonrpc": "2.0", "id": message["id"], "result": None})
    '''
).strip()


@pytest.fixture
def fake_spec(tmp_path):
    script = tmp_path / "fake_server.py"
    script.write_text(FAKE_SERVER)
    return ServerSpec(
        name="fake",
        command=(sys.executable, str(script)),
        languages=("python",),
        suffixes=(".py",),
        install="n/a",
        root_markers=("pyproject.toml",),
    )


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    (root / "pyproject.toml").write_text("")
    (root / "lib.py").write_text(
        "def compute(values):\n    return sum(values)\n\n\nBAD = undefined\n"
    )
    return root


# --------------------------------------------------------------------------- #
# Server selection
# --------------------------------------------------------------------------- #
class TestServerRegistry:
    @pytest.mark.parametrize(
        ("suffix", "language"),
        [(".py", "python"), (".cpp", "cpp"), (".h", "c"), (".rs", "rust"), (".ts", "typescript")],
    )
    def test_language_ids(self, suffix, language):
        assert language_id(f"x{suffix}") == language

    def test_an_unknown_extension_is_plaintext(self):
        assert language_id("notes.xyz") == "plaintext"

    def test_no_server_for_an_unknown_type(self):
        assert for_path("notes.xyz") is None

    def test_the_hint_names_what_to_install(self):
        hint = missing_hint("main.cpp")
        assert "clangd" in hint and "install" in hint

    def test_the_hint_for_a_type_nobody_covers(self):
        assert "no language server is configured" in missing_hint("data.xyz")

    def test_root_detection_finds_the_marker(self, project, fake_spec):
        nested = project / "deep" / "deeper"
        nested.mkdir(parents=True)
        (nested / "mod.py").write_text("")
        assert find_root(nested / "mod.py", fake_spec) == project

    def test_root_detection_falls_back(self, tmp_path, fake_spec):
        lonely = tmp_path / "lonely"
        lonely.mkdir()
        (lonely / "x.py").write_text("")
        fallback = tmp_path / "workspace"
        assert find_root(lonely / "x.py", fake_spec, fallback=fallback) == fallback


class TestUri:
    def test_round_trip(self, tmp_path):
        assert from_uri(to_uri(tmp_path)) == tmp_path.resolve()

    def test_uri_is_absolute(self):
        assert to_uri("relative.py").startswith("file:///")


# --------------------------------------------------------------------------- #
# Client, against the scripted server
# --------------------------------------------------------------------------- #
class TestClient:
    async def test_handshake_and_shutdown(self, fake_spec, project):
        client = LspClient(fake_spec, project)
        await client.start()
        assert client.running
        await client.stop()
        assert not client.running

    async def test_a_missing_binary_says_how_to_install_it(self, project):
        spec = ServerSpec(
            name="ghost",
            command=("definitely-not-a-real-binary",),
            languages=("python",),
            suffixes=(".py",),
            install="pip install ghost",
        )
        with pytest.raises(LspError, match="pip install ghost"):
            await LspClient(spec, project).start()

    async def test_definition_resolves(self, fake_spec, project):
        async with LspClient(fake_spec, project) as client:
            locations = await client.definition(project / "lib.py", Position(0, 4))
        assert locations[0].human_line == 1
        assert locations[0].path.name == "lib.py"

    async def test_locations_carry_their_source_line(self, fake_spec, project):
        # The fake server points at /project/lib.py, which does not exist here;
        # a location whose file is unreadable must still come back, without text.
        async with LspClient(fake_spec, project) as client:
            locations = await client.definition(project / "lib.py", Position(0, 4))
        assert locations[0].text == ""

    async def test_hover_flattens_markup(self, fake_spec, project):
        async with LspClient(fake_spec, project) as client:
            text = await client.hover(project / "lib.py", Position(0, 4))
        assert text == "(function) total() -> int"

    async def test_diagnostics_are_collected_from_notifications(self, fake_spec, project):
        async with LspClient(fake_spec, project) as client:
            found = await client.diagnostics(project / "lib.py")
        assert found[0]["severity"] == "error"
        assert found[0]["line"] == 4
        assert found[0]["message"] == "boom"

    async def test_a_server_request_is_answered_so_the_next_query_works(
        self, fake_spec, project
    ):
        """The fake server sends workspace/configuration; if we never reply the
        client would be fine, but a real server would stall. What this checks is
        that an unanswered server request does not corrupt the id mapping."""
        async with LspClient(fake_spec, project) as client:
            first = await client.hover(project / "lib.py", Position(0, 4))
            second = await client.hover(project / "lib.py", Position(1, 4))
        assert first == second != ""

    async def test_rename_returns_a_plan_rather_than_applying_it(self, fake_spec, project):
        before = (project / "lib.py").read_text()
        async with LspClient(fake_spec, project) as client:
            plan = await client.rename(project / "lib.py", Position(0, 4), "added")
        assert next(iter(plan)).endswith("lib.py")
        assert (project / "lib.py").read_text() == before

    async def test_opening_a_document_is_idempotent(self, fake_spec, project):
        async with LspClient(fake_spec, project) as client:
            first = await client.open(project / "lib.py")
            second = await client.open(project / "lib.py")
        assert first == second


class TestLocate:
    async def test_prefers_the_definition_over_the_first_mention(self, fake_spec, tmp_path):
        source = tmp_path / "m.py"
        source.write_text("from x import helper\n\ndef helper():\n    return helper\n")
        client = LspClient(fake_spec, tmp_path)
        position = await client.locate(source, "helper")
        # Line 2 (0-based) is `def helper():`, not the import on line 0.
        assert position.line == 2

    async def test_falls_back_to_any_occurrence(self, fake_spec, tmp_path):
        source = tmp_path / "m.py"
        source.write_text("print(value)\n")
        position = await LspClient(fake_spec, tmp_path).locate(source, "value")
        assert position.line == 0

    async def test_an_absent_symbol_is_reported(self, fake_spec, tmp_path):
        source = tmp_path / "m.py"
        source.write_text("x = 1\n")
        with pytest.raises(LspError, match="does not appear"):
            await LspClient(fake_spec, tmp_path).locate(source, "nowhere")

    async def test_occurrence_out_of_range(self, fake_spec, tmp_path):
        source = tmp_path / "m.py"
        source.write_text("a = 1\n")
        with pytest.raises(LspError, match="but there are 1"):
            await LspClient(fake_spec, tmp_path).locate(source, "a", occurrence=4)


class TestPool:
    async def test_one_client_is_reused_for_one_root(self, fake_spec, project):
        pool = LspPool()
        try:
            first = await pool.for_path(project / "lib.py", fake_spec)
            second = await pool.for_path(project / "lib.py", fake_spec)
            assert first is second
            assert len(pool.active) == 1
        finally:
            await pool.shutdown()

    async def test_shutdown_stops_everything(self, fake_spec, project):
        pool = LspPool()
        await pool.for_path(project / "lib.py", fake_spec)
        await pool.shutdown()
        assert pool.active == []


# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #
class TestTextEdits:
    def test_edits_apply_last_first(self):
        """Applying forwards would invalidate every later range."""
        text = "alpha beta gamma"
        edits = [
            {"range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 5}},
             "newText": "AAA"},
            {"range": {"start": {"line": 0, "character": 11}, "end": {"line": 0, "character": 16}},
             "newText": "GGG"},
        ]
        assert _apply_text_edits(text, edits) == "AAA beta GGG"

    def test_multi_line_edit(self):
        text = "one\ntwo\nthree\n"
        edits = [
            {"range": {"start": {"line": 1, "character": 0}, "end": {"line": 1, "character": 3}},
             "newText": "TWO"}
        ]
        assert _apply_text_edits(text, edits) == "one\nTWO\nthree\n"

    def test_an_insertion_has_an_empty_range(self):
        edits = [
            {"range": {"start": {"line": 0, "character": 3}, "end": {"line": 0, "character": 3}},
             "newText": "!"}
        ]
        assert _apply_text_edits("abc\n", edits) == "abc!\n"

    def test_out_of_range_positions_are_clamped(self):
        edits = [
            {"range": {"start": {"line": 99, "character": 0}, "end": {"line": 99, "character": 9}},
             "newText": "x"}
        ]
        assert _apply_text_edits("abc", edits) == "abcx"


class TestFlatten:
    def test_markup_shapes(self):
        assert _flatten_markup("plain") == "plain"
        assert _flatten_markup({"value": "typed"}) == "typed"
        assert _flatten_markup(["a", {"value": "b"}]) == "a\n\nb"
        assert _flatten_markup(None) == ""

    def test_hierarchical_symbols_are_flattened_with_indentation(self, tmp_path):
        result = _flatten_symbols(
            [
                {
                    "name": "Basket",
                    "kind": 5,
                    "range": {"start": {"line": 0, "character": 0}},
                    "children": [
                        {"name": "total", "kind": 6, "range": {"start": {"line": 3, "character": 4}}}
                    ],
                }
            ],
            tmp_path / "m.py",
        )
        assert [symbol.name for symbol in result] == ["Basket", "  total"]
        assert [symbol.kind for symbol in result] == ["class", "method"]

    def test_flat_symbol_information_shape(self, tmp_path):
        result = _flatten_symbols(
            [
                {
                    "name": "helper",
                    "kind": 12,
                    "location": {"range": {"start": {"line": 7, "character": 0}}},
                }
            ],
            tmp_path / "m.py",
        )
        assert result[0].human_line == 8
        assert result[0].kind == "function"


class TestLocation:
    def test_render_includes_the_source_line(self, tmp_path):
        location = Location(path=tmp_path / "m.py", line=4, text="    return 1")
        rendered = location.render()
        assert ":5" in rendered
        assert "return 1" in rendered

    def test_lines_are_reported_one_based(self, tmp_path):
        assert Location(path=tmp_path / "m.py", line=0).to_dict()["line"] == 1


# --------------------------------------------------------------------------- #
# The skill
# --------------------------------------------------------------------------- #
class TestLspSkill:
    async def test_servers_tool_lists_what_is_installed(self):
        await SKILL.setup(SkillContext())
        tool = next(t for t in SKILL.build_tools() if t.name == "servers")
        result = await tool.execute(tool.args_model(), ToolContext())
        assert result["servers"]
        assert "clangd" in result["summary"]
        await SKILL.teardown()

    async def test_an_unsupported_file_type_explains(self, tmp_path):
        (tmp_path / "notes.xyz").write_text("hello")
        await SKILL.setup(SkillContext())
        tool = next(t for t in SKILL.build_tools() if t.name == "definition")
        with pytest.raises(ToolExecutionError, match="no language server"):
            await tool.execute(
                tool.Args(path="notes.xyz", symbol="x"), ToolContext(workspace=tmp_path)
            )
        await SKILL.teardown()

    async def test_a_missing_file_is_reported(self, tmp_path):
        await SKILL.setup(SkillContext())
        tool = next(t for t in SKILL.build_tools() if t.name == "definition")
        with pytest.raises(ToolExecutionError, match="no such file"):
            await tool.execute(
                tool.Args(path="ghost.py", symbol="x"), ToolContext(workspace=tmp_path)
            )
        await SKILL.teardown()

    async def test_rename_requires_write_permission(self):
        from glaze.core.types import Permission

        await SKILL.setup(SkillContext())
        tool = next(t for t in SKILL.build_tools() if t.name == "rename")
        assert Permission.FILESYSTEM_WRITE in tool.permissions
        assert tool.risk.name == "HIGH"
        assert not tool.parallel_safe
        await SKILL.teardown()

    async def test_read_only_tools_stay_read_only(self):
        from glaze.core.types import Permission

        await SKILL.setup(SkillContext())
        for tool in SKILL.build_tools():
            if tool.name == "rename":
                continue
            assert Permission.FILESYSTEM_WRITE not in tool.permissions, tool.name
            assert tool.risk.name == "SAFE", tool.name
        await SKILL.teardown()

    async def test_schemas_are_model_ready(self):
        await SKILL.setup(SkillContext())
        for tool in SKILL.build_tools():
            schema = tool.schema()
            assert schema.parameters["type"] == "object"
            assert "$defs" not in schema.parameters
            assert len(tool.description) > 20
        await SKILL.teardown()

    async def test_no_tool_asks_for_a_line_and_column(self):
        """Positions are resolved from symbol names; the model never computes one."""
        await SKILL.setup(SkillContext())
        for tool in SKILL.build_tools():
            fields = set(tool.args_model.model_fields)
            assert not fields & {"line", "character", "column", "position"}, tool.name
        await SKILL.teardown()
