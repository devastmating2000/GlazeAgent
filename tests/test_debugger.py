"""The DAP client, driven against a scripted adapter.

The fake adapter speaks the real wire protocol and the real event sequence —
including the ``initialized`` event that must arrive before breakpoints are
accepted — so the ordering logic is genuinely exercised without requiring
debugpy, GDB or LLDB to be installed.

Where debugpy *is* installed, one test drives a real program end to end.
"""

from __future__ import annotations

import sys
import textwrap

import pytest

from glaze.core.errors import ToolExecutionError
from glaze.debugger import (
    AdapterSpec,
    Breakpoint,
    DebuggerError,
    DebugSession,
    Frame,
    StopInfo,
    adapter_for,
    describe_adapters,
    missing_hint,
    resolve_location,
)
from glaze.skills.builtin.debug import SKILL
from glaze.skills.context import SkillContext
from glaze.tools.base import ToolContext

HAS_DEBUGPY = any(
    entry["name"] == "debugpy" and entry["installed"] for entry in describe_adapters()
)

FAKE_ADAPTER = textwrap.dedent(
    '''
    import json, sys

    seq = 0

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
        global seq
        seq += 1
        payload["seq"] = seq
        body = json.dumps(payload).encode()
        sys.stdout.buffer.write(f"Content-Length: {len(body)}\\r\\n\\r\\n".encode() + body)
        sys.stdout.buffer.flush()

    def respond(message, body=None, success=True):
        send({"type": "response", "request_seq": message["seq"], "success": success,
              "command": message["command"], "body": body or {},
              **({} if success else {"message": "adapter refused"})})

    def event(name, body=None):
        send({"type": "event", "event": name, "body": body or {}})

    started = False

    while (message := read()) is not None:
        command = message.get("command")
        if command == "initialize":
            respond(message, {"supportsConfigurationDoneRequest": True})
            event("initialized")
        elif command == "setBreakpoints":
            asked = message["arguments"]["breakpoints"]
            respond(message, {"breakpoints": [
                {"verified": True, "line": bp["line"]} for bp in asked]})
        elif command == "configurationDone":
            respond(message)
        elif command == "launch":
            respond(message)
            event("output", {"category": "console", "output": "adapter chatter"})
            event("output", {"category": "stdout", "output": "real output\\n"})
            event("stopped", {"reason": "breakpoint", "threadId": 1,
                              "description": "Paused on breakpoint"})
        elif command == "stackTrace":
            respond(message, {"stackFrames": [
                {"id": 1000, "name": "compute", "line": 2,
                 "source": {"path": "/project/app.py"}},
                {"id": 1001, "name": "main", "line": 9,
                 "source": {"path": "/project/app.py"}}]})
        elif command == "scopes":
            respond(message, {"scopes": [
                {"name": "Locals", "variablesReference": 5, "expensive": False},
                {"name": "Globals", "variablesReference": 6, "expensive": True}]})
        elif command == "variables":
            respond(message, {"variables": [
                {"name": "price", "value": "100", "type": "int"},
                {"name": "special variables", "value": ""}]})
        elif command == "evaluate":
            respond(message, {"result": "42", "type": "int"})
        elif command in {"continue", "next", "stepIn", "stepOut"}:
            respond(message)
            if command == "continue":
                event("terminated", {"exitCode": 0})
            else:
                event("stopped", {"reason": "step", "threadId": 1})
        elif command == "disconnect":
            respond(message)
            break
        else:
            respond(message)
    '''
).strip()


@pytest.fixture
def fake_adapter(tmp_path):
    script = tmp_path / "fake_adapter.py"
    script.write_text(FAKE_ADAPTER)
    return AdapterSpec(
        name="fake",
        command=(sys.executable, str(script)),
        languages=("python",),
        suffixes=(".py",),
        install="n/a",
    )


@pytest.fixture
def program(tmp_path):
    source = tmp_path / "app.py"
    source.write_text(
        "def compute(price, rate):\n"
        "    reduction = price * rate\n"
        "    return price - reduction\n"
        "\n"
        "\n"
        "def main():\n"
        "    print(compute(100, 0.1))\n"
        "\n"
        "\n"
        "main()\n"
    )
    return source


# --------------------------------------------------------------------------- #
# Adapter selection
# --------------------------------------------------------------------------- #
class TestAdapters:
    def test_a_python_file_picks_a_python_adapter_or_none(self, tmp_path):
        spec = adapter_for(tmp_path / "x.py")
        assert spec is None or "python" in spec.languages

    def test_an_unknown_type_has_no_adapter(self, tmp_path):
        assert adapter_for(tmp_path / "notes.txt") is None

    def test_the_hint_names_the_install_command(self):
        assert "pip install debugpy" in missing_hint("x.py")

    def test_the_hint_for_something_undebuggable(self):
        assert "no debug adapter is configured" in missing_hint("notes.txt")

    def test_a_module_adapter_is_not_reported_by_its_interpreter(self):
        """which('python3') exists everywhere; debugpy does not."""
        spec = AdapterSpec(
            name="ghost",
            command=(sys.executable, "-m", "not_a_real_module.adapter"),
            languages=("python",),
            suffixes=(".py",),
            install="pip install ghost",
            module="not_a_real_module",
        )
        assert not spec.available


# --------------------------------------------------------------------------- #
# Location resolution
# --------------------------------------------------------------------------- #
class TestResolveLocation:
    async def test_explicit_line(self, program):
        path, line = await resolve_location(f"{program}:3")
        assert (path, line) == (program, 3)

    async def test_by_function_name_lands_in_the_body(self, program):
        """A breakpoint on the `def` line never fires."""
        _path, line = await resolve_location(f"{program}:compute")
        assert line == 2

    async def test_relative_to_the_workspace(self, program):
        path, line = await resolve_location("app.py:6", workspace=program.parent)
        assert path == program and line == 6

    async def test_an_unknown_function_says_to_use_a_line(self, program):
        with pytest.raises(DebuggerError, match="pass a line number"):
            await resolve_location(f"{program}:not_a_function")

    async def test_a_missing_file(self, tmp_path):
        with pytest.raises(DebuggerError, match="no such file"):
            await resolve_location(f"{tmp_path / 'ghost.py'}:1")

    async def test_a_malformed_location(self, program):
        with pytest.raises(DebuggerError, match="is not a location"):
            await resolve_location(str(program))


# --------------------------------------------------------------------------- #
# Session, against the scripted adapter
# --------------------------------------------------------------------------- #
class TestSession:
    async def test_launch_stops_at_a_breakpoint(self, fake_adapter, program):
        async with DebugSession(fake_adapter, cwd=program.parent) as session:
            stop = await session.launch(
                str(program), breakpoints={str(program): [(2, "")]}, timeout=20
            )
        assert stop is not None
        assert stop.reason == "breakpoint"

    async def test_breakpoints_come_back_verified(self, fake_adapter, program):
        async with DebugSession(fake_adapter, cwd=program.parent) as session:
            await session.launch(str(program), timeout=20)
            result = await session.set_breakpoints(str(program), [(2, ""), (3, "price > 0")])
        assert all(bp.verified for bp in result)
        assert result[1].condition == "price > 0"

    async def test_adapter_chatter_is_not_program_output(self, fake_adapter, program):
        async with DebugSession(fake_adapter, cwd=program.parent) as session:
            await session.launch(str(program), timeout=20)
            output = session.render_output()
        assert "real output" in output
        assert "adapter chatter" not in output

    async def test_stack_frames(self, fake_adapter, program):
        async with DebugSession(fake_adapter, cwd=program.parent) as session:
            await session.launch(str(program), timeout=20)
            frames = await session.stack()
        assert [frame.name for frame in frames] == ["compute", "main"]

    async def test_presentation_entries_are_not_variables(self, fake_adapter, program):
        async with DebugSession(fake_adapter, cwd=program.parent) as session:
            await session.launch(str(program), timeout=20)
            scopes = await session.variables()
        names = [entry["name"] for entry in scopes["Locals"]]
        assert names == ["price"]

    async def test_expensive_scopes_are_skipped(self, fake_adapter, program):
        async with DebugSession(fake_adapter, cwd=program.parent) as session:
            await session.launch(str(program), timeout=20)
            scopes = await session.variables()
        assert "Globals" not in scopes

    async def test_evaluate(self, fake_adapter, program):
        async with DebugSession(fake_adapter, cwd=program.parent) as session:
            await session.launch(str(program), timeout=20)
            value = await session.evaluate("price * 2")
        assert value.startswith("42")

    async def test_stepping_stops_again(self, fake_adapter, program):
        async with DebugSession(fake_adapter, cwd=program.parent) as session:
            await session.launch(str(program), timeout=20)
            stop = await session.resume("over", timeout=20)
        assert stop is not None and stop.reason == "step"

    async def test_continue_to_termination(self, fake_adapter, program):
        async with DebugSession(fake_adapter, cwd=program.parent) as session:
            await session.launch(str(program), timeout=20)
            stop = await session.resume("continue", timeout=20)
            assert stop is None
            assert session.terminated
            assert session.exit_code == 0

    async def test_reading_the_stack_while_running_is_an_error(self, fake_adapter, program):
        async with DebugSession(fake_adapter, cwd=program.parent) as session:
            await session.launch(str(program), timeout=20)
            await session.resume("continue", timeout=20)
            with pytest.raises(DebuggerError, match="not stopped"):
                await session.stack()

    async def test_a_missing_adapter_says_how_to_install_it(self, program):
        spec = AdapterSpec(
            name="ghost",
            command=("definitely-not-a-real-adapter",),
            languages=("python",),
            suffixes=(".py",),
            install="apt install ghost",
        )
        with pytest.raises(DebuggerError, match="apt install ghost"):
            await DebugSession(spec).start()


# --------------------------------------------------------------------------- #
# Dataclasses
# --------------------------------------------------------------------------- #
class TestRendering:
    def test_an_unverified_breakpoint_is_called_out(self):
        rendered = Breakpoint(path="/a/b.py", line=7, verified=False).render()
        assert "UNVERIFIED" in rendered

    def test_a_moved_breakpoint_reports_where_it_went(self):
        rendered = Breakpoint(path="/a/b.py", line=7, verified=True, actual_line=9).render()
        assert "moved it to line 9" in rendered

    def test_a_conditional_breakpoint_shows_its_condition(self):
        rendered = Breakpoint(path="/a/b.py", line=7, condition="n > 3").render()
        assert "when n > 3" in rendered

    def test_frame_rendering(self):
        assert "app.py:12" in Frame(id=1, name="run", path="/x/app.py", line=12).render()

    def test_stop_info_prefers_the_description(self):
        assert StopInfo(reason="breakpoint", description="Paused here").render() == "Paused here"

    def test_stop_info_falls_back_to_the_reason(self):
        assert StopInfo(reason="step").render() == "step"


# --------------------------------------------------------------------------- #
# The skill
# --------------------------------------------------------------------------- #
async def tools():
    await SKILL.setup(SkillContext())
    return {tool.name: tool for tool in SKILL.build_tools()}


class TestDebugSkill:
    async def test_status_without_a_session(self):
        registry = await tools()
        result = await registry["status"].execute(registry["status"].args_model(), ToolContext())
        assert not result["running"]
        await SKILL.teardown()

    async def test_inspection_without_a_session_says_to_start_one(self):
        registry = await tools()
        with pytest.raises(ToolExecutionError, match=r"debug\.start"):
            await registry["stack"].execute(registry["stack"].Args(), ToolContext())
        await SKILL.teardown()

    async def test_a_breakpoint_set_before_a_session_is_remembered(self, program):
        registry = await tools()
        result = await registry["breakpoint"].execute(
            registry["breakpoint"].Args(location="app.py:compute"),
            ToolContext(workspace=program.parent),
        )
        assert result["pending"]
        assert "debug.start" in result["summary"]
        await SKILL.teardown()

    async def test_a_breakpoint_needs_a_location(self):
        registry = await tools()
        with pytest.raises(ToolExecutionError, match="pass a location"):
            await registry["breakpoint"].execute(
                registry["breakpoint"].Args(action="set"), ToolContext()
            )
        await SKILL.teardown()

    async def test_starting_a_missing_program(self, tmp_path):
        registry = await tools()
        with pytest.raises(ToolExecutionError, match="no such program"):
            await registry["start"].execute(
                registry["start"].Args(program="ghost.py"), ToolContext(workspace=tmp_path)
            )
        await SKILL.teardown()

    async def test_starting_something_undebuggable(self, tmp_path):
        (tmp_path / "notes.txt").write_text("hello")
        registry = await tools()
        with pytest.raises(ToolExecutionError, match="no debug adapter"):
            await registry["start"].execute(
                registry["start"].Args(program="notes.txt"), ToolContext(workspace=tmp_path)
            )
        await SKILL.teardown()

    async def test_stopping_when_nothing_runs(self):
        registry = await tools()
        assert "No debug session" in await registry["stop"].execute(
            registry["stop"].args_model(), ToolContext()
        )
        await SKILL.teardown()

    async def test_adapters_lists_options(self):
        registry = await tools()
        result = await registry["adapters"].execute(
            registry["adapters"].args_model(), ToolContext()
        )
        assert "lldb-dap" in result["summary"]
        await SKILL.teardown()

    @pytest.mark.skipif(not HAS_DEBUGPY, reason="needs debugpy installed")
    async def test_end_to_end_against_a_real_debugger(self, program):
        """Break by function name, read a real local, run to completion."""
        registry = await tools()
        ctx = ToolContext(workspace=program.parent)
        try:
            started = await registry["start"].execute(
                registry["start"].Args(
                    program="app.py", breakpoints=["app.py:compute"], timeout_s=60
                ),
                ctx,
            )
            assert started["stopped"]

            variables = await registry["variables"].execute(
                registry["variables"].Args(), ctx
            )
            locals_ = {entry["name"]: entry["value"] for entry in variables["scopes"]["Locals"]}
            assert locals_["price"] == "100"

            evaluated = await registry["evaluate"].execute(
                registry["evaluate"].Args(expression="price * rate"), ctx
            )
            assert evaluated["value"].startswith("10")

            finished = await registry["resume"].execute(
                registry["resume"].Args(action="continue"), ctx
            )
            assert finished["terminated"]
            assert "90.0" in finished["output"]
        finally:
            await SKILL.teardown()


class TestDebugContract:
    async def test_every_tool_is_serial(self):
        for name, tool in (await tools()).items():
            if name in {"status", "adapters"}:
                continue
            assert not tool.parallel_safe, name
        await SKILL.teardown()

    async def test_running_a_program_is_high_risk(self):
        registry = await tools()
        assert registry["start"].risk.name == "HIGH"
        await SKILL.teardown()

    async def test_schemas_are_model_ready(self):
        for tool in (await tools()).values():
            schema = tool.schema()
            assert schema.parameters["type"] == "object"
            assert "$defs" not in schema.parameters
            assert len(tool.description) > 20
        await SKILL.teardown()
