"""End-to-end runtime wiring and the CLI surface.

These are the integration tests: they build a real :class:`GlazeApp` (offline
provider, temp data directory) and drive it the way a user would.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from glaze.cli.app import async_main, build_parser
from glaze.cli.render import Console
from glaze.config.schema import AppConfig, ScheduledTaskConfig, SchedulerConfig
from glaze.core.types import TaskStatus
from glaze.runtime.app import GlazeApp
from glaze.runtime.scheduler import ScheduledTask, TaskScheduler, parse_interval
from glaze.safety.approvals import AutoApproveBroker


@pytest.fixture
async def app(config: AppConfig):
    """A fully wired app with the built-in skills loaded."""
    config.skills.autoload_builtin = True
    config.agent.stream_responses = False
    instance = await GlazeApp.create(
        config, approvals=AutoApproveBroker(quiet=True), configure_logs=False
    )
    yield instance
    await instance.stop()


class TestGlazeApp:
    async def test_starts_with_skills_and_tools(self, app: GlazeApp) -> None:
        assert app.agent is not None
        assert len(app.registry) > 50
        assert "filesystem" in app.skills.loaded

    async def test_ask_returns_an_answer(self, app: GlazeApp) -> None:
        answer = await app.ask("what time is it?")
        assert answer.strip()

    async def test_run_reports_the_tools_it_used(self, app: GlazeApp) -> None:
        state = await app.run("what time is it?")
        assert state.status is TaskStatus.SUCCEEDED
        assert "datetime.now" in state.tools_used

    async def test_streaming_produces_text(self, app: GlazeApp) -> None:
        chunks = [chunk async for chunk in app.stream("what time is it?")]
        assert "".join(chunks).strip()

    async def test_health_report_is_complete(self, app: GlazeApp) -> None:
        report = await app.health()
        assert report["tools"] > 50
        assert report["skills"]
        assert report["config"]["assistant"] == "Glaze"
        assert "safety" in report

    async def test_check_llm_probes_the_provider(self, app: GlazeApp) -> None:
        ok, detail = await app.check_llm()
        assert ok
        assert "scripted" in detail

    async def test_container_exposes_the_wiring(self, app: GlazeApp) -> None:
        from glaze.llm.router import LLMRouter
        from glaze.tools.registry import ToolRegistry

        assert app.container.resolve(ToolRegistry) is app.registry
        assert app.container.resolve(LLMRouter) is app.llm

    async def test_permissions_gate_the_visible_tools(self, config: AppConfig) -> None:
        """A tool the user has not permitted must not be advertised to the model."""
        config.skills.autoload_builtin = True
        config.safety.permissions = ["system.info"]
        app = await GlazeApp.create(
            config, approvals=AutoApproveBroker(quiet=True), configure_logs=False
        )
        try:
            visible = {t.name for t in app.registry.visible(granted=config.safety.granted_permissions())}
            assert "read_file" not in visible
            assert "info" in visible
        finally:
            await app.stop()

    async def test_stop_is_idempotent(self, config: AppConfig) -> None:
        app = await GlazeApp.create(config, configure_logs=False)
        await app.stop()
        await app.stop()

    async def test_context_manager(self, config: AppConfig) -> None:
        async with GlazeApp(config, approvals=AutoApproveBroker(quiet=True)) as app:
            assert app.agent is not None


class TestScheduler:
    @pytest.mark.parametrize(
        ("text", "seconds"), [("30m", 1800), ("2h", 7200), ("1d", 86400)]
    )
    def test_interval_parsing(self, text: str, seconds: float) -> None:
        assert parse_interval(text) == seconds

    def test_interval_task_schedules_forward(self) -> None:
        from datetime import UTC, datetime

        task = ScheduledTask(
            config=ScheduledTaskConfig(name="t", prompt="p", every="15m"),
            next_run=datetime.now(UTC),
        )
        before = task.next_run
        task.schedule_next()
        assert (task.next_run - before).total_seconds() == pytest.approx(900, abs=5)

    def test_daily_task_schedules_the_next_occurrence(self) -> None:
        from datetime import UTC, datetime

        task = ScheduledTask(
            config=ScheduledTaskConfig(name="t", prompt="p", at="08:00"),
            next_run=datetime.now(UTC),
        )
        task.schedule_next()
        assert task.next_run > datetime.now(UTC)
        assert task.next_run.hour == 8

    async def test_running_a_task_invokes_the_agent(self, app: GlazeApp) -> None:
        scheduler = TaskScheduler(
            app.agent,
            SchedulerConfig(enabled=True, tasks=[ScheduledTaskConfig(name="brief", prompt="what time is it?")]),
        )
        await scheduler.start()
        try:
            result = await scheduler.run_task("brief")
            assert result.strip()
            assert scheduler.tasks["brief"].runs == 1
        finally:
            await scheduler.stop()

    async def test_a_failing_task_does_not_stop_the_scheduler(self, app: GlazeApp) -> None:
        class Exploding:
            async def run(self, text: str, **kwargs: object) -> None:
                raise RuntimeError("kaboom")

        scheduler = TaskScheduler(
            Exploding(),
            SchedulerConfig(enabled=True, tasks=[ScheduledTaskConfig(name="bad", prompt="x")]),
        )
        await scheduler.start()
        try:
            result = await scheduler.run_task("bad")
            assert "kaboom" in result
            assert scheduler.tasks["bad"].failures == 1
            assert scheduler.tasks["bad"].next_run  # rescheduled regardless
        finally:
            await scheduler.stop()


class TestCliParser:
    def test_defaults_to_chat(self) -> None:
        assert build_parser().parse_args([]).command is None  # resolved to chat at dispatch

    def test_run_collects_a_multi_word_prompt(self) -> None:
        args = build_parser().parse_args(["run", "tidy", "my", "downloads"])
        assert args.command == "run"
        assert " ".join(args.prompt) == "tidy my downloads"

    def test_global_flags_apply_before_the_subcommand(self) -> None:
        args = build_parser().parse_args(["--provider", "openai", "-y", "run", "hello"])
        assert args.provider == "openai"
        assert args.yes is True

    def test_listen_flags(self) -> None:
        args = build_parser().parse_args(["listen", "--once", "--push-to-talk"])
        assert args.once and args.push_to_talk

    def test_memory_actions_are_constrained(self) -> None:
        with pytest.raises(SystemExit):
            build_parser().parse_args(["memory", "obliterate"])


class TestCliCommands:
    async def test_config_validate(self, capsys: pytest.CaptureFixture[str]) -> None:
        code = await async_main(["config", "validate"])
        assert code == 0
        assert "valid" in capsys.readouterr().out

    async def test_config_init_writes_a_file(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        target = tmp_path / "glaze.yaml"
        assert await async_main(["config", "init", "--output", str(target)]) == 0
        assert target.exists()
        assert "wakeword" in target.read_text()

    async def test_config_schema_emits_json(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert await async_main(["config", "schema"]) == 0
        schema = json.loads(capsys.readouterr().out)
        assert "properties" in schema

    async def test_config_show_redacts_secrets(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "glaze.yaml"
        path.write_text(
            "llm:\n  default: x\n  providers:\n    x:\n      type: openai\n"
            "      model: m\n      api_key: sk-supersecretkey1234567\n"
        )
        assert await async_main(["--config", str(path), "config", "show"]) == 0
        assert "sk-supersecretkey1234567" not in capsys.readouterr().out

    async def test_providers_lists_registered_types(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert await async_main(["providers"]) == 0
        output = capsys.readouterr().out
        assert "anthropic" in output and "ollama" in output

    async def test_invalid_config_exits_with_a_message(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        path = tmp_path / "bad.yaml"
        path.write_text("agent:\n  max_iterations: not-a-number\n")
        assert await async_main(["--config", str(path), "config", "validate"]) == 2

    async def test_unknown_provider_override_is_rejected(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GLAZE_PATHS__DATA_DIR", str(tmp_path / "data"))
        assert await async_main(["--provider", "nonexistent", "run", "hi"]) == 2


class TestConsoleRendering:
    def test_table_handles_empty_rows(self, capsys: pytest.CaptureFixture[str]) -> None:
        Console(colour=False).table([], headers=("a", "b"))
        assert "nothing to show" in capsys.readouterr().out

    def test_quiet_console_prints_nothing(self, capsys: pytest.CaptureFixture[str]) -> None:
        console = Console(quiet=True)
        console.print("hidden")
        console.success("also hidden")
        assert capsys.readouterr().out == ""

    def test_key_values_formats_collections(self, capsys: pytest.CaptureFixture[str]) -> None:
        Console(colour=False).key_values({"list": [1, 2], "flag": True, "none": None})
        output = capsys.readouterr().out
        assert "1, 2" in output and "yes" in output
