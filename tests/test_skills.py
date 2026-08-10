"""Skill loading, hot reload and the behaviour of the built-in skills."""

from __future__ import annotations

from pathlib import Path

import pytest
from conftest import EchoTool

from glaze.config.schema import AppConfig, SkillsConfig
from glaze.core.errors import ToolExecutionError
from glaze.core.http import FakeHttpClient
from glaze.skills.base import SimpleSkill, Skill, SkillManifest
from glaze.skills.context import SkillContext
from glaze.skills.loader import SkillLoader
from glaze.tools.base import ToolContext
from glaze.tools.registry import ToolRegistry

EXTERNAL_SKILL = '''
"""A third-party skill loaded from disk."""
from glaze.core.types import RiskLevel
from glaze.skills.base import Skill, SkillManifest
from glaze.tools.base import Tool, ToolArgs, ToolContext


class GreetTool(Tool):
    name = "greet"
    description = "Say hello to someone."
    risk = RiskLevel.SAFE

    class Args(ToolArgs):
        who: str = "world"

    args_model = Args

    async def execute(self, args, ctx):
        return f"{GREETING}, {args.who}!"


GREETING = "Hello"


class DemoSkill(Skill):
    @property
    def manifest(self):
        return SkillManifest(name="demo", description="A demo skill.", version="1.0.0")

    def build_tools(self):
        return [GreetTool()]


SKILL = DemoSkill()
'''


@pytest.fixture
def skill_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "skills"
    directory.mkdir()
    (directory / "demo").mkdir()
    (directory / "demo" / "skill.py").write_text(EXTERNAL_SKILL)
    return directory


class TestSkillLoading:
    async def test_loads_builtin_skills(self, config: AppConfig) -> None:
        registry = ToolRegistry()
        loader = SkillLoader(
            registry,
            SkillsConfig(autoload_builtin=True),
            context_factory=lambda name, settings: SkillContext(settings=settings, config=config),
        )
        loaded = await loader.load_all()
        names = {entry.name for entry in loaded}
        for expected in ("filesystem", "datetime", "memory", "system", "weather"):
            assert expected in names
        assert len(registry) > 50

    async def test_no_builtin_skill_fails_to_load(self, config: AppConfig) -> None:
        """A broken built-in would silently remove capability."""
        registry = ToolRegistry()
        loader = SkillLoader(
            registry,
            SkillsConfig(autoload_builtin=True),
            context_factory=lambda name, settings: SkillContext(settings=settings, config=config),
        )
        await loader.load_all()
        assert [f.to_dict() for f in loader.failures] == []

    async def test_tools_are_namespaced_by_skill(self, config: AppConfig) -> None:
        registry = ToolRegistry()
        loader = SkillLoader(
            registry,
            SkillsConfig(autoload_builtin=True),
            context_factory=lambda name, settings: SkillContext(settings=settings, config=config),
        )
        await loader.load_all()
        assert registry.try_get("filesystem.read_file") is not None
        assert registry.try_get("datetime.now") is not None

    async def test_loads_an_external_skill_from_disk(self, skill_dir: Path) -> None:
        registry = ToolRegistry()
        loader = SkillLoader(registry, SkillsConfig(autoload_builtin=False, paths=[skill_dir]))
        loaded = await loader.load_all()
        assert [entry.name for entry in loaded] == ["demo"]
        result = await registry.get("demo.greet")({"who": "Glaze"}, ToolContext())
        assert result == "Hello, Glaze!"

    async def test_enabled_and_disabled_patterns(self, config: AppConfig) -> None:
        registry = ToolRegistry()
        loader = SkillLoader(
            registry,
            SkillsConfig(autoload_builtin=True, enabled=["file*", "datetime"], disabled=["files*"]),
            context_factory=lambda name, settings: SkillContext(settings=settings, config=config),
        )
        loaded = await loader.load_all()
        assert {entry.name for entry in loaded} == {"datetime"}

    async def test_per_skill_settings_reach_the_context(self, tmp_path: Path) -> None:
        seen: dict[str, object] = {}

        class Configured(Skill):
            @property
            def manifest(self) -> SkillManifest:
                return SkillManifest(name="configured", description="d")

            def build_tools(self):
                return []

            async def setup(self, ctx: SkillContext) -> None:
                await super().setup(ctx)
                seen.update(ctx.settings)

        registry = ToolRegistry()
        loader = SkillLoader(
            registry,
            SkillsConfig(autoload_builtin=False, settings={"configured": {"units": "imperial"}}),
        )
        await loader._load_one(Configured(), "test", "test")  # noqa: SLF001
        assert seen == {"units": "imperial"}

    async def test_broken_skill_is_reported_not_fatal(self, tmp_path: Path) -> None:
        directory = tmp_path / "skills"
        directory.mkdir()
        (directory / "broken.py").write_text("import nonexistent_module_xyz\n")
        (directory / "good").mkdir()
        (directory / "good" / "skill.py").write_text(EXTERNAL_SKILL)

        registry = ToolRegistry()
        loader = SkillLoader(registry, SkillsConfig(autoload_builtin=False, paths=[directory]))
        loaded = await loader.load_all()
        assert [entry.name for entry in loaded] == ["demo"]
        assert any("nonexistent_module_xyz" in f.error for f in loader.failures)

    async def test_unload_removes_all_of_a_skills_tools(self, skill_dir: Path) -> None:
        registry = ToolRegistry()
        loader = SkillLoader(registry, SkillsConfig(autoload_builtin=False, paths=[skill_dir]))
        await loader.load_all()
        assert len(registry) == 1
        assert await loader.unload("demo") is True
        assert len(registry) == 0

    async def test_reload_picks_up_source_changes(self, skill_dir: Path) -> None:
        registry = ToolRegistry()
        loader = SkillLoader(registry, SkillsConfig(autoload_builtin=False, paths=[skill_dir]))
        await loader.load_all()
        assert await registry.get("demo.greet")({}, ToolContext()) == "Hello, world!"

        source = skill_dir / "demo" / "skill.py"
        source.write_text(EXTERNAL_SKILL.replace('GREETING = "Hello"', 'GREETING = "Olá"'))
        reloaded = await loader.reload("demo")

        assert reloaded is not None
        assert await registry.get("demo.greet")({}, ToolContext()) == "Olá, world!"

    async def test_simple_skill_needs_no_subclass(self) -> None:
        skill = SimpleSkill(
            SkillManifest(name="tiny", description="d"), [EchoTool()]
        )
        await skill.setup(SkillContext())
        assert [t.name for t in skill.tools] == ["echo"]
        assert skill.tools[0].skill == "tiny"

    async def test_health_report_covers_loaded_and_failed(self, config: AppConfig) -> None:
        registry = ToolRegistry()
        loader = SkillLoader(
            registry,
            SkillsConfig(autoload_builtin=True),
            context_factory=lambda name, settings: SkillContext(settings=settings, config=config),
        )
        await loader.load_all()
        report = await loader.health_report()
        assert all({"skill", "ok", "detail", "tools"} <= set(row) for row in report)


# --------------------------------------------------------------------------- #
# Built-in skill behaviour
# --------------------------------------------------------------------------- #
class TestDatetimeSkill:
    async def test_now_returns_a_usable_structure(self, tool_context: ToolContext) -> None:
        from glaze.skills.builtin.datetime import NowTool

        result = await NowTool().execute(NowTool.Args(), tool_context)
        assert {"iso", "date", "time", "day_of_week", "summary"} <= set(result)

    @pytest.mark.parametrize(
        ("text", "seconds"),
        [("5m", 300), ("90s", 90), ("1h30m", 5400), ("2 hours", 7200), ("500ms", 0.5)],
    )
    def test_duration_parsing(self, text: str, seconds: float) -> None:
        from glaze.skills.builtin.datetime import parse_duration

        assert parse_duration(text) == pytest.approx(seconds)

    def test_unparsable_duration_raises(self) -> None:
        from glaze.skills.builtin.datetime import parse_duration

        with pytest.raises(ValueError, match="could not understand"):
            parse_duration("whenever")

    async def test_timezone_conversion(self, tool_context: ToolContext) -> None:
        from glaze.skills.builtin.datetime import ConvertTimezoneTool

        tool = ConvertTimezoneTool()
        result = await tool.execute(
            tool.Args(moment="2026-06-01T12:00:00+00:00", to_timezone="Europe/Lisbon"),
            tool_context,
        )
        assert result["converted"].startswith("2026-06-01T13:00")


class TestFilesystemSkill:
    async def test_write_then_read(self, tool_context: ToolContext, workspace: Path) -> None:
        from glaze.skills.builtin.filesystem import ReadFileTool, WriteFileTool

        write = WriteFileTool()
        await write.execute(
            write.Args(path=str(workspace / "note.txt"), content="hello world"), tool_context
        )
        read = ReadFileTool()
        result = await read.execute(read.Args(path=str(workspace / "note.txt")), tool_context)
        assert result["content"] == "hello world"
        assert result["total_lines"] == 1

    async def test_read_missing_file_is_actionable(self, tool_context: ToolContext) -> None:
        from glaze.skills.builtin.filesystem import ReadFileTool

        tool = ReadFileTool()
        with pytest.raises(ToolExecutionError, match="does not exist"):
            await tool.execute(tool.Args(path="/nope/absent.txt"), tool_context)

    async def test_line_range_reading(self, tool_context: ToolContext, workspace: Path) -> None:
        target = workspace / "many.txt"
        target.write_text("\n".join(f"line {i}" for i in range(100)))
        from glaze.skills.builtin.filesystem import ReadFileTool

        tool = ReadFileTool()
        result = await tool.execute(
            tool.Args(path=str(target), start_line=10, max_lines=5), tool_context
        )
        assert result["lines_returned"] == 5
        assert result["content"].startswith("line 9")
        assert result["truncated"] is True

    async def test_search_by_content(self, tool_context: ToolContext, workspace: Path) -> None:
        (workspace / "a.txt").write_text("nothing here")
        (workspace / "b.txt").write_text("the SECRET is here")
        from glaze.skills.builtin.filesystem import SearchFilesTool

        tool = SearchFilesTool()
        result = await tool.execute(
            tool.Args(directory=str(workspace), contains="secret"), tool_context
        )
        assert result["count"] == 1
        assert result["results"][0]["name"] == "b.txt"

    async def test_organise_dry_run_moves_nothing(
        self, tool_context: ToolContext, workspace: Path
    ) -> None:
        (workspace / "photo.jpg").write_text("x")
        (workspace / "doc.pdf").write_text("y")
        from glaze.skills.builtin.filesystem import OrganiseTool

        tool = OrganiseTool()
        result = await tool.execute(
            tool.Args(directory=str(workspace), dry_run=True), tool_context
        )
        assert result["count"] == 2
        assert (workspace / "photo.jpg").exists()  # untouched
        assert not (workspace / "images").exists()

    async def test_archive_rejects_path_traversal(
        self, tool_context: ToolContext, workspace: Path
    ) -> None:
        """Zip-slip: an archive must not write outside its destination."""
        import zipfile

        archive = workspace / "evil.zip"
        with zipfile.ZipFile(archive, "w") as handle:
            handle.writestr("../../escaped.txt", "pwned")
        from glaze.skills.builtin.filesystem import ExtractTool

        tool = ExtractTool()
        with pytest.raises(ToolExecutionError, match="unsafe path"):
            await tool.execute(
                tool.Args(archive=str(archive), destination=str(workspace / "out")), tool_context
            )


class TestShellSkill:
    async def test_runs_a_simple_command(self, tool_context: ToolContext) -> None:
        from glaze.skills.builtin.shell import RunCommandTool

        tool = RunCommandTool()
        result = await tool.execute(tool.Args(command="echo hello"), tool_context)
        assert result["exit_code"] == 0
        assert "hello" in result["stdout"]

    async def test_reports_nonzero_exit(self, tool_context: ToolContext) -> None:
        from glaze.skills.builtin.shell import RunCommandTool

        tool = RunCommandTool()
        result = await tool.execute(
            tool.Args(command="sh -c 'exit 3'", use_shell=True), tool_context
        )
        assert result["exit_code"] == 3
        assert result["ok"] is False

    async def test_missing_binary_is_actionable(self, tool_context: ToolContext) -> None:
        from glaze.skills.builtin.shell import RunCommandTool

        tool = RunCommandTool()
        with pytest.raises(ToolExecutionError, match="command not found"):
            await tool.execute(tool.Args(command="definitely_not_a_real_binary_xyz"), tool_context)

    async def test_timeout_kills_the_process(self, tool_context: ToolContext) -> None:
        from glaze.skills.builtin.shell import RunCommandTool

        tool = RunCommandTool()
        with pytest.raises(ToolExecutionError, match="timed out"):
            await tool.execute(tool.Args(command="sleep 5", timeout=0.2), tool_context)

    async def test_classify_explains_the_risk(self, tool_context: ToolContext) -> None:
        from glaze.skills.builtin.shell import ClassifyCommandTool

        tool = ClassifyCommandTool()
        result = await tool.execute(tool.Args(command="rm -rf /"), tool_context)
        assert result["risk"] == "critical"


class TestWeatherSkill:
    async def test_forecast_uses_the_configured_location(
        self, config: AppConfig, http: FakeHttpClient
    ) -> None:
        from glaze.skills.builtin.weather import WeatherSkill

        http.route(
            "GET geocoding-api",
            {"results": [{"name": "Porto", "country": "Portugal", "latitude": 41.1, "longitude": -8.6, "timezone": "Europe/Lisbon"}]},
        )
        http.route(
            "GET api.open-meteo.com",
            {
                "current": {
                    "temperature_2m": 19.5,
                    "apparent_temperature": 19.0,
                    "weather_code": 3,
                    "relative_humidity_2m": 70,
                    "wind_speed_10m": 12,
                    "is_day": 1,
                },
                "daily": {
                    "temperature_2m_max": [22.0],
                    "temperature_2m_min": [14.0],
                    "precipitation_probability_max": [30],
                },
            },
        )
        skill = WeatherSkill()
        await skill.setup(
            SkillContext(settings={"default_location": "Porto"}, config=config, http=http)
        )
        current = next(t for t in skill.tools if t.name == "current")
        result = await current.execute(current.Args(), ToolContext(config=config))
        assert result["location"] == "Porto, Portugal"
        assert result["conditions"] == "overcast"
        assert "19.5" in result["summary"]

    async def test_refuses_without_location_or_permission(
        self, config: AppConfig, http: FakeHttpClient
    ) -> None:
        """Guessing the user's location without consent is not acceptable."""
        from glaze.skills.builtin.weather import WeatherSkill

        config.safety.permissions = ["network"]
        skill = WeatherSkill()
        await skill.setup(SkillContext(settings={}, config=config, http=http))
        current = next(t for t in skill.tools if t.name == "current")
        with pytest.raises(ToolExecutionError, match="location"):
            await current.execute(current.Args(), ToolContext(config=config))

    def test_weather_code_descriptions(self) -> None:
        from glaze.skills.builtin.weather import describe_code

        assert describe_code(0) == "clear sky"
        assert describe_code(95) == "thunderstorm"
        assert describe_code(None) == "unknown"


class TestCalendarSkill:
    async def test_create_and_list_events(self, tmp_path: Path) -> None:
        from datetime import datetime, timedelta

        from glaze.skills.builtin.calendar import (
            CalendarStore,
            CreateEventTool,
            ListEventsTool,
        )

        soon = (datetime.now().astimezone() + timedelta(days=2)).replace(microsecond=0)
        store = CalendarStore(tmp_path / "cal.ics")
        create = CreateEventTool(store)
        await create.execute(
            create.Args(summary="Dentist", start=soon.isoformat(), duration_minutes=30),
            ToolContext(),
        )
        listing = ListEventsTool(store)
        result = await listing.execute(listing.Args(days=7), ToolContext())
        assert result["count"] == 1
        assert result["events"][0]["summary"] == "Dentist"
        assert result["events"][0]["duration_minutes"] == 30

    async def test_ics_round_trips(self, tmp_path: Path) -> None:
        from datetime import UTC, datetime

        from glaze.skills.builtin.calendar import CalendarStore, Event

        store = CalendarStore(tmp_path / "cal.ics")
        await store.add(
            Event(
                summary="Standup; with commas, too",
                start=datetime(2099, 1, 1, 9, 0, tzinfo=UTC),
                end=datetime(2099, 1, 1, 9, 15, tzinfo=UTC),
                location="Room 1",
            )
        )
        events = await store.all()
        assert events[0].summary == "Standup; with commas, too"
        assert events[0].location == "Room 1"

    async def test_free_slots_avoid_busy_periods(self, tmp_path: Path) -> None:
        from datetime import datetime, timedelta

        from glaze.skills.builtin.calendar import CalendarStore, Event, FreeBusyTool

        store = CalendarStore(tmp_path / "cal.ics")
        today = datetime.now().astimezone().replace(hour=11, minute=0, second=0, microsecond=0)
        await store.add(Event(summary="Meeting", start=today, end=today + timedelta(hours=1)))

        tool = FreeBusyTool(store)
        result = await tool.execute(tool.Args(date="today"), ToolContext())
        assert result["free_slots"]
        # No free slot may overlap the 11:00-12:00 meeting.
        for slot in result["free_slots"]:
            start = datetime.fromisoformat(slot["from"])
            end = datetime.fromisoformat(slot["to"])
            assert not (start < today + timedelta(hours=1) and end > today)


class TestMemorySkill:
    async def test_remember_requires_a_key_for_preferences(self, memory) -> None:
        from glaze.skills.builtin.memory import RememberTool

        tool = RememberTool()
        with pytest.raises(ToolExecutionError, match="key"):
            await tool.execute(
                tool.Args(content="Firefox", kind="preference"), ToolContext(memory=memory)
            )

    async def test_remember_and_recall(self, memory) -> None:
        from glaze.skills.builtin.memory import RecallTool, RememberTool

        context = ToolContext(memory=memory)
        remember = RememberTool()
        await remember.execute(
            remember.Args(content="The user's dog is called Bolt", kind="fact"), context
        )
        recall = RecallTool()
        result = await recall.execute(recall.Args(query="what is the dog called"), context)
        assert result["count"] >= 1
        assert "Bolt" in result["summary"]

    async def test_tools_fail_clearly_when_memory_is_disabled(self) -> None:
        from glaze.skills.builtin.memory import RecallTool

        tool = RecallTool()
        with pytest.raises(ToolExecutionError, match="memory is disabled"):
            await tool.execute(tool.Args(query="x"), ToolContext(memory=None))


class TestSystemSkill:
    async def test_info_reports_the_platform(self, tool_context: ToolContext) -> None:
        from glaze.skills.builtin.system import SystemInfoTool

        result = await SystemInfoTool().execute(None, tool_context)
        assert result["platform"] in ("linux", "macos", "windows", "unknown")
        assert result["cpu_count"]

    async def test_disk_usage_works_without_psutil(self, tool_context: ToolContext) -> None:
        from glaze.skills.builtin.system import DiskUsageTool

        tool = DiskUsageTool()
        result = await tool.execute(tool.Args(path="/"), tool_context)
        assert "total" in result and "free" in result
