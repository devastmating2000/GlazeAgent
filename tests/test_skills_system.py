"""The OS-facing skills: files, hardware, services, power and the registry.

These talk to a real machine, so the tests split three ways: pure logic is
tested directly, platform-specific behaviour is asserted through its guard (a
Linux box must *say* the registry is Windows-only rather than crash), and the
tool surface is checked for the metadata the model depends on.
"""

from __future__ import annotations

import platform
import sys

import pytest

from glaze.core.errors import ToolExecutionError
from glaze.skills.builtin.files import SKILL as FILES_SKILL
from glaze.skills.builtin.files import SKIP_DIRS
from glaze.skills.builtin.hardware import SKILL as HARDWARE_SKILL
from glaze.skills.builtin.power import SKILL as POWER_SKILL
from glaze.skills.builtin.registry import HIVES
from glaze.skills.builtin.registry import SKILL as REGISTRY_SKILL
from glaze.skills.builtin.services import SKILL as SERVICES_SKILL
from glaze.skills.context import SkillContext
from glaze.tools.base import ToolContext

IS_WINDOWS = platform.system().lower().startswith("win")


async def build(skill, **settings):
    """Set a skill up and return {tool name: tool}."""
    await skill.setup(SkillContext(settings=settings))
    return {tool.name: tool for tool in skill.build_tools()}


# --------------------------------------------------------------------------- #
# files
# --------------------------------------------------------------------------- #
@pytest.fixture
async def files(tmp_path):
    return await build(FILES_SKILL)


class TestCompare:
    async def test_identical_files(self, files, tmp_path):
        for name in ("a.txt", "b.txt"):
            (tmp_path / name).write_text("same content\n")
        tool = files["compare"]
        result = await tool.execute(
            tool.Args(left="a.txt", right="b.txt"), ToolContext(workspace=tmp_path)
        )
        assert result["identical"]

    async def test_text_diff_counts_changes(self, files, tmp_path):
        (tmp_path / "a.txt").write_text("one\ntwo\nthree\n")
        (tmp_path / "b.txt").write_text("one\nTWO\nthree\nfour\n")
        tool = files["compare"]
        result = await tool.execute(
            tool.Args(left="a.txt", right="b.txt"), ToolContext(workspace=tmp_path)
        )
        assert not result["identical"]
        assert result["kind"] == "text"
        assert result["added_lines"] == 2
        assert result["removed_lines"] == 1

    async def test_binary_diff_reports_the_first_offset(self, files, tmp_path):
        (tmp_path / "a.bin").write_bytes(b"\x00\x01\x02\x03")
        (tmp_path / "b.bin").write_bytes(b"\x00\x01\xff\x03")
        tool = files["compare"]
        result = await tool.execute(
            tool.Args(left="a.bin", right="b.bin"), ToolContext(workspace=tmp_path)
        )
        assert result["kind"] == "binary"
        assert result["first_difference_offset"] == 2

    async def test_missing_file_is_reported_clearly(self, files, tmp_path):
        (tmp_path / "a.txt").write_text("x")
        tool = files["compare"]
        with pytest.raises(ToolExecutionError, match="not a file"):
            await tool.execute(
                tool.Args(left="a.txt", right="nope.txt"), ToolContext(workspace=tmp_path)
            )


class TestDuplicates:
    async def test_finds_identical_content_under_different_names(self, files, tmp_path):
        (tmp_path / "one.txt").write_text("duplicated payload")
        (tmp_path / "two.txt").write_text("duplicated payload")
        (tmp_path / "other.txt").write_text("something else entirely")
        tool = files["duplicates"]
        result = await tool.execute(tool.Args(directory="."), ToolContext(workspace=tmp_path))
        assert result["duplicate_groups"] == 1
        assert result["groups"][0]["count"] == 2

    async def test_files_of_unique_size_are_never_duplicates(self, files, tmp_path):
        for index in range(5):
            (tmp_path / f"f{index}.txt").write_text("x" * (index + 1))
        tool = files["duplicates"]
        result = await tool.execute(tool.Args(directory="."), ToolContext(workspace=tmp_path))
        assert result["duplicate_groups"] == 0

    async def test_wasted_space_is_reported(self, files, tmp_path):
        payload = "y" * 100
        for name in ("a", "b", "c"):
            (tmp_path / f"{name}.txt").write_text(payload)
        tool = files["duplicates"]
        result = await tool.execute(tool.Args(directory="."), ToolContext(workspace=tmp_path))
        # Three copies of 100 bytes wastes two of them.
        assert result["wasted_bytes"] == 200

    async def test_build_directories_are_skipped(self, files, tmp_path):
        junk = tmp_path / "node_modules"
        junk.mkdir()
        (junk / "a.txt").write_text("same")
        (tmp_path / "b.txt").write_text("same")
        tool = files["duplicates"]
        result = await tool.execute(tool.Args(directory="."), ToolContext(workspace=tmp_path))
        assert result["duplicate_groups"] == 0

    async def test_a_file_is_not_a_directory(self, files, tmp_path):
        (tmp_path / "a.txt").write_text("x")
        tool = files["duplicates"]
        with pytest.raises(ToolExecutionError, match="not a directory"):
            await tool.execute(tool.Args(directory="a.txt"), ToolContext(workspace=tmp_path))


class TestDiskUsage:
    async def test_reports_total_and_largest(self, files, tmp_path):
        (tmp_path / "small.txt").write_text("x" * 10)
        (tmp_path / "big.txt").write_text("x" * 5000)
        tool = files["disk_usage"]
        result = await tool.execute(tool.Args(directory="."), ToolContext(workspace=tmp_path))
        assert result["total"] == 5010
        assert result["largest_files"][0]["path"].endswith("big.txt")

    async def test_nested_directories_are_attributed(self, files, tmp_path):
        nested = tmp_path / "sub"
        nested.mkdir()
        (nested / "f.txt").write_text("x" * 1000)
        tool = files["disk_usage"]
        result = await tool.execute(tool.Args(directory="."), ToolContext(workspace=tmp_path))
        assert any(entry["path"].endswith("sub") for entry in result["largest_directories"])


class TestRecentAndTree:
    async def test_recent_finds_a_just_written_file(self, files, tmp_path):
        (tmp_path / "fresh.txt").write_text("hello")
        tool = files["recent"]
        result = await tool.execute(
            tool.Args(directory=".", hours=1), ToolContext(workspace=tmp_path)
        )
        assert result["count"] == 1

    async def test_recent_excludes_old_files(self, files, tmp_path):
        import os
        import time

        path = tmp_path / "old.txt"
        path.write_text("hello")
        ancient = time.time() - 86400 * 30
        os.utime(path, (ancient, ancient))
        tool = files["recent"]
        result = await tool.execute(
            tool.Args(directory=".", hours=1), ToolContext(workspace=tmp_path)
        )
        assert result["count"] == 0

    async def test_tree_renders_nested_structure(self, files, tmp_path):
        (tmp_path / "pkg").mkdir()
        (tmp_path / "pkg" / "mod.py").write_text("")
        tool = files["tree"]
        result = await tool.execute(tool.Args(directory="."), ToolContext(workspace=tmp_path))
        assert "pkg" in result["summary"]
        assert "mod.py" in result["summary"]

    async def test_tree_respects_max_depth(self, files, tmp_path):
        deep = tmp_path / "a" / "b" / "c"
        deep.mkdir(parents=True)
        (deep / "deep.txt").write_text("")
        tool = files["tree"]
        result = await tool.execute(
            tool.Args(directory=".", max_depth=1), ToolContext(workspace=tmp_path)
        )
        assert "deep.txt" not in result["summary"]


class TestHashAndWatch:
    async def test_hash_matches_hashlib(self, files, tmp_path):
        import hashlib

        payload = b"verify me"
        (tmp_path / "f.bin").write_bytes(payload)
        tool = files["hash"]
        result = await tool.execute(
            tool.Args(path="f.bin", algorithm="sha256"), ToolContext(workspace=tmp_path)
        )
        assert result["hash"] == hashlib.sha256(payload).hexdigest()

    async def test_hash_of_a_missing_file(self, files, tmp_path):
        tool = files["hash"]
        with pytest.raises(ToolExecutionError, match="no such file"):
            await tool.execute(tool.Args(path="ghost"), ToolContext(workspace=tmp_path))

    async def test_watch_notices_a_new_file(self, files, tmp_path):
        import asyncio

        tool = files["watch"]

        async def _create_soon():
            await asyncio.sleep(0.1)
            (tmp_path / "appeared.txt").write_text("hi")

        task = asyncio.create_task(_create_soon())
        result = await tool.execute(
            tool.Args(directory=".", seconds=0.6), ToolContext(workspace=tmp_path)
        )
        await task
        assert any(path.endswith("appeared.txt") for path in result["created"])

    async def test_watch_reports_nothing_when_nothing_happens(self, files, tmp_path):
        tool = files["watch"]
        result = await tool.execute(
            tool.Args(directory=".", seconds=0.2), ToolContext(workspace=tmp_path)
        )
        assert result["created"] == [] and result["modified"] == []


class TestSpreadsheet:
    async def test_reads_an_xlsx(self, files, tmp_path):
        openpyxl = pytest.importorskip("openpyxl")
        book = openpyxl.Workbook()
        sheet = book.active
        sheet.title = "Budget"
        sheet.append(["item", "cost"])
        sheet.append(["coffee", 3])
        book.save(tmp_path / "b.xlsx")

        tool = files["read_spreadsheet"]
        result = await tool.execute(
            tool.Args(path="b.xlsx"), ToolContext(workspace=tmp_path)
        )
        assert result["sheet"] == "Budget"
        assert result["columns"] == ["item", "cost"]
        assert result["rows"][0]["item"] == "coffee"

    async def test_unknown_sheet_lists_what_exists(self, files, tmp_path):
        openpyxl = pytest.importorskip("openpyxl")
        book = openpyxl.Workbook()
        book.active.title = "Only"
        book.save(tmp_path / "b.xlsx")
        tool = files["read_spreadsheet"]
        with pytest.raises(ToolExecutionError, match="Only"):
            await tool.execute(
                tool.Args(path="b.xlsx", sheet="Missing"), ToolContext(workspace=tmp_path)
            )


def test_skip_dirs_covers_the_usual_noise():
    for name in (".git", "node_modules", "__pycache__", ".venv", "dist"):
        assert name in SKIP_DIRS


# --------------------------------------------------------------------------- #
# hardware
# --------------------------------------------------------------------------- #
class TestHardware:
    async def test_cpu_always_answers(self, tmp_path):
        tools = await build(HARDWARE_SKILL)
        result = await tools["cpu"].execute(tools["cpu"].args_model(), ToolContext())
        assert result["logical_cores"] >= 1
        assert "summary" in result

    @pytest.mark.skipif(sys.platform != "linux", reason="reads /proc/cpuinfo")
    async def test_cpu_reports_simd_flags_on_linux(self):
        tools = await build(HARDWARE_SKILL)
        result = await tools["cpu"].execute(tools["cpu"].args_model(), ToolContext())
        # Any x86-64 or ARM64 machine has *some* SIMD; the key must exist either way.
        assert "simd" in result

    async def test_gpu_reports_absence_rather_than_failing(self):
        tools = await build(HARDWARE_SKILL)
        result = await tools["gpu"].execute(tools["gpu"].args_model(), ToolContext())
        assert "summary" in result
        assert isinstance(result["count"], int)

    async def test_displays_explain_a_headless_session(self):
        tools = await build(HARDWARE_SKILL)
        tool = tools["displays"]
        try:
            result = await tool.execute(tool.args_model(), ToolContext())
        except ToolExecutionError as exc:
            assert "headless" in str(exc)
        else:
            assert result["count"] >= 1

    async def test_audio_devices_explain_how_to_get_them(self):
        tools = await build(HARDWARE_SKILL)
        tool = tools["audio_devices"]
        try:
            result = await tool.execute(tool.Args(), ToolContext())
        except ToolExecutionError as exc:
            assert "sounddevice" in str(exc)
        else:
            assert isinstance(result["count"], int)


# --------------------------------------------------------------------------- #
# services
# --------------------------------------------------------------------------- #
class TestServices:
    async def test_health_names_the_manager_or_says_why_not(self):
        ok, detail = await SERVICES_SKILL.health()
        assert detail  # either "service manager: systemd" or the reason there is none
        assert isinstance(ok, bool)

    async def test_listing_either_works_or_explains(self):
        tools = await build(SERVICES_SKILL)
        tool = tools["list"]
        try:
            result = await tool.execute(tool.Args(limit=5), ToolContext())
        except ToolExecutionError as exc:
            assert "service manager" in str(exc)
        else:
            assert "manager" in result

    async def test_logs_require_journalctl(self):
        tools = await build(SERVICES_SKILL)
        tool = tools["logs"]
        from glaze.core.optional import which

        if which("journalctl"):
            pytest.skip("journalctl present; the error path is what is under test")
        with pytest.raises(ToolExecutionError, match="journalctl"):
            await tool.execute(tool.Args(name="ssh"), ToolContext())

    def test_control_tools_are_high_risk_and_serial(self):
        for tool in SERVICES_SKILL.build_tools():
            if tool.name in {"start", "stop", "restart"}:
                assert tool.risk.name in {"HIGH", "CRITICAL"}
                assert not tool.parallel_safe


# --------------------------------------------------------------------------- #
# power
# --------------------------------------------------------------------------- #
class TestPower:
    async def test_status_never_raises(self):
        tools = await build(POWER_SKILL)
        result = await tools["status"].execute(tools["status"].args_model(), ToolContext())
        assert "summary" in result

    def test_every_state_change_is_confirmed(self):
        """Nothing that ends the user's session may be SAFE or LOW risk."""
        for tool in POWER_SKILL.build_tools():
            if tool.name in {"sleep", "shutdown", "restart", "lock"}:
                assert tool.risk.name in {"HIGH", "CRITICAL"}, tool.name

    def test_shutdown_defaults_to_a_cancellable_delay(self):
        tools = {tool.name: tool for tool in POWER_SKILL.build_tools()}
        assert tools["shutdown"].Args().delay_minutes >= 1


# --------------------------------------------------------------------------- #
# registry
# --------------------------------------------------------------------------- #
class TestRegistry:
    def test_hive_shorthands_are_complete(self):
        assert HIVES["HKLM"] == "HKEY_LOCAL_MACHINE"
        assert HIVES["HKCU"] == "HKEY_CURRENT_USER"

    @pytest.mark.skipif(IS_WINDOWS, reason="the non-Windows guard is what is under test")
    async def test_reading_off_windows_explains_itself(self):
        tools = await build(REGISTRY_SKILL)
        tool = tools["read"]
        with pytest.raises(ToolExecutionError, match="only exists on Windows"):
            await tool.execute(tool.Args(path=r"HKCU\Software"), ToolContext())

    @pytest.mark.skipif(IS_WINDOWS, reason="the non-Windows guard is what is under test")
    async def test_health_reports_not_applicable(self):
        ok, detail = await REGISTRY_SKILL.health()
        assert not ok
        assert "not applicable" in detail

    def test_writes_need_both_permissions(self):
        tools = {tool.name: tool for tool in REGISTRY_SKILL.build_tools()}
        from glaze.core.types import Permission

        assert Permission.REGISTRY_WRITE in tools["write"].permissions
        assert Permission.REGISTRY_READ in tools["write"].permissions
        assert tools["write"].risk.name == "CRITICAL"


# --------------------------------------------------------------------------- #
# Shared expectations across the new skills
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "skill",
    [FILES_SKILL, HARDWARE_SKILL, SERVICES_SKILL, POWER_SKILL, REGISTRY_SKILL],
    ids=lambda s: s.manifest.name,
)
class TestSkillContract:
    def test_manifest_is_complete(self, skill):
        manifest = skill.manifest
        assert manifest.name and manifest.version
        assert len(manifest.description) > 20
        assert manifest.builtin

    def test_tools_are_described_for_the_model(self, skill):
        for tool in skill.build_tools():
            assert tool.name, f"{skill.manifest.name} has an unnamed tool"
            assert len(tool.description) > 20, f"{tool.name} is under-described"
            schema = tool.schema()
            assert schema.parameters["type"] == "object"
            assert "$defs" not in schema.parameters, f"{tool.name} leaks a $ref"

    def test_tool_names_are_unique_within_the_skill(self, skill):
        names = [tool.name for tool in skill.build_tools()]
        assert len(names) == len(set(names))
