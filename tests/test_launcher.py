"""The launcher: the script people run before they know anything about Glaze.

A first run is the one path with no expert in the room, so the parts that fail
silently are worth pinning down — which interpreter it picks, whether it can
tell an installed package from a source directory, and whether the desktop shell
is told where the agent actually lives.

Nothing here creates a virtual environment or installs anything: the subprocess
boundary is where the test stops and the real thing begins.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import launch  # noqa: E402 - the path has to be set up first


@pytest.fixture(autouse=True)
def no_inherited_environment(monkeypatch):
    """Start from a clean environment, whatever the developer's shell is doing."""
    for name in ("VIRTUAL_ENV", "CONDA_PREFIX", "GLAZE_NO_VENV"):
        monkeypatch.delenv(name, raising=False)


class TestInterpreter:
    def test_the_venv_layout_is_per_platform(self, tmp_path):
        found = launch.venv_python(tmp_path)
        assert found.parent.name in {"bin", "Scripts"}
        assert found.parent.parent == tmp_path

    def test_an_active_environment_is_respected(self, monkeypatch):
        """Someone who ran `conda activate` has already answered this."""
        monkeypatch.setenv("VIRTUAL_ENV", "/somewhere/env")
        assert launch.interpreter() == Path(sys.executable)

    def test_conda_counts_as_active(self, monkeypatch):
        monkeypatch.setenv("CONDA_PREFIX", "/opt/conda")
        assert launch.interpreter() == Path(sys.executable)

    def test_the_escape_hatch_skips_the_venv(self, monkeypatch):
        monkeypatch.setenv("GLAZE_NO_VENV", "1")
        assert launch.interpreter() == Path(sys.executable)

    def test_no_venv_as_a_flag_does_the_same(self):
        assert launch.interpreter(allow_venv=False) == Path(sys.executable)

    def test_an_existing_venv_is_reused_rather_than_rebuilt(self, monkeypatch, tmp_path):
        fake = tmp_path / ".venv"
        (fake / ("Scripts" if launch.os.name == "nt" else "bin")).mkdir(parents=True)
        launch.venv_python(fake).write_text("")
        monkeypatch.setattr(launch, "VENV", fake)
        monkeypatch.setattr(
            launch, "venv_python", lambda root=fake: launch.venv_python.__wrapped__(root)
            if hasattr(launch.venv_python, "__wrapped__")
            else (root / ("Scripts" if launch.os.name == "nt" else "bin")
                  / ("python.exe" if launch.os.name == "nt" else "python"))
        )
        assert launch.interpreter().parent.parent == fake

    def test_an_old_python_is_refused_with_advice(self, monkeypatch):
        monkeypatch.setattr(launch, "MIN_PYTHON", (99, 0))
        with pytest.raises(launch.Failure, match=r"99\.0 or newer"):
            launch.interpreter()


class TestInstallCheck:
    def test_the_probe_runs_outside_the_repository(self, monkeypatch):
        """From the repository root, `import glaze` finds the source tree.

        Probing there would report every machine as ready and then fail on the
        first missing dependency, which is the bug this guards.
        """
        seen: dict[str, object] = {}

        def fake_run(command, cwd=None, capture_output=False, check=False):
            seen["command"] = command
            seen["cwd"] = Path(str(cwd))
            return launch.subprocess.CompletedProcess(command, 0)

        monkeypatch.setattr(launch.subprocess, "run", fake_run)
        assert launch.importable(Path(sys.executable)) is True
        assert seen["cwd"] != ROOT
        # The CLI, not the bare package: that is what pulls in yaml and pydantic.
        assert "import glaze.cli.app" in seen["command"]

    def test_a_working_interpreter_is_not_reinstalled(self, monkeypatch):
        monkeypatch.setattr(launch, "importable", lambda _python: True)
        monkeypatch.setattr(
            launch.subprocess, "run", lambda *a, **k: pytest.fail("should not install")
        )
        launch.ensure_glaze(Path(sys.executable))

    def test_reinstall_installs_anyway(self, monkeypatch):
        calls: list[list[str]] = []
        monkeypatch.setattr(launch, "importable", lambda _python: True)
        monkeypatch.setattr(
            launch.subprocess,
            "run",
            lambda command, **_kwargs: (
                calls.append(command), launch.subprocess.CompletedProcess(command, 0)
            )[1],
        )
        launch.ensure_glaze(Path(sys.executable), reinstall=True)
        assert any("install" in " ".join(command) for command in calls)

    def test_a_failed_install_explains_itself(self, monkeypatch):
        monkeypatch.setattr(launch, "importable", lambda _python: False)
        monkeypatch.setattr(
            launch.subprocess,
            "run",
            lambda command, **_kwargs: launch.subprocess.CompletedProcess(command, 1),
        )
        with pytest.raises(launch.Failure, match="pip install"):
            launch.ensure_glaze(Path(sys.executable))


class TestDesktop:
    @pytest.fixture
    def spy(self, monkeypatch):
        seen: dict[str, object] = {}

        def fake_call(command, cwd=None, env=None):
            seen.update(command=command, cwd=cwd, env=env or {})
            return 0

        monkeypatch.setattr(launch.subprocess, "call", fake_call)
        monkeypatch.setattr(launch, "ensure_modules", lambda: None)
        monkeypatch.setattr(launch, "npm", lambda: "npm")
        return seen

    def test_the_shell_is_told_which_interpreter_to_spawn(self, spy):
        """The whole reason the launcher exists.

        Electron spawns `glaze serve` itself and inherits variables, not shell
        activations — without this the window starts an interpreter that cannot
        import the agent.
        """
        launch.run_desktop(Path("/opt/env/bin/python"), None)
        assert spy["env"]["GLAZE_PYTHON"] == "/opt/env/bin/python"
        assert spy["command"] == ["npm", "start"]
        assert spy["cwd"] == launch.DESKTOP

    def test_the_workspace_is_left_alone_unless_asked(self, spy):
        """Overriding it every launch would ignore the user's own config file."""
        launch.run_desktop(Path(sys.executable), None)
        assert "GLAZE_PATHS__WORKSPACE" not in spy["env"]

    def test_a_project_argument_opens_that_folder(self, spy, tmp_path):
        launch.run_desktop(Path(sys.executable), str(tmp_path))
        assert spy["env"]["GLAZE_PATHS__WORKSPACE"] == str(tmp_path.resolve())
        assert spy["env"]["GLAZE_CWD"] == str(tmp_path.resolve())

    def test_a_missing_project_is_refused(self, spy, tmp_path):
        with pytest.raises(launch.Failure, match="not a folder"):
            launch.run_desktop(Path(sys.executable), str(tmp_path / "nope"))

    def test_missing_node_points_at_the_cli(self, monkeypatch):
        monkeypatch.setattr(launch.shutil, "which", lambda _name: None)
        with pytest.raises(launch.Failure) as caught:
            launch.npm()
        assert "nodejs.org" in str(caught.value)
        assert "CLI launcher" in str(caught.value)


class TestArguments:
    @pytest.fixture
    def spy(self, monkeypatch):
        seen: dict[str, object] = {}
        monkeypatch.setattr(launch, "interpreter", lambda **_kwargs: Path("/py"))
        monkeypatch.setattr(launch, "ensure_glaze", lambda *a, **k: None)
        monkeypatch.setattr(launch, "run_cli", lambda _p, rest: seen.setdefault("cli", rest) or 0)
        monkeypatch.setattr(
            launch, "run_desktop", lambda _p, project: seen.setdefault("desktop", project) or 0
        )
        return seen

    def test_bare_cli_starts_a_chat(self, monkeypatch):
        """No subcommand means the thing people came for."""
        recorded: list[list[str]] = []
        monkeypatch.setattr(launch, "interpreter", lambda **_kwargs: Path("/py"))
        monkeypatch.setattr(launch, "ensure_glaze", lambda *a, **k: None)
        monkeypatch.setattr(
            launch.subprocess, "call", lambda command, **_k: recorded.append(command) or 0
        )
        assert launch.main(["cli"]) == 0
        assert recorded[0] == ["/py", "-m", "glaze", "chat"]

    def test_a_subcommand_is_passed_through(self, spy):
        launch.main(["cli", "doctor"])
        assert spy["cli"] == ["doctor"]

    def test_flags_meant_for_glaze_are_not_stolen(self, spy):
        """`--provider` belongs to glaze; argparse must not claim it."""
        launch.main(["cli", "chat", "--provider", "scripted"])
        assert spy["cli"] == ["chat", "--provider", "scripted"]

    def test_our_own_flags_are_taken(self, spy, monkeypatch):
        chosen: dict[str, object] = {}
        monkeypatch.setattr(
            launch,
            "interpreter",
            lambda **kwargs: chosen.setdefault("allow_venv", kwargs["allow_venv"]) or Path("/py"),
        )
        launch.main(["cli", "--no-venv", "doctor"])
        assert chosen["allow_venv"] is False
        assert spy["cli"] == ["doctor"]

    def test_a_desktop_project_argument(self, spy):
        launch.main(["desktop", "/tmp/project"])
        assert spy["desktop"] == "/tmp/project"

    def test_a_failure_is_a_message_not_a_traceback(self, monkeypatch, capsys):
        monkeypatch.setattr(
            launch,
            "interpreter",
            lambda **_kwargs: (_ for _ in ()).throw(launch.Failure("install Node.js")),
        )
        assert launch.main(["desktop"]) == 1
        assert "install Node.js" in capsys.readouterr().err

    def test_an_interrupt_is_not_a_crash(self, monkeypatch):
        monkeypatch.setattr(
            launch,
            "interpreter",
            lambda **_kwargs: (_ for _ in ()).throw(KeyboardInterrupt()),
        )
        assert launch.main(["cli"]) == 130
