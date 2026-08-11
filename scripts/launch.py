#!/usr/bin/env python3
"""Start Glaze — the terminal agent, or the desktop window.

The point of this script is the one thing people get wrong on a first run: the
desktop shell spawns ``glaze serve`` as a *child process*, and that child needs
an interpreter that can import ``glaze``. Activating a virtual environment in
your shell does not help, because Electron does not inherit an activation — it
inherits environment variables. So this passes the interpreter it actually used
through ``GLAZE_PYTHON``, and the window starts instead of showing "the agent did
not start" with a ModuleNotFoundError behind it.

Everything else it does is ordinary: check the Python version, make a virtual
environment if there is not one, install the package if it is not importable,
install the desktop's node modules if they are missing, and then get out of the
way. Nothing here is required — ``pip install -e .`` and ``glaze chat`` work
exactly as before. This is the path that works when you have not done that yet.

    python scripts/launch.py cli                # chat in the terminal
    python scripts/launch.py desktop            # open the window
    python scripts/launch.py cli doctor         # any glaze subcommand
    python scripts/launch.py desktop ~/code/app # open a project on the way in

Set ``GLAZE_NO_VENV=1`` to use whichever interpreter you launched with — conda,
uv, a system install, your own environment. A launcher that insists on building
a ``.venv`` inside someone else's setup is a launcher people delete.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV = ROOT / ".venv"
DESKTOP = ROOT / "desktop"

MIN_PYTHON = (3, 11)

#: Extras a first run gets. Not everything — voice, vision and the wake word
#: pull in large wheels, and a launcher that downloads 2 GB before saying hello
#: is a launcher that gets killed halfway through. ``glaze doctor`` says what is
#: missing and how to add it.
DEFAULT_EXTRAS = "cli,http"


class Failure(Exception):
    """Something the user can fix, phrased as advice rather than a traceback."""


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #
_COLOUR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def _paint(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _COLOUR else text


def step(message: str) -> None:
    print(_paint("→", "36") + f" {message}", flush=True)


def note(message: str) -> None:
    print(_paint(f"  {message}", "90"), flush=True)


def problem(message: str) -> None:
    print(_paint(f"✕ {message}", "31"), file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- #
# Python
# --------------------------------------------------------------------------- #
def venv_python(root: Path = VENV) -> Path:
    """Where a virtual environment keeps its interpreter, per platform."""
    if os.name == "nt":
        return root / "Scripts" / "python.exe"
    return root / "bin" / "python"


def interpreter(*, allow_venv: bool = True) -> Path:
    """The interpreter Glaze will run under, creating a venv if that is wanted.

    An already-active environment is respected rather than nested inside another
    one — someone who ran ``conda activate`` or ``source .venv/bin/activate``
    has already answered this question.
    """
    if sys.version_info < MIN_PYTHON:
        raise Failure(
            f"Glaze needs Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]} or newer; this is "
            f"{sys.version.split()[0]}. Install a newer Python and run this again."
        )

    if not allow_venv or os.environ.get("GLAZE_NO_VENV"):
        return Path(sys.executable)
    if os.environ.get("VIRTUAL_ENV") or os.environ.get("CONDA_PREFIX"):
        return Path(sys.executable)

    existing = venv_python()
    if existing.exists():
        return existing

    step(f"creating a virtual environment in {VENV}")
    import venv as venv_module

    venv_module.EnvBuilder(with_pip=True, upgrade_deps=False).create(VENV)
    if not existing.exists():  # pragma: no cover - a broken venv module
        raise Failure(f"the virtual environment was created but {existing} is missing")
    return existing


def importable(python: Path) -> bool:
    """Whether ``python`` can actually run Glaze.

    Two details, both of which produce a launcher that lies if you skip them.
    The probe runs from a *neutral* directory, because the current directory is
    on ``sys.path`` and from the repository root ``import glaze`` finds the
    source tree whether or not anything is installed. And it imports the CLI
    rather than the package, because that is what pulls in PyYAML and Pydantic —
    an interpreter that can import ``glaze`` but not ``yaml`` will fail two
    seconds later with a traceback instead of an explanation.
    """
    completed = subprocess.run(  # noqa: S603 - fixed argv
        [str(python), "-c", "import glaze.cli.app"],
        cwd=tempfile.gettempdir(),
        capture_output=True,
        check=False,
    )
    return completed.returncode == 0


def ensure_glaze(python: Path, *, reinstall: bool = False) -> None:
    """Install the package into ``python`` if it cannot already run Glaze."""
    if not reinstall and importable(python):
        return

    step("installing glaze (first run — this takes a minute)")
    note(f"pip install -e .[{DEFAULT_EXTRAS}]")
    commands = [
        [str(python), "-m", "pip", "install", "--upgrade", "pip", "--quiet"],
        [str(python), "-m", "pip", "install", "-e", f".[{DEFAULT_EXTRAS}]"],
    ]
    for command in commands:
        completed = subprocess.run(command, cwd=ROOT, check=False)  # noqa: S603
        if completed.returncode != 0 and command is commands[-1]:
            raise Failure(
                "installing glaze failed. The output above says why — usually a "
                "missing compiler or no network. You can also install it yourself:\n"
                f"    {python} -m pip install -e '.[{DEFAULT_EXTRAS}]'"
            )
    if not importable(python):
        raise Failure("glaze installed but still will not import — see the output above")


# --------------------------------------------------------------------------- #
# Node
# --------------------------------------------------------------------------- #
def npm() -> str:
    """The npm executable, or a message explaining what to install."""
    found = shutil.which("npm")
    if found is None:
        raise Failure(
            "Glaze Desktop needs Node.js (which provides npm) and it is not on your "
            "PATH.\n"
            "    Install it from https://nodejs.org — version 18 or newer.\n"
            "    The terminal agent needs none of this: run the CLI launcher instead."
        )
    return found


def ensure_modules() -> None:
    if (DESKTOP / "node_modules").is_dir():
        return
    step("installing the desktop's node modules (first run — this takes a few minutes)")
    note("npm install")
    completed = subprocess.run([npm(), "install"], cwd=DESKTOP, check=False)  # noqa: S603
    if completed.returncode != 0:
        raise Failure("npm install failed — the output above says why")


# --------------------------------------------------------------------------- #
# Modes
# --------------------------------------------------------------------------- #
def run_cli(python: Path, arguments: list[str]) -> int:
    """Hand over to the CLI, passing anything extra straight through."""
    command = [str(python), "-m", "glaze", *(arguments or ["chat"])]
    step(f"starting {' '.join(command[2:])}")
    return subprocess.call(command, cwd=Path.cwd())  # noqa: S603


def run_desktop(python: Path, project: str | None) -> int:
    """Build the renderer and open the window, with the agent wired to ``python``."""
    ensure_modules()

    environment = dict(os.environ)
    # The whole reason this script exists: Electron spawns the agent itself, and
    # without this it spawns whatever `python3` means on the PATH.
    environment["GLAZE_PYTHON"] = str(python)

    if project:
        target = Path(project).expanduser().resolve()
        if not target.is_dir():
            raise Failure(f"{target} is not a folder")
        # Only set when asked. Overriding the configured workspace on every
        # launch would quietly ignore the user's own config file.
        environment["GLAZE_PATHS__WORKSPACE"] = str(target)
        environment["GLAZE_CWD"] = str(target)
        note(f"opening {target}")

    step("building the interface and opening the window")
    return subprocess.call([npm(), "start"], cwd=DESKTOP, env=environment)  # noqa: S603


# --------------------------------------------------------------------------- #
# Entry
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="launch",
        description="Start Glaze in the terminal or in a window.",
        epilog="Anything after the mode is passed to glaze: launch.py cli doctor",
    )
    parser.add_argument("mode", choices=("cli", "desktop"), help="what to start")
    parser.add_argument(
        "rest",
        nargs=argparse.REMAINDER,
        help="a glaze subcommand (cli), or a project folder (desktop)",
    )
    parser.add_argument(
        "--no-venv",
        action="store_true",
        help="use the current interpreter instead of creating .venv",
    )
    parser.add_argument(
        "--reinstall", action="store_true", help="reinstall glaze before starting"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    # `rest` is REMAINDER so flags meant for glaze survive — `launch.py cli
    # --provider scripted` must not have argparse claim --provider. The cost is
    # that REMAINDER also swallows *our* flags once the mode has been read, so
    # they are lifted out and put back in front of it, which is the one position
    # argparse parses before the positionals begin.
    raw = list(sys.argv[1:] if argv is None else argv)
    ours = [flag for flag in ("--no-venv", "--reinstall") if flag in raw]
    raw = [item for item in raw if item not in ours]

    parser = build_parser()
    arguments = parser.parse_args([*ours, *raw])
    rest = [item for item in arguments.rest if item != "--"]

    try:
        python = interpreter(allow_venv=not arguments.no_venv)
        ensure_glaze(python, reinstall=arguments.reinstall)
        if arguments.mode == "cli":
            return run_cli(python, rest)
        return run_desktop(python, rest[0] if rest else None)
    except Failure as failure:
        problem(str(failure))
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
