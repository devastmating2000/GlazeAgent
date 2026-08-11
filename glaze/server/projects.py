"""Projects: the folders the agent works in, remembered between sessions.

A desktop agent that forgets where you were the moment you close it is a folder
picker with extra steps. This keeps a small registry — path, name, when it was
last opened, whether it is pinned — so the launcher can offer what you actually
work on instead of an empty dialog.

It also creates projects, which is a deliberate scope choice. Scaffolding is
where "AI project starter" tools go to die: nobody wants a generated framework
they then have to unpick. What is here makes a directory, a README, a
``.gitignore`` and a git repository — the four things you would do by hand
before writing a line, and nothing you would have to delete afterwards.

The registry is the desktop's own state, not the agent's. It lives beside the
other data, is written atomically, and a corrupt file costs the recents list and
nothing else.
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from glaze.core.errors import GlazeError
from glaze.core.types import JSONObject, utc_now
from glaze.observability.logging import get_logger

_log = get_logger("server.projects")

#: How many folders the launcher remembers. Long enough to cover what someone
#: is actually working on, short enough that the list stays scannable.
MAX_RECENT = 24

#: Files that mark a directory as a project of some kind, and what it is.
MARKERS: tuple[tuple[str, str], ...] = (
    ("package.json", "node"),
    ("pyproject.toml", "python"),
    ("setup.py", "python"),
    ("requirements.txt", "python"),
    ("Cargo.toml", "rust"),
    ("go.mod", "go"),
    ("CMakeLists.txt", "cmake"),
    ("Makefile", "make"),
    ("pom.xml", "java"),
    ("build.gradle", "java"),
    ("Gemfile", "ruby"),
    ("composer.json", "php"),
    ("*.sln", "dotnet"),
    ("*.xcodeproj", "xcode"),
)

#: Starting points for a new project. Each is a handful of files, not a
#: framework — enough that the folder is a real repository and no more.
TEMPLATES: dict[str, dict[str, str]] = {
    "empty": {},
    "python": {
        "pyproject.toml": (
            "[project]\n"
            'name = "{slug}"\n'
            'version = "0.1.0"\n'
            'requires-python = ">=3.11"\n'
            "dependencies = []\n"
        ),
        "src/{slug}/__init__.py": '"""{name}."""\n',
        "tests/test_{slug}.py": (
            "def test_placeholder() -> None:\n"
            "    assert True\n"
        ),
    },
    "node": {
        "package.json": (
            "{{\n"
            '  "name": "{slug}",\n'
            '  "version": "0.1.0",\n'
            '  "type": "module",\n'
            '  "scripts": {{ "start": "node src/index.js" }}\n'
            "}}\n"
        ),
        "src/index.js": 'console.log("{name}");\n',
    },
    "cpp": {
        "CMakeLists.txt": (
            "cmake_minimum_required(VERSION 3.20)\n"
            "project({slug} CXX)\n"
            "set(CMAKE_CXX_STANDARD 20)\n"
            "add_executable({slug} src/main.cpp)\n"
        ),
        "src/main.cpp": (
            "#include <cstdio>\n\n"
            "int main() {{\n"
            '    std::puts("{name}");\n'
            "    return 0;\n"
            "}}\n"
        ),
    },
}

_GITIGNORE = """\
# build output
build/
dist/
target/
node_modules/
__pycache__/
*.py[cod]
.venv/

# editors and machines
.DS_Store
.idea/
.vscode/
"""


class ProjectError(GlazeError):
    code = "project_error"


@dataclass(slots=True)
class Project:
    """One remembered folder."""

    path: Path
    name: str = ""
    pinned: bool = False
    opened_at: datetime = field(default_factory=utc_now)
    opens: int = 0

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        if not self.name:
            self.name = self.path.name or str(self.path)

    def to_dict(self, *, inspect: bool = True) -> JSONObject:
        payload: JSONObject = {
            "path": str(self.path),
            "name": self.name,
            "pinned": self.pinned,
            "opened_at": self.opened_at.isoformat(),
            "opens": self.opens,
            "exists": self.path.is_dir(),
        }
        if inspect and payload["exists"]:
            payload.update(describe(self.path))
        return payload


class ProjectStore:
    """A small, durable list of the folders worth reopening."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._projects: dict[str, Project] = {}
        self.load()

    # -- persistence ----------------------------------------------------------- #
    def load(self) -> None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            # A missing or unreadable registry means an empty list, never a
            # failed startup: this is a convenience, not state anyone can lose.
            self._projects = {}
            return
        for entry in raw.get("projects", []):
            with contextlib.suppress(Exception):
                project = Project(
                    path=Path(entry["path"]),
                    name=entry.get("name", ""),
                    pinned=bool(entry.get("pinned")),
                    opened_at=datetime.fromisoformat(entry["opened_at"]),
                    opens=int(entry.get("opens", 0)),
                )
                self._projects[str(project.path)] = project

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "projects": [
                {
                    "path": str(project.path),
                    "name": project.name,
                    "pinned": project.pinned,
                    "opened_at": project.opened_at.isoformat(),
                    "opens": project.opens,
                }
                for project in self._ordered()
            ],
        }
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temporary.replace(self.path)

    # -- registry --------------------------------------------------------------- #
    def _ordered(self) -> list[Project]:
        """Pinned first, then by how recently each was opened."""
        return sorted(
            self._projects.values(),
            key=lambda project: (not project.pinned, -project.opened_at.timestamp()),
        )

    def all(self, *, inspect: bool = True) -> list[JSONObject]:
        return [project.to_dict(inspect=inspect) for project in self._ordered()]

    def remember(self, path: str | Path, *, name: str = "") -> Project:
        """Record that a folder was opened, moving it to the top of the list."""
        resolved = Path(path).expanduser().resolve()
        key = str(resolved)
        project = self._projects.get(key)
        if project is None:
            project = Project(path=resolved, name=name or resolved.name)
            self._projects[key] = project
        project.opened_at = utc_now()
        project.opens += 1
        if name:
            project.name = name
        self._prune()
        self.save()
        return project

    def forget(self, path: str | Path) -> bool:
        removed = self._projects.pop(str(Path(path).expanduser().resolve()), None)
        if removed is not None:
            self.save()
        return removed is not None

    def pin(self, path: str | Path, pinned: bool = True) -> Project:
        key = str(Path(path).expanduser().resolve())
        project = self._projects.get(key)
        if project is None:
            raise ProjectError(f"{key} is not a remembered project")
        project.pinned = pinned
        self.save()
        return project

    def _prune(self) -> None:
        """Drop the oldest unpinned entries past the cap."""
        unpinned = [project for project in self._ordered() if not project.pinned]
        for project in unpinned[MAX_RECENT:]:
            self._projects.pop(str(project.path), None)

    # -- creation ---------------------------------------------------------------- #
    def create(
        self,
        parent: str | Path,
        name: str,
        *,
        template: str = "empty",
        git: bool = True,
        readme: bool = True,
    ) -> Project:
        """Make a new project folder and remember it.

        Refuses to write into a directory that already has anything in it. An
        assistant that scatters files into an existing project because the name
        happened to collide is a bug report, not a feature.
        """
        if template not in TEMPLATES:
            raise ProjectError(
                f"unknown template {template!r} (available: {', '.join(sorted(TEMPLATES))})"
            )
        clean = name.strip().strip("/\\")
        if not clean or clean in {".", ".."} or any(ch in clean for ch in '/\\:*?"<>|'):
            raise ProjectError(f"{name!r} is not a usable folder name")

        root = Path(parent).expanduser().resolve() / clean
        if root.exists() and any(root.iterdir()):
            raise ProjectError(f"{root} already exists and is not empty")

        slug = _slug(clean)
        root.mkdir(parents=True, exist_ok=True)
        for relative, body in TEMPLATES[template].items():
            target = root / relative.format(slug=slug, name=clean)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(body.format(slug=slug, name=clean), encoding="utf-8")
        if readme:
            (root / "README.md").write_text(f"# {clean}\n", encoding="utf-8")
        (root / ".gitignore").write_text(_GITIGNORE, encoding="utf-8")

        if git:
            _git_init(root)

        _log.info("project created", extra={"path": str(root), "template": template})
        return self.remember(root, name=clean)


def describe(path: Path) -> JSONObject:
    """What kind of project this is, and what state it is in.

    Cheap enough to run for every row of the launcher: one directory listing and
    at most one ``git`` invocation.
    """
    kinds: list[str] = []
    try:
        names = {entry.name for entry in os.scandir(path)}
    except OSError:
        return {"kinds": [], "git": False}

    for marker, kind in MARKERS:
        matched = (
            any(name.endswith(marker[1:]) for name in names)
            if marker.startswith("*")
            else marker in names
        )
        if matched and kind not in kinds:
            kinds.append(kind)

    payload: JSONObject = {"kinds": kinds, "git": ".git" in names}
    if payload["git"]:
        branch = _git(path, "rev-parse", "--abbrev-ref", "HEAD")
        if branch:
            payload["branch"] = branch
    return payload


def _slug(name: str) -> str:
    """A folder name turned into something usable as a package identifier."""
    cleaned = "".join(ch if ch.isalnum() else "_" for ch in name.lower()).strip("_")
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"p_{cleaned}"
    return cleaned or "project"


def _git_init(root: Path) -> None:
    """Initialise a repository, tolerating a machine with no git."""
    if _git(root, "init", "-q") is None:
        _log.debug("git not available; project created without a repository")
        return
    _git(root, "add", "-A")
    # No commit is made on purpose: committing on the user's behalf writes their
    # name into a history they have not looked at yet.


def _git(cwd: Path, *args: str) -> str | None:
    """Run one read-mostly git command; None when git is unavailable or fails."""
    try:
        completed = subprocess.run(  # noqa: S603 - fixed argv, no shell
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def default_store_path(config: Any) -> Path:
    return Path(config.paths.data_dir) / "desktop" / "projects.json"


__all__ = [
    "MARKERS",
    "MAX_RECENT",
    "TEMPLATES",
    "Project",
    "ProjectError",
    "ProjectStore",
    "default_store_path",
    "describe",
]
