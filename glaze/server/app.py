"""The desktop server: routes, sockets, and the process that holds them.

Everything here is a thin projection of state the agent already owns. The tree
comes from the filesystem, the tool catalogue from the registry, the diffs from
the change sets the edit skill applied. Nothing is cached and nothing is
duplicated, because two sources of truth about what a file contains is how a
diff view starts lying.

The read routes are deliberately narrow: they exist so the UI can render a
project without going through the agent for every keystroke. Anything that
*changes* the machine goes through the agent's tools, with its permissions and
its approvals — the UI has no privileged path to the filesystem or the shell.
The two exceptions write only where the agent itself may: creating a project is
checked against ``safety.allowed_paths``, and saving settings writes the config
file the user's own settings came from.

Path handling is the one place to be paranoid. Every path parameter is resolved
and checked against the project root before anything is read, because a desktop
UI that will happily fetch ``../../../.ssh/id_rsa`` is a file-disclosure bug
regardless of who is allowed to connect.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
from pathlib import Path
from typing import Any

from glaze.observability.logging import get_logger
from glaze.server import protocol, vcs
from glaze.server.bridge import Bridge, BridgeError
from glaze.server.projects import ProjectError, ProjectStore, default_store_path
from glaze.server.settings import SettingsError, SettingsService
from glaze.server.transport import Refused, Request, Response, Server, WebSocket

_log = get_logger("server.app")

#: Directories never worth showing in a project tree.
HIDDEN = frozenset(
    {
        ".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv",
        ".tox", ".mypy_cache", ".pytest_cache", ".ruff_cache", "dist", "build",
        ".next", "target", ".DS_Store", ".idea", ".vscode",
    }
)

#: Reading a gigabyte into an editor pane helps nobody.
MAX_FILE_BYTES = 4 * 1024 * 1024

#: Search stops here. A project-wide search is a convenience for finding the
#: file you meant, not a code-analysis pass — the agent has tools for that.
SEARCH_MAX_RESULTS = 200
SEARCH_MAX_FILES = 4000
SEARCH_MAX_FILE_BYTES = 1024 * 1024

LANGUAGES = {
    ".py": "python", ".pyi": "python", ".js": "javascript", ".mjs": "javascript",
    ".jsx": "javascript", ".ts": "typescript", ".tsx": "typescript",
    ".c": "c", ".h": "c", ".cc": "cpp", ".cpp": "cpp", ".cxx": "cpp",
    ".hpp": "cpp", ".hh": "cpp", ".rs": "rust", ".go": "go", ".java": "java",
    ".cs": "csharp", ".rb": "ruby", ".php": "php", ".swift": "swift",
    ".kt": "kotlin", ".sh": "bash", ".lua": "lua", ".zig": "zig",
    ".sql": "sql", ".json": "json", ".yaml": "yaml", ".yml": "yaml",
    ".toml": "toml", ".md": "markdown", ".rst": "rest", ".html": "html",
    ".css": "css", ".xml": "xml", ".ini": "ini", ".cfg": "ini",
}


class DesktopServer:
    """Serves one desktop client against one running :class:`GlazeApp`."""

    def __init__(self, app: Any, *, host: str = "127.0.0.1", port: int = 0) -> None:
        self.app = app
        self.bridge = Bridge(app)
        self.settings = SettingsService(app)
        self.projects = ProjectStore(default_store_path(app.config))
        self.transport = Server(host=host, port=port)
        self._register_routes()

    @property
    def url(self) -> str:
        return self.transport.url

    @property
    def token(self) -> str:
        return self.transport.token

    async def start(self) -> DesktopServer:
        # Confirmations must reach the desktop dialog, not a terminal nobody is
        # looking at. The executor holds the broker by reference, so swapping it
        # here redirects every approval for the life of the server.
        self.app.executor.approvals = self.bridge.approvals
        # The folder the agent starts in is a project like any other; recording
        # it means the launcher is never empty on a first run.
        with contextlib.suppress(Exception):
            self.projects.remember(self.project)
        await self.transport.start()
        return self

    async def stop(self) -> None:
        await self.bridge.detach()
        await self.transport.stop()

    async def serve_forever(self) -> None:
        await self.transport.serve_forever()

    # -- paths ---------------------------------------------------------------- #
    @property
    def project(self) -> Path:
        return Path(self.app.config.paths.workspace).resolve()

    def _resolve(self, raw: str) -> Path:
        """Resolve a client-supplied path, refusing anything outside the project."""
        root = self.project
        candidate = Path(raw).expanduser() if raw else root
        if not candidate.is_absolute():
            candidate = root / candidate
        resolved = candidate.resolve()
        if resolved != root and root not in resolved.parents:
            raise Refused(
                f"{raw} is outside the open project — open that folder as a project "
                "if you want to work in it"
            )
        return resolved

    def _writable(self, raw: str) -> Path:
        """Check a path the client wants written to, outside the open project.

        Creating a project necessarily writes somewhere the project root does
        not cover, so :meth:`_resolve` is the wrong test. The right one is the
        sandbox the agent's own file tools obey — ``safety.allowed_paths``,
        which the user configured and which defaults to their home tree. The
        interface gets no wider reach than the agent it drives.
        """
        resolved = Path(raw).expanduser().resolve()
        policy = getattr(self.app, "policy", None)
        check = getattr(policy, "check_path", None)
        if check is not None and check(resolved) is not None:
            raise Refused(
                f"{resolved} is outside the folders Glaze may write to "
                "(safety.allowed_paths)"
            )
        return resolved

    # -- routes ----------------------------------------------------------------- #
    def _register_routes(self) -> None:
        route = self.transport.route

        @route("GET", "/api/health")
        async def health(_request: Request) -> Response:
            # Unauthenticated on purpose: the shell probes this to know the
            # server is up before it has anything else to say.
            return Response.json({"ok": True, "service": "glaze-desktop"})

        @route("GET", "/api/state")
        async def state(_request: Request) -> Response:
            return Response.json(
                {
                    "assistant": self.app.config.general.assistant_name,
                    **self.settings.summary(),
                    "project": {"path": str(self.project), "name": self.project.name},
                    "skills": len(self.app.skills.loaded),
                    "tools": len(self.app.registry),
                    "busy": self.bridge.busy,
                    "session": self.bridge.current.id,
                    "permissions": sorted(
                        p.value for p in self.app.config.safety.granted_permissions()
                    ),
                }
            )

        @route("GET", "/api/tree")
        async def tree(request: Request) -> Response:
            root = self._resolve(request.param("path"))
            depth = max(1, min(int(request.param("depth", "2") or 2), 6))
            entries = await asyncio.to_thread(_walk_tree, root, depth)
            return Response.json({"root": str(root), "entries": entries})

        @route("GET", "/api/file")
        async def read_file(request: Request) -> Response:
            path = self._resolve(request.param("path"))
            if not path.is_file():
                return Response.error(404, f"not a file: {path}")
            size = path.stat().st_size
            if size > MAX_FILE_BYTES:
                return Response.error(413, f"{path.name} is {size / 1e6:.1f} MB — too large to show")
            content = await asyncio.to_thread(_read_text, path)
            if content is None:
                return Response.json(
                    {
                        "path": str(path),
                        "binary": True,
                        "size": size,
                        "language": "",
                        "content": "",
                    }
                )
            return Response.json(
                {
                    "path": str(path),
                    "name": path.name,
                    "binary": False,
                    "size": size,
                    "lines": content.count("\n") + 1,
                    "language": LANGUAGES.get(path.suffix.lower(), ""),
                    "content": content,
                }
            )

        @route("GET", "/api/changes")
        async def changes(_request: Request) -> Response:
            return Response.json({"changesets": _changesets()})

        @route("GET", "/api/diff")
        async def diff(request: Request) -> Response:
            payload = _changeset_diff(request.param("id"))
            if payload is None:
                return Response.error(404, "no such change set")
            return Response.json(payload)

        @route("GET", "/api/sessions")
        async def sessions(_request: Request) -> Response:
            listing = sorted(
                (session.to_dict() for session in self.bridge.sessions.values()),
                key=lambda item: item["updated_at"],
                reverse=True,
            )
            return Response.json({"sessions": listing, "current": self.bridge.current.id})

        @route("GET", "/api/session")
        async def session(request: Request) -> Response:
            found = self.bridge.sessions.get(request.param("id"))
            if found is None:
                return Response.error(404, "no such session")
            return Response.json(found.to_dict(full=True))

        @route("POST", "/api/session")
        async def new_session(request: Request) -> Response:
            body = request.json() or {}
            if body.get("id"):
                try:
                    selected = self.bridge.select_session(str(body["id"]))
                except BridgeError as exc:
                    return Response.error(404, exc.message)
                return Response.json(selected.to_dict(full=True))
            return Response.json(self.bridge.start_session().to_dict())

        @route("GET", "/api/tools")
        async def tools(request: Request) -> Response:
            query = request.param("q").lower()
            catalogue = [
                {
                    "name": tool.qualified_name,
                    "skill": tool.skill,
                    "description": tool.description.strip(),
                    "risk": tool.risk.label,
                    "permissions": sorted(p.value for p in tool.permissions),
                    "tags": list(tool.tags),
                }
                for tool in self.app.registry.all()
            ]
            if query:
                catalogue = [
                    entry
                    for entry in catalogue
                    if query in entry["name"].lower() or query in entry["description"].lower()
                ]
            return Response.json({"count": len(catalogue), "tools": catalogue})

        @route("GET", "/api/skills")
        async def skills(_request: Request) -> Response:
            return Response.json(
                {
                    "skills": [
                        {
                            "name": name,
                            "tools": len(self.app.registry.for_skill(name)),
                        }
                        for name in sorted(self.app.skills.loaded)
                    ],
                    "failures": [str(item) for item in getattr(self.app.skills, "failures", [])],
                }
            )

        @route("POST", "/api/project")
        async def open_project(request: Request) -> Response:
            body = request.json() or {}
            try:
                resolved = await self.bridge.open_project(str(body.get("path", "")))
            except BridgeError as exc:
                return Response.error(400, exc.message)
            self.projects.remember(resolved)
            return Response.json({"path": str(resolved), "name": resolved.name})

        # -- projects ----------------------------------------------------------- #
        @route("GET", "/api/projects")
        async def list_projects(_request: Request) -> Response:
            listing = await asyncio.to_thread(self.projects.all)
            return Response.json(
                {
                    "projects": listing,
                    "current": str(self.project),
                    "home": str(Path.home()),
                    "templates": sorted(_templates()),
                }
            )

        @route("POST", "/api/projects")
        async def change_projects(request: Request) -> Response:
            """Create, forget or pin a project.

            Opening one stays on ``/api/project`` — it moves the agent, which is
            a different kind of act from editing a list of folders.
            """
            body = request.json() or {}
            action = str(body.get("action", "create"))
            try:
                if action == "create":
                    self._writable(str(body.get("parent") or Path.home()))
                    project = await asyncio.to_thread(
                        self.projects.create,
                        str(body.get("parent") or Path.home()),
                        str(body.get("name", "")),
                        template=str(body.get("template", "empty")),
                        git=bool(body.get("git", True)),
                        readme=bool(body.get("readme", True)),
                    )
                    if body.get("open", True):
                        await self.bridge.open_project(str(project.path))
                    return Response.json({"project": project.to_dict(), "projects": self.projects.all()})
                if action == "forget":
                    self.projects.forget(str(body.get("path", "")))
                elif action == "pin":
                    self.projects.pin(str(body.get("path", "")), bool(body.get("pinned", True)))
                else:
                    return Response.error(400, f"unknown action {action!r}")
            except (ProjectError, BridgeError) as exc:
                return Response.error(400, exc.message)
            return Response.json({"projects": self.projects.all()})

        # -- version control ----------------------------------------------------- #
        @route("GET", "/api/git")
        async def git_status(_request: Request) -> Response:
            payload = await vcs.status(self.project)
            payload["log"] = await vcs.log(self.project, 12)
            return Response.json(payload)

        @route("GET", "/api/git/diff")
        async def git_diff(request: Request) -> Response:
            path = request.param("path")
            if path:
                # Resolving proves it is inside the project; git wants it relative.
                path = str(self._resolve(path).relative_to(self.project))
            staged = request.param("staged") in {"1", "true", "yes"}
            return Response.json(await vcs.diff(self.project, path, staged=staged))

        # -- search --------------------------------------------------------------- #
        @route("GET", "/api/search")
        async def search(request: Request) -> Response:
            query = request.param("q")
            if len(query) < 2:
                return Response.json({"query": query, "files": [], "matches": []})
            root = self.project
            files, matches = await asyncio.to_thread(
                _search, root, query, request.param("kind", "all")
            )
            return Response.json({"query": query, "files": files, "matches": matches})

        # -- settings -------------------------------------------------------------- #
        @route("GET", "/api/config")
        async def read_config(_request: Request) -> Response:
            return Response.json(
                {
                    "sections": self.settings.sections(),
                    "source": str(self.app.config.source_path or ""),
                    "summary": self.settings.summary(),
                }
            )

        @route("POST", "/api/config")
        async def write_config(request: Request) -> Response:
            body = request.json() or {}
            if body.get("action") == "save":
                try:
                    path = await asyncio.to_thread(self.settings.save, path=body.get("path"))
                except OSError as exc:
                    return Response.error(400, f"could not write the config file: {exc}")
                return Response.json({"saved": str(path)})
            try:
                result = self.settings.patch(
                    str(body.get("section", "")), dict(body.get("values") or {})
                )
            except SettingsError as exc:
                return Response.error(400, exc.message)
            if body.get("persist"):
                with contextlib.suppress(OSError):
                    result["saved"] = str(self.settings.save())
            await self._announce("config", {"section": result["section"]})
            return Response.json(result)

        @route("GET", "/api/providers")
        async def read_providers(_request: Request) -> Response:
            return Response.json(self.settings.providers())

        @route("POST", "/api/providers")
        async def write_providers(request: Request) -> Response:
            body = request.json() or {}
            action = str(body.get("action", "save"))
            name = str(body.get("name", ""))
            try:
                if action == "select":
                    payload = await self.settings.select_provider(name)
                elif action == "model":
                    payload = await self.settings.set_model(name, str(body.get("model", "")))
                elif action == "save":
                    payload = await self.settings.upsert_provider(
                        name, dict(body.get("values") or {})
                    )
                elif action == "remove":
                    payload = await self.settings.remove_provider(name)
                elif action == "roles":
                    payload = await self.settings.set_roles(dict(body.get("roles") or {}))
                elif action == "fallbacks":
                    payload = await self.settings.set_fallbacks(
                        [str(item) for item in body.get("fallbacks") or []]
                    )
                elif action == "test":
                    return Response.json(await self.settings.probe(name))
                else:
                    return Response.error(400, f"unknown action {action!r}")
            except SettingsError as exc:
                return Response.error(400, exc.message)

            if body.get("persist", True):
                with contextlib.suppress(OSError):
                    payload["saved"] = str(self.settings.save())
            await self._announce("providers", self.settings.summary())
            return Response.json(payload)

        @route("GET", "/api/suggestions")
        async def suggestions(_request: Request) -> Response:
            engine = getattr(self.app, "triggers", None)
            if engine is None:
                return Response.json({"suggestions": []})
            return Response.json(
                {"suggestions": [item.to_dict() for item in engine.pending]}
            )

        @self.transport.websocket
        async def socket(connection: WebSocket, _request: Request) -> None:
            await self._serve_socket(connection)

    # -- websocket --------------------------------------------------------------- #
    async def _announce(self, scope: str, summary: dict[str, Any]) -> None:
        """Tell the connected UI that configuration moved."""
        await self.bridge.send(protocol.settings_changed(scope, summary))

    async def _serve_socket(self, connection: WebSocket) -> None:
        await self.bridge.attach(connection)
        try:
            while True:
                raw = await connection.receive()
                if raw is None:
                    break
                try:
                    message = json.loads(raw)
                except json.JSONDecodeError:
                    await self.bridge.send(protocol.error("message was not valid JSON"))
                    continue
                if isinstance(message, dict):
                    await self.bridge.handle(message)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - a dropped client is not a crash
            _log.debug("desktop socket ended", exc_info=True)
        finally:
            await self.bridge.detach()


# --------------------------------------------------------------------------- #
# Filesystem projection
# --------------------------------------------------------------------------- #
def _walk_tree(root: Path, depth: int) -> list[dict[str, Any]]:
    """A depth-limited directory listing, folders first, noise omitted."""
    if not root.is_dir():
        return []
    entries: list[dict[str, Any]] = []
    try:
        children = sorted(
            os.scandir(root), key=lambda entry: (entry.is_file(), entry.name.lower())
        )
    except OSError:
        return []

    for child in children:
        if child.name in HIDDEN or child.name.startswith("."):
            continue
        node: dict[str, Any] = {
            "name": child.name,
            "path": str(Path(child.path)),
            "kind": "directory" if child.is_dir() else "file",
        }
        if child.is_dir():
            node["children"] = _walk_tree(Path(child.path), depth - 1) if depth > 1 else []
            node["loaded"] = depth > 1
        else:
            with contextlib.suppress(OSError):
                node["size"] = child.stat().st_size
            node["language"] = LANGUAGES.get(Path(child.name).suffix.lower(), "")
        entries.append(node)
    return entries


def _templates() -> list[str]:
    from glaze.server.projects import TEMPLATES

    return list(TEMPLATES)


def _search(root: Path, query: str, kind: str = "all") -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Find files by name and lines by content, in one walk.

    Both halves come back from one traversal because the palette shows them
    together, and walking a repository twice to answer one keystroke is the kind
    of thing that makes a search box feel slow.

    Matching is case-insensitive substring, not regex. Someone typing into a
    palette wants the file called ``router``; making them escape a dot to find
    ``client.ts`` is a worse trade than losing regex.
    """
    needle = query.lower()
    files: list[dict[str, Any]] = []
    matches: list[dict[str, Any]] = []
    want_content = kind in {"all", "content"}
    want_names = kind in {"all", "files"}
    seen = 0

    for directory, subdirectories, names in os.walk(root):
        subdirectories[:] = [
            name for name in subdirectories if name not in HIDDEN and not name.startswith(".")
        ]
        for name in names:
            if name.startswith(".") or seen >= SEARCH_MAX_FILES:
                continue
            seen += 1
            path = Path(directory) / name
            relative = str(path.relative_to(root))

            if want_names and needle in relative.lower() and len(files) < SEARCH_MAX_RESULTS:
                files.append(
                    {
                        "path": str(path),
                        "relative": relative,
                        "name": name,
                        "language": LANGUAGES.get(path.suffix.lower(), ""),
                    }
                )

            if not want_content or len(matches) >= SEARCH_MAX_RESULTS:
                continue
            try:
                if path.stat().st_size > SEARCH_MAX_FILE_BYTES:
                    continue
                content = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue  # binary, unreadable, or gone since the walk started
            if needle not in content.lower():
                continue
            for number, line in enumerate(content.splitlines(), start=1):
                if needle in line.lower():
                    matches.append(
                        {
                            "path": str(path),
                            "relative": relative,
                            "line": number,
                            "text": line.strip()[:200],
                        }
                    )
                    if len(matches) >= SEARCH_MAX_RESULTS:
                        break

    files.sort(key=lambda entry: (len(str(entry["relative"])), str(entry["relative"])))
    return files, matches


def _read_text(path: Path) -> str | None:
    """The file as text, or None when it is binary."""
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    if b"\x00" in raw[:8192]:
        return None
    return raw.decode("utf-8", "replace")


def _changesets() -> list[dict[str, Any]]:
    """Applied edits, newest last, straight from the edit skill's history."""
    from glaze.skills.builtin.edit import _APPLIED

    return [
        {
            **applied.to_dict(),
            "files": [
                {
                    "path": str(change.path),
                    "name": change.path.name,
                    "created": change.created,
                    **change.stats(),
                }
                for change in applied.changes
            ],
        }
        for applied in _APPLIED.values()
    ]


def _changeset_diff(changeset_id: str) -> dict[str, Any] | None:
    """The real before/after for one change set, for the diff view."""
    from glaze.skills.builtin.edit import _APPLIED

    applied = _APPLIED.get(changeset_id)
    if applied is None:
        return None
    return {
        "id": applied.id,
        "label": applied.label,
        "at": applied.at.isoformat(),
        "files": [
            {
                "path": str(change.path),
                "name": change.path.name,
                "created": change.created,
                "before": change.before,
                "after": change.after,
                "diff": change.diff(),
                **change.stats(),
            }
            for change in applied.changes
        ],
    }


__all__ = [
    "HIDDEN",
    "LANGUAGES",
    "MAX_FILE_BYTES",
    "SEARCH_MAX_FILES",
    "SEARCH_MAX_RESULTS",
    "DesktopServer",
]
