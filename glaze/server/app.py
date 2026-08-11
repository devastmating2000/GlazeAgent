"""The desktop server: routes, sockets, and the process that holds them.

Everything here is a thin projection of state the agent already owns. The tree
comes from the filesystem, the tool catalogue from the registry, the diffs from
the change sets the edit skill applied. Nothing is cached and nothing is
duplicated, because two sources of truth about what a file contains is how a
diff view starts lying.

The read routes are deliberately narrow: they exist so the UI can render a
project without going through the agent for every keystroke. Anything that
*changes* something goes through the agent's tools, with its permissions and its
approvals — the UI has no privileged path to the filesystem.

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

from glaze.core.errors import GlazeError
from glaze.observability.logging import get_logger
from glaze.server import protocol
from glaze.server.bridge import Bridge, BridgeError
from glaze.server.transport import Request, Response, Server, WebSocket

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
            raise GlazeError(
                f"{raw} is outside the open project — open that folder as a project "
                "if you want to work in it"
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
                    "model": self.app.config.llm.default,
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
            return Response.json({"path": str(resolved), "name": resolved.name})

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


__all__ = ["HIDDEN", "LANGUAGES", "MAX_FILE_BYTES", "DesktopServer"]
