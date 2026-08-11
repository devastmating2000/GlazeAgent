"""A Language Server Protocol client.

One protocol implementation buys real semantic understanding in every language
that has a server: exact definitions, every reference, resolved types, the call
hierarchy, and a rename that knows the difference between two variables with the
same name. Everything Glaze did before this was regex and `ast`, which works for
Python and guesses everywhere else.

The protocol itself is JSON-RPC 2.0 over stdio with ``Content-Length`` framing.
The parts that matter in practice, and that this handles:

* **The handshake is mandatory.** A server that has not seen ``initialize``
  answers nothing, and a server that has not seen ``initialized`` answers
  inconsistently.
* **Documents must be opened.** Servers answer questions about their own
  in-memory copy, not about what is on disk. Asking about a file you have not
  sent produces an empty result rather than an error, which is the worst kind
  of wrong answer, so :meth:`LspClient.open` is called for you.
* **Indexing takes time.** clangd and rust-analyzer answer "no references"
  confidently while still indexing. Requests retry briefly on an empty result
  rather than reporting absence as fact.
* **Servers die.** A crashed server must not hang the agent, so every request
  has a timeout and the client reports the exit rather than waiting forever.

Positions are the other trap. LSP counts lines and UTF-16 code units from zero;
a model asked for a "position" will get it wrong. Callers name a *symbol*
instead and :meth:`LspClient.locate` finds it — the same principle as the
anchors in :mod:`glaze.editing`.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse
from urllib.request import pathname2url

from glaze.core.errors import GlazeError
from glaze.core.utils.asyncio_utils import to_thread
from glaze.lsp.servers import ServerSpec, find_root, language_id
from glaze.observability.logging import get_logger

_log = get_logger("lsp.client")

#: Servers that are still indexing answer "nothing found" rather than "wait".
_INDEX_RETRIES = 3
_INDEX_DELAY = 0.6


class LspError(GlazeError):
    code = "lsp_failed"


def to_uri(path: Path | str) -> str:
    return "file://" + pathname2url(str(Path(path).resolve()))


def from_uri(uri: str) -> Path:
    return Path(unquote(urlparse(uri).path))


@dataclass(slots=True)
class Position:
    """Zero-based line and character, as the protocol wants them."""

    line: int
    character: int = 0

    def to_dict(self) -> dict[str, int]:
        return {"line": self.line, "character": self.character}


@dataclass(slots=True)
class Location:
    """A resolved place in the codebase, with the line's text for context."""

    path: Path
    line: int
    character: int = 0
    end_line: int | None = None
    text: str = ""
    kind: str = ""
    name: str = ""

    @property
    def human_line(self) -> int:
        """1-based, because that is what editors and error messages use."""
        return self.line + 1

    def render(self) -> str:
        head = f"{self.path}:{self.human_line}"
        if self.name:
            head += f"  {self.name}"
        return head + (f"\n    {self.text.strip()}" if self.text else "")

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "line": self.human_line,
            "character": self.character,
            "name": self.name,
            "kind": self.kind,
            "text": self.text.strip(),
        }


#: SymbolKind values from the specification, as words.
SYMBOL_KINDS = {
    1: "file", 2: "module", 3: "namespace", 4: "package", 5: "class",
    6: "method", 7: "property", 8: "field", 9: "constructor", 10: "enum",
    11: "interface", 12: "function", 13: "variable", 14: "constant",
    15: "string", 16: "number", 17: "boolean", 18: "array", 19: "object",
    20: "key", 21: "null", 22: "enum member", 23: "struct", 24: "event",
    25: "operator", 26: "type parameter",
}

SEVERITIES = {1: "error", 2: "warning", 3: "information", 4: "hint"}


class LspClient:
    """One language server, for one project root."""

    def __init__(self, spec: ServerSpec, root: Path) -> None:
        self.spec = spec
        self.root = Path(root)
        self._process: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._pending: dict[int, asyncio.Future[Any]] = {}
        self._diagnostics: dict[str, list[dict[str, Any]]] = {}
        self._opened: dict[str, int] = {}
        self._next_id = 0
        self._capabilities: dict[str, Any] = {}
        #: Strong references to in-flight replies, so they are not collected.
        self._replies: set[asyncio.Task[None]] = set()
        self._lock = asyncio.Lock()

    # -- lifecycle ---------------------------------------------------------- #
    @property
    def running(self) -> bool:
        return self._process is not None and self._process.returncode is None

    async def start(self, *, timeout: float = 30.0) -> LspClient:
        if self.running:
            return self
        try:
            self._process = await asyncio.create_subprocess_exec(
                *self.spec.resolved(),
                cwd=str(self.root),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
        except OSError as exc:
            raise LspError(
                f"could not start {self.spec.name}: {exc}. Install it with: {self.spec.install}"
            ) from exc

        self._reader_task = asyncio.create_task(
            self._read_loop(), name=f"lsp-read:{self.spec.name}"
        )
        try:
            result = await asyncio.wait_for(self._initialize(), timeout)
        except TimeoutError as exc:
            await self.stop()
            raise LspError(
                f"{self.spec.name} did not complete the handshake within {timeout:.0f}s"
            ) from exc
        self._capabilities = result.get("capabilities", {})
        await self._notify("initialized", {})
        # Servers that support configuration wait for this before analysing.
        await self._notify(
            "workspace/didChangeConfiguration", {"settings": dict(self.spec.options)}
        )
        _log.info("language server ready", extra={"server": self.spec.name, "root": str(self.root)})
        return self

    async def _initialize(self) -> dict[str, Any]:
        return await self._request(
            "initialize",
            {
                "processId": None,
                "rootUri": to_uri(self.root),
                "workspaceFolders": [{"uri": to_uri(self.root), "name": self.root.name}],
                "initializationOptions": dict(self.spec.options),
                "capabilities": {
                    "textDocument": {
                        "synchronization": {"didSave": True, "dynamicRegistration": False},
                        "definition": {"linkSupport": False},
                        "references": {},
                        "hover": {"contentFormat": ["plaintext", "markdown"]},
                        "documentSymbol": {"hierarchicalDocumentSymbolSupport": True},
                        "publishDiagnostics": {"relatedInformation": True},
                        "callHierarchy": {"dynamicRegistration": False},
                        "rename": {"prepareSupport": False},
                    },
                    "workspace": {
                        "symbol": {},
                        "workspaceFolders": True,
                        "applyEdit": False,
                        "configuration": True,
                    },
                },
            },
        )

    async def stop(self) -> None:
        if self._process is None:
            return
        with contextlib.suppress(Exception):
            await asyncio.wait_for(self._request("shutdown", None), 5)
            await self._notify("exit", None)
        if self._reader_task is not None:
            self._reader_task.cancel()
            await asyncio.gather(self._reader_task, return_exceptions=True)
            self._reader_task = None
        if self._process.returncode is None:
            self._process.terminate()
            with contextlib.suppress(TimeoutError, ProcessLookupError):
                await asyncio.wait_for(self._process.wait(), 5)
        self._process = None
        self._opened.clear()
        for future in self._pending.values():
            if not future.done():
                future.cancel()
        self._pending.clear()

    async def __aenter__(self) -> LspClient:
        return await self.start()

    async def __aexit__(self, *exc: object) -> None:
        await self.stop()

    # -- transport ----------------------------------------------------------- #
    async def _send(self, payload: dict[str, Any]) -> None:
        if self._process is None or self._process.stdin is None:
            raise LspError(f"{self.spec.name} is not running")
        body = json.dumps(payload).encode("utf-8")
        header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
        self._process.stdin.write(header + body)
        with contextlib.suppress(ConnectionResetError, BrokenPipeError):
            await self._process.stdin.drain()

    async def _request(self, method: str, params: Any, *, timeout: float = 30.0) -> Any:
        self._next_id += 1
        request_id = self._next_id
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        await self._send(
            {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
        )
        try:
            return await asyncio.wait_for(future, timeout)
        except TimeoutError as exc:
            self._pending.pop(request_id, None)
            if not self.running:
                raise LspError(f"{self.spec.name} exited while handling {method}") from exc
            raise LspError(f"{self.spec.name} did not answer {method} within {timeout:.0f}s") from exc

    async def _notify(self, method: str, params: Any) -> None:
        await self._send({"jsonrpc": "2.0", "method": method, "params": params})

    async def _read_loop(self) -> None:
        stream = self._process.stdout if self._process else None
        if stream is None:
            return
        try:
            while True:
                headers: dict[str, str] = {}
                while True:
                    line = await stream.readline()
                    if not line:
                        return  # server closed
                    text = line.decode("utf-8", "replace").strip()
                    if not text:
                        break
                    key, _, value = text.partition(":")
                    headers[key.strip().lower()] = value.strip()
                length = int(headers.get("content-length", 0))
                if not length:
                    continue
                body = await stream.readexactly(length)
                self._dispatch(json.loads(body.decode("utf-8")))
        except (asyncio.IncompleteReadError, asyncio.CancelledError):
            return
        except Exception as exc:  # noqa: BLE001 - a dead reader must not be silent
            _log.warning("lsp reader stopped", extra={"server": self.spec.name, "error": str(exc)})

    def _dispatch(self, message: dict[str, Any]) -> None:
        if "id" in message and "method" not in message:
            future = self._pending.pop(message["id"], None)
            if future is None or future.done():
                return
            if "error" in message:
                future.set_exception(
                    LspError(f"{self.spec.name}: {message['error'].get('message', 'error')}")
                )
            else:
                future.set_result(message.get("result"))
            return

        method = message.get("method", "")
        if method == "textDocument/publishDiagnostics":
            params = message.get("params", {})
            self._diagnostics[params.get("uri", "")] = params.get("diagnostics", [])
        elif "id" in message:
            # A server→client request. These must be answered: pyright blocks
            # every subsequent query until its workspace/configuration request
            # comes back, and the reply has to be one settings object per
            # requested item — null is not an acceptable answer.
            task = asyncio.create_task(self._answer(message))
            self._replies.add(task)
            task.add_done_callback(self._replies.discard)

    async def _answer(self, message: dict[str, Any]) -> None:
        method = message.get("method", "")
        params = message.get("params") or {}
        if method == "workspace/configuration":
            items = params.get("items") or [{}]
            result: Any = [dict(self.spec.options) for _ in items]
        else:
            result = None
        with contextlib.suppress(Exception):
            await self._send({"jsonrpc": "2.0", "id": message["id"], "result": result})

    # -- documents ------------------------------------------------------------ #
    async def open(self, path: Path | str) -> str:
        """Send a file's contents to the server. Idempotent."""
        resolved = Path(path).resolve()
        uri = to_uri(resolved)
        if uri in self._opened:
            return uri
        text = await to_thread(_read, resolved)
        await self._notify(
            "textDocument/didOpen",
            {
                "textDocument": {
                    "uri": uri,
                    "languageId": language_id(resolved),
                    "version": 1,
                    "text": text,
                }
            },
        )
        self._opened[uri] = 1
        # Servers index asynchronously; a query fired immediately after didOpen
        # frequently returns nothing at all.
        await asyncio.sleep(0.15)
        return uri

    async def refresh(self, path: Path | str) -> None:
        """Tell the server a file changed on disk, after an edit."""
        resolved = Path(path).resolve()
        uri = to_uri(resolved)
        if uri not in self._opened:
            await self.open(resolved)
            return
        text = await to_thread(_read, resolved)
        self._opened[uri] += 1
        await self._notify(
            "textDocument/didChange",
            {
                "textDocument": {"uri": uri, "version": self._opened[uri]},
                "contentChanges": [{"text": text}],
            },
        )
        await asyncio.sleep(0.15)

    async def locate(self, path: Path | str, symbol: str, *, occurrence: int = 1) -> Position:
        """Find a symbol's position by name, so callers never compute one.

        Prefers a *definition-looking* occurrence — ``def name``, ``class name``,
        ``fn name`` — because "go to definition on the definition" is useless and
        the first textual hit is often an import.
        """
        resolved = Path(path).resolve()
        text = await to_thread(_read, resolved)
        pattern = re.compile(rf"\b{re.escape(symbol)}\b")

        hits: list[tuple[int, int]] = []
        definitions: list[tuple[int, int]] = []
        definition_marker = re.compile(
            rf"\b(def|class|fn|func|struct|enum|interface|type|impl|"
            rf"void|int|auto|static|const)\b[^\n]*\b{re.escape(symbol)}\b"
        )
        for line_number, line in enumerate(text.splitlines()):
            for match in pattern.finditer(line):
                hits.append((line_number, match.start()))
                if definition_marker.search(line):
                    definitions.append((line_number, match.start()))

        if not hits:
            raise LspError(
                f"{symbol!r} does not appear in {resolved.name}. Check the spelling, "
                "or pass a symbol you have read from the file."
            )
        pool = definitions or hits
        if occurrence > len(pool):
            raise LspError(
                f"asked for occurrence {occurrence} of {symbol!r} but there are {len(pool)}"
            )
        line, character = pool[occurrence - 1]
        return Position(line=line, character=character)

    # -- queries --------------------------------------------------------------- #
    async def definition(self, path: Path | str, position: Position) -> list[Location]:
        result = await self._query("textDocument/definition", path, position)
        return await self._locations(result)

    async def references(
        self, path: Path | str, position: Position, *, include_declaration: bool = True
    ) -> list[Location]:
        uri = await self.open(path)
        result = await self._retrying(
            "textDocument/references",
            {
                "textDocument": {"uri": uri},
                "position": position.to_dict(),
                "context": {"includeDeclaration": include_declaration},
            },
        )
        return await self._locations(result)

    async def hover(self, path: Path | str, position: Position) -> str:
        result = await self._query("textDocument/hover", path, position)
        if not isinstance(result, dict):
            return ""
        contents = result.get("contents")
        return _flatten_markup(contents)

    async def document_symbols(self, path: Path | str) -> list[Location]:
        uri = await self.open(path)
        result = await self._retrying(
            "textDocument/documentSymbol", {"textDocument": {"uri": uri}}
        )
        return _flatten_symbols(result or [], Path(path).resolve())

    async def workspace_symbols(self, query: str) -> list[Location]:
        result = await self._retrying("workspace/symbol", {"query": query})
        return await self._locations(result, keep_names=True)

    async def diagnostics(self, path: Path | str, *, wait: float = 1.5) -> list[dict[str, Any]]:
        """Errors and warnings the server found. Published, not requested."""
        uri = await self.open(path)
        deadline = asyncio.get_running_loop().time() + wait
        while uri not in self._diagnostics and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.1)
        return [
            {
                "severity": SEVERITIES.get(item.get("severity", 1), "error"),
                "line": item.get("range", {}).get("start", {}).get("line", 0) + 1,
                "message": item.get("message", ""),
                "source": item.get("source", self.spec.name),
                "code": str(item.get("code", "")),
            }
            for item in self._diagnostics.get(uri, [])
        ]

    async def call_hierarchy(
        self, path: Path | str, position: Position, *, outgoing: bool = False
    ) -> list[Location]:
        items = await self._query("textDocument/prepareCallHierarchy", path, position)
        if not items:
            return []
        direction = "outgoingCalls" if outgoing else "incomingCalls"
        calls = await self._retrying(f"callHierarchy/{direction}", {"item": items[0]})
        locations: list[Location] = []
        for entry in calls or []:
            item = entry.get("to" if outgoing else "from", {})
            location = _location_from(item.get("uri", ""), item.get("range", {}))
            if location is not None:
                location.name = item.get("name", "")
                location.kind = SYMBOL_KINDS.get(item.get("kind", 0), "")
                locations.append(location)
        return await self._with_text(locations)

    async def rename(self, path: Path | str, position: Position, new_name: str) -> dict[str, Any]:
        """The server's edit plan for a rename, as {path: [(line, old, new)]}.

        Returned rather than applied: the caller turns it into a
        :class:`glaze.editing.ChangeSet` so the rename is previewable and
        reversible like every other edit.
        """
        uri = await self.open(path)
        result = await self._request(
            "textDocument/rename",
            {
                "textDocument": {"uri": uri},
                "position": position.to_dict(),
                "newName": new_name,
            },
        )
        if not isinstance(result, dict):
            raise LspError(
                f"{self.spec.name} refused the rename — the symbol under the cursor "
                "may not be renameable (a keyword, or a library symbol)"
            )
        changes: dict[str, list[dict[str, Any]]] = {}
        for target_uri, edits in (result.get("changes") or {}).items():
            changes[str(from_uri(target_uri))] = edits
        for document in result.get("documentChanges") or []:
            target = document.get("textDocument", {}).get("uri")
            if target:
                changes.setdefault(str(from_uri(target)), []).extend(document.get("edits", []))
        if not changes:
            raise LspError(f"{self.spec.name} produced no edits for this rename")
        return changes

    # -- helpers ---------------------------------------------------------------- #
    async def _query(self, method: str, path: Path | str, position: Position) -> Any:
        uri = await self.open(path)
        return await self._retrying(
            method, {"textDocument": {"uri": uri}, "position": position.to_dict()}
        )

    async def _retrying(self, method: str, params: dict[str, Any]) -> Any:
        """Re-ask on an empty result: an indexing server says 'nothing' first."""
        result = None
        for attempt in range(_INDEX_RETRIES):
            result = await self._request(method, params)
            if result:
                return result
            if attempt < _INDEX_RETRIES - 1:
                await asyncio.sleep(_INDEX_DELAY)
        return result

    async def _locations(self, result: Any, *, keep_names: bool = False) -> list[Location]:
        entries = result if isinstance(result, list) else ([result] if result else [])
        locations: list[Location] = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            uri = entry.get("uri") or entry.get("targetUri", "")
            span = entry.get("range") or entry.get("targetSelectionRange") or {}
            if "location" in entry:  # workspace/symbol shape
                uri = entry["location"].get("uri", "")
                span = entry["location"].get("range", {})
            location = _location_from(uri, span)
            if location is None:
                continue
            if keep_names:
                location.name = entry.get("name", "")
                location.kind = SYMBOL_KINDS.get(entry.get("kind", 0), "")
            locations.append(location)
        return await self._with_text(locations)

    async def _with_text(self, locations: list[Location]) -> list[Location]:
        """Attach each location's source line, so results read without a second call."""
        cache: dict[Path, list[str]] = {}
        for location in locations:
            if location.path not in cache:
                try:
                    cache[location.path] = (await to_thread(_read, location.path)).splitlines()
                except OSError:
                    cache[location.path] = []
            lines = cache[location.path]
            if 0 <= location.line < len(lines):
                location.text = lines[location.line]
        return locations


def _location_from(uri: str, span: dict[str, Any]) -> Location | None:
    if not uri:
        return None
    start = span.get("start", {})
    end = span.get("end", {})
    return Location(
        path=from_uri(uri),
        line=int(start.get("line", 0)),
        character=int(start.get("character", 0)),
        end_line=int(end.get("line", start.get("line", 0))),
    )


def _flatten_symbols(result: list[dict[str, Any]], path: Path, depth: int = 0) -> list[Location]:
    """Both symbol shapes the protocol allows, flattened into one list."""
    found: list[Location] = []
    for entry in result:
        span = entry.get("selectionRange") or entry.get("range") or {}
        if "location" in entry:  # SymbolInformation
            span = entry["location"].get("range", {})
        start = span.get("start", {})
        found.append(
            Location(
                path=path,
                line=int(start.get("line", 0)),
                character=int(start.get("character", 0)),
                name=("  " * depth) + str(entry.get("name", "")),
                kind=SYMBOL_KINDS.get(entry.get("kind", 0), ""),
                text=str(entry.get("detail", "")),
            )
        )
        found += _flatten_symbols(entry.get("children") or [], path, depth + 1)
    return found


def _flatten_markup(contents: Any) -> str:
    """Hover content arrives in three different shapes depending on the server."""
    if contents is None:
        return ""
    if isinstance(contents, str):
        return contents.strip()
    if isinstance(contents, dict):
        return str(contents.get("value", "")).strip()
    if isinstance(contents, list):
        return "\n\n".join(_flatten_markup(item) for item in contents).strip()
    return str(contents).strip()


def _read(path: Path) -> str:
    return Path(path).read_text(encoding="utf-8", errors="replace")


class LspPool:
    """One client per (server, root), started on demand and reused."""

    def __init__(self, *, workspace: Path | None = None) -> None:
        self.workspace = workspace
        self._clients: dict[tuple[str, str], LspClient] = {}
        self._lock = asyncio.Lock()

    async def for_path(self, path: Path | str, spec: ServerSpec) -> LspClient:
        root = find_root(path, spec, fallback=self.workspace)
        key = (spec.name, str(root))
        async with self._lock:
            client = self._clients.get(key)
            if client is not None and client.running:
                return client
            client = LspClient(spec, root)
            await client.start()
            self._clients[key] = client
            return client

    @property
    def active(self) -> list[LspClient]:
        return [client for client in self._clients.values() if client.running]

    async def shutdown(self) -> None:
        clients = list(self._clients.values())
        self._clients.clear()
        await asyncio.gather(*(client.stop() for client in clients), return_exceptions=True)


__all__ = [
    "SEVERITIES",
    "SYMBOL_KINDS",
    "Location",
    "LspClient",
    "LspError",
    "LspPool",
    "Position",
    "from_uri",
    "to_uri",
]
