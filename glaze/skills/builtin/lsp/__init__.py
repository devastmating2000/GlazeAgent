"""Semantic code questions, answered by a language server.

The `code` skill searches text and parses Python. This asks the compiler's own
index: which definition does this name resolve to, every place it is used, what
type does this expression have, what calls this function. Those answers are
exact in every language that has a server, where the lexical versions are
guesses everywhere except Python.

Every tool takes a **symbol name**, never a line and column. The model should
not be computing zero-based UTF-16 offsets, and asking it to is how you get
answers about the wrong identifier. :meth:`LspClient.locate` resolves the name,
preferring what looks like its definition over the first textual hit.

``lsp.rename`` is where this pays for itself: the server decides which
occurrences are really the same symbol, and the resulting edits go through
:class:`~glaze.editing.ChangeSet`, so a semantic rename is previewable, atomic
and reversible like every other edit.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.types import Permission, RiskLevel
from glaze.core.utils.asyncio_utils import to_thread
from glaze.editing import ChangeSet, ChangeSetError, Edit, EditKind
from glaze.lsp import LspError, LspPool, describe_all, for_path, missing_hint
from glaze.skills.base import Skill, SkillManifest
from glaze.skills.context import SkillContext
from glaze.tools.base import Tool, ToolArgs, ToolContext


class _LspTool(Tool):
    tags = ("lsp", "code", "semantic", "development")
    permissions = frozenset({Permission.FILESYSTEM_READ})
    risk = RiskLevel.SAFE
    timeout = 120.0

    def __init__(self, pool: LspPool) -> None:
        super().__init__()
        self.pool = pool

    async def _client(self, ctx: ToolContext, path: str):
        resolved = ctx.resolve_path(path)
        if not await to_thread(resolved.is_file):
            raise ToolExecutionError(f"no such file: {resolved}")
        spec = for_path(resolved)
        if spec is None:
            raise ToolExecutionError(missing_hint(resolved))
        try:
            return await self.pool.for_path(resolved, spec), resolved
        except LspError as exc:
            raise ToolExecutionError(exc.message) from exc

    async def health(self) -> tuple[bool, str]:
        installed = [entry["name"] for entry in describe_all() if entry["installed"]]
        if not installed:
            return False, "no language server installed — see lsp.servers for options"
        return True, "servers: " + ", ".join(installed)


class DefinitionTool(_LspTool):
    name = "definition"
    description = (
        "Where a symbol is really defined, resolved by the language server "
        "rather than by searching for its name."
    )
    examples = ("where is this function defined?", "jump to the definition of that class")

    class Args(ToolArgs):
        path: str = Field(description="A file where the symbol is used or defined.")
        symbol: str = Field(description="The identifier to resolve.")
        occurrence: int = Field(default=1, ge=1)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        client, path = await self._client(ctx, args.path)
        try:
            position = await client.locate(path, args.symbol, occurrence=args.occurrence)
            locations = await client.definition(path, position)
        except LspError as exc:
            raise ToolExecutionError(exc.message) from exc
        if not locations:
            raise ToolExecutionError(
                f"{client.spec.name} could not resolve {args.symbol!r}. It may come from "
                "a dependency that is not installed, or the project may not be configured "
                "(clangd needs compile_commands.json)."
            )
        return {
            "symbol": args.symbol,
            "count": len(locations),
            "locations": [location.to_dict() for location in locations],
            "summary": "\n".join(location.render() for location in locations),
        }


class ReferencesTool(_LspTool):
    name = "references"
    description = (
        "Every place a symbol is used, across the project. The server "
        "distinguishes it from other symbols that share its name."
    )
    examples = ("who calls this?", "where is this variable used?", "is this dead code?")

    class Args(ToolArgs):
        path: str
        symbol: str
        occurrence: int = Field(default=1, ge=1)
        include_declaration: bool = True
        limit: int = Field(default=100, ge=1, le=1000)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        client, path = await self._client(ctx, args.path)
        try:
            position = await client.locate(path, args.symbol, occurrence=args.occurrence)
            locations = await client.references(
                path, position, include_declaration=args.include_declaration
            )
        except LspError as exc:
            raise ToolExecutionError(exc.message) from exc

        shown = locations[: args.limit]
        by_file: dict[str, int] = {}
        for location in locations:
            by_file[str(location.path)] = by_file.get(str(location.path), 0) + 1
        return {
            "symbol": args.symbol,
            "count": len(locations),
            "files": len(by_file),
            "locations": [location.to_dict() for location in shown],
            "summary": (
                f"{len(locations)} reference(s) in {len(by_file)} file(s)\n\n"
                + "\n".join(location.render() for location in shown)
            )
            if locations
            else f"No references to {args.symbol!r} — nothing uses it.",
        }


class TypeTool(_LspTool):
    name = "type"
    description = (
        "The resolved type, signature and documentation of a symbol — what the "
        "compiler thinks it is, not what its name suggests."
    )
    examples = ("what type is this?", "what does this function return?")

    class Args(ToolArgs):
        path: str
        symbol: str
        occurrence: int = Field(default=1, ge=1)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        client, path = await self._client(ctx, args.path)
        try:
            position = await client.locate(path, args.symbol, occurrence=args.occurrence)
            text = await client.hover(path, position)
        except LspError as exc:
            raise ToolExecutionError(exc.message) from exc
        if not text:
            raise ToolExecutionError(
                f"{client.spec.name} has no type information for {args.symbol!r} here"
            )
        return {"symbol": args.symbol, "info": text, "summary": text}


class SymbolsTool(_LspTool):
    name = "symbols"
    description = (
        "The symbols in a file as an outline, or a search for a symbol across "
        "the whole project by name."
    )
    examples = ("what's in this file?", "find the class called Parser")

    class Args(ToolArgs):
        path: str = Field(description="File to outline, or any file in the project when querying.")
        query: str = Field(
            default="",
            description="Search the whole workspace for this name instead of outlining the file.",
        )
        limit: int = Field(default=200, ge=1, le=2000)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        client, path = await self._client(ctx, args.path)
        try:
            symbols = (
                await client.workspace_symbols(args.query)
                if args.query
                else await client.document_symbols(path)
            )
        except LspError as exc:
            raise ToolExecutionError(exc.message) from exc

        shown = symbols[: args.limit]
        return {
            "scope": "workspace" if args.query else str(path),
            "count": len(symbols),
            "symbols": [symbol.to_dict() for symbol in shown],
            "summary": "\n".join(
                f"{symbol.kind:<14} {symbol.name}"
                + (f"  ({symbol.path.name}:{symbol.human_line})" if args.query else "")
                for symbol in shown
            )
            or "No symbols found.",
        }


class DiagnosticsTool(_LspTool):
    name = "diagnostics"
    description = (
        "Errors and warnings the language server sees in a file — the same ones "
        "an editor would underline, without running a build."
    )
    examples = ("what's wrong with this file?", "are there any errors here?")

    class Args(ToolArgs):
        path: str
        severity: str = Field(default="all", pattern="^(all|error|warning)$")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        client, path = await self._client(ctx, args.path)
        try:
            found = await client.diagnostics(path)
        except LspError as exc:
            raise ToolExecutionError(exc.message) from exc
        if args.severity != "all":
            found = [item for item in found if item["severity"] == args.severity]
        return {
            "path": str(path),
            "count": len(found),
            "diagnostics": found,
            "summary": "\n".join(
                f"{item['severity']:<8} line {item['line']}: {item['message']}"
                + (f" [{item['code']}]" if item["code"] else "")
                for item in found
            )
            or f"{path.name} is clean — {client.spec.name} reports nothing.",
        }


class CallersTool(_LspTool):
    name = "callers"
    description = (
        "The call hierarchy around a function: what calls it, or what it calls. "
        "Resolved semantically, so it survives overloading."
    )
    examples = ("what calls this function?", "what does this function call?")

    class Args(ToolArgs):
        path: str
        symbol: str
        direction: str = Field(default="incoming", pattern="^(incoming|outgoing)$")
        occurrence: int = Field(default=1, ge=1)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        client, path = await self._client(ctx, args.path)
        try:
            position = await client.locate(path, args.symbol, occurrence=args.occurrence)
            locations = await client.call_hierarchy(
                path, position, outgoing=args.direction == "outgoing"
            )
        except LspError as exc:
            raise ToolExecutionError(exc.message) from exc
        verb = "calls" if args.direction == "outgoing" else "is called by"
        return {
            "symbol": args.symbol,
            "direction": args.direction,
            "count": len(locations),
            "locations": [location.to_dict() for location in locations],
            "summary": f"{args.symbol} {verb}:\n"
            + ("\n".join(f"  {location.render()}" for location in locations) or "  (nothing)"),
        }


class RenameTool(_LspTool):
    name = "rename"
    description = (
        "Rename a symbol everywhere it is really used. The language server picks "
        "the occurrences, so same-named symbols elsewhere are left alone."
    )
    risk = RiskLevel.HIGH
    permissions = frozenset({Permission.FILESYSTEM_READ, Permission.FILESYSTEM_WRITE})
    parallel_safe = False
    timeout = 300.0
    examples = ("rename this function properly", "rename this variable everywhere")

    class Args(ToolArgs):
        path: str
        symbol: str = Field(description="The identifier to rename.")
        new_name: str = Field(min_length=1)
        occurrence: int = Field(default=1, ge=1)
        preview_only: bool = Field(
            default=True, description="Show the diff without writing. Set false to apply."
        )

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        client, path = await self._client(ctx, args.path)
        try:
            position = await client.locate(path, args.symbol, occurrence=args.occurrence)
            plan = await client.rename(path, position, args.new_name)
        except LspError as exc:
            raise ToolExecutionError(exc.message) from exc

        label = f"rename {args.symbol} → {args.new_name}"
        changeset = ChangeSet(label, workspace=ctx.workspace, journal=ctx.journal)
        edits = 0
        for file_path, text_edits in plan.items():
            original = await to_thread(_read, Path(file_path))
            updated = _apply_text_edits(original, text_edits)
            if updated == original:
                continue
            edits += len(text_edits)
            changeset.add(
                Edit(
                    path=file_path,
                    kind=EditKind.REPLACE,
                    anchor=original,
                    content=updated,
                )
            )

        if not len(changeset):
            raise ToolExecutionError(
                f"{client.spec.name} returned a rename plan that changes nothing"
            )

        if args.preview_only:
            preview = await changeset.preview()
            return {
                **preview.to_dict(),
                "occurrences": edits,
                "summary": (
                    f"{edits} occurrence(s) across {len(plan)} file(s), chosen by "
                    f"{client.spec.name}. Nothing written — set preview_only=false "
                    "to apply.\n\n" + preview.render()
                ),
            }

        try:
            applied = await changeset.apply(verify=True)
        except ChangeSetError as exc:
            raise ToolExecutionError(exc.message) from exc
        for file_path in plan:
            await client.refresh(file_path)
        return {
            **applied.to_dict(),
            "occurrences": edits,
            "summary": f"Renamed {edits} occurrence(s).\n" + applied.render(),
        }


class ServersTool(_LspTool):
    name = "servers"
    description = (
        "Which language servers are installed, which languages they cover, and "
        "how to install the missing ones."
    )
    permissions = frozenset()
    examples = ("can you analyse C++ semantically?", "what language servers do I have?")

    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> dict[str, Any]:
        entries = describe_all()
        running = [
            {"server": client.spec.name, "root": str(client.root)} for client in self.pool.active
        ]
        lines = [
            f"{'yes' if entry['installed'] else ' no'}  {entry['name']:<28} "
            f"{', '.join(entry['languages'])}"
            + ("" if entry["installed"] else f"   → {entry['install']}")
            for entry in entries
        ]
        if running:
            lines.append("")
            lines.append("Running now:")
            lines += [f"  {entry['server']} at {entry['root']}" for entry in running]
        return {
            "servers": entries,
            "installed": sum(1 for entry in entries if entry["installed"]),
            "running": running,
            "summary": "\n".join(lines),
        }


def _apply_text_edits(text: str, edits: Sequence[dict[str, Any]]) -> str:
    """Apply the protocol's range-based edits to a document.

    Applied last-first: every edit's range refers to the *original* document, so
    editing forwards would invalidate every range after the first change.
    """
    lines = text.splitlines(keepends=True)
    offsets, position = [], 0
    for line in lines:
        offsets.append(position)
        position += len(line)
    offsets.append(position)

    def _offset(point: dict[str, Any]) -> int:
        line = min(int(point.get("line", 0)), len(offsets) - 1)
        return min(offsets[line] + int(point.get("character", 0)), len(text))

    ordered = sorted(
        edits,
        key=lambda edit: _offset(edit.get("range", {}).get("start", {})),
        reverse=True,
    )
    result = text
    for edit in ordered:
        span = edit.get("range", {})
        start, end = _offset(span.get("start", {})), _offset(span.get("end", {}))
        result = result[:start] + edit.get("newText", "") + result[end:]
    return result


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


class LspSkill(Skill):
    """Semantic code navigation and refactoring via language servers."""

    def __init__(self) -> None:
        super().__init__()
        self._pool: LspPool | None = None

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="lsp",
            description="Resolve definitions, references, types, call hierarchies "
            "and renames using the project's language server.",
            version="1.0.0",
            permissions=frozenset({Permission.FILESYSTEM_READ}),
            examples=(
                "where is this defined?",
                "who calls this function?",
                "what type is this variable?",
                "rename this symbol everywhere",
            ),
            tags=("code", "semantic", "refactor", "development"),
            builtin=True,
        )

    async def setup(self, ctx: SkillContext) -> None:
        await super().setup(ctx)
        workspace = Path(ctx.config.paths.workspace) if ctx.config is not None else None
        self._pool = LspPool(workspace=workspace)

    async def teardown(self) -> None:
        if self._pool is not None:
            await self._pool.shutdown()

    def build_tools(self) -> Sequence[Tool]:
        assert self._pool is not None  # noqa: S101 - setup() always runs first
        pool = self._pool
        return [
            DefinitionTool(pool),
            ReferencesTool(pool),
            TypeTool(pool),
            SymbolsTool(pool),
            DiagnosticsTool(pool),
            CallersTool(pool),
            RenameTool(pool),
            ServersTool(pool),
        ]

    async def health(self) -> tuple[bool, str]:
        installed = [entry["name"] for entry in describe_all() if entry["installed"]]
        if not installed:
            return False, "no language server installed — lsp tools will explain what to install"
        return True, "servers available: " + ", ".join(installed)


SKILL = LspSkill()

__all__ = ["SKILL", "LspSkill"]
