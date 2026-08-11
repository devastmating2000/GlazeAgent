"""File analysis: comparing, deduplicating, watching, and reading spreadsheets.

The `filesystem` skill does the verbs — read, write, move, delete. This does the
questions people actually ask about a folder full of files: which of these are
the same, what changed, what is taking up all the space, what is in this
spreadsheet.

Duplicate detection hashes in two passes — size first, then content — because
hashing every file in a photo library to find that none of them match is a waste
of several minutes. Files of a unique size cannot be duplicates, and that
eliminates most of them for free.
"""

from __future__ import annotations

import difflib
import filecmp
import hashlib
import os
import time
from collections import defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.optional import require
from glaze.core.types import Permission, RiskLevel
from glaze.core.utils.asyncio_utils import to_thread
from glaze.core.utils.text import truncate
from glaze.skills.base import Skill, SkillManifest
from glaze.tools.base import Tool, ToolArgs, ToolContext

#: Directories never worth walking: build output and version-control internals.
SKIP_DIRS = frozenset(
    {
        ".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv",
        ".tox", ".mypy_cache", ".pytest_cache", ".ruff_cache", "dist", "build",
        ".next", "target", ".gradle", ".idea", ".DS_Store",
    }
)

_HASH_CHUNK = 1 << 20  # 1 MiB


class _FilesTool(Tool):
    tags = ("files", "analysis")
    permissions = frozenset({Permission.FILESYSTEM_READ})
    risk = RiskLevel.SAFE


def _walk(root: Path, *, include_hidden: bool = False) -> Iterator[Path]:
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = [
            d for d in dirnames if d not in SKIP_DIRS and (include_hidden or not d.startswith("."))
        ]
        for filename in filenames:
            if not include_hidden and filename.startswith("."):
                continue
            yield Path(dirpath) / filename


def _hash_file(path: Path, *, limit: int | None = None) -> str:
    digest = hashlib.blake2b(digest_size=16)
    read = 0
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK):
            digest.update(chunk)
            read += len(chunk)
            if limit is not None and read >= limit:
                break
    return digest.hexdigest()


class CompareFilesTool(_FilesTool):
    name = "compare"
    description = (
        "Compare two files and show what differs, as a unified diff for text or "
        "a byte-level report for binaries."
    )
    examples = ("what changed between these two files?", "are these two configs the same?")

    class Args(ToolArgs):
        left: str
        right: str
        context_lines: int = Field(default=3, ge=0, le=20)
        max_lines: int = Field(default=200, ge=10, le=2000)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        left, right = ctx.resolve_path(args.left), ctx.resolve_path(args.right)
        for path in (left, right):
            if not await to_thread(path.is_file):
                raise ToolExecutionError(f"not a file: {path}")

        identical = await to_thread(filecmp.cmp, left, right, shallow=False)
        if identical:
            return {
                "identical": True,
                "left": str(left),
                "right": str(right),
                "summary": "The two files are byte-for-byte identical.",
            }

        def _diff() -> dict[str, Any]:
            try:
                left_lines = left.read_text(encoding="utf-8").splitlines(keepends=True)
                right_lines = right.read_text(encoding="utf-8").splitlines(keepends=True)
            except (UnicodeDecodeError, ValueError):
                return _binary_report(left, right)
            lines = list(
                difflib.unified_diff(
                    left_lines,
                    right_lines,
                    fromfile=str(left),
                    tofile=str(right),
                    n=args.context_lines,
                )
            )
            added = sum(1 for line in lines if line.startswith("+") and not line.startswith("+++"))
            removed = sum(1 for line in lines if line.startswith("-") and not line.startswith("---"))
            body = "".join(lines[: args.max_lines])
            if len(lines) > args.max_lines:
                body += f"\n... {len(lines) - args.max_lines} more diff lines"
            return {
                "kind": "text",
                "added_lines": added,
                "removed_lines": removed,
                "diff": body,
                "summary": f"{added} line(s) added, {removed} removed:\n{body}",
            }

        payload = await to_thread(_diff)
        return {"identical": False, "left": str(left), "right": str(right), **payload}


def _binary_report(left: Path, right: Path) -> dict[str, Any]:
    """Where two binaries first diverge, and by how much."""
    left_size, right_size = left.stat().st_size, right.stat().st_size
    first_difference = None
    differing = 0
    with left.open("rb") as lhs, right.open("rb") as rhs:
        offset = 0
        while True:
            a, b = lhs.read(_HASH_CHUNK), rhs.read(_HASH_CHUNK)
            if not a and not b:
                break
            for index in range(max(len(a), len(b))):
                byte_a = a[index] if index < len(a) else None
                byte_b = b[index] if index < len(b) else None
                if byte_a != byte_b:
                    differing += 1
                    if first_difference is None:
                        first_difference = offset + index
            offset += max(len(a), len(b))
    return {
        "kind": "binary",
        "left_size": left_size,
        "right_size": right_size,
        "first_difference_offset": first_difference,
        "differing_bytes": differing,
        "summary": (
            f"Binary files differ: {differing} byte(s), first at offset "
            f"0x{first_difference:x}. Sizes {left_size} vs {right_size}."
            if first_difference is not None
            else f"Binary files differ in length only ({left_size} vs {right_size})."
        ),
    }


class FindDuplicatesTool(_FilesTool):
    name = "duplicates"
    description = (
        "Find files with identical content in a folder tree, grouped so you can "
        "see which copy to keep. Compares size first, then content hash."
    )
    timeout = 300.0
    examples = ("find duplicate photos in my pictures folder", "what files are duplicated here?")

    class Args(ToolArgs):
        directory: str = Field(default=".")
        min_size: int = Field(default=1, ge=0, description="Ignore files smaller than this (bytes).")
        include_hidden: bool = False
        limit: int = Field(default=50, ge=1, le=500, description="Maximum duplicate groups to report.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        root = ctx.resolve_path(args.directory)
        if not await to_thread(root.is_dir):
            raise ToolExecutionError(f"not a directory: {root}")

        def _scan() -> dict[str, Any]:
            by_size: dict[int, list[Path]] = defaultdict(list)
            scanned = 0
            for path in _walk(root, include_hidden=args.include_hidden):
                try:
                    size = path.stat().st_size
                except OSError:
                    continue
                if size < args.min_size:
                    continue
                by_size[size].append(path)
                scanned += 1

            groups: list[dict[str, Any]] = []
            wasted = 0
            # Only sizes shared by two or more files can contain duplicates —
            # everything else is eliminated without reading a single byte.
            for size, candidates in by_size.items():
                if len(candidates) < 2:
                    continue
                by_hash: dict[str, list[Path]] = defaultdict(list)
                for path in candidates:
                    try:
                        by_hash[_hash_file(path)].append(path)
                    except OSError:
                        continue
                for digest, paths in by_hash.items():
                    if len(paths) < 2:
                        continue
                    wasted += size * (len(paths) - 1)
                    groups.append(
                        {
                            "hash": digest,
                            "size": size,
                            "count": len(paths),
                            "paths": [str(p) for p in sorted(paths)],
                        }
                    )
            groups.sort(key=lambda g: g["size"] * (g["count"] - 1), reverse=True)
            return {"scanned": scanned, "groups": groups, "wasted_bytes": wasted}

        found = await to_thread(_scan)
        shown = found["groups"][: args.limit]
        return {
            "directory": str(root),
            "files_scanned": found["scanned"],
            "duplicate_groups": len(found["groups"]),
            "wasted_bytes": found["wasted_bytes"],
            "groups": shown,
            "summary": "\n\n".join(
                f"{group['count']} copies of {_human(group['size'])}:\n"
                + "\n".join(f"  {path}" for path in group["paths"])
                for group in shown
            )
            or "No duplicate files found.",
        }


class DirectorySizeTool(_FilesTool):
    name = "disk_usage"
    description = (
        "What is taking up the space in a folder: total size, the largest files, "
        "and the biggest sub-directories."
    )
    timeout = 300.0
    examples = ("what's using all my disk space?", "how big is my downloads folder?")

    class Args(ToolArgs):
        directory: str = Field(default=".")
        top: int = Field(default=15, ge=1, le=100)
        include_hidden: bool = False

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        root = ctx.resolve_path(args.directory)
        if not await to_thread(root.is_dir):
            raise ToolExecutionError(f"not a directory: {root}")

        def _measure() -> dict[str, Any]:
            files: list[tuple[int, Path]] = []
            per_dir: dict[Path, int] = defaultdict(int)
            total = 0
            for path in _walk(root, include_hidden=args.include_hidden):
                try:
                    size = path.stat().st_size
                except OSError:
                    continue
                total += size
                files.append((size, path))
                # Charge every byte to each ancestor, so a deep tree still shows
                # which top-level folder is responsible.
                for parent in path.parents:
                    per_dir[parent] += size
                    if parent == root:
                        break
            files.sort(reverse=True)
            directories = sorted(
                ((size, path) for path, size in per_dir.items() if path != root),
                reverse=True,
            )
            return {
                "total": total,
                "count": len(files),
                "largest_files": [
                    {"path": str(path), "size": size} for size, path in files[: args.top]
                ],
                "largest_directories": [
                    {"path": str(path), "size": size} for size, path in directories[: args.top]
                ],
            }

        measured = await to_thread(_measure)
        lines = [f"Total: {_human(measured['total'])} across {measured['count']} files", ""]
        lines.append("Largest files:")
        lines += [
            f"  {_human(entry['size']):>9}  {entry['path']}" for entry in measured["largest_files"]
        ]
        if measured["largest_directories"]:
            lines.append("")
            lines.append("Largest directories:")
            lines += [
                f"  {_human(entry['size']):>9}  {entry['path']}"
                for entry in measured["largest_directories"]
            ]
        return {"directory": str(root), **measured, "summary": "\n".join(lines)}


class WatchDirectoryTool(_FilesTool):
    name = "watch"
    description = (
        "Watch a folder for a while and report what was created, modified or "
        "deleted. Useful for finding out where an application writes its files."
    )
    risk = RiskLevel.LOW
    timeout = 360.0
    examples = ("what files does this program write?", "watch my downloads folder")

    class Args(ToolArgs):
        directory: str = Field(default=".")
        seconds: float = Field(default=10.0, gt=0, le=300)
        include_hidden: bool = False

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        root = ctx.resolve_path(args.directory)
        if not await to_thread(root.is_dir):
            raise ToolExecutionError(f"not a directory: {root}")

        def _snapshot() -> dict[str, float]:
            snapshot: dict[str, float] = {}
            for path in _walk(root, include_hidden=args.include_hidden):
                try:
                    snapshot[str(path)] = path.stat().st_mtime
                except OSError:
                    continue
            return snapshot

        before = await to_thread(_snapshot)
        deadline = time.monotonic() + args.seconds
        while time.monotonic() < deadline:
            if ctx.cancelled:
                break
            await _sleep(min(0.5, deadline - time.monotonic()))
        after = await to_thread(_snapshot)

        created = sorted(set(after) - set(before))
        deleted = sorted(set(before) - set(after))
        modified = sorted(p for p in set(before) & set(after) if before[p] != after[p])

        lines = []
        for label, paths in (("created", created), ("modified", modified), ("deleted", deleted)):
            for path in paths[:40]:
                lines.append(f"{label:<9} {path}")
        return {
            "directory": str(root),
            "watched_seconds": args.seconds,
            "created": created,
            "modified": modified,
            "deleted": deleted,
            "summary": "\n".join(lines)
            or f"Nothing changed in {root} during {args.seconds:g}s.",
        }


class ReadSpreadsheetTool(_FilesTool):
    name = "read_spreadsheet"
    description = (
        "Read an Excel workbook (.xlsx/.xlsm): its sheets, and the rows of one of "
        "them as structured data."
    )
    examples = ("what's in this spreadsheet?", "read the budget sheet")

    class Args(ToolArgs):
        path: str
        sheet: str = Field(default="", description="Sheet name; empty reads the first one.")
        max_rows: int = Field(default=100, ge=1, le=5000)
        header_row: bool = Field(default=True, description="Treat the first row as column names.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        openpyxl = require(
            "openpyxl", feature="reading Excel workbooks", extra="documents"
        )
        path = ctx.resolve_path(args.path)
        if not await to_thread(path.is_file):
            raise ToolExecutionError(f"no such file: {path}")

        def _read() -> dict[str, Any]:
            # read_only + data_only: we want the values, not the formulas, and we
            # do not want the whole workbook resident in memory.
            book = openpyxl.load_workbook(path, read_only=True, data_only=True)
            try:
                names = list(book.sheetnames)
                if args.sheet and args.sheet not in names:
                    raise ToolExecutionError(
                        f"no sheet named {args.sheet!r} — this workbook has: {', '.join(names)}"
                    )
                sheet = book[args.sheet] if args.sheet else book[names[0]]
                rows = []
                for index, row in enumerate(sheet.iter_rows(values_only=True)):
                    if index >= args.max_rows + (1 if args.header_row else 0):
                        break
                    rows.append(list(row))
                headers: list[str] = []
                if args.header_row and rows:
                    headers = [str(cell) if cell is not None else f"col{i}" for i, cell in enumerate(rows[0])]
                    rows = rows[1:]
                records = (
                    [dict(zip(headers, row, strict=False)) for row in rows] if headers else rows
                )
                return {
                    "sheets": names,
                    "sheet": sheet.title,
                    "columns": headers,
                    "row_count": len(records),
                    "rows": records,
                }
            finally:
                book.close()

        data = await to_thread(_read)
        preview = "\n".join(
            " | ".join(truncate(str(value), 24) for value in (row.values() if isinstance(row, dict) else row))
            for row in data["rows"][:20]
        )
        header_line = " | ".join(data["columns"]) if data["columns"] else ""
        return {
            "path": str(path),
            **data,
            "summary": f"{data['sheet']} ({data['row_count']} rows)\n{header_line}\n{preview}".strip(),
        }


class FileHashTool(_FilesTool):
    name = "hash"
    description = (
        "Compute a checksum for a file — to verify a download, or to tell whether "
        "two copies really are the same."
    )
    examples = ("what's the sha256 of this file?",)

    class Args(ToolArgs):
        path: str
        algorithm: str = Field(default="sha256", pattern="^(md5|sha1|sha256|sha512|blake2b)$")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        path = ctx.resolve_path(args.path)
        if not await to_thread(path.is_file):
            raise ToolExecutionError(f"no such file: {path}")

        def _digest() -> tuple[str, int]:
            hasher = hashlib.new(args.algorithm)
            size = 0
            with path.open("rb") as handle:
                while chunk := handle.read(_HASH_CHUNK):
                    hasher.update(chunk)
                    size += len(chunk)
            return hasher.hexdigest(), size

        digest, size = await to_thread(_digest)
        return {
            "path": str(path),
            "algorithm": args.algorithm,
            "hash": digest,
            "size": size,
            "summary": f"{args.algorithm}({path.name}) = {digest}",
        }


class RecentFilesTool(_FilesTool):
    name = "recent"
    description = "Files changed most recently in a folder — what was I just working on?"
    examples = ("what did I edit today?", "show me recently changed files")

    class Args(ToolArgs):
        directory: str = Field(default=".")
        hours: float = Field(default=24.0, gt=0, le=8760)
        limit: int = Field(default=30, ge=1, le=300)
        include_hidden: bool = False

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        root = ctx.resolve_path(args.directory)
        if not await to_thread(root.is_dir):
            raise ToolExecutionError(f"not a directory: {root}")
        cutoff = time.time() - args.hours * 3600

        def _find() -> list[dict[str, Any]]:
            found = []
            for path in _walk(root, include_hidden=args.include_hidden):
                try:
                    stat = path.stat()
                except OSError:
                    continue
                if stat.st_mtime >= cutoff:
                    found.append(
                        {
                            "path": str(path),
                            "size": stat.st_size,
                            "modified": time.strftime(
                                "%Y-%m-%d %H:%M", time.localtime(stat.st_mtime)
                            ),
                            "_mtime": stat.st_mtime,
                        }
                    )
            found.sort(key=lambda entry: entry["_mtime"], reverse=True)
            for entry in found:
                entry.pop("_mtime")
            return found

        files = await to_thread(_find)
        shown = files[: args.limit]
        return {
            "directory": str(root),
            "count": len(files),
            "files": shown,
            "summary": "\n".join(f"{f['modified']}  {f['path']}" for f in shown)
            or f"Nothing changed in the last {args.hours:g} hours.",
        }


class TreeTool(_FilesTool):
    name = "tree"
    description = "Show a folder's structure as an indented tree, depth-limited."
    examples = ("show me the project structure",)

    class Args(ToolArgs):
        directory: str = Field(default=".")
        max_depth: int = Field(default=3, ge=1, le=10)
        include_hidden: bool = False
        limit: int = Field(default=200, ge=10, le=2000)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        root = ctx.resolve_path(args.directory)
        if not await to_thread(root.is_dir):
            raise ToolExecutionError(f"not a directory: {root}")

        def _render() -> tuple[list[str], int]:
            lines: list[str] = [str(root)]
            count = 0

            def walk(directory: Path, prefix: str, depth: int) -> None:
                nonlocal count
                if depth > args.max_depth or count >= args.limit:
                    return
                try:
                    entries = sorted(
                        directory.iterdir(), key=lambda p: (p.is_file(), p.name.lower())
                    )
                except OSError:
                    return
                entries = [
                    e
                    for e in entries
                    if e.name not in SKIP_DIRS and (args.include_hidden or not e.name.startswith("."))
                ]
                for index, entry in enumerate(entries):
                    if count >= args.limit:
                        lines.append(f"{prefix}└── … (truncated)")
                        return
                    last = index == len(entries) - 1
                    lines.append(f"{prefix}{'└── ' if last else '├── '}{entry.name}")
                    count += 1
                    if entry.is_dir():
                        walk(entry, prefix + ("    " if last else "│   "), depth + 1)

            walk(root, "", 1)
            return lines, count

        lines, count = await to_thread(_render)
        return {"directory": str(root), "entries": count, "summary": "\n".join(lines)}


async def _sleep(seconds: float) -> None:
    import asyncio

    await asyncio.sleep(max(0.0, seconds))


def _human(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{int(value)}{unit}" if unit == "B" else f"{value:.1f}{unit}"
        value /= 1024
    return f"{value:.1f}TB"


class FilesSkill(Skill):
    """Compare, deduplicate, measure, watch and read files."""

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="files",
            description="Compare files, find duplicates, measure disk usage, watch "
            "for changes and read spreadsheets.",
            version="1.0.0",
            permissions=frozenset({Permission.FILESYSTEM_READ}),
            examples=(
                "find duplicate files in my downloads",
                "what's using all my disk space?",
                "what changed between these two configs?",
            ),
            tags=("files", "analysis"),
            builtin=True,
        )

    def build_tools(self) -> Sequence[Tool]:
        return [
            CompareFilesTool(),
            FindDuplicatesTool(),
            DirectorySizeTool(),
            RecentFilesTool(),
            TreeTool(),
            WatchDirectoryTool(),
            FileHashTool(),
            ReadSpreadsheetTool(),
        ]


SKILL = FilesSkill()

__all__ = ["SKILL", "SKIP_DIRS", "FilesSkill"]
