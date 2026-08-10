"""Filesystem access: read, write, search, organise, compress.

Every path passes through :meth:`ToolContext.resolve_path` and then the safety
policy's sandbox check, so a model that asks for ``/etc/shadow`` gets a denial
it can reason about rather than a traceback — or worse, the file.
"""

from __future__ import annotations

import fnmatch
import os
import re
import shutil
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.types import Permission, RiskLevel
from glaze.core.utils.asyncio_utils import to_thread
from glaze.core.utils.timing import humanize_bytes
from glaze.skills.base import Skill, SkillManifest
from glaze.tools.base import Tool, ToolArgs, ToolContext

MAX_READ_BYTES = 2_000_000
TEXT_SUFFIXES = {
    ".txt", ".md", ".rst", ".py", ".js", ".ts", ".tsx", ".jsx", ".json", ".yaml", ".yml",
    ".toml", ".ini", ".cfg", ".conf", ".sh", ".bash", ".zsh", ".fish", ".html", ".css",
    ".scss", ".xml", ".csv", ".tsv", ".sql", ".java", ".c", ".h", ".cpp", ".hpp", ".rs",
    ".go", ".rb", ".php", ".lua", ".swift", ".kt", ".env", ".gitignore", ".log",
}


def _stat_dict(path: Path) -> dict[str, Any]:
    info = path.stat()
    from datetime import UTC, datetime

    return {
        "path": str(path),
        "name": path.name,
        "type": "directory" if path.is_dir() else "file",
        "size": info.st_size,
        "size_human": humanize_bytes(info.st_size),
        "modified": datetime.fromtimestamp(info.st_mtime, UTC).isoformat(),
        "suffix": path.suffix,
    }


class ReadFileTool(Tool):
    name = "read_file"
    description = (
        "Read a text file. Supports reading a line range for large files. "
        "Returns the content plus line count."
    )
    permissions = frozenset({Permission.FILESYSTEM_READ})
    risk = RiskLevel.SAFE
    examples = ("read ~/notes/todo.md", "show me the first 50 lines of the log")

    class Args(ToolArgs):
        path: str = Field(description="File to read.")
        start_line: int = Field(default=1, ge=1, description="1-indexed first line.")
        max_lines: int | None = Field(
            default=None, ge=1, description="Stop after this many lines."
        )
        encoding: str = "utf-8"

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        path = ctx.resolve_path(args.path)
        if not path.exists():
            raise ToolExecutionError(f"{path} does not exist")
        if path.is_dir():
            raise ToolExecutionError(f"{path} is a directory — use filesystem.list_directory")
        size = path.stat().st_size
        if size > MAX_READ_BYTES and args.max_lines is None:
            raise ToolExecutionError(
                f"{path} is {humanize_bytes(size)}; pass max_lines to read part of it"
            )

        def _read() -> tuple[list[str], int]:
            with path.open("r", encoding=args.encoding, errors="replace") as handle:
                all_lines = handle.readlines()
            start = args.start_line - 1
            end = start + args.max_lines if args.max_lines else None
            return all_lines[start:end], len(all_lines)

        lines, total = await to_thread(_read)
        return {
            "path": str(path),
            "content": "".join(lines),
            "lines_returned": len(lines),
            "total_lines": total,
            "truncated": len(lines) < total,
        }


class WriteFileTool(Tool):
    name = "write_file"
    description = (
        "Write text to a file, creating parent directories as needed. "
        "Overwrites unless append=true."
    )
    permissions = frozenset({Permission.FILESYSTEM_WRITE})
    risk = RiskLevel.MEDIUM
    parallel_safe = False

    class Args(ToolArgs):
        path: str
        content: str
        append: bool = False
        encoding: str = "utf-8"

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        path = ctx.resolve_path(args.path)
        existed = path.exists()

        def _write() -> int:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a" if args.append else "w", encoding=args.encoding) as handle:
                return handle.write(args.content)

        written = await to_thread(_write)
        return {
            "path": str(path),
            "bytes_written": written,
            "created": not existed,
            "summary": f"{'Appended to' if args.append else 'Wrote'} {path} ({written} chars).",
        }


class ListDirectoryTool(Tool):
    name = "list_directory"
    description = "List the contents of a directory, optionally filtered by glob pattern."
    permissions = frozenset({Permission.FILESYSTEM_READ})
    risk = RiskLevel.SAFE

    class Args(ToolArgs):
        path: str = Field(default=".", description="Directory to list.")
        pattern: str = Field(default="*", description="Glob filter, e.g. '*.pdf'.")
        include_hidden: bool = False
        recursive: bool = False
        limit: int = Field(default=200, ge=1, le=2000)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        path = ctx.resolve_path(args.path)
        if not path.is_dir():
            raise ToolExecutionError(f"{path} is not a directory")

        def _list() -> list[dict[str, Any]]:
            iterator = path.rglob(args.pattern) if args.recursive else path.glob(args.pattern)
            entries: list[dict[str, Any]] = []
            for entry in iterator:
                if not args.include_hidden and any(
                    part.startswith(".") for part in entry.relative_to(path).parts
                ):
                    continue
                try:
                    entries.append(_stat_dict(entry))
                except OSError:
                    continue
                if len(entries) >= args.limit:
                    break
            return sorted(entries, key=lambda e: (e["type"] != "directory", e["name"].lower()))

        entries = await to_thread(_list)
        return {"path": str(path), "count": len(entries), "entries": entries}


class SearchFilesTool(Tool):
    name = "search"
    description = (
        "Find files by name pattern and/or search their contents for text. "
        "Use this before guessing where a file lives."
    )
    permissions = frozenset({Permission.FILESYSTEM_READ})
    risk = RiskLevel.SAFE
    examples = ("find my tax pdf", "which file contains 'API_KEY'?")

    class Args(ToolArgs):
        directory: str = Field(default=".", description="Root of the search.")
        name_pattern: str = Field(default="*", description="Glob matched against file names.")
        contains: str | None = Field(default=None, description="Text or regex to find inside files.")
        regex: bool = Field(default=False, description="Treat `contains` as a regular expression.")
        max_results: int = Field(default=50, ge=1, le=500)
        max_depth: int = Field(default=8, ge=1, le=32)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        root = ctx.resolve_path(args.directory)
        if not root.is_dir():
            raise ToolExecutionError(f"{root} is not a directory")
        needle = args.contains
        pattern = re.compile(needle, re.IGNORECASE) if (needle and args.regex) else None

        def _search() -> list[dict[str, Any]]:
            results: list[dict[str, Any]] = []
            root_depth = len(root.parts)
            for dirpath, dirnames, filenames in os.walk(root):
                current = Path(dirpath)
                if len(current.parts) - root_depth >= args.max_depth:
                    dirnames.clear()
                # Skip the usual noise: VCS metadata, virtualenvs, caches.
                dirnames[:] = [
                    d for d in dirnames
                    if not d.startswith(".") and d not in {"node_modules", "__pycache__", "venv", ".venv"}
                ]
                for filename in filenames:
                    if not fnmatch.fnmatch(filename, args.name_pattern):
                        continue
                    file_path = current / filename
                    if needle is None:
                        results.append(_stat_dict(file_path))
                    else:
                        match = _find_in_file(file_path, needle, pattern)
                        if match is not None:
                            entry = _stat_dict(file_path)
                            entry["match"] = match
                            results.append(entry)
                    if len(results) >= args.max_results:
                        return results
            return results

        results = await to_thread(_search)
        return {"root": str(root), "count": len(results), "results": results}


class FileOperationTool(Tool):
    name = "move"
    description = "Move or rename a file or directory."
    permissions = frozenset({Permission.FILESYSTEM_WRITE})
    risk = RiskLevel.MEDIUM
    parallel_safe = False

    class Args(ToolArgs):
        source: str
        destination: str
        overwrite: bool = False

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, str]:
        source = ctx.resolve_path(args.source)
        destination = ctx.resolve_path(args.destination)
        if not source.exists():
            raise ToolExecutionError(f"{source} does not exist")
        if destination.is_dir():
            destination = destination / source.name
        if destination.exists() and not args.overwrite:
            raise ToolExecutionError(f"{destination} already exists (pass overwrite=true to replace)")

        def _move() -> None:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(destination))

        await to_thread(_move)
        return {"source": str(source), "destination": str(destination), "summary": f"Moved to {destination}."}


class CopyTool(Tool):
    name = "copy"
    description = "Copy a file or directory."
    permissions = frozenset({Permission.FILESYSTEM_WRITE})
    risk = RiskLevel.MEDIUM

    class Args(ToolArgs):
        source: str
        destination: str
        overwrite: bool = False

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, str]:
        source = ctx.resolve_path(args.source)
        destination = ctx.resolve_path(args.destination)
        if not source.exists():
            raise ToolExecutionError(f"{source} does not exist")
        if destination.is_dir() and source.is_file():
            destination = destination / source.name
        if destination.exists() and not args.overwrite:
            raise ToolExecutionError(f"{destination} already exists")

        def _copy() -> None:
            destination.parent.mkdir(parents=True, exist_ok=True)
            if source.is_dir():
                shutil.copytree(source, destination, dirs_exist_ok=args.overwrite)
            else:
                shutil.copy2(source, destination)

        await to_thread(_copy)
        return {"source": str(source), "destination": str(destination), "summary": f"Copied to {destination}."}


class DeleteTool(Tool):
    name = "delete"
    description = (
        "Delete a file or directory. Moves to the system trash when available, "
        "otherwise deletes permanently. Always confirmed with the user first."
    )
    permissions = frozenset({Permission.FILESYSTEM_WRITE})
    risk = RiskLevel.HIGH
    parallel_safe = False

    class Args(ToolArgs):
        path: str
        recursive: bool = Field(default=False, description="Required to delete a non-empty directory.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        path = ctx.resolve_path(args.path)
        if not path.exists():
            raise ToolExecutionError(f"{path} does not exist")

        # Prefer the trash: a recoverable mistake beats an unrecoverable one.
        try:
            import send2trash  # noqa: PLC0415

            await to_thread(send2trash.send2trash, str(path))
            return {"path": str(path), "trashed": True, "summary": f"Moved {path} to the trash."}
        except ImportError:
            pass

        def _delete() -> None:
            if path.is_dir():
                if not args.recursive and any(path.iterdir()):
                    raise ToolExecutionError(
                        f"{path} is not empty — pass recursive=true to delete it and its contents"
                    )
                shutil.rmtree(path) if args.recursive else path.rmdir()
            else:
                path.unlink()

        await to_thread(_delete)
        return {"path": str(path), "trashed": False, "summary": f"Deleted {path}."}


class MakeDirectoryTool(Tool):
    name = "make_directory"
    description = "Create a directory (and any missing parents)."
    permissions = frozenset({Permission.FILESYSTEM_WRITE})
    risk = RiskLevel.LOW

    class Args(ToolArgs):
        path: str

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        path = ctx.resolve_path(args.path)
        await to_thread(path.mkdir, parents=True, exist_ok=True)
        return f"Created {path}."


class FileInfoTool(Tool):
    name = "info"
    description = "Size, type and modification time for a path."
    permissions = frozenset({Permission.FILESYSTEM_READ})
    risk = RiskLevel.SAFE

    class Args(ToolArgs):
        path: str

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        path = ctx.resolve_path(args.path)
        if not path.exists():
            raise ToolExecutionError(f"{path} does not exist")
        info = await to_thread(_stat_dict, path)
        if path.is_dir():
            info["entries"] = await to_thread(lambda: sum(1 for _ in path.iterdir()))
        return info


class ArchiveTool(Tool):
    name = "compress"
    description = "Create a zip archive from a file or directory."
    permissions = frozenset({Permission.FILESYSTEM_WRITE})
    risk = RiskLevel.MEDIUM

    class Args(ToolArgs):
        source: str
        destination: str | None = Field(default=None, description="Defaults to <source>.zip")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        source = ctx.resolve_path(args.source)
        if not source.exists():
            raise ToolExecutionError(f"{source} does not exist")
        destination = (
            ctx.resolve_path(args.destination)
            if args.destination
            else source.with_suffix(source.suffix + ".zip")
        )

        def _compress() -> int:
            destination.parent.mkdir(parents=True, exist_ok=True)
            count = 0
            with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
                if source.is_dir():
                    for entry in source.rglob("*"):
                        if entry.is_file():
                            archive.write(entry, entry.relative_to(source.parent))
                            count += 1
                else:
                    archive.write(source, source.name)
                    count = 1
            return count

        count = await to_thread(_compress)
        return {
            "archive": str(destination),
            "files": count,
            "size_human": humanize_bytes(destination.stat().st_size),
            "summary": f"Archived {count} file(s) into {destination}.",
        }


class ExtractTool(Tool):
    name = "extract"
    description = "Extract a zip archive."
    permissions = frozenset({Permission.FILESYSTEM_WRITE})
    risk = RiskLevel.MEDIUM

    class Args(ToolArgs):
        archive: str
        destination: str | None = None

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        archive_path = ctx.resolve_path(args.archive)
        target = ctx.resolve_path(args.destination) if args.destination else archive_path.with_suffix("")

        def _extract() -> list[str]:
            target.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(archive_path) as archive:
                # Refuse path traversal ("zip slip"): entries must stay under target.
                for member in archive.namelist():
                    resolved = (target / member).resolve()
                    if not str(resolved).startswith(str(target.resolve())):
                        raise ToolExecutionError(f"archive contains an unsafe path: {member}")
                archive.extractall(target)
                return archive.namelist()

        names = await to_thread(_extract)
        return {"destination": str(target), "files": len(names), "summary": f"Extracted {len(names)} file(s) to {target}."}


class OrganiseTool(Tool):
    name = "organise"
    description = (
        "Sort files in a directory into sub-folders by type (images, documents, "
        "archives, code, video, audio) or by modification month."
    )
    permissions = frozenset({Permission.FILESYSTEM_WRITE})
    risk = RiskLevel.HIGH
    parallel_safe = False
    examples = ("tidy up my downloads folder",)

    CATEGORIES = {
        "images": {".jpg", ".jpeg", ".png", ".gif", ".webp", ".heic", ".svg", ".bmp", ".tiff"},
        "documents": {".pdf", ".doc", ".docx", ".odt", ".txt", ".md", ".rtf", ".xlsx", ".csv", ".pptx"},
        "archives": {".zip", ".tar", ".gz", ".bz2", ".7z", ".rar", ".xz"},
        "audio": {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac"},
        "video": {".mp4", ".mkv", ".mov", ".avi", ".webm"},
        "code": {".py", ".js", ".ts", ".rs", ".go", ".java", ".c", ".cpp", ".rb", ".sh"},
    }

    class Args(ToolArgs):
        directory: str
        by: Literal["type", "month"] = "type"
        dry_run: bool = Field(default=True, description="Preview the moves without performing them.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        root = ctx.resolve_path(args.directory)
        if not root.is_dir():
            raise ToolExecutionError(f"{root} is not a directory")

        def _organise() -> list[dict[str, str]]:
            from datetime import UTC, datetime

            moves: list[dict[str, str]] = []
            for entry in root.iterdir():
                if not entry.is_file() or entry.name.startswith("."):
                    continue
                if args.by == "month":
                    stamp = datetime.fromtimestamp(entry.stat().st_mtime, UTC)
                    folder = stamp.strftime("%Y-%m")
                else:
                    folder = next(
                        (
                            name
                            for name, suffixes in self.CATEGORIES.items()
                            if entry.suffix.lower() in suffixes
                        ),
                        "other",
                    )
                destination = root / folder / entry.name
                moves.append({"from": str(entry), "to": str(destination)})
                if not args.dry_run:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if not destination.exists():
                        shutil.move(str(entry), str(destination))
            return moves

        moves = await to_thread(_organise)
        verb = "Would move" if args.dry_run else "Moved"
        return {
            "directory": str(root),
            "dry_run": args.dry_run,
            "moves": moves[:100],
            "count": len(moves),
            "summary": f"{verb} {len(moves)} file(s) into {args.by} folders.",
        }


def _find_in_file(path: Path, needle: str, pattern: re.Pattern[str] | None) -> str | None:
    """Return the first matching line, or ``None``. Binary files are skipped."""
    if path.suffix and path.suffix.lower() not in TEXT_SUFFIXES:
        return None
    try:
        if path.stat().st_size > MAX_READ_BYTES:
            return None
        with path.open("r", encoding="utf-8", errors="ignore") as handle:
            for number, line in enumerate(handle, 1):
                if pattern.search(line) if pattern else (needle.lower() in line.lower()):
                    return f"{number}: {line.strip()[:200]}"
    except (OSError, UnicodeDecodeError):
        return None
    return None


class FilesystemSkill(Skill):
    """Read, write, search and organise files."""

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="filesystem",
            description="Read, write, search, move, copy, delete, compress and organise files.",
            version="1.0.0",
            permissions=frozenset({Permission.FILESYSTEM_READ, Permission.FILESYSTEM_WRITE}),
            examples=(
                "find the invoice PDF I downloaded last week",
                "tidy up my Downloads folder by file type",
                "read the last 50 lines of the error log",
            ),
            tags=("files", "core"),
            builtin=True,
        )

    def build_tools(self) -> Sequence[Tool]:
        return [
            ReadFileTool(),
            WriteFileTool(),
            ListDirectoryTool(),
            SearchFilesTool(),
            FileInfoTool(),
            FileOperationTool(),
            CopyTool(),
            DeleteTool(),
            MakeDirectoryTool(),
            ArchiveTool(),
            ExtractTool(),
            OrganiseTool(),
        ]


SKILL = FilesystemSkill()

__all__ = ["SKILL", "FilesystemSkill"]
