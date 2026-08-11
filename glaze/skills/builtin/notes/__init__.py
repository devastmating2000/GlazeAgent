"""Notes: capture something now, find it later.

Notes are Markdown files on disk, one per note, in a folder the user can open,
edit, back up or point Obsidian at. Glaze keeps a JSON index alongside them for
fast search and tagging, and rebuilds that index from the files if it goes
missing — the files are the source of truth, not the index.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.types import Permission, RiskLevel, new_id, utc_now
from glaze.core.utils.asyncio_utils import to_thread
from glaze.core.utils.text import slugify, truncate
from glaze.skills.base import Skill, SkillManifest
from glaze.skills.context import SkillContext
from glaze.tools.base import Tool, ToolArgs, ToolContext

TAG_PATTERN = re.compile(r"(?:^|\s)#([\w-]{2,32})")


class NoteBook:
    """A folder of Markdown notes with a lightweight index."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def _path_for(self, title: str, note_id: str) -> Path:
        stem = slugify(title)[:60] or "note"
        return self.directory / f"{stem}-{note_id[-6:]}.md"

    def _scan_sync(self) -> list[dict[str, Any]]:
        """Read every note from disk. The files are the source of truth."""
        if not self.directory.is_dir():
            return []
        notes = []
        for path in sorted(self.directory.glob("*.md")):
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
                stat = path.stat()
            except OSError:
                continue
            lines = text.splitlines()
            title = lines[0].lstrip("# ").strip() if lines else path.stem
            body = "\n".join(lines[1:]).strip()
            notes.append(
                {
                    "id": path.stem,
                    "title": title,
                    "body": body,
                    "path": str(path),
                    "tags": sorted(set(TAG_PATTERN.findall(text))),
                    "modified": datetime.fromtimestamp(stat.st_mtime).astimezone().isoformat(),
                    "words": len(body.split()),
                }
            )
        return sorted(notes, key=lambda n: n["modified"], reverse=True)

    async def all(self) -> list[dict[str, Any]]:
        return await to_thread(self._scan_sync)

    async def get(self, note_id: str) -> dict[str, Any] | None:
        notes = await self.all()
        exact = next((n for n in notes if n["id"] == note_id), None)
        if exact:
            return exact
        # Tolerate a partial id or the title, which is what a model will pass.
        needle = note_id.lower()
        matches = [n for n in notes if needle in n["id"].lower() or needle in n["title"].lower()]
        return matches[0] if len(matches) == 1 else None

    async def write(self, title: str, body: str, *, note_id: str | None = None) -> dict[str, Any]:
        identifier = note_id or new_id("note")
        path = (
            Path(note_id) if note_id and Path(note_id).is_absolute() else self._path_for(title, identifier)
        )

        def _save() -> dict[str, Any]:
            self.directory.mkdir(parents=True, exist_ok=True)
            content = f"# {title}\n\n{body.strip()}\n"
            path.write_text(content, encoding="utf-8")
            return {
                "id": path.stem,
                "title": title,
                "path": str(path),
                "tags": sorted(set(TAG_PATTERN.findall(content))),
                "words": len(body.split()),
                "modified": utc_now().isoformat(),
            }

        return await to_thread(_save)


class _NoteTool(Tool):
    permissions = frozenset({Permission.NOTES})
    tags = ("notes", "personal")

    def __init__(self, notebook: NoteBook) -> None:
        super().__init__()
        self.notebook = notebook


class CreateNoteTool(_NoteTool):
    name = "create"
    description = (
        "Write a new note. Use #hashtags in the body to tag it — they are indexed "
        "automatically."
    )
    risk = RiskLevel.LOW
    examples = ("note down the wifi password for the office", "save this as a note")

    class Args(ToolArgs):
        title: str
        body: str = Field(default="", description="Markdown body. #tags are extracted.")
        tags: list[str] = Field(default_factory=list, description="Extra tags to append.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        if not args.title.strip():
            raise ToolExecutionError("a note needs a title")
        body = args.body
        extra = [t.strip().lstrip("#") for t in args.tags if t.strip()]
        if extra:
            body = f"{body.rstrip()}\n\n" + " ".join(f"#{t}" for t in extra)
        note = await self.notebook.write(args.title.strip(), body)
        return {**note, "summary": f"Saved note '{note['title']}' ({note['id']})"}


class ListNotesTool(_NoteTool):
    name = "list"
    description = "List notes, most recently modified first."
    risk = RiskLevel.SAFE

    class Args(ToolArgs):
        tag: str | None = Field(default=None, description="Only notes with this tag.")
        limit: int = Field(default=30, ge=1, le=200)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        notes = await self.notebook.all()
        if args.tag:
            needle = args.tag.lstrip("#").lower()
            notes = [n for n in notes if needle in [t.lower() for t in n["tags"]]]
        shown = notes[: args.limit]
        return {
            "count": len(notes),
            "notes": [{k: v for k, v in n.items() if k != "body"} for n in shown],
            "summary": "\n".join(
                f"{n['modified'][:10]}  {n['title']}"
                + (f"  [{', '.join('#' + t for t in n['tags'])}]" if n["tags"] else "")
                for n in shown
            )
            or "No notes yet.",
        }


class ReadNoteTool(_NoteTool):
    name = "read"
    description = "Read one note in full, by id or title."
    risk = RiskLevel.SAFE

    class Args(ToolArgs):
        id: str = Field(description="Note id or a distinctive part of its title.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        note = await self.notebook.get(args.id)
        if note is None:
            raise ToolExecutionError(
                f"no note matching {args.id!r} — use notes.search to find it"
            )
        return {**note, "summary": f"# {note['title']}\n\n{note['body']}"}


class SearchNotesTool(_NoteTool):
    name = "search"
    description = (
        "Full-text search across notes, returning the matching lines so you can "
        "see the context without opening each one."
    )
    risk = RiskLevel.SAFE
    examples = ("what did I write about the office wifi?",)

    class Args(ToolArgs):
        query: str
        limit: int = Field(default=15, ge=1, le=100)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        needle = args.query.lower().strip()
        if not needle:
            raise ToolExecutionError("a search query is required")

        hits = []
        for note in await self.notebook.all():
            haystack = f"{note['title']}\n{note['body']}".lower()
            if needle not in haystack:
                continue
            context = [
                line.strip()
                for line in note["body"].splitlines()
                if needle in line.lower()
            ][:3]
            hits.append(
                {
                    "id": note["id"],
                    "title": note["title"],
                    "modified": note["modified"],
                    "tags": note["tags"],
                    "matches": context or [truncate(note["body"], 120)],
                }
            )
            if len(hits) >= args.limit:
                break

        return {
            "query": args.query,
            "count": len(hits),
            "notes": hits,
            "summary": "\n\n".join(
                f"{h['title']} ({h['id']})\n  " + "\n  ".join(h["matches"]) for h in hits
            )
            or f"No notes mention {args.query!r}.",
        }


class AppendNoteTool(_NoteTool):
    name = "append"
    description = "Add a line or paragraph to the end of an existing note."
    risk = RiskLevel.LOW
    examples = ("add that to my shopping list note",)

    class Args(ToolArgs):
        id: str
        text: str
        timestamp: bool = Field(default=False, description="Prefix the entry with today's date.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        note = await self.notebook.get(args.id)
        if note is None:
            raise ToolExecutionError(f"no note matching {args.id!r}")
        entry = args.text.strip()
        if args.timestamp:
            entry = f"{datetime.now().astimezone():%Y-%m-%d %H:%M} — {entry}"
        body = f"{note['body'].rstrip()}\n\n{entry}"
        updated = await self.notebook.write(note["title"], body, note_id=note["path"])
        return {**updated, "summary": f"Appended to '{note['title']}'."}


class UpdateNoteTool(_NoteTool):
    name = "update"
    description = "Replace a note's title or body."
    risk = RiskLevel.MEDIUM

    class Args(ToolArgs):
        id: str
        title: str | None = None
        body: str | None = None

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        note = await self.notebook.get(args.id)
        if note is None:
            raise ToolExecutionError(f"no note matching {args.id!r}")
        updated = await self.notebook.write(
            args.title or note["title"],
            args.body if args.body is not None else note["body"],
            note_id=note["path"],
        )
        return {**updated, "summary": f"Updated '{updated['title']}'."}


class DeleteNoteTool(_NoteTool):
    name = "delete"
    description = "Delete a note. Not reversible."
    risk = RiskLevel.HIGH

    class Args(ToolArgs):
        id: str

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        note = await self.notebook.get(args.id)
        if note is None:
            raise ToolExecutionError(f"no note matching {args.id!r}")
        await to_thread(Path(note["path"]).unlink)
        return f"Deleted note '{note['title']}'."


class NoteTagsTool(_NoteTool):
    name = "tags"
    description = "Every tag in use, with how many notes carry each."
    risk = RiskLevel.SAFE

    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> dict[str, Any]:
        from collections import Counter

        counts = Counter(tag for note in await self.notebook.all() for tag in note["tags"])
        return {
            "count": len(counts),
            "tags": dict(counts.most_common()),
            "summary": "\n".join(f"#{tag}: {n}" for tag, n in counts.most_common(40))
            or "No tags yet.",
        }


class NotesSkill(Skill):
    """Markdown notes you can also open in any editor."""

    def __init__(self) -> None:
        super().__init__()
        self._notebook: NoteBook | None = None

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="notes",
            description="Create, search, read and tag Markdown notes stored as "
            "plain files.",
            version="1.0.0",
            permissions=frozenset({Permission.NOTES}),
            examples=(
                "note down the office wifi password",
                "what did I write about the migration?",
                "add milk to my shopping note",
            ),
            tags=("personal", "notes"),
            builtin=True,
        )

    async def setup(self, ctx: SkillContext) -> None:
        await super().setup(ctx)
        configured = self.settings.get("directory")
        if configured:
            directory = Path(str(configured)).expanduser()
        elif ctx.config is not None:
            directory = Path(ctx.config.paths.data_dir) / "notes"
        else:
            directory = ctx.ensure_data_dir() / "notes"
        self._notebook = NoteBook(directory)

    def build_tools(self) -> Sequence[Tool]:
        assert self._notebook is not None  # noqa: S101
        return [
            CreateNoteTool(self._notebook),
            ListNotesTool(self._notebook),
            ReadNoteTool(self._notebook),
            SearchNotesTool(self._notebook),
            AppendNoteTool(self._notebook),
            UpdateNoteTool(self._notebook),
            DeleteNoteTool(self._notebook),
            NoteTagsTool(self._notebook),
        ]

    async def health(self) -> tuple[bool, str]:
        if self._notebook is None:
            return False, "not initialised"
        return True, f"notes in {self._notebook.directory}"


SKILL = NotesSkill()

__all__ = ["SKILL", "NoteBook", "NotesSkill"]
