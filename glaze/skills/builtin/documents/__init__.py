"""PDFs and Office documents: read the text out, split, merge, inspect.

The common case is "what does this PDF say?" — extracting text so the agent can
reason about a document without a human opening it. Merging and splitting cover
the other half of what people actually do with PDFs.

Optional dependencies: ``pypdf`` for PDF work, ``python-docx`` for Word. Both
are imported lazily and produce an install hint when absent.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.optional import have, require
from glaze.core.types import Permission, RiskLevel
from glaze.core.utils.asyncio_utils import to_thread
from glaze.core.utils.text import truncate
from glaze.core.utils.timing import humanize_bytes
from glaze.skills.base import Skill, SkillManifest
from glaze.tools.base import Tool, ToolArgs, ToolContext, ToolResult


def _pypdf() -> Any:
    return require("pypdf", feature="PDF handling", extra=None)


def _reader(path: Path) -> Any:
    from pypdf import PdfReader  # noqa: PLC0415
    from pypdf.errors import PdfReadError  # noqa: PLC0415

    try:
        reader = PdfReader(str(path))
    except PdfReadError as exc:
        raise ToolExecutionError(f"{path.name} is not a readable PDF: {exc}") from exc
    if reader.is_encrypted:
        # An empty password unlocks many "protected" PDFs.
        try:
            if not reader.decrypt(""):
                raise ToolExecutionError(
                    f"{path.name} is password-protected. Glaze cannot open it without the password."
                )
        except Exception as exc:  # noqa: BLE001
            raise ToolExecutionError(f"{path.name} is encrypted and could not be opened") from exc
    return reader


class PdfInfoTool(Tool):
    name = "pdf_info"
    description = (
        "Page count, title, author and size of a PDF. Call this before extracting "
        "text from a document you have not seen."
    )
    permissions = frozenset({Permission.FILESYSTEM_READ})
    risk = RiskLevel.SAFE
    tags = ("documents",)
    examples = ("how many pages is this?",)

    class Args(ToolArgs):
        path: str

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        _pypdf()
        path = ctx.resolve_path(args.path)
        if not path.is_file():
            raise ToolExecutionError(f"{path} does not exist")

        def _inspect() -> dict[str, Any]:
            reader = _reader(path)
            meta = reader.metadata or {}
            first = reader.pages[0] if reader.pages else None
            box = first.mediabox if first is not None else None
            return {
                "path": str(path),
                "pages": len(reader.pages),
                "title": str(meta.get("/Title", "") or ""),
                "author": str(meta.get("/Author", "") or ""),
                "subject": str(meta.get("/Subject", "") or ""),
                "creator": str(meta.get("/Creator", "") or ""),
                "created": str(meta.get("/CreationDate", "") or ""),
                "page_size": [round(float(box.width)), round(float(box.height))] if box else None,
                "size_bytes": path.stat().st_size,
            }

        info = await to_thread(_inspect)
        info["size_human"] = humanize_bytes(info["size_bytes"])
        info["summary"] = (
            f"{path.name}: {info['pages']} pages, {info['size_human']}"
            + (f"\nTitle: {info['title']}" if info["title"] else "")
            + (f"\nAuthor: {info['author']}" if info["author"] else "")
        )
        return info


class PdfExtractTool(Tool):
    name = "pdf_text"
    description = (
        "Extract the text from a PDF, optionally a page range. If it returns "
        "almost nothing the PDF is probably scanned images — use vision OCR instead."
    )
    permissions = frozenset({Permission.FILESYSTEM_READ})
    risk = RiskLevel.SAFE
    tags = ("documents",)
    examples = ("what does this PDF say?", "summarise this contract")

    class Args(ToolArgs):
        path: str
        first_page: int = Field(default=1, ge=1)
        last_page: int | None = Field(default=None, ge=1)
        max_chars: int = Field(default=20000, ge=500, le=500000)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        _pypdf()
        path = ctx.resolve_path(args.path)
        if not path.is_file():
            raise ToolExecutionError(f"{path} does not exist")

        def _extract() -> dict[str, Any]:
            reader = _reader(path)
            total = len(reader.pages)
            last = min(args.last_page or total, total)
            if args.first_page > total:
                raise ToolExecutionError(
                    f"{path.name} has only {total} page(s); asked for page {args.first_page}"
                )
            chunks = []
            for number in range(args.first_page - 1, last):
                try:
                    chunks.append(reader.pages[number].extract_text() or "")
                except Exception:  # noqa: BLE001 - a bad page must not lose the rest
                    chunks.append("")
            return {"total_pages": total, "pages_read": last - args.first_page + 1, "chunks": chunks}

        result = await to_thread(_extract)
        text = "\n\n".join(
            f"--- page {args.first_page + index} ---\n{chunk.strip()}"
            for index, chunk in enumerate(result["chunks"])
            if chunk.strip()
        )
        scanned = len(text.strip()) < 50 * result["pages_read"]
        return {
            "path": str(path),
            "total_pages": result["total_pages"],
            "pages_read": result["pages_read"],
            "characters": len(text),
            "likely_scanned": scanned,
            "text": truncate(text, args.max_chars),
            "truncated": len(text) > args.max_chars,
            "summary": truncate(text, min(args.max_chars, 4000))
            or (
                "No extractable text — this PDF is almost certainly scanned images. "
                "Convert the pages to images and use the vision skill's OCR."
                if scanned
                else "No text found."
            ),
        }


class PdfMergeTool(Tool):
    name = "pdf_merge"
    description = "Combine several PDFs into one, in the order given."
    permissions = frozenset({Permission.FILESYSTEM_READ, Permission.FILESYSTEM_WRITE})
    risk = RiskLevel.MEDIUM
    tags = ("documents",)
    examples = ("merge these three PDFs",)

    class Args(ToolArgs):
        paths: list[str] = Field(min_length=2, description="Files to merge, in order.")
        destination: str

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> ToolResult:
        _pypdf()
        sources = [ctx.resolve_path(p) for p in args.paths]
        for source in sources:
            if not source.is_file():
                raise ToolExecutionError(f"{source} does not exist")
        destination = ctx.resolve_path(args.destination)

        def _merge() -> int:
            from pypdf import PdfWriter  # noqa: PLC0415

            writer = PdfWriter()
            pages = 0
            for source in sources:
                reader = _reader(source)
                for page in reader.pages:
                    writer.add_page(page)
                    pages += 1
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("wb") as handle:
                writer.write(handle)
            return pages

        pages = await to_thread(_merge)
        return ToolResult.success(
            self.qualified_name,
            {
                "destination": str(destination),
                "sources": len(sources),
                "pages": pages,
                "summary": f"Merged {len(sources)} PDFs ({pages} pages) into {destination}.",
            },
            artifacts=[str(destination)],
        )


class PdfSplitTool(Tool):
    name = "pdf_split"
    description = (
        "Extract a page range from a PDF into a new file, or split it into "
        "one file per page."
    )
    permissions = frozenset({Permission.FILESYSTEM_READ, Permission.FILESYSTEM_WRITE})
    risk = RiskLevel.MEDIUM
    tags = ("documents",)
    examples = ("pull out pages 3 to 7",)

    class Args(ToolArgs):
        path: str
        destination: str | None = Field(default=None, description="Output file, or directory when each_page.")
        first_page: int = Field(default=1, ge=1)
        last_page: int | None = Field(default=None, ge=1)
        each_page: bool = Field(default=False, description="Write one file per page.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> ToolResult:
        _pypdf()
        source = ctx.resolve_path(args.path)
        if not source.is_file():
            raise ToolExecutionError(f"{source} does not exist")

        def _split() -> list[str]:
            from pypdf import PdfWriter  # noqa: PLC0415

            reader = _reader(source)
            total = len(reader.pages)
            last = min(args.last_page or total, total)
            if args.first_page > total:
                raise ToolExecutionError(f"{source.name} has only {total} page(s)")

            written: list[str] = []
            if args.each_page:
                directory = (
                    ctx.resolve_path(args.destination)
                    if args.destination
                    else source.parent / f"{source.stem}-pages"
                )
                directory.mkdir(parents=True, exist_ok=True)
                for number in range(args.first_page - 1, last):
                    writer = PdfWriter()
                    writer.add_page(reader.pages[number])
                    target = directory / f"{source.stem}-{number + 1:03d}.pdf"
                    with target.open("wb") as handle:
                        writer.write(handle)
                    written.append(str(target))
                return written

            target = (
                ctx.resolve_path(args.destination)
                if args.destination
                else source.with_name(f"{source.stem}-p{args.first_page}-{last}.pdf")
            )
            writer = PdfWriter()
            for number in range(args.first_page - 1, last):
                writer.add_page(reader.pages[number])
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("wb") as handle:
                writer.write(handle)
            return [str(target)]

        written = await to_thread(_split)
        return ToolResult.success(
            self.qualified_name,
            {
                "files": written,
                "count": len(written),
                "summary": f"Wrote {len(written)} file(s): "
                + (written[0] if len(written) == 1 else f"{written[0]} … {written[-1]}"),
            },
            artifacts=written[:20],
        )


class PdfSearchTool(Tool):
    name = "pdf_search"
    description = (
        "Find which pages of a PDF mention a phrase, with surrounding context. "
        "Cheaper than extracting the whole document."
    )
    permissions = frozenset({Permission.FILESYSTEM_READ})
    risk = RiskLevel.SAFE
    tags = ("documents",)
    examples = ("which page mentions the termination clause?",)

    class Args(ToolArgs):
        path: str
        query: str
        context_chars: int = Field(default=200, ge=40, le=2000)
        limit: int = Field(default=20, ge=1, le=200)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        _pypdf()
        path = ctx.resolve_path(args.path)
        if not path.is_file():
            raise ToolExecutionError(f"{path} does not exist")

        def _search() -> list[dict[str, Any]]:
            reader = _reader(path)
            needle = args.query.lower()
            hits: list[dict[str, Any]] = []
            for number, page in enumerate(reader.pages, 1):
                try:
                    text = page.extract_text() or ""
                except Exception:  # noqa: BLE001
                    continue
                lowered = text.lower()
                start = lowered.find(needle)
                while start != -1 and len(hits) < args.limit:
                    left = max(0, start - args.context_chars // 2)
                    right = min(len(text), start + len(needle) + args.context_chars // 2)
                    hits.append(
                        {
                            "page": number,
                            "context": " ".join(text[left:right].split()),
                        }
                    )
                    start = lowered.find(needle, start + len(needle))
                if len(hits) >= args.limit:
                    break
            return hits

        hits = await to_thread(_search)
        return {
            "query": args.query,
            "count": len(hits),
            "matches": hits,
            "pages": sorted({h["page"] for h in hits}),
            "summary": "\n\n".join(f"page {h['page']}: …{h['context']}…" for h in hits[:15])
            or f"{args.query!r} does not appear in {path.name}.",
        }


class DocxExtractTool(Tool):
    name = "docx_text"
    description = "Extract the text and tables from a Word (.docx) document."
    permissions = frozenset({Permission.FILESYSTEM_READ})
    risk = RiskLevel.SAFE
    tags = ("documents",)

    class Args(ToolArgs):
        path: str
        max_chars: int = Field(default=20000, ge=500, le=500000)
        include_tables: bool = True

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        require("docx", feature="Word document handling", extra=None)
        path = ctx.resolve_path(args.path)
        if not path.is_file():
            raise ToolExecutionError(f"{path} does not exist")

        def _extract() -> dict[str, Any]:
            import docx  # noqa: PLC0415

            document = docx.Document(str(path))
            paragraphs = [p.text.strip() for p in document.paragraphs if p.text.strip()]
            tables = []
            if args.include_tables:
                for table in document.tables:
                    rows = [
                        [cell.text.strip() for cell in row.cells] for row in table.rows
                    ]
                    tables.append(rows)
            return {"paragraphs": paragraphs, "tables": tables}

        result = await to_thread(_extract)
        text = "\n\n".join(result["paragraphs"])
        for index, table in enumerate(result["tables"], 1):
            text += f"\n\n[table {index}]\n" + "\n".join(" | ".join(row) for row in table)
        return {
            "path": str(path),
            "paragraphs": len(result["paragraphs"]),
            "tables": len(result["tables"]),
            "text": truncate(text, args.max_chars),
            "summary": truncate(text, min(args.max_chars, 4000)) or "The document is empty.",
        }


class DocumentsSkill(Skill):
    """Read and reshape documents."""

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="documents",
            description="Read, search, merge and split PDFs, and extract text "
            "from Word documents.",
            version="1.0.0",
            permissions=frozenset({Permission.FILESYSTEM_READ, Permission.FILESYSTEM_WRITE}),
            examples=(
                "what does this PDF say?",
                "which page mentions the deadline?",
                "merge these invoices into one file",
            ),
            requires=("pypdf", "python-docx"),
            tags=("documents",),
            builtin=True,
        )

    def build_tools(self) -> Sequence[Tool]:
        return [
            PdfInfoTool(),
            PdfExtractTool(),
            PdfSearchTool(),
            PdfMergeTool(),
            PdfSplitTool(),
            DocxExtractTool(),
        ]

    async def health(self) -> tuple[bool, str]:
        available = []
        if have("pypdf"):
            available.append("pypdf")
        if have("docx"):
            available.append("python-docx")
        if not available:
            return False, "install pypdf for PDFs, python-docx for Word documents"
        return True, ", ".join(available)


SKILL = DocumentsSkill()

__all__ = ["SKILL", "DocumentsSkill"]
