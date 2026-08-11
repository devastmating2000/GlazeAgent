"""Code quality: the measurable part.

Nothing here judges whether code is *good* — that needs a reader. What it does
is measure the things that are actually countable and that reliably correlate
with code being hard to change: functions too long to hold in your head,
branching too dense to test, the same block written five times, names that lie,
comments that restate the line below them, and code nothing calls any more.

Two deliberate choices:

* Python is analysed with :mod:`ast`, so the numbers are exact. C, C++ and other
  brace languages are analysed lexically, which is approximate — and the tools
  say so rather than implying a precision they do not have.
* The comment analysis specifically looks for the restating comment
  (``// increment i`` above ``i++``). Those are worse than no comment: they add
  reading cost, they go stale silently, and their presence hides the places
  where a real explanation was needed.
"""

from __future__ import annotations

import ast
import os
import re
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.types import Permission, RiskLevel
from glaze.core.utils.asyncio_utils import to_thread
from glaze.core.utils.text import truncate
from glaze.skills.base import Skill, SkillManifest
from glaze.tools.base import Tool, ToolArgs, ToolContext

SKIP_DIRS = frozenset(
    {
        ".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv",
        ".tox", ".mypy_cache", ".pytest_cache", ".ruff_cache", "dist", "build",
        "out", "target", "vendor", "third_party", "external", ".next", "cmake-build-debug",
    }
)

CODE_SUFFIXES = {
    ".py": "python", ".pyi": "python",
    ".c": "c", ".h": "c",
    ".cc": "c++", ".cpp": "c++", ".cxx": "c++", ".hpp": "c++", ".hh": "c++", ".hxx": "c++",
    ".ipp": "c++", ".inl": "c++",
    ".js": "javascript", ".mjs": "javascript", ".ts": "typescript", ".tsx": "typescript",
    ".jsx": "javascript", ".java": "java", ".cs": "c#", ".go": "go", ".rs": "rust",
    ".rb": "ruby", ".php": "php", ".swift": "swift", ".kt": "kotlin", ".m": "objective-c",
    ".sh": "shell", ".lua": "lua", ".zig": "zig",
}

#: Keywords that add a branch, and therefore a path to test.
_BRANCH_KEYWORDS = re.compile(
    r"\b(if|else\s+if|elif|for|while|case|catch|except|and|or|&&|\|\||\?)\b|\?\s*[^:]+:"
)

_LINE_COMMENT = re.compile(r"^\s*(//|#|--|;)\s*(.*)$")
_TODO = re.compile(r"\b(TODO|FIXME|HACK|XXX|BUG|NOTE|OPTIMI[SZ]E|REFACTOR|DEPRECATED)\b[:\s]*(.*)")

#: Comments that restate their code rather than explaining it.
_RESTATING = re.compile(
    r"^(increment|decrement|return|set|get|initiali[sz]e|declare|define|create|call|"
    r"loop (over|through)|iterate|check if|assign|add|remove|delete|update|"
    r"constructor|destructor|getter|setter)\b",
    re.IGNORECASE,
)
#: The register of a comment written to fill space rather than to inform.
_FILLER = re.compile(
    r"\b(as (we|you) can see|note that this is|it('s| is) important to (note|remember)|"
    r"this (function|method|class) (is used to|serves to|allows us to)|"
    r"in order to (be able to|make sure)|basically|simply put|essentially|"
    r"for (better|improved) (readability|maintainability)|self[- ]explanatory)\b",
    re.IGNORECASE,
)

#: Lines that are part of an import or include block rather than logic.
_IMPORTISH = re.compile(
    r"^\s*(?:import\b|from\b|#\s*include\b|using\b|package\b|require\b|@import\b"
    r"|[\w.]+\s*,\s*$|[\w.]+\s*$|\)|\()",
    re.IGNORECASE,
)

_BAD_NAMES = re.compile(
    r"^(tmp|temp|foo|bar|baz|qux|data\d*|obj|thing|stuff|val|var|res|ret|"
    r"x\d+|a\d+|aux|misc|util|helper|handle|process|manage|do_it|test\d*)$",
    re.IGNORECASE,
)


class _QualityTool(Tool):
    tags = ("quality", "code", "review", "development")
    permissions = frozenset({Permission.FILESYSTEM_READ})
    risk = RiskLevel.SAFE
    timeout = 300.0


def _walk(root: Path, *, suffixes: set[str] | None = None) -> Iterator[Path]:
    if root.is_file():
        yield root
        return
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
        for filename in filenames:
            path = Path(dirpath) / filename
            if path.suffix.lower() in (suffixes or set(CODE_SUFFIXES)):
                yield path


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


class MetricsTool(_QualityTool):
    name = "metrics"
    description = (
        "Size and shape of a codebase: files, lines of code, comment ratio and "
        "language breakdown, with the largest files called out."
    )
    examples = ("how big is this codebase?", "what languages is this project in?")

    class Args(ToolArgs):
        path: str = Field(default=".")
        limit: int = Field(default=15, ge=1, le=100)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        root = ctx.resolve_path(args.path)
        if not await to_thread(root.exists):
            raise ToolExecutionError(f"no such path: {root}")

        def _measure() -> dict[str, Any]:
            by_language: dict[str, dict[str, int]] = defaultdict(
                lambda: {"files": 0, "code": 0, "comment": 0, "blank": 0}
            )
            files: list[tuple[int, Path]] = []
            for path in _walk(root):
                language = CODE_SUFFIXES.get(path.suffix.lower(), "other")
                text = _read(path)
                code = comment = blank = 0
                for line in text.splitlines():
                    stripped = line.strip()
                    if not stripped:
                        blank += 1
                    elif _LINE_COMMENT.match(line) or stripped.startswith(("*", "/*", '"""')):
                        comment += 1
                    else:
                        code += 1
                bucket = by_language[language]
                bucket["files"] += 1
                bucket["code"] += code
                bucket["comment"] += comment
                bucket["blank"] += blank
                files.append((code, path))
            files.sort(reverse=True)
            return {"by_language": dict(by_language), "largest": files[: args.limit]}

        measured = await to_thread(_measure)
        totals = {
            "files": sum(b["files"] for b in measured["by_language"].values()),
            "code": sum(b["code"] for b in measured["by_language"].values()),
            "comment": sum(b["comment"] for b in measured["by_language"].values()),
            "blank": sum(b["blank"] for b in measured["by_language"].values()),
        }
        ratio = totals["comment"] / max(1, totals["code"] + totals["comment"])
        lines = [
            f"{totals['files']} files, {totals['code']:,} lines of code, "
            f"{totals['comment']:,} comment lines ({ratio:.0%})",
            "",
            f"{'language':<14}{'files':>7}{'code':>10}{'comments':>10}",
        ]
        for language, bucket in sorted(
            measured["by_language"].items(), key=lambda item: item[1]["code"], reverse=True
        ):
            lines.append(
                f"{language:<14}{bucket['files']:>7}{bucket['code']:>10,}{bucket['comment']:>10,}"
            )
        lines.append("")
        lines.append("Largest files:")
        lines += [f"  {count:>6,}  {path}" for count, path in measured["largest"]]
        return {
            "path": str(root),
            "totals": totals,
            "comment_ratio": round(ratio, 3),
            "by_language": measured["by_language"],
            "largest_files": [{"lines": n, "path": str(p)} for n, p in measured["largest"]],
            "summary": "\n".join(lines),
        }


class ComplexityTool(_QualityTool):
    name = "complexity"
    description = (
        "Cyclomatic complexity per function — how many independent paths through "
        "it, which is the number of tests it would take to cover."
    )
    examples = ("which functions are too complex?", "what needs refactoring here?")

    class Args(ToolArgs):
        path: str = Field(default=".")
        threshold: int = Field(default=10, ge=1, le=100, description="Report functions above this.")
        limit: int = Field(default=30, ge=1, le=300)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        root = ctx.resolve_path(args.path)

        def _analyse() -> list[dict[str, Any]]:
            functions: list[dict[str, Any]] = []
            for path in _walk(root):
                text = _read(path)
                if not text:
                    continue
                if path.suffix.lower() in {".py", ".pyi"}:
                    functions += _python_functions(path, text)
                else:
                    functions += _brace_functions(path, text)
            return functions

        functions = await to_thread(_analyse)
        over = sorted(
            (f for f in functions if f["complexity"] >= args.threshold),
            key=lambda f: f["complexity"],
            reverse=True,
        )
        shown = over[: args.limit]
        counts = Counter(
            "simple (1-5)" if f["complexity"] <= 5
            else "moderate (6-10)" if f["complexity"] <= 10
            else "complex (11-20)" if f["complexity"] <= 20
            else "very complex (21+)"
            for f in functions
        )
        return {
            "path": str(root),
            "analysed": len(functions),
            "over_threshold": len(over),
            "distribution": dict(counts),
            "functions": shown,
            "summary": (
                f"{len(functions)} functions analysed; {len(over)} at or above "
                f"complexity {args.threshold}.\n"
                + " | ".join(f"{label}: {count}" for label, count in sorted(counts.items()))
                + "\n\n"
                + "\n".join(
                    f"{f['complexity']:>4}  {f['lines']:>4}L  {f['name']}  ({f['file']}:{f['line']})"
                    for f in shown
                )
                + (
                    "\n\nNote: non-Python files are measured lexically, so these "
                    "figures are indicative rather than exact."
                    if any(not f["exact"] for f in shown)
                    else ""
                )
            ),
        }


class LongFunctionsTool(_QualityTool):
    name = "long_functions"
    description = "Functions longer than a threshold — the ones that no longer fit on a screen."
    examples = ("what are the longest functions?", "find functions over 100 lines")

    class Args(ToolArgs):
        path: str = Field(default=".")
        threshold: int = Field(default=60, ge=5, le=1000)
        limit: int = Field(default=30, ge=1, le=300)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        root = ctx.resolve_path(args.path)

        def _analyse() -> list[dict[str, Any]]:
            functions: list[dict[str, Any]] = []
            for path in _walk(root):
                text = _read(path)
                if not text:
                    continue
                functions += (
                    _python_functions(path, text)
                    if path.suffix.lower() in {".py", ".pyi"}
                    else _brace_functions(path, text)
                )
            return functions

        functions = await to_thread(_analyse)
        long_ones = sorted(
            (f for f in functions if f["lines"] >= args.threshold),
            key=lambda f: f["lines"],
            reverse=True,
        )[: args.limit]
        return {
            "path": str(root),
            "count": len(long_ones),
            "functions": long_ones,
            "summary": "\n".join(
                f"{f['lines']:>5} lines  {f['name']}  ({f['file']}:{f['line']})" for f in long_ones
            )
            or f"No function is longer than {args.threshold} lines.",
        }


class DuplicationTool(_QualityTool):
    name = "duplication"
    description = (
        "Blocks of code repeated across the project. Finds exact repetition after "
        "normalising whitespace, which is what copy-paste actually produces."
    )
    examples = ("is there duplicated code here?", "find copy-pasted blocks")

    class Args(ToolArgs):
        path: str = Field(default=".")
        block_lines: int = Field(default=6, ge=3, le=60, description="Minimum block size to report.")
        limit: int = Field(default=20, ge=1, le=200)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        root = ctx.resolve_path(args.path)

        def _find() -> list[dict[str, Any]]:
            seen: dict[str, list[tuple[str, int]]] = defaultdict(list)
            for path in _walk(root):
                lines = [
                    re.sub(r"\s+", " ", line.strip())
                    for line in _read(path).splitlines()
                ]
                # Blank lines and lone braces make any two files look alike.
                meaningful = [
                    (index + 1, line)
                    for index, line in enumerate(lines)
                    if len(line) > 3 and line not in {"{", "}", "});", "*/"}
                ]
                for start in range(len(meaningful) - args.block_lines + 1):
                    window = meaningful[start : start + args.block_lines]
                    body = [line for _, line in window]
                    if all(_IMPORTISH.match(line) for line in body):
                        # Two files importing the same names is not duplication;
                        # it is what importing the same names looks like.
                        continue
                    seen["\n".join(body)].append((str(path), window[0][0]))

            windows = []
            for block, locations in seen.items():
                unique_places = sorted(set(locations))
                if len(unique_places) < 2:
                    continue
                windows.append((unique_places, block))
            return _merge_windows(windows, args.block_lines)

        duplicates = await to_thread(_find)
        shown = duplicates[: args.limit]
        return {
            "path": str(root),
            "count": len(duplicates),
            "duplicates": shown,
            "summary": "\n\n".join(
                f"×{entry['occurrences']} — {', '.join(entry['locations'][:4])}\n"
                + "\n".join("  " + line for line in entry["preview"].splitlines()[:6])
                for entry in shown
            )
            or f"No blocks of {args.block_lines}+ lines are repeated.",
        }


class DeadCodeTool(_QualityTool):
    name = "dead_code"
    description = (
        "Python functions and classes that nothing in the project references. "
        "Candidates for deletion — check for dynamic use before believing it."
    )
    examples = ("what code is unused?", "find dead functions")

    class Args(ToolArgs):
        path: str = Field(default=".")
        include_private: bool = Field(
            default=False, description="Also report names starting with an underscore."
        )
        limit: int = Field(default=50, ge=1, le=500)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        root = ctx.resolve_path(args.path)

        def _analyse() -> tuple[list[dict[str, Any]], int]:
            defined: dict[str, tuple[str, int]] = {}
            corpus: list[str] = []
            files = 0
            for path in _walk(root, suffixes={".py", ".pyi"}):
                text = _read(path)
                if not text:
                    continue
                files += 1
                corpus.append(text)
                try:
                    tree = ast.parse(text)
                except SyntaxError:
                    continue
                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        name = node.name
                        if name.startswith("__") and name.endswith("__"):
                            continue  # dunders are called by the language
                        if not args.include_private and name.startswith("_"):
                            continue
                        if any(
                            isinstance(d, ast.Name) and d.id in {"overload", "abstractmethod"}
                            for d in node.decorator_list
                        ):
                            continue
                        defined[name] = (str(path), node.lineno)

            haystack = "\n".join(corpus)
            unused = []
            for name, (path, line) in defined.items():
                # One occurrence is the definition itself.
                if len(re.findall(rf"\b{re.escape(name)}\b", haystack)) <= 1:
                    unused.append({"name": name, "file": path, "line": line})
            unused.sort(key=lambda entry: (entry["file"], entry["line"]))
            return unused, files

        unused, files = await to_thread(_analyse)
        shown = unused[: args.limit]
        return {
            "path": str(root),
            "files_analysed": files,
            "count": len(unused),
            "unused": shown,
            "summary": (
                "\n".join(f"{entry['file']}:{entry['line']}  {entry['name']}" for entry in shown)
                or "Nothing appears unused."
            )
            + (
                "\n\nThese are referenced nowhere by name. Anything called through "
                "getattr, a plugin registry, or an entry point will show up here "
                "and should not be deleted."
                if shown
                else ""
            ),
        }


class CommentQualityTool(_QualityTool):
    name = "comments"
    description = (
        "Assess the comments: how many restate the code instead of explaining it, "
        "how many are filler, and where a comment has drifted from what it describes."
    )
    examples = (
        "are the comments in this file any good?",
        "find useless comments",
        "check for AI-generated comment noise",
    )

    class Args(ToolArgs):
        path: str = Field(default=".")
        limit: int = Field(default=40, ge=1, le=300)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        root = ctx.resolve_path(args.path)

        def _analyse() -> dict[str, Any]:
            restating: list[dict[str, Any]] = []
            filler: list[dict[str, Any]] = []
            commented_out: list[dict[str, Any]] = []
            total = 0
            for path in _walk(root):
                lines = _read(path).splitlines()
                for index, line in enumerate(lines):
                    match = _LINE_COMMENT.match(line)
                    if not match:
                        continue
                    body = match.group(2).strip()
                    if not body:
                        continue
                    total += 1
                    entry = {"file": str(path), "line": index + 1, "text": truncate(body, 120)}
                    if _looks_like_code(body):
                        commented_out.append(entry)
                    elif _RESTATING.match(body) and _restates(body, lines, index):
                        restating.append(entry)
                    elif _FILLER.search(body):
                        filler.append(entry)
            return {
                "total": total,
                "restating": restating,
                "filler": filler,
                "commented_out": commented_out,
            }

        found = await to_thread(_analyse)
        noise = len(found["restating"]) + len(found["filler"])
        lines = [
            f"{found['total']} comments; {noise} carry no information "
            f"({noise / max(1, found['total']):.0%}), "
            f"{len(found['commented_out'])} are commented-out code."
        ]
        for label, key in (
            ("Restating the code below them", "restating"),
            ("Filler", "filler"),
            ("Commented-out code (delete it — version control remembers)", "commented_out"),
        ):
            entries = found[key][: args.limit]
            if entries:
                lines.append("")
                lines.append(f"{label}:")
                lines += [f"  {e['file']}:{e['line']}  {e['text']}" for e in entries]
        return {
            "path": str(root),
            "total_comments": found["total"],
            "noise_count": noise,
            "restating": found["restating"][: args.limit],
            "filler": found["filler"][: args.limit],
            "commented_out": found["commented_out"][: args.limit],
            "summary": "\n".join(lines),
        }


class NamingTool(_QualityTool):
    name = "naming"
    description = (
        "Names that do not say what the thing is: placeholders, single letters "
        "outside loops, and inconsistent conventions within a file."
    )
    examples = ("are the names in this code any good?", "find badly named variables")

    class Args(ToolArgs):
        path: str = Field(default=".")
        limit: int = Field(default=40, ge=1, le=300)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        root = ctx.resolve_path(args.path)

        def _analyse() -> dict[str, Any]:
            placeholders: list[dict[str, Any]] = []
            inconsistent: list[dict[str, Any]] = []
            for path in _walk(root, suffixes={".py", ".pyi"}):
                text = _read(path)
                try:
                    tree = ast.parse(text)
                except SyntaxError:
                    continue
                styles: Counter[str] = Counter()
                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        styles[_naming_style(node.name)] += 1
                        if _BAD_NAMES.match(node.name):
                            placeholders.append(
                                {"file": str(path), "line": node.lineno, "name": node.name,
                                 "kind": "function"}
                            )
                        for argument in node.args.args:
                            if _BAD_NAMES.match(argument.arg) and argument.arg not in {"self", "cls"}:
                                placeholders.append(
                                    {"file": str(path), "line": node.lineno,
                                     "name": argument.arg, "kind": "parameter"}
                                )
                    elif isinstance(node, ast.ClassDef) and _naming_style(node.name) != "PascalCase":
                        inconsistent.append(
                            {"file": str(path), "line": node.lineno, "name": node.name,
                             "issue": "classes are conventionally PascalCase"}
                        )
                    elif isinstance(node, ast.Assign):
                        for target in node.targets:
                            if isinstance(target, ast.Name) and _BAD_NAMES.match(target.id):
                                placeholders.append(
                                    {"file": str(path), "line": node.lineno,
                                     "name": target.id, "kind": "variable"}
                                )
                if len(styles) > 1 and sum(styles.values()) > 4:
                    dominant, count = styles.most_common(1)[0]
                    minority = sum(styles.values()) - count
                    if minority and minority <= count:
                        inconsistent.append(
                            {
                                "file": str(path),
                                "line": 1,
                                "name": f"{minority} function(s)",
                                "issue": f"file is mostly {dominant}; some names are not",
                            }
                        )
            return {"placeholders": placeholders, "inconsistent": inconsistent}

        found = await to_thread(_analyse)
        lines = []
        if found["placeholders"]:
            lines.append("Placeholder names (they describe nothing):")
            lines += [
                f"  {e['file']}:{e['line']}  {e['name']} ({e['kind']})"
                for e in found["placeholders"][: args.limit]
            ]
        if found["inconsistent"]:
            lines.append("")
            lines.append("Convention mismatches:")
            lines += [
                f"  {e['file']}:{e['line']}  {e['name']} — {e['issue']}"
                for e in found["inconsistent"][: args.limit]
            ]
        return {
            "path": str(root),
            "placeholder_count": len(found["placeholders"]),
            "inconsistent_count": len(found["inconsistent"]),
            "placeholders": found["placeholders"][: args.limit],
            "inconsistent": found["inconsistent"][: args.limit],
            "summary": "\n".join(lines) or "Nothing obviously wrong with the naming.",
        }


class TodoTool(_QualityTool):
    name = "todos"
    description = "Every TODO, FIXME, HACK and XXX in the project, grouped by kind."
    examples = ("what's left to do in this code?", "find all the FIXMEs")

    class Args(ToolArgs):
        path: str = Field(default=".")
        kind: str = Field(default="", description="Only this marker, e.g. FIXME.")
        limit: int = Field(default=60, ge=1, le=500)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        root = ctx.resolve_path(args.path)

        def _scan() -> list[dict[str, Any]]:
            found = []
            for path in _walk(root):
                for index, line in enumerate(_read(path).splitlines()):
                    match = _TODO.search(line)
                    if not match:
                        continue
                    marker, note = match.group(1).upper(), match.group(2).strip()
                    if args.kind and marker != args.kind.upper():
                        continue
                    found.append(
                        {
                            "marker": marker,
                            "file": str(path),
                            "line": index + 1,
                            "note": truncate(note, 160) or "(no description)",
                        }
                    )
            return found

        found = await to_thread(_scan)
        by_marker = Counter(entry["marker"] for entry in found)
        shown = found[: args.limit]
        return {
            "path": str(root),
            "count": len(found),
            "by_marker": dict(by_marker),
            "items": shown,
            "summary": (
                " | ".join(f"{marker}: {count}" for marker, count in by_marker.most_common())
                + "\n\n"
                + "\n".join(
                    f"{e['marker']:<10} {e['file']}:{e['line']}  {e['note']}" for e in shown
                )
            )
            if found
            else "No TODO markers found.",
        }


class ReviewChecklistTool(_QualityTool):
    name = "review"
    description = (
        "Run every quality check over a path at once and report what the numbers "
        "say, so a review can start from the measurable problems."
    )
    timeout = 600.0
    examples = ("review this codebase", "what's wrong with this project?")

    class Args(ToolArgs):
        path: str = Field(default=".")
        complexity_threshold: int = Field(default=12, ge=1, le=100)
        length_threshold: int = Field(default=80, ge=5, le=1000)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        metrics = await MetricsTool().execute(
            MetricsTool.Args(path=args.path, limit=5), ctx
        )
        complexity = await ComplexityTool().execute(
            ComplexityTool.Args(path=args.path, threshold=args.complexity_threshold, limit=10), ctx
        )
        long_functions = await LongFunctionsTool().execute(
            LongFunctionsTool.Args(path=args.path, threshold=args.length_threshold, limit=10), ctx
        )
        duplication = await DuplicationTool().execute(
            DuplicationTool.Args(path=args.path, limit=5), ctx
        )
        comments = await CommentQualityTool().execute(
            CommentQualityTool.Args(path=args.path, limit=5), ctx
        )
        todos = await TodoTool().execute(TodoTool.Args(path=args.path, limit=5), ctx)

        findings = []
        if complexity["over_threshold"]:
            findings.append(
                f"{complexity['over_threshold']} function(s) at or above complexity "
                f"{args.complexity_threshold} — each needs that many tests to cover"
            )
        if long_functions["count"]:
            findings.append(
                f"{long_functions['count']} function(s) over {args.length_threshold} lines"
            )
        if duplication["count"]:
            findings.append(f"{duplication['count']} duplicated block(s)")
        if comments["noise_count"]:
            findings.append(
                f"{comments['noise_count']} comment(s) that restate the code rather than explain it"
            )
        if comments["commented_out"]:
            findings.append(f"{len(comments['commented_out'])} block(s) of commented-out code")
        if todos["count"]:
            findings.append(f"{todos['count']} TODO/FIXME marker(s)")

        return {
            "path": str(ctx.resolve_path(args.path)),
            "metrics": metrics["totals"],
            "comment_ratio": metrics["comment_ratio"],
            "findings": findings,
            "complexity": complexity["functions"][:10],
            "long_functions": long_functions["functions"][:10],
            "duplication": duplication["duplicates"][:5],
            "todos": todos["by_marker"],
            "summary": (
                metrics["summary"].split("\n\n")[0]
                + "\n\n"
                + ("Findings:\n" + "\n".join(f"  - {item}" for item in findings)
                   if findings
                   else "Nothing measurable stands out.")
                + "\n\nWorst functions by complexity:\n"
                + (
                    "\n".join(
                        f"  {f['complexity']:>3}  {f['name']} ({f['file']}:{f['line']})"
                        for f in complexity["functions"][:8]
                    )
                    or "  (none over threshold)"
                )
            ),
        }


# --------------------------------------------------------------------------- #
# Analysis helpers
# --------------------------------------------------------------------------- #
def _python_functions(path: Path, text: str) -> list[dict[str, Any]]:
    """Exact complexity and length, from the AST."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    functions = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        complexity = 1
        for child in ast.walk(node):
            if isinstance(child, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler)):
                complexity += 1
            elif isinstance(child, ast.BoolOp):
                complexity += len(child.values) - 1
            elif isinstance(child, (ast.IfExp, ast.Assert)):
                complexity += 1
            elif isinstance(child, ast.comprehension):
                complexity += 1 + len(child.ifs)
            elif isinstance(child, ast.match_case):
                complexity += 1
        end = getattr(node, "end_lineno", node.lineno) or node.lineno
        functions.append(
            {
                "name": node.name,
                "file": str(path),
                "line": node.lineno,
                "lines": end - node.lineno + 1,
                "complexity": complexity,
                "exact": True,
            }
        )
    return functions


_BRACE_SIGNATURE = re.compile(
    r"^[\w:<>,\s\*&~\[\]]*?\b(\w+)\s*\([^;]*?\)\s*(?:const|noexcept|override|final|\s)*\{\s*$"
)


def _brace_functions(path: Path, text: str) -> list[dict[str, Any]]:
    """Approximate function extents in a brace language, by tracking depth.

    Lexical, not syntactic: string literals containing braces and some macro
    shapes will confuse it. Good enough to rank functions by size; not good
    enough to be quoted as fact, which is why every result carries exact=False.
    """
    lines = text.splitlines()
    functions: list[dict[str, Any]] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        match = _BRACE_SIGNATURE.match(line.strip())
        if not match or match.group(1) in {"if", "for", "while", "switch", "catch", "else"}:
            index += 1
            continue
        depth = 0
        start = index
        complexity = 1
        for cursor in range(index, len(lines)):
            body = re.sub(r'"(?:[^"\\]|\\.)*"', '""', lines[cursor])
            depth += body.count("{") - body.count("}")
            complexity += len(_BRANCH_KEYWORDS.findall(body))
            if depth <= 0 and cursor > index:
                functions.append(
                    {
                        "name": match.group(1),
                        "file": str(path),
                        "line": start + 1,
                        "lines": cursor - start + 1,
                        "complexity": complexity,
                        "exact": False,
                    }
                )
                index = cursor
                break
        index += 1
    return functions


def _merge_windows(
    windows: list[tuple[list[tuple[str, int]], str]], block_lines: int
) -> list[dict[str, Any]]:
    """Collapse overlapping windows into one finding per duplicated region.

    A 20-line copy-paste produces fifteen overlapping 6-line windows. Reporting
    all fifteen turns one real problem into fifteen fake ones, so consecutive
    windows whose locations all advance together are merged into a single entry
    that reports the true length of the duplicated region.
    """
    windows.sort(key=lambda entry: entry[0])
    merged: list[dict[str, Any]] = []
    current: list[tuple[str, int]] | None = None
    length = 0
    preview = ""

    def _flush() -> None:
        if current is None:
            return
        merged.append(
            {
                "lines": length,
                "occurrences": len(current),
                "locations": [f"{path}:{line}" for path, line in current][:10],
                "preview": truncate(preview, 400),
            }
        )

    for locations, block in windows:
        follows = (
            current is not None
            and len(locations) == len(current)
            and all(
                path == previous_path and line == previous_line + 1
                for (path, line), (previous_path, previous_line) in zip(
                    locations, current, strict=True
                )
            )
        )
        if follows:
            current = locations
            length += 1
            continue
        _flush()
        current, length, preview = locations, block_lines, block
    _flush()

    merged.sort(key=lambda entry: (entry["lines"], entry["occurrences"]), reverse=True)
    return merged


def _looks_like_code(comment: str) -> bool:
    """Is this comment a line of code somebody disabled rather than a note?"""
    if len(comment) < 6 or comment.endswith((".", "?", "!", ":")):
        return False
    signals = (
        comment.endswith((";", "{", "}", ");")),
        bool(re.match(r"^(if|for|while|return|import|from|def|class|var|let|const|public|private)\b", comment)),
        bool(re.search(r"\w+\s*\([^)]*\)\s*;?$", comment)) and " " not in comment.split("(")[0],
        bool(re.search(r"^\w+(\.\w+)+\s*\(", comment)),
        bool(re.match(r"^\w+\s*=\s*\S", comment)) and comment.count(" ") <= 6,
        # A declaration with an initialiser: "int x = 5", "auto it = begin()".
        bool(re.match(r"^[\w:<>\*&]+(\s+[\w:<>\*&]+)*\s+\w+\s*=\s*\S", comment))
        and comment.count(" ") <= 8,
    )
    return sum(bool(signal) for signal in signals) >= 1


#: Words that appear in every sentence and in no identifier.
_STOP_WORDS = frozenset(
    {
        "the", "and", "for", "with", "from", "into", "this", "that", "these",
        "those", "its", "not", "but", "are", "was", "were", "has", "have",
        "will", "can", "all", "any", "one", "two", "out", "off", "per", "via",
    }
)


def _restates(comment: str, lines: Sequence[str], index: int) -> bool:
    """Does the comment just name what the next line of code already says?"""
    following = ""
    for candidate in lines[index + 1 : index + 3]:
        if candidate.strip() and not _LINE_COMMENT.match(candidate):
            following = candidate.strip().lower()
            break
    if not following:
        return False
    # Function words are in every sentence and in no identifier; leaving them in
    # dilutes the overlap and hides the restatement this is looking for.
    words = set(re.findall(r"[a-z]{3,}", comment.lower())) - _STOP_WORDS
    if not words:
        return False
    code_words = set(re.findall(r"[a-z]{3,}", following))
    overlap = len(words & code_words) / len(words)
    return overlap >= 0.5


def _naming_style(name: str) -> str:
    if re.fullmatch(r"[a-z_][a-z0-9_]*", name):
        return "snake_case"
    if re.fullmatch(r"[A-Z][A-Za-z0-9]*", name):
        return "PascalCase"
    if re.fullmatch(r"[a-z]+([A-Z][a-z0-9]*)+", name):
        return "camelCase"
    if re.fullmatch(r"[A-Z][A-Z0-9_]*", name):
        return "SCREAMING_CASE"
    return "mixed"


class QualitySkill(Skill):
    """Measure the countable parts of code quality."""

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="quality",
            description="Measure code quality: complexity, function length, "
            "duplication, dead code, comment quality, naming and TODOs.",
            version="1.0.0",
            permissions=frozenset({Permission.FILESYSTEM_READ}),
            examples=(
                "review this codebase",
                "which functions are too complex?",
                "find duplicated code",
                "are these comments actually useful?",
            ),
            tags=("quality", "review", "development", "refactoring"),
            builtin=True,
        )

    def build_tools(self) -> Sequence[Tool]:
        return [
            MetricsTool(),
            ComplexityTool(),
            LongFunctionsTool(),
            DuplicationTool(),
            DeadCodeTool(),
            CommentQualityTool(),
            NamingTool(),
            TodoTool(),
            ReviewChecklistTool(),
        ]


SKILL = QualitySkill()

__all__ = ["CODE_SUFFIXES", "SKILL", "SKIP_DIRS", "QualitySkill"]
