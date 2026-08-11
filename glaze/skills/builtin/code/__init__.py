"""Understanding a codebase: structure, symbols, metrics and quality tools.

These are the questions you ask about code you did not write — "how big is
this?", "where is that function defined?", "what's left unfinished?". They are
answered by reading files rather than by asking a model, so they are fast, exact
and free.

Formatting and linting shell out to whatever the project already uses (ruff,
black, prettier, eslint) rather than imposing a choice.
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.process import run
from glaze.core.types import Permission, RiskLevel
from glaze.core.utils.asyncio_utils import to_thread
from glaze.skills.base import Skill, SkillManifest
from glaze.tools.base import Tool, ToolArgs, ToolContext

#: extension → language, for the metrics and symbol tools.
LANGUAGES = {
    ".py": "Python", ".js": "JavaScript", ".ts": "TypeScript", ".tsx": "TypeScript",
    ".jsx": "JavaScript", ".rs": "Rust", ".go": "Go", ".java": "Java", ".rb": "Ruby",
    ".c": "C", ".h": "C", ".cpp": "C++", ".hpp": "C++", ".cs": "C#", ".php": "PHP",
    ".swift": "Swift", ".kt": "Kotlin", ".scala": "Scala", ".sh": "Shell",
    ".sql": "SQL", ".html": "HTML", ".css": "CSS", ".scss": "SCSS",
    ".md": "Markdown", ".yaml": "YAML", ".yml": "YAML", ".json": "JSON", ".toml": "TOML",
}

SKIP_DIRS = {
    ".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", "target", "vendor", ".next",
}

TODO_PATTERN = re.compile(r"\b(TODO|FIXME|HACK|XXX|BUG|NOTE)\b[:\s]*(.{0,160})")


def _walk(root: Path, *, extensions: set[str] | None = None, limit: int = 5000) -> list[Path]:
    """Collect source files, skipping build output and dependency directories."""
    found: list[Path] = []
    for path in root.rglob("*"):
        if len(found) >= limit:
            break
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS or part.startswith(".") for part in path.relative_to(root).parts[:-1]):
            continue
        if extensions and path.suffix.lower() not in extensions:
            continue
        found.append(path)
    return found


class CodeStatsTool(Tool):
    name = "stats"
    description = (
        "Line and file counts per language for a project. Use this to size up a "
        "codebase before diving in."
    )
    permissions = frozenset({Permission.FILESYSTEM_READ})
    risk = RiskLevel.SAFE
    tags = ("development",)
    examples = ("how big is this project?", "what languages is this written in?")

    class Args(ToolArgs):
        directory: str = Field(default=".", description="Project root.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        root = ctx.resolve_path(args.directory)
        if not root.is_dir():
            raise ToolExecutionError(f"{root} is not a directory")

        def _collect() -> dict[str, Any]:
            by_language: dict[str, dict[str, int]] = {}
            total_lines = total_files = 0
            for path in _walk(root):
                language = LANGUAGES.get(path.suffix.lower())
                if language is None:
                    continue
                try:
                    lines = sum(1 for _ in path.open("r", encoding="utf-8", errors="ignore"))
                except OSError:
                    continue
                entry = by_language.setdefault(language, {"files": 0, "lines": 0})
                entry["files"] += 1
                entry["lines"] += lines
                total_files += 1
                total_lines += lines
            ordered = dict(
                sorted(by_language.items(), key=lambda kv: kv[1]["lines"], reverse=True)
            )
            return {"languages": ordered, "total_files": total_files, "total_lines": total_lines}

        stats = await to_thread(_collect)
        lines = [
            f"{name}: {data['lines']:,} lines in {data['files']} files"
            for name, data in stats["languages"].items()
        ]
        return {
            **stats,
            "directory": str(root),
            "summary": f"{stats['total_lines']:,} lines across {stats['total_files']} files\n"
            + "\n".join(lines[:12]),
        }


class CodeTreeTool(Tool):
    name = "tree"
    description = "Directory tree of a project, skipping build output and dependencies."
    permissions = frozenset({Permission.FILESYSTEM_READ})
    risk = RiskLevel.SAFE
    tags = ("development",)

    class Args(ToolArgs):
        directory: str = "."
        max_depth: int = Field(default=3, ge=1, le=8)
        max_entries: int = Field(default=200, ge=10, le=2000)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        root = ctx.resolve_path(args.directory)
        if not root.is_dir():
            raise ToolExecutionError(f"{root} is not a directory")

        def _render() -> list[str]:
            lines: list[str] = [root.name + "/"]

            def walk(directory: Path, prefix: str, depth: int) -> None:
                if depth > args.max_depth or len(lines) >= args.max_entries:
                    return
                try:
                    entries = sorted(
                        (e for e in directory.iterdir() if e.name not in SKIP_DIRS and not e.name.startswith(".")),
                        key=lambda e: (e.is_file(), e.name.lower()),
                    )
                except PermissionError:
                    return
                for index, entry in enumerate(entries):
                    if len(lines) >= args.max_entries:
                        lines.append(f"{prefix}… (truncated)")
                        return
                    last = index == len(entries) - 1
                    lines.append(f"{prefix}{'└── ' if last else '├── '}{entry.name}"
                                 + ("/" if entry.is_dir() else ""))
                    if entry.is_dir():
                        walk(entry, prefix + ("    " if last else "│   "), depth + 1)

            walk(root, "", 1)
            return lines

        lines = await to_thread(_render)
        return {"directory": str(root), "entries": len(lines), "tree": "\n".join(lines)}


class CodeSymbolsTool(Tool):
    name = "symbols"
    description = (
        "List the functions, classes and methods defined in a Python file, with "
        "line numbers and docstring summaries."
    )
    permissions = frozenset({Permission.FILESYSTEM_READ})
    risk = RiskLevel.SAFE
    tags = ("development", "python")
    examples = ("what does this module define?",)

    class Args(ToolArgs):
        path: str = Field(description="Python file to inspect.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        path = ctx.resolve_path(args.path)
        if not path.is_file():
            raise ToolExecutionError(f"{path} does not exist")
        if path.suffix != ".py":
            raise ToolExecutionError("symbols currently understands Python files only")

        def _parse() -> list[dict[str, Any]]:
            source = path.read_text(encoding="utf-8", errors="replace")
            try:
                tree = ast.parse(source)
            except SyntaxError as exc:
                raise ToolExecutionError(f"{path} has a syntax error on line {exc.lineno}") from exc

            symbols: list[dict[str, Any]] = []

            def visit(node: ast.AST, parent: str = "") -> None:
                for child in ast.iter_child_nodes(node):
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        kind = "class" if isinstance(child, ast.ClassDef) else "function"
                        if parent and kind == "function":
                            kind = "method"
                        doc = (ast.get_docstring(child) or "").strip().split("\n")[0]
                        name = f"{parent}.{child.name}" if parent else child.name
                        symbols.append(
                            {"name": name, "kind": kind, "line": child.lineno, "doc": doc[:120]}
                        )
                        if isinstance(child, ast.ClassDef):
                            visit(child, name)

            visit(tree)
            return symbols

        symbols = await to_thread(_parse)
        return {
            "path": str(path),
            "count": len(symbols),
            "symbols": symbols,
            "summary": "\n".join(
                f"{s['line']:>5}  {s['kind']:<8} {s['name']}" for s in symbols[:60]
            )
            or "No top-level definitions.",
        }


class CodeFindDefinitionTool(Tool):
    name = "find_definition"
    description = (
        "Find where a function, class or constant is defined across a project. "
        "Use this instead of guessing a file path."
    )
    permissions = frozenset({Permission.FILESYSTEM_READ})
    risk = RiskLevel.SAFE
    tags = ("development",)
    examples = ("where is ToolExecutor defined?",)

    class Args(ToolArgs):
        symbol: str = Field(description="The name to look for.")
        directory: str = "."
        limit: int = Field(default=20, ge=1, le=100)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        root = ctx.resolve_path(args.directory)
        symbol = re.escape(args.symbol)
        # Definition forms across the common languages, not merely a mention.
        pattern = re.compile(
            rf"^\s*(?:async\s+)?(?:def|class|fn|func|function|type|struct|interface|enum)\s+{symbol}\b"
            rf"|^\s*(?:export\s+)?(?:const|let|var)\s+{symbol}\s*[:=]"
            rf"|^{symbol}\s*[:=]",
            re.MULTILINE,
        )

        def _search() -> list[dict[str, Any]]:
            hits: list[dict[str, Any]] = []
            for path in _walk(root, extensions=set(LANGUAGES)):
                try:
                    text = path.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                if args.symbol not in text:
                    continue
                for match in pattern.finditer(text):
                    line_number = text.count("\n", 0, match.start()) + 1
                    hits.append(
                        {
                            "path": str(path),
                            "line": line_number,
                            "text": text.splitlines()[line_number - 1].strip()[:160],
                        }
                    )
                    if len(hits) >= args.limit:
                        return hits
            return hits

        hits = await to_thread(_search)
        return {
            "symbol": args.symbol,
            "count": len(hits),
            "definitions": hits,
            "summary": "\n".join(f"{h['path']}:{h['line']}  {h['text']}" for h in hits)
            or f"No definition of {args.symbol!r} found.",
        }


class CodeTodosTool(Tool):
    name = "todos"
    description = "Collect TODO, FIXME, HACK and XXX comments across a project."
    permissions = frozenset({Permission.FILESYSTEM_READ})
    risk = RiskLevel.SAFE
    tags = ("development",)
    examples = ("what's left to do in this codebase?",)

    class Args(ToolArgs):
        directory: str = "."
        kinds: list[str] = Field(
            default_factory=lambda: ["TODO", "FIXME", "HACK", "XXX", "BUG"],
        )
        limit: int = Field(default=100, ge=1, le=1000)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        root = ctx.resolve_path(args.directory)
        wanted = {k.upper() for k in args.kinds}

        def _scan() -> list[dict[str, Any]]:
            found: list[dict[str, Any]] = []
            for path in _walk(root, extensions=set(LANGUAGES)):
                try:
                    text = path.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                for number, line in enumerate(text.splitlines(), 1):
                    match = TODO_PATTERN.search(line)
                    if match and match.group(1).upper() in wanted:
                        found.append(
                            {
                                "path": str(path.relative_to(root)),
                                "line": number,
                                "kind": match.group(1).upper(),
                                "text": match.group(2).strip()[:160],
                            }
                        )
                        if len(found) >= args.limit:
                            return found
            return found

        items = await to_thread(_scan)
        by_kind = Counter(item["kind"] for item in items)
        return {
            "count": len(items),
            "by_kind": dict(by_kind),
            "items": items,
            "summary": "\n".join(
                f"{i['path']}:{i['line']}  [{i['kind']}] {i['text']}" for i in items[:40]
            )
            or "No outstanding markers.",
        }


class CodeDependenciesTool(Tool):
    name = "dependencies"
    description = (
        "Read a project's declared dependencies from pyproject.toml, "
        "requirements.txt, package.json or Cargo.toml."
    )
    permissions = frozenset({Permission.FILESYSTEM_READ})
    risk = RiskLevel.SAFE
    tags = ("development",)

    class Args(ToolArgs):
        directory: str = "."

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        root = ctx.resolve_path(args.directory)

        def _read() -> dict[str, Any]:
            found: dict[str, Any] = {}
            pyproject = root / "pyproject.toml"
            if pyproject.is_file():
                import tomllib

                data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
                project = data.get("project", {})
                found["python"] = {
                    "requires_python": project.get("requires-python"),
                    "dependencies": project.get("dependencies", []),
                    "optional": {k: len(v) for k, v in (project.get("optional-dependencies") or {}).items()},
                }
            requirements = root / "requirements.txt"
            if requirements.is_file():
                found.setdefault("python", {})["requirements_txt"] = [
                    line.strip()
                    for line in requirements.read_text(encoding="utf-8").splitlines()
                    if line.strip() and not line.startswith("#")
                ]
            package_json = root / "package.json"
            if package_json.is_file():
                import json

                data = json.loads(package_json.read_text(encoding="utf-8"))
                found["node"] = {
                    "dependencies": data.get("dependencies", {}),
                    "devDependencies": data.get("devDependencies", {}),
                }
            cargo = root / "Cargo.toml"
            if cargo.is_file():
                import tomllib

                data = tomllib.loads(cargo.read_text(encoding="utf-8"))
                found["rust"] = data.get("dependencies", {})
            return found

        manifests = await to_thread(_read)
        if not manifests:
            return {"found": False, "summary": f"No dependency manifest found in {root}."}
        lines = []
        for ecosystem, data in manifests.items():
            count = sum(len(v) if isinstance(v, (list, dict)) else 0 for v in data.values())
            lines.append(f"{ecosystem}: {count} declared")
        return {"found": True, "manifests": manifests, "summary": "\n".join(lines)}


class CodeFormatTool(Tool):
    name = "format"
    description = (
        "Format code with the project's formatter (ruff, black or prettier). "
        "Modifies files in place."
    )
    permissions = frozenset({Permission.FILESYSTEM_WRITE, Permission.SHELL_EXEC})
    risk = RiskLevel.MEDIUM
    parallel_safe = False
    tags = ("development",)

    class Args(ToolArgs):
        path: str = Field(default=".", description="File or directory to format.")
        formatter: str = Field(default="auto", description="auto | ruff | black | prettier")
        check_only: bool = Field(default=False, description="Report changes without applying them.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        import shutil

        target = ctx.resolve_path(args.path)
        choice = args.formatter
        if choice == "auto":
            choice = next(
                (name for name in ("ruff", "black", "prettier") if shutil.which(name)), ""
            )
        if not choice:
            raise ToolExecutionError(
                "no formatter found. Install one: pip install ruff (or black), npm i -g prettier"
            )

        commands = {
            "ruff": ["ruff", "format", *(["--check"] if args.check_only else []), str(target)],
            "black": ["black", *(["--check"] if args.check_only else []), str(target)],
            "prettier": ["prettier", "--check" if args.check_only else "--write", str(target)],
        }
        if choice not in commands:
            raise ToolExecutionError(f"unknown formatter {choice!r}")

        result = await run(commands[choice], timeout=120)
        return {
            "formatter": choice,
            "ok": result.ok,
            "check_only": args.check_only,
            "output": result.output[:4000],
            "summary": result.output[:600] or f"{choice} made no changes.",
        }


class CodeLintTool(Tool):
    name = "lint"
    description = "Run the project's linter (ruff, flake8 or eslint) and report findings."
    permissions = frozenset({Permission.FILESYSTEM_READ, Permission.SHELL_EXEC})
    risk = RiskLevel.LOW
    tags = ("development",)
    examples = ("are there any lint errors?",)

    class Args(ToolArgs):
        path: str = "."
        linter: str = Field(default="auto", description="auto | ruff | flake8 | eslint | mypy")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        import shutil

        target = ctx.resolve_path(args.path)
        choice = args.linter
        if choice == "auto":
            choice = next(
                (name for name in ("ruff", "flake8", "eslint") if shutil.which(name)), ""
            )
        if not choice:
            raise ToolExecutionError("no linter found. Install one: pip install ruff")

        commands = {
            "ruff": ["ruff", "check", str(target)],
            "flake8": ["flake8", str(target)],
            "eslint": ["eslint", str(target)],
            "mypy": ["mypy", str(target)],
        }
        if choice not in commands:
            raise ToolExecutionError(f"unknown linter {choice!r}")

        result = await run(commands[choice], timeout=300)
        issues = [line for line in result.stdout.splitlines() if line.strip()]
        return {
            "linter": choice,
            "clean": result.ok,
            "issue_lines": len(issues),
            "output": "\n".join(issues[:200]),
            "summary": ("No issues." if result.ok else "\n".join(issues[:30])),
        }


class CodeTestTool(Tool):
    name = "test"
    description = (
        "Run the project's test suite (pytest, npm test or cargo test) and "
        "report the outcome."
    )
    permissions = frozenset({Permission.SHELL_EXEC})
    risk = RiskLevel.MEDIUM
    parallel_safe = False
    timeout = 900.0
    tags = ("development",)
    examples = ("do the tests pass?",)

    class Args(ToolArgs):
        directory: str = "."
        runner: str = Field(default="auto", description="auto | pytest | npm | cargo")
        pattern: str | None = Field(default=None, description="Only tests matching this.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        import shutil

        root = ctx.resolve_path(args.directory)
        choice = args.runner
        if choice == "auto":
            if (root / "pyproject.toml").exists() or (root / "tests").is_dir():
                choice = "pytest"
            elif (root / "package.json").exists():
                choice = "npm"
            elif (root / "Cargo.toml").exists():
                choice = "cargo"
            else:
                raise ToolExecutionError(f"could not tell how to run tests in {root}")

        commands = {
            "pytest": ["pytest", "-q", *(["-k", args.pattern] if args.pattern else [])],
            "npm": ["npm", "test"],
            "cargo": ["cargo", "test"],
        }
        if choice not in commands:
            raise ToolExecutionError(f"unknown runner {choice!r}")
        if not shutil.which(commands[choice][0]):
            raise ToolExecutionError(f"{commands[choice][0]} is not installed")

        result = await run(commands[choice], cwd=root, timeout=900)
        tail = "\n".join(result.stdout.splitlines()[-40:])
        return {
            "runner": choice,
            "passed": result.ok,
            "output": tail,
            "summary": ("Tests passed.\n" if result.ok else "Tests failed.\n") + tail[-1500:],
        }


class CodeSkill(Skill):
    """Read and reason about a codebase."""

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="code",
            description="Project structure, symbols, metrics, TODOs, dependencies, "
            "formatting, linting and tests.",
            version="1.0.0",
            permissions=frozenset(
                {Permission.FILESYSTEM_READ, Permission.FILESYSTEM_WRITE, Permission.SHELL_EXEC}
            ),
            examples=(
                "how big is this project?",
                "where is ToolExecutor defined?",
                "what TODOs are left?",
                "do the tests pass?",
            ),
            tags=("development",),
            builtin=True,
        )

    def build_tools(self) -> Sequence[Tool]:
        return [
            CodeStatsTool(),
            CodeTreeTool(),
            CodeSymbolsTool(),
            CodeFindDefinitionTool(),
            CodeTodosTool(),
            CodeDependenciesTool(),
            CodeFormatTool(),
            CodeLintTool(),
            CodeTestTool(),
        ]


SKILL = CodeSkill()

__all__ = ["SKILL", "CodeSkill"]
