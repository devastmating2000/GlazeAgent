"""Which language server to run, and how to say it is not installed.

One registry entry per language: the command, what to install if it is absent,
and how to recognise a project root. The root matters more than it looks — a
server started at the wrong directory resolves imports against the wrong tree
and confidently reports that half the codebase does not exist.

Servers are listed in preference order. The first one on PATH wins, so a
machine with both `pyright` and `pylsp` uses pyright without being configured.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from glaze.core.optional import which


@dataclass(frozen=True, slots=True)
class ServerSpec:
    """How to start one language server."""

    name: str
    command: tuple[str, ...]
    languages: tuple[str, ...]
    suffixes: tuple[str, ...]
    install: str
    #: Files whose presence marks the project root for this language.
    root_markers: tuple[str, ...] = ()
    #: Passed as `initializationOptions`.
    options: dict = field(default_factory=dict)

    @property
    def available(self) -> bool:
        return which(self.command[0]) is not None

    def resolved(self) -> tuple[str, ...]:
        binary = which(self.command[0])
        return (binary, *self.command[1:]) if binary else self.command


SERVERS: tuple[ServerSpec, ...] = (
    ServerSpec(
        name="pyright",
        command=("pyright-langserver", "--stdio"),
        languages=("python",),
        suffixes=(".py", ".pyi"),
        install="npm install -g pyright",
        root_markers=("pyproject.toml", "setup.py", "setup.cfg", "requirements.txt"),
        options={
            "python": {
                "analysis": {
                    "autoSearchPaths": True,
                    "useLibraryCodeForTypes": True,
                    # Analysing the whole tree on open makes the first query
                    # wait for the entire project; we only ask about open files.
                    "diagnosticMode": "openFilesOnly",
                }
            }
        },
    ),
    ServerSpec(
        name="pylsp",
        command=("pylsp",),
        languages=("python",),
        suffixes=(".py", ".pyi"),
        install="pip install python-lsp-server",
        root_markers=("pyproject.toml", "setup.py", "setup.cfg"),
    ),
    ServerSpec(
        name="clangd",
        command=("clangd", "--background-index"),
        languages=("c", "cpp", "objective-c"),
        suffixes=(".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh", ".hxx", ".m", ".mm"),
        install="apt install clangd / brew install llvm",
        # clangd needs compile_commands.json to know the flags; without it,
        # every include resolves to nothing and diagnostics are noise.
        root_markers=("compile_commands.json", "compile_flags.txt", "CMakeLists.txt", ".clangd"),
    ),
    ServerSpec(
        name="rust-analyzer",
        command=("rust-analyzer",),
        languages=("rust",),
        suffixes=(".rs",),
        install="rustup component add rust-analyzer",
        root_markers=("Cargo.toml",),
    ),
    ServerSpec(
        name="gopls",
        command=("gopls",),
        languages=("go",),
        suffixes=(".go",),
        install="go install golang.org/x/tools/gopls@latest",
        root_markers=("go.mod", "go.work"),
    ),
    ServerSpec(
        name="typescript-language-server",
        command=("typescript-language-server", "--stdio"),
        languages=("typescript", "javascript"),
        suffixes=(".ts", ".tsx", ".js", ".jsx", ".mjs"),
        install="npm install -g typescript-language-server typescript",
        root_markers=("tsconfig.json", "jsconfig.json", "package.json"),
    ),
    ServerSpec(
        name="lua-language-server",
        command=("lua-language-server",),
        languages=("lua",),
        suffixes=(".lua",),
        install="apt install lua-language-server",
        root_markers=(".luarc.json",),
    ),
    ServerSpec(
        name="zls",
        command=("zls",),
        languages=("zig",),
        suffixes=(".zig",),
        install="https://github.com/zigtools/zls",
        root_markers=("build.zig",),
    ),
)

#: LSP wants a languageId string per document; these are the standard ones.
LANGUAGE_IDS = {
    ".py": "python", ".pyi": "python",
    ".c": "c", ".h": "c",
    ".cc": "cpp", ".cpp": "cpp", ".cxx": "cpp",
    ".hpp": "cpp", ".hh": "cpp", ".hxx": "cpp",
    ".m": "objective-c", ".mm": "objective-cpp",
    ".rs": "rust", ".go": "go", ".lua": "lua", ".zig": "zig",
    ".ts": "typescript", ".tsx": "typescriptreact",
    ".js": "javascript", ".jsx": "javascriptreact", ".mjs": "javascript",
}


def language_id(path: Path | str) -> str:
    return LANGUAGE_IDS.get(Path(path).suffix.lower(), "plaintext")


def for_path(path: Path | str, *, installed_only: bool = True) -> ServerSpec | None:
    """The best server for this file, or None."""
    suffix = Path(path).suffix.lower()
    candidates = [spec for spec in SERVERS if suffix in spec.suffixes]
    if installed_only:
        candidates = [spec for spec in candidates if spec.available]
    return candidates[0] if candidates else None


def missing_hint(path: Path | str) -> str:
    """What to install so this file becomes analysable."""
    suffix = Path(path).suffix.lower()
    options = [spec for spec in SERVERS if suffix in spec.suffixes]
    if not options:
        return f"no language server is configured for {suffix or 'this file type'}"
    return (
        f"no language server for {suffix} is installed. Install one of: "
        + "; ".join(f"{spec.name} ({spec.install})" for spec in options)
    )


def find_root(path: Path | str, spec: ServerSpec, *, fallback: Path | None = None) -> Path:
    """Walk up for a marker file; fall back to the workspace, then the parent.

    Starting a server at the wrong root is the difference between "go to
    definition works" and "every import is unresolved", so this looks for the
    language's own markers before anything generic.
    """
    start = Path(path).resolve()
    directory = start if start.is_dir() else start.parent
    markers = (*spec.root_markers, ".git")
    for candidate in (directory, *directory.parents):
        if any((candidate / marker).exists() for marker in markers):
            return candidate
    return fallback or directory


def describe_all() -> list[dict]:
    return [
        {
            "name": spec.name,
            "languages": list(spec.languages),
            "installed": spec.available,
            "install": spec.install,
        }
        for spec in SERVERS
    ]


__all__ = [
    "LANGUAGE_IDS",
    "SERVERS",
    "ServerSpec",
    "describe_all",
    "find_root",
    "for_path",
    "language_id",
    "missing_hint",
]
