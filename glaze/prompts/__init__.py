"""Prompt library.

Prompts live in Markdown files next to this module rather than in string
literals, so they can be read, diffed and overridden without touching Python.
Users can shadow any prompt by dropping a file with the same name into
``<data_dir>/prompts/``.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from string import Template
from typing import Any

from glaze.core.errors import ConfigError

_BUILTIN_DIR = Path(__file__).parent
_override_dir: Path | None = None


def set_override_directory(path: Path | str | None) -> None:
    """Point the loader at a user prompt directory (checked first)."""
    global _override_dir  # noqa: PLW0603 - module-level configuration
    _override_dir = Path(path).expanduser() if path else None
    load.cache_clear()


@lru_cache(maxsize=32)
def load(name: str) -> str:
    """Load a prompt template by name (without the ``.md`` suffix)."""
    filename = f"{name}.md"
    if _override_dir is not None:
        candidate = _override_dir / filename
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8")
    builtin = _BUILTIN_DIR / filename
    if not builtin.is_file():
        raise ConfigError(f"unknown prompt {name!r}", details={"searched": str(builtin)})
    return builtin.read_text(encoding="utf-8")


def render(name: str, **values: Any) -> str:
    """Load and substitute ``$placeholders``.

    Uses :class:`string.Template` rather than ``str.format`` because prompts
    contain plenty of literal braces (JSON examples) and no dollar signs.
    Missing placeholders render as empty strings and surrounding blank lines are
    collapsed, so optional sections disappear cleanly.
    """
    template = Template(load(name))
    substituted = template.safe_substitute(
        {key: ("" if value is None else str(value)) for key, value in values.items()}
    )
    # Drop placeholders the caller did not supply, then tidy the gaps.
    import re

    substituted = re.sub(r"\$\{?[a-zA-Z_][a-zA-Z0-9_]*\}?", "", substituted)
    return re.sub(r"\n{3,}", "\n\n", substituted).strip()


def available() -> list[str]:
    names = {p.stem for p in _BUILTIN_DIR.glob("*.md")}
    if _override_dir is not None and _override_dir.is_dir():
        names |= {p.stem for p in _override_dir.glob("*.md")}
    return sorted(names)


__all__ = ["available", "load", "render", "set_override_directory"]
