"""Optional-dependency helpers.

Glaze's heavy capabilities (audio, vision, desktop automation) rest on packages
that cannot be installed everywhere — a headless server has no display, a CI box
has no microphone.  The rule is: **never import them at module scope**.  Skills
import them inside the tool body via :func:`require`, so a missing package
becomes an actionable message ("install glaze-agent[desktop]") delivered to the
model as an observation, instead of an ImportError at startup.
"""

from __future__ import annotations

import importlib
import shutil
import sys
from functools import lru_cache
from typing import Any

from glaze.core.errors import DependencyMissing


def require(module: str, *, feature: str, extra: str | None = None) -> Any:
    """Import ``module`` or raise :class:`DependencyMissing` with install advice."""
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise DependencyMissing(module, feature=feature, extra=extra) from exc


@lru_cache(maxsize=256)
def have(module: str) -> bool:
    """Is ``module`` importable?  Cached — used for capability probing."""
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError, ModuleNotFoundError):
        return False


def first_available(*modules: str) -> str | None:
    """Return the first importable module name, or ``None``."""
    for module in modules:
        if have(module):
            return module
    return None


@lru_cache(maxsize=256)
def which(command: str) -> str | None:
    """Locate an external binary (``notify-send``, ``playerctl``, ``tesseract``)."""
    return shutil.which(command)


def require_binary(command: str, *, feature: str, hint: str | None = None) -> str:
    """Locate a binary or raise with a platform-appropriate hint."""
    path = which(command)
    if path:
        return path
    raise DependencyMissing(
        command,
        feature=feature,
        extra=None,
    ) if hint is None else DependencyMissing(f"{command} ({hint})", feature=feature)


def platform_name() -> str:
    """``"linux"``, ``"macos"``, ``"windows"`` or ``"unknown"``."""
    if sys.platform.startswith("linux"):
        return "linux"
    if sys.platform == "darwin":
        return "macos"
    if sys.platform in ("win32", "cygwin"):
        return "windows"
    return "unknown"


def is_headless() -> bool:
    """True when no graphical session is available (SSH, container, CI)."""
    import os

    if platform_name() == "linux":
        return not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return False


__all__ = [
    "first_available",
    "have",
    "is_headless",
    "platform_name",
    "require",
    "require_binary",
    "which",
]
