"""Skill contract.

A *skill* is a self-contained package of related tools — filesystem, Spotify,
weather — plus the metadata a user needs to decide whether to trust it.  Skills
are the unit of distribution and the unit of permission: enabling a skill grants
its declared permissions, and disabling one removes all of its tools atomically.

Adding a skill never requires touching the core.  Drop a folder into
``~/.local/share/glaze/skills/`` exposing a ``SKILL`` object (or a ``Skill``
subclass), and the loader picks it up on next start — or immediately, with hot
reload enabled.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from glaze.core.types import JSONObject, Permission
from glaze.tools.base import Tool

if TYPE_CHECKING:  # pragma: no cover - typing only
    from glaze.skills.context import SkillContext


@dataclass(slots=True)
class SkillManifest:
    """Everything a user (or a UI) needs to know about a skill before enabling it."""

    name: str
    description: str
    version: str = "0.1.0"
    author: str = ""
    #: Capabilities the skill's tools collectively require.
    permissions: frozenset[Permission] = field(default_factory=frozenset)
    #: Sample utterances — surfaced in `glaze skills show` and the system prompt.
    examples: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    #: Optional Python packages the skill needs; missing ones degrade the skill,
    #: they never break startup.
    requires: tuple[str, ...] = ()
    #: Pip extra that installs `requires`, e.g. "desktop".
    extra: str | None = None
    homepage: str = ""
    #: True for skills shipped with Glaze.
    builtin: bool = False
    #: Set by the loader for on-disk skills.
    path: Path | None = None

    def to_dict(self) -> JSONObject:
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "author": self.author,
            "permissions": sorted(p.value for p in self.permissions),
            "examples": list(self.examples),
            "tags": list(self.tags),
            "requires": list(self.requires),
            "extra": self.extra,
            "builtin": self.builtin,
            "path": str(self.path) if self.path else None,
        }


class Skill(ABC):
    """Base class for every skill."""

    #: Populated by :meth:`setup`; tools may read it via ``ToolContext.settings``.
    settings: JSONObject

    def __init__(self) -> None:
        self.settings = {}
        self._tools: list[Tool] | None = None
        self._available = True
        self._unavailable_reason: str | None = None

    # -- required ---------------------------------------------------------- #
    @property
    @abstractmethod
    def manifest(self) -> SkillManifest:
        """Static metadata.  Must be cheap: it is read before any setup."""

    @abstractmethod
    def build_tools(self) -> Sequence[Tool]:
        """Construct this skill's tools.

        Called once after :meth:`setup`.  Import heavy optional dependencies
        *inside* tool bodies, not here, so a skill with a missing package still
        loads and reports a useful error when used.
        """

    # -- lifecycle --------------------------------------------------------- #
    async def setup(self, ctx: "SkillContext") -> None:
        """Prepare the skill.

        Receives its slice of configuration (``skills.settings.<name>``) plus
        shared services.  Raise :class:`~glaze.core.errors.SkillLoadError` to
        refuse loading; call :meth:`mark_unavailable` to load in a degraded
        state instead.
        """
        self.settings = dict(ctx.settings)

    async def teardown(self) -> None:
        """Release resources (sessions, sockets, processes)."""
        return None

    async def health(self) -> tuple[bool, str]:
        """Report readiness for ``glaze doctor``."""
        if not self._available:
            return False, self._unavailable_reason or "unavailable"
        return True, "ok"

    # -- helpers ----------------------------------------------------------- #
    @property
    def name(self) -> str:
        return self.manifest.name

    @property
    def tools(self) -> list[Tool]:
        if self._tools is None:
            self._tools = list(self.build_tools())
            for tool in self._tools:
                tool.skill = self.name
        return self._tools

    def mark_unavailable(self, reason: str) -> None:
        """Load, but flag the skill as degraded (e.g. missing credentials)."""
        self._available = False
        self._unavailable_reason = reason

    @property
    def available(self) -> bool:
        return self._available

    def declared_permissions(self) -> frozenset[Permission]:
        """Manifest permissions unioned with those of the built tools."""
        collected = set(self.manifest.permissions)
        for tool in self.tools:
            collected |= tool.permissions
        return frozenset(collected)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<Skill {self.name} v{self.manifest.version} tools={len(self.tools)}>"


class SimpleSkill(Skill):
    """Skill built from a manifest and a list of tools — no subclassing needed.

    Convenient for small skills and for the decorator-based tool style::

        SKILL = SimpleSkill(
            SkillManifest(name="hello", description="Say hello."),
            [HelloTool()],
        )
    """

    def __init__(
        self,
        manifest: SkillManifest,
        tools: Iterable[Tool | type[Tool]],
        *,
        on_setup: Any = None,
    ) -> None:
        super().__init__()
        self._manifest = manifest
        self._factories = list(tools)
        self._on_setup = on_setup

    @property
    def manifest(self) -> SkillManifest:
        return self._manifest

    def build_tools(self) -> Sequence[Tool]:
        built: list[Tool] = []
        for entry in self._factories:
            built.append(entry() if isinstance(entry, type) else entry)
        return built

    async def setup(self, ctx: "SkillContext") -> None:
        await super().setup(ctx)
        if self._on_setup is not None:
            result = self._on_setup(self, ctx)
            if hasattr(result, "__await__"):
                await result


__all__ = ["Skill", "SkillManifest", "SimpleSkill"]
