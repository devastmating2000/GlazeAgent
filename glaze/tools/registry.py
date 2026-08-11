"""The catalogue of tools available to the agent.

Tools are namespaced by their owning skill (``filesystem.read_file``), which
keeps names collision-free as the skill ecosystem grows and lets whole skills be
unloaded atomically at runtime.

The registry is also where *filtering* happens: which tools a given run may see,
based on granted permissions and enabled skills.  Advertising a tool the user
has not permitted just invites the model to try it and fail.
"""

from __future__ import annotations

import fnmatch
from collections.abc import Iterable, Iterator

from glaze.core.errors import ToolNotFound
from glaze.core.types import Permission
from glaze.llm.base import FunctionSchema
from glaze.observability.logging import get_logger
from glaze.tools.base import Tool

_log = get_logger("tools.registry")


class ToolRegistry:
    """Name → tool mapping with skill grouping and permission-aware views."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}
        self._by_skill: dict[str, set[str]] = {}

    # -- registration ------------------------------------------------------ #
    def register(self, tool: Tool, *, skill: str | None = None, replace: bool = False) -> Tool:
        """Add ``tool`` to the catalogue.

        ``skill`` overrides the tool's own attribution, which is how the skill
        loader namespaces tools it instantiates.
        """
        if skill is not None:
            tool.skill = skill
        name = tool.qualified_name
        if not tool.name:
            raise ValueError(f"{type(tool).__name__} must define a non-empty `name`")
        if name in self._tools and not replace:
            raise ValueError(f"tool {name!r} is already registered")
        self._tools[name] = tool
        self._by_skill.setdefault(tool.skill or "", set()).add(name)
        _log.debug("tool registered", extra={"tool": name, "risk": tool.risk.label})
        return tool

    def register_all(self, tools: Iterable[Tool], *, skill: str | None = None) -> list[Tool]:
        return [self.register(t, skill=skill, replace=True) for t in tools]

    def unregister(self, name: str) -> None:
        tool = self._tools.pop(name, None)
        if tool is not None:
            self._by_skill.get(tool.skill or "", set()).discard(name)

    def unregister_skill(self, skill: str) -> int:
        """Remove every tool owned by ``skill`` (used by hot reload)."""
        names = list(self._by_skill.pop(skill, set()))
        for name in names:
            self._tools.pop(name, None)
        return len(names)

    # -- lookup ------------------------------------------------------------ #
    def get(self, name: str) -> Tool:
        """Resolve ``name``, tolerating a missing skill prefix.

        Models routinely drop the namespace and ask for ``read_file`` instead of
        ``filesystem.read_file``; resolving that (when unambiguous) avoids a
        wasted turn.
        """
        tool = self._tools.get(name)
        if tool is not None:
            return tool
        matches = [t for key, t in self._tools.items() if key.rsplit(".", 1)[-1] == name]
        if len(matches) == 1:
            return matches[0]

        # A model that invents `tasks.run` needs to be told what does exist, not
        # just that it was wrong. The suggestion goes into the observation the
        # agent loop feeds back, so the next turn can correct itself instead of
        # guessing again.
        suggestions = [t.qualified_name for t in matches] or self.similar(name)
        raise ToolNotFound(
            f"unknown tool {name!r}"
            + (f" (did you mean: {', '.join(suggestions)}?)" if suggestions else ""),
            details={
                "tool": name,
                "suggestions": suggestions,
                "available": sorted(self._tools)[:60],
            },
        )

    def similar(self, name: str, *, limit: int = 3) -> list[str]:
        """Registered tools whose names are close to ``name``.

        Compared on the leaf as well as the whole name, because a wrong guess is
        usually the right verb under the wrong skill — ``tasks.run`` for
        ``shell.run`` — and comparing only the qualified names misses that
        entirely.
        """
        import difflib

        leaf = name.rsplit(".", 1)[-1].lower()
        scored: list[tuple[float, str]] = []
        for key in self._tools:
            whole = difflib.SequenceMatcher(None, name.lower(), key.lower()).ratio()
            tail = difflib.SequenceMatcher(None, leaf, key.rsplit(".", 1)[-1].lower()).ratio()
            score = max(whole, tail * 0.95)  # a leaf match is good, but less certain
            if score >= 0.6:
                scored.append((score, key))
        scored.sort(key=lambda entry: (-entry[0], entry[1]))
        return [key for _score, key in scored[:limit]]

    def try_get(self, name: str) -> Tool | None:
        try:
            return self.get(name)
        except ToolNotFound:
            return None

    def has(self, name: str) -> bool:
        return self.try_get(name) is not None

    def __contains__(self, name: str) -> bool:  # pragma: no cover - sugar
        return self.has(name)

    def __len__(self) -> int:
        return len(self._tools)

    def __iter__(self) -> Iterator[Tool]:
        return iter(self._tools.values())

    # -- views ------------------------------------------------------------- #
    def all(self) -> list[Tool]:
        return sorted(self._tools.values(), key=lambda t: t.qualified_name)

    def skills(self) -> list[str]:
        return sorted(s for s in self._by_skill if s)

    def for_skill(self, skill: str) -> list[Tool]:
        return sorted(
            (self._tools[n] for n in self._by_skill.get(skill, set())),
            key=lambda t: t.qualified_name,
        )

    def search(self, query: str) -> list[Tool]:
        """Substring match over name, description and tags."""
        needle = query.lower().strip()
        if not needle:
            return self.all()
        return [
            tool
            for tool in self.all()
            if needle in tool.qualified_name.lower()
            or needle in tool.description.lower()
            or any(needle in tag.lower() for tag in tool.tags)
        ]

    def visible(
        self,
        *,
        granted: Iterable[Permission] | None = None,
        include: Iterable[str] = (),
        exclude: Iterable[str] = (),
    ) -> list[Tool]:
        """Tools the model should be told about for this run.

        A tool is visible when every permission it declares has been granted and
        it is not excluded by pattern.  ``include``, when non-empty, restricts to
        matching patterns.
        """
        granted_set = set(granted) if granted is not None else None
        include_patterns = list(include)
        exclude_patterns = list(exclude)

        result: list[Tool] = []
        for tool in self.all():
            name = tool.qualified_name
            if granted_set is not None and not tool.permissions <= granted_set:
                continue
            if exclude_patterns and any(fnmatch.fnmatchcase(name, p) for p in exclude_patterns):
                continue
            if include_patterns and not any(
                fnmatch.fnmatchcase(name, p) for p in include_patterns
            ):
                continue
            result.append(tool)
        return result

    def schemas(
        self,
        *,
        granted: Iterable[Permission] | None = None,
        include: Iterable[str] = (),
        exclude: Iterable[str] = (),
    ) -> list[FunctionSchema]:
        """Function schemas for the model, filtered like :meth:`visible`."""
        return [t.schema() for t in self.visible(granted=granted, include=include, exclude=exclude)]

    def catalogue(self, *, granted: Iterable[Permission] | None = None) -> str:
        """Compact plain-text listing used in system prompts."""
        allowed = {t.qualified_name for t in self.visible(granted=granted)}
        lines: list[str] = []
        for skill in [*self.skills(), ""]:
            tools = [t for t in self.for_skill(skill) if t.qualified_name in allowed]
            if not tools:
                continue
            lines.append(f"{skill or 'core'}:")
            lines.extend(
                f"  - {t.qualified_name}: {(t.description.strip().splitlines() or [''])[0]}"
                for t in tools
            )
        return "\n".join(lines)

    def missing_permissions(self, name: str, granted: Iterable[Permission]) -> list[Permission]:
        tool = self.get(name)
        return sorted(tool.permissions - set(granted), key=lambda p: p.value)


__all__ = ["ToolRegistry"]
