"""Tool routing: choosing which tools the model gets to see.

A catalogue of three hundred tools cannot be handed to a model in full.  The
schemas alone would dominate the context window, and a model shown three hundred
options picks worse than one shown thirty — the wrong tool is easier to find
when there are more of them.

So the router scores the catalogue against the request and passes a shortlist.
Scoring is lexical and deterministic: no model call, no embedding, nothing that
can fail or cost money on the hot path.  It leans on the metadata every tool
already declares — name, skill, tags, examples, description — which is exactly
what that metadata is for.

Three things keep it honest:

* Under the limit, everything is offered. Routing only kicks in when it must.
* Pinned tools are always offered, so a skill can guarantee its entry point.
* Session affinity nudges tools the run already used successfully, because
  follow-up requests usually stay in the same area.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from glaze.core.types import JSONObject, Permission
from glaze.core.utils.text import truncate
from glaze.observability.logging import get_logger
from glaze.tools.base import FunctionSchema, Tool

if TYPE_CHECKING:  # pragma: no cover - typing only
    from glaze.tools.registry import ToolRegistry

_log = get_logger("tools.router")

#: Words that carry no routing signal. Kept small on purpose — an aggressive
#: stop list throws away the verbs, and the verb is usually the whole request.
_NOISE = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "for", "to", "of", "in", "on", "at",
        "by", "with", "from", "into", "about", "is", "are", "was", "were", "be",
        "been", "being", "do", "does", "did", "doing", "have", "has", "had",
        "having", "i", "me", "my", "you", "your", "it", "its", "this", "that",
        "these", "those", "please", "can", "could", "would", "should", "will",
        "shall", "may", "might",
    }
)  # fmt: skip

_TOKEN = re.compile(r"[a-z0-9_]+")


@dataclass(slots=True)
class Route:
    """One scored candidate, with why it scored."""

    tool: Tool
    score: float
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> JSONObject:
        return {
            "tool": self.tool.qualified_name,
            "score": round(self.score, 2),
            "reasons": self.reasons,
        }


@dataclass(slots=True)
class ToolHealth:
    """The result of probing one tool."""

    tool: str
    ok: bool
    detail: str = ""
    skill: str | None = None

    def render(self) -> str:
        return f"{'ok  ' if self.ok else 'FAIL'} {self.tool}" + (f" — {self.detail}" if self.detail else "")

    def to_dict(self) -> JSONObject:
        return {"tool": self.tool, "ok": self.ok, "detail": self.detail, "skill": self.skill}


class ToolRouter:
    """Selects a relevant subset of the catalogue for a request."""

    #: How much each metadata field contributes per matching word.
    WEIGHTS = {
        "name": 4.0,
        "skill": 3.0,
        "tag": 2.5,
        "example": 2.0,
        "description": 1.0,
    }

    def __init__(
        self,
        registry: ToolRegistry,
        *,
        limit: int = 40,
        affinity_bonus: float = 1.5,
    ) -> None:
        self.registry = registry
        self.limit = limit
        self.affinity_bonus = affinity_bonus
        #: Tools used successfully this session, most recent last.
        self._recent: list[str] = []

    # -- feedback ------------------------------------------------------------ #
    def record_use(self, tool: str, *, ok: bool = True) -> None:
        """Tell the router a tool was used, so related follow-ups route better."""
        if not ok:
            # A tool that just failed is not a good default for the next turn.
            self._recent = [name for name in self._recent if name != tool]
            return
        self._recent = [name for name in self._recent if name != tool][-9:]
        self._recent.append(tool)

    def reset(self) -> None:
        self._recent.clear()

    # -- routing -------------------------------------------------------------- #
    def rank(
        self,
        prompt: str,
        *,
        granted: Iterable[Permission] | None = None,
        include_unavailable: bool = False,
    ) -> list[Route]:
        """Score every visible tool against the prompt, best first."""
        candidates = (
            self.registry.all()
            if include_unavailable
            else self.registry.visible(granted=granted)
        )
        words = _tokenise(prompt)
        routes = [self._score(tool, words) for tool in candidates]
        routes.sort(key=lambda route: (route.score, route.tool.qualified_name), reverse=True)
        return routes

    def select(
        self,
        prompt: str,
        *,
        limit: int | None = None,
        granted: Iterable[Permission] | None = None,
        pinned: Sequence[str] = (),
        min_score: float = 0.5,
    ) -> list[Tool]:
        """The shortlist to offer the model for this request.

        Returns the full catalogue when it already fits, so small installations
        never pay for routing they do not need.
        """
        cap = self.limit if limit is None else limit
        available = self.registry.visible(granted=granted)
        if len(available) <= cap:
            return available

        chosen: list[Tool] = []
        seen: set[str] = set()

        for name in pinned:
            tool = self.registry.try_get(name)
            if tool is not None and tool.qualified_name not in seen:
                chosen.append(tool)
                seen.add(tool.qualified_name)

        for route in self.rank(prompt, granted=granted):
            if len(chosen) >= cap:
                break
            if route.tool.qualified_name in seen or route.score < min_score:
                continue
            chosen.append(route.tool)
            seen.add(route.tool.qualified_name)

        if len(chosen) < min(cap, 8):
            # Nothing matched well. Rather than starve the model, top up with the
            # safest general-purpose tools so it can still look something up.
            for tool in available:
                if len(chosen) >= min(cap, 8):
                    break
                if tool.qualified_name not in seen and not tool.permissions:
                    chosen.append(tool)
                    seen.add(tool.qualified_name)
        return chosen

    def schemas(
        self,
        prompt: str,
        *,
        limit: int | None = None,
        granted: Iterable[Permission] | None = None,
        pinned: Sequence[str] = (),
    ) -> list[FunctionSchema]:
        tools = self.select(prompt, limit=limit, granted=granted, pinned=pinned)
        return [tool.schema() for tool in tools]

    def explain(self, prompt: str, *, limit: int = 10, granted: Iterable[Permission] | None = None) -> str:
        """Human-readable routing decision — for ``glaze tools --why``."""
        routes = [route for route in self.rank(prompt, granted=granted) if route.score > 0][:limit]
        if not routes:
            return f"No tool matches {truncate(prompt, 60)!r}."
        return "\n".join(
            f"{route.score:6.2f}  {route.tool.qualified_name:<28} {', '.join(route.reasons)}"
            for route in routes
        )

    # -- scoring --------------------------------------------------------------- #
    def _score(self, tool: Tool, words: set[str]) -> Route:
        reasons: list[str] = []
        score = 0.0

        name_words = _tokenise(tool.name)
        hits = words & name_words
        if hits:
            score += self.WEIGHTS["name"] * len(hits)
            reasons.append("name:" + ",".join(sorted(hits)))

        if tool.skill:
            skill_hits = words & _tokenise(tool.skill)
            if skill_hits:
                score += self.WEIGHTS["skill"] * len(skill_hits)
                reasons.append("skill:" + ",".join(sorted(skill_hits)))

        tag_hits = words & {tag.lower() for tag in tool.tags}
        if tag_hits:
            score += self.WEIGHTS["tag"] * len(tag_hits)
            reasons.append("tag:" + ",".join(sorted(tag_hits)))

        for example in tool.examples:
            example_hits = words & _tokenise(example)
            if len(example_hits) >= 2:
                # One shared word with an example is a coincidence; two is a signal.
                score += self.WEIGHTS["example"] * len(example_hits)
                reasons.append("example:" + truncate(example, 40))
                break

        # Only the first sentence: the rest is caveats and argument notes, which
        # match everything and discriminate nothing.
        summary = tool.description.split(".")[0]
        description_hits = words & _tokenise(summary)
        if description_hits:
            score += self.WEIGHTS["description"] * len(description_hits)
            reasons.append("describes:" + ",".join(sorted(description_hits)))

        if tool.qualified_name in self._recent:
            position = self._recent.index(tool.qualified_name)
            score += self.affinity_bonus * (position + 1) / len(self._recent)
            reasons.append("recent")

        return Route(tool=tool, score=score, reasons=reasons)

    # -- health ---------------------------------------------------------------- #
    async def health(
        self,
        *,
        granted: Iterable[Permission] | None = None,
        only_failing: bool = False,
    ) -> list[ToolHealth]:
        """Probe every tool that declares a health check.

        Tools that do not override :meth:`Tool.health` report ok without doing
        any work, so this is cheap enough to run on startup and from ``doctor``.
        """
        results: list[ToolHealth] = []
        for tool in self.registry.visible(granted=granted):
            try:
                ok, detail = await tool.health()
            except Exception as exc:  # noqa: BLE001 - a broken probe is a health failure
                ok, detail = False, f"{type(exc).__name__}: {exc}"
            if ok and only_failing:
                continue
            results.append(
                ToolHealth(tool=tool.qualified_name, ok=ok, detail=detail, skill=tool.skill)
            )
        return results


def _tokenise(text: str) -> set[str]:
    """Lowercase word set, minus noise, with snake_case split into parts."""
    words = set()
    for token in _TOKEN.findall((text or "").lower()):
        if token in _NOISE or len(token) < 2:
            continue
        words.add(token)
        if "_" in token:
            words.update(part for part in token.split("_") if len(part) > 2)
    return words


def route_summary(routes: Sequence[Route]) -> dict[str, Any]:
    return {
        "considered": len(routes),
        "matched": sum(1 for route in routes if route.score > 0),
        "top": [route.to_dict() for route in routes[:5]],
    }


__all__ = ["Route", "ToolHealth", "ToolRouter", "route_summary"]
