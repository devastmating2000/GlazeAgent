"""Working memory: what the agent knows *right now*, in this run.

Short-term memory is the conversation.  Long-term memory is what survives a
restart.  Working memory is neither: it is the scratchpad a run accumulates
while it works — the facts a tool just returned, the paths it created, the
values it needs three steps later.

Without it, a long run has only one way to remember what step 2 discovered:
keep step 2's entire raw output in the prompt forever.  That is how context
windows die.  Working memory lets the loop drop bulky observations and keep the
distilled fact, which is the whole point of context compression.

Entries are scored and evicted by relevance × recency, so the block handed to
the model stays a fixed size no matter how long the run goes on.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from glaze.core.types import JSONObject, utc_now
from glaze.core.utils.text import truncate

#: Entries below this confidence are never shown to the model unqualified.
UNRELIABLE = 0.4


@dataclass(slots=True)
class Fact:
    """One thing the agent learned during this run."""

    key: str
    value: Any
    source: str = "agent"
    confidence: float = 1.0
    at: datetime = field(default_factory=utc_now)
    #: Bumped on every read, so facts the run keeps consulting survive eviction.
    hits: int = 0

    def render(self) -> str:
        text = self.value if isinstance(self.value, str) else repr(self.value)
        line = f"{self.key}: {truncate(str(text), 220)}"
        if self.confidence < UNRELIABLE:
            return f"{line} (uncertain, from {self.source})"
        return line

    def to_dict(self) -> JSONObject:
        return {
            "key": self.key,
            "value": self.value if isinstance(self.value, (str, int, float, bool)) else str(self.value),
            "source": self.source,
            "confidence": round(self.confidence, 2),
            "at": self.at.isoformat(),
        }


@dataclass(slots=True)
class Artifact:
    """Something concrete the run produced: a file, a URL, a screenshot."""

    path: str
    kind: str = "file"
    description: str = ""
    at: datetime = field(default_factory=utc_now)

    def render(self) -> str:
        return f"{self.kind}: {self.path}" + (f" — {self.description}" if self.description else "")

    def to_dict(self) -> JSONObject:
        return {
            "path": self.path,
            "kind": self.kind,
            "description": self.description,
            "at": self.at.isoformat(),
        }


class WorkingMemory:
    """A bounded scratchpad for one run.

    Not thread-safe and deliberately not persistent — it dies with the run.
    Anything worth keeping is promoted to :class:`~glaze.memory.manager.MemoryManager`
    by the agent when the run finishes.
    """

    def __init__(self, *, capacity: int = 40, artifact_capacity: int = 20) -> None:
        self.capacity = capacity
        self.artifact_capacity = artifact_capacity
        self._facts: dict[str, Fact] = {}
        self._artifacts: list[Artifact] = []
        self._notes: list[str] = []

    # -- facts ------------------------------------------------------------- #
    def note(
        self,
        key: str,
        value: Any,
        *,
        source: str = "agent",
        confidence: float = 1.0,
    ) -> Fact:
        """Record a fact, replacing any earlier one under the same key.

        A later observation about the same thing is almost always the better
        one — a re-read of a file, a retry that finally worked — so overwriting
        is the right default rather than accumulating contradictions.
        """
        fact = Fact(
            key=_normalise_key(key),
            value=value,
            source=source,
            confidence=max(0.0, min(1.0, confidence)),
        )
        previous = self._facts.get(fact.key)
        if previous is not None:
            fact.hits = previous.hits
        self._facts[fact.key] = fact
        self._evict()
        return fact

    def get(self, key: str, default: Any = None) -> Any:
        fact = self._facts.get(_normalise_key(key))
        if fact is None:
            return default
        fact.hits += 1
        return fact.value

    def fact(self, key: str) -> Fact | None:
        return self._facts.get(_normalise_key(key))

    def forget(self, key: str) -> bool:
        return self._facts.pop(_normalise_key(key), None) is not None

    def search(self, query: str, *, limit: int = 8) -> list[Fact]:
        """Facts whose key or value mentions any word in the query."""
        words = {w for w in re.split(r"\W+", query.lower()) if len(w) > 2}
        if not words:
            return []
        scored: list[tuple[int, Fact]] = []
        for candidate in self._facts.values():
            haystack = f"{candidate.key} {candidate.value}".lower()
            score = sum(1 for word in words if word in haystack)
            if score:
                scored.append((score, candidate))
        scored.sort(key=lambda pair: (pair[0], pair[1].at), reverse=True)
        return [fact for _, fact in scored[:limit]]

    # -- artifacts and free notes ------------------------------------------ #
    def add_artifact(self, path: str, *, kind: str = "file", description: str = "") -> Artifact:
        artifact = Artifact(path=str(path), kind=kind, description=description)
        # The same file written twice is one artifact, most recent description wins.
        self._artifacts = [a for a in self._artifacts if a.path != artifact.path]
        self._artifacts.append(artifact)
        del self._artifacts[: max(0, len(self._artifacts) - self.artifact_capacity)]
        return artifact

    def add_note(self, text: str) -> None:
        """A free-form observation with no natural key."""
        cleaned = text.strip()
        if cleaned and cleaned not in self._notes:
            self._notes.append(cleaned)
            del self._notes[: max(0, len(self._notes) - self.capacity)]

    # -- views -------------------------------------------------------------- #
    @property
    def facts(self) -> list[Fact]:
        return sorted(self._facts.values(), key=lambda f: f.at)

    @property
    def artifacts(self) -> list[Artifact]:
        return list(self._artifacts)

    @property
    def notes(self) -> list[str]:
        return list(self._notes)

    def __len__(self) -> int:
        return len(self._facts)

    def __contains__(self, key: str) -> bool:
        return _normalise_key(key) in self._facts

    def __iter__(self) -> Iterator[Fact]:
        return iter(self.facts)

    def render(self, *, max_chars: int = 1200) -> str:
        """The block injected into the system prompt. Empty when nothing is known."""
        sections: list[str] = []
        if self._facts:
            lines = [f"- {fact.render()}" for fact in self.facts]
            sections.append("Known so far:\n" + "\n".join(lines))
        if self._notes:
            sections.append("Notes:\n" + "\n".join(f"- {note}" for note in self._notes[-8:]))
        if self._artifacts:
            lines = [f"- {artifact.render()}" for artifact in self._artifacts]
            sections.append("Produced this run:\n" + "\n".join(lines))
        block = "\n\n".join(sections)
        return truncate(block, max_chars) if block else ""

    def to_dict(self) -> JSONObject:
        return {
            "facts": [fact.to_dict() for fact in self.facts],
            "artifacts": [artifact.to_dict() for artifact in self._artifacts],
            "notes": self._notes,
        }

    def extend(self, facts: Iterable[Fact]) -> None:
        for fact in facts:
            self._facts[fact.key] = fact
        self._evict()

    def clear(self) -> None:
        self._facts.clear()
        self._artifacts.clear()
        self._notes.clear()

    # -- eviction ----------------------------------------------------------- #
    def _evict(self) -> None:
        """Drop the least useful facts once over capacity.

        Usefulness is hits first (a fact the run keeps reading is load-bearing),
        then recency.  Confidence breaks ties so a guess is dropped before a
        measurement.
        """
        overflow = len(self._facts) - self.capacity
        if overflow <= 0:
            return
        ranked = sorted(self._facts.values(), key=lambda f: (f.hits, f.at, f.confidence))
        for fact in ranked[:overflow]:
            self._facts.pop(fact.key, None)


def _normalise_key(key: str) -> str:
    """``Battery Level`` and ``battery_level`` are the same fact."""
    cleaned = re.sub(r"[^\w]+", "_", key.strip().lower()).strip("_")
    return cleaned or "fact"


__all__ = ["UNRELIABLE", "Artifact", "Fact", "WorkingMemory"]
