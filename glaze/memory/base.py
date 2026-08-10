"""Memory primitives shared by every layer.

Glaze keeps four kinds of memory, all stored as :class:`MemoryRecord` rows in one
place and distinguished by :class:`MemoryKind`:

============  ===========================================================
kind          what it holds
============  ===========================================================
``PREFERENCE`` durable user settings — favourite browser, work hours
``FACT``       semantic memory: things learned about the user or world
``EPISODE``    episodic memory: a completed task, its plan and outcome
``NOTE``       free-form things the user explicitly asked to remember
``SUMMARY``    compressed older conversation, produced by the short-term buffer
============  ===========================================================

Keeping one row type means one index, one search path and one retention policy.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Protocol, runtime_checkable

from glaze.core.types import JSONObject, new_id, utc_now


class MemoryKind(str, Enum):
    PREFERENCE = "preference"
    FACT = "fact"
    EPISODE = "episode"
    NOTE = "note"
    SUMMARY = "summary"

    @classmethod
    def parse(cls, value: str | MemoryKind) -> MemoryKind:
        if isinstance(value, MemoryKind):
            return value
        return cls(str(value).strip().lower())


@dataclass(slots=True)
class MemoryRecord:
    """One remembered thing."""

    content: str
    kind: MemoryKind = MemoryKind.NOTE
    id: str = field(default_factory=lambda: new_id("mem"))
    #: Stable lookup key — used by preferences (``"browser"``) for upsert.
    key: str | None = None
    metadata: JSONObject = field(default_factory=dict)
    #: 0..1; biases recall ranking and survives retention pruning longer.
    importance: float = 0.5
    created_at: datetime = field(default_factory=utc_now)
    updated_at: datetime = field(default_factory=utc_now)
    accessed_at: datetime | None = None
    access_count: int = 0
    embedding: list[float] | None = None
    session_id: str | None = None

    def touch(self) -> None:
        self.accessed_at = utc_now()
        self.access_count += 1

    def to_dict(self, *, include_embedding: bool = False) -> JSONObject:
        payload: JSONObject = {
            "id": self.id,
            "kind": self.kind.value,
            "key": self.key,
            "content": self.content,
            "metadata": self.metadata,
            "importance": self.importance,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "access_count": self.access_count,
        }
        if include_embedding and self.embedding is not None:
            payload["embedding"] = self.embedding
        return payload

    def render(self) -> str:
        """One-line form used when injecting memory into a prompt."""
        prefix = {
            MemoryKind.PREFERENCE: "Preference",
            MemoryKind.FACT: "Fact",
            MemoryKind.EPISODE: "Past task",
            MemoryKind.NOTE: "Note",
            MemoryKind.SUMMARY: "Earlier",
        }[self.kind]
        if self.key:
            return f"{prefix} ({self.key}): {self.content}"
        return f"{prefix}: {self.content}"


@dataclass(slots=True)
class SearchResult:
    record: MemoryRecord
    score: float

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<SearchResult {self.score:.3f} {self.record.content[:50]!r}>"


@runtime_checkable
class MemoryStore(Protocol):
    """Persistence contract.

    The bundled implementation is SQLite-backed; a Postgres/pgvector or
    Chroma-backed store can be substituted without touching anything above.
    """

    async def initialise(self) -> None: ...

    async def add(self, record: MemoryRecord) -> MemoryRecord: ...

    async def get(self, record_id: str) -> MemoryRecord | None: ...

    async def get_by_key(self, key: str, kind: MemoryKind) -> MemoryRecord | None: ...

    async def update(self, record: MemoryRecord) -> MemoryRecord: ...

    async def delete(self, record_id: str) -> bool: ...

    async def list(
        self,
        *,
        kind: MemoryKind | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[MemoryRecord]: ...

    async def search(
        self,
        query_embedding: Sequence[float] | None,
        *,
        query_text: str = "",
        kinds: Sequence[MemoryKind] | None = None,
        limit: int = 10,
        min_score: float = 0.0,
    ) -> list[SearchResult]: ...

    async def count(self, kind: MemoryKind | None = None) -> int: ...

    async def prune(self, older_than_days: int) -> int: ...

    async def aclose(self) -> None: ...


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Turns text into vectors for semantic recall."""

    dimensions: int

    async def embed(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def embed_one(self, text: str) -> list[float]: ...


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity in the range ``[-1, 1]`` (0 for degenerate input)."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b, strict=False):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a <= 0 or norm_b <= 0:
        return 0.0
    return dot / ((norm_a**0.5) * (norm_b**0.5))


__all__ = [
    "EmbeddingProvider",
    "MemoryKind",
    "MemoryRecord",
    "MemoryStore",
    "SearchResult",
    "cosine_similarity",
]
