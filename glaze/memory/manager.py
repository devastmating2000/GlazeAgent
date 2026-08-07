"""The memory façade the rest of Glaze talks to.

:class:`MemoryManager` unifies four layers behind a small API:

* **short-term** — :class:`~glaze.memory.short_term.ConversationBuffer`
* **long-term** — key/value preferences (``favourite browser``, ``work hours``)
* **episodic** — completed tasks, with enough detail to answer "how did we do
  this last time?" and to notice habits
* **semantic** — durable facts learned about the user

Everything persists through one :class:`~glaze.memory.base.MemoryStore` and is
retrieved through one embedding-backed search, so :meth:`context_for` can build
the memory block that goes into the system prompt in a single query.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from glaze.config.schema import MemoryConfig
from glaze.core.events import EventBus
from glaze.core.types import JSONObject, utc_now
from glaze.core.utils.text import truncate
from glaze.memory.base import MemoryKind, MemoryRecord, SearchResult
from glaze.memory.embeddings import create_embedder
from glaze.memory.short_term import ConversationBuffer
from glaze.memory.store import SqliteMemoryStore
from glaze.observability.logging import get_logger
from glaze.observability.tracing import Tracer, get_tracer

_log = get_logger("memory")


class MemoryManager:
    """Unified access to every memory layer."""

    def __init__(
        self,
        config: MemoryConfig | None = None,
        *,
        store: Any = None,
        embedder: Any = None,
        events: EventBus | None = None,
        tracer: Tracer | None = None,
        http_client: Any = None,
    ) -> None:
        self.config = config or MemoryConfig()
        self.store = store or SqliteMemoryStore(self.config.database)
        self.embedder = embedder or create_embedder(self.config.embeddings, http_client=http_client)
        self.conversation = ConversationBuffer(
            max_tokens=self.config.short_term_max_tokens,
            max_messages=self.config.short_term_max_messages,
            summarize_after_tokens=self.config.summarize_after_tokens,
        )
        self._events = events
        self._tracer = tracer or get_tracer()
        self._ready = False

    # -- lifecycle --------------------------------------------------------- #
    async def start(self) -> None:
        if self._ready:
            return
        await self.store.initialise()
        self._ready = True
        if self.config.retention_days:
            removed = await self.store.prune(self.config.retention_days)
            if removed:
                _log.info("applied retention policy", extra={"removed": removed})

    async def stop(self) -> None:
        await self.store.aclose()
        closer = getattr(self.embedder, "aclose", None)
        if closer is not None:
            await closer()
        self._ready = False

    async def __aenter__(self) -> "MemoryManager":
        await self.start()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.stop()

    # -- writing ----------------------------------------------------------- #
    async def remember(
        self,
        content: str,
        *,
        kind: MemoryKind | str = MemoryKind.NOTE,
        key: str | None = None,
        importance: float = 0.5,
        metadata: JSONObject | None = None,
        session_id: str | None = None,
    ) -> MemoryRecord:
        """Store something, embedding it for later semantic recall."""
        await self.start()
        record = MemoryRecord(
            content=content.strip(),
            kind=MemoryKind.parse(kind),
            key=key,
            importance=max(0.0, min(1.0, importance)),
            metadata=metadata or {},
            session_id=session_id,
        )
        record.embedding = await self.embedder.embed_one(_embedding_text(record))
        await self.store.add(record)
        _log.debug("memory stored", extra={"kind": record.kind.value, "key": key})
        if self._events is not None:
            self._events.emit_nowait(
                "memory.stored", source="memory", kind=record.kind.value, key=key
            )
        return record

    async def set_preference(self, key: str, value: Any, *, importance: float = 0.9) -> MemoryRecord:
        """Upsert a durable user preference."""
        return await self.remember(
            str(value),
            kind=MemoryKind.PREFERENCE,
            key=key,
            importance=importance,
            metadata={"raw": value} if not isinstance(value, str) else {},
        )

    async def get_preference(self, key: str, default: Any = None) -> Any:
        await self.start()
        record = await self.store.get_by_key(key, MemoryKind.PREFERENCE)
        if record is None:
            return default
        return record.metadata.get("raw", record.content)

    async def all_preferences(self) -> dict[str, str]:
        await self.start()
        records = await self.store.list(kind=MemoryKind.PREFERENCE, limit=200)
        return {r.key: r.content for r in records if r.key}

    async def forget_preference(self, key: str) -> bool:
        await self.start()
        return await self.store.delete_by_key(key, MemoryKind.PREFERENCE)

    async def record_episode(
        self,
        goal: str,
        *,
        outcome: str,
        success: bool,
        steps: Sequence[str] = (),
        tools_used: Sequence[str] = (),
        duration_s: float = 0.0,
        session_id: str | None = None,
    ) -> MemoryRecord:
        """Store a completed task so the agent can learn from it."""
        content = f"{goal} → {outcome}"
        return await self.remember(
            content,
            kind=MemoryKind.EPISODE,
            importance=0.6 if success else 0.4,
            metadata={
                "goal": goal,
                "outcome": outcome,
                "success": success,
                "steps": list(steps)[:20],
                "tools_used": list(tools_used)[:20],
                "duration_s": round(duration_s, 2),
                "hour": datetime.now(UTC).hour,
                "weekday": datetime.now(UTC).strftime("%A"),
            },
            session_id=session_id,
        )

    async def learn_fact(self, fact: str, *, importance: float = 0.7) -> MemoryRecord | None:
        """Store a durable fact, skipping near-duplicates.

        Without this check a long conversation deposits the same fact a dozen
        times and swamps recall.
        """
        await self.start()
        existing = await self.recall(fact, kinds=[MemoryKind.FACT], limit=1, min_score=0.85)
        if existing:
            record = existing[0].record
            record.importance = max(record.importance, importance)
            await self.store.update(record)
            return None
        return await self.remember(fact, kind=MemoryKind.FACT, importance=importance)

    # -- reading ----------------------------------------------------------- #
    async def recall(
        self,
        query: str,
        *,
        kinds: Sequence[MemoryKind] | None = None,
        limit: int | None = None,
        min_score: float | None = None,
        session_id: str | None = None,
    ) -> list[SearchResult]:
        """Semantic + keyword search across memory."""
        await self.start()
        if not query.strip():
            return []
        with self._tracer.span("memory.recall", query=truncate(query, 80)) as span:
            embedding = await self.embedder.embed_one(query)
            results = await self.store.search(
                embedding,
                query_text=query,
                kinds=kinds,
                limit=limit if limit is not None else self.config.recall_top_k,
                min_score=min_score if min_score is not None else self.config.recall_min_score,
                session_id=session_id,
            )
            span.set(hits=len(results), top_score=results[0].score if results else 0.0)
        for result in results:
            await self.store.touch(result.record.id)
        if self._events is not None and results:
            self._events.emit_nowait(
                "memory.recalled", source="memory", count=len(results), query=truncate(query, 80)
            )
        return results

    async def context_for(self, prompt: str, *, max_chars: int = 1500) -> str:
        """Build the memory block injected into the system prompt.

        Preferences come first (they are short and change behaviour), then the
        most relevant facts and past episodes.  Returns ``""`` when there is
        nothing worth including — an empty section wastes tokens and dilutes
        attention.
        """
        if not self.config.enabled:
            return ""
        await self.start()

        lines: list[str] = []
        preferences = await self.all_preferences()
        if preferences:
            lines.append("Known preferences:")
            lines.extend(f"  - {k}: {v}" for k, v in sorted(preferences.items()))

        kinds = [MemoryKind.FACT, MemoryKind.NOTE]
        if self.config.episodic:
            kinds.append(MemoryKind.EPISODE)
        results = await self.recall(prompt, kinds=kinds)
        if results:
            lines.append("Relevant memories:")
            lines.extend(f"  - {r.record.render()}" for r in results)

        return truncate("\n".join(lines), max_chars) if lines else ""

    async def habits(self, *, min_occurrences: int = 3) -> list[str]:
        """Mine episodic memory for recurring behaviour.

        Powers observations like "you usually open VS Code after boot" —
        frequency counting over stored episodes, not a learned model.
        """
        await self.start()
        episodes = await self.store.list(kind=MemoryKind.EPISODE, limit=500)
        tools = Counter()
        hours = Counter()
        for episode in episodes:
            for tool in episode.metadata.get("tools_used", []):
                tools[tool] += 1
            hour = episode.metadata.get("hour")
            if hour is not None:
                hours[int(hour)] += 1

        observations: list[str] = []
        for tool, count in tools.most_common(5):
            if count >= min_occurrences:
                observations.append(f"You often use {tool} ({count} times).")
        if hours:
            peak, count = hours.most_common(1)[0]
            if count >= min_occurrences:
                observations.append(f"You are most active around {peak:02d}:00 UTC.")
        return observations

    # -- conversation ------------------------------------------------------ #
    async def compact_conversation(self, llm: Any = None) -> bool:
        """Compress the short-term buffer, persisting the summary."""
        compacted = await self.conversation.compact(llm)
        if compacted and self.conversation.summary:
            await self.remember(
                self.conversation.summary,
                kind=MemoryKind.SUMMARY,
                importance=0.3,
            )
        return compacted

    # -- maintenance ------------------------------------------------------- #
    async def stats(self) -> dict[str, Any]:
        await self.start()
        return {
            "enabled": self.config.enabled,
            "counts": await self.store.stats(),
            "total": await self.store.count(),
            "conversation": self.conversation.stats(),
            "embedder": repr(self.embedder),
        }

    async def forget(self, record_id: str) -> bool:
        await self.start()
        return await self.store.delete(record_id)

    async def clear(self, kind: MemoryKind | str | None = None) -> int:
        await self.start()
        parsed = MemoryKind.parse(kind) if kind else None
        removed = await self.store.clear(parsed)
        if parsed is None:
            self.conversation.clear()
        return removed


def _embedding_text(record: MemoryRecord) -> str:
    """Include the key in the embedded text so ``get_preference``-style queries hit."""
    return f"{record.key}: {record.content}" if record.key else record.content


class NullMemoryManager:
    """No-op memory used when ``memory.enabled`` is false.

    Implements the same surface so nothing above needs a null check.
    """

    def __init__(self) -> None:
        self.config = MemoryConfig(enabled=False)
        self.conversation = ConversationBuffer()

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    async def remember(self, content: str, **kwargs: Any) -> MemoryRecord:
        return MemoryRecord(content=content)

    async def set_preference(self, key: str, value: Any, **kwargs: Any) -> MemoryRecord:
        return MemoryRecord(content=str(value), key=key)

    async def get_preference(self, key: str, default: Any = None) -> Any:
        return default

    async def all_preferences(self) -> dict[str, str]:
        return {}

    async def forget_preference(self, key: str) -> bool:
        return False

    async def record_episode(self, goal: str, **kwargs: Any) -> MemoryRecord:
        return MemoryRecord(content=goal, kind=MemoryKind.EPISODE)

    async def learn_fact(self, fact: str, **kwargs: Any) -> MemoryRecord | None:
        return None

    async def recall(self, query: str, **kwargs: Any) -> list[SearchResult]:
        return []

    async def context_for(self, prompt: str, **kwargs: Any) -> str:
        return ""

    async def habits(self, **kwargs: Any) -> list[str]:
        return []

    async def compact_conversation(self, llm: Any = None) -> bool:
        return await self.conversation.compact(llm)

    async def stats(self) -> dict[str, Any]:
        return {"enabled": False}

    async def forget(self, record_id: str) -> bool:
        return False

    async def clear(self, kind: Any = None) -> int:
        self.conversation.clear()
        return 0


__all__ = ["MemoryManager", "NullMemoryManager"]
