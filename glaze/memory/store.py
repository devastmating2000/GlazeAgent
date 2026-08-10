"""SQLite-backed memory store with hybrid vector + keyword search.

Why SQLite and not a vector database: a personal assistant's memory is measured
in thousands of rows, not millions.  SQLite is in the standard library, needs no
server, survives restarts, and brute-force cosine over a few thousand vectors
takes single-digit milliseconds.  When that stops being true, the
:class:`~glaze.memory.base.MemoryStore` protocol is the seam to swap.

Search is *hybrid*: a cosine score over embeddings blended with an FTS5 keyword
score.  Pure embedding search misses exact tokens (a filename, an ID); pure
keyword search misses paraphrase.  Together they cover both.

All SQLite calls run in a worker thread, so the event loop is never blocked.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import struct
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from glaze.core.errors import MemoryStoreError
from glaze.core.utils.asyncio_utils import to_thread
from glaze.memory.base import MemoryKind, MemoryRecord, SearchResult, cosine_similarity
from glaze.observability.logging import get_logger

_log = get_logger("memory.store")

SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id           TEXT PRIMARY KEY,
    kind         TEXT NOT NULL,
    key          TEXT,
    content      TEXT NOT NULL,
    metadata     TEXT NOT NULL DEFAULT '{}',
    importance   REAL NOT NULL DEFAULT 0.5,
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL,
    accessed_at  TEXT,
    access_count INTEGER NOT NULL DEFAULT 0,
    session_id   TEXT,
    embedding    BLOB
);
CREATE INDEX IF NOT EXISTS idx_memories_kind ON memories(kind);
CREATE INDEX IF NOT EXISTS idx_memories_key ON memories(kind, key);
CREATE INDEX IF NOT EXISTS idx_memories_created ON memories(created_at);
CREATE UNIQUE INDEX IF NOT EXISTS idx_memories_kind_key ON memories(kind, key)
    WHERE key IS NOT NULL;
"""

FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    content, key, id UNINDEXED, tokenize='porter unicode61'
);
"""


def _pack(vector: Sequence[float] | None) -> bytes | None:
    if not vector:
        return None
    return struct.pack(f"<{len(vector)}f", *vector)


def _unpack(blob: bytes | None) -> list[float] | None:
    if not blob:
        return None
    return list(struct.unpack(f"<{len(blob) // 4}f", blob))


class SqliteMemoryStore:
    """Durable memory store.  Safe to share across tasks; writes are serialised."""

    def __init__(self, path: str | Path | None = None) -> None:
        #: ``None`` / ``":memory:"`` gives an ephemeral store (used in tests).
        self.path = str(path) if path else ":memory:"
        self._connection: sqlite3.Connection | None = None
        self._lock = asyncio.Lock()
        self._fts_enabled = False

    # -- lifecycle --------------------------------------------------------- #
    async def initialise(self) -> None:
        def _connect() -> sqlite3.Connection:
            if self.path != ":memory:":
                Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(self.path, check_same_thread=False)
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=NORMAL")
            connection.executescript(SCHEMA)
            return connection

        self._connection = await to_thread(_connect)
        try:
            await to_thread(self._connection.executescript, FTS_SCHEMA)
            self._fts_enabled = True
        except sqlite3.OperationalError:
            # FTS5 is optional in some SQLite builds; keyword search degrades to LIKE.
            _log.info("sqlite FTS5 unavailable; using LIKE for keyword search")
            self._fts_enabled = False
        _log.debug("memory store ready", extra={"path": self.path, "fts": self._fts_enabled})

    def _require(self) -> sqlite3.Connection:
        if self._connection is None:
            raise MemoryStoreError("memory store used before initialise()")
        return self._connection

    async def aclose(self) -> None:
        if self._connection is not None:
            connection, self._connection = self._connection, None
            await to_thread(connection.close)

    # -- writes ------------------------------------------------------------ #
    async def add(self, record: MemoryRecord) -> MemoryRecord:
        connection = self._require()

        def _insert() -> None:
            with connection:
                connection.execute(
                    """
                    INSERT INTO memories
                        (id, kind, key, content, metadata, importance, created_at,
                         updated_at, accessed_at, access_count, session_id, embedding)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                    -- Two upsert paths. Re-saving a loaded record (update())
                    -- collides on the primary key; storing a preference under
                    -- an existing key collides on the partial unique index,
                    -- whose predicate the conflict target must repeat.
                    ON CONFLICT(id) DO UPDATE SET
                        content=excluded.content,
                        metadata=excluded.metadata,
                        importance=excluded.importance,
                        updated_at=excluded.updated_at,
                        embedding=excluded.embedding
                    ON CONFLICT(kind, key) WHERE key IS NOT NULL DO UPDATE SET
                        content=excluded.content,
                        metadata=excluded.metadata,
                        importance=excluded.importance,
                        updated_at=excluded.updated_at,
                        embedding=excluded.embedding
                    """,
                    (
                        record.id,
                        record.kind.value,
                        record.key,
                        record.content,
                        json.dumps(record.metadata, default=str),
                        record.importance,
                        record.created_at.isoformat(),
                        record.updated_at.isoformat(),
                        record.accessed_at.isoformat() if record.accessed_at else None,
                        record.access_count,
                        record.session_id,
                        _pack(record.embedding),
                    ),
                )
                if self._fts_enabled:
                    connection.execute("DELETE FROM memories_fts WHERE id = ?", (record.id,))
                    connection.execute(
                        "INSERT INTO memories_fts (content, key, id) VALUES (?,?,?)",
                        (record.content, record.key or "", record.id),
                    )

        async with self._lock:
            await to_thread(_insert)
        return record

    async def update(self, record: MemoryRecord) -> MemoryRecord:
        record.updated_at = datetime.now(UTC)
        return await self.add(record)

    async def delete(self, record_id: str) -> bool:
        connection = self._require()

        def _delete() -> int:
            with connection:
                cursor = connection.execute("DELETE FROM memories WHERE id = ?", (record_id,))
                if self._fts_enabled:
                    connection.execute("DELETE FROM memories_fts WHERE id = ?", (record_id,))
                return cursor.rowcount

        async with self._lock:
            return bool(await to_thread(_delete))

    async def delete_by_key(self, key: str, kind: MemoryKind) -> bool:
        record = await self.get_by_key(key, kind)
        return await self.delete(record.id) if record else False

    # -- reads ------------------------------------------------------------- #
    async def get(self, record_id: str) -> MemoryRecord | None:
        connection = self._require()
        row = await to_thread(
            lambda: connection.execute(
                "SELECT * FROM memories WHERE id = ?", (record_id,)
            ).fetchone()
        )
        return _to_record(row) if row else None

    async def get_by_key(self, key: str, kind: MemoryKind) -> MemoryRecord | None:
        connection = self._require()
        row = await to_thread(
            lambda: connection.execute(
                "SELECT * FROM memories WHERE kind = ? AND key = ?", (kind.value, key)
            ).fetchone()
        )
        return _to_record(row) if row else None

    async def list(
        self,
        *,
        kind: MemoryKind | None = None,
        limit: int = 100,
        offset: int = 0,
        order: str = "created_at DESC",
    ) -> list[MemoryRecord]:
        connection = self._require()
        # `order` is never user input — it comes from call sites in this package.
        safe_order = order if order in {"created_at DESC", "created_at ASC", "importance DESC", "access_count DESC"} else "created_at DESC"
        query = f"SELECT * FROM memories{{where}} ORDER BY {safe_order} LIMIT ? OFFSET ?"
        params: list[Any] = []
        where = ""
        if kind is not None:
            where = " WHERE kind = ?"
            params.append(kind.value)
        params.extend([limit, offset])
        rows = await to_thread(
            lambda: connection.execute(query.format(where=where), params).fetchall()
        )
        return [_to_record(row) for row in rows]

    async def count(self, kind: MemoryKind | None = None) -> int:
        connection = self._require()
        if kind is None:
            row = await to_thread(
                lambda: connection.execute("SELECT COUNT(*) AS n FROM memories").fetchone()
            )
        else:
            row = await to_thread(
                lambda: connection.execute(
                    "SELECT COUNT(*) AS n FROM memories WHERE kind = ?", (kind.value,)
                ).fetchone()
            )
        return int(row["n"]) if row else 0

    async def stats(self) -> dict[str, int]:
        connection = self._require()
        rows = await to_thread(
            lambda: connection.execute(
                "SELECT kind, COUNT(*) AS n FROM memories GROUP BY kind"
            ).fetchall()
        )
        return {row["kind"]: int(row["n"]) for row in rows}

    # -- search ------------------------------------------------------------ #
    async def search(
        self,
        query_embedding: Sequence[float] | None,
        *,
        query_text: str = "",
        kinds: Sequence[MemoryKind] | None = None,
        limit: int = 10,
        min_score: float = 0.0,
        session_id: str | None = None,
    ) -> list[SearchResult]:
        """Hybrid search: 0.7 × cosine + 0.3 × keyword, then importance-weighted."""
        connection = self._require()
        kind_values = [k.value for k in kinds] if kinds else None

        def _candidates() -> list[sqlite3.Row]:
            query = "SELECT * FROM memories"
            clauses: list[str] = []
            params: list[Any] = []
            if kind_values:
                clauses.append(f"kind IN ({','.join('?' * len(kind_values))})")
                params.extend(kind_values)
            if session_id:
                clauses.append("(session_id IS NULL OR session_id = ?)")
                params.append(session_id)
            if clauses:
                query += " WHERE " + " AND ".join(clauses)
            # Cap the brute-force scan; recency is the right tiebreaker for a
            # personal assistant's memory.
            query += " ORDER BY created_at DESC LIMIT 5000"
            return connection.execute(query, params).fetchall()

        rows = await to_thread(_candidates)
        if not rows:
            return []

        keyword_scores = await self._keyword_scores(query_text, kind_values) if query_text else {}

        results: list[SearchResult] = []
        for row in rows:
            record = _to_record(row)
            vector_score = (
                cosine_similarity(query_embedding, record.embedding)
                if query_embedding and record.embedding
                else 0.0
            )
            keyword_score = keyword_scores.get(record.id, 0.0)
            if query_embedding and keyword_scores:
                score = 0.7 * vector_score + 0.3 * keyword_score
            elif query_embedding:
                score = vector_score
            else:
                score = keyword_score
            # Nudge important memories upward, but keep the score in 0..1 so it
            # stays comparable across queries and readable in `glaze memory`.
            score = min(1.0, score * (0.85 + 0.3 * record.importance))
            if score >= min_score:
                results.append(SearchResult(record=record, score=round(score, 5)))

        results.sort(key=lambda r: r.score, reverse=True)
        return results[:limit]

    async def _keyword_scores(
        self, query_text: str, kind_values: list[str] | None
    ) -> dict[str, float]:
        connection = self._require()
        terms = [t for t in query_text.lower().split() if len(t) > 2]
        if not terms:
            return {}

        def _fts() -> dict[str, float]:
            try:
                match = " OR ".join(f'"{t}"' for t in terms)
                rows = connection.execute(
                    "SELECT id, rank FROM memories_fts WHERE memories_fts MATCH ? "
                    "ORDER BY rank LIMIT 200",
                    (match,),
                ).fetchall()
            except sqlite3.OperationalError:
                return {}
            if not rows:
                return {}
            # bm25 rank is negative and unbounded, and min-max scaling would
            # give the worst (often only) match a score of exactly 0. Score by
            # rank position instead: best ≈ 1.0, last = 1/n, never zero.
            total = len(rows)
            return {row["id"]: 1.0 - (position / total) for position, row in enumerate(rows)}

        def _like() -> dict[str, float]:
            scores: dict[str, float] = {}
            clause = " OR ".join("LOWER(content) LIKE ?" for _ in terms)
            params: list[Any] = [f"%{t}%" for t in terms]
            query = f"SELECT id, content FROM memories WHERE {clause} LIMIT 200"
            for row in connection.execute(query, params).fetchall():
                content = (row["content"] or "").lower()
                hits = sum(1 for t in terms if t in content)
                scores[row["id"]] = hits / len(terms)
            return scores

        return await to_thread(_fts if self._fts_enabled else _like)

    async def touch(self, record_id: str) -> None:
        """Record an access — feeds the importance weighting in :meth:`search`."""
        connection = self._require()

        def _touch() -> None:
            with connection:
                connection.execute(
                    "UPDATE memories SET access_count = access_count + 1, accessed_at = ? "
                    "WHERE id = ?",
                    (datetime.now(UTC).isoformat(), record_id),
                )

        async with self._lock:
            await to_thread(_touch)

    # -- maintenance ------------------------------------------------------- #
    async def prune(self, older_than_days: int) -> int:
        """Delete low-importance records older than the retention window.

        Preferences and high-importance facts are never pruned — those are the
        memories a user would be annoyed to lose.
        """
        connection = self._require()
        cutoff = (datetime.now(UTC) - timedelta(days=older_than_days)).isoformat()

        def _prune() -> int:
            with connection:
                cursor = connection.execute(
                    "DELETE FROM memories WHERE created_at < ? AND importance < 0.8 "
                    "AND kind != ?",
                    (cutoff, MemoryKind.PREFERENCE.value),
                )
                if self._fts_enabled:
                    connection.execute(
                        "DELETE FROM memories_fts WHERE id NOT IN (SELECT id FROM memories)"
                    )
                return cursor.rowcount

        async with self._lock:
            removed = await to_thread(_prune)
        if removed:
            _log.info("pruned old memories", extra={"count": removed, "days": older_than_days})
        return removed

    async def clear(self, kind: MemoryKind | None = None) -> int:
        connection = self._require()

        def _clear() -> int:
            with connection:
                if kind is None:
                    cursor = connection.execute("DELETE FROM memories")
                    if self._fts_enabled:
                        connection.execute("DELETE FROM memories_fts")
                else:
                    cursor = connection.execute("DELETE FROM memories WHERE kind = ?", (kind.value,))
                    if self._fts_enabled:
                        connection.execute(
                            "DELETE FROM memories_fts WHERE id NOT IN (SELECT id FROM memories)"
                        )
                return cursor.rowcount

        async with self._lock:
            return await to_thread(_clear)


def _to_record(row: sqlite3.Row) -> MemoryRecord:
    return MemoryRecord(
        id=row["id"],
        kind=MemoryKind.parse(row["kind"]),
        key=row["key"],
        content=row["content"],
        metadata=json.loads(row["metadata"] or "{}"),
        importance=float(row["importance"]),
        created_at=datetime.fromisoformat(row["created_at"]),
        updated_at=datetime.fromisoformat(row["updated_at"]),
        accessed_at=datetime.fromisoformat(row["accessed_at"]) if row["accessed_at"] else None,
        access_count=int(row["access_count"]),
        session_id=row["session_id"],
        embedding=_unpack(row["embedding"]),
    )


__all__ = ["SqliteMemoryStore"]
