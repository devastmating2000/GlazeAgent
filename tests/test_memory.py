"""Memory: store, embeddings, search, conversation buffer and the manager."""

from __future__ import annotations

import pytest

from glaze.llm.base import ChatMessage, Role, ToolCall
from glaze.memory.base import MemoryKind, MemoryRecord, cosine_similarity
from glaze.memory.embeddings import HashingEmbedder
from glaze.memory.manager import MemoryManager, NullMemoryManager
from glaze.memory.short_term import ConversationBuffer
from glaze.memory.store import SqliteMemoryStore


@pytest.fixture
async def store():
    store = SqliteMemoryStore(":memory:")
    await store.initialise()
    yield store
    await store.aclose()


class TestHashingEmbedder:
    async def test_is_deterministic(self) -> None:
        embedder = HashingEmbedder(dimensions=128)
        assert await embedder.embed_one("hello") == await embedder.embed_one("hello")

    async def test_produces_the_configured_dimensions(self) -> None:
        assert len(await HashingEmbedder(dimensions=64).embed_one("x")) == 64

    async def test_similar_text_scores_higher_than_unrelated(self) -> None:
        embedder = HashingEmbedder(dimensions=384)
        query = await embedder.embed_one("what is my favourite browser")
        close = await embedder.embed_one("my favourite browser is Firefox")
        far = await embedder.embed_one("the mitochondria is the powerhouse of the cell")
        assert cosine_similarity(query, close) > cosine_similarity(query, far)

    async def test_vectors_are_normalised(self) -> None:
        vector = await HashingEmbedder(dimensions=128).embed_one("some text here")
        magnitude = sum(v * v for v in vector) ** 0.5
        assert magnitude == pytest.approx(1.0, abs=1e-6)


class TestCosineSimilarity:
    def test_identical_vectors(self) -> None:
        assert cosine_similarity([1, 0, 0], [1, 0, 0]) == pytest.approx(1.0)

    def test_orthogonal_vectors(self) -> None:
        assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)

    def test_mismatched_or_empty_is_zero(self) -> None:
        assert cosine_similarity([1, 2], [1]) == 0.0
        assert cosine_similarity([], []) == 0.0


class TestStore:
    async def test_add_and_get(self, store: SqliteMemoryStore) -> None:
        record = await store.add(MemoryRecord(content="hello", kind=MemoryKind.NOTE))
        fetched = await store.get(record.id)
        assert fetched is not None and fetched.content == "hello"

    async def test_keyed_records_upsert(self, store: SqliteMemoryStore) -> None:
        """Preferences must replace, not accumulate."""
        await store.add(MemoryRecord(content="Firefox", kind=MemoryKind.PREFERENCE, key="browser"))
        await store.add(MemoryRecord(content="Chrome", kind=MemoryKind.PREFERENCE, key="browser"))
        found = await store.get_by_key("browser", MemoryKind.PREFERENCE)
        assert found is not None and found.content == "Chrome"
        assert await store.count(MemoryKind.PREFERENCE) == 1

    async def test_unkeyed_records_accumulate(self, store: SqliteMemoryStore) -> None:
        await store.add(MemoryRecord(content="a", kind=MemoryKind.NOTE))
        await store.add(MemoryRecord(content="b", kind=MemoryKind.NOTE))
        assert await store.count(MemoryKind.NOTE) == 2

    async def test_delete(self, store: SqliteMemoryStore) -> None:
        record = await store.add(MemoryRecord(content="x"))
        assert await store.delete(record.id) is True
        assert await store.get(record.id) is None
        assert await store.delete("absent") is False

    async def test_list_filters_by_kind(self, store: SqliteMemoryStore) -> None:
        await store.add(MemoryRecord(content="fact", kind=MemoryKind.FACT))
        await store.add(MemoryRecord(content="note", kind=MemoryKind.NOTE))
        assert len(await store.list(kind=MemoryKind.FACT)) == 1

    async def test_vector_search_ranks_by_similarity(self, store: SqliteMemoryStore) -> None:
        # The default embedder is lexical, so this asserts what it can actually
        # do: rank by shared vocabulary, not by semantic association.
        embedder = HashingEmbedder(dimensions=256)
        for text in ("the user prefers the Firefox browser", "the capital of France is Paris"):
            await store.add(
                MemoryRecord(content=text, kind=MemoryKind.FACT, embedding=await embedder.embed_one(text))
            )
        query = "which browser does the user prefer"
        results = await store.search(await embedder.embed_one(query), query_text=query, limit=2)
        assert results
        assert "Firefox" in results[0].record.content

    async def test_search_respects_min_score(self, store: SqliteMemoryStore) -> None:
        embedder = HashingEmbedder(dimensions=128)
        await store.add(
            MemoryRecord(content="unrelated content", embedding=await embedder.embed_one("unrelated content"))
        )
        results = await store.search(
            await embedder.embed_one("completely different topic"),
            query_text="completely different topic",
            min_score=0.95,
        )
        assert results == []

    async def test_prune_keeps_preferences(self, store: SqliteMemoryStore) -> None:
        from datetime import UTC, datetime, timedelta

        old = datetime.now(UTC) - timedelta(days=400)
        await store.add(
            MemoryRecord(content="old note", kind=MemoryKind.NOTE, created_at=old, importance=0.2)
        )
        await store.add(
            MemoryRecord(
                content="Firefox", kind=MemoryKind.PREFERENCE, key="browser",
                created_at=old, importance=0.9,
            )
        )
        removed = await store.prune(older_than_days=30)
        assert removed == 1
        assert await store.get_by_key("browser", MemoryKind.PREFERENCE) is not None

    async def test_stats_group_by_kind(self, store: SqliteMemoryStore) -> None:
        await store.add(MemoryRecord(content="a", kind=MemoryKind.FACT))
        await store.add(MemoryRecord(content="b", kind=MemoryKind.FACT))
        await store.add(MemoryRecord(content="c", kind=MemoryKind.NOTE))
        assert await store.stats() == {"fact": 2, "note": 1}


class TestConversationBuffer:
    def test_token_estimate_grows(self) -> None:
        buffer = ConversationBuffer()
        before = buffer.token_estimate
        buffer.add_user("a fairly long message " * 10)
        assert buffer.token_estimate > before

    def test_render_places_system_first(self) -> None:
        buffer = ConversationBuffer()
        buffer.add_user("hi")
        rendered = buffer.render(system="you are helpful")
        assert rendered[0].role is Role.SYSTEM
        assert rendered[-1].content == "hi"

    def test_summary_is_rendered_when_present(self) -> None:
        buffer = ConversationBuffer()
        buffer.summary = "earlier: they asked about files"
        buffer.add_user("and now?")
        rendered = buffer.render(system="sys")
        assert any("earlier" in m.content for m in rendered)

    async def test_compaction_summarises_old_turns(self) -> None:
        buffer = ConversationBuffer(summarize_after_tokens=50, keep_recent=2)
        for index in range(12):
            buffer.add_user(f"message number {index} with some padding text")
            buffer.add_assistant(f"reply number {index} with some padding text")
        assert buffer.needs_compaction
        assert await buffer.compact(llm=None) is True
        assert len(buffer.messages) <= 4
        assert buffer.summary

    async def test_compaction_never_orphans_a_tool_result(self) -> None:
        """A tool message without its assistant turn is rejected by providers."""
        buffer = ConversationBuffer(summarize_after_tokens=10, keep_recent=1)
        buffer.add_user("do it")
        buffer.add(ChatMessage.assistant("", tool_calls=[ToolCall("t", {}, "c1")]))
        buffer.add(ChatMessage.tool("result", tool_call_id="c1"))
        await buffer.compact(llm=None)
        assert buffer.messages[0].role is not Role.TOOL

    def test_clear_resets_everything(self) -> None:
        buffer = ConversationBuffer()
        buffer.add_user("x")
        buffer.summary = "y"
        buffer.clear()
        assert not buffer.messages and not buffer.summary


class TestMemoryManager:
    async def test_preferences_round_trip(self, memory: MemoryManager) -> None:
        await memory.set_preference("browser", "Firefox")
        assert await memory.get_preference("browser") == "Firefox"
        assert await memory.get_preference("missing", "fallback") == "fallback"

    async def test_preferences_are_upserted(self, memory: MemoryManager) -> None:
        await memory.set_preference("editor", "vim")
        await memory.set_preference("editor", "VS Code")
        assert await memory.all_preferences() == {"editor": "VS Code"}

    async def test_forget_preference(self, memory: MemoryManager) -> None:
        await memory.set_preference("timezone", "Europe/Lisbon")
        assert await memory.forget_preference("timezone") is True
        assert await memory.get_preference("timezone") is None

    async def test_recall_finds_relevant_memories(self, memory: MemoryManager) -> None:
        await memory.remember("The user's favourite editor is Neovim", kind=MemoryKind.FACT)
        await memory.remember("The user has a cat called Mochi", kind=MemoryKind.FACT)
        results = await memory.recall("which editor do they use?")
        assert results
        assert "Neovim" in results[0].record.content

    async def test_recall_ignores_blank_queries(self, memory: MemoryManager) -> None:
        assert await memory.recall("   ") == []

    async def test_learn_fact_deduplicates(self, memory: MemoryManager) -> None:
        first = await memory.learn_fact("The user lives in Lisbon")
        duplicate = await memory.learn_fact("The user lives in Lisbon")
        assert first is not None
        assert duplicate is None  # merged into the existing record

    async def test_context_block_includes_preferences(self, memory: MemoryManager) -> None:
        await memory.set_preference("browser", "Firefox")
        block = await memory.context_for("open a web page")
        assert "browser" in block and "Firefox" in block

    async def test_context_block_is_empty_when_nothing_known(
        self, memory: MemoryManager
    ) -> None:
        """An empty memory section would waste tokens and dilute attention."""
        assert await memory.context_for("anything") == ""

    async def test_episodes_are_recorded_and_recalled(self, memory: MemoryManager) -> None:
        await memory.record_episode(
            "organise downloads",
            outcome="moved 42 files",
            success=True,
            tools_used=["filesystem.organise"],
        )
        results = await memory.recall("organise downloads", kinds=[MemoryKind.EPISODE])
        assert results and results[0].record.metadata["success"] is True

    async def test_habits_need_repetition(self, memory: MemoryManager) -> None:
        for _ in range(4):
            await memory.record_episode(
                "check email", outcome="done", success=True, tools_used=["email.list"]
            )
        observations = await memory.habits(min_occurrences=3)
        assert any("email.list" in o for o in observations)

    async def test_stats_report_counts(self, memory: MemoryManager) -> None:
        await memory.remember("a note")
        stats = await memory.stats()
        assert stats["total"] >= 1
        assert stats["enabled"] is True


class TestNullMemory:
    async def test_satisfies_the_same_surface(self) -> None:
        """Disabling memory must not require null checks upstream."""
        memory = NullMemoryManager()
        await memory.start()
        await memory.set_preference("x", "y")
        assert await memory.get_preference("x") is None
        assert await memory.recall("anything") == []
        assert await memory.context_for("anything") == ""
        assert await memory.habits() == []
        await memory.stop()
