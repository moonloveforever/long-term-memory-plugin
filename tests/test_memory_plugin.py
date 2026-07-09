"""Tests for the memory plugin."""
import os
import sys
import tempfile
import time

import pytest

# Add parent dir to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import Memory, MemoryConfig, MemoryType
from storage import SQLiteBackend
from utils.helpers import (
    compute_importance,
    compute_time_decay,
    cosine_similarity,
    safe_json_parse,
    truncate_text,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def temp_db():
    """Create a temporary SQLite database."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    yield db_path
    os.unlink(db_path)


@pytest.fixture
def storage(temp_db):
    """Create a SQLite storage backend."""
    backend = SQLiteBackend(db_path=temp_db)
    yield backend
    backend.close()


@pytest.fixture
def memory_config(temp_db):
    """Create a test config (without API keys — tests use mock embeddings)."""
    return MemoryConfig(
        embedding_provider="openai",
        embedding_model="text-embedding-3-small",
        embedding_api_key="",  # No API key for tests
        storage_backend="sqlite",
        storage_path=temp_db,
        enable_knowledge_graph=False,  # Disable for unit tests
        enable_summary_compression=False,
    )


# ---------------------------------------------------------------------------
# Vector operation tests
# ---------------------------------------------------------------------------

class TestVectorOps:
    def test_cosine_similarity_identical(self):
        vec = [1.0, 2.0, 3.0]
        assert cosine_similarity(vec, vec) == pytest.approx(1.0, abs=1e-6)

    def test_cosine_similarity_orthogonal(self):
        a = [1.0, 0.0]
        b = [0.0, 1.0]
        assert cosine_similarity(a, b) == pytest.approx(0.0, abs=1e-6)

    def test_cosine_similarity_opposite(self):
        a = [1.0, 0.0]
        b = [-1.0, 0.0]
        assert cosine_similarity(a, b) == pytest.approx(-1.0, abs=1e-6)

    def test_cosine_similarity_empty(self):
        assert cosine_similarity([], [1.0]) == 0.0
        assert cosine_similarity([1.0], []) == 0.0
        assert cosine_similarity([], []) == 0.0

    def test_cosine_similarity_different_lengths(self):
        # Should handle gracefully (numpy will error, but our code should handle)
        a = [1.0, 2.0]
        b = [1.0, 2.0, 3.0]
        # This will raise in numpy — that's expected behavior
        with pytest.raises(ValueError):
            cosine_similarity(a, b)


# ---------------------------------------------------------------------------
# Time decay tests
# ---------------------------------------------------------------------------

class TestTimeDecay:
    def test_decay_no_time_passed(self):
        now = time.time()
        assert compute_time_decay(now, 30, now) == pytest.approx(1.0)

    def test_decay_one_half_life(self):
        now = time.time()
        created = now - (30 * 86400)  # 30 days ago
        decay = compute_time_decay(created, 30, now)
        assert decay == pytest.approx(0.5, abs=0.01)

    def test_decay_two_half_lives(self):
        now = time.time()
        created = now - (60 * 86400)  # 60 days ago
        decay = compute_time_decay(created, 30, now)
        assert decay == pytest.approx(0.25, abs=0.01)

    def test_decay_future_timestamp(self):
        now = time.time()
        future = now + 86400  # 1 day in the future
        assert compute_time_decay(future, 30, now) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Importance computation tests
# ---------------------------------------------------------------------------

class TestImportance:
    def test_base_importance(self):
        now = time.time()
        score = compute_importance(
            base_score=1.0, created_at=now,
            recall_count=0, half_life_days=30, now=now,
        )
        assert score == pytest.approx(1.0)

    def test_recall_boost(self):
        now = time.time()
        score = compute_importance(
            base_score=1.0, created_at=now,
            recall_count=5, half_life_days=30, now=now,
        )
        # 1.0 + 0.1 * 5 = 1.5
        assert score == pytest.approx(1.5)

    def test_recall_boost_cap(self):
        now = time.time()
        score = compute_importance(
            base_score=1.0, created_at=now,
            recall_count=100, half_life_days=30, now=now,
        )
        # Capped at 2.0
        assert score == pytest.approx(2.0)

    def test_decay_and_recall_combined(self):
        now = time.time()
        created = now - (30 * 86400)  # 30 days ago
        score = compute_importance(
            base_score=1.0, created_at=created,
            recall_count=3, half_life_days=30, now=now,
        )
        # decay = 0.5, boost = 1.3
        assert score == pytest.approx(0.65, abs=0.01)


# ---------------------------------------------------------------------------
# Storage tests
# ---------------------------------------------------------------------------

class TestSQLiteStorage:
    def test_add_and_get_memory(self, storage):
        mem = Memory(
            user_id="test_user",
            content="Hello world",
            embedding=[0.1, 0.2, 0.3],
        )
        storage.add_memory(mem)

        retrieved = storage.get_memory(mem.id)
        assert retrieved is not None
        assert retrieved.content == "Hello world"
        assert retrieved.embedding == [0.1, 0.2, 0.3]
        assert retrieved.user_id == "test_user"

    def test_get_nonexistent_memory(self, storage):
        assert storage.get_memory("nonexistent-id") is None

    def test_list_memories(self, storage):
        for i in range(5):
            storage.add_memory(Memory(
                user_id="test_user",
                content=f"Memory {i}",
            ))
        # Add a different user's memory
        storage.add_memory(Memory(
            user_id="other_user",
            content="Other memory",
        ))

        memories = storage.list_memories("test_user")
        assert len(memories) == 5
        assert all(m.user_id == "test_user" for m in memories)

    def test_list_memories_by_type(self, storage):
        storage.add_memory(Memory(user_id="u1", content="raw1", memory_type=MemoryType.RAW))
        storage.add_memory(Memory(user_id="u1", content="raw2", memory_type=MemoryType.RAW))
        storage.add_memory(Memory(user_id="u1", content="sum1", memory_type=MemoryType.SUMMARY))

        raw = storage.list_memories("u1", memory_type=MemoryType.RAW)
        assert len(raw) == 2
        summaries = storage.list_memories("u1", memory_type=MemoryType.SUMMARY)
        assert len(summaries) == 1

    def test_update_memory(self, storage):
        mem = Memory(user_id="u1", content="Original", importance_score=1.0)
        storage.add_memory(mem)

        mem.content = "Updated"
        mem.importance_score = 0.5
        storage.update_memory(mem)

        retrieved = storage.get_memory(mem.id)
        assert retrieved.content == "Updated"
        assert retrieved.importance_score == 0.5

    def test_delete_memory(self, storage):
        mem = Memory(user_id="u1", content="To delete")
        storage.add_memory(mem)

        assert storage.delete_memory(mem.id) is True
        assert storage.get_memory(mem.id) is None
        assert storage.delete_memory(mem.id) is False

    def test_count_memories(self, storage):
        for i in range(3):
            storage.add_memory(Memory(user_id="u1", content=f"raw {i}", memory_type=MemoryType.RAW))
        storage.add_memory(Memory(user_id="u1", content="summary", memory_type=MemoryType.SUMMARY))

        # Only counts raw memories
        assert storage.count_memories("u1") == 3

    def test_get_all_embeddings(self, storage):
        storage.add_memory(Memory(user_id="u1", content="m1", embedding=[1.0, 0.0]))
        storage.add_memory(Memory(user_id="u1", content="m2", embedding=[0.0, 1.0]))
        storage.add_memory(Memory(user_id="u1", content="m3", embedding=[]))  # No embedding

        embeddings = storage.get_all_embeddings("u1")
        assert len(embeddings) == 2  # Only those with embeddings

    def test_get_old_low_importance(self, storage):
        storage.add_memory(Memory(user_id="u1", content="high", importance_score=0.9))
        storage.add_memory(Memory(user_id="u1", content="low1", importance_score=0.1))
        storage.add_memory(Memory(user_id="u1", content="low2", importance_score=0.2))

        result = storage.get_old_low_importance_memories("u1", threshold=0.3, limit=10)
        assert len(result) == 2
        assert result[0].importance_score <= result[1].importance_score

    def test_entity_operations(self, storage):
        from models import Entity

        entity = Entity(
            user_id="u1",
            name="Python",
            entity_type="technology",
            description="A programming language",
        )
        storage.add_entity(entity)

        retrieved = storage.get_entity_by_name("u1", "Python")
        assert retrieved is not None
        assert retrieved.entity_type == "technology"

        entities = storage.list_entities("u1")
        assert len(entities) == 1

    def test_relation_operations(self, storage):
        from models import Relation

        rel = Relation(
            user_id="u1",
            subject_name="User",
            predicate="prefers",
            object_name="Python",
        )
        storage.add_relation(rel)

        relations = storage.list_relations("u1")
        assert len(relations) == 1
        assert relations[0].predicate == "prefers"


# ---------------------------------------------------------------------------
# Memory model tests
# ---------------------------------------------------------------------------

class TestMemoryModel:
    def test_memory_to_dict(self):
        mem = Memory(user_id="u1", content="test", importance_score=0.8)
        d = mem.to_dict()
        assert d["user_id"] == "u1"
        assert d["content"] == "test"
        assert d["importance_score"] == 0.8
        assert d["memory_type"] == "raw"

    def test_memory_from_dict(self):
        data = {
            "id": "test-id",
            "user_id": "u1",
            "content": "test",
            "embedding": [0.1, 0.2],
            "memory_type": "summary",
            "metadata": {"key": "value"},
            "importance_score": 0.5,
            "created_at": 1234567890,
            "updated_at": 1234567890,
            "recall_count": 3,
            "topic": "tech",
            "source": "chat",
        }
        mem = Memory.from_dict(data)
        assert mem.id == "test-id"
        assert mem.memory_type == MemoryType.SUMMARY
        assert mem.embedding == [0.1, 0.2]
        assert mem.recall_count == 3

    def test_memory_roundtrip(self):
        mem = Memory(
            user_id="u1",
            content="roundtrip test",
            embedding=[1.0, 2.0, 3.0],
            memory_type=MemoryType.RAW,
            metadata={"foo": "bar"},
            importance_score=0.7,
            topic="test",
        )
        d = mem.to_dict()
        mem2 = Memory.from_dict(d)
        assert mem2.content == mem.content
        assert mem2.embedding == mem.embedding
        assert mem2.memory_type == mem.memory_type
        assert mem2.metadata == mem.metadata


# ---------------------------------------------------------------------------
# Utility tests
# ---------------------------------------------------------------------------

class TestUtils:
    def test_truncate_text_short(self):
        assert truncate_text("short", 100) == "short"

    def test_truncate_text_long(self):
        text = "a" * 200
        result = truncate_text(text, 100)
        assert len(result) == 100
        assert result.endswith("...")

    def test_safe_json_parse_valid(self):
        assert safe_json_parse('{"a": 1}') == {"a": 1}

    def test_safe_json_parse_invalid(self):
        assert safe_json_parse("not json") is None
        assert safe_json_parse("not json", default=[]) == []

    def test_safe_json_parse_none(self):
        assert safe_json_parse(None, default={}) == {}


# ---------------------------------------------------------------------------
# Plugin integration tests (without API calls)
# ---------------------------------------------------------------------------

class TestMemoryPlugin:
    def test_plugin_init(self, memory_config):
        from provider.memory_plugin import MemoryPlugin

        plugin = MemoryPlugin(memory_config)
        assert plugin.config.storage_backend == "sqlite"
        assert plugin.kg_extractor is None  # Disabled in test config
        assert plugin.compressor is None
        plugin.close()

    def test_add_memory_without_embedding(self, memory_config):
        """Test adding a memory when no API key is set (no embedding)."""
        from provider.memory_plugin import MemoryPlugin

        plugin = MemoryPlugin(memory_config)
        mem = plugin.add(user_id="test_user", content="Test memory")
        assert mem.content == "Test memory"
        assert mem.embedding == []  # No API key, so no embedding

        # Verify it was stored
        memories = plugin.list_memories("test_user")
        assert len(memories) == 1
        plugin.close()

    def test_search_without_embeddings(self, memory_config):
        """Test search when no embeddings are available — should fallback to recent."""
        from provider.memory_plugin import MemoryPlugin

        plugin = MemoryPlugin(memory_config)
        plugin.add(user_id="test_user", content="First memory")
        plugin.add(user_id="test_user", content="Second memory")

        results = plugin.search(user_id="test_user", query="test")
        assert len(results) > 0  # Should return recent memories as fallback
        plugin.close()

    def test_delete_memory(self, memory_config):
        from provider.memory_plugin import MemoryPlugin

        plugin = MemoryPlugin(memory_config)
        mem = plugin.add(user_id="test_user", content="To delete")
        assert plugin.delete(mem.id) is True
        assert plugin.delete(mem.id) is False
        plugin.close()

    def test_clear_user(self, memory_config):
        from provider.memory_plugin import MemoryPlugin

        plugin = MemoryPlugin(memory_config)
        for i in range(5):
            plugin.add(user_id="test_user", content=f"Memory {i}")

        deleted = plugin.clear_user("test_user")
        assert deleted == 5
        assert len(plugin.list_memories("test_user")) == 0
        plugin.close()

    def test_get_stats(self, memory_config):
        from provider.memory_plugin import MemoryPlugin

        plugin = MemoryPlugin(memory_config)
        plugin.add(user_id="u1", content="m1")
        plugin.add(user_id="u1", content="m2")

        stats = plugin.get_stats("u1")
        assert stats["total_memories"] == 2
        assert stats["storage_backend"] == "sqlite"
        plugin.close()
