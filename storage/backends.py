"""
Storage backends for the memory plugin.

Provides a unified interface for SQLite, PostgreSQL, and Redis backends.
"""
from __future__ import annotations

import abc
import json
import os
import sqlite3
import threading
import time
import uuid
from typing import Any, Optional

from models import Entity, Memory, MemoryType, Relation


class StorageBackend(abc.ABC):
    """Abstract storage backend interface."""

    @abc.abstractmethod
    def add_memory(self, memory: Memory) -> None:
        """Store a memory record."""
        ...

    @abc.abstractmethod
    def get_memory(self, memory_id: str) -> Optional[Memory]:
        """Retrieve a memory by ID."""
        ...

    @abc.abstractmethod
    def list_memories(
        self,
        user_id: str,
        memory_type: Optional[MemoryType] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Memory]:
        """List memories for a user."""
        ...

    @abc.abstractmethod
    def update_memory(self, memory: Memory) -> None:
        """Update an existing memory."""
        ...

    @abc.abstractmethod
    def delete_memory(self, memory_id: str) -> bool:
        """Delete a memory. Returns True if deleted."""
        ...

    @abc.abstractmethod
    def count_memories(self, user_id: str) -> int:
        """Count memories for a user."""
        ...

    @abc.abstractmethod
    def get_all_embeddings(self, user_id: str) -> list[tuple[str, list[float], Memory]]:
        """Get all (memory_id, embedding, memory) for a user — for vector search."""
        ...

    @abc.abstractmethod
    def get_old_low_importance_memories(
        self, user_id: str, threshold: float, limit: int
    ) -> list[Memory]:
        """Get old memories with low importance for compression."""
        ...

    # Knowledge graph storage

    @abc.abstractmethod
    def add_entity(self, entity: Entity) -> None:
        ...

    @abc.abstractmethod
    def get_entity_by_name(self, user_id: str, name: str) -> Optional[Entity]:
        ...

    @abc.abstractmethod
    def list_entities(self, user_id: str, limit: int = 100) -> list[Entity]:
        ...

    @abc.abstractmethod
    def add_relation(self, relation: Relation) -> None:
        ...

    @abc.abstractmethod
    def list_relations(self, user_id: str, limit: int = 100) -> list[Relation]:
        ...

    @abc.abstractmethod
    def close(self) -> None:
        ...


class SQLiteBackend(StorageBackend):
    """SQLite storage backend — zero-config, great for development."""

    def __init__(self, db_path: str = "./data/memory.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        self._local = threading.local()
        self._init_db()

    @property
    def conn(self) -> sqlite3.Connection:
        if not hasattr(self._local, "conn"):
            self._local.conn = sqlite3.connect(self.db_path)
            self._local.conn.row_factory = sqlite3.Row
            self._local.conn.execute("PRAGMA journal_mode=WAL")
            self._local.conn.execute("PRAGMA foreign_keys=ON")
        return self._local.conn

    def _init_db(self) -> None:
        conn = sqlite3.connect(self.db_path)
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                content TEXT NOT NULL,
                embedding TEXT DEFAULT '[]',
                memory_type TEXT DEFAULT 'raw',
                metadata TEXT DEFAULT '{}',
                importance_score REAL DEFAULT 1.0,
                created_at REAL,
                updated_at REAL,
                recall_count INTEGER DEFAULT 0,
                topic TEXT,
                source TEXT DEFAULT 'chat'
            );
            CREATE INDEX IF NOT EXISTS idx_memories_user ON memories(user_id);
            CREATE INDEX IF NOT EXISTS idx_memories_type ON memories(user_id, memory_type);
            CREATE INDEX IF NOT EXISTS idx_memories_importance
                ON memories(user_id, importance_score);
            CREATE INDEX IF NOT EXISTS idx_memories_created
                ON memories(user_id, created_at);

            CREATE TABLE IF NOT EXISTS entities (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                entity_type TEXT DEFAULT '',
                description TEXT DEFAULT '',
                embedding TEXT DEFAULT '[]',
                created_at REAL,
                updated_at REAL,
                source_memory_ids TEXT DEFAULT '[]'
            );
            CREATE INDEX IF NOT EXISTS idx_entities_user ON entities(user_id);
            CREATE UNIQUE INDEX IF NOT EXISTS idx_entities_user_name
                ON entities(user_id, name);

            CREATE TABLE IF NOT EXISTS relations (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                subject_entity_id TEXT,
                subject_name TEXT,
                predicate TEXT,
                object_entity_id TEXT,
                object_name TEXT,
                created_at REAL,
                source_memory_id TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_relations_user ON relations(user_id);
            CREATE INDEX IF NOT EXISTS idx_relations_subject ON relations(subject_name);
            CREATE INDEX IF NOT EXISTS idx_relations_object ON relations(object_name);
            """
        )
        conn.commit()
        conn.close()

    def add_memory(self, memory: Memory) -> None:
        self.conn.execute(
            """INSERT OR REPLACE INTO memories
               (id, user_id, content, embedding, memory_type, metadata,
                importance_score, created_at, updated_at, recall_count,
                topic, source)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                memory.id,
                memory.user_id,
                memory.content,
                json.dumps(memory.embedding),
                memory.memory_type.value,
                json.dumps(memory.metadata),
                memory.importance_score,
                memory.created_at,
                memory.updated_at,
                memory.recall_count,
                memory.topic,
                memory.source,
            ),
        )
        self.conn.commit()

    def get_memory(self, memory_id: str) -> Optional[Memory]:
        row = self.conn.execute(
            "SELECT * FROM memories WHERE id = ?", (memory_id,)
        ).fetchone()
        return self._row_to_memory(row) if row else None

    def list_memories(
        self,
        user_id: str,
        memory_type: Optional[MemoryType] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Memory]:
        if memory_type:
            rows = self.conn.execute(
                """SELECT * FROM memories WHERE user_id = ? AND memory_type = ?
                   ORDER BY created_at DESC LIMIT ? OFFSET ?""",
                (user_id, memory_type.value, limit, offset),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """SELECT * FROM memories WHERE user_id = ?
                   ORDER BY created_at DESC LIMIT ? OFFSET ?""",
                (user_id, limit, offset),
            ).fetchall()
        return [self._row_to_memory(r) for r in rows]

    def update_memory(self, memory: Memory) -> None:
        memory.updated_at = time.time()
        self.add_memory(memory)

    def delete_memory(self, memory_id: str) -> bool:
        cur = self.conn.execute(
            "DELETE FROM memories WHERE id = ?", (memory_id,)
        )
        self.conn.commit()
        return cur.rowcount > 0

    def count_memories(self, user_id: str) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) as cnt FROM memories WHERE user_id = ? AND memory_type = 'raw'",
            (user_id,),
        ).fetchone()
        return row["cnt"]

    def get_all_embeddings(
        self, user_id: str
    ) -> list[tuple[str, list[float], Memory]]:
        rows = self.conn.execute(
            "SELECT * FROM memories WHERE user_id = ? AND memory_type IN ('raw', 'summary')",
            (user_id,),
        ).fetchall()
        result = []
        for row in rows:
            mem = self._row_to_memory(row)
            if mem.embedding:
                result.append((mem.id, mem.embedding, mem))
        return result

    def get_old_low_importance_memories(
        self, user_id: str, threshold: float, limit: int
    ) -> list[Memory]:
        rows = self.conn.execute(
            """SELECT * FROM memories
               WHERE user_id = ? AND memory_type = 'raw'
                 AND importance_score < ?
               ORDER BY importance_score ASC, created_at ASC
               LIMIT ?""",
            (user_id, threshold, limit),
        ).fetchall()
        return [self._row_to_memory(r) for r in rows]

    def add_entity(self, entity: Entity) -> None:
        self.conn.execute(
            """INSERT OR REPLACE INTO entities
               (id, user_id, name, entity_type, description, embedding,
                created_at, updated_at, source_memory_ids)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                entity.id,
                entity.user_id,
                entity.name,
                entity.entity_type,
                entity.description,
                json.dumps(entity.embedding),
                entity.created_at,
                entity.updated_at,
                json.dumps(entity.source_memory_ids),
            ),
        )
        self.conn.commit()

    def get_entity_by_name(self, user_id: str, name: str) -> Optional[Entity]:
        row = self.conn.execute(
            "SELECT * FROM entities WHERE user_id = ? AND name = ?",
            (user_id, name),
        ).fetchone()
        return self._row_to_entity(row) if row else None

    def list_entities(self, user_id: str, limit: int = 100) -> list[Entity]:
        rows = self.conn.execute(
            "SELECT * FROM entities WHERE user_id = ? ORDER BY updated_at DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
        return [self._row_to_entity(r) for r in rows]

    def add_relation(self, relation: Relation) -> None:
        self.conn.execute(
            """INSERT OR REPLACE INTO relations
               (id, user_id, subject_entity_id, subject_name, predicate,
                object_entity_id, object_name, created_at, source_memory_id)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                relation.id,
                relation.user_id,
                relation.subject_entity_id,
                relation.subject_name,
                relation.predicate,
                relation.object_entity_id,
                relation.object_name,
                relation.created_at,
                relation.source_memory_id,
            ),
        )
        self.conn.commit()

    def list_relations(self, user_id: str, limit: int = 100) -> list[Relation]:
        rows = self.conn.execute(
            "SELECT * FROM relations WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
        return [self._row_to_relation(r) for r in rows]

    def close(self) -> None:
        if hasattr(self._local, "conn"):
            self._local.conn.close()
            del self._local.conn

    # --- Row converters ---

    @staticmethod
    def _row_to_memory(row: sqlite3.Row) -> Memory:
        return Memory(
            id=row["id"],
            user_id=row["user_id"],
            content=row["content"],
            embedding=json.loads(row["embedding"]),
            memory_type=MemoryType(row["memory_type"]),
            metadata=json.loads(row["metadata"]),
            importance_score=row["importance_score"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            recall_count=row["recall_count"],
            topic=row["topic"],
            source=row["source"],
        )

    @staticmethod
    def _row_to_entity(row: sqlite3.Row) -> Entity:
        return Entity(
            id=row["id"],
            user_id=row["user_id"],
            name=row["name"],
            entity_type=row["entity_type"],
            description=row["description"],
            embedding=json.loads(row["embedding"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            source_memory_ids=json.loads(row["source_memory_ids"]),
        )

    @staticmethod
    def _row_to_relation(row: sqlite3.Row) -> Relation:
        return Relation(
            id=row["id"],
            user_id=row["user_id"],
            subject_entity_id=row["subject_entity_id"],
            subject_name=row["subject_name"],
            predicate=row["predicate"],
            object_entity_id=row["object_entity_id"],
            object_name=row["object_name"],
            created_at=row["created_at"],
            source_memory_id=row["source_memory_id"],
        )


class PostgresBackend(StorageBackend):
    """PostgreSQL storage backend with pgvector support."""

    def __init__(self, url: str):
        import psycopg2
        from psycopg2.extras import RealDictCursor

        self._conn_pool = psycopg2.connect(url, cursor_factory=RealDictCursor)
        self._conn_pool.autocommit = True
        self._init_db()

    def _init_db(self) -> None:
        with self._conn_pool.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    embedding vector(1536),
                    memory_type TEXT DEFAULT 'raw',
                    metadata JSONB DEFAULT '{}',
                    importance_score REAL DEFAULT 1.0,
                    created_at DOUBLE PRECISION,
                    updated_at DOUBLE PRECISION,
                    recall_count INTEGER DEFAULT 0,
                    topic TEXT,
                    source TEXT DEFAULT 'chat'
                );
                CREATE INDEX IF NOT EXISTS idx_memories_user ON memories(user_id);
                CREATE INDEX IF NOT EXISTS idx_memories_importance
                    ON memories(user_id, importance_score);

                CREATE TABLE IF NOT EXISTS entities (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    entity_type TEXT DEFAULT '',
                    description TEXT DEFAULT '',
                    embedding vector(1536),
                    created_at DOUBLE PRECISION,
                    updated_at DOUBLE PRECISION,
                    source_memory_ids JSONB DEFAULT '[]'
                );
                CREATE UNIQUE INDEX IF NOT EXISTS idx_entities_user_name
                    ON entities(user_id, name);

                CREATE TABLE IF NOT EXISTS relations (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    subject_entity_id TEXT,
                    subject_name TEXT,
                    predicate TEXT,
                    object_entity_id TEXT,
                    object_name TEXT,
                    created_at DOUBLE PRECISION,
                    source_memory_id TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_relations_user ON relations(user_id);
                """
            )

    def add_memory(self, memory: Memory) -> None:
        with self._conn_pool.cursor() as cur:
            emb_str = f"[{','.join(str(x) for x in memory.embedding)}]" if memory.embedding else None
            cur.execute(
                """INSERT INTO memories
                   (id, user_id, content, embedding, memory_type, metadata,
                    importance_score, created_at, updated_at, recall_count,
                    topic, source)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                   ON CONFLICT (id) DO UPDATE SET
                    content=EXCLUDED.content,
                    embedding=EXCLUDED.embedding,
                    metadata=EXCLUDED.metadata,
                    importance_score=EXCLUDED.importance_score,
                    updated_at=EXCLUDED.updated_at,
                    recall_count=EXCLUDED.recall_count,
                    topic=EXCLUDED.topic""",
                (
                    memory.id,
                    memory.user_id,
                    memory.content,
                    emb_str,
                    memory.memory_type.value,
                    json.dumps(memory.metadata),
                    memory.importance_score,
                    memory.created_at,
                    memory.updated_at,
                    memory.recall_count,
                    memory.topic,
                    memory.source,
                ),
            )

    def get_memory(self, memory_id: str) -> Optional[Memory]:
        with self._conn_pool.cursor() as cur:
            cur.execute("SELECT * FROM memories WHERE id = %s", (memory_id,))
            row = cur.fetchone()
            return self._row_to_memory(row) if row else None

    def list_memories(self, user_id, memory_type=None, limit=100, offset=0):
        with self._conn_pool.cursor() as cur:
            if memory_type:
                cur.execute(
                    "SELECT * FROM memories WHERE user_id=%s AND memory_type=%s "
                    "ORDER BY created_at DESC LIMIT %s OFFSET %s",
                    (user_id, memory_type.value, limit, offset),
                )
            else:
                cur.execute(
                    "SELECT * FROM memories WHERE user_id=%s "
                    "ORDER BY created_at DESC LIMIT %s OFFSET %s",
                    (user_id, limit, offset),
                )
            return [self._row_to_memory(r) for r in cur.fetchall()]

    def update_memory(self, memory: Memory) -> None:
        memory.updated_at = time.time()
        self.add_memory(memory)

    def delete_memory(self, memory_id: str) -> bool:
        with self._conn_pool.cursor() as cur:
            cur.execute("DELETE FROM memories WHERE id = %s", (memory_id,))
            return cur.rowcount > 0

    def count_memories(self, user_id: str) -> int:
        with self._conn_pool.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) as cnt FROM memories WHERE user_id=%s AND memory_type='raw'",
                (user_id,),
            )
            return cur.fetchone()["cnt"]

    def get_all_embeddings(self, user_id: str):
        with self._conn_pool.cursor() as cur:
            cur.execute(
                "SELECT * FROM memories WHERE user_id=%s AND memory_type IN ('raw','summary')",
                (user_id,),
            )
            result = []
            for row in cur.fetchall():
                mem = self._row_to_memory(row)
                if mem.embedding:
                    result.append((mem.id, mem.embedding, mem))
            return result

    def get_old_low_importance_memories(self, user_id, threshold, limit):
        with self._conn_pool.cursor() as cur:
            cur.execute(
                "SELECT * FROM memories WHERE user_id=%s AND memory_type='raw' "
                "AND importance_score < %s ORDER BY importance_score ASC, created_at ASC LIMIT %s",
                (user_id, threshold, limit),
            )
            return [self._row_to_memory(r) for r in cur.fetchall()]

    def add_entity(self, entity: Entity) -> None:
        with self._conn_pool.cursor() as cur:
            emb_str = f"[{','.join(str(x) for x in entity.embedding)}]" if entity.embedding else None
            cur.execute(
                """INSERT INTO entities
                   (id, user_id, name, entity_type, description, embedding,
                    created_at, updated_at, source_memory_ids)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                   ON CONFLICT (id) DO UPDATE SET
                    description=EXCLUDED.description,
                    embedding=EXCLUDED.embedding,
                    updated_at=EXCLUDED.updated_at,
                    source_memory_ids=EXCLUDED.source_memory_ids""",
                (
                    entity.id, entity.user_id, entity.name, entity.entity_type,
                    entity.description, emb_str, entity.created_at,
                    entity.updated_at, json.dumps(entity.source_memory_ids),
                ),
            )

    def get_entity_by_name(self, user_id: str, name: str):
        with self._conn_pool.cursor() as cur:
            cur.execute(
                "SELECT * FROM entities WHERE user_id=%s AND name=%s",
                (user_id, name),
            )
            row = cur.fetchone()
            return self._row_to_entity(row) if row else None

    def list_entities(self, user_id: str, limit: int = 100):
        with self._conn_pool.cursor() as cur:
            cur.execute(
                "SELECT * FROM entities WHERE user_id=%s ORDER BY updated_at DESC LIMIT %s",
                (user_id, limit),
            )
            return [self._row_to_entity(r) for r in cur.fetchall()]

    def add_relation(self, relation: Relation) -> None:
        with self._conn_pool.cursor() as cur:
            cur.execute(
                """INSERT INTO relations
                   (id, user_id, subject_entity_id, subject_name, predicate,
                    object_entity_id, object_name, created_at, source_memory_id)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                   ON CONFLICT (id) DO NOTHING""",
                (
                    relation.id, relation.user_id, relation.subject_entity_id,
                    relation.subject_name, relation.predicate,
                    relation.object_entity_id, relation.object_name,
                    relation.created_at, relation.source_memory_id,
                ),
            )

    def list_relations(self, user_id: str, limit: int = 100):
        with self._conn_pool.cursor() as cur:
            cur.execute(
                "SELECT * FROM relations WHERE user_id=%s ORDER BY created_at DESC LIMIT %s",
                (user_id, limit),
            )
            return [self._row_to_relation(r) for r in cur.fetchall()]

    def close(self) -> None:
        self._conn_pool.close()

    @staticmethod
    def _row_to_memory(row) -> Memory:
        emb = row.get("embedding")
        if emb is not None and not isinstance(emb, list):
            # pgvector returns a string like "[0.1,0.2,...]"
            if isinstance(emb, str):
                emb = json.loads(emb)
        return Memory(
            id=row["id"], user_id=row["user_id"], content=row["content"],
            embedding=emb or [], memory_type=MemoryType(row["memory_type"]),
            metadata=row["metadata"] if isinstance(row["metadata"], dict) else json.loads(row["metadata"]),
            importance_score=row["importance_score"], created_at=row["created_at"],
            updated_at=row["updated_at"], recall_count=row["recall_count"],
            topic=row["topic"], source=row["source"],
        )

    @staticmethod
    def _row_to_entity(row) -> Entity:
        emb = row.get("embedding")
        if isinstance(emb, str):
            emb = json.loads(emb)
        src_ids = row.get("source_memory_ids", "[]")
        if isinstance(src_ids, str):
            src_ids = json.loads(src_ids)
        return Entity(
            id=row["id"], user_id=row["user_id"], name=row["name"],
            entity_type=row["entity_type"], description=row["description"],
            embedding=emb or [], created_at=row["created_at"],
            updated_at=row["updated_at"], source_memory_ids=src_ids or [],
        )

    @staticmethod
    def _row_to_relation(row) -> Relation:
        return Relation(
            id=row["id"], user_id=row["user_id"],
            subject_entity_id=row["subject_entity_id"], subject_name=row["subject_name"],
            predicate=row["predicate"], object_entity_id=row["object_entity_id"],
            object_name=row["object_name"], created_at=row["created_at"],
            source_memory_id=row["source_memory_id"],
        )


class RedisBackend(StorageBackend):
    """Redis storage backend using Redis Stack vector search."""

    def __init__(self, url: str, embedding_dim: int = 1536):
        import redis
        from redis.commands.search.field import (
            NumericField,
            TagField,
            TextField,
            VectorField,
        )
        from redis.commands.search.indexDefinition import IndexDefinition, IndexType

        self._redis = redis.from_url(url, decode_responses=False)
        self._embedding_dim = embedding_dim
        self._prefix = "ltm:"

        # Create search index if not exists
        try:
            self._redis.ft("memories_idx").info()
        except Exception:
            schema = (
                TextField("content"),
                TagField("memory_type"),
                TagField("user_id"),
                NumericField("importance_score"),
                NumericField("created_at"),
                VectorField(
                    "embedding",
                    "FLAT",
                    {"TYPE": "FLOAT32", "DIM": embedding_dim, "DISTANCE_METRIC": "COSINE"},
                ),
            )
            definition = IndexDefinition(prefix=[self._prefix + "memory:"], index_type=IndexType.HASH)
            self._redis.ft("memories_idx").create_index(schema, definition=definition)

    def _mem_key(self, mem_id: str) -> str:
        return f"{self._prefix}memory:{mem_id}"

    def _entity_key(self, entity_id: str) -> str:
        return f"{self._prefix}entity:{entity_id}"

    def _relation_key(self, rel_id: str) -> str:
        return f"{self._prefix}relation:{rel_id}"

    def add_memory(self, memory: Memory) -> None:
        import struct

        emb_bytes = (
            struct.pack(f"{len(memory.embedding)}f", *memory.embedding)
            if memory.embedding
            else b""
        )
        mapping = {
            "id": memory.id,
            "user_id": memory.user_id,
            "content": memory.content,
            "memory_type": memory.memory_type.value,
            "metadata": json.dumps(memory.metadata),
            "importance_score": memory.importance_score,
            "created_at": memory.created_at,
            "updated_at": memory.updated_at,
            "recall_count": memory.recall_count,
            "topic": memory.topic or "",
            "source": memory.source,
            "embedding": emb_bytes,
        }
        self._redis.hset(self._mem_key(memory.id), mapping=mapping)

    def get_memory(self, memory_id: str) -> Optional[Memory]:
        data = self._redis.hgetall(self._mem_key(memory_id))
        if not data:
            return None
        return self._hash_to_memory(data)

    def list_memories(self, user_id, memory_type=None, limit=100, offset=0):
        from redis.commands.search.query import Query

        filter_str = f"@user_id:{{{user_id}}}"
        if memory_type:
            filter_str += f" @memory_type:{{{memory_type.value}}}"
        q = Query(filter_str).add_sort("created_at", asc=False).paging(offset, limit)
        results = self._redis.ft("memories_idx").search(q)
        return [self._hash_to_memory(doc.__dict__) for doc in results.docs]

    def update_memory(self, memory: Memory) -> None:
        memory.updated_at = time.time()
        self.add_memory(memory)

    def delete_memory(self, memory_id: str) -> bool:
        return bool(self._redis.delete(self._mem_key(memory_id)))

    def count_memories(self, user_id: str) -> int:
        from redis.commands.search.aggregation import AggregateRequest

        req = AggregateRequest(f"@user_id:{{{user_id}}} @memory_type:{{raw}}").group_by(
            "*", redis.search.aggregation.ReduceCount().alias("count")
        )
        result = self._redis.ft("memories_idx").aggregate(req)
        if result.rows:
            return int(result.rows[0][1])
        return 0

    def get_all_embeddings(self, user_id: str):
        from redis.commands.search.query import Query

        q = Query(f"@user_id:{{{user_id}}} @memory_type:{{raw|summary}}").no_content()
        results = self._redis.ft("memories_idx").search(q)
        output = []
        for doc in results.docs:
            mem = self.get_memory(doc.id)
            if mem and mem.embedding:
                output.append((mem.id, mem.embedding, mem))
        return output

    def get_old_low_importance_memories(self, user_id, threshold, limit):
        from redis.commands.search.query import Query

        q = (
            Query(f"@user_id:{{{user_id}}} @memory_type:{{raw}}")
            .add_sort("importance_score", asc=True)
            .paging(0, limit)
        )
        results = self._redis.ft("memories_idx").search(q)
        return [self._hash_to_memory(doc.__dict__) for doc in results.docs]

    def add_entity(self, entity: Entity) -> None:
        mapping = {
            "id": entity.id,
            "user_id": entity.user_id,
            "name": entity.name,
            "entity_type": entity.entity_type,
            "description": entity.description,
            "created_at": entity.created_at,
            "updated_at": entity.updated_at,
            "source_memory_ids": json.dumps(entity.source_memory_ids),
        }
        self._redis.hset(self._entity_key(entity.id), mapping=mapping)

    def get_entity_by_name(self, user_id: str, name: str):
        # Scan for entity with matching name
        pattern = f"{self._prefix}entity:*"
        for key in self._redis.scan_iter(pattern):
            data = self._redis.hgetall(key)
            if data.get(b"name", b"").decode() == name and data.get(b"user_id", b"").decode() == user_id:
                return self._hash_to_entity(data)
        return None

    def list_entities(self, user_id: str, limit: int = 100):
        pattern = f"{self._prefix}entity:*"
        entities = []
        for key in self._redis.scan_iter(pattern):
            data = self._redis.hgetall(key)
            ent = self._hash_to_entity(data)
            if ent.user_id == user_id:
                entities.append(ent)
            if len(entities) >= limit:
                break
        return entities

    def add_relation(self, relation: Relation) -> None:
        mapping = {
            "id": relation.id,
            "user_id": relation.user_id,
            "subject_entity_id": relation.subject_entity_id,
            "subject_name": relation.subject_name,
            "predicate": relation.predicate,
            "object_entity_id": relation.object_entity_id,
            "object_name": relation.object_name,
            "created_at": relation.created_at,
            "source_memory_id": relation.source_memory_id,
        }
        self._redis.hset(self._relation_key(relation.id), mapping=mapping)

    def list_relations(self, user_id: str, limit: int = 100):
        pattern = f"{self._prefix}relation:*"
        relations = []
        for key in self._redis.scan_iter(pattern):
            data = self._redis.hgetall(key)
            rel = self._hash_to_relation(data)
            if rel.user_id == user_id:
                relations.append(rel)
            if len(relations) >= limit:
                break
        return relations

    def close(self) -> None:
        self._redis.close()

    @staticmethod
    def _hash_to_memory(data) -> Memory:
        def decode(v):
            if isinstance(v, bytes):
                return v.decode()
            return v

        import struct

        emb_raw = data.get(b"embedding", data.get("embedding", b""))
        if isinstance(emb_raw, str):
            emb_raw = emb_raw.encode()
        if emb_raw:
            n = len(emb_raw) // 4
            embedding = list(struct.unpack(f"{n}f", emb_raw))
        else:
            embedding = []

        meta_raw = decode(data.get(b"metadata", data.get("metadata", b"{}")))
        return Memory(
            id=decode(data.get(b"id", data.get("id", b""))),
            user_id=decode(data.get(b"user_id", data.get("user_id", b""))),
            content=decode(data.get(b"content", data.get("content", b""))),
            embedding=embedding,
            memory_type=MemoryType(decode(data.get(b"memory_type", data.get("memory_type", b"raw")))),
            metadata=json.loads(meta_raw),
            importance_score=float(decode(data.get(b"importance_score", data.get("importance_score", b"1.0")))),
            created_at=float(decode(data.get(b"created_at", data.get("created_at", b"0")))),
            updated_at=float(decode(data.get(b"updated_at", data.get("updated_at", b"0")))),
            recall_count=int(decode(data.get(b"recall_count", data.get("recall_count", b"0")))),
            topic=decode(data.get(b"topic", data.get("topic", b""))) or None,
            source=decode(data.get(b"source", data.get("source", b"chat"))),
        )

    @staticmethod
    def _hash_to_entity(data) -> Entity:
        def decode(v):
            return v.decode() if isinstance(v, bytes) else v

        src_ids_raw = decode(data.get(b"source_memory_ids", data.get("source_memory_ids", b"[]")))
        return Entity(
            id=decode(data.get(b"id", data.get("id", b""))),
            user_id=decode(data.get(b"user_id", data.get("user_id", b""))),
            name=decode(data.get(b"name", data.get("name", b""))),
            entity_type=decode(data.get(b"entity_type", data.get("entity_type", b""))),
            description=decode(data.get(b"description", data.get("description", b""))),
            embedding=[],
            created_at=float(decode(data.get(b"created_at", data.get("created_at", b"0")))),
            updated_at=float(decode(data.get(b"updated_at", data.get("updated_at", b"0")))),
            source_memory_ids=json.loads(src_ids_raw),
        )

    @staticmethod
    def _hash_to_relation(data) -> Relation:
        def decode(v):
            return v.decode() if isinstance(v, bytes) else v

        return Relation(
            id=decode(data.get(b"id", data.get("id", b""))),
            user_id=decode(data.get(b"user_id", data.get("user_id", b""))),
            subject_entity_id=decode(data.get(b"subject_entity_id", data.get("subject_entity_id", b""))),
            subject_name=decode(data.get(b"subject_name", data.get("subject_name", b""))),
            predicate=decode(data.get(b"predicate", data.get("predicate", b""))),
            object_entity_id=decode(data.get(b"object_entity_id", data.get("object_entity_id", b""))),
            object_name=decode(data.get(b"object_name", data.get("object_name", b""))),
            created_at=float(decode(data.get(b"created_at", data.get("created_at", b"0")))),
            source_memory_id=decode(data.get(b"source_memory_id", data.get("source_memory_id", b""))),
        )


def create_storage(config) -> StorageBackend:
    """Factory: create a storage backend from config."""
    backend = config.storage_backend.lower()
    if backend == "sqlite":
        return SQLiteBackend(config.storage_path)
    elif backend == "postgres":
        return PostgresBackend(config.postgres_url)
    elif backend == "redis":
        dim = config.embedding_dim or 1536
        return RedisBackend(config.redis_url, embedding_dim=dim)
    else:
        raise ValueError(f"Unknown storage backend: {backend}")
