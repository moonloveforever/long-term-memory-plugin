"""
Data models for the long-term memory plugin.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class MemoryType(str, Enum):
    """Type of memory record."""

    RAW = "raw"          # Original conversation/event memory
    SUMMARY = "summary"  # Compressed summary of older memories
    ENTITY = "entity"    # Knowledge graph entity
    RELATION = "relation"  # Knowledge graph relation


@dataclass
class Memory:
    """
    A single memory record.

    Attributes:
        id: Unique identifier (UUID).
        user_id: The user/session this memory belongs to.
        content: The text content of the memory.
        embedding: Vector embedding of the content (list of floats).
        memory_type: Type of the memory (raw, summary, entity, relation).
        metadata: Arbitrary key-value metadata.
        importance_score: Float 0-1, decays over time.
        created_at: Unix timestamp (seconds).
        updated_at: Unix timestamp of last recall/update.
        recall_count: How many times this memory was retrieved.
        topic: Optional topic tag for grouping.
        source: Where this memory came from (chat, summary, etc.).
    """

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    user_id: str = ""
    content: str = ""
    embedding: list[float] = field(default_factory=list)
    memory_type: MemoryType = MemoryType.RAW
    metadata: dict[str, Any] = field(default_factory=dict)
    importance_score: float = 1.0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    recall_count: int = 0
    topic: Optional[str] = None
    source: str = "chat"

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dict for storage."""
        return {
            "id": self.id,
            "user_id": self.user_id,
            "content": self.content,
            "embedding": self.embedding,
            "memory_type": self.memory_type.value,
            "metadata": self.metadata,
            "importance_score": self.importance_score,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "recall_count": self.recall_count,
            "topic": self.topic,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Memory:
        """Deserialize from dict."""
        data = dict(data)
        if "memory_type" in data and isinstance(data["memory_type"], str):
            data["memory_type"] = MemoryType(data["memory_type"])
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class Entity:
    """
    A knowledge graph entity extracted from memories.
    """

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    user_id: str = ""
    name: str = ""
    entity_type: str = ""  # person, place, concept, etc.
    description: str = ""
    embedding: list[float] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    source_memory_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "user_id": self.user_id,
            "name": self.name,
            "entity_type": self.entity_type,
            "description": self.description,
            "embedding": self.embedding,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "source_memory_ids": self.source_memory_ids,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Entity:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class Relation:
    """
    A knowledge graph relation: subject -> predicate -> object.
    """

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    user_id: str = ""
    subject_entity_id: str = ""
    subject_name: str = ""
    predicate: str = ""
    object_entity_id: str = ""
    object_name: str = ""
    created_at: float = field(default_factory=time.time)
    source_memory_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "user_id": self.user_id,
            "subject_entity_id": self.subject_entity_id,
            "subject_name": self.subject_name,
            "predicate": self.predicate,
            "object_entity_id": self.object_entity_id,
            "object_name": self.object_name,
            "created_at": self.created_at,
            "source_memory_id": self.source_memory_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Relation:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class SearchResult:
    """A single search result."""

    memory: Memory
    score: float  # Combined relevance score after time decay
    vector_similarity: float  # Raw cosine similarity


@dataclass
class MemoryConfig:
    """Configuration for the memory plugin."""

    embedding_provider: str = "openai"
    embedding_model: str = "text-embedding-3-small"
    embedding_api_key: str = ""

    storage_backend: str = "sqlite"
    storage_path: str = "./data/memory.db"
    postgres_url: str = ""
    redis_url: str = ""

    enable_knowledge_graph: bool = True
    enable_summary_compression: bool = True

    time_decay_half_life_days: float = 30.0
    compression_threshold: int = 50
    compression_batch_size: int = 10

    summary_model: str = "gpt-4o-mini"
    summary_api_key: str = ""

    # LLM endpoints (when running inside Dify, these are provided)
    llm_api_url: str = ""
    llm_api_key: str = ""

    # Embedding dimension (auto-detected from model, but can be overridden)
    embedding_dim: int = 0  # 0 = auto-detect

    top_k_default: int = 5

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryConfig:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
