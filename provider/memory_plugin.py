"""
Core Memory Plugin — the main entry point for the Dify long-term memory plugin.

Combines vector retrieval, knowledge graph, time decay, and summary compression
into a unified memory layer.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Optional

from models import Memory, MemoryConfig, MemoryType, SearchResult
from storage import StorageBackend, create_storage
from utils import (
    KnowledgeGraphExtractor,
    SummaryCompressor,
    batch_cosine_similarity,
    compute_importance,
    get_embedding,
    truncate_text,
)

logger = logging.getLogger(__name__)


class MemoryPlugin:
    """
    The main memory plugin class.

    Usage:
        config = MemoryConfig(
            embedding_api_key="sk-...",
            summary_api_key="sk-...",
            storage_backend="sqlite",
            storage_path="./data/memory.db",
        )
        memory = MemoryPlugin(config)

        # Store a memory
        memory.add(user_id="user_123", content="用户喜欢 Python")

        # Search memories
        results = memory.search(user_id="user_123", query="编程偏好")
    """

    def __init__(self, config: MemoryConfig | dict[str, Any]):
        if isinstance(config, dict):
            config = MemoryConfig.from_dict(config)
        self.config = config

        # Initialize storage
        self.storage: StorageBackend = create_storage(config)

        # Initialize knowledge graph extractor
        if config.enable_knowledge_graph:
            self.kg_extractor = KnowledgeGraphExtractor(
                storage=self.storage,
                llm_model=config.summary_model,
                llm_api_key=config.summary_api_key or config.llm_api_key,
                llm_api_url=config.llm_api_url,
                embedding_provider=config.embedding_provider,
                embedding_model=config.embedding_model,
                embedding_api_key=config.embedding_api_key,
            )
        else:
            self.kg_extractor = None

        # Initialize summary compressor
        if config.enable_summary_compression:
            self.compressor = SummaryCompressor(
                storage=self.storage,
                llm_model=config.summary_model,
                llm_api_key=config.summary_api_key or config.llm_api_key,
                llm_api_url=config.llm_api_url,
                embedding_provider=config.embedding_provider,
                embedding_model=config.embedding_model,
                embedding_api_key=config.embedding_api_key,
                compression_threshold=config.compression_threshold,
                batch_size=config.compression_batch_size,
            )
        else:
            self.compressor = None

        logger.info(
            "MemoryPlugin initialized: storage=%s, kg=%s, compression=%s",
            config.storage_backend,
            config.enable_knowledge_graph,
            config.enable_summary_compression,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add(
        self,
        user_id: str,
        content: str,
        metadata: Optional[dict[str, Any]] = None,
        topic: Optional[str] = None,
        source: str = "chat",
        importance: float = 1.0,
    ) -> Memory:
        """
        Store a new memory.

        Args:
            user_id: User identifier.
            content: Memory text content.
            metadata: Optional metadata dict.
            topic: Optional topic tag.
            source: Where this memory came from.
            importance: Initial importance score (0-1).

        Returns:
            The created Memory object.
        """
        # Generate embedding
        embedding: list[float] = []
        if self.config.embedding_api_key:
            try:
                embedding = get_embedding(
                    text=content,
                    provider=self.config.embedding_provider,
                    model=self.config.embedding_model,
                    api_key=self.config.embedding_api_key,
                )
            except Exception as e:
                logger.error("Failed to generate embedding: %s", e)

        # Create memory record
        memory = Memory(
            user_id=user_id,
            content=content,
            embedding=embedding,
            memory_type=MemoryType.RAW,
            metadata=metadata or {},
            importance_score=importance,
            created_at=time.time(),
            updated_at=time.time(),
            source=source,
            topic=topic,
        )

        # Store
        self.storage.add_memory(memory)
        logger.info("Added memory %s for user %s (topic: %s)", memory.id, user_id, topic)

        # Extract knowledge graph
        if self.kg_extractor:
            try:
                self.kg_extractor.extract_from_memory(memory)
            except Exception as e:
                logger.error("Knowledge graph extraction failed: %s", e)

        # Check if compression should run
        if self.compressor:
            try:
                if self.compressor.should_compress(user_id):
                    self.compressor.compress(user_id)
            except Exception as e:
                logger.error("Memory compression failed: %s", e)

        return memory

    def search(
        self,
        user_id: str,
        query: str,
        top_k: int = 0,
        include_kg: bool = True,
    ) -> list[SearchResult]:
        """
        Search memories by semantic query.

        Combines vector similarity with time-decayed importance score
        for final ranking.

        Args:
            user_id: User identifier.
            query: Search query text.
            top_k: Number of results (default from config).
            include_kg: Whether to include knowledge graph context.

        Returns:
            List of SearchResult objects, sorted by combined score.
        """
        top_k = top_k or self.config.top_k_default

        # Generate query embedding
        query_embedding: list[float] = []
        if self.config.embedding_api_key:
            try:
                query_embedding = get_embedding(
                    text=query,
                    provider=self.config.embedding_provider,
                    model=self.config.embedding_model,
                    api_key=self.config.embedding_api_key,
                )
            except Exception as e:
                logger.error("Failed to generate query embedding: %s", e)

        # Get all memory embeddings for this user
        all_embeddings = self.storage.get_all_embeddings(user_id)

        if not all_embeddings or not query_embedding:
            # Fallback: return recent memories
            memories = self.storage.list_memories(user_id, limit=top_k)
            return [
                SearchResult(memory=m, score=m.importance_score, vector_similarity=0.0)
                for m in memories
            ]

        # Compute vector similarities
        mem_ids = [e[0] for e in all_embeddings]
        mem_vectors = [e[1] for e in all_embeddings]
        mem_objects = [e[2] for e in all_embeddings]

        similarities = batch_cosine_similarity(query_embedding, mem_vectors)

        # Compute combined scores: vector_similarity * importance (with time decay)
        now = time.time()
        results: list[SearchResult] = []
        for i, sim in enumerate(similarities):
            mem = mem_objects[i]
            current_importance = compute_importance(
                base_score=mem.importance_score,
                created_at=mem.created_at,
                recall_count=mem.recall_count,
                half_life_days=self.config.time_decay_half_life_days,
                now=now,
            )
            combined_score = sim * current_importance

            results.append(SearchResult(
                memory=mem,
                score=combined_score,
                vector_similarity=sim,
            ))

            # Boost recall count for retrieved memories
            mem.recall_count += 1
            mem.updated_at = now
            self.storage.update_memory(mem)

        # Sort by combined score and return top_k
        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]

    def get_context(
        self,
        user_id: str,
        query: str,
        top_k: int = 0,
        include_kg: bool = True,
        max_chars: int = 2000,
    ) -> str:
        """
        Get a formatted context string for an agent.

        This is the main method to call when injecting memory into an agent's prompt.

        Args:
            user_id: User identifier.
            query: The current user query or context.
            top_k: Number of memories to retrieve.
            include_kg: Whether to include knowledge graph context.
            max_chars: Maximum character limit for the context.

        Returns:
            A formatted string containing relevant memories and KG context.
        """
        results = self.search(user_id, query, top_k=top_k, include_kg=include_kg)

        lines: list[str] = []

        # Add knowledge graph context
        if include_kg and self.kg_extractor:
            kg_context = self.kg_extractor.get_entity_context(user_id, query)
            if kg_context:
                lines.append(kg_context)
                lines.append("")

        # Add memory context
        if results:
            lines.append("[Relevant Memories]")
            for i, result in enumerate(results, 1):
                mem = result.memory
                mem_type_label = "Summary" if mem.memory_type == MemoryType.SUMMARY else "Memory"
                topic_label = f" [{mem.topic}]" if mem.topic else ""
                lines.append(
                    f"{i}. ({mem_type_label}{topic_label}, relevance={result.score:.2f}) "
                    f"{truncate_text(mem.content, max_chars // len(results))}"
                )
        else:
            lines.append("[No relevant memories found]")

        context = "\n".join(lines)

        # Truncate if over max_chars
        if len(context) > max_chars:
            context = context[:max_chars - 3] + "..."

        return context

    def list_memories(
        self,
        user_id: str,
        memory_type: Optional[MemoryType] = None,
        limit: int = 20,
    ) -> list[Memory]:
        """List memories for a user."""
        return self.storage.list_memories(user_id, memory_type=memory_type, limit=limit)

    def delete(self, memory_id: str) -> bool:
        """Delete a memory by ID."""
        return self.storage.delete_memory(memory_id)

    def clear_user(self, user_id: str) -> int:
        """Clear all memories for a user. Returns count deleted."""
        memories = self.storage.list_memories(user_id, limit=10000)
        count = 0
        for mem in memories:
            if self.storage.delete_memory(mem.id):
                count += 1
        return count

    def compress_now(self, user_id: str) -> int:
        """Manually trigger compression for a user."""
        if self.compressor:
            return self.compressor.compress(user_id)
        return 0

    def get_stats(self, user_id: str) -> dict[str, Any]:
        """Get memory statistics for a user."""
        total = self.storage.count_memories(user_id)
        all_mems = self.storage.list_memories(user_id, limit=10000)
        summaries = [m for m in all_mems if m.memory_type == MemoryType.SUMMARY]
        entities = self.storage.list_entities(user_id, limit=10000)
        relations = self.storage.list_relations(user_id, limit=10000)

        avg_importance = (
            sum(m.importance_score for m in all_mems) / len(all_mems)
            if all_mems else 0.0
        )

        return {
            "total_memories": total,
            "total_summaries": len(summaries),
            "total_entities": len(entities),
            "total_relations": len(relations),
            "avg_importance": round(avg_importance, 3),
            "storage_backend": self.config.storage_backend,
        }

    def close(self) -> None:
        """Close storage connections."""
        self.storage.close()
