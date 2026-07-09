"""
Summary compressor.

Periodically compresses old, low-importance memories into concise summaries
to save context window while preserving key information.
"""
from __future__ import annotations

import logging
import time
import uuid
from typing import Optional

from models import Memory, MemoryType
from storage import StorageBackend
from utils.helpers import call_llm, get_embedding, truncate_text

logger = logging.getLogger(__name__)

SUMMARY_PROMPT = """You are a memory summarization assistant. Given multiple memory fragments, create a concise summary that preserves all key facts, preferences, and important details.

Guidelines:
- Merge duplicate or overlapping information
- Keep specific facts (names, dates, numbers, preferences)
- Remove redundant details
- Write in third person
- Keep it concise but don't lose important information
- If memories are about the same topic, merge them into one coherent summary

Memories to summarize:

{memories}

Write a single summary paragraph (or a few bullet points if the content is diverse):"""

TOPIC_EXTRACT_PROMPT = """Given the following text, extract a single topic keyword or short phrase (1-3 words) that best describes the main theme. Respond with only the topic, nothing else.

Text:
{text}"""


class SummaryCompressor:
    """Compresses old memories into summary memories."""

    def __init__(
        self,
        storage: StorageBackend,
        llm_model: str,
        llm_api_key: str,
        llm_api_url: str = "",
        embedding_provider: str = "openai",
        embedding_model: str = "text-embedding-3-small",
        embedding_api_key: str = "",
        compression_threshold: int = 50,
        batch_size: int = 10,
        importance_threshold: float = 0.3,
    ):
        self.storage = storage
        self.llm_model = llm_model
        self.llm_api_key = llm_api_key
        self.llm_api_url = llm_api_url
        self.embedding_provider = embedding_provider
        self.embedding_model = embedding_model
        self.embedding_api_key = embedding_api_key
        self.compression_threshold = compression_threshold
        self.batch_size = batch_size
        self.importance_threshold = importance_threshold

    def should_compress(self, user_id: str) -> bool:
        """Check if compression should run for this user."""
        count = self.storage.count_memories(user_id)
        return count > self.compression_threshold

    def compress(self, user_id: str) -> int:
        """
        Compress old low-importance memories for a user.
        Returns the number of memories compressed.
        """
        if not self.should_compress(user_id):
            logger.info("Compression not needed for user %s (below threshold)", user_id)
            return 0

        old_memories = self.storage.get_old_low_importance_memories(
            user_id=user_id,
            threshold=self.importance_threshold,
            limit=self.batch_size,
        )

        if not old_memories:
            logger.info("No memories to compress for user %s", user_id)
            return 0

        logger.info(
            "Compressing %d memories for user %s", len(old_memories), user_id
        )

        # Group memories by topic for better summaries
        topic_groups = self._group_by_topic(old_memories)

        compressed_count = 0
        memory_ids_to_delete: list[str] = []

        for topic, memories in topic_groups.items():
            try:
                summary_text = self._generate_summary(memories)
                if not summary_text:
                    continue

                # Extract topic if not already set
                if not topic:
                    topic = self._extract_topic(summary_text)

                # Generate embedding for the summary
                embedding = []
                if self.embedding_api_key:
                    try:
                        embedding = get_embedding(
                            text=summary_text,
                            provider=self.embedding_provider,
                            model=self.embedding_model,
                            api_key=self.embedding_api_key,
                        )
                    except Exception as e:
                        logger.warning("Failed to embed summary: %s", e)

                # Create summary memory
                summary_memory = Memory(
                    id=str(uuid.uuid4()),
                    user_id=user_id,
                    content=summary_text,
                    embedding=embedding,
                    memory_type=MemoryType.SUMMARY,
                    metadata={
                        "source_memory_ids": [m.id for m in memories],
                        "compression_count": len(memories),
                        "original_topics": list({m.topic for m in memories if m.topic}),
                    },
                    importance_score=0.8,  # Summaries get a decent base score
                    created_at=time.time(),
                    updated_at=time.time(),
                    source="compression",
                    topic=topic,
                )

                self.storage.add_memory(summary_memory)

                # Mark old memories for deletion
                memory_ids_to_delete.extend(m.id for m in memories)
                compressed_count += len(memories)

                logger.info(
                    "Compressed %d memories into summary (topic: %s)",
                    len(memories), topic or "general",
                )

            except Exception as e:
                logger.error("Failed to compress topic group '%s': %s", topic, e)

        # Delete the old memories that were compressed
        for mid in memory_ids_to_delete:
            self.storage.delete_memory(mid)

        logger.info(
            "Compression complete: %d memories compressed, %d summaries created",
            compressed_count, len(topic_groups),
        )
        return compressed_count

    def _group_by_topic(self, memories: list[Memory]) -> dict[str, list[Memory]]:
        """Group memories by their topic field."""
        groups: dict[str, list[Memory]] = {}
        for mem in memories:
            topic = mem.topic or "general"
            if topic not in groups:
                groups[topic] = []
            groups[topic].append(mem)
        return groups

    def _generate_summary(self, memories: list[Memory]) -> Optional[str]:
        """Use LLM to generate a summary of multiple memories."""
        # Format memories for the prompt
        mem_texts = []
        for i, mem in enumerate(memories, 1):
            mem_texts.append(f"{i}. [{mem.topic or 'general'}] {mem.content}")

        prompt = SUMMARY_PROMPT.format(memories="\n".join(mem_texts))

        response = call_llm(
            messages=[
                {"role": "system", "content": "You are a memory summarization assistant."},
                {"role": "user", "content": prompt},
            ],
            model=self.llm_model,
            api_key=self.llm_api_key,
            api_url=self.llm_api_url,
            temperature=0.2,
        )

        return response.strip() if response else None

    def _extract_topic(self, text: str) -> str:
        """Extract a topic keyword from text."""
        try:
            response = call_llm(
                messages=[
                    {"role": "user", "content": TOPIC_EXTRACT_PROMPT.format(text=truncate_text(text, 200))},
                ],
                model=self.llm_model,
                api_key=self.llm_api_key,
                api_url=self.llm_api_url,
                temperature=0.0,
            )
            return response.strip().lower() if response else "general"
        except Exception:
            return "general"
