"""
Knowledge graph extractor.

Uses an LLM to extract entity-relation triples from memory content.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Optional

from models import Entity, Memory, Relation
from storage import StorageBackend
from utils.helpers import call_llm, get_embedding, safe_json_parse

logger = logging.getLogger(__name__)

EXTRACTION_PROMPT = """You are a knowledge graph extractor. Given a text, extract all entity-relation triples.

Format your response as a JSON object:
{
  "entities": [
    {"name": "EntityName", "type": "person|place|concept|organization|technology|other", "description": "brief description"}
  ],
  "relations": [
    {"subject": "EntityName", "predicate": "relation type", "object": "EntityName"}
  ]
}

Rules:
- Entity names should be normalized (e.g., "Python" not "python language")
- Relation predicates should be lowercase verb phrases (e.g., "prefers", "works_at", "knows")
- Only extract clear, factual relationships
- If no entities or relations can be extracted, return empty arrays

Text:
{text}

Respond with valid JSON only, no markdown formatting."""


class KnowledgeGraphExtractor:
    """Extracts and stores entity-relation triples from memories."""

    def __init__(
        self,
        storage: StorageBackend,
        llm_model: str,
        llm_api_key: str,
        llm_api_url: str = "",
        embedding_provider: str = "openai",
        embedding_model: str = "text-embedding-3-small",
        embedding_api_key: str = "",
    ):
        self.storage = storage
        self.llm_model = llm_model
        self.llm_api_key = llm_api_key
        self.llm_api_url = llm_api_url
        self.embedding_provider = embedding_provider
        self.embedding_model = embedding_model
        self.embedding_api_key = embedding_api_key

    def extract_from_memory(self, memory: Memory) -> None:
        """Extract entities and relations from a memory and store them."""
        try:
            response = call_llm(
                messages=[
                    {
                        "role": "system",
                        "content": "You are a knowledge graph extraction assistant.",
                    },
                    {
                        "role": "user",
                        "content": EXTRACTION_PROMPT.format(text=memory.content),
                    }
                ],
                model=self.llm_model,
                api_key=self.llm_api_key,
                api_url=self.llm_api_url,
                temperature=0.0,
            )

            data = safe_json_parse(response, default={"entities": [], "relations": []})
            if not data:
                return

            entities_data = data.get("entities", [])
            relations_data = data.get("relations", [])

            # Store entities
            entity_name_to_id: dict[str, str] = {}
            for ent_data in entities_data:
                name = ent_data.get("name", "").strip()
                if not name:
                    continue
                entity = self._upsert_entity(
                    user_id=memory.user_id,
                    name=name,
                    entity_type=ent_data.get("type", "other"),
                    description=ent_data.get("description", ""),
                    source_memory_id=memory.id,
                )
                if entity:
                    entity_name_to_id[name] = entity.id

            # Store relations
            for rel_data in relations_data:
                subj = rel_data.get("subject", "").strip()
                pred = rel_data.get("predicate", "").strip()
                obj = rel_data.get("object", "").strip()
                if not subj or not pred or not obj:
                    continue
                self._add_relation(
                    user_id=memory.user_id,
                    subject_name=subj,
                    subject_id=entity_name_to_id.get(subj, ""),
                    predicate=pred,
                    object_name=obj,
                    object_id=entity_name_to_id.get(obj, ""),
                    source_memory_id=memory.id,
                )

            logger.info(
                "Extracted %d entities, %d relations from memory %s",
                len(entities_data), len(relations_data), memory.id,
            )

        except Exception as e:
            logger.error("Failed to extract knowledge graph from memory %s: %s", memory.id, e)

    def _upsert_entity(
        self,
        user_id: str,
        name: str,
        entity_type: str,
        description: str,
        source_memory_id: str,
    ) -> Optional[Entity]:
        """Create or update an entity."""
        existing = self.storage.get_entity_by_name(user_id, name)
        if existing:
            # Update: merge source memory IDs
            if source_memory_id not in existing.source_memory_ids:
                existing.source_memory_ids.append(source_memory_id)
            if description and description not in existing.description:
                existing.description = f"{existing.description}; {description}".strip("; ")
            existing.updated_at = time.time()
            self.storage.add_entity(existing)
            return existing
        else:
            # Create new entity
            entity = Entity(
                user_id=user_id,
                name=name,
                entity_type=entity_type,
                description=description,
                source_memory_ids=[source_memory_id],
            )
            # Generate embedding for the entity
            if self.embedding_api_key:
                try:
                    entity.embedding = get_embedding(
                        text=f"{name}: {description}",
                        provider=self.embedding_provider,
                        model=self.embedding_model,
                        api_key=self.embedding_api_key,
                    )
                except Exception as e:
                    logger.warning("Failed to embed entity %s: %s", name, e)
            self.storage.add_entity(entity)
            return entity

    def _add_relation(
        self,
        user_id: str,
        subject_name: str,
        subject_id: str,
        predicate: str,
        object_name: str,
        object_id: str,
        source_memory_id: str,
    ) -> None:
        """Add a relation."""
        relation = Relation(
            user_id=user_id,
            subject_entity_id=subject_id,
            subject_name=subject_name,
            predicate=predicate,
            object_entity_id=object_id,
            object_name=object_name,
            source_memory_id=source_memory_id,
        )
        self.storage.add_relation(relation)

    def get_entity_context(self, user_id: str, query: str, top_k: int = 5) -> str:
        """
        Get knowledge graph context relevant to a query.
        Returns a formatted string of entities and relations.
        """
        entities = self.storage.list_entities(user_id, limit=100)
        relations = self.storage.list_relations(user_id, limit=200)

        if not entities and not relations:
            return ""

        # Simple keyword matching for now; could use vector search on entity embeddings
        query_lower = query.lower()
        relevant_entities = [
            e for e in entities
            if e.name.lower() in query_lower
            or query_lower in e.name.lower()
            or any(w in e.description.lower() for w in query_lower.split())
        ]

        relevant_entity_names = {e.name for e in relevant_entities}
        relevant_relations = [
            r for r in relations
            if r.subject_name in relevant_entity_names
            or r.object_name in relevant_entity_names
        ]

        if not relevant_entities and not relevant_relations:
            return ""

        lines = ["[Knowledge Graph Context]"]
        if relevant_entities:
            lines.append("Entities:")
            for e in relevant_entities[:top_k]:
                lines.append(f"  - {e.name} ({e.entity_type}): {e.description}")
        if relevant_relations:
            lines.append("Relations:")
            for r in relevant_relations[:top_k * 2]:
                lines.append(f"  - {r.subject_name} --[{r.predicate}]--> {r.object_name}")

        return "\n".join(lines)
