"""
Dify plugin entry point.

This module provides the interface between the memory plugin and Dify's
plugin system. It exposes memory operations as Dify tools.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any

from models import MemoryConfig, MemoryType
from provider import MemoryPlugin

logger = logging.getLogger(__name__)


def load_config() -> MemoryConfig:
    """Load configuration from environment variables."""
    return MemoryConfig(
        embedding_provider=os.getenv("EMBEDDING_PROVIDER", "openai"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
        embedding_api_key=os.getenv("EMBEDDING_API_KEY", ""),
        storage_backend=os.getenv("STORAGE_BACKEND", "sqlite"),
        storage_path=os.getenv("STORAGE_PATH", "./data/memory.db"),
        postgres_url=os.getenv("POSTGRES_URL", ""),
        redis_url=os.getenv("REDIS_URL", ""),
        enable_knowledge_graph=os.getenv("ENABLE_KNOWLEDGE_GRAPH", "true").lower() == "true",
        enable_summary_compression=os.getenv("ENABLE_SUMMARY_COMPRESSION", "true").lower() == "true",
        time_decay_half_life_days=float(os.getenv("TIME_DECAY_HALF_LIFE_DAYS", "30")),
        compression_threshold=int(os.getenv("COMPRESSION_THRESHOLD", "50")),
        summary_model=os.getenv("SUMMARY_MODEL", "gpt-4o-mini"),
        summary_api_key=os.getenv("SUMMARY_API_KEY", ""),
        llm_api_url=os.getenv("LLM_API_URL", ""),
        llm_api_key=os.getenv("LLM_API_KEY", ""),
    )


# Singleton plugin instance
_plugin: MemoryPlugin | None = None


def get_plugin() -> MemoryPlugin:
    """Get or create the singleton plugin instance."""
    global _plugin
    if _plugin is None:
        config = load_config()
        _plugin = MemoryPlugin(config)
    return _plugin


# ---------------------------------------------------------------------------
# Dify Tool Implementations
# ---------------------------------------------------------------------------


def memory_search(query: str, top_k: int = 5, user_id: str = "", **kwargs) -> str:
    """
    Search agent's long-term memory by semantic query.

    Args:
        query: The search query text.
        top_k: Number of memories to retrieve.
        user_id: User identifier (from Dify context if available).

    Returns:
        JSON string with search results.
    """
    plugin = get_plugin()
    uid = user_id or kwargs.get("conversation_id", "default")

    results = plugin.search(user_id=uid, query=query, top_k=top_k)
    output = []
    for r in results:
        output.append({
            "content": r.memory.content,
            "score": round(r.score, 3),
            "vector_similarity": round(r.vector_similarity, 3),
            "type": r.memory.memory_type.value,
            "topic": r.memory.topic,
            "created_at": r.memory.created_at,
        })
    return json.dumps({"results": output, "count": len(output)}, ensure_ascii=False)


def memory_add(content: str, metadata: str = "", user_id: str = "", **kwargs) -> str:
    """
    Store a new memory.

    Args:
        content: The memory content text.
        metadata: JSON string of additional metadata.
        user_id: User identifier.

    Returns:
        JSON string with the created memory ID.
    """
    plugin = get_plugin()
    uid = user_id or kwargs.get("conversation_id", "default")

    meta = json.loads(metadata) if metadata else {}

    mem = plugin.add(user_id=uid, content=content, metadata=meta)
    return json.dumps({
        "memory_id": mem.id,
        "status": "created",
        "content_preview": content[:100],
    }, ensure_ascii=False)


def memory_list(limit: int = 20, user_id: str = "", **kwargs) -> str:
    """
    List all memories for the current user.

    Args:
        limit: Maximum number of memories to return.
        user_id: User identifier.

    Returns:
        JSON string with memory list.
    """
    plugin = get_plugin()
    uid = user_id or kwargs.get("conversation_id", "default")

    memories = plugin.list_memories(user_id=uid, limit=limit)
    output = []
    for m in memories:
        output.append({
            "id": m.id,
            "content": m.content[:200],
            "type": m.memory_type.value,
            "topic": m.topic,
            "importance": round(m.importance_score, 3),
            "recall_count": m.recall_count,
            "created_at": m.created_at,
        })
    return json.dumps({"memories": output, "count": len(output)}, ensure_ascii=False)


def memory_delete(memory_id: str, **kwargs) -> str:
    """
    Delete a specific memory by ID.

    Args:
        memory_id: The memory ID to delete.

    Returns:
        JSON string with deletion status.
    """
    plugin = get_plugin()
    deleted = plugin.delete(memory_id)
    return json.dumps({
        "memory_id": memory_id,
        "deleted": deleted,
    }, ensure_ascii=False)


def memory_context(query: str, user_id: str = "", top_k: int = 5, **kwargs) -> str:
    """
    Get formatted memory context for agent injection.

    This is the primary tool to call before generating an agent response.
    It returns a formatted string with relevant memories and knowledge graph context.

    Args:
        query: The current user query or conversation context.
        user_id: User identifier.
        top_k: Number of memories to include.

    Returns:
        Formatted context string.
    """
    plugin = get_plugin()
    uid = user_id or kwargs.get("conversation_id", "default")

    context = plugin.get_context(user_id=uid, query=query, top_k=top_k)
    return context


def memory_stats(user_id: str = "", **kwargs) -> str:
    """
    Get memory statistics for a user.

    Returns:
        JSON string with memory stats.
    """
    plugin = get_plugin()
    uid = user_id or kwargs.get("conversation_id", "default")

    stats = plugin.get_stats(uid)
    return json.dumps(stats, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Dify Plugin Lifecycle
# ---------------------------------------------------------------------------

def on_install() -> None:
    """Called when the plugin is installed in Dify."""
    logger.info("Long Term Memory plugin installed")
    # Initialize storage
    get_plugin()


def on_uninstall() -> None:
    """Called when the plugin is uninstalled."""
    global _plugin
    if _plugin:
        _plugin.close()
        _plugin = None
    logger.info("Long Term Memory plugin uninstalled")


# Tool registry for Dify
TOOLS = {
    "memory_search": {
        "fn": memory_search,
        "description": "Search agent's long-term memory by semantic query",
        "params": {
            "query": {"type": "string", "required": True},
            "top_k": {"type": "number", "required": False, "default": 5},
        },
    },
    "memory_add": {
        "fn": memory_add,
        "description": "Store a new memory",
        "params": {
            "content": {"type": "string", "required": True},
            "metadata": {"type": "string", "required": False, "default": ""},
        },
    },
    "memory_list": {
        "fn": memory_list,
        "description": "List all memories for the current user",
        "params": {
            "limit": {"type": "number", "required": False, "default": 20},
        },
    },
    "memory_delete": {
        "fn": memory_delete,
        "description": "Delete a specific memory by ID",
        "params": {
            "memory_id": {"type": "string", "required": True},
        },
    },
    "memory_context": {
        "fn": memory_context,
        "description": "Get formatted memory context for agent injection",
        "params": {
            "query": {"type": "string", "required": True},
            "top_k": {"type": "number", "required": False, "default": 5},
        },
    },
    "memory_stats": {
        "fn": memory_stats,
        "description": "Get memory statistics for a user",
        "params": {},
    },
}


def call_tool(tool_name: str, params: dict[str, Any]) -> str:
    """
    Call a tool by name with the given parameters.
    This is the main entry point for Dify to call plugin tools.
    """
    if tool_name not in TOOLS:
        return json.dumps({"error": f"Unknown tool: {tool_name}"})

    tool = TOOLS[tool_name]
    fn = tool["fn"]
    return fn(**params)


if __name__ == "__main__":
    # For local testing
    import sys

    if len(sys.argv) < 2:
        print("Usage: python main.py <tool_name> [params_json]")
        sys.exit(1)

    tool_name = sys.argv[1]
    params = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}

    result = call_tool(tool_name, params)
    print(result)
