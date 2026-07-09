"""
Example: Basic usage of the Long Term Memory Plugin.

This example shows how to use the memory plugin standalone (without Dify).
"""
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import MemoryConfig
from provider import MemoryPlugin


def main():
    # Configure the plugin
    config = MemoryConfig(
        embedding_provider="openai",
        embedding_model="text-embedding-3-small",
        embedding_api_key=os.getenv("OPENAI_API_KEY", ""),  # Set your API key
        storage_backend="sqlite",
        storage_path="./data/example_memory.db",
        enable_knowledge_graph=True,
        enable_summary_compression=True,
        time_decay_half_life_days=30,
        compression_threshold=10,  # Low threshold for demo
        summary_model="gpt-4o-mini",
        summary_api_key=os.getenv("OPENAI_API_KEY", ""),
    )

    # Create the plugin
    memory = MemoryPlugin(config)

    # --- Store memories ---
    print("=== Storing Memories ===")
    memory.add(
        user_id="user_001",
        content="用户张三是一名Python后端工程师，主要使用FastAPI框架。",
        topic="profile",
    )
    memory.add(
        user_id="user_001",
        content="张三最近在学习Rust语言，觉得Rust的所有权机制很有趣。",
        topic="learning",
    )
    memory.add(
        user_id="user_001",
        content="用户偏好简洁的代码风格，不喜欢过多的注释。",
        topic="preferences",
    )
    memory.add(
        user_id="user_001",
        content="张三的团队有5个人，使用Git做版本控制，部署在AWS上。",
        topic="team",
    )

    # --- Search memories ---
    print("\n=== Searching: '张三用什么编程语言？' ===")
    results = memory.search(user_id="user_001", query="张三用什么编程语言？", top_k=3)
    for r in results:
        print(f"  [score={r.score:.3f}] {r.memory.content}")

    # --- Get formatted context ---
    print("\n=== Formatted Context ===")
    context = memory.get_context(
        user_id="user_001",
        query="张三的技术栈和团队情况",
        top_k=5,
    )
    print(context)

    # --- List all memories ---
    print("\n=== All Memories ===")
    memories = memory.list_memories(user_id="user_001", limit=20)
    for m in memories:
        print(f"  [{m.memory_type.value}] {m.topic or 'no-topic'}: {m.content[:60]}")

    # --- Get stats ---
    print("\n=== Stats ===")
    stats = memory.get_stats("user_001")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    # --- Knowledge graph ---
    if config.enable_knowledge_graph:
        print("\n=== Knowledge Graph ===")
        entities = memory.storage.list_entities("user_001")
        print(f"  Entities ({len(entities)}):")
        for e in entities:
            print(f"    - {e.name} ({e.entity_type}): {e.description[:60]}")

        relations = memory.storage.list_relations("user_001")
        print(f"  Relations ({len(relations)}):")
        for r in relations:
            print(f"    - {r.subject_name} --[{r.predicate}]--> {r.object_name}")

    memory.close()
    print("\n=== Done ===")


if __name__ == "__main__":
    main()
