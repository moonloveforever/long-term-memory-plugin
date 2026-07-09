# Architecture

## Overview

The Long Term Memory Plugin provides four complementary memory mechanisms for Dify agents:

```
User Input → Memory Plugin → Agent gets enriched context
                │
                ├── Vector Retrieval (semantic search)
                ├── Knowledge Graph (entity-relation extraction)
                ├── Time Decay (importance fading)
                └── Summary Compression (context window management)
```

## Component Design

### 1. MemoryPlugin (`provider/memory_plugin.py`)

The orchestrator. Receives `add` / `search` / `get_context` calls and coordinates all subsystems.

- On `add`: generates embedding → stores memory → extracts KG triples → checks if compression needed
- On `search`: embeds query → vector search → applies time decay → boosts recall count → returns ranked results
- On `get_context`: calls `search` + `get_entity_context` → formats into a single string for agent injection

### 2. Storage Layer (`storage/backends.py`)

Abstract `StorageBackend` interface with three implementations:

| Backend | When to Use | Vector Search Method |
|---|---|---|
| SQLite | Development, single-instance | Python-side cosine similarity (numpy) |
| PostgreSQL + pgvector | Production, scalable | Native vector similarity in DB |
| Redis Stack | High-performance, low-latency | RediSearch vector similarity |

### 3. Knowledge Graph (`utils/knowledge_graph.py`)

- **Extraction**: LLM extracts entity-relation triples from each new memory
- **Storage**: Entities deduplicated by name; relations linked to source memories
- **Retrieval**: Keyword-based entity matching → returns formatted entity + relation context

### 4. Time Decay (`utils/helpers.py`)

Exponential decay model:

```
importance = base_score × 0.5^(days_elapsed / half_life) × min(1 + 0.1 × recall_count, 2.0)
```

- `base_score`: Set at creation time (default 1.0)
- `days_elapsed`: Days since memory creation
- `half_life`: Configurable (default 30 days)
- `recall_count`: Each retrieval boosts importance by 10%, capped at 2x

### 5. Summary Compression (`utils/compressor.py`)

Triggered when memory count exceeds threshold:

1. Selects old, low-importance memories
2. Groups by topic
3. LLM compresses each group into a summary memory
4. Original memories deleted, summary memory stored with `memory_type=SUMMARY`

```
[10 old memories about "python"] → LLM → [1 summary memory about "python"]
```

## Data Flow

### Adding a Memory

```
add(user_id, content)
  │
  ├─→ get_embedding(content) via OpenAI API
  │
  ├─→ storage.add_memory(memory)
  │
  ├─→ kg_extractor.extract_from_memory(memory)
  │     ├─→ LLM extracts entities + relations
  │     └─→ storage.add_entity() / storage.add_relation()
  │
  └─→ compressor.compress(user_id) [if threshold exceeded]
        ├─→ storage.get_old_low_importance_memories()
        ├─→ LLM generates summary
        ├─→ storage.add_memory(summary_memory)
        └─→ storage.delete_memory(old_memories)
```

### Searching Memories

```
search(user_id, query)
  │
  ├─→ get_embedding(query) via OpenAI API
  │
  ├─→ storage.get_all_embeddings(user_id)
  │
  ├─→ batch_cosine_similarity(query_embedding, all_memory_embeddings)
  │
  ├─→ For each memory:
  │     score = vector_similarity × compute_importance(memory)
  │     memory.recall_count += 1  (boost for future searches)
  │
  └─→ Return top_k results sorted by combined score
```

## File Structure

```
long-term-memory-plugin/
├── main.py                    # Dify plugin entry point + tool definitions
├── manifest.yaml              # Dify plugin manifest
├── provider/
│   ├── __init__.py
│   └── memory_plugin.py       # Core MemoryPlugin class
├── models/
│   ├── __init__.py
│   └── memory.py              # Data models (Memory, Entity, Relation, Config)
├── storage/
│   ├── __init__.py
│   └── backends.py            # SQLite, PostgreSQL, Redis backends
├── utils/
│   ├── __init__.py
│   ├── helpers.py             # Vector ops, time decay, LLM/embedding API calls
│   ├── knowledge_graph.py     # Entity-relation extraction
│   └── compressor.py          # Summary compression
├── tests/
│   ├── __init__.py
│   └── test_memory_plugin.py  # 38 tests covering all components
├── examples/
│   ├── basic_usage.py         # Standalone usage example
│   └── dify_integration.py    # Dify integration example
├── docs/
│   └── ARCHITECTURE.md        # This file
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml
├── .env.example
├── .gitignore
├── LICENSE
└── README.md
```
