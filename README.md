# Long Term Memory Plugin for Dify

A Dify plugin that gives agents persistent long-term memory — combining **vector retrieval**, **knowledge graph**, **time decay**, and **summary compression** into one unified memory layer.

## Features

| Feature | Description |
|---|---|
| **Vector Retrieval** | Semantic search over past conversations using embedding models |
| **Knowledge Graph** | Extracts and stores entity-relation triples for structured recall |
| **Time Decay** | Memories naturally fade over time; recent and frequently recalled memories stay fresh |
| **Summary Compression** | Periodically compresses old memories into concise summaries to save context window |

## Architecture

```
User Input
    │
    ▼
┌─────────────────────────────────────┐
│         Memory Plugin (Dify)        │
│                                     │
│  ┌──────────┐   ┌───────────────┐  │
│  │  Vector   │   │  Knowledge    │  │
│  │  Store    │   │  Graph        │  │
│  └────┬─────┘   └──────┬────────┘  │
│       │                 │           │
│  ┌────┴─────────────────┴────────┐  │
│  │      Memory Manager           │  │
│  │  (merge + rank + time decay)  │  │
│  └────────────┬──────────────────┘  │
│               │                     │
│  ┌────────────┴──────────────────┐  │
│  │   Summary Compressor          │  │
│  │   (LLM-based compression)     │  │
│  └───────────────────────────────┘  │
│                                     │
│  ┌───────────────────────────────┐  │
│  │   Storage Backends            │  │
│  │  SQLite / PostgreSQL / Redis  │  │
│  └───────────────────────────────┘  │
└─────────────────────────────────────┘
    │
    ▼
  Agent gets enriched context
```

## Quick Start

### Prerequisites

- Python 3.10+
- Dify instance (local or cloud)
- An embedding model API key (OpenAI, Jina, etc.)

### Installation

```bash
# Clone the repo
git clone https://github.com/moonloveforever/long-term-memory-plugin.git
cd long-term-memory-plugin

# Install dependencies
pip install -r requirements.txt

# Copy and edit config
cp .env.example .env
# Edit .env with your API keys and storage settings
```

### Configure in Dify

1. In Dify, go to **Plugins** → **Install from Local**
2. Upload the plugin directory
3. Configure your embedding model and storage backend in the plugin settings
4. Enable the plugin for your agent

### Usage

```python
from provider.memory_plugin import MemoryPlugin

memory = MemoryPlugin(config={
    "embedding_provider": "openai",
    "embedding_model": "text-embedding-3-small",
    "storage_backend": "sqlite",
    "storage_path": "./data/memory.db",
    "enable_knowledge_graph": True,
    "enable_summary_compression": True,
    "time_decay_half_life_days": 30,
})

# Store a memory
memory.add(
    user_id="user_123",
    content="用户喜欢用 Python 写后端，偏好 FastAPI 框架",
    metadata={"source": "chat", "topic": "tech_preference"}
)

# Retrieve relevant memories
results = memory.search(
    user_id="user_123",
    query="用户用什么编程语言？",
    top_k=5
)
```

## Configuration

| Parameter | Default | Description |
|---|---|---|
| `embedding_provider` | `openai` | Embedding model provider |
| `embedding_model` | `text-embedding-3-small` | Embedding model name |
| `storage_backend` | `sqlite` | Storage: `sqlite`, `postgres`, `redis` |
| `enable_knowledge_graph` | `true` | Enable entity-relation extraction |
| `enable_summary_compression` | `true` | Enable automatic memory compression |
| `time_decay_half_life_days` | `30` | Days for memory importance to halve |
| `compression_threshold` | `50` | Compress when memories exceed this count |
| `summary_model` | `gpt-4o-mini` | LLM model for summary compression |

## Storage Backends

- **SQLite** — Zero-config, great for development and single-instance deployments
- **PostgreSQL** — Production-grade, supports pgvector for efficient similarity search
- **Redis** — High-performance option with Redis Stack's vector search

## How It Works

### 1. Vector Retrieval

Every memory is embedded and stored as a vector. On retrieval, the query is embedded and compared using cosine similarity to find the most relevant memories.

### 2. Knowledge Graph

When a memory is stored, an LLM extracts entity-relation triples (e.g., `(User, prefers, Python)`). These triples form a graph that enables structured queries like "What programming languages does the user know?"

### 3. Time Decay

Each memory has an `importance_score` that decays over time:

```
score = base_score × (0.5) ^ (days_elapsed / half_life)
```

Each time a memory is recalled, its importance gets a boost, keeping frequently useful memories fresh.

### 4. Summary Compression

When the number of memories for a user exceeds a threshold, older low-importance memories are grouped by topic and compressed into a single summary memory using an LLM. This keeps the context window manageable while preserving key information.

## Development

```bash
# Install dev dependencies
pip install -r requirements-dev.txt

# Run tests
pytest tests/

# Run linting
ruff check .

# Run type checking
mypy provider/
```

## License

MIT

## Contributing

PRs welcome! Please open an issue first to discuss what you'd like to change.
