# Dify Agent 长期记忆插件

一个 Dify 插件，为 Agent 提供持久的长期记忆能力——集成了**向量检索**、**知识图谱**、**时间衰减**和**摘要压缩**四大记忆机制。

## 功能特性

| 功能 | 说明 |
|---|---|
| **向量检索** | 基于 Embedding 模型的语义搜索，快速定位相关历史记忆 |
| **知识图谱** | 自动抽取实体-关系三元组，结构化存储与召回 |
| **时间衰减** | 记忆重要性随时间指数衰减，经常被召回的记忆保持鲜活 |
| **摘要压缩** | 定期将旧记忆压缩为精简摘要，节省上下文窗口 |

## 架构图

```
用户输入
    │
    ▼
┌─────────────────────────────────────┐
│         记忆插件 (Dify)              │
│                                     │
│  ┌──────────┐   ┌───────────────┐  │
│  │  向量     │   │  知识图谱      │  │
│  │  存储     │   │               │  │
│  └────┬─────┘   └──────┬────────┘  │
│       │                 │           │
│  ┌────┴─────────────────┴────────┐  │
│  │      记忆管理器                │  │
│  │  (合并 + 排序 + 时间衰减)      │  │
│  └────────────┬──────────────────┘  │
│               │                     │
│  ┌────────────┴──────────────────┐  │
│  │   摘要压缩器                   │  │
│  │   (基于 LLM 的压缩)            │  │
│  └───────────────────────────────┘  │
│                                     │
│  ┌───────────────────────────────┐  │
│  │   存储后端                     │  │
│  │  SQLite / PostgreSQL / Redis   │  │
│  └───────────────────────────────┘  │
└─────────────────────────────────────┘
    │
    ▼
  Agent 获得增强的上下文
```

## 快速开始

### 前置条件

- Python 3.10+
- Dify 实例（本地或云端）
- 一个 Embedding 模型的 API Key（OpenAI、Jina 等）

### 安装

```bash
# 克隆仓库
git clone https://github.com/moonloveforever/long-term-memory-plugin.git
cd long-term-memory-plugin

# 安装依赖
pip install -r requirements.txt

# 复制并编辑配置
cp .env.example .env
# 编辑 .env，填入你的 API Key 和存储设置
```

### 在 Dify 中配置

1. 在 Dify 中进入 **插件** → **从本地安装**
2. 上传插件目录
3. 在插件设置中配置 Embedding 模型和存储后端
4. 为你的 Agent 启用该插件

### 使用示例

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

# 存储记忆
memory.add(
    user_id="user_123",
    content="用户喜欢用 Python 写后端，偏好 FastAPI 框架",
    metadata={"source": "chat", "topic": "tech_preference"}
)

# 检索相关记忆
results = memory.search(
    user_id="user_123",
    query="用户用什么编程语言？",
    top_k=5
)
```

## 配置项

| 参数 | 默认值 | 说明 |
|---|---|---|
| `embedding_provider` | `openai` | Embedding 模型提供商 |
| `embedding_model` | `text-embedding-3-small` | Embedding 模型名称 |
| `storage_backend` | `sqlite` | 存储后端：`sqlite`、`postgres`、`redis` |
| `enable_knowledge_graph` | `true` | 是否启用知识图谱抽取 |
| `enable_summary_compression` | `true` | 是否启用自动摘要压缩 |
| `time_decay_half_life_days` | `30` | 记忆重要性半衰期（天） |
| `compression_threshold` | `50` | 触发压缩的记忆数量阈值 |
| `summary_model` | `gpt-4o-mini` | 用于摘要压缩的 LLM 模型 |

## 存储后端

- **SQLite** — 零配置，适合开发环境和单实例部署
- **PostgreSQL** — 生产级方案，支持 pgvector 实现高效向量检索
- **Redis** — 高性能方案，基于 Redis Stack 的向量搜索

## 工作原理

### 1. 向量检索

每条记忆在存储时生成 Embedding 向量。检索时，将查询文本同样转为向量，通过余弦相似度找到最相关的记忆。

### 2. 知识图谱

存储记忆时，LLM 自动抽取实体-关系三元组（如 `(用户, 偏好, Python)`）。这些三元组构成知识图谱，支持结构化查询，例如"用户会哪些编程语言？"

### 3. 时间衰减

每条记忆有一个 `importance_score`（重要性分数），随时间指数衰减：

```
score = base_score × (0.5) ^ (天数 / 半衰期)
```

每次记忆被召回时，重要性分数获得提升（+10%，上限 2 倍），保持高频使用的记忆始终鲜活。

### 4. 摘要压缩

当用户的记忆数量超过阈值时，旧的低重要性记忆会按主题分组，由 LLM 压缩为一条摘要记忆。这样既节省上下文窗口，又保留了关键信息。

## Dify 工具列表

插件提供 6 个工具供 Agent 调用：

| 工具 | 说明 |
|---|---|
| `memory_search` | 语义搜索记忆 |
| `memory_add` | 存储新记忆 |
| `memory_list` | 列出所有记忆 |
| `memory_delete` | 按 ID 删除记忆 |
| `memory_context` | 获取格式化记忆上下文（注入 Agent 提示词） |
| `memory_stats` | 查看记忆统计信息 |

## 开发

```bash
# 安装开发依赖
pip install -r requirements-dev.txt

# 运行测试
pytest tests/

# 代码检查
ruff check .

# 类型检查
mypy provider/
```

## 项目结构

```
long-term-memory-plugin/
├── main.py                    # Dify 插件入口 + 工具定义
├── manifest.yaml              # Dify 插件清单
├── provider/
│   └── memory_plugin.py       # 核心 MemoryPlugin 类
├── models/
│   └── memory.py              # 数据模型 (Memory, Entity, Relation, Config)
├── storage/
│   └── backends.py            # SQLite / PostgreSQL / Redis 存储后端
├── utils/
│   ├── helpers.py             # 向量运算、时间衰减、LLM/Embedding API 调用
│   ├── knowledge_graph.py     # 知识图谱抽取
│   └── compressor.py          # 摘要压缩
├── tests/
│   └── test_memory_plugin.py  # 单元测试
├── examples/
│   ├── basic_usage.py         # 独立使用示例
│   └── dify_integration.py    # Dify 集成示例
└── docs/
    └── ARCHITECTURE.md        # 架构文档
```

## 开源协议

MIT

## 贡献

欢迎提交 PR！请先开 Issue 讨论你想要修改的内容。
