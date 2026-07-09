"""
Utility functions: vector operations, time decay, LLM calls.
"""
from __future__ import annotations

import math
import time
from typing import Any, Optional

import httpx
import numpy as np


# ---------------------------------------------------------------------------
# Vector operations
# ---------------------------------------------------------------------------

def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    if not a or not b:
        return 0.0
    a_arr = np.array(a, dtype=np.float32)
    b_arr = np.array(b, dtype=np.float32)
    norm_a = np.linalg.norm(a_arr)
    norm_b = np.linalg.norm(b_arr)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a_arr, b_arr) / (norm_a * norm_b))


def batch_cosine_similarity(query: list[float], vectors: list[list[float]]) -> list[float]:
    """Compute cosine similarity between query and a batch of vectors."""
    if not query or not vectors:
        return [0.0] * len(vectors)
    q = np.array(query, dtype=np.float32)
    q_norm = np.linalg.norm(q)
    if q_norm == 0:
        return [0.0] * len(vectors)
    mat = np.array(vectors, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1)
    # Avoid division by zero
    safe_norms = np.where(norms == 0, 1e-10, norms)
    sims = mat @ q / (safe_norms * q_norm)
    return sims.tolist()


# ---------------------------------------------------------------------------
# Time decay
# ---------------------------------------------------------------------------

def compute_time_decay(
    created_at: float,
    half_life_days: float,
    now: Optional[float] = None,
) -> float:
    """
    Compute time decay factor (0 to 1).

    Uses exponential decay: factor = 0.5 ^ (days_elapsed / half_life)
    """
    now = now or time.time()
    days_elapsed = (now - created_at) / 86400.0
    if days_elapsed <= 0:
        return 1.0
    return 0.5 ** (days_elapsed / half_life_days)


def compute_importance(
    base_score: float,
    created_at: float,
    recall_count: int,
    half_life_days: float,
    now: Optional[float] = None,
) -> float:
    """
    Compute the current importance score of a memory.

    Combines:
    - Base score (initial importance)
    - Time decay (exponential)
    - Recall boost (each recall adds 10% to the score, capped at 2x)
    """
    decay = compute_time_decay(created_at, half_life_days, now)
    recall_boost = min(1.0 + 0.1 * recall_count, 2.0)
    return base_score * decay * recall_boost


# ---------------------------------------------------------------------------
# Embedding API
# ---------------------------------------------------------------------------

def get_embedding(
    text: str,
    provider: str,
    model: str,
    api_key: str,
    api_url: str = "",
) -> list[float]:
    """Get embedding vector for a text string."""
    if provider.lower() == "openai":
        url = api_url or "https://api.openai.com/v1/embeddings"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {"model": model, "input": text}
        with httpx.Client(timeout=30) as client:
            resp = client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        return data["data"][0]["embedding"]
    else:
        raise ValueError(f"Unsupported embedding provider: {provider}")


# ---------------------------------------------------------------------------
# LLM API (for knowledge graph extraction and summary compression)
# ---------------------------------------------------------------------------

def call_llm(
    messages: list[dict[str, str]],
    model: str,
    api_key: str,
    api_url: str = "",
    temperature: float = 0.3,
) -> str:
    """Call an LLM with chat messages and return the text response."""
    url = api_url or "https://api.openai.com/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    with httpx.Client(timeout=60) as client:
        resp = client.post(url, json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()
    return data["choices"][0]["message"]["content"]


# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------

def truncate_text(text: str, max_chars: int = 500) -> str:
    """Truncate text to max_chars, adding ellipsis if truncated."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars - 3] + "..."


def safe_json_parse(text: str, default: Any = None) -> Any:
    """Try to parse JSON, return default on failure."""
    import json

    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return default
