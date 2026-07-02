"""Vector memory: embeddings, similarity/hybrid search, SQLite persistence.

The default ``HashingEmbedder`` is deterministic and dependency-free (bag of
hashed character n-grams), which makes semantic-ish retrieval work out of the
box and in CI. Swap in a real embedding model via the ``Embedder`` protocol
for production quality.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import threading
from typing import Any, Protocol

from .base import MemoryHit, MemoryItem, MemoryKind, MemoryStore


class Embedder(Protocol):
    dim: int

    def embed(self, text: str) -> list[float]: ...


class HashingEmbedder:
    """Deterministic local embedder using hashed word/char n-grams."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        grams = tokens + [" ".join(p) for p in zip(tokens, tokens[1:])]
        for gram in grams:
            h = int.from_bytes(hashlib.md5(gram.encode()).digest()[:8], "big")
            vec[h % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))  # inputs are pre-normalized


def _keyword_score(query: str, text: str) -> float:
    q = set(re.findall(r"[a-z0-9]+", query.lower()))
    t = set(re.findall(r"[a-z0-9]+", text.lower()))
    if not q or not t:
        return 0.0
    return len(q & t) / len(q)


def _matches(item: MemoryItem, kind: MemoryKind | None,
             metadata_filter: dict[str, Any] | None) -> bool:
    if kind is not None and item.kind is not kind:
        return False
    for key, value in (metadata_filter or {}).items():
        if item.metadata.get(key) != value:
            return False
    return True


class VectorMemory(MemoryStore):
    """In-memory vector store with hybrid (vector + keyword) scoring."""

    def __init__(self, embedder: Embedder | None = None, hybrid_alpha: float = 0.7):
        self.embedder = embedder or HashingEmbedder()
        self.hybrid_alpha = hybrid_alpha  # weight of vector score vs keyword
        self._items: dict[str, MemoryItem] = {}
        self._vectors: dict[str, list[float]] = {}
        self._lock = threading.RLock()

    def add(self, item: MemoryItem) -> str:
        with self._lock:
            self._items[item.id] = item
            self._vectors[item.id] = self.embedder.embed(item.text)
        return item.id

    def search(self, query: str, limit: int = 5, *,
               kind: MemoryKind | None = None,
               metadata_filter: dict[str, Any] | None = None) -> list[MemoryHit]:
        qvec = self.embedder.embed(query)
        hits: list[MemoryHit] = []
        with self._lock:
            for item_id, item in self._items.items():
                if not _matches(item, kind, metadata_filter):
                    continue
                vscore = cosine(qvec, self._vectors[item_id])
                kscore = _keyword_score(query, item.text)
                score = self.hybrid_alpha * vscore + (1 - self.hybrid_alpha) * kscore
                hits.append(MemoryHit(item=item, score=score))
        hits.sort(key=lambda h: (h.score, h.item.importance), reverse=True)
        return hits[:limit]

    def get(self, item_id: str) -> MemoryItem | None:
        return self._items.get(item_id)

    def delete(self, item_id: str) -> bool:
        with self._lock:
            self._vectors.pop(item_id, None)
            return self._items.pop(item_id, None) is not None

    def all(self) -> list[MemoryItem]:
        return list(self._items.values())


class SQLiteMemory(VectorMemory):
    """Persistent vector memory backed by SQLite (vectors stored as JSON).

    Suitable for single-node deployments and local development; the
    MemoryStore interface is what a pgvector/Pinecone/Weaviate backend would
    implement for scale-out.
    """

    def __init__(self, path: str = "agentum_memory.db",
                 embedder: Embedder | None = None, hybrid_alpha: float = 0.7):
        super().__init__(embedder=embedder, hybrid_alpha=hybrid_alpha)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS memory ("
            "id TEXT PRIMARY KEY, text TEXT, kind TEXT, metadata TEXT,"
            "importance REAL, created_at REAL, vector TEXT)")
        self._db.commit()
        self._load()

    def _load(self) -> None:
        for row in self._db.execute(
                "SELECT id, text, kind, metadata, importance, created_at, vector "
                "FROM memory"):
            item = MemoryItem(id=row[0], text=row[1], kind=MemoryKind(row[2]),
                              metadata=json.loads(row[3]), importance=row[4],
                              created_at=row[5])
            self._items[item.id] = item
            self._vectors[item.id] = json.loads(row[6])

    def add(self, item: MemoryItem) -> str:
        super().add(item)
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO memory VALUES (?,?,?,?,?,?,?)",
                (item.id, item.text, item.kind.value, json.dumps(item.metadata),
                 item.importance, item.created_at,
                 json.dumps(self._vectors[item.id])))
            self._db.commit()
        return item.id

    def delete(self, item_id: str) -> bool:
        with self._lock:
            self._db.execute("DELETE FROM memory WHERE id=?", (item_id,))
            self._db.commit()
        return super().delete(item_id)
