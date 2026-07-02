"""Data layer: uniform interfaces over key/value, document, and blob storage.

The abstractions here (plus MemoryStore for vectors) are what production
backends implement — Redis for KVStore, Postgres/Mongo for DocumentStore,
S3/GCS for BlobStore. The bundled implementations are in-memory, SQLite,
and local-filesystem so everything works with zero infrastructure.
"""
from __future__ import annotations

import json
import pathlib
import sqlite3
import threading
import time
from abc import ABC, abstractmethod
from typing import Any


class KVStore(ABC):
    """Key/value with optional TTL — cache and small-state workhorse."""

    @abstractmethod
    def set(self, key: str, value: Any, ttl_s: float | None = None) -> None: ...

    @abstractmethod
    def get(self, key: str, default: Any = None) -> Any: ...

    @abstractmethod
    def delete(self, key: str) -> bool: ...

    @abstractmethod
    def keys(self, prefix: str = "") -> list[str]: ...


class MemoryKV(KVStore):
    def __init__(self) -> None:
        self._data: dict[str, tuple[Any, float | None]] = {}
        self._lock = threading.RLock()

    def set(self, key: str, value: Any, ttl_s: float | None = None) -> None:
        expires = time.monotonic() + ttl_s if ttl_s else None
        with self._lock:
            self._data[key] = (value, expires)

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            entry = self._data.get(key)
            if entry is None:
                return default
            value, expires = entry
            if expires is not None and time.monotonic() > expires:
                del self._data[key]
                return default
            return value

    def delete(self, key: str) -> bool:
        with self._lock:
            return self._data.pop(key, None) is not None

    def keys(self, prefix: str = "") -> list[str]:
        with self._lock:
            return [k for k in self._data if k.startswith(prefix)]


class DocumentStore(ABC):
    """JSON documents in named collections with simple equality queries."""

    @abstractmethod
    def put(self, collection: str, doc_id: str, document: dict[str, Any]) -> None: ...

    @abstractmethod
    def get(self, collection: str, doc_id: str) -> dict[str, Any] | None: ...

    @abstractmethod
    def query(self, collection: str, **filters: Any) -> list[dict[str, Any]]: ...

    @abstractmethod
    def delete(self, collection: str, doc_id: str) -> bool: ...


class SQLiteDocumentStore(DocumentStore):
    def __init__(self, path: str = ":memory:"):
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS documents ("
            "collection TEXT, id TEXT, body TEXT,"
            "PRIMARY KEY (collection, id))")
        self._db.commit()
        self._lock = threading.RLock()

    def put(self, collection: str, doc_id: str, document: dict[str, Any]) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO documents VALUES (?,?,?)",
                (collection, doc_id, json.dumps(document, default=str)))
            self._db.commit()

    def get(self, collection: str, doc_id: str) -> dict[str, Any] | None:
        row = self._db.execute(
            "SELECT body FROM documents WHERE collection=? AND id=?",
            (collection, doc_id)).fetchone()
        return json.loads(row[0]) if row else None

    def query(self, collection: str, **filters: Any) -> list[dict[str, Any]]:
        rows = self._db.execute(
            "SELECT body FROM documents WHERE collection=?", (collection,))
        out = []
        for (body,) in rows:
            doc = json.loads(body)
            if all(doc.get(k) == v for k, v in filters.items()):
                out.append(doc)
        return out

    def delete(self, collection: str, doc_id: str) -> bool:
        with self._lock:
            cursor = self._db.execute(
                "DELETE FROM documents WHERE collection=? AND id=?",
                (collection, doc_id))
            self._db.commit()
            return cursor.rowcount > 0


class BlobStore(ABC):
    """Object storage for artifacts (files, images, exports)."""

    @abstractmethod
    def put(self, key: str, data: bytes) -> None: ...

    @abstractmethod
    def get(self, key: str) -> bytes | None: ...

    @abstractmethod
    def delete(self, key: str) -> bool: ...

    @abstractmethod
    def list(self, prefix: str = "") -> list[str]: ...


class LocalBlobStore(BlobStore):
    def __init__(self, root: str = ".agentum_blobs"):
        self.root = pathlib.Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> pathlib.Path:
        safe = key.replace("..", "_")
        path = (self.root / safe).resolve()
        if not str(path).startswith(str(self.root.resolve())):
            raise ValueError(f"invalid blob key: {key}")
        return path

    def put(self, key: str, data: bytes) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def get(self, key: str) -> bytes | None:
        path = self._path(key)
        return path.read_bytes() if path.exists() else None

    def delete(self, key: str) -> bool:
        path = self._path(key)
        if path.exists():
            path.unlink()
            return True
        return False

    def list(self, prefix: str = "") -> list[str]:
        return sorted(str(p.relative_to(self.root))
                      for p in self.root.rglob("*")
                      if p.is_file() and str(p.relative_to(self.root))
                      .startswith(prefix))
