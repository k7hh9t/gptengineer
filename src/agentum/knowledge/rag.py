"""Knowledge management: ingestion, chunking, indexing, RAG with citations.

Documents are chunked, embedded into any MemoryStore (vector search comes
from the memory layer), and retrieved at question time. Answers cite their
source chunks. Re-ingesting a changed document replaces its chunks
(incremental indexing + versioned knowledge).
"""
from __future__ import annotations

import hashlib
import pathlib
import re
from dataclasses import dataclass, field
from typing import Any

from ..core.types import Message, new_id
from ..memory.base import MemoryItem, MemoryKind, MemoryStore
from ..memory.vector import VectorMemory
from ..models.base import ModelProvider, ModelRequest


@dataclass
class Document:
    text: str
    source: str = ""           # path/URL/title used in citations
    metadata: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: new_id("doc"))

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()[:16]


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:
    """Split on paragraph/sentence boundaries close to chunk_size chars."""
    if len(text) <= chunk_size:
        return [text] if text.strip() else []
    sentences = re.split(r"(?<=[.!?\n])\s+", text)
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if current and len(current) + len(sentence) + 1 > chunk_size:
            chunks.append(current.strip())
            current = current[-overlap:] if overlap else ""
        current = (current + " " + sentence).strip()
    if current.strip():
        chunks.append(current.strip())
    return chunks


class KnowledgeBase:
    def __init__(self, store: MemoryStore | None = None,
                 chunk_size: int = 800, overlap: int = 100):
        self.store = store or VectorMemory()
        self.chunk_size = chunk_size
        self.overlap = overlap
        self._doc_versions: dict[str, str] = {}   # source -> content hash

    # -- ingestion ---------------------------------------------------------
    def ingest(self, document: Document) -> int:
        """Index a document; re-ingestion of a changed source replaces its
        chunks, unchanged sources are skipped. Returns chunks indexed."""
        if document.source:
            previous = self._doc_versions.get(document.source)
            if previous == document.content_hash:
                return 0
            if previous is not None:
                self.forget_source(document.source)
            self._doc_versions[document.source] = document.content_hash
        chunks = chunk_text(document.text, self.chunk_size, self.overlap)
        for i, chunk in enumerate(chunks):
            self.store.add(MemoryItem(
                text=chunk, kind=MemoryKind.SEMANTIC,
                metadata={"source": document.source or document.id,
                          "chunk": i, "doc_hash": document.content_hash,
                          **document.metadata}))
        return len(chunks)

    def ingest_file(self, path: str, **metadata: Any) -> int:
        p = pathlib.Path(path)
        return self.ingest(Document(text=p.read_text(encoding="utf-8"),
                                    source=str(p), metadata=metadata))

    def ingest_directory(self, root: str, pattern: str = "**/*.md") -> int:
        return sum(self.ingest_file(str(p))
                   for p in pathlib.Path(root).glob(pattern) if p.is_file())

    def forget_source(self, source: str) -> int:
        stale = [item for item in self.store.all()
                 if item.metadata.get("source") == source]
        for item in stale:
            self.store.delete(item.id)
        self._doc_versions.pop(source, None)
        return len(stale)

    # -- retrieval ----------------------------------------------------------
    def retrieve(self, query: str, limit: int = 4,
                 metadata_filter: dict[str, Any] | None = None) -> list[MemoryItem]:
        hits = self.store.search(query, limit=limit,
                                 metadata_filter=metadata_filter)
        return [h.item for h in hits]


@dataclass
class RagAnswer:
    text: str
    citations: list[str]
    chunks: list[MemoryItem]


class RagPipeline:
    """Retrieval-augmented generation with numbered citations."""

    def __init__(self, model: ModelProvider, kb: KnowledgeBase,
                 top_k: int = 4):
        self.model = model
        self.kb = kb
        self.top_k = top_k

    def ask(self, question: str) -> RagAnswer:
        chunks = self.kb.retrieve(question, limit=self.top_k)
        if not chunks:
            return RagAnswer(text="I don't have relevant knowledge for that.",
                             citations=[], chunks=[])
        sources = []
        context_parts = []
        for i, chunk in enumerate(chunks, start=1):
            source = str(chunk.metadata.get("source", "unknown"))
            sources.append(f"[{i}] {source}")
            context_parts.append(f"[{i}] {chunk.text}")
        prompt = ("Answer using ONLY the numbered context below. Cite the "
                  "context you used inline like [1]. If the context is "
                  "insufficient, say so.\n\nContext:\n"
                  + "\n\n".join(context_parts)
                  + f"\n\nQuestion: {question}")
        response = self.model.complete(ModelRequest(
            messages=[Message.user(prompt)], temperature=0.2))
        return RagAnswer(text=response.text, citations=sources, chunks=chunks)
