"""Memory primitives shared by short-term and long-term stores."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from ..core.types import new_id, now


class MemoryKind(str, Enum):
    SEMANTIC = "semantic"      # facts and knowledge
    EPISODIC = "episodic"      # things that happened (actions, outcomes)
    PREFERENCE = "preference"  # user preferences
    PROCEDURE = "procedure"    # learned behaviors / strategies
    GOAL = "goal"              # goals and their status
    PROJECT = "project"        # project-scoped context


@dataclass
class MemoryItem:
    text: str
    kind: MemoryKind = MemoryKind.SEMANTIC
    metadata: dict[str, Any] = field(default_factory=dict)
    importance: float = 0.5
    id: str = field(default_factory=lambda: new_id("mem"))
    created_at: float = field(default_factory=now)


@dataclass
class MemoryHit:
    item: MemoryItem
    score: float


class MemoryStore(ABC):
    """Interface all long-term memory backends implement."""

    @abstractmethod
    def add(self, item: MemoryItem) -> str:
        """Store an item; returns its id."""

    @abstractmethod
    def search(self, query: str, limit: int = 5, *,
               kind: MemoryKind | None = None,
               metadata_filter: dict[str, Any] | None = None) -> list[MemoryHit]:
        """Return the most relevant items for a query."""

    @abstractmethod
    def get(self, item_id: str) -> MemoryItem | None: ...

    @abstractmethod
    def delete(self, item_id: str) -> bool: ...

    @abstractmethod
    def all(self) -> list[MemoryItem]: ...

    def remember(self, text: str, kind: MemoryKind = MemoryKind.SEMANTIC,
                 **metadata: Any) -> str:
        return self.add(MemoryItem(text=text, kind=kind, metadata=metadata))
