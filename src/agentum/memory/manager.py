"""MemoryManager: the agent-facing facade over all memory tiers.

Combines conversation history (short-term), a scratchpad (working memory),
and a long-term store (semantic/episodic/preferences), and implements
automatic recall: given the current goal/topic, pull the most relevant
long-term memories into the prompt context.
"""
from __future__ import annotations

from typing import Any

from ..core.types import Message
from .base import MemoryKind, MemoryStore
from .short_term import ConversationMemory, Scratchpad
from .vector import VectorMemory


class MemoryManager:
    def __init__(self, long_term: MemoryStore | None = None,
                 conversation: ConversationMemory | None = None):
        self.conversation = conversation or ConversationMemory()
        self.scratchpad = Scratchpad()
        self.long_term = long_term or VectorMemory()

    # -- long-term convenience -------------------------------------------
    def remember_fact(self, text: str, **metadata: Any) -> str:
        return self.long_term.remember(text, MemoryKind.SEMANTIC, **metadata)

    def remember_episode(self, text: str, **metadata: Any) -> str:
        return self.long_term.remember(text, MemoryKind.EPISODIC, **metadata)

    def remember_preference(self, text: str, **metadata: Any) -> str:
        return self.long_term.remember(text, MemoryKind.PREFERENCE, **metadata)

    def remember_procedure(self, text: str, **metadata: Any) -> str:
        return self.long_term.remember(text, MemoryKind.PROCEDURE, **metadata)

    # -- automatic recall --------------------------------------------------
    def recall(self, query: str, limit: int = 5,
               kind: MemoryKind | None = None) -> list[str]:
        hits = self.long_term.search(query, limit=limit, kind=kind)
        return [h.item.text for h in hits if h.score > 0.05]

    def context_for(self, query: str, recall_limit: int = 5) -> list[Message]:
        """Build the model context: recalled memories + scratchpad + history."""
        out: list[Message] = []
        recalled = self.recall(query, limit=recall_limit)
        if recalled:
            out.append(Message.system(
                "Relevant memories:\n" + "\n".join(f"- {r}" for r in recalled)))
        pad = self.scratchpad.render()
        if pad:
            out.append(Message.system("Working memory:\n" + pad))
        out.extend(self.conversation.context())
        return out
