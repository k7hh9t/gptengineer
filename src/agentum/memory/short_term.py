"""Short-term memory: conversation history, working memory, scratchpad.

ConversationMemory keeps the active message window and compresses overflow
through a summarizer callback (wired to a model in practice), so the agent
retains long-session context without unbounded prompts.
"""
from __future__ import annotations

from typing import Any, Callable

from ..core.types import Message, Role

Summarizer = Callable[[list[Message]], str]


def _default_summarizer(messages: list[Message]) -> str:
    lines = [f"{m.role.value}: {m.content[:200]}" for m in messages if m.content]
    return "Earlier conversation (compressed):\n" + "\n".join(lines[-30:])


class ConversationMemory:
    """A bounded message history with automatic compression.

    ``max_messages`` bounds the active window; when exceeded, the oldest
    messages are folded into a running summary that is emitted as a system
    message at the head of ``context()``.
    """

    def __init__(self, max_messages: int = 60, keep_recent: int = 20,
                 summarizer: Summarizer | None = None):
        self.messages: list[Message] = []
        self.summary: str = ""
        self.max_messages = max_messages
        self.keep_recent = keep_recent
        self.summarizer = summarizer or _default_summarizer

    def add(self, message: Message) -> None:
        self.messages.append(message)
        if len(self.messages) > self.max_messages:
            self.compress()

    def extend(self, messages: list[Message]) -> None:
        for m in messages:
            self.add(m)

    def compress(self) -> None:
        """Fold everything but the most recent messages into the summary."""
        if len(self.messages) <= self.keep_recent:
            return
        old, self.messages = (self.messages[:-self.keep_recent],
                              self.messages[-self.keep_recent:])
        new_summary = self.summarizer(old)
        self.summary = (self.summary + "\n" + new_summary).strip()

    def context(self) -> list[Message]:
        """Messages to include in the next model call."""
        out: list[Message] = []
        if self.summary:
            out.append(Message.system(self.summary))
        out.extend(self.messages)
        return out

    def last_assistant_text(self) -> str:
        for m in reversed(self.messages):
            if m.role is Role.ASSISTANT and m.content:
                return m.content
        return ""

    def clear(self) -> None:
        self.messages.clear()
        self.summary = ""


class Scratchpad:
    """Free-form working memory for intermediate notes and computed values."""

    def __init__(self) -> None:
        self._notes: list[str] = []
        self._vars: dict[str, Any] = {}

    def note(self, text: str) -> None:
        self._notes.append(text)

    def set(self, key: str, value: Any) -> None:
        self._vars[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        return self._vars.get(key, default)

    def render(self, max_notes: int = 20) -> str:
        parts = []
        if self._notes:
            parts.append("Notes:\n" + "\n".join(f"- {n}" for n in self._notes[-max_notes:]))
        if self._vars:
            parts.append("Values:\n" + "\n".join(f"- {k} = {v}" for k, v in self._vars.items()))
        return "\n".join(parts)

    def clear(self) -> None:
        self._notes.clear()
        self._vars.clear()
