"""Event bus: publish/subscribe backbone for the whole platform.

Agents, the workflow engine, the tracer, schedulers, and UI surfaces all
communicate through topics on this bus. Topics are dot-separated and
subscriptions support trailing wildcards (``agent.*`` matches
``agent.started`` and ``agent.tool.executed``).

Also provides:
- ``SharedWorkspace``: a key/value blackboard agents collaborate through.
- ``Mailbox``: private point-to-point messaging between agents.
"""
from __future__ import annotations

import fnmatch
import threading
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Callable

from ..core.types import new_id, now

Handler = Callable[["Event"], None]


@dataclass
class Event:
    topic: str
    data: dict[str, Any] = field(default_factory=dict)
    source: str = ""
    id: str = field(default_factory=lambda: new_id("evt"))
    timestamp: float = field(default_factory=now)


class EventBus:
    """Thread-safe topic-based pub/sub with wildcard subscriptions."""

    def __init__(self, history_limit: int = 1000):
        self._subs: dict[str, list[Handler]] = defaultdict(list)
        self._lock = threading.RLock()
        self.history: deque[Event] = deque(maxlen=history_limit)

    def subscribe(self, pattern: str, handler: Handler) -> Callable[[], None]:
        """Subscribe to a topic pattern. Returns an unsubscribe callable."""
        with self._lock:
            self._subs[pattern].append(handler)

        def unsubscribe() -> None:
            with self._lock:
                handlers = self._subs.get(pattern, [])
                if handler in handlers:
                    handlers.remove(handler)

        return unsubscribe

    def publish(self, topic: str, data: dict[str, Any] | None = None,
                source: str = "") -> Event:
        event = Event(topic=topic, data=data or {}, source=source)
        with self._lock:
            self.history.append(event)
            matched: list[Handler] = []
            for pattern, handlers in self._subs.items():
                if fnmatch.fnmatch(topic, pattern):
                    matched.extend(handlers)
        for handler in matched:
            handler(event)
        return event

    def replay(self, pattern: str = "*") -> list[Event]:
        """Return historical events matching a pattern (for debugging/replay)."""
        with self._lock:
            return [e for e in self.history if fnmatch.fnmatch(e.topic, pattern)]


class SharedWorkspace:
    """A blackboard for multi-agent collaboration.

    Writes are broadcast on the bus (topic ``workspace.updated``) so agents
    can react to each other's contributions without direct coupling.
    """

    def __init__(self, bus: EventBus | None = None):
        self._data: dict[str, Any] = {}
        self._lock = threading.RLock()
        self.bus = bus

    def put(self, key: str, value: Any, author: str = "") -> None:
        with self._lock:
            self._data[key] = value
        if self.bus:
            self.bus.publish("workspace.updated", {"key": key, "author": author},
                             source=author)

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._data.get(key, default)

    def keys(self) -> list[str]:
        with self._lock:
            return list(self._data)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._data)


class Mailbox:
    """Private agent-to-agent messaging with per-recipient queues."""

    def __init__(self, bus: EventBus | None = None):
        self._queues: dict[str, deque[dict[str, Any]]] = defaultdict(deque)
        self._lock = threading.RLock()
        self.bus = bus

    def send(self, sender: str, recipient: str, content: Any) -> None:
        envelope = {"from": sender, "to": recipient, "content": content,
                    "sent_at": now()}
        with self._lock:
            self._queues[recipient].append(envelope)
        if self.bus:
            self.bus.publish("mailbox.delivered",
                             {"from": sender, "to": recipient}, source=sender)

    def broadcast(self, sender: str, recipients: list[str], content: Any) -> None:
        for recipient in recipients:
            self.send(sender, recipient, content)

    def receive(self, recipient: str) -> list[dict[str, Any]]:
        """Drain and return all pending messages for a recipient."""
        with self._lock:
            queue = self._queues[recipient]
            messages = list(queue)
            queue.clear()
        return messages
