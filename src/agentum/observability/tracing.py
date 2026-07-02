"""Tracing and metrics: spans, execution timeline, token/cost accounting.

The Tracer records a tree of spans per run (model calls, tool calls, graph
nodes). Everything is queryable in-process for dashboards/replay and is
mirrored onto the event bus (``trace.span.*``) for live streaming to UIs.
"""
from __future__ import annotations

import contextlib
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterator

from ..comms.bus import EventBus
from ..core.types import Usage, new_id, now


@dataclass
class Span:
    name: str
    kind: str = "generic"  # model | tool | node | agent | plan | custom
    trace_id: str = ""
    parent_id: str | None = None
    id: str = field(default_factory=lambda: new_id("span"))
    started_at: float = field(default_factory=now)
    ended_at: float | None = None
    status: str = "running"  # running | ok | error
    error: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict)

    @property
    def duration_ms(self) -> float:
        end = self.ended_at if self.ended_at is not None else now()
        return (end - self.started_at) * 1000


class Tracer:
    def __init__(self, bus: EventBus | None = None):
        self._spans: dict[str, list[Span]] = defaultdict(list)  # trace_id -> spans
        self._stack: threading.local = threading.local()
        self._lock = threading.RLock()
        self.bus = bus

    def _current_parent(self) -> Span | None:
        stack = getattr(self._stack, "spans", None)
        return stack[-1] if stack else None

    @contextlib.contextmanager
    def span(self, name: str, kind: str = "generic", trace_id: str | None = None,
             **attributes: Any) -> Iterator[Span]:
        parent = self._current_parent()
        tid = trace_id or (parent.trace_id if parent else new_id("trace"))
        span = Span(name=name, kind=kind, trace_id=tid,
                    parent_id=parent.id if parent else None,
                    attributes=attributes)
        with self._lock:
            self._spans[tid].append(span)
        stack = getattr(self._stack, "spans", None)
        if stack is None:
            stack = self._stack.spans = []
        stack.append(span)
        if self.bus:
            self.bus.publish("trace.span.started",
                             {"trace_id": tid, "name": name, "kind": kind})
        try:
            yield span
            span.status = "ok"
        except Exception as exc:
            span.status = "error"
            span.error = str(exc)
            raise
        finally:
            span.ended_at = now()
            stack.pop()
            if self.bus:
                self.bus.publish("trace.span.ended", {
                    "trace_id": tid, "name": name, "status": span.status,
                    "duration_ms": span.duration_ms})

    def trace(self, trace_id: str) -> list[Span]:
        with self._lock:
            return list(self._spans.get(trace_id, []))

    def timeline(self, trace_id: str) -> list[dict[str, Any]]:
        """Flat, ordered view of a run for replay/visualization."""
        return [{
            "name": s.name, "kind": s.kind, "status": s.status,
            "started_at": s.started_at, "duration_ms": round(s.duration_ms, 2),
            "parent_id": s.parent_id, "id": s.id, "attributes": s.attributes,
            "error": s.error,
        } for s in sorted(self.trace(trace_id), key=lambda s: s.started_at)]

    def traces(self) -> list[str]:
        with self._lock:
            return list(self._spans)


@dataclass
class _ModelStats:
    calls: int = 0
    usage: Usage = field(default_factory=Usage)
    cost_usd: float = 0.0
    total_latency_ms: float = 0.0
    errors: int = 0


class CostTracker:
    """Aggregates token usage, spend, and latency per model and per run."""

    def __init__(self, budget_usd: float | None = None):
        self._by_model: dict[str, _ModelStats] = defaultdict(_ModelStats)
        self._by_run: dict[str, _ModelStats] = defaultdict(_ModelStats)
        self._lock = threading.RLock()
        self.budget_usd = budget_usd

    def record(self, model: str, usage: Usage, cost_usd: float,
               latency_ms: float = 0.0, run_id: str = "", error: bool = False) -> None:
        with self._lock:
            for stats in (self._by_model[model], self._by_run[run_id or "_global"]):
                stats.calls += 1
                stats.usage = stats.usage + usage
                stats.cost_usd += cost_usd
                stats.total_latency_ms += latency_ms
                if error:
                    stats.errors += 1

    @property
    def total_cost_usd(self) -> float:
        with self._lock:
            return sum(s.cost_usd for s in self._by_model.values())

    @property
    def over_budget(self) -> bool:
        return self.budget_usd is not None and self.total_cost_usd >= self.budget_usd

    def report(self) -> dict[str, Any]:
        with self._lock:
            return {
                "total_cost_usd": round(self.total_cost_usd, 6),
                "budget_usd": self.budget_usd,
                "models": {
                    name: {
                        "calls": s.calls,
                        "input_tokens": s.usage.input_tokens,
                        "output_tokens": s.usage.output_tokens,
                        "cost_usd": round(s.cost_usd, 6),
                        "avg_latency_ms": round(
                            s.total_latency_ms / s.calls, 2) if s.calls else 0,
                        "errors": s.errors,
                    } for name, s in self._by_model.items()
                },
            }
