"""Human-in-the-loop: approval checkpoints, review queue, undo, escalation.

The ``ApprovalQueue`` is the single funnel for anything requiring a human
decision: dangerous tool calls (via ``as_tool_hook``), paused workflow
nodes, and explicit agent escalations. Decisions are auditable events on
the bus, and every approved action can register an ``undo`` callback.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

from ..comms.bus import EventBus
from ..core.types import new_id, now


class Decision(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    ESCALATED = "escalated"


@dataclass
class ApprovalRequest:
    action: str                          # human-readable description
    payload: dict[str, Any] = field(default_factory=dict)
    requested_by: str = ""               # agent name
    risk: str = "medium"                 # low | medium | high
    decision: Decision = Decision.PENDING
    decided_by: str = ""
    note: str = ""                       # reviewer comment / edit instructions
    id: str = field(default_factory=lambda: new_id("appr"))
    created_at: float = field(default_factory=now)
    decided_at: float | None = None


@dataclass
class UndoEntry:
    description: str
    undo: Callable[[], None]
    id: str = field(default_factory=lambda: new_id("undo"))


class ApprovalQueue:
    def __init__(self, bus: EventBus | None = None, *,
                 auto_approve_risk: str | None = None,
                 wait_timeout_s: float | None = None):
        """
        ``auto_approve_risk``: approve requests at/below this risk level
        automatically ("low" or "medium") — policy-driven oversight.
        ``wait_timeout_s``: how long blocking waiters hold for a decision.
        """
        self._requests: dict[str, ApprovalRequest] = {}
        self._events: dict[str, threading.Event] = {}
        self._lock = threading.RLock()
        self.bus = bus or EventBus()
        self.auto_approve_risk = auto_approve_risk
        self.wait_timeout_s = wait_timeout_s
        self.undo_stack: list[UndoEntry] = []

    # -- submission ------------------------------------------------------
    def submit(self, action: str, payload: dict[str, Any] | None = None, *,
               requested_by: str = "", risk: str = "medium") -> ApprovalRequest:
        request = ApprovalRequest(action=action, payload=payload or {},
                                  requested_by=requested_by, risk=risk)
        with self._lock:
            self._requests[request.id] = request
            self._events[request.id] = threading.Event()
        self.bus.publish("hitl.requested", {
            "id": request.id, "action": action, "risk": risk,
            "requested_by": requested_by})
        if self._auto_approves(risk):
            self.decide(request.id, Decision.APPROVED, decided_by="policy",
                        note=f"auto-approved (risk={risk})")
        return request

    def _auto_approves(self, risk: str) -> bool:
        order = ["low", "medium", "high"]
        return (self.auto_approve_risk is not None
                and risk in order
                and order.index(risk) <= order.index(self.auto_approve_risk))

    # -- review ----------------------------------------------------------
    def pending(self) -> list[ApprovalRequest]:
        with self._lock:
            return [r for r in self._requests.values()
                    if r.decision is Decision.PENDING]

    def get(self, request_id: str) -> ApprovalRequest:
        return self._requests[request_id]

    def decide(self, request_id: str, decision: Decision, *,
               decided_by: str = "human", note: str = "",
               edited_payload: dict[str, Any] | None = None) -> ApprovalRequest:
        with self._lock:
            request = self._requests[request_id]
            request.decision = decision
            request.decided_by = decided_by
            request.note = note
            request.decided_at = now()
            if edited_payload is not None:   # manual editing before approval
                request.payload = edited_payload
            self._events[request_id].set()
        self.bus.publish("hitl.decided", {
            "id": request_id, "decision": decision.value,
            "decided_by": decided_by, "note": note})
        return request

    def approve(self, request_id: str, **kw: Any) -> ApprovalRequest:
        return self.decide(request_id, Decision.APPROVED, **kw)

    def reject(self, request_id: str, **kw: Any) -> ApprovalRequest:
        return self.decide(request_id, Decision.REJECTED, **kw)

    def escalate(self, request_id: str, to: str, note: str = "") -> ApprovalRequest:
        request = self.decide(request_id, Decision.ESCALATED,
                              decided_by=to, note=note)
        self.bus.publish("hitl.escalated", {"id": request_id, "to": to})
        return request

    # -- blocking helper for agents ---------------------------------------
    def wait_for(self, request_id: str,
                 timeout_s: float | None = None) -> Decision:
        event = self._events[request_id]
        event.wait(timeout=timeout_s if timeout_s is not None
                   else self.wait_timeout_s)
        return self._requests[request_id].decision

    def as_tool_hook(self) -> Callable[..., bool]:
        """Adapter for ToolExecutor.approval_hook: block until decided."""
        def hook(tool: Any, arguments: dict[str, Any]) -> bool:
            request = self.submit(f"Run tool '{tool.name}'",
                                  {"tool": tool.name, "arguments": arguments},
                                  risk="high" if tool.dangerous else "medium")
            return self.wait_for(request.id) is Decision.APPROVED
        return hook

    # -- undo --------------------------------------------------------------
    def register_undo(self, description: str, undo: Callable[[], None]) -> None:
        self.undo_stack.append(UndoEntry(description=description, undo=undo))

    def undo_last(self) -> str | None:
        if not self.undo_stack:
            return None
        entry = self.undo_stack.pop()
        entry.undo()
        self.bus.publish("hitl.undone", {"description": entry.description})
        return entry.description


def explain_decision(request: ApprovalRequest) -> str:
    """Render an auditable explanation of a decision for reviewers."""
    status = request.decision.value
    lines = [
        f"Action: {request.action}",
        f"Requested by: {request.requested_by or 'unknown'} "
        f"(risk: {request.risk})",
        f"Decision: {status}" + (f" by {request.decided_by}"
                                 if request.decided_by else ""),
    ]
    if request.note:
        lines.append(f"Note: {request.note}")
    if request.payload:
        lines.append(f"Payload: {request.payload}")
    return "\n".join(lines)
