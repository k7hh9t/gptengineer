"""Workflow state: versioned, checkpointable, diffable key/value state.

State flows through graph nodes as a dict. The Checkpointer snapshots it
(immutably, via deep copy) at every step so workflows can be paused,
resumed after interruption, rolled back, and compared across steps.
"""
from __future__ import annotations

import copy
import json
import pickle
import sqlite3
import threading
from dataclasses import dataclass, field
from typing import Any

from ..core.types import new_id, now

State = dict[str, Any]


@dataclass
class Checkpoint:
    workflow_id: str
    node: str                    # node that just executed (or "" at start)
    state: State
    step: int = 0
    id: str = field(default_factory=lambda: new_id("ckpt"))
    created_at: float = field(default_factory=now)


class Checkpointer:
    """In-memory checkpoint store. Subclass for durable backends."""

    def __init__(self) -> None:
        self._by_workflow: dict[str, list[Checkpoint]] = {}
        self._lock = threading.RLock()

    def save(self, workflow_id: str, node: str, state: State, step: int) -> Checkpoint:
        ckpt = Checkpoint(workflow_id=workflow_id, node=node,
                          state=copy.deepcopy(state), step=step)
        with self._lock:
            self._by_workflow.setdefault(workflow_id, []).append(ckpt)
        return ckpt

    def history(self, workflow_id: str) -> list[Checkpoint]:
        with self._lock:
            return list(self._by_workflow.get(workflow_id, []))

    def latest(self, workflow_id: str) -> Checkpoint | None:
        history = self.history(workflow_id)
        return history[-1] if history else None

    def get(self, checkpoint_id: str) -> Checkpoint | None:
        with self._lock:
            for ckpts in self._by_workflow.values():
                for c in ckpts:
                    if c.id == checkpoint_id:
                        return c
        return None

    def rollback(self, workflow_id: str, checkpoint_id: str) -> Checkpoint:
        """Discard checkpoints after the given one and return it."""
        with self._lock:
            ckpts = self._by_workflow.get(workflow_id, [])
            for i, c in enumerate(ckpts):
                if c.id == checkpoint_id:
                    self._by_workflow[workflow_id] = ckpts[: i + 1]
                    return c
        raise KeyError(f"no checkpoint {checkpoint_id} for workflow {workflow_id}")

    @staticmethod
    def diff(a: Checkpoint, b: Checkpoint) -> dict[str, tuple[Any, Any]]:
        """Compare two checkpoints: key -> (value_in_a, value_in_b)."""
        changes: dict[str, tuple[Any, Any]] = {}
        for key in set(a.state) | set(b.state):
            va, vb = a.state.get(key), b.state.get(key)
            if va != vb:
                changes[key] = (va, vb)
        return changes


class SQLiteCheckpointer(Checkpointer):
    """Durable checkpoints for resume-after-crash and long-running workflows."""

    def __init__(self, path: str = "agentum_checkpoints.db"):
        super().__init__()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS checkpoints ("
            "id TEXT PRIMARY KEY, workflow_id TEXT, node TEXT, step INTEGER,"
            "created_at REAL, state BLOB)")
        self._db.commit()
        self._load()

    def _load(self) -> None:
        rows = self._db.execute(
            "SELECT id, workflow_id, node, step, created_at, state "
            "FROM checkpoints ORDER BY step")
        for row in rows:
            ckpt = Checkpoint(id=row[0], workflow_id=row[1], node=row[2],
                              step=row[3], created_at=row[4],
                              state=pickle.loads(row[5]))
            self._by_workflow.setdefault(ckpt.workflow_id, []).append(ckpt)

    def save(self, workflow_id: str, node: str, state: State, step: int) -> Checkpoint:
        ckpt = super().save(workflow_id, node, state, step)
        with self._lock:
            self._db.execute(
                "INSERT INTO checkpoints VALUES (?,?,?,?,?,?)",
                (ckpt.id, ckpt.workflow_id, ckpt.node, ckpt.step,
                 ckpt.created_at, pickle.dumps(ckpt.state)))
            self._db.commit()
        return ckpt


def render_state(state: State, max_len: int = 2000) -> str:
    """Human-readable state summary for logs and the dashboard."""
    try:
        text = json.dumps(state, default=str, indent=2)
    except Exception:
        text = repr(state)
    return text[:max_len]
