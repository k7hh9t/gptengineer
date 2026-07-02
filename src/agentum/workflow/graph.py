"""Graph workflow engine: DAGs and cyclic graphs with conditional routing.

Nodes are callables ``(state) -> dict`` whose returned dict is merged into
the state (incremental updates). Edges are static, conditional (a router
function picks the next node), or parallel fan-outs. Compiled workflows
support checkpointing, interrupts for human review, resume, nested
subgraphs (a compiled workflow is itself a node), and cycle budgets.
"""
from __future__ import annotations

import concurrent.futures
import copy
from dataclasses import dataclass, field
from typing import Any, Callable

from ..comms.bus import EventBus
from ..core.errors import WorkflowError
from ..core.types import new_id
from ..observability.tracing import Tracer
from .state import Checkpointer, State

START = "__start__"
END = "__end__"

NodeFn = Callable[[State], dict[str, Any] | None]
Router = Callable[[State], str]


@dataclass
class Interrupt(Exception):
    """Raised by a node (or configured on one) to pause for human input.

    The runner checkpoints and returns a paused WorkflowResult; ``resume``
    continues from the checkpoint, optionally with human-edited state.
    """

    reason: str = "human review required"
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class WorkflowResult:
    state: State
    status: str                      # "completed" | "paused" | "failed"
    workflow_id: str
    steps: int
    node: str = ""                   # node we stopped at
    interrupt: Interrupt | None = None
    error: str | None = None


class Graph:
    """Builder for a workflow graph."""

    def __init__(self, name: str = "workflow"):
        self.name = name
        self._nodes: dict[str, NodeFn] = {}
        self._edges: dict[str, str] = {}
        self._routers: dict[str, Router] = {}
        self._fanouts: dict[str, list[str]] = {}
        self._joins: dict[frozenset[str], str] = {}
        self._interrupt_before: set[str] = set()
        self._entry: str | None = None

    def add_node(self, name: str, fn: NodeFn, *,
                 interrupt_before: bool = False) -> "Graph":
        if name in (START, END):
            raise WorkflowError(f"'{name}' is reserved")
        self._nodes[name] = fn
        if interrupt_before:
            self._interrupt_before.add(name)
        return self

    def add_subgraph(self, name: str, workflow: "CompiledWorkflow",
                     **kwargs: Any) -> "Graph":
        """Mount a compiled workflow as a single node."""
        def run_subgraph(state: State) -> dict[str, Any]:
            result = workflow.invoke(copy.deepcopy(state))
            if result.status != "completed":
                raise WorkflowError(
                    f"subgraph '{workflow.graph.name}' ended {result.status}: "
                    f"{result.error or result.interrupt}")
            return result.state
        return self.add_node(name, run_subgraph, **kwargs)

    def set_entry(self, name: str) -> "Graph":
        self._entry = name
        return self

    def add_edge(self, source: str, target: str) -> "Graph":
        if source == START:
            return self.set_entry(target)
        self._edges[source] = target
        return self

    def add_conditional_edge(self, source: str, router: Router) -> "Graph":
        """Router returns the next node name (or END) based on state."""
        self._routers[source] = router
        return self

    def add_parallel(self, source: str, branches: list[str], join: str) -> "Graph":
        """Fan out to several nodes concurrently, then continue at ``join``."""
        self._fanouts[source] = branches
        self._joins[frozenset(branches)] = join
        return self

    def compile(self, *, checkpointer: Checkpointer | None = None,
                max_steps: int = 100, bus: EventBus | None = None,
                tracer: Tracer | None = None) -> "CompiledWorkflow":
        if self._entry is None:
            raise WorkflowError("graph has no entry point (add_edge(START, ...))")
        unknown = [t for t in [self._entry, *self._edges.values()]
                   if t != END and t not in self._nodes]
        for branches in self._fanouts.values():
            unknown += [b for b in branches if b not in self._nodes]
        if unknown:
            raise WorkflowError(f"edges reference unknown nodes: {sorted(set(unknown))}")
        return CompiledWorkflow(self, checkpointer or Checkpointer(),
                                max_steps=max_steps, bus=bus, tracer=tracer)


class CompiledWorkflow:
    def __init__(self, graph: Graph, checkpointer: Checkpointer, *,
                 max_steps: int = 100, bus: EventBus | None = None,
                 tracer: Tracer | None = None):
        self.graph = graph
        self.checkpointer = checkpointer
        self.max_steps = max_steps
        self.bus = bus
        self.tracer = tracer or Tracer(bus=bus)

    # ------------------------------------------------------------------
    def invoke(self, state: State | None = None, *,
               workflow_id: str | None = None) -> WorkflowResult:
        wid = workflow_id or new_id("wf")
        state = copy.deepcopy(state or {})
        self.checkpointer.save(wid, START, state, step=0)
        return self._run(wid, state, self.graph._entry, step=0)

    def resume(self, workflow_id: str, *,
               state_updates: dict[str, Any] | None = None,
               approve: bool = True) -> WorkflowResult:
        """Continue a paused/interrupted workflow from its latest checkpoint.

        ``state_updates`` lets a human edit state before continuing;
        ``approve=False`` skips the pending node instead of running it.
        """
        ckpt = self.checkpointer.latest(workflow_id)
        if ckpt is None:
            raise WorkflowError(f"no checkpoint for workflow {workflow_id}")
        state = copy.deepcopy(ckpt.state)
        state.update(state_updates or {})
        pending = state.pop("__pending_node__", None)
        if pending is None:
            raise WorkflowError(f"workflow {workflow_id} is not paused")
        if not approve:
            next_node = self._next_after(pending, state)
            return self._run(workflow_id, state, next_node, ckpt.step,
                             skip_interrupt_check=False)
        return self._run(workflow_id, state, pending, ckpt.step,
                         skip_interrupt_check=True)

    # ------------------------------------------------------------------
    def _run(self, wid: str, state: State, node: str | None, step: int,
             skip_interrupt_check: bool = False) -> WorkflowResult:
        current = node
        first = True
        while current and current != END:
            if step >= self.max_steps:
                return WorkflowResult(state=state, status="failed",
                                      workflow_id=wid, steps=step, node=current,
                                      error=f"max_steps ({self.max_steps}) exceeded")
            check_interrupt = not (first and skip_interrupt_check)
            if check_interrupt and current in self.graph._interrupt_before:
                return self._pause(wid, state, current, step,
                                   Interrupt(reason=f"approval required before "
                                                    f"'{current}'"))
            first = False
            try:
                state = self._exec_node(wid, current, state)
            except Interrupt as intr:
                return self._pause(wid, state, current, step, intr)
            except Exception as exc:
                self.checkpointer.save(wid, current, state, step + 1)
                return WorkflowResult(state=state, status="failed",
                                      workflow_id=wid, steps=step + 1,
                                      node=current, error=str(exc))
            step += 1
            self.checkpointer.save(wid, current, state, step)
            current = self._next_after(current, state)
        return WorkflowResult(state=state, status="completed",
                              workflow_id=wid, steps=step, node=END)

    def _exec_node(self, wid: str, name: str, state: State) -> State:
        if self.bus:
            self.bus.publish("workflow.node.started",
                             {"workflow_id": wid, "node": name})
        with self.tracer.span(f"node:{name}", kind="node", trace_id=wid):
            if name in self.graph._fanouts:
                state = self._exec_fanout(name, state)
            else:
                updates = self.graph._nodes[name](state)
                if updates:
                    state = {**state, **updates}
        if self.bus:
            self.bus.publish("workflow.node.finished",
                             {"workflow_id": wid, "node": name})
        return state

    def _exec_fanout(self, source: str, state: State) -> State:
        # Run the source node itself first (if it has a body), then branches.
        updates = self.graph._nodes[source](state)
        if updates:
            state = {**state, **updates}
        branches = self.graph._fanouts[source]
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(branches)) as pool:
            futures = {b: pool.submit(self.graph._nodes[b], copy.deepcopy(state))
                       for b in branches}
            for branch, future in futures.items():
                result = future.result()
                if result:
                    state = {**state, **result}
        return state

    def _next_after(self, current: str, state: State) -> str:
        if current in self.graph._fanouts:
            return self.graph._joins[frozenset(self.graph._fanouts[current])]
        if current in self.graph._routers:
            target = self.graph._routers[current](state)
            if target != END and target not in self.graph._nodes:
                raise WorkflowError(f"router at '{current}' returned unknown "
                                    f"node '{target}'")
            return target
        return self.graph._edges.get(current, END)

    def _pause(self, wid: str, state: State, node: str, step: int,
               interrupt: Interrupt) -> WorkflowResult:
        paused_state = {**state, "__pending_node__": node}
        self.checkpointer.save(wid, node, paused_state, step)
        if self.bus:
            self.bus.publish("workflow.paused",
                             {"workflow_id": wid, "node": node,
                              "reason": interrupt.reason})
        return WorkflowResult(state=state, status="paused", workflow_id=wid,
                              steps=step, node=node, interrupt=interrupt)
