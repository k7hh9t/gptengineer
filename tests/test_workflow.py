"""Workflow engine tests: routing, cycles, parallel, checkpoints, resume."""
import pytest

from agentum.workflow import (END, START, Checkpointer, Graph, Interrupt)
from agentum.core.errors import WorkflowError


def test_linear_dag():
    graph = (Graph("pipeline")
             .add_node("a", lambda s: {"x": 1})
             .add_node("b", lambda s: {"y": s["x"] + 1})
             .add_edge(START, "a").add_edge("a", "b").add_edge("b", END))
    result = graph.compile().invoke({})
    assert result.status == "completed"
    assert result.state == {"x": 1, "y": 2}


def test_conditional_routing_and_cycle():
    graph = (Graph("counter")
             .add_node("inc", lambda s: {"n": s.get("n", 0) + 1})
             .add_edge(START, "inc")
             .add_conditional_edge("inc",
                                   lambda s: END if s["n"] >= 3 else "inc"))
    result = graph.compile(max_steps=10).invoke({})
    assert result.status == "completed"
    assert result.state["n"] == 3


def test_cycle_budget():
    graph = (Graph("infinite")
             .add_node("spin", lambda s: {})
             .add_edge(START, "spin")
             .add_conditional_edge("spin", lambda s: "spin"))
    result = graph.compile(max_steps=5).invoke({})
    assert result.status == "failed"
    assert "max_steps" in result.error


def test_parallel_fanout_join():
    graph = (Graph("fan")
             .add_node("split", lambda s: {"base": 10})
             .add_node("double", lambda s: {"double": s["base"] * 2})
             .add_node("square", lambda s: {"square": s["base"] ** 2})
             .add_node("join", lambda s: {"sum": s["double"] + s["square"]})
             .add_edge(START, "split")
             .add_parallel("split", ["double", "square"], join="join")
             .add_edge("join", END))
    result = graph.compile().invoke({})
    assert result.state["sum"] == 120


def test_interrupt_and_resume_with_edits():
    checkpointer = Checkpointer()
    graph = (Graph("hitl")
             .add_node("draft", lambda s: {"doc": "draft-v1"})
             .add_node("publish", lambda s: {"published": s["doc"]},
                       interrupt_before=True)
             .add_edge(START, "draft").add_edge("draft", "publish")
             .add_edge("publish", END))
    wf = graph.compile(checkpointer=checkpointer)
    paused = wf.invoke({})
    assert paused.status == "paused" and paused.node == "publish"
    # Human edits state before approving (manual editing / task takeover).
    done = wf.resume(paused.workflow_id, state_updates={"doc": "draft-v2"})
    assert done.status == "completed"
    assert done.state["published"] == "draft-v2"


def test_node_raised_interrupt_and_rejection_skips_node():
    def gate(state):
        if not state.get("approved"):
            raise Interrupt(reason="needs sign-off")
        return {"gated": True}

    graph = (Graph("gate")
             .add_node("gate", gate)
             .add_node("after", lambda s: {"after": True})
             .add_edge(START, "gate").add_edge("gate", "after")
             .add_edge("after", END))
    wf = graph.compile()
    paused = wf.invoke({})
    assert paused.status == "paused"
    done = wf.resume(paused.workflow_id, approve=False)  # skip the gate
    assert done.status == "completed"
    assert done.state.get("after") is True
    assert "gated" not in done.state


def test_checkpoint_history_rollback_and_diff():
    checkpointer = Checkpointer()
    graph = (Graph("wf")
             .add_node("a", lambda s: {"v": 1})
             .add_node("b", lambda s: {"v": 2})
             .add_edge(START, "a").add_edge("a", "b").add_edge("b", END))
    result = graph.compile(checkpointer=checkpointer).invoke({})
    history = checkpointer.history(result.workflow_id)
    assert [c.node for c in history] == [START, "a", "b"]
    diff = Checkpointer.diff(history[1], history[2])
    assert diff == {"v": (1, 2)}
    rolled = checkpointer.rollback(result.workflow_id, history[1].id)
    assert rolled.state["v"] == 1
    assert len(checkpointer.history(result.workflow_id)) == 2


def test_subgraph():
    inner = (Graph("inner")
             .add_node("plus", lambda s: {"n": s.get("n", 0) + 10})
             .add_edge(START, "plus").add_edge("plus", END)).compile()
    outer = (Graph("outer")
             .add_subgraph("nested", inner)
             .add_node("done", lambda s: {"final": s["n"] * 2})
             .add_edge(START, "nested").add_edge("nested", "done")
             .add_edge("done", END))
    result = outer.compile().invoke({"n": 5})
    assert result.state["final"] == 30


def test_compile_validates_edges():
    graph = Graph("bad").add_node("a", lambda s: {}).add_edge(START, "a")
    graph.add_edge("a", "ghost")
    with pytest.raises(WorkflowError):
        graph.compile()
