"""A graph workflow with a human approval gate and state editing.

    PYTHONPATH=src python3 examples/02_workflow_with_approval.py
"""
from agentum import END, START, Graph
from agentum.workflow import Checkpointer


def draft(state):
    return {"doc": f"Draft report on {state['topic']}", "version": 1}


def review(state):
    return {"reviewed": True}


def publish(state):
    return {"published": state["doc"]}


graph = (Graph("publishing")
         .add_node("draft", draft)
         .add_node("review", review)
         .add_node("publish", publish, interrupt_before=True)  # human gate
         .add_edge(START, "draft")
         .add_edge("draft", "review")
         .add_edge("review", "publish")
         .add_edge("publish", END))

checkpointer = Checkpointer()
wf = graph.compile(checkpointer=checkpointer)

paused = wf.invoke({"topic": "Q3 revenue"})
print("status:", paused.status, "| waiting at node:", paused.node)
print("state so far:", paused.state)

# A human reviews, edits the draft, and approves.
done = wf.resume(paused.workflow_id,
                 state_updates={"doc": "Draft report on Q3 revenue (edited)"})
print("\nstatus:", done.status)
print("published:", done.state["published"])

history = checkpointer.history(paused.workflow_id)
print("\ncheckpoints:", [c.node for c in history])
print("diff draft->review:", Checkpointer.diff(history[1], history[2]))
