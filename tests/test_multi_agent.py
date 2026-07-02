"""Multi-agent tests: planning supervisor, handoffs, group chat, voting."""
import json

from agentum import Platform
from agentum.agents import GroupChat, handoff, vote
from agentum.models.base import ModelRequest, ModelResponse
from agentum.models.mock import MockProvider
from agentum.planning import LLMPlanner, TaskStatus


PLAN_JSON = json.dumps([
    {"id": "t1", "description": "research the topic", "priority": 1},
    {"id": "t2", "description": "write the summary", "depends_on": ["t1"],
     "priority": 2},
])


def test_planner_parses_and_orders():
    planner = LLMPlanner(MockProvider(script=[PLAN_JSON]))
    plan = planner.plan("summarize the topic")
    assert [t.id for t in plan.tasks] == ["t1", "t2"]
    ready = plan.ready_tasks()
    assert [t.id for t in ready] == ["t1"]  # t2 blocked by dependency
    plan.tasks[0].status = TaskStatus.DONE
    assert [t.id for t in plan.ready_tasks()] == ["t2"]
    assert 0 < plan.progress() < 1


def test_supervisor_delegates_by_description():
    def supervisor_model(request: ModelRequest) -> ModelResponse:
        text = request.messages[-1].content
        if "Decompose the goal" in text or "revised task list" in text:
            return ModelResponse(text=PLAN_JSON)
        if "single best agent" in text:
            # route research to researcher, writing to writer
            task_line = next(line for line in text.splitlines()
                             if line.startswith("Task:"))
            return ModelResponse(
                text="researcher" if "research" in task_line else "writer")
        return ModelResponse(text="ok")

    model = MockProvider(handler=supervisor_model)
    platform = Platform()
    platform.add_model(model)
    platform.create_agent("researcher", model=MockProvider(script=["FINDINGS"]),
                          description="expert at research")
    platform.create_agent("writer", model=MockProvider(script=["THE SUMMARY"]),
                          description="expert at writing")
    result = platform.supervisor(model).run("summarize the topic")
    assert result.ok
    assert "FINDINGS" in result.output and "THE SUMMARY" in result.output
    assignees = dict((t[0], t[2]) for t in result.metadata["tasks"])
    assert assignees == {"t1": "researcher", "t2": "writer"}


def test_dynamic_spawn_and_retire():
    platform = Platform()
    platform.agents.register_factory(
        "specialist",
        lambda name: platform.create_agent(name,
                                           model=MockProvider(script=["hi"])))
    agent = platform.agents.spawn("specialist")
    assert agent.name in platform.agents.names()
    platform.agents.retire(agent.name)
    assert agent.name not in platform.agents.names()


def test_handoff_carries_context():
    platform = Platform()
    receiver_model = MockProvider(script=["taken over"])
    platform.create_agent("closer", model=receiver_model)
    result = handoff(platform.agents, "opener", "closer",
                     goal="finish the report", reason="needs domain expertise",
                     context="draft is in section 3")
    assert result.ok
    # Context arrived as a system message in the receiving agent's request.
    request = receiver_model.calls[0]
    assert any("draft is in section 3" in m.content for m in request.messages)


def test_group_chat_terminates_on_phrase():
    platform = Platform()
    a = platform.create_agent("alpha",
                              model=MockProvider(script=["thinking..."] * 10))
    b = platform.create_agent("beta",
                              model=MockProvider(script=["I agree. TERMINATE"]))
    chat = GroupChat([a, b], max_rounds=5)
    final = chat.run("decide the architecture")
    assert "TERMINATE" in final
    assert len(chat.transcript) == 3  # moderator + alpha + beta


def test_voting_consensus():
    platform = Platform()
    voters = [
        platform.create_agent(f"v{i}", model=MockProvider(script=[choice]))
        for i, choice in enumerate(["Option B", "Option B", "Option A"])
    ]
    winner, tally = vote(voters, "Pick one", ["Option A", "Option B"])
    assert winner == "Option B"
    assert tally["Option B"] == 2
