"""End-to-end tests of the core agent loop on the mock provider."""
from agentum import AgentConfig, Budget, Platform, RunStatus, tool
from agentum.core.errors import ModelError
from agentum.models.base import ModelResponse
from agentum.models.mock import MockProvider
from agentum.core.types import ToolCall


@tool()
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


def make_platform(model):
    platform = Platform(auto_approve_risk="high")
    platform.add_model(model)
    return platform


def test_direct_answer():
    model = MockProvider(script=["The answer is 42."])
    agent = make_platform(model).create_agent("a", model=model)
    result = agent.run("What is the answer?")
    assert result.ok
    assert result.output == "The answer is 42."
    assert result.iterations == 1
    assert result.usage.total_tokens > 0


def test_tool_call_flow():
    model = MockProvider(script=[
        ModelResponse(tool_calls=[ToolCall(name="add",
                                           arguments={"a": 2, "b": 3})]),
        "2 + 3 = 5",
    ])
    agent = make_platform(model).create_agent("calc", model=model, tools=[add])
    result = agent.run("Add 2 and 3")
    assert result.ok
    assert "5" in result.output
    assert result.metadata["tool_calls"] == 1
    assert result.metadata["tool_errors"] == 0
    # Tool result was fed back into the conversation.
    tool_messages = [m for m in result.messages if m.tool_result]
    assert tool_messages and tool_messages[0].tool_result.output == 5


def test_iteration_budget():
    # Model asks for the same tool forever; budget must stop the run.
    model = MockProvider(script=[
        ModelResponse(tool_calls=[ToolCall(name="add",
                                           arguments={"a": 1, "b": 1})]),
    ])
    platform = make_platform(model)
    agent = platform.create_agent(
        "looper", model=model, tools=[add],
        config=AgentConfig(budget=Budget(max_iterations=3)))
    result = agent.run("loop forever")
    assert result.status is RunStatus.FAILED
    assert "iteration budget" in result.error


def test_reflection_revise_then_accept():
    model = MockProvider(script=[
        "draft answer",
        "VERDICT: REVISE\nMissing the units.",
        "final answer with units",
        "VERDICT: ACCEPT 90",
    ])
    config = AgentConfig(reflection=True)
    agent = make_platform(model).create_agent("r", model=model, config=config)
    result = agent.run("How far is the moon?")
    assert result.ok
    assert result.output == "final answer with units"
    assert result.confidence == 0.9


def test_model_failure_surfaces():
    model = MockProvider(script=[ModelError("boom", retryable=False)])
    agent = make_platform(model).create_agent("f", model=model)
    result = agent.run("anything")
    assert result.status is RunStatus.FAILED
    assert "boom" in result.error


def test_run_records_episodic_memory_and_costs():
    model = MockProvider(script=["done"])
    platform = make_platform(model)
    agent = platform.create_agent("m", model=model)
    agent.run("do the thing")
    episodes = agent.memory.long_term.search("do the thing", limit=3)
    assert episodes
    report = platform.costs.report()
    assert report["models"]["mock-model"]["calls"] == 1


def test_events_published():
    model = MockProvider(script=["ok"])
    platform = make_platform(model)
    seen = []
    platform.bus.subscribe("agent.run.*", lambda e: seen.append(e.topic))
    platform.create_agent("e", model=model).run("go")
    assert "agent.run.started" in seen and "agent.run.finished" in seen
