"""Conversation session and observability tests."""
from agentum import Platform
from agentum.conversation import Persona, Session, SessionStore
from agentum.models.mock import MockProvider
from agentum.observability import CostTracker, Tracer
from agentum.core.types import Usage


def make_agent(script):
    model = MockProvider(script=script)
    platform = Platform()
    platform.add_model(model)
    return platform.create_agent("chat", model=model)


def test_session_multi_turn_and_persona():
    agent = make_agent(["Hi there!", "Aye, matey!"])
    session = Session(agent=agent)
    session.send("hello")
    session.switch_persona(Persona(name="pirate",
                                   system_prompt="Talk like a pirate."))
    result = session.send("hello again")
    assert result.output == "Aye, matey!"
    assert agent.config.system_prompt == "Talk like a pirate."
    # Multi-turn context accumulated.
    assert len(agent.memory.conversation.messages) >= 4


def test_session_branching_diverges():
    agent = make_agent(["base reply", "branch reply", "main reply"])
    session = Session(agent=agent)
    session.send("start")
    branch = session.branch()
    assert branch.parent_id == session.id
    branch.send("what if?")
    main_len = len(session.agent.memory.conversation.messages)
    branch_len = len(branch.agent.memory.conversation.messages)
    assert branch_len == main_len + 2  # branch got extra turns, main untouched


def test_session_store_roundtrip(tmp_path):
    agent = make_agent(["remembered reply"])
    session = Session(agent=agent,
                      persona=Persona(name="fr", system_prompt="parle",
                                      language="fr"))
    session.send("bonjour")
    store = SessionStore(root=str(tmp_path))
    store.save(session)
    fresh_agent = make_agent(["next"])
    restored = store.load(session.id, fresh_agent)
    assert restored.persona.language == "fr"
    contents = [m.content for m in fresh_agent.memory.conversation.messages]
    assert "bonjour" in contents and "remembered reply" in contents
    assert store.list_sessions() == [session.id]


def test_tracer_timeline_nesting():
    tracer = Tracer()
    with tracer.span("agent:test", kind="agent", trace_id="t1"):
        with tracer.span("model.complete", kind="model"):
            pass
        try:
            with tracer.span("tools", kind="tool"):
                raise RuntimeError("tool blew up")
        except RuntimeError:
            pass
    timeline = tracer.timeline("t1")
    assert [s["name"] for s in timeline] == ["agent:test", "model.complete",
                                             "tools"]
    root = timeline[0]
    assert all(s["parent_id"] == root["id"] for s in timeline[1:])
    assert timeline[2]["status"] == "error"


def test_cost_tracker_budget_and_report():
    costs = CostTracker(budget_usd=0.001)
    costs.record("m1", Usage(input_tokens=1000, output_tokens=500),
                 cost_usd=0.0006, latency_ms=120, run_id="r1")
    assert not costs.over_budget
    costs.record("m1", Usage(input_tokens=1000, output_tokens=500),
                 cost_usd=0.0006, latency_ms=80, run_id="r1")
    assert costs.over_budget
    report = costs.report()
    assert report["models"]["m1"]["calls"] == 2
    assert report["models"]["m1"]["input_tokens"] == 2000
    assert report["models"]["m1"]["avg_latency_ms"] == 100
