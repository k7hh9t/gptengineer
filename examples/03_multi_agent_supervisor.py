"""Supervisor multi-agent orchestration: plan, delegate, aggregate.

    PYTHONPATH=src python3 examples/03_multi_agent_supervisor.py
"""
import json

from agentum import Platform
from agentum.models.base import ModelRequest, ModelResponse
from agentum.models.mock import MockProvider

PLAN = json.dumps([
    {"id": "t1", "description": "research current EV market share",
     "priority": 1},
    {"id": "t2", "description": "write an executive summary",
     "depends_on": ["t1"], "priority": 2},
])


def orchestrator(request: ModelRequest) -> ModelResponse:
    text = request.messages[-1].content
    if "Decompose the goal" in text:
        return ModelResponse(text=PLAN)
    if "single best agent" in text:
        task = next(line for line in text.splitlines()
                    if line.startswith("Task:"))
        return ModelResponse(text="researcher" if "research" in task
                             else "writer")
    return ModelResponse(text="ok")


platform = Platform()
supervisor_model = MockProvider(handler=orchestrator)
platform.add_model(supervisor_model)

platform.create_agent(
    "researcher", model=MockProvider(script=["EVs are 18% of new sales."]),
    description="expert at market research", use_approvals=False)
platform.create_agent(
    "writer", model=MockProvider(script=["Summary: EV adoption accelerates."]),
    description="expert at business writing", use_approvals=False)

result = platform.supervisor(supervisor_model).run(
    "produce an EV market brief")

print("status:", result.status.value)
print("task assignments:", result.metadata["tasks"])
print("\n" + result.output)
