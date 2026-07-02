"""The core agent loop with tools — runs offline on the mock model.

    PYTHONPATH=src python3 examples/01_agent_loop.py
"""
from agentum import Platform, tool
from agentum.core.types import ToolCall
from agentum.models.base import ModelResponse
from agentum.models.mock import MockProvider


@tool()
def get_weather(city: str) -> str:
    """Look up current weather for a city."""
    return f"18°C and cloudy in {city}"


# The mock scripts what a real model would do: request a tool, then answer.
model = MockProvider(script=[
    ModelResponse(tool_calls=[ToolCall(name="get_weather",
                                       arguments={"city": "Berlin"})]),
    "It's 18°C and cloudy in Berlin right now.",
])

platform = Platform()
platform.add_model(model)
platform.bus.subscribe("agent.*", lambda e: print(f"[event] {e.topic}"))

agent = platform.create_agent("weather-bot", tools=[get_weather],
                              use_approvals=False)
result = agent.run("What's the weather in Berlin?")

print("\noutput:    ", result.output)
print("status:    ", result.status.value)
print("iterations:", result.iterations)
print("confidence:", result.confidence)
print("cost:      ", platform.costs.report()["total_cost_usd"], "USD")
