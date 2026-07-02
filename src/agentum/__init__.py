"""Agentum: an enterprise-grade agent platform.

Autonomous agent loops, graph workflows, planning, persistent memory,
multi-agent collaboration, tool orchestration, human oversight,
observability, security, and deployment — one coherent foundation.

Quickstart:

    from agentum import Platform, tool
    from agentum.models.mock import MockProvider

    @tool()
    def add(a: int, b: int) -> int:
        \"\"\"Add two numbers.\"\"\"
        return a + b

    platform = Platform()
    platform.add_model(MockProvider())
    agent = platform.create_agent("assistant", tools=[add])
    print(agent.run("What is 2+2?").output)
"""
from .core.agent import Agent, AgentConfig, Budget
from .core.types import (Message, Role, RunResult, RunStatus, ToolCall,
                         ToolResult, Usage)
from .platform import Platform
from .tools.tool import Tool, tool
from .workflow.graph import END, START, Graph, Interrupt

__version__ = "0.1.0"

__all__ = [
    "Agent", "AgentConfig", "Budget", "Platform",
    "Message", "Role", "RunResult", "RunStatus",
    "ToolCall", "ToolResult", "Usage",
    "Tool", "tool",
    "Graph", "START", "END", "Interrupt",
    "__version__",
]
