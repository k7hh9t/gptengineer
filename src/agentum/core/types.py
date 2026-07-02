"""Core shared types used across the platform.

Everything here is plain dataclasses/enums on the standard library so that
every subsystem (workflow, memory, tools, multi-agent, server) can share a
vocabulary without pulling in third-party dependencies.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


def new_id(prefix: str = "id") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def now() -> float:
    return time.time()


class Role(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


@dataclass
class ToolCall:
    """A model-requested tool invocation."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: new_id("call"))


@dataclass
class ToolResult:
    """Outcome of executing a ToolCall."""

    call_id: str
    name: str
    output: Any = None
    error: str | None = None
    duration_ms: float = 0.0

    @property
    def ok(self) -> bool:
        return self.error is None


@dataclass
class Message:
    """A single conversation message.

    ``tool_calls`` is populated on assistant messages that request tools;
    ``tool_result`` is populated on tool-role messages carrying results back.
    """

    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_result: ToolResult | None = None
    name: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: new_id("msg"))
    created_at: float = field(default_factory=now)

    @classmethod
    def system(cls, content: str, **kw: Any) -> "Message":
        return cls(role=Role.SYSTEM, content=content, **kw)

    @classmethod
    def user(cls, content: str, **kw: Any) -> "Message":
        return cls(role=Role.USER, content=content, **kw)

    @classmethod
    def assistant(cls, content: str = "", **kw: Any) -> "Message":
        return cls(role=Role.ASSISTANT, content=content, **kw)

    @classmethod
    def tool(cls, result: ToolResult, **kw: Any) -> "Message":
        content = result.error if result.error else str(result.output)
        return cls(role=Role.TOOL, content=content or "", tool_result=result,
                   name=result.name, **kw)


@dataclass
class Usage:
    """Token accounting for a model call (or an aggregate of calls)."""

    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )


class RunStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    WAITING_APPROVAL = "waiting_approval"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class RunResult:
    """Final outcome of an agent run."""

    status: RunStatus
    output: str = ""
    messages: list[Message] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    iterations: int = 0
    confidence: float | None = None
    error: str | None = None
    run_id: str = field(default_factory=lambda: new_id("run"))
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status is RunStatus.COMPLETED
