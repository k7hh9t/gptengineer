"""Model provider abstraction.

Every LLM backend (Anthropic, OpenAI, local, mock) implements
``ModelProvider.complete``. The rest of the platform only ever sees
``ModelRequest``/``ModelResponse``, so providers are interchangeable and the
router can swap them at runtime for cost/latency/quality reasons.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from ..core.types import Message, ToolCall, Usage


@dataclass
class ToolSpec:
    """Provider-agnostic tool definition passed to the model."""

    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=dict)  # JSON schema


@dataclass
class ModelRequest:
    messages: list[Message]
    tools: list[ToolSpec] = field(default_factory=list)
    system: str = ""
    temperature: float = 0.7
    max_tokens: int = 4096
    json_mode: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelResponse:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    model: str = ""
    stop_reason: str = "end_turn"
    raw: Any = None

    @property
    def wants_tools(self) -> bool:
        return bool(self.tool_calls)


@dataclass
class ModelInfo:
    """Static metadata the router uses for cost/latency/quality policies."""

    name: str
    provider: str = ""
    input_cost_per_mtok: float = 0.0   # USD per million input tokens
    output_cost_per_mtok: float = 0.0  # USD per million output tokens
    quality: int = 5                   # relative 1-10 ranking
    avg_latency_ms: float = 1000.0
    context_window: int = 128_000
    supports_tools: bool = True
    supports_vision: bool = False
    local: bool = False


class ModelProvider(ABC):
    """A single model endpoint."""

    def __init__(self, info: ModelInfo):
        self.info = info

    @abstractmethod
    def complete(self, request: ModelRequest) -> ModelResponse:
        """Run one completion. Raise ModelError on failure."""

    def stream(self, request: ModelRequest):
        """Yield response text chunks. Default: one chunk from complete()."""
        response = self.complete(request)
        yield response.text

    def cost_of(self, usage: Usage) -> float:
        return (usage.input_tokens * self.info.input_cost_per_mtok
                + usage.output_tokens * self.info.output_cost_per_mtok) / 1_000_000
