"""Deterministic mock provider for tests, local simulation, and CI.

Behaviors can be scripted as a sequence of responses, or driven by a
callable for dynamic behavior. Token usage is estimated so cost tracking
and budgets are exercised realistically without network calls.
"""
from __future__ import annotations

from typing import Callable, Iterable

from ..core.errors import ModelError
from .base import ModelInfo, ModelProvider, ModelRequest, ModelResponse


def estimate_tokens(text: str) -> int:
    # Rough heuristic: ~4 characters per token.
    return max(1, len(text) // 4)


class MockProvider(ModelProvider):
    """Replays scripted responses in order; repeats the last one after that.

    ``script`` items may be ModelResponse objects, plain strings (treated as
    final text), or exceptions (raised, to exercise fallback/retry paths).
    Alternatively pass ``handler`` to compute responses from the request.
    """

    def __init__(self, script: Iterable[ModelResponse | str | Exception] | None = None,
                 handler: Callable[[ModelRequest], ModelResponse] | None = None,
                 info: ModelInfo | None = None):
        super().__init__(info or ModelInfo(name="mock-model", provider="mock",
                                           quality=5, avg_latency_ms=1.0, local=True))
        self._script = list(script or [])
        self._index = 0
        self._handler = handler
        self.calls: list[ModelRequest] = []

    def complete(self, request: ModelRequest) -> ModelResponse:
        self.calls.append(request)
        if self._handler is not None:
            return self._finish(request, self._handler(request))
        if not self._script:
            return self._finish(request, ModelResponse(text="ok"))
        item = self._script[min(self._index, len(self._script) - 1)]
        self._index += 1
        if isinstance(item, Exception):
            raise item if isinstance(item, ModelError) else ModelError(str(item), provider="mock")
        if isinstance(item, str):
            item = ModelResponse(text=item)
        return self._finish(request, item)

    def _finish(self, request: ModelRequest, response: ModelResponse) -> ModelResponse:
        input_text = request.system + "".join(m.content for m in request.messages)
        if response.usage.total_tokens == 0:
            response.usage.input_tokens = estimate_tokens(input_text)
            response.usage.output_tokens = estimate_tokens(response.text or "tool_call")
        response.model = response.model or self.info.name
        if response.tool_calls and response.stop_reason == "end_turn":
            response.stop_reason = "tool_use"
        return response
