"""Model router: dynamic selection, fallback chains, and ensembles.

The router owns a pool of registered providers and picks one per request
according to a routing policy (cost, latency, quality, or explicit pin).
On retryable failure it falls back down the chain, and it can fan a request
out to several models and reconcile the answers (ensemble).
"""
from __future__ import annotations

from collections import Counter
from enum import Enum
from typing import Callable

from ..core.errors import ConfigurationError, ModelError
from .base import ModelProvider, ModelRequest, ModelResponse


class RoutingPolicy(str, Enum):
    QUALITY = "quality"    # highest quality first
    COST = "cost"          # cheapest first
    LATENCY = "latency"    # fastest first
    LOCAL = "local"        # prefer local models


def _sort_key(policy: RoutingPolicy) -> Callable[[ModelProvider], tuple]:
    if policy is RoutingPolicy.COST:
        return lambda p: (p.info.input_cost_per_mtok + p.info.output_cost_per_mtok,
                          -p.info.quality)
    if policy is RoutingPolicy.LATENCY:
        return lambda p: (p.info.avg_latency_ms, -p.info.quality)
    if policy is RoutingPolicy.LOCAL:
        return lambda p: (not p.info.local, -p.info.quality)
    return lambda p: (-p.info.quality,)


class ModelRouter(ModelProvider):
    """A provider that delegates to the best available registered provider.

    Being a ModelProvider itself, a router can be handed to any Agent in
    place of a concrete model — routing stays invisible to callers.
    """

    def __init__(self, providers: list[ModelProvider] | None = None,
                 policy: RoutingPolicy = RoutingPolicy.QUALITY,
                 max_fallbacks: int = 3):
        self._providers: dict[str, ModelProvider] = {}
        self.policy = policy
        self.max_fallbacks = max_fallbacks
        for provider in providers or []:
            self.register(provider)
        # No super().__init__: the router's info mirrors its best provider.

    @property
    def info(self):  # type: ignore[override]
        chain = self.candidates()
        if not chain:
            raise ConfigurationError("ModelRouter has no registered providers")
        return chain[0].info

    def register(self, provider: ModelProvider) -> None:
        self._providers[provider.info.name] = provider

    def unregister(self, name: str) -> None:
        self._providers.pop(name, None)

    def candidates(self, request: ModelRequest | None = None) -> list[ModelProvider]:
        pool = list(self._providers.values())
        if request is not None:
            pinned = request.metadata.get("model")
            if pinned:
                pool = [p for p in pool if p.info.name == pinned] or pool
            if request.tools:
                pool = [p for p in pool if p.info.supports_tools]
        return sorted(pool, key=_sort_key(self.policy))

    def complete(self, request: ModelRequest) -> ModelResponse:
        chain = self.candidates(request)[: self.max_fallbacks + 1]
        if not chain:
            raise ConfigurationError("ModelRouter has no registered providers")
        last_error: ModelError | None = None
        for provider in chain:
            try:
                return provider.complete(request)
            except ModelError as exc:
                last_error = exc
                if not exc.retryable:
                    break
        raise last_error or ModelError("all providers failed", provider="router")

    def ensemble(self, request: ModelRequest, n: int = 3) -> ModelResponse:
        """Query up to ``n`` providers and return the majority-text answer.

        Ties resolve toward the highest-ranked provider's response.
        """
        responses: list[ModelResponse] = []
        for provider in self.candidates(request)[:n]:
            try:
                responses.append(provider.complete(request))
            except ModelError:
                continue
        if not responses:
            raise ModelError("ensemble: no provider succeeded", provider="router")
        votes = Counter(r.text.strip() for r in responses)
        winner, _ = votes.most_common(1)[0]
        return next(r for r in responses if r.text.strip() == winner)
