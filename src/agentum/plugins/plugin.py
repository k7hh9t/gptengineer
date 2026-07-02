"""Extensibility: plugins, lifecycle hooks, and middleware.

- ``Plugin``: a bundle of tools, event listeners, and setup logic that a
  PluginManager activates against a platform instance. Third-party
  integrations (browser automation, email/calendar/CRM, git, cloud
  providers, image/audio/video generation) ship as plugins registering
  their capabilities as tools.
- ``HookManager``: named lifecycle hooks (before/after model call, tool
  call, run) any code can attach to.
- ``ModelMiddleware``: an onion of wrappers around a ModelProvider for
  cross-cutting concerns (logging, caching, guardrails, cost enforcement).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable

from ..comms.bus import EventBus
from ..models.base import ModelProvider, ModelRequest, ModelResponse
from ..tools.registry import ToolRegistry
from ..tools.tool import Tool


@dataclass
class PluginContext:
    """What a plugin can see and extend when activated."""

    tools: ToolRegistry
    bus: EventBus
    settings: dict[str, Any]


class Plugin(ABC):
    name: str = "plugin"
    version: str = "0.1.0"

    @abstractmethod
    def activate(self, ctx: PluginContext) -> None:
        """Register tools/listeners; called once at startup."""

    def deactivate(self, ctx: PluginContext) -> None:
        """Optional cleanup on shutdown or hot-unload."""

    def provided_tools(self) -> list[Tool]:
        """Convenience: tools to auto-register on activate."""
        return []


class PluginManager:
    def __init__(self, tools: ToolRegistry, bus: EventBus,
                 settings: dict[str, Any] | None = None):
        self.ctx = PluginContext(tools=tools, bus=bus, settings=settings or {})
        self._active: dict[str, Plugin] = {}

    def load(self, plugin: Plugin) -> None:
        for tool in plugin.provided_tools():
            self.ctx.tools.register(tool)
        plugin.activate(self.ctx)
        self._active[plugin.name] = plugin
        self.ctx.bus.publish("plugin.loaded",
                             {"plugin": plugin.name, "version": plugin.version})

    def unload(self, name: str) -> None:
        plugin = self._active.pop(name, None)
        if plugin:
            for tool in plugin.provided_tools():
                self.ctx.tools.unregister(tool.name)
            plugin.deactivate(self.ctx)
            self.ctx.bus.publish("plugin.unloaded", {"plugin": name})

    def active(self) -> list[str]:
        return list(self._active)


HookFn = Callable[..., Any]


class HookManager:
    """Named lifecycle hooks. Handlers run in registration order; a handler
    may return a (possibly modified) value to replace the hook payload."""

    def __init__(self) -> None:
        self._hooks: dict[str, list[HookFn]] = {}

    def on(self, name: str, fn: HookFn) -> None:
        self._hooks.setdefault(name, []).append(fn)

    def emit(self, name: str, payload: Any = None, **kw: Any) -> Any:
        for fn in self._hooks.get(name, []):
            result = fn(payload, **kw)
            if result is not None:
                payload = result
        return payload


class ModelMiddleware(ModelProvider):
    """Base class for wrapping a provider; override before/after."""

    def __init__(self, inner: ModelProvider):
        self.inner = inner
        super().__init__(inner.info)

    def before(self, request: ModelRequest) -> ModelRequest:
        return request

    def after(self, request: ModelRequest, response: ModelResponse) -> ModelResponse:
        return response

    def complete(self, request: ModelRequest) -> ModelResponse:
        request = self.before(request)
        response = self.inner.complete(request)
        return self.after(request, response)


def apply_middleware(provider: ModelProvider,
                     layers: list[Callable[[ModelProvider], ModelMiddleware]]
                     ) -> ModelProvider:
    """Wrap a provider in middleware layers (first layer is outermost)."""
    wrapped = provider
    for layer in reversed(layers):
        wrapped = layer(wrapped)
    return wrapped
