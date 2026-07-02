"""Tool registry and executor.

The registry is the discovery surface (list/search tools, resolve versions,
check permissions); the executor is the safety boundary (argument
validation, permission enforcement, approval hand-off for dangerous tools,
timeouts, dry-run, and audit events on the bus).
"""
from __future__ import annotations

import concurrent.futures
import time
from typing import Any, Callable

from ..comms.bus import EventBus
from ..core.errors import PermissionDeniedError, ToolError, ToolNotFoundError
from ..core.types import ToolCall, ToolResult
from .tool import Tool


class ToolRegistry:
    def __init__(self, tools: list[Tool] | None = None):
        # name -> version -> Tool; latest version wins for unqualified lookups
        self._tools: dict[str, dict[str, Tool]] = {}
        for t in tools or []:
            self.register(t)

    def register(self, tool: Tool) -> None:
        self._tools.setdefault(tool.name, {})[tool.version] = tool

    def unregister(self, name: str, version: str | None = None) -> None:
        if version is None:
            self._tools.pop(name, None)
        else:
            self._tools.get(name, {}).pop(version, None)

    def get(self, name: str, version: str | None = None) -> Tool:
        versions = self._tools.get(name)
        if not versions:
            raise ToolNotFoundError(f"tool '{name}' is not registered", tool_name=name)
        if version:
            if version not in versions:
                raise ToolNotFoundError(f"tool '{name}' has no version {version}",
                                        tool_name=name)
            return versions[version]
        latest = max(versions, key=lambda v: tuple(int(x) for x in v.split(".")
                                                   if x.isdigit()))
        return versions[latest]

    def list(self, tag: str | None = None) -> list[Tool]:
        tools = [self.get(name) for name in self._tools]
        if tag:
            tools = [t for t in tools if tag in t.tags]
        return tools

    def search(self, query: str) -> list[Tool]:
        q = query.lower()
        return [t for t in self.list()
                if q in t.name.lower() or q in t.description.lower()]

    def specs(self) -> list:
        return [t.spec() for t in self.list()]


ApprovalHook = Callable[[Tool, dict[str, Any]], bool]


class ToolExecutor:
    """Executes tool calls behind validation, permissions, and timeouts.

    - ``granted_permissions``: which permission strings this executor may use
      (None means unrestricted).
    - ``approval_hook``: consulted before running tools marked ``dangerous``;
      returning False blocks the call. Wire this to the HITL approval queue.
    - ``dry_run``: pass ``dry_run=True`` through to tools that support it and
      short-circuit those that don't with a simulated result.
    """

    def __init__(self, registry: ToolRegistry, *,
                 granted_permissions: set[str] | None = None,
                 approval_hook: ApprovalHook | None = None,
                 bus: EventBus | None = None,
                 timeout_s: float | None = 60.0,
                 dry_run: bool = False):
        self.registry = registry
        self.granted_permissions = granted_permissions
        self.approval_hook = approval_hook
        self.bus = bus
        self.timeout_s = timeout_s
        self.dry_run = dry_run

    def execute(self, call: ToolCall) -> ToolResult:
        started = time.monotonic()
        try:
            tool = self.registry.get(call.name)
            self._check_permissions(tool)
            tool.validate_args(call.arguments)
            if tool.dangerous and self.approval_hook is not None:
                if not self.approval_hook(tool, call.arguments):
                    raise PermissionDeniedError(
                        f"tool '{tool.name}' call was not approved")
            output = self._invoke(tool, call.arguments)
            result = ToolResult(call_id=call.id, name=call.name, output=output)
        except Exception as exc:
            result = ToolResult(call_id=call.id, name=call.name, error=str(exc))
        result.duration_ms = (time.monotonic() - started) * 1000
        if self.bus:
            self.bus.publish("tool.executed", {
                "tool": call.name, "ok": result.ok,
                "duration_ms": result.duration_ms, "error": result.error,
            })
        return result

    def execute_many(self, calls: list[ToolCall]) -> list[ToolResult]:
        """Run independent tool calls in parallel."""
        if len(calls) <= 1:
            return [self.execute(c) for c in calls]
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(calls)) as pool:
            return list(pool.map(self.execute, calls))

    def _check_permissions(self, tool: Tool) -> None:
        if self.granted_permissions is None:
            return
        missing = [p for p in tool.permissions if p not in self.granted_permissions]
        if missing:
            raise PermissionDeniedError(
                f"tool '{tool.name}' requires permissions {missing}")

    def _invoke(self, tool: Tool, arguments: dict[str, Any]) -> Any:
        kwargs = dict(arguments)
        if self.dry_run:
            if tool.supports_dry_run:
                kwargs["dry_run"] = True
            else:
                return f"[dry-run] would call {tool.name}({arguments})"
        if self.timeout_s is None:
            return tool.fn(**kwargs)
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(tool.fn, **kwargs)
            try:
                return future.result(timeout=self.timeout_s)
            except concurrent.futures.TimeoutError:
                raise ToolError(f"tool '{tool.name}' timed out after "
                                f"{self.timeout_s}s", tool_name=tool.name)
