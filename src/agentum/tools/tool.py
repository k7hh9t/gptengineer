"""Tool definitions and the ``@tool`` decorator.

A Tool wraps a Python callable with metadata (JSON-schema parameters inferred
from the signature, permissions, version, danger level) so it can be offered
to models, validated, permission-checked, and audited uniformly.
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Any, Callable, get_args, get_origin, get_type_hints

from ..core.errors import ToolError
from ..models.base import ToolSpec

_TYPE_MAP: dict[type, str] = {
    str: "string", int: "integer", float: "number",
    bool: "boolean", list: "array", dict: "object",
}


def _annotation_to_schema(annotation: Any) -> dict[str, Any]:
    if annotation is inspect.Parameter.empty or annotation is Any:
        return {}
    origin = get_origin(annotation)
    if origin is not None:
        if origin in (list, tuple, set):
            args = get_args(annotation)
            items = _annotation_to_schema(args[0]) if args else {}
            return {"type": "array", "items": items}
        if origin is dict:
            return {"type": "object"}
        # Optional[X] / Union: use the first non-None member.
        args = [a for a in get_args(annotation) if a is not type(None)]
        return _annotation_to_schema(args[0]) if args else {}
    if annotation in _TYPE_MAP:
        return {"type": _TYPE_MAP[annotation]}
    return {"type": "string"}


def schema_from_signature(fn: Callable) -> dict[str, Any]:
    """Build a JSON schema for a function's parameters from its type hints."""
    sig = inspect.signature(fn)
    try:
        hints = get_type_hints(fn)
    except Exception:
        hints = {}
    properties: dict[str, Any] = {}
    required: list[str] = []
    for name, param in sig.parameters.items():
        if name in ("self", "cls") or param.kind in (
                inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        prop = _annotation_to_schema(hints.get(name, param.annotation))
        if param.default is not inspect.Parameter.empty:
            prop["default"] = param.default
        else:
            required.append(name)
        properties[name] = prop
    schema: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        schema["required"] = required
    return schema


@dataclass
class Tool:
    name: str
    description: str
    fn: Callable[..., Any]
    parameters: dict[str, Any] = field(default_factory=dict)
    version: str = "1.0.0"
    permissions: list[str] = field(default_factory=list)  # e.g. ["net", "fs.write"]
    dangerous: bool = False        # requires human approval under strict policies
    supports_dry_run: bool = False  # fn accepts dry_run=True to simulate
    tags: list[str] = field(default_factory=list)

    def spec(self) -> ToolSpec:
        return ToolSpec(name=self.name, description=self.description,
                        parameters=self.parameters)

    def validate_args(self, arguments: dict[str, Any]) -> None:
        """Minimal JSON-schema validation: required keys and known types."""
        props = self.parameters.get("properties", {})
        for key in self.parameters.get("required", []):
            if key not in arguments:
                raise ToolError(f"missing required argument '{key}'",
                                tool_name=self.name)
        checks = {"string": str, "integer": int, "number": (int, float),
                  "boolean": bool, "array": list, "object": dict}
        for key, value in arguments.items():
            expected = props.get(key, {}).get("type")
            if expected in checks and not isinstance(value, checks[expected]):
                raise ToolError(
                    f"argument '{key}' expected {expected}, got {type(value).__name__}",
                    tool_name=self.name)


def tool(name: str | None = None, description: str | None = None, *,
         version: str = "1.0.0", permissions: list[str] | None = None,
         dangerous: bool = False, supports_dry_run: bool = False,
         tags: list[str] | None = None) -> Callable[[Callable], Tool]:
    """Decorator turning a plain function into a Tool.

        @tool(permissions=["net"])
        def web_search(query: str, limit: int = 5) -> list[str]:
            '''Search the web for a query.'''
    """
    def decorator(fn: Callable) -> Tool:
        return Tool(
            name=name or fn.__name__,
            description=description or inspect.getdoc(fn) or fn.__name__,
            fn=fn,
            parameters=schema_from_signature(fn),
            version=version,
            permissions=permissions or [],
            dangerous=dangerous,
            supports_dry_run=supports_dry_run,
            tags=tags or [],
        )
    return decorator
