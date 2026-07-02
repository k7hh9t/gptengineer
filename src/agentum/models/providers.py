"""Adapters for hosted LLM providers (Anthropic, OpenAI-compatible).

These are thin translation layers between the platform's provider-agnostic
``ModelRequest``/``ModelResponse`` and each vendor SDK. The SDKs are optional
extras (``pip install agentum[anthropic]`` / ``agentum[openai]``); importing
this module never fails, but instantiating an adapter without its SDK does.

OpenAIProvider works with any OpenAI-compatible endpoint (OpenAI itself,
Azure OpenAI, vLLM, Ollama, LM Studio), which is how local models plug in.
"""
from __future__ import annotations

import json
from typing import Any

from ..core.errors import ConfigurationError, ModelError
from ..core.types import Message, Role, ToolCall, Usage
from .base import ModelInfo, ModelProvider, ModelRequest, ModelResponse


class AnthropicProvider(ModelProvider):
    def __init__(self, model: str = "claude-sonnet-5", api_key: str | None = None,
                 info: ModelInfo | None = None, **client_kwargs: Any):
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - depends on extras
            raise ConfigurationError(
                "AnthropicProvider requires the 'anthropic' extra: "
                "pip install agentum[anthropic]") from exc
        super().__init__(info or ModelInfo(name=model, provider="anthropic",
                                           quality=9, supports_vision=True))
        self._client = anthropic.Anthropic(api_key=api_key, **client_kwargs)
        self._model = model

    def complete(self, request: ModelRequest) -> ModelResponse:  # pragma: no cover
        tools = [{"name": t.name, "description": t.description,
                  "input_schema": t.parameters or {"type": "object", "properties": {}}}
                 for t in request.tools]
        messages = _to_anthropic_messages(request.messages)
        try:
            resp = self._client.messages.create(
                model=self._model,
                system=request.system or None,
                messages=messages,
                tools=tools or None,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
            )
        except Exception as exc:
            raise ModelError(str(exc), provider="anthropic") from exc

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in resp.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append(ToolCall(name=block.name, arguments=dict(block.input),
                                           id=block.id))
        return ModelResponse(
            text="".join(text_parts),
            tool_calls=tool_calls,
            usage=Usage(input_tokens=resp.usage.input_tokens,
                        output_tokens=resp.usage.output_tokens),
            model=self._model,
            stop_reason=resp.stop_reason or "end_turn",
            raw=resp,
        )


class OpenAIProvider(ModelProvider):
    def __init__(self, model: str = "gpt-4o", api_key: str | None = None,
                 base_url: str | None = None, info: ModelInfo | None = None,
                 **client_kwargs: Any):
        try:
            import openai
        except ImportError as exc:  # pragma: no cover - depends on extras
            raise ConfigurationError(
                "OpenAIProvider requires the 'openai' extra: "
                "pip install agentum[openai]") from exc
        super().__init__(info or ModelInfo(name=model, provider="openai", quality=8,
                                           local=base_url is not None))
        self._client = openai.OpenAI(api_key=api_key, base_url=base_url, **client_kwargs)
        self._model = model

    def complete(self, request: ModelRequest) -> ModelResponse:  # pragma: no cover
        tools = [{"type": "function",
                  "function": {"name": t.name, "description": t.description,
                               "parameters": t.parameters or
                               {"type": "object", "properties": {}}}}
                 for t in request.tools]
        messages: list[dict[str, Any]] = []
        if request.system:
            messages.append({"role": "system", "content": request.system})
        messages.extend(_to_openai_messages(request.messages))
        try:
            resp = self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                tools=tools or None,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                response_format={"type": "json_object"} if request.json_mode else None,
            )
        except Exception as exc:
            raise ModelError(str(exc), provider="openai") from exc

        choice = resp.choices[0]
        tool_calls = [
            ToolCall(name=tc.function.name,
                     arguments=json.loads(tc.function.arguments or "{}"), id=tc.id)
            for tc in (choice.message.tool_calls or [])
        ]
        return ModelResponse(
            text=choice.message.content or "",
            tool_calls=tool_calls,
            usage=Usage(input_tokens=getattr(resp.usage, "prompt_tokens", 0),
                        output_tokens=getattr(resp.usage, "completion_tokens", 0)),
            model=self._model,
            stop_reason=choice.finish_reason or "end_turn",
            raw=resp,
        )


def _to_anthropic_messages(messages: list[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for msg in messages:
        if msg.role is Role.SYSTEM:
            continue  # carried via the top-level system parameter
        if msg.role is Role.TOOL and msg.tool_result:
            out.append({"role": "user", "content": [{
                "type": "tool_result",
                "tool_use_id": msg.tool_result.call_id,
                "content": msg.content,
                "is_error": not msg.tool_result.ok,
            }]})
        elif msg.role is Role.ASSISTANT and msg.tool_calls:
            content: list[dict[str, Any]] = []
            if msg.content:
                content.append({"type": "text", "text": msg.content})
            for call in msg.tool_calls:
                content.append({"type": "tool_use", "id": call.id,
                                "name": call.name, "input": call.arguments})
            out.append({"role": "assistant", "content": content})
        else:
            out.append({"role": msg.role.value, "content": msg.content})
    return out


def _to_openai_messages(messages: list[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for msg in messages:
        if msg.role is Role.TOOL and msg.tool_result:
            out.append({"role": "tool", "tool_call_id": msg.tool_result.call_id,
                        "content": msg.content})
        elif msg.role is Role.ASSISTANT and msg.tool_calls:
            out.append({"role": "assistant", "content": msg.content or None,
                        "tool_calls": [{"id": c.id, "type": "function",
                                        "function": {"name": c.name,
                                                     "arguments": json.dumps(c.arguments)}}
                                       for c in msg.tool_calls]})
        else:
            out.append({"role": msg.role.value, "content": msg.content})
    return out
