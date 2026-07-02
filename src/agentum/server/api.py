"""REST + WebSocket API (FastAPI, optional extra: ``agentum[server]``).

``create_app(platform)`` exposes:
- ``GET  /health``                    liveness/readiness
- ``GET  /v1/agents``                 registered agents
- ``POST /v1/agents/{name}/runs``     run an agent {"goal": ...}
- ``GET  /v1/runs``                   recent run summaries
- ``GET  /v1/approvals``              pending HITL approvals
- ``POST /v1/approvals/{id}``         {"decision": "approved"|"rejected"}
- ``GET  /v1/metrics``                cost/usage report
- ``GET  /v1/traces/{trace_id}``      execution timeline
- ``POST /v1/webhooks/{topic}``       inbound webhook -> event bus
- ``WS   /v1/events``                 live event stream (topic filter)

Authentication: pass ``X-API-Key``; keys are checked against the platform's
ApiKeyAuthenticator and rate-limited per principal.
"""
from __future__ import annotations

import asyncio
import json
from typing import Any

from ..core.errors import ConfigurationError
from ..platform import Platform


def create_app(platform: Platform, *, require_auth: bool = False) -> Any:
    try:
        from fastapi import (Depends, FastAPI, Header, HTTPException,
                             WebSocket, WebSocketDisconnect)
    except ImportError as exc:  # pragma: no cover - depends on extras
        raise ConfigurationError(
            "the API server requires the 'server' extra: "
            "pip install agentum[server]") from exc

    app = FastAPI(title="Agentum", version="0.1.0")
    run_log: list[dict[str, Any]] = []

    def auth(x_api_key: str | None = Header(default=None)) -> str:
        if not require_auth:
            return "anonymous"
        if not x_api_key:
            raise HTTPException(401, "missing X-API-Key")
        try:
            principal = platform.authenticator.authenticate(x_api_key)
        except Exception:
            raise HTTPException(401, "invalid API key")
        if not platform.rate_limiter.try_acquire(principal.id):
            raise HTTPException(429, "rate limit exceeded")
        return principal.id

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": "0.1.0"}

    @app.get("/v1/agents")
    def list_agents(principal: str = Depends(auth)) -> list[dict[str, str]]:
        return [{"name": name,
                 "description": platform.agents.get(name).description}
                for name in platform.agents.names()]

    @app.post("/v1/agents/{name}/runs")
    async def run_agent(name: str, body: dict[str, Any],
                        principal: str = Depends(auth)) -> dict[str, Any]:
        goal = body.get("goal", "")
        if not goal:
            raise HTTPException(422, "body must include 'goal'")
        try:
            agent = platform.agents.get(name)
        except Exception:
            raise HTTPException(404, f"no agent '{name}'")
        result = await asyncio.to_thread(agent.run, goal)
        summary = {
            "run_id": result.run_id, "status": result.status.value,
            "output": result.output, "iterations": result.iterations,
            "confidence": result.confidence, "error": result.error,
            "usage": {"input_tokens": result.usage.input_tokens,
                      "output_tokens": result.usage.output_tokens},
            "agent": name, "principal": principal,
        }
        run_log.append(summary)
        return summary

    @app.get("/v1/runs")
    def list_runs(principal: str = Depends(auth)) -> list[dict[str, Any]]:
        return run_log[-100:]

    @app.get("/v1/approvals")
    def pending_approvals(principal: str = Depends(auth)) -> list[dict[str, Any]]:
        return [{"id": r.id, "action": r.action, "risk": r.risk,
                 "requested_by": r.requested_by, "payload": r.payload}
                for r in platform.approvals.pending()]

    @app.post("/v1/approvals/{approval_id}")
    def decide(approval_id: str, body: dict[str, Any],
               principal: str = Depends(auth)) -> dict[str, str]:
        from ..hitl.approvals import Decision
        decision = body.get("decision", "")
        if decision not in (Decision.APPROVED.value, Decision.REJECTED.value):
            raise HTTPException(422, "decision must be 'approved' or 'rejected'")
        platform.approvals.decide(approval_id, Decision(decision),
                                  decided_by=principal,
                                  note=body.get("note", ""))
        return {"id": approval_id, "decision": decision}

    @app.get("/v1/metrics")
    def metrics(principal: str = Depends(auth)) -> dict[str, Any]:
        return platform.costs.report()

    @app.get("/v1/traces/{trace_id}")
    def trace(trace_id: str, principal: str = Depends(auth)) -> list[dict[str, Any]]:
        return platform.tracer.timeline(trace_id)

    @app.post("/v1/webhooks/{topic}")
    def webhook(topic: str, body: dict[str, Any]) -> dict[str, str]:
        event = platform.bus.publish(f"webhook.{topic}", body, source="webhook")
        return {"event_id": event.id}

    @app.websocket("/v1/events")
    async def events(ws: WebSocket) -> None:  # pragma: no cover - needs server
        await ws.accept()
        topic = ws.query_params.get("topic", "*")
        loop = asyncio.get_event_loop()
        queue: asyncio.Queue = asyncio.Queue()
        unsubscribe = platform.bus.subscribe(
            topic, lambda e: loop.call_soon_threadsafe(
                queue.put_nowait, {"topic": e.topic, "data": e.data,
                                   "source": e.source, "ts": e.timestamp}))
        try:
            while True:
                event = await queue.get()
                await ws.send_text(json.dumps(event, default=str))
        except WebSocketDisconnect:
            pass
        finally:
            unsubscribe()

    return app
