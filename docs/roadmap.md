# Roadmap

The foundation ships with the core engine, workflow, planning, memory,
multi-agent, tools, HITL, observability, security, scheduling, data,
enterprise, and deployment layers implemented and tested. The items below
are the next build-outs, in rough priority order. Each lists the seam it
plugs into so the work is additive, not structural.

## Near term

1. **Production storage backends** — implement `MemoryStore` (pgvector),
   `KVStore` (Redis), `DocumentStore` (Postgres JSONB), `BlobStore` (S3),
   `Checkpointer` (Postgres). Seam: `agentum.data`, `agentum.memory`,
   `agentum.workflow.state`.
2. **Real embedding models** — `Embedder` implementations for hosted
   embedding APIs and local sentence-transformers. Seam:
   `memory/vector.py`.
3. **Streaming end-to-end** — token streaming from providers through the
   agent loop onto the WS event stream. Seam: `ModelProvider.stream`,
   `server/api.py`.
4. **Vision/multimodal message content** — extend `Message` with typed
   content blocks (image/audio) and map them in the provider adapters.
5. **Container-level tool sandboxing** — a `ToolExecutor` variant running
   `exec.*` tools in ephemeral containers (gVisor/Firecracker-ready).
   Seam: `tools/registry.py` `_invoke`.

## Mid term

6. **Dashboard UI** — web app over the existing REST/WS endpoints:
   live run monitor, trace timelines, approval inbox, cost dashboards,
   workflow visualizer. The API contract is already in place.
7. **JS/TS client SDKs** — generated from the REST/WS surface.
8. **Knowledge graph** — entity/relation extraction on ingestion; graph
   store behind a `GraphStore` ABC in `agentum.data`; hybrid graph+vector
   retrieval in `KnowledgeBase`.
9. **Distributed execution** — queue-backed run workers (bus → broker
   adapter), horizontal agent pools, multi-region failover playbooks.
10. **OpenTelemetry export** — mirror `Tracer` spans to OTLP; Prometheus
    metrics endpoint. Seam: `observability/tracing.py`.

## Longer term

11. **Strategy optimization / experience-driven improvement** — mine
    episodic memory for successful procedures, promote them to
    `MemoryKind.PROCEDURE`, and A/B alternative plans (multi-objective
    scoring: quality, cost, latency).
12. **Autonomous research & experimentation loops** — planner +
    hypothesis generation (`reasoning.hypothesize`) + evaluator agents in
    a bounded workflow template.
13. **Automatic workflow optimization** — replay traces to detect
    bottlenecks; suggest parallelization and model-tier downgrades.
14. **Enterprise IdP integration** — SAML/OIDC at the server layer mapped
    to the existing domain→org SSO resolution; SCIM provisioning into
    `TenantDirectory`.
15. **Marketplace of plugins** — signed plugin packages (browser
    automation, email/calendar/CRM, git, cloud providers, media
    generation) with permission manifests enforced by `PolicyEngine`.
