# Agentum Architecture

## Design principles

1. **Dependency-free core.** Every module under `src/agentum` imports only
   the standard library. Vendor SDKs (`anthropic`, `openai`), the API
   server (`fastapi`), and numeric acceleration are optional extras behind
   guarded imports. Consequences: the platform is testable in CI without
   keys or network, embeddable anywhere Python runs, and free of
   dependency-resolution churn.

2. **One shared vocabulary.** `core/types.py` defines `Message`,
   `ToolCall`, `ToolResult`, `Usage`, `RunResult`. Every subsystem speaks
   these types, so components compose without adapters.

3. **Everything is observable by construction.** Subsystems receive the
   shared `EventBus` and `Tracer` from the `Platform` composition root.
   Agent iterations, tool executions, workflow nodes, approvals, schedule
   firings, and plugin loads all emit events; UIs and integrations
   subscribe rather than poll.

4. **Interfaces where scale-out happens.** `MemoryStore`, `KVStore`,
   `DocumentStore`, `BlobStore`, `Checkpointer`, `ModelProvider`,
   `Embedder`, and `Trigger` are the seams where production backends
   (pgvector, Redis, S3, Postgres, hosted models) replace the bundled
   in-memory/SQLite/local-file implementations without touching callers.

5. **Safety is layered, not sprinkled.** A tool call passes through, in
   order: registry lookup → permission grant check (`ToolExecutor`) →
   argument validation → danger/approval gate (HITL queue) → optional
   dry-run → timeout-bounded invocation → audit event. Policy decisions
   (`PolicyEngine`) and RBAC sit above this for org-level governance.

## The agent loop (core/agent.py)

```
run(goal)
 ├─ recall long-term memories relevant to the goal (automatic recall)
 ├─ loop:
 │   ├─ budget check (iterations / tokens / cost / wall-clock)
 │   ├─ early-stop condition hook
 │   ├─ model call (with retry/backoff; router may fall back providers)
 │   ├─ if tool calls: execute in parallel, feed results back, continue
 │   └─ else: candidate final answer
 │       └─ optional reflection: model self-critiques; REVISE loops back
 │          with the critique, ACCEPT carries a confidence score
 └─ finish: publish events, record episodic memory, return RunResult
```

Confidence comes from the reflection verdict when enabled, otherwise from
a heuristic over tool-error rate and budget pressure. Progress estimation
(`AgentRunContext.progress`) is the max consumption ratio across all
budgets — usable for live progress bars via the `agent.iteration` event.

## Workflow engine (workflow/)

The `Graph` builder supports DAGs, cycles (bounded by `max_steps`),
conditional routers, parallel fan-out/join, nested subgraphs (a compiled
workflow mounts as a node), and interrupt points. State is a plain dict;
nodes return partial updates that merge immutably (`{**state, **updates}`).

Every step checkpoints through a `Checkpointer` (deep-copied snapshots;
SQLite subclass for durability). This yields pause/resume (including
resume-after-crash), rollback to any checkpoint, state history, and
`Checkpointer.diff` for state comparison. Human-in-the-loop is a
first-class workflow feature: nodes marked `interrupt_before` (or raising
`Interrupt`) pause the run; `resume(...)` accepts human state edits and an
approve/skip decision.

Workflow versioning is by construction: graphs are cheap immutable
builders — keep multiple versions registered side by side and route new
runs to the version you want; in-flight runs keep the compiled object they
started with. Templates are ordinary functions returning `Graph`.

## Multi-agent model (agents/)

Two orchestration styles cover the practical spectrum:

- **Hierarchical** (`Supervisor`): an `LLMPlanner` decomposes the goal
  into a dependency-ordered `Plan`; each ready task is routed to the
  worker whose description best matches (model-selected), results
  accumulate in a `SharedWorkspace` and feed later tasks; failures trigger
  bounded replanning.
- **Peer** (`GroupChat`): agents converse in rounds over a shared
  transcript (round-robin or model-selected speaker) until a termination
  phrase.

Cross-cutting utilities: `handoff` (transfer with context), `vote`
(consensus), `debate` (pro/con with judge arbitration), and
`AgentRegistry` factories for dynamic spawn/retire of temporary
specialists.

## Model management (models/)

`ModelProvider.complete(ModelRequest) -> ModelResponse` is the only
contract. `ModelRouter` is itself a provider, so agents can hold a router
transparently; it ranks candidates by policy (quality/cost/latency/local),
pins via request metadata, falls back down the chain on retryable errors,
and offers majority-vote ensembles. Cost accounting uses per-provider
`ModelInfo` pricing and flows into the shared `CostTracker`, which
enforces platform budgets.

Local models ride the OpenAI-compatible adapter (`base_url=` for vLLM,
Ollama, LM Studio). Fine-tuned models are just model names on an adapter.

## Memory (memory/)

Three tiers behind `MemoryManager`:

- short-term `ConversationMemory` with automatic overflow compression
  (summarizer callback — wire it to a model for semantic summaries);
- `Scratchpad` working memory (notes + named values);
- long-term `MemoryStore` with typed items (semantic, episodic,
  preference, procedure, goal, project), hybrid vector+keyword search,
  metadata filtering, and importance weighting.

The default `HashingEmbedder` (hashed n-grams, cosine) is deterministic
and offline; production swaps in a real embedding model via the
`Embedder` protocol. `context_for(goal)` performs automatic recall:
relevant memories and the scratchpad are prepended to every model call.

## Security & enterprise (security/, enterprise/)

Identity (`Principal`) → RBAC (wildcard permission grants) → policy
(`PolicyEngine`, ordered allow/deny rules with conditions) → audit
(`AuditLog`, hash-chained JSONL, tamper-evident via `verify_chain`).
API keys are stored hashed and compared in constant time. Secrets resolve
vault-first then environment. Tenancy is orgs → workspaces → members with
`QuotaManager` (windowed run/token/cost quotas) and a token-bucket
`RateLimiter`; SSO integrates by domain → organization mapping at the
authentication edge.

## Deployment topology

Single process: `Platform` + `agentum serve` (FastAPI/uvicorn). The image
in `Dockerfile` is stateless — durable state lives behind the storage
interfaces — so the Kubernetes manifests scale it horizontally with an
HPA; sticky state (checkpoints, memory) should point at shared backends in
multi-replica deployments. Serverless/edge use the same package: the core
has no daemon requirements, and a handler can build a `Platform` per
invocation with SQLite/object-store persistence.

## Extension points

| Seam | How |
|---|---|
| New tool | `@tool` decorator; register on the platform or ship in a `Plugin` |
| New model backend | subclass `ModelProvider` |
| Cross-cutting model behavior | `ModelMiddleware` (guardrails, caching, logging) |
| Custom planner | any object with `plan(goal) -> Plan` / `replan(plan, reason)` |
| Custom memory | implement `MemoryStore` (and optionally `Embedder`) |
| Durable state | subclass `Checkpointer` / implement data-layer ABCs |
| Lifecycle hooks | `HookManager.on("before_run", ...)` etc. |
| Event listeners | `bus.subscribe("agent.*", handler)` |
