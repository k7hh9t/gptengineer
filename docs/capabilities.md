# Capability Matrix

The specification's 24 areas mapped to modules. Status legend:
**✅ implemented** (working code + tests), **🧩 interface** (contract in
place; production backend plugs in), **🔌 extra/plugin** (via optional
dependency or the plugin system), **🗺 roadmap** (design documented, not
yet built — see [roadmap.md](roadmap.md)).

## 1. Core Agent Engine — `agentum.core`
| Capability | Status | Where |
|---|---|---|
| Autonomous execution loop | ✅ | `core/agent.py` `Agent.run` |
| Goal-oriented planning / task decomposition | ✅ | `planning/planner.py` |
| Dynamic replanning | ✅ | `LLMPlanner.replan`, `Supervisor` |
| Reflection & self-critique | ✅ | `AgentConfig.reflection`, `_reflect` |
| Recursive execution | ✅ | subgraphs; agents callable as tools via `@tool` |
| Retry and recovery | ✅ | `resilience/retry.py`, wired into model calls |
| Confidence scoring | ✅ | reflection verdict + heuristic |
| Progress estimation | ✅ | `AgentRunContext.progress`, `agent.iteration` events |
| Completion detection / early stopping | ✅ | final-answer detection, `stop_condition` |
| Branching execution | ✅ | conditional edges; `Session.branch` |
| Parallel execution | ✅ | parallel tool calls; graph fan-out |
| Event-driven execution | ✅ | `Scheduler.on_event` + `EventBus` |
| Scheduled execution / long-running workflows | ✅ | `scheduling/`, durable checkpoints |

## 2. Workflow Engine — `agentum.workflow`
Directed graphs, DAGs, cyclic graphs (bounded), conditional routing,
dynamic graph creation (builders are plain Python), nested workflows /
subgraphs ✅. Templates & versioning ✅ by construction (factory functions;
side-by-side compiled versions). Global/local/shared state ✅ (state dict,
per-branch copies, `SharedWorkspace`). Immutable checkpoints, rollback,
resume after interruption, incremental updates, state history, state
comparison ✅ (`state.py`, `Checkpointer.diff`).

## 3. Planning System — `agentum.planning`
High-level planner ✅ (`LLMPlanner`), tactical planning ✅ (per-iteration
tool choice in the agent loop), tool planner ✅ (model-driven function
calling), multi-step planning, adaptive replanning, goal prioritization
(task `priority`), dependency resolution (`ready_tasks` topological
ordering), constraint management (constraints threaded into prompts),
cost-/time-aware planning ✅ (task estimates + `total_estimates`),
resource-aware planning ✅ (budgets: tokens, cost, wall-clock).

## 4. Memory System — `agentum.memory`
Conversation history, working memory, scratchpad, active context ✅.
Persistent memory ✅ (`SQLiteMemory`), semantic/episodic/preferences/
learned behaviors (procedures)/historical actions/project memory ✅ (typed
`MemoryKind`s; episodes recorded automatically per run). Vector search,
hybrid search, metadata filtering, similarity search ✅; context
compression ✅ (`ConversationMemory.compress`); automatic recall ✅
(`MemoryManager.context_for`). Hosted vector DBs 🧩 via `MemoryStore`.

## 5. Multi-Agent System — `agentum.agents`
Specialized/hierarchical/supervisor/worker/expert agents ✅, peer
collaboration & swarm ✅ (`GroupChat`), delegation ✅ (`Supervisor`),
handoffs ✅, negotiation/debate/arbitration ✅ (`debate`), voting &
consensus ✅ (`vote`), temporary agents, dynamic creation, retirement ✅
(`AgentRegistry` factories/spawn/retire).

## 6. Tool System — `agentum.tools`
Discovery (list/search), metadata, permissions, versioning ✅. Function
calling ✅; shell & Python execution, file manipulation, HTTP ✅
(built-ins, permission-gated); API calls/web search/DB queries ✅ pattern
(HTTP + document store tools) with vendor variants as plugins 🔌;
image/audio/video generation, browser automation, email, calendar, CRM,
git, cloud services 🔌 plugin surface (`plugins/`). Validation, permission
prompts (HITL), dry-run, timeouts ✅; sandboxing ✅ subprocess-level, 🧩
container-level; rollback ✅ (`ApprovalQueue.register_undo`).

## 7. Human-in-the-Loop — `agentum.hitl`
Approval checkpoints ✅ (queue + workflow interrupts + dangerous-tool
gate), manual editing ✅ (`resume(state_updates=...)`, `edited_payload`),
interruption/takeover ✅, suggested actions & review queue ✅
(`pending()`), live supervision ✅ (bus events / WS stream), escalation ✅,
explain decisions ✅, undo ✅.

## 8. Conversation Engine — `agentum.conversation`
Multi-turn context, session persistence, personas, role switching,
branching, summarization, compression ✅. Context switching ✅ (multiple
sessions per agent name). Multi-language ✅ (persona `language`).

## 9. Reasoning System — `agentum.reasoning`
Chain-of-thought abstraction, reflection/self-evaluation, verification,
multi-path reasoning (self-consistency), tree search, hypothesis
generation, evidence gathering, error correction ✅; debate ✅ (in
`agents`).

## 10. Model Management — `agentum.models`
Multiple providers ✅ (Anthropic, OpenAI-compatible, mock), dynamic
selection ✅ (router policies), cost/latency/quality optimization ✅,
automatic fallback ✅, ensembles ✅, local models ✅ (OpenAI-compatible
`base_url`), cloud & fine-tuned models ✅ (model-name passthrough).

## 11. Observability — `agentum.observability`
Live tracing (bus-mirrored spans), execution timeline, state visualization
(`render_state`, checkpoint history), token usage, cost tracking, latency
metrics, tool metrics (`tool.executed` events), error reporting (span
status + events), replay ✅ (`bus.replay`, `Tracer.timeline`). Dashboard
UI 🗺 (API endpoints `/v1/metrics`, `/v1/traces` are in place).

## 12. Security — `agentum.security`
AuthN (API keys, hashed, constant-time), authZ + RBAC (wildcards), secret
management/key vault (env + vault interface), audit logs (hash-chained),
policy enforcement ✅. Sandboxed execution ✅ subprocess / 🧩 container.
Encryption 🧩 (at-rest via backend stores; TLS at the ingress). Compliance
support ✅ policy + audit primitives.

## 13. Error Handling — `agentum.resilience`
Automatic retries, exponential backoff (+jitter), alternative strategies
(`with_fallbacks`, router fallback), circuit breakers, exception routing
(typed error hierarchy), partial completion (failed runs return partial
output; supervisor summarizes done tasks), graceful degradation, failure
notifications ✅ (`schedule.job.failed`, `agent.run.finished` events).

## 14. Scheduling — `agentum.scheduling`
Cron ✅ (5-field parser), event triggers ✅, webhooks ✅ (`POST
/v1/webhooks/{topic}` → bus), queue processing ✅ (bus + mailboxes),
delayed execution ✅ (`OnceTrigger`), recurring workflows ✅, dependency
scheduling ✅ (`depends_on`), calendar scheduling ✅ (run-at datetimes).

## 15. Communication — `agentum.comms`
Agent-to-agent messaging (mailboxes), pub/sub, event bus, shared
workspace, broadcast, private messaging ✅. Streaming responses ✅
(`ModelProvider.stream`) & live updates ✅ (WS `/v1/events`).

## 16. Data Layer — `agentum.data`
SQL ✅ (SQLite backends), NoSQL/document ✅ (`DocumentStore`), vector ✅
(memory layer), object storage ✅ (`BlobStore` + local), cache ✅
(`MemoryKV` with TTL), local files ✅. Graph databases 🧩 (knowledge-graph
roadmap), cloud storage 🧩 (implement `BlobStore`).

## 17. Knowledge Management — `agentum.knowledge`
RAG, document ingestion (file/directory), chunking, embeddings, citation
generation, versioned knowledge (content hashing), incremental indexing ✅.
Knowledge graph 🗺.

## 18. Development Tools
SDK ✅ (this package), CLI ✅, REST API ✅, WebSocket API ✅, Python API ✅,
unit/integration testing ✅ (60+ tests), mock tools & models ✅, debug mode
✅ (tracer + event replay), local simulator ✅ (`agentum simulate`).
JavaScript/TypeScript client SDKs 🗺 (REST/WS surface is the contract).

## 19. Deployment
Docker ✅, Kubernetes ✅ (Deployment/Service/HPA), local ✅. Serverless/
edge ✅ pattern (stateless core, per-invocation platform). Cloud,
multi-region, HA 🧩 — stateless app tier scales horizontally; point the
storage interfaces at managed backends.

## 20. Extensibility — `agentum.plugins`
Plugin architecture, custom tools/planners/memories/models, middleware,
hooks, event listeners, third-party integrations ✅ (seams documented in
architecture.md).

## 21. User Experience
Notification center ✅ (bus), history browser ✅ (checkpoints, sessions,
`/v1/runs`), prompt editor & configuration manager ✅ (personas,
`AgentConfig`, platform settings). Interactive dashboard, agent
visualization, workflow editor, drag-and-drop builder, live monitor UI 🗺
— all required data feeds (events, traces, metrics, approvals) are already
exposed over REST/WS.

## 22. Enterprise Features — `agentum.enterprise`
Multi-tenant orgs, team workspaces, organization management, usage quotas,
cost controls (platform budgets + quota manager), API rate limiting ✅.
Billing integration ✅ hook (`billing_ref` + usage reports), enterprise
SSO ✅ domain→org mapping (IdP integration 🧩), governance ✅ (RBAC +
policy + audit), SLA monitoring ✅ primitives (latency metrics, error
counts) with alerting 🗺.

## 23. AI Capabilities
Text generation, structured output/JSON mode, function calling, tool
reasoning, code generation & execution ✅. Image understanding ✅ (provider
`supports_vision` flag; content-block plumbing 🧩). Image/audio/video
generation, speech recognition/synthesis, OCR, video understanding 🔌
plugin tools over provider APIs.

## 24. Advanced Agent Intelligence
Goal memory ✅ (`MemoryKind.GOAL`), experience replay ✅ (episodic memory +
`bus.replay`), adaptive learning & learned behaviors ✅ substrate
(procedure memories recalled into context), task prioritization ✅,
resource optimization ✅ (budgets + router policies), confidence
estimation ✅, self-healing ✅ (retry, fallback, replan-on-failure).
Strategy optimization, autonomous research/experimentation loops,
automatic workflow optimization, multi-objective optimization 🗺 — built
from existing pieces (planner + episodic memory + evaluators); see
roadmap.
