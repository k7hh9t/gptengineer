# Agentum

**An enterprise-grade agent platform**: autonomous planning, multi-agent
collaboration, persistent memory, tool orchestration, human oversight, and
production-scale deployment — one coherent foundation combining the
strengths of graph-workflow engines (LangGraph), agent SDKs (OpenAI Agents
SDK), and conversational multi-agent frameworks (AutoGen).

- **Dependency-free core.** Everything in `src/agentum` runs on the Python
  standard library. Providers, the API server, and vector math are opt-in
  extras — the whole platform (and its test suite) runs offline against the
  built-in mock model.
- **One composition root.** A `Platform` wires the event bus, tracing, cost
  tracking, tools, approvals, scheduling, security, and tenancy into every
  agent you create.
- **Production posture from day one.** RBAC, hash-chained audit logs,
  policy enforcement, quotas, rate limiting, Docker/Kubernetes manifests,
  and CI are part of the foundation, not an afterthought.

## Quickstart

```bash
pip install -e ".[dev]"          # core + test tooling (no API keys needed)
pytest                            # full suite runs on the mock model
agentum simulate "add 2 and 2"    # local simulator
ANTHROPIC_API_KEY=... agentum run "summarize this repo" --reflect
agentum serve --port 8000         # REST + WebSocket API (pip install ".[server]")
```

```python
from agentum import Platform, tool
from agentum.models.providers import AnthropicProvider

@tool(permissions=["net"])
def web_search(query: str, limit: int = 5) -> list[str]:
    """Search the web."""
    ...

platform = Platform(budget_usd=5.0, auto_approve_risk="low")
platform.add_model(AnthropicProvider(model="claude-sonnet-5"))

agent = platform.create_agent("researcher", tools=[web_search])
result = agent.run("What changed in the EU AI Act this year?")
print(result.output, result.confidence, result.usage.total_tokens)
```

### Graph workflows

```python
from agentum import Graph, START, END

graph = (Graph("review-pipeline")
         .add_node("draft", draft_fn)
         .add_node("publish", publish_fn, interrupt_before=True)  # human gate
         .add_edge(START, "draft").add_edge("draft", "publish")
         .add_edge("publish", END))

wf = graph.compile(checkpointer=checkpointer)
paused = wf.invoke({"topic": "Q3 report"})            # pauses before publish
wf.resume(paused.workflow_id, state_updates={...})     # human edits, approves
```

### Multi-agent orchestration

```python
platform.create_agent("researcher", description="expert at research")
platform.create_agent("writer", description="expert at writing")
result = platform.supervisor().run("produce a market analysis")  # plan + delegate

chat = platform.group_chat(["researcher", "writer"])              # peer swarm
chat.run("agree on the report structure")
```

## Architecture

```
Platform (composition root)
├── core          agent loop: act → tools → observe → reflect → finish
├── workflow      graph engine: DAGs, cycles, conditional routing, subgraphs,
│                 checkpoints, interrupt/resume, parallel fan-out
├── planning      LLM planner: decomposition, dependencies, replanning
├── memory        conversation buffer + scratchpad + vector long-term
│                 (semantic/episodic/preferences), SQLite persistence
├── agents        registry, supervisor/worker, group chat, handoffs,
│                 voting, debate, dynamic spawn/retire
├── tools         @tool decorator, registry (versions/permissions),
│                 executor (validation, approvals, dry-run, timeouts)
├── hitl          approval queue, review, escalation, undo
├── conversation  sessions, personas, branching, persistence
├── reasoning     CoT, self-consistency, verification, tree search
├── models        provider abstraction, Anthropic/OpenAI adapters, mock,
│                 router (cost/latency/quality policies, fallback, ensemble)
├── knowledge     ingestion, chunking, RAG with citations, incremental index
├── observability tracing spans, timelines, token/cost accounting
├── security      RBAC, API keys, secrets, hash-chained audit log, policies
├── resilience    retry/backoff, circuit breakers, fallback chains
├── scheduling    cron, intervals, one-shots, event triggers, dependencies
├── comms         event bus (wildcard pub/sub), shared workspace, mailboxes
├── data          KV / document / blob store interfaces + local backends
├── enterprise    orgs, workspaces, quotas, rate limiting, SSO domain mapping
├── plugins       plugin manager, lifecycle hooks, model middleware
├── server        FastAPI REST + WebSocket event stream (optional extra)
└── cli           run / simulate / tools / serve
```

See [docs/architecture.md](docs/architecture.md) for design decisions and
[docs/capabilities.md](docs/capabilities.md) for the full capability matrix
mapping the specification's 24 areas (220+ capabilities) to modules and
their implementation status.

## Deployment

- `Dockerfile` — slim production image running `agentum serve`
- `docker-compose.yml` — local stack
- `deploy/kubernetes/` — Deployment (with probes, resource limits), Service,
  and HorizontalPodAutoscaler manifests

## Development

```bash
pip install -e ".[dev]"
pytest                # 60+ tests, no network required
ruff check src tests  # lint
```

The `examples/` directory contains runnable walkthroughs (all work offline
on the mock model): the agent loop, graph workflows with human approval,
supervisor-based multi-agent delegation, and a RAG pipeline.
