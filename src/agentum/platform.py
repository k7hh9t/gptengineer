"""Platform: the composition root that wires every subsystem together.

Construct one ``Platform`` per process; it owns the shared event bus,
tracer, cost tracker, tool registry, approval queue, scheduler, security
services, and the agent registry. Convenience builders create agents that
are pre-wired into all of it.

    from agentum import Platform, tool
    from agentum.models.mock import MockProvider

    platform = Platform()
    agent = platform.create_agent("assistant", model=MockProvider())
    result = agent.run("Say hello")
"""
from __future__ import annotations

from typing import Any

from .agents.team import AgentRegistry, GroupChat, Supervisor
from .comms.bus import EventBus, Mailbox, SharedWorkspace
from .core.agent import Agent, AgentConfig
from .enterprise.tenancy import QuotaManager, RateLimiter, TenantDirectory
from .hitl.approvals import ApprovalQueue
from .memory.manager import MemoryManager
from .models.base import ModelProvider
from .models.router import ModelRouter, RoutingPolicy
from .observability.tracing import CostTracker, Tracer
from .plugins.plugin import HookManager, Plugin, PluginManager
from .scheduling.scheduler import Scheduler
from .security.security import (ApiKeyAuthenticator, AuditLog, PolicyEngine,
                                RBAC, SecretVault)
from .tools.registry import ToolExecutor, ToolRegistry
from .tools.tool import Tool


class Platform:
    def __init__(self, *, budget_usd: float | None = None,
                 auto_approve_risk: str | None = "low",
                 rate_per_s: float = 10.0, burst: int = 20,
                 audit_path: str | None = None,
                 settings: dict[str, Any] | None = None):
        # Shared infrastructure
        self.bus = EventBus()
        self.tracer = Tracer(bus=self.bus)
        self.costs = CostTracker(budget_usd=budget_usd)
        self.tools = ToolRegistry()
        self.approvals = ApprovalQueue(bus=self.bus,
                                       auto_approve_risk=auto_approve_risk)
        self.scheduler = Scheduler(bus=self.bus)
        self.workspace = SharedWorkspace(bus=self.bus)
        self.mailbox = Mailbox(bus=self.bus)
        self.hooks = HookManager()

        # Security & governance
        self.rbac = RBAC()
        self.secrets = SecretVault()
        self.audit = AuditLog(path=audit_path)
        self.policy = PolicyEngine(audit=self.audit)
        self.authenticator = ApiKeyAuthenticator()
        self.rate_limiter = RateLimiter(rate_per_s=rate_per_s, burst=burst)
        self.tenants = TenantDirectory()
        self.quotas = QuotaManager()

        # Models & agents
        self.router = ModelRouter(policy=RoutingPolicy.QUALITY)
        self.agents = AgentRegistry(bus=self.bus)
        self.plugins = PluginManager(self.tools, self.bus, settings=settings)

    # -- models --------------------------------------------------------------
    def add_model(self, provider: ModelProvider) -> None:
        self.router.register(provider)

    # -- tools -----------------------------------------------------------------
    def add_tool(self, tool: Tool) -> None:
        self.tools.register(tool)

    def add_plugin(self, plugin: Plugin) -> None:
        self.plugins.load(plugin)

    # -- agents ------------------------------------------------------------
    def create_agent(self, name: str, *, model: ModelProvider | None = None,
                     tools: list[Tool] | None = None,
                     config: AgentConfig | None = None,
                     memory: MemoryManager | None = None,
                     granted_permissions: set[str] | None = None,
                     use_approvals: bool = True,
                     description: str = "") -> Agent:
        """Create an agent wired into the platform's shared services.

        By default the agent sees the platform-wide tool registry plus any
        ``tools`` passed here, and dangerous tools route through the
        platform approval queue.
        """
        registry = self.tools
        if tools:
            registry = ToolRegistry(self.tools.list() + tools)
        executor = ToolExecutor(
            registry, bus=self.bus,
            granted_permissions=granted_permissions,
            approval_hook=self.approvals.as_tool_hook() if use_approvals else None)
        agent = Agent(
            name=name,
            model=model or self.router,
            tools=registry,
            memory=memory,
            config=config,
            bus=self.bus,
            tracer=self.tracer,
            costs=self.costs,
            executor=executor,
            description=description,
        )
        self.agents.add(agent)
        self.audit.record("platform", "agent.created", resource=name)
        return agent

    def supervisor(self, model: ModelProvider | None = None,
                   **kw: Any) -> Supervisor:
        return Supervisor(model or self.router, self.agents, **kw)

    def group_chat(self, agent_names: list[str], **kw: Any) -> GroupChat:
        return GroupChat([self.agents.get(n) for n in agent_names], **kw)

    # -- lifecycle -----------------------------------------------------------
    def start(self) -> None:
        self.scheduler.start()
        self.bus.publish("platform.started", {})

    def shutdown(self) -> None:
        self.scheduler.stop()
        self.bus.publish("platform.stopped", {})
