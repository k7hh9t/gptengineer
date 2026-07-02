"""The core agent engine: an autonomous plan/act/observe/reflect loop.

An Agent binds a model (or router), a tool registry, and a memory manager,
then iterates: call the model, execute any requested tools (in parallel),
feed results back, reflect/self-critique when configured, and stop on
completion, budget exhaustion, an early-stop condition, or iteration limit.

Every run is traced, cost-accounted, event-published, and recorded into
episodic memory, so the surrounding platform (observability, HITL,
multi-agent orchestration) composes around this one loop.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

from ..comms.bus import EventBus
from ..core.errors import BudgetExceededError, ModelError
from ..core.types import Message, RunResult, RunStatus, Usage, new_id
from ..memory.manager import MemoryManager
from ..models.base import ModelProvider, ModelRequest, ModelResponse
from ..observability.tracing import CostTracker, Tracer
from ..resilience.retry import RetryPolicy, retry
from ..tools.registry import ToolExecutor, ToolRegistry
from ..tools.tool import Tool

StopCondition = Callable[["AgentRunContext"], bool]


@dataclass
class Budget:
    """Hard limits for a single run."""

    max_iterations: int = 25
    max_tokens: int | None = None
    max_cost_usd: float | None = None
    max_seconds: float | None = None


@dataclass
class AgentConfig:
    system_prompt: str = ("You are a capable autonomous agent. Work toward the "
                          "user's goal step by step, using tools when helpful. "
                          "When the goal is achieved, reply with the final answer.")
    temperature: float = 0.7
    max_response_tokens: int = 4096
    reflection: bool = False          # self-critique candidate final answers
    max_reflections: int = 2
    parallel_tools: bool = True
    retry_policy: RetryPolicy = field(default_factory=lambda: RetryPolicy(
        max_attempts=3, base_delay_s=0.5))
    budget: Budget = field(default_factory=Budget)


@dataclass
class AgentRunContext:
    """Live state of a run, visible to stop conditions and hooks."""

    run_id: str
    goal: str
    iteration: int = 0
    usage: Usage = field(default_factory=Usage)
    cost_usd: float = 0.0
    started_at: float = field(default_factory=time.monotonic)
    tool_errors: int = 0
    tool_calls: int = 0
    last_response: ModelResponse | None = None

    @property
    def elapsed_s(self) -> float:
        return time.monotonic() - self.started_at

    def progress(self, budget: Budget) -> float:
        """Estimate of budget consumed (0..1), the max across all limits."""
        ratios = [self.iteration / budget.max_iterations]
        if budget.max_tokens:
            ratios.append(self.usage.total_tokens / budget.max_tokens)
        if budget.max_cost_usd:
            ratios.append(self.cost_usd / budget.max_cost_usd)
        if budget.max_seconds:
            ratios.append(self.elapsed_s / budget.max_seconds)
        return min(1.0, max(ratios))


REFLECTION_PROMPT = (
    "Critique the draft answer above against the original goal. "
    "If it fully and correctly achieves the goal, reply exactly:\n"
    "VERDICT: ACCEPT <confidence 0-100>\n"
    "Otherwise reply with:\nVERDICT: REVISE\nfollowed by what is missing or wrong."
)


class Agent:
    def __init__(self, name: str, model: ModelProvider, *,
                 tools: ToolRegistry | list[Tool] | None = None,
                 memory: MemoryManager | None = None,
                 config: AgentConfig | None = None,
                 bus: EventBus | None = None,
                 tracer: Tracer | None = None,
                 costs: CostTracker | None = None,
                 executor: ToolExecutor | None = None,
                 stop_condition: StopCondition | None = None,
                 description: str = ""):
        self.name = name
        self.description = description or f"Agent '{name}'"
        self.model = model
        self.config = config or AgentConfig()
        self.memory = memory or MemoryManager()
        self.bus = bus or EventBus()
        self.tracer = tracer or Tracer(bus=self.bus)
        self.costs = costs or CostTracker()
        self.stop_condition = stop_condition
        if isinstance(tools, ToolRegistry):
            self.registry = tools
        else:
            self.registry = ToolRegistry(tools or [])
        self.executor = executor or ToolExecutor(self.registry, bus=self.bus)

    # ------------------------------------------------------------------
    def run(self, goal: str, *, run_id: str | None = None,
            extra_context: list[Message] | None = None) -> RunResult:
        ctx = AgentRunContext(run_id=run_id or new_id("run"), goal=goal)
        self.bus.publish("agent.run.started",
                         {"agent": self.name, "run_id": ctx.run_id, "goal": goal},
                         source=self.name)
        self.memory.conversation.add(Message.user(goal))
        reflections = 0
        result: RunResult

        with self.tracer.span(f"agent:{self.name}", kind="agent",
                              trace_id=ctx.run_id, goal=goal):
            try:
                while True:
                    self._check_budget(ctx)
                    if self.stop_condition and self.stop_condition(ctx):
                        result = self._finish(ctx, RunStatus.CANCELLED,
                                              error="early stop condition met")
                        break
                    ctx.iteration += 1
                    response = self._call_model(ctx, extra_context)
                    if response.wants_tools:
                        self._run_tools(ctx, response)
                        continue
                    # Candidate final answer: optionally reflect before accepting.
                    if (self.config.reflection
                            and reflections < self.config.max_reflections):
                        reflections += 1
                        verdict, confidence, critique = self._reflect(ctx, response)
                        if verdict == "REVISE":
                            self.memory.conversation.add(Message.user(
                                f"Reviewer feedback — revise your answer:\n{critique}"))
                            continue
                        ctx.last_response = response
                        result = self._finish(ctx, RunStatus.COMPLETED,
                                              output=response.text,
                                              confidence=confidence)
                        break
                    result = self._finish(ctx, RunStatus.COMPLETED,
                                          output=response.text,
                                          confidence=self._heuristic_confidence(ctx))
                    break
            except BudgetExceededError as exc:
                result = self._finish(ctx, RunStatus.FAILED, error=str(exc),
                                      output=self.memory.conversation.last_assistant_text())
            except ModelError as exc:
                result = self._finish(ctx, RunStatus.FAILED, error=str(exc))
        return result

    # ------------------------------------------------------------------
    def _call_model(self, ctx: AgentRunContext,
                    extra_context: list[Message] | None) -> ModelResponse:
        messages = list(extra_context or []) + self.memory.context_for(ctx.goal)
        request = ModelRequest(
            messages=messages,
            tools=self.registry.specs(),
            system=self.config.system_prompt,
            temperature=self.config.temperature,
            max_tokens=self.config.max_response_tokens,
        )

        @retry(self.config.retry_policy)
        def call() -> ModelResponse:
            return self.model.complete(request)

        started = time.monotonic()
        with self.tracer.span("model.complete", kind="model",
                              iteration=ctx.iteration):
            response = call()
        latency_ms = (time.monotonic() - started) * 1000
        cost = 0.0
        try:
            cost = self.model.cost_of(response.usage)
        except Exception:
            pass
        ctx.usage = ctx.usage + response.usage
        ctx.cost_usd += cost
        ctx.last_response = response
        self.costs.record(response.model or "unknown", response.usage, cost,
                          latency_ms=latency_ms, run_id=ctx.run_id)
        self.memory.conversation.add(Message.assistant(
            response.text, tool_calls=response.tool_calls))
        self.bus.publish("agent.iteration", {
            "agent": self.name, "run_id": ctx.run_id,
            "iteration": ctx.iteration, "tool_calls": len(response.tool_calls),
            "progress": ctx.progress(self.config.budget),
        }, source=self.name)
        return response

    def _run_tools(self, ctx: AgentRunContext, response: ModelResponse) -> None:
        calls = response.tool_calls
        ctx.tool_calls += len(calls)
        with self.tracer.span("tools", kind="tool",
                              names=[c.name for c in calls]):
            if self.config.parallel_tools:
                results = self.executor.execute_many(calls)
            else:
                results = [self.executor.execute(c) for c in calls]
        for res in results:
            if not res.ok:
                ctx.tool_errors += 1
            self.memory.conversation.add(Message.tool(res))

    def _reflect(self, ctx: AgentRunContext,
                 response: ModelResponse) -> tuple[str, float | None, str]:
        review_request = ModelRequest(
            messages=[Message.user(
                f"Goal: {ctx.goal}\n\nDraft answer:\n{response.text}\n\n"
                + REFLECTION_PROMPT)],
            system="You are a strict reviewer.",
            temperature=0.0,
            max_tokens=self.config.max_response_tokens,
        )
        with self.tracer.span("reflection", kind="model"):
            review = self.model.complete(review_request)
        ctx.usage = ctx.usage + review.usage
        text = review.text.strip()
        if "VERDICT: ACCEPT" in text:
            confidence = None
            tail = text.split("VERDICT: ACCEPT", 1)[1].strip().split()
            if tail and tail[0].rstrip("%.").isdigit():
                confidence = min(100, int(tail[0].rstrip("%."))) / 100
            return "ACCEPT", confidence, ""
        critique = text.split("VERDICT: REVISE", 1)[-1].strip() or text
        return "REVISE", None, critique

    def _heuristic_confidence(self, ctx: AgentRunContext) -> float:
        """Cheap confidence proxy: penalize tool errors and budget pressure."""
        confidence = 0.9
        if ctx.tool_calls:
            confidence -= 0.4 * (ctx.tool_errors / ctx.tool_calls)
        confidence -= 0.2 * max(0.0, ctx.progress(self.config.budget) - 0.8)
        return round(max(0.1, confidence), 3)

    def _check_budget(self, ctx: AgentRunContext) -> None:
        budget = self.config.budget
        if ctx.iteration >= budget.max_iterations:
            raise BudgetExceededError(
                f"iteration budget exhausted ({budget.max_iterations})")
        if budget.max_tokens and ctx.usage.total_tokens >= budget.max_tokens:
            raise BudgetExceededError(f"token budget exhausted ({budget.max_tokens})")
        if budget.max_cost_usd and ctx.cost_usd >= budget.max_cost_usd:
            raise BudgetExceededError(f"cost budget exhausted (${budget.max_cost_usd})")
        if budget.max_seconds and ctx.elapsed_s >= budget.max_seconds:
            raise BudgetExceededError(f"time budget exhausted ({budget.max_seconds}s)")

    def _finish(self, ctx: AgentRunContext, status: RunStatus, *,
                output: str = "", confidence: float | None = None,
                error: str | None = None) -> RunResult:
        self.bus.publish("agent.run.finished", {
            "agent": self.name, "run_id": ctx.run_id, "status": status.value,
            "iterations": ctx.iteration, "cost_usd": ctx.cost_usd,
        }, source=self.name)
        self.memory.remember_episode(
            f"Run for goal '{ctx.goal}' finished with status {status.value} "
            f"after {ctx.iteration} iterations. Output: {output[:300]}",
            run_id=ctx.run_id, status=status.value, agent=self.name)
        return RunResult(
            status=status, output=output,
            messages=list(self.memory.conversation.messages),
            usage=ctx.usage, iterations=ctx.iteration,
            confidence=confidence, error=error, run_id=ctx.run_id,
            metadata={"agent": self.name, "cost_usd": ctx.cost_usd,
                      "tool_calls": ctx.tool_calls, "tool_errors": ctx.tool_errors},
        )
