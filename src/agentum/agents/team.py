"""Multi-agent system: registries, supervisors, handoffs, and consensus.

Patterns provided:
- ``AgentRegistry``: dynamic creation/retirement of specialized agents.
- ``Supervisor``: plans a goal into tasks and delegates each to the best
  worker (hierarchical orchestration).
- ``GroupChat``: peer collaboration in rounds with a shared transcript
  (swarm-style), with round-robin or model-selected speakers.
- ``Handoff``: transfer of a conversation from one agent to another.
- ``vote`` / ``debate``: voting, consensus, and arbitration utilities.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

from ..comms.bus import EventBus, Mailbox, SharedWorkspace
from ..core.agent import Agent
from ..core.errors import AgentumError
from ..core.types import Message, RunResult, RunStatus, new_id
from ..models.base import ModelProvider, ModelRequest
from ..planning.planner import LLMPlanner, Plan, TaskStatus

AgentFactory = Callable[[str], Agent]


class AgentRegistry:
    """Tracks live agents; supports dynamic creation and retirement."""

    def __init__(self, bus: EventBus | None = None):
        self._agents: dict[str, Agent] = {}
        self._factories: dict[str, AgentFactory] = {}
        self.bus = bus or EventBus()

    def add(self, agent: Agent) -> Agent:
        self._agents[agent.name] = agent
        self.bus.publish("agents.registered", {"agent": agent.name})
        return agent

    def get(self, name: str) -> Agent:
        if name not in self._agents:
            raise AgentumError(f"no agent named '{name}'")
        return self._agents[name]

    def names(self) -> list[str]:
        return list(self._agents)

    def register_factory(self, kind: str, factory: AgentFactory) -> None:
        """Register a template for spawning temporary/specialist agents."""
        self._factories[kind] = factory

    def spawn(self, kind: str, name: str | None = None) -> Agent:
        if kind not in self._factories:
            raise AgentumError(f"no agent factory for kind '{kind}'")
        agent = self._factories[kind](name or new_id(kind))
        return self.add(agent)

    def retire(self, name: str) -> None:
        if self._agents.pop(name, None) is not None:
            self.bus.publish("agents.retired", {"agent": name})

    def roster(self) -> str:
        return "\n".join(f"- {a.name}: {a.description}"
                         for a in self._agents.values())


@dataclass
class Handoff:
    """Record of one agent transferring work to another."""

    from_agent: str
    to_agent: str
    reason: str
    context: str = ""
    id: str = field(default_factory=lambda: new_id("handoff"))


def handoff(registry: AgentRegistry, from_agent: str, to_agent: str,
            goal: str, reason: str = "", context: str = "") -> RunResult:
    """Hand a goal from one agent to another, carrying context along."""
    target = registry.get(to_agent)
    registry.bus.publish("agents.handoff", {
        "from": from_agent, "to": to_agent, "reason": reason})
    extra = ([Message.system(f"Handed off from {from_agent}. Context:\n{context}")]
             if context else None)
    return target.run(goal, extra_context=extra)


class Supervisor:
    """Hierarchical orchestration: plan a goal, delegate tasks to workers.

    Each worker's description is used to route tasks; failed tasks trigger
    replanning up to ``max_replans`` times. Results flow through a shared
    workspace so later tasks can build on earlier ones.
    """

    def __init__(self, model: ModelProvider, registry: AgentRegistry,
                 planner: LLMPlanner | None = None, max_replans: int = 2):
        self.model = model
        self.registry = registry
        self.planner = planner or LLMPlanner(model)
        self.max_replans = max_replans
        self.workspace = SharedWorkspace(bus=registry.bus)
        self.mailbox = Mailbox(bus=registry.bus)

    def run(self, goal: str) -> RunResult:
        plan = self.planner.plan(goal)
        replans = 0
        while not plan.is_complete():
            ready = plan.ready_tasks()
            if not ready:
                if plan.is_blocked() and replans < self.max_replans:
                    replans += 1
                    plan = self.planner.replan(plan, "plan is blocked; some "
                                                     "tasks failed or cannot start")
                    continue
                break
            for task in ready:
                task.status = TaskStatus.IN_PROGRESS
                worker = self._pick_worker(task.description)
                task.assignee = worker.name
                context = self._context_for(plan)
                result = worker.run(
                    f"Complete this task as part of the goal '{goal}':\n"
                    f"{task.description}",
                    extra_context=[Message.system(context)] if context else None)
                if result.ok:
                    task.status = TaskStatus.DONE
                    task.result = result.output
                    self.workspace.put(task.id, result.output, author=worker.name)
                else:
                    task.status = TaskStatus.FAILED
        return self._summarize(goal, plan)

    def _pick_worker(self, task_description: str) -> Agent:
        names = self.registry.names()
        if len(names) == 1:
            return self.registry.get(names[0])
        prompt = (f"Available agents:\n{self.registry.roster()}\n\n"
                  f"Task: {task_description}\n\n"
                  "Reply with ONLY the name of the single best agent.")
        response = self.model.complete(ModelRequest(
            messages=[Message.user(prompt)], temperature=0.0))
        choice = response.text.strip().split()[0].strip(".,:") if response.text else ""
        return self.registry.get(choice) if choice in names \
            else self.registry.get(names[0])

    def _context_for(self, plan: Plan) -> str:
        done = [t for t in plan.tasks if t.status is TaskStatus.DONE and t.result]
        if not done:
            return ""
        return "Results from completed tasks:\n" + "\n".join(
            f"- {t.description}: {t.result[:400]}" for t in done)

    def _summarize(self, goal: str, plan: Plan) -> RunResult:
        failed = [t for t in plan.tasks if t.status is TaskStatus.FAILED]
        body = "\n\n".join(f"## {t.description}\n{t.result}"
                           for t in plan.tasks if t.status is TaskStatus.DONE)
        status = RunStatus.COMPLETED if plan.is_complete() else RunStatus.FAILED
        return RunResult(
            status=status, output=body,
            error=(f"{len(failed)} task(s) failed" if failed else None),
            metadata={"plan_id": plan.id, "progress": plan.progress(),
                      "tasks": [(t.id, t.status.value, t.assignee)
                                for t in plan.tasks]})


class GroupChat:
    """Peer collaboration: agents converse in rounds over a shared transcript."""

    def __init__(self, agents: list[Agent], *, max_rounds: int = 4,
                 selector: ModelProvider | None = None,
                 done_phrase: str = "TERMINATE"):
        if not agents:
            raise AgentumError("GroupChat needs at least one agent")
        self.agents = agents
        self.max_rounds = max_rounds
        self.selector = selector
        self.done_phrase = done_phrase
        self.transcript: list[tuple[str, str]] = []

    def run(self, topic: str) -> str:
        self.transcript = [("moderator", topic)]
        for _ in range(self.max_rounds):
            for agent in self._round_order():
                context = "\n".join(f"{who}: {text}"
                                    for who, text in self.transcript[-12:])
                result = agent.run(
                    f"You are '{agent.name}' in a working group.\n"
                    f"Conversation so far:\n{context}\n\n"
                    f"Contribute your expertise. If the group has fully "
                    f"resolved the topic, include the word {self.done_phrase}.")
                self.transcript.append((agent.name, result.output))
                if self.done_phrase in result.output:
                    return self._final()
        return self._final()

    def _round_order(self) -> list[Agent]:
        if self.selector is None or len(self.agents) <= 2:
            return self.agents  # round robin
        context = "\n".join(f"{w}: {t[:150]}" for w, t in self.transcript[-6:])
        prompt = (f"Speakers: {', '.join(a.name for a in self.agents)}\n"
                  f"Recent conversation:\n{context}\n"
                  "Who should speak next? Reply with one name.")
        response = self.selector.complete(ModelRequest(
            messages=[Message.user(prompt)], temperature=0.0))
        chosen = response.text.strip()
        ordered = sorted(self.agents, key=lambda a: a.name != chosen)
        return ordered[:1] if chosen in [a.name for a in self.agents] else self.agents

    def _final(self) -> str:
        return self.transcript[-1][1] if self.transcript else ""


def vote(agents: list[Agent], question: str, options: list[str]) -> tuple[str, Counter]:
    """Each agent votes for one option; returns (winner, tallies)."""
    tally: Counter = Counter()
    menu = "\n".join(f"- {o}" for o in options)
    for agent in agents:
        result = agent.run(f"{question}\n\nOptions:\n{menu}\n\n"
                           "Reply with EXACTLY one option, verbatim.")
        answer = result.output.strip()
        matched = next((o for o in options if o.lower() in answer.lower()), None)
        if matched:
            tally[matched] += 1
    if not tally:
        raise AgentumError("no agent produced a valid vote")
    return tally.most_common(1)[0][0], tally


def debate(pro: Agent, con: Agent, judge: Agent, question: str,
           rounds: int = 2) -> str:
    """Structured debate with arbitration by a judge agent."""
    transcript: list[str] = []
    for _ in range(rounds):
        for side, agent in (("PRO", pro), ("CON", con)):
            context = "\n".join(transcript[-4:])
            result = agent.run(f"Debate question: {question}\n"
                               f"You argue the {side} position.\n"
                               f"Prior arguments:\n{context}\n"
                               "Make your strongest concise argument.")
            transcript.append(f"{side}: {result.output}")
    verdict = judge.run(f"Debate question: {question}\n\n"
                        + "\n".join(transcript)
                        + "\n\nAs the arbiter, weigh both sides and give a "
                          "final reasoned verdict.")
    return verdict.output
