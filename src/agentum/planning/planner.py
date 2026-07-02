"""Planning system: goal decomposition, dependency-ordered plans, replanning.

A ``Plan`` is a set of tasks with dependencies, priorities, and cost/time
estimates. ``LLMPlanner`` asks a model to decompose a goal into structured
JSON; ``Plan`` resolves execution order (topological, priority-aware) and
supports adaptive replanning when tasks fail or the situation changes.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from ..core.errors import AgentumError
from ..core.types import Message, new_id
from ..models.base import ModelProvider, ModelRequest


class TaskStatus(str, Enum):
    PENDING = "pending"
    READY = "ready"
    IN_PROGRESS = "in_progress"
    DONE = "done"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class Task:
    description: str
    id: str = field(default_factory=lambda: new_id("task"))
    depends_on: list[str] = field(default_factory=list)
    priority: int = 5                 # 1 (highest) .. 10 (lowest)
    status: TaskStatus = TaskStatus.PENDING
    result: str = ""
    estimated_cost: float = 0.0      # arbitrary units for cost-aware planning
    estimated_minutes: float = 0.0   # for time-aware planning
    constraints: list[str] = field(default_factory=list)
    assignee: str = ""               # agent name, for multi-agent dispatch


@dataclass
class Plan:
    goal: str
    tasks: list[Task] = field(default_factory=list)
    id: str = field(default_factory=lambda: new_id("plan"))
    revision: int = 0

    def task(self, task_id: str) -> Task:
        for t in self.tasks:
            if t.id == task_id:
                return t
        raise AgentumError(f"no task {task_id} in plan {self.id}")

    def ready_tasks(self) -> list[Task]:
        """Tasks whose dependencies are all done, ordered by priority."""
        done = {t.id for t in self.tasks if t.status is TaskStatus.DONE}
        ready = [t for t in self.tasks
                 if t.status is TaskStatus.PENDING
                 and all(d in done for d in t.depends_on)]
        return sorted(ready, key=lambda t: t.priority)

    def is_complete(self) -> bool:
        return all(t.status in (TaskStatus.DONE, TaskStatus.SKIPPED)
                   for t in self.tasks)

    def is_blocked(self) -> bool:
        """True when nothing is ready/in progress but the plan isn't done."""
        if self.is_complete():
            return False
        active = any(t.status is TaskStatus.IN_PROGRESS for t in self.tasks)
        return not active and not self.ready_tasks()

    def progress(self) -> float:
        if not self.tasks:
            return 1.0
        finished = sum(1 for t in self.tasks
                       if t.status in (TaskStatus.DONE, TaskStatus.SKIPPED))
        return finished / len(self.tasks)

    def total_estimates(self) -> dict[str, float]:
        remaining = [t for t in self.tasks
                     if t.status in (TaskStatus.PENDING, TaskStatus.READY)]
        return {"cost": sum(t.estimated_cost for t in remaining),
                "minutes": sum(t.estimated_minutes for t in remaining)}

    def render(self) -> str:
        lines = [f"Plan for: {self.goal} (rev {self.revision})"]
        for t in self.tasks:
            deps = f" [after {', '.join(t.depends_on)}]" if t.depends_on else ""
            lines.append(f"- ({t.status.value}) {t.id}: {t.description}{deps}")
        return "\n".join(lines)


PLANNING_PROMPT = """Decompose the goal into a minimal set of concrete tasks.

Respond with ONLY a JSON array. Each element:
{{"id": "t1", "description": "...", "depends_on": ["t0"], "priority": 1-10,
  "estimated_minutes": number, "estimated_cost": number}}

Rules:
- 2 to {max_tasks} tasks, each independently executable and verifiable.
- Use depends_on only for true ordering constraints so independent tasks
  can run in parallel.
- Respect these constraints: {constraints}

Goal: {goal}"""


def parse_json_block(text: str) -> Any:
    """Extract the first JSON value from model output (handles code fences)."""
    fenced = re.search(r"```(?:json)?\s*(.+?)```", text, re.DOTALL)
    candidate = fenced.group(1) if fenced else text
    start = min((i for i in (candidate.find("["), candidate.find("{")) if i >= 0),
                default=-1)
    if start < 0:
        raise AgentumError(f"no JSON found in planner output: {text[:200]}")
    return json.loads(candidate[start:])


class LLMPlanner:
    """High-level planner: turns goals into structured, dependency-aware plans."""

    def __init__(self, model: ModelProvider, max_tasks: int = 8):
        self.model = model
        self.max_tasks = max_tasks

    def plan(self, goal: str, constraints: list[str] | None = None) -> Plan:
        prompt = PLANNING_PROMPT.format(
            goal=goal, max_tasks=self.max_tasks,
            constraints="; ".join(constraints or ["none"]))
        response = self.model.complete(ModelRequest(
            messages=[Message.user(prompt)], temperature=0.2, json_mode=True))
        return Plan(goal=goal, tasks=self._parse_tasks(response.text))

    def replan(self, plan: Plan, reason: str) -> Plan:
        """Adaptive replanning: revise remaining work given what happened."""
        status = plan.render()
        prompt = (f"{status}\n\nSituation: {reason}\n\n"
                  "Produce a revised task list for the REMAINING work only, "
                  "keeping ids of unfinished tasks where still valid.\n"
                  + PLANNING_PROMPT.format(goal=plan.goal,
                                           max_tasks=self.max_tasks,
                                           constraints="none"))
        response = self.model.complete(ModelRequest(
            messages=[Message.user(prompt)], temperature=0.2, json_mode=True))
        done = [t for t in plan.tasks if t.status is TaskStatus.DONE]
        revised = Plan(goal=plan.goal, id=plan.id, revision=plan.revision + 1,
                       tasks=done + self._parse_tasks(response.text))
        return revised

    def _parse_tasks(self, text: str) -> list[Task]:
        raw = parse_json_block(text)
        if not isinstance(raw, list):
            raw = [raw]
        tasks: list[Task] = []
        for i, entry in enumerate(raw):
            tasks.append(Task(
                id=str(entry.get("id") or f"t{i + 1}"),
                description=str(entry.get("description", "")),
                depends_on=[str(d) for d in entry.get("depends_on", [])],
                priority=int(entry.get("priority", 5)),
                estimated_minutes=float(entry.get("estimated_minutes", 0)),
                estimated_cost=float(entry.get("estimated_cost", 0)),
            ))
        known = {t.id for t in tasks}
        for t in tasks:
            t.depends_on = [d for d in t.depends_on if d in known and d != t.id]
        return tasks
