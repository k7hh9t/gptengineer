"""Scheduling: cron jobs, intervals, delayed/recurring runs, event triggers.

The Scheduler runs jobs on a background thread. Triggers implement
``next_run_after(t)``; provided triggers cover cron expressions (5-field),
fixed intervals, one-shot delays, and specific datetimes. Event triggers
subscribe to the bus, and webhooks map to bus events at the server layer,
so both funnel into the same job machinery. Jobs can also depend on other
jobs (dependency scheduling): a job fires only after its dependency's most
recent completion.
"""
from __future__ import annotations

import datetime as dt
import threading
from dataclasses import dataclass, field
from typing import Any, Callable

from ..comms.bus import EventBus
from ..core.errors import ConfigurationError
from ..core.types import new_id


class Trigger:
    def next_run_after(self, t: dt.datetime) -> dt.datetime | None:
        raise NotImplementedError


@dataclass
class IntervalTrigger(Trigger):
    seconds: float
    start_at: dt.datetime | None = None

    def next_run_after(self, t: dt.datetime) -> dt.datetime:
        if self.start_at and t < self.start_at:
            return self.start_at
        return t + dt.timedelta(seconds=self.seconds)


@dataclass
class OnceTrigger(Trigger):
    """One-shot run at a specific time (delayed execution / calendar)."""

    at: dt.datetime
    _fired: bool = False

    def next_run_after(self, t: dt.datetime) -> dt.datetime | None:
        if self._fired:
            return None
        return self.at


class CronTrigger(Trigger):
    """Standard 5-field cron: minute hour day-of-month month day-of-week.

    Supports ``*``, lists (1,15), ranges (1-5), and steps (*/10).
    """

    FIELDS = [("minute", 0, 59), ("hour", 0, 23), ("dom", 1, 31),
              ("month", 1, 12), ("dow", 0, 6)]

    def __init__(self, expression: str):
        parts = expression.split()
        if len(parts) != 5:
            raise ConfigurationError(f"cron needs 5 fields, got: '{expression}'")
        self.expression = expression
        self._sets = [self._parse(p, lo, hi)
                      for p, (_, lo, hi) in zip(parts, self.FIELDS)]

    @staticmethod
    def _parse(field_expr: str, lo: int, hi: int) -> set[int]:
        values: set[int] = set()
        for part in field_expr.split(","):
            step = 1
            if "/" in part:
                part, step_s = part.split("/", 1)
                step = int(step_s)
            if part in ("*", ""):
                start, end = lo, hi
            elif "-" in part:
                start_s, end_s = part.split("-", 1)
                start, end = int(start_s), int(end_s)
            else:
                start = end = int(part)
            values.update(range(start, end + 1, step))
        return {v for v in values if lo <= v <= hi}

    def _matches(self, t: dt.datetime) -> bool:
        minute, hour, dom, month, dow = self._sets
        return (t.minute in minute and t.hour in hour and t.day in dom
                and t.month in month and t.weekday() in dow)

    def next_run_after(self, t: dt.datetime) -> dt.datetime | None:
        candidate = (t.replace(second=0, microsecond=0)
                     + dt.timedelta(minutes=1))
        for _ in range(366 * 24 * 60):  # search up to a year ahead
            if self._matches(candidate):
                return candidate
            candidate += dt.timedelta(minutes=1)
        return None


@dataclass
class Job:
    name: str
    fn: Callable[[], Any]
    trigger: Trigger
    id: str = field(default_factory=lambda: new_id("job"))
    enabled: bool = True
    depends_on: str | None = None       # job id that must complete first
    next_run: dt.datetime | None = None
    last_run: dt.datetime | None = None
    last_error: str | None = None
    runs: int = 0


class Scheduler:
    def __init__(self, bus: EventBus | None = None, tick_seconds: float = 1.0):
        self.bus = bus or EventBus()
        self.tick_seconds = tick_seconds
        self._jobs: dict[str, Job] = {}
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # -- registration ------------------------------------------------------
    def add_job(self, name: str, fn: Callable[[], Any], trigger: Trigger, *,
                depends_on: str | None = None) -> Job:
        job = Job(name=name, fn=fn, trigger=trigger, depends_on=depends_on)
        job.next_run = trigger.next_run_after(dt.datetime.now())
        with self._lock:
            self._jobs[job.id] = job
        return job

    def cron(self, name: str, expression: str, fn: Callable[[], Any]) -> Job:
        return self.add_job(name, fn, CronTrigger(expression))

    def every(self, name: str, seconds: float, fn: Callable[[], Any]) -> Job:
        return self.add_job(name, fn, IntervalTrigger(seconds))

    def once(self, name: str, at: dt.datetime, fn: Callable[[], Any]) -> Job:
        return self.add_job(name, fn, OnceTrigger(at))

    def on_event(self, name: str, topic_pattern: str,
                 fn: Callable[[Any], Any]) -> Callable[[], None]:
        """Event trigger: run whenever a matching bus event fires."""
        return self.bus.subscribe(topic_pattern, fn)

    def remove_job(self, job_id: str) -> None:
        with self._lock:
            self._jobs.pop(job_id, None)

    def jobs(self) -> list[Job]:
        with self._lock:
            return list(self._jobs.values())

    # -- execution -----------------------------------------------------------
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                        name="agentum-scheduler")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def run_pending(self, at: dt.datetime | None = None) -> int:
        """Run all due jobs synchronously (also used by the loop and tests)."""
        current = at or dt.datetime.now()
        ran = 0
        with self._lock:
            due = [j for j in self._jobs.values()
                   if j.enabled and j.next_run and j.next_run <= current
                   and self._dependency_satisfied(j)]
        for job in due:
            self._execute(job, current)
            ran += 1
        return ran

    def _dependency_satisfied(self, job: Job) -> bool:
        if not job.depends_on:
            return True
        dependency = self._jobs.get(job.depends_on)
        return dependency is not None and dependency.runs > 0

    def _execute(self, job: Job, current: dt.datetime) -> None:
        try:
            job.fn()
            job.last_error = None
            self.bus.publish("schedule.job.completed", {"job": job.name})
        except Exception as exc:
            job.last_error = str(exc)
            self.bus.publish("schedule.job.failed",
                             {"job": job.name, "error": str(exc)})
        job.last_run = current
        job.runs += 1
        if isinstance(job.trigger, OnceTrigger):
            job.trigger._fired = True
        job.next_run = job.trigger.next_run_after(current)

    def _loop(self) -> None:  # pragma: no cover - timing-dependent
        while not self._stop.is_set():
            self.run_pending()
            self._stop.wait(self.tick_seconds)
