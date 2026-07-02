"""Enterprise features: multi-tenancy, workspaces, quotas, rate limiting.

Organizations contain workspaces; principals belong to organizations.
Quotas meter usage (runs, tokens, spend) per organization with periodic
reset; the token-bucket RateLimiter protects APIs per key/tenant. Together
with RBAC/AuditLog (security) and CostTracker (observability) these form
the governance surface.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

from ..core.errors import QuotaExceededError, RateLimitedError
from ..core.types import new_id, now


@dataclass
class Workspace:
    name: str
    org_id: str
    id: str = field(default_factory=lambda: new_id("ws"))
    members: list[str] = field(default_factory=list)   # principal ids
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Organization:
    name: str
    id: str = field(default_factory=lambda: new_id("org"))
    sso_domain: str = ""            # e.g. "example.com" for enterprise SSO
    billing_ref: str = ""           # external billing-system identifier
    created_at: float = field(default_factory=now)


class TenantDirectory:
    """Registry of organizations, their workspaces, and membership."""

    def __init__(self) -> None:
        self._orgs: dict[str, Organization] = {}
        self._workspaces: dict[str, Workspace] = {}
        self._lock = threading.RLock()

    def create_org(self, name: str, **kw: Any) -> Organization:
        org = Organization(name=name, **kw)
        with self._lock:
            self._orgs[org.id] = org
        return org

    def create_workspace(self, org_id: str, name: str) -> Workspace:
        if org_id not in self._orgs:
            raise KeyError(f"no organization {org_id}")
        workspace = Workspace(name=name, org_id=org_id)
        with self._lock:
            self._workspaces[workspace.id] = workspace
        return workspace

    def add_member(self, workspace_id: str, principal_id: str) -> None:
        workspace = self._workspaces[workspace_id]
        if principal_id not in workspace.members:
            workspace.members.append(principal_id)

    def org(self, org_id: str) -> Organization:
        return self._orgs[org_id]

    def workspaces_of(self, org_id: str) -> list[Workspace]:
        return [w for w in self._workspaces.values() if w.org_id == org_id]

    def org_for_sso_domain(self, domain: str) -> Organization | None:
        return next((o for o in self._orgs.values()
                     if o.sso_domain and o.sso_domain == domain), None)


@dataclass
class QuotaLimits:
    max_runs: int | None = None
    max_tokens: int | None = None
    max_cost_usd: float | None = None
    period_s: float = 30 * 24 * 3600     # default monthly window


class QuotaManager:
    """Per-organization usage metering with hard limits and windowed reset."""

    def __init__(self) -> None:
        self._limits: dict[str, QuotaLimits] = {}
        self._usage: dict[str, dict[str, float]] = {}
        self._window_start: dict[str, float] = {}
        self._lock = threading.RLock()

    def set_limits(self, org_id: str, limits: QuotaLimits) -> None:
        with self._lock:
            self._limits[org_id] = limits
            self._usage.setdefault(org_id, {"runs": 0, "tokens": 0, "cost_usd": 0.0})
            self._window_start.setdefault(org_id, time.time())

    def _maybe_reset(self, org_id: str) -> None:
        limits = self._limits.get(org_id)
        if not limits:
            return
        if time.time() - self._window_start.get(org_id, 0) >= limits.period_s:
            self._usage[org_id] = {"runs": 0, "tokens": 0, "cost_usd": 0.0}
            self._window_start[org_id] = time.time()

    def charge(self, org_id: str, *, runs: int = 0, tokens: int = 0,
               cost_usd: float = 0.0) -> None:
        """Record usage; raises QuotaExceededError once a limit is breached."""
        with self._lock:
            self._maybe_reset(org_id)
            usage = self._usage.setdefault(
                org_id, {"runs": 0, "tokens": 0, "cost_usd": 0.0})
            usage["runs"] += runs
            usage["tokens"] += tokens
            usage["cost_usd"] += cost_usd
            limits = self._limits.get(org_id)
            if not limits:
                return
            if limits.max_runs is not None and usage["runs"] > limits.max_runs:
                raise QuotaExceededError(f"org {org_id} exceeded run quota "
                                         f"({limits.max_runs})")
            if limits.max_tokens is not None and usage["tokens"] > limits.max_tokens:
                raise QuotaExceededError(f"org {org_id} exceeded token quota "
                                         f"({limits.max_tokens})")
            if (limits.max_cost_usd is not None
                    and usage["cost_usd"] > limits.max_cost_usd):
                raise QuotaExceededError(f"org {org_id} exceeded cost quota "
                                         f"(${limits.max_cost_usd})")

    def usage_report(self, org_id: str) -> dict[str, Any]:
        with self._lock:
            self._maybe_reset(org_id)
            usage = dict(self._usage.get(org_id, {}))
            limits = self._limits.get(org_id)
        return {"org_id": org_id, "usage": usage,
                "limits": limits.__dict__ if limits else None}


class RateLimiter:
    """Token-bucket rate limiter keyed by caller (API key, tenant, agent)."""

    def __init__(self, rate_per_s: float, burst: int):
        self.rate = rate_per_s
        self.burst = burst
        self._buckets: dict[str, tuple[float, float]] = {}  # key -> (tokens, ts)
        self._lock = threading.RLock()

    def try_acquire(self, key: str, tokens: float = 1.0) -> bool:
        with self._lock:
            current_tokens, updated = self._buckets.get(
                key, (float(self.burst), time.monotonic()))
            elapsed = time.monotonic() - updated
            current_tokens = min(self.burst, current_tokens + elapsed * self.rate)
            if current_tokens < tokens:
                self._buckets[key] = (current_tokens, time.monotonic())
                return False
            self._buckets[key] = (current_tokens - tokens, time.monotonic())
            return True

    def acquire(self, key: str, tokens: float = 1.0) -> None:
        if not self.try_acquire(key, tokens):
            with self._lock:
                available, _ = self._buckets.get(key, (0.0, 0.0))
            wait = max(0.0, (tokens - available) / self.rate)
            raise RateLimitedError(f"rate limit exceeded for '{key}'",
                                   retry_after=wait)
