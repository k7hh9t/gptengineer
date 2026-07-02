"""Security layer: identity, RBAC, secrets, audit logging, policy enforcement.

- ``Principal``/``RBAC``: role-based access control with wildcard
  permissions ("tools.*"), used by API keys, users, and agents alike.
- ``ApiKeyAuthenticator``: constant-time API key auth mapping to principals.
- ``SecretVault``: pluggable secret resolution (env-first; in-memory for
  tests; production backends implement the same two methods).
- ``AuditLog``: append-only JSONL with hash chaining for tamper evidence.
- ``PolicyEngine``: allow/deny rules evaluated before sensitive actions.
"""
from __future__ import annotations

import fnmatch
import hashlib
import hmac
import json
import os
import pathlib
import secrets as pysecrets
import threading
from dataclasses import dataclass, field
from typing import Any, Callable

from ..core.errors import PermissionDeniedError
from ..core.types import new_id, now


@dataclass
class Principal:
    id: str
    name: str = ""
    roles: list[str] = field(default_factory=list)
    tenant_id: str = ""


class RBAC:
    """Role -> permission patterns. Permissions are dotted strings and
    role grants may use wildcards: grant("operator", "tools.*")."""

    def __init__(self) -> None:
        self._grants: dict[str, set[str]] = {}

    def grant(self, role: str, *permissions: str) -> None:
        self._grants.setdefault(role, set()).update(permissions)

    def revoke(self, role: str, permission: str) -> None:
        self._grants.get(role, set()).discard(permission)

    def allowed(self, principal: Principal, permission: str) -> bool:
        for role in principal.roles:
            for pattern in self._grants.get(role, ()):
                if fnmatch.fnmatch(permission, pattern):
                    return True
        return False

    def require(self, principal: Principal, permission: str) -> None:
        if not self.allowed(principal, permission):
            raise PermissionDeniedError(
                f"principal '{principal.id}' lacks permission '{permission}'")

    def permissions_for(self, principal: Principal) -> set[str]:
        out: set[str] = set()
        for role in principal.roles:
            out |= self._grants.get(role, set())
        return out


class ApiKeyAuthenticator:
    """API-key authentication with hashed storage and constant-time compare."""

    def __init__(self) -> None:
        self._keys: dict[str, Principal] = {}   # sha256(key) -> principal

    def issue(self, principal: Principal) -> str:
        key = "agk_" + pysecrets.token_urlsafe(32)
        self._keys[hashlib.sha256(key.encode()).hexdigest()] = principal
        return key

    def authenticate(self, key: str) -> Principal:
        digest = hashlib.sha256(key.encode()).hexdigest()
        for stored, principal in self._keys.items():
            if hmac.compare_digest(stored, digest):
                return principal
        raise PermissionDeniedError("invalid API key")

    def revoke_key(self, key: str) -> None:
        self._keys.pop(hashlib.sha256(key.encode()).hexdigest(), None)


class SecretVault:
    """Secret resolution: explicit entries first, then environment variables.

    Values are write-only from the caller's perspective; ``describe`` never
    returns material. Production deployments back this with KMS/Vault by
    subclassing ``get``/``set``.
    """

    def __init__(self, env_prefix: str = ""):
        self._secrets: dict[str, str] = {}
        self._env_prefix = env_prefix
        self._lock = threading.RLock()

    def set(self, name: str, value: str) -> None:
        with self._lock:
            self._secrets[name] = value

    def get(self, name: str) -> str | None:
        with self._lock:
            if name in self._secrets:
                return self._secrets[name]
        return os.environ.get(self._env_prefix + name)

    def require(self, name: str) -> str:
        value = self.get(name)
        if value is None:
            raise PermissionDeniedError(f"secret '{name}' is not configured")
        return value

    def describe(self) -> list[str]:
        with self._lock:
            return sorted(self._secrets)


class AuditLog:
    """Append-only, hash-chained audit trail (JSONL on disk or in memory)."""

    def __init__(self, path: str | None = None):
        self._path = pathlib.Path(path) if path else None
        self._entries: list[dict[str, Any]] = []
        self._last_hash = "0" * 64
        self._lock = threading.RLock()
        if self._path and self._path.exists():
            for line in self._path.read_text("utf-8").splitlines():
                entry = json.loads(line)
                self._entries.append(entry)
                self._last_hash = entry["hash"]

    def record(self, actor: str, action: str, *,
               resource: str = "", outcome: str = "ok",
               details: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            entry = {
                "id": new_id("audit"), "timestamp": now(), "actor": actor,
                "action": action, "resource": resource, "outcome": outcome,
                "details": details or {}, "prev_hash": self._last_hash,
            }
            payload = json.dumps(entry, sort_keys=True, default=str)
            entry["hash"] = hashlib.sha256(payload.encode()).hexdigest()
            self._entries.append(entry)
            self._last_hash = entry["hash"]
            if self._path:
                with self._path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry, default=str) + "\n")
            return entry

    def entries(self, actor: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if actor is None:
                return list(self._entries)
            return [e for e in self._entries if e["actor"] == actor]

    def verify_chain(self) -> bool:
        """Recompute the hash chain to detect tampering."""
        prev = "0" * 64
        for entry in self._entries:
            expected = dict(entry)
            recorded_hash = expected.pop("hash")
            if expected["prev_hash"] != prev:
                return False
            payload = json.dumps(expected, sort_keys=True, default=str)
            if hashlib.sha256(payload.encode()).hexdigest() != recorded_hash:
                return False
            prev = recorded_hash
        return True


@dataclass
class PolicyRule:
    action_pattern: str                 # e.g. "tools.shell", "workflow.*"
    effect: str = "deny"                # "allow" | "deny"
    condition: Callable[[dict[str, Any]], bool] | None = None
    reason: str = ""


class PolicyEngine:
    """Ordered allow/deny rules checked before sensitive actions.

    First matching rule wins; default effect applies when nothing matches.
    Compliance postures (e.g. "never email externally", "no shell in prod")
    are expressed as rules here rather than scattered through code.
    """

    def __init__(self, default_effect: str = "allow",
                 audit: AuditLog | None = None):
        self.rules: list[PolicyRule] = []
        self.default_effect = default_effect
        self.audit = audit

    def add_rule(self, rule: PolicyRule) -> None:
        self.rules.append(rule)

    def check(self, action: str, context: dict[str, Any] | None = None,
              actor: str = "") -> bool:
        context = context or {}
        effect, reason = self.default_effect, "default"
        for rule in self.rules:
            if fnmatch.fnmatch(action, rule.action_pattern):
                if rule.condition is None or rule.condition(context):
                    effect, reason = rule.effect, rule.reason or rule.action_pattern
                    break
        allowed = effect == "allow"
        if self.audit:
            self.audit.record(actor or "system", f"policy.check:{action}",
                              outcome="allow" if allowed else "deny",
                              details={"reason": reason})
        return allowed

    def enforce(self, action: str, context: dict[str, Any] | None = None,
                actor: str = "") -> None:
        if not self.check(action, context, actor):
            raise PermissionDeniedError(f"policy denied action '{action}'")
