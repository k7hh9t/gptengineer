"""Tests for cross-cutting services: bus, HITL, resilience, scheduling,
security, enterprise, model routing, plugins, data stores, reasoning."""
import datetime as dt

import pytest

from agentum.comms import EventBus, Mailbox, SharedWorkspace
from agentum.core.errors import (CircuitOpenError, ModelError,
                                 PermissionDeniedError, QuotaExceededError,
                                 RateLimitedError)
from agentum.data import LocalBlobStore, MemoryKV, SQLiteDocumentStore
from agentum.enterprise import (QuotaLimits, QuotaManager, RateLimiter,
                                TenantDirectory)
from agentum.hitl import ApprovalQueue, Decision, explain_decision
from agentum.models import (MockProvider, ModelInfo, ModelRouter,
                            RoutingPolicy)
from agentum.models.base import ModelRequest
from agentum.core.types import Message
from agentum.plugins import ModelMiddleware, apply_middleware
from agentum.reasoning import chain_of_thought, correct_until_valid, verify
from agentum.resilience import CircuitBreaker, RetryPolicy, retry
from agentum.scheduling import CronTrigger, Scheduler
from agentum.security import RBAC, ApiKeyAuthenticator, AuditLog, Principal
from agentum.security.security import PolicyEngine, PolicyRule


# -- event bus ---------------------------------------------------------------

def test_bus_wildcards_and_replay():
    bus = EventBus()
    seen = []
    unsubscribe = bus.subscribe("agent.*", lambda e: seen.append(e.topic))
    bus.publish("agent.started", {})
    bus.publish("other.topic", {})
    unsubscribe()
    bus.publish("agent.stopped", {})
    assert seen == ["agent.started"]
    assert [e.topic for e in bus.replay("agent.*")] == ["agent.started",
                                                        "agent.stopped"]


def test_workspace_and_mailbox():
    bus = EventBus()
    workspace = SharedWorkspace(bus=bus)
    workspace.put("findings", "data", author="researcher")
    assert workspace.get("findings") == "data"
    mailbox = Mailbox(bus=bus)
    mailbox.send("a", "b", "psst")
    assert mailbox.receive("b")[0]["content"] == "psst"
    assert mailbox.receive("b") == []


# -- HITL -------------------------------------------------------------------

def test_approval_queue_flow():
    queue = ApprovalQueue(wait_timeout_s=0.01)
    request = queue.submit("deploy to prod", risk="high", requested_by="agent")
    assert queue.pending()
    queue.approve(request.id, decided_by="alice", note="lgtm")
    assert queue.wait_for(request.id) is Decision.APPROVED
    assert "alice" in explain_decision(queue.get(request.id))


def test_auto_approval_policy_and_undo():
    queue = ApprovalQueue(auto_approve_risk="medium")
    low = queue.submit("read a file", risk="low")
    assert queue.get(low.id).decision is Decision.APPROVED
    high = queue.submit("rm -rf /", risk="high")
    assert queue.get(high.id).decision is Decision.PENDING
    state = {"deleted": True}
    queue.register_undo("restore file", lambda: state.update(deleted=False))
    assert queue.undo_last() == "restore file"
    assert state["deleted"] is False


# -- resilience ---------------------------------------------------------------

def test_retry_backoff_then_success():
    attempts = []

    @retry(RetryPolicy(max_attempts=3, base_delay_s=0.01), sleep=lambda s: None)
    def flaky():
        attempts.append(1)
        if len(attempts) < 3:
            raise ValueError("try again")
        return "done"

    assert flaky() == "done"
    assert len(attempts) == 3


def test_retry_respects_non_retryable():
    @retry(RetryPolicy(max_attempts=5), sleep=lambda s: None)
    def hard_fail():
        raise ModelError("bad request", retryable=False)

    with pytest.raises(ModelError):
        hard_fail()


def test_circuit_breaker_opens_and_recovers():
    clock = [0.0]
    breaker = CircuitBreaker(failure_threshold=2, cooldown_s=10,
                             clock=lambda: clock[0])
    for _ in range(2):
        with pytest.raises(ValueError):
            breaker.call(lambda: (_ for _ in ()).throw(ValueError("x")))
    assert breaker.state == "open"
    with pytest.raises(CircuitOpenError):
        breaker.call(lambda: "ignored")
    clock[0] = 11.0  # cooldown elapsed -> half-open probe allowed
    assert breaker.call(lambda: "recovered") == "recovered"
    assert breaker.state == "closed"


# -- scheduling -----------------------------------------------------------------

def test_cron_trigger_next_run():
    trigger = CronTrigger("*/15 9-17 * * *")
    t = dt.datetime(2026, 7, 2, 9, 5)
    assert trigger.next_run_after(t) == dt.datetime(2026, 7, 2, 9, 15)
    after_hours = dt.datetime(2026, 7, 2, 18, 0)
    assert trigger.next_run_after(after_hours) == dt.datetime(2026, 7, 3, 9, 0)


def test_scheduler_run_pending_and_dependencies():
    scheduler = Scheduler()
    order = []
    first = scheduler.every("first", 0.0, lambda: order.append("first"))
    scheduler.add_job("second", lambda: order.append("second"),
                      first.trigger.__class__(0.0), depends_on=first.id)
    scheduler.run_pending()   # only "first" is eligible (dependency unmet)
    scheduler.run_pending()
    assert order[0] == "first" and "second" in order


# -- security -----------------------------------------------------------------

def test_rbac_wildcards():
    rbac = RBAC()
    rbac.grant("operator", "tools.*", "runs.read")
    op = Principal(id="u1", roles=["operator"])
    assert rbac.allowed(op, "tools.shell")
    assert not rbac.allowed(op, "admin.billing")
    with pytest.raises(PermissionDeniedError):
        rbac.require(op, "admin.billing")


def test_api_keys_and_audit_chain(tmp_path):
    auth = ApiKeyAuthenticator()
    key = auth.issue(Principal(id="svc-1", roles=["operator"]))
    assert auth.authenticate(key).id == "svc-1"
    with pytest.raises(PermissionDeniedError):
        auth.authenticate("agk_wrong")
    audit = AuditLog(path=str(tmp_path / "audit.jsonl"))
    audit.record("svc-1", "run.created", resource="run_1")
    audit.record("svc-1", "run.finished", resource="run_1")
    assert audit.verify_chain()
    audit._entries[0]["action"] = "tampered"
    assert not audit.verify_chain()


def test_policy_engine_first_match_wins():
    policy = PolicyEngine(default_effect="allow")
    policy.add_rule(PolicyRule("tools.shell", effect="deny",
                               reason="no shell in prod"))
    assert not policy.check("tools.shell")
    assert policy.check("tools.calculator")
    with pytest.raises(PermissionDeniedError):
        policy.enforce("tools.shell")


# -- enterprise ----------------------------------------------------------------

def test_tenancy_quota_and_rate_limit():
    directory = TenantDirectory()
    org = directory.create_org("Acme", sso_domain="acme.test")
    workspace = directory.create_workspace(org.id, "ml-team")
    directory.add_member(workspace.id, "u1")
    assert directory.org_for_sso_domain("acme.test").id == org.id

    quotas = QuotaManager()
    quotas.set_limits(org.id, QuotaLimits(max_runs=2))
    quotas.charge(org.id, runs=1)
    quotas.charge(org.id, runs=1)
    with pytest.raises(QuotaExceededError):
        quotas.charge(org.id, runs=1)

    limiter = RateLimiter(rate_per_s=100, burst=2)
    assert limiter.try_acquire("k") and limiter.try_acquire("k")
    assert not limiter.try_acquire("k")
    with pytest.raises(RateLimitedError):
        limiter.acquire("k")


# -- model routing / middleware --------------------------------------------------

def test_router_policy_and_fallback():
    cheap = MockProvider(script=[ModelError("down", provider="cheap")],
                         info=ModelInfo(name="cheap", quality=3,
                                        input_cost_per_mtok=1,
                                        output_cost_per_mtok=1))
    good = MockProvider(script=["premium answer"],
                        info=ModelInfo(name="good", quality=9,
                                       input_cost_per_mtok=10,
                                       output_cost_per_mtok=10))
    router = ModelRouter([cheap, good], policy=RoutingPolicy.COST)
    request = ModelRequest(messages=[Message.user("hi")])
    response = router.complete(request)   # cheap fails -> falls back to good
    assert response.text == "premium answer"
    router.policy = RoutingPolicy.QUALITY
    assert router.candidates()[0].info.name == "good"


def test_middleware_wraps_provider():
    class Uppercase(ModelMiddleware):
        def after(self, request, response):
            response.text = response.text.upper()
            return response

    provider = apply_middleware(MockProvider(script=["quiet"]),
                                [Uppercase])
    response = provider.complete(ModelRequest(messages=[Message.user("x")]))
    assert response.text == "QUIET"


# -- data stores -----------------------------------------------------------------

def test_data_stores(tmp_path):
    kv = MemoryKV()
    kv.set("a", 1, ttl_s=1000)
    assert kv.get("a") == 1 and kv.keys("a") == ["a"]

    docs = SQLiteDocumentStore()
    docs.put("runs", "r1", {"id": "r1", "status": "ok"})
    docs.put("runs", "r2", {"id": "r2", "status": "failed"})
    assert docs.get("runs", "r1")["status"] == "ok"
    assert [d["id"] for d in docs.query("runs", status="failed")] == ["r2"]
    assert docs.delete("runs", "r2")

    blobs = LocalBlobStore(root=str(tmp_path / "blobs"))
    blobs.put("reports/q1.txt", b"hello")
    assert blobs.get("reports/q1.txt") == b"hello"
    assert blobs.list("reports") == ["reports/q1.txt"]


# -- reasoning --------------------------------------------------------------------

def test_chain_of_thought_and_verify():
    model = MockProvider(script=["step 1... step 2...", "42",
                                 "WRONG: 43"])
    answer, reasoning = chain_of_thought(model, "meaning of life?")
    assert answer == "42" and "step" in reasoning
    ok, corrected = verify(model, "meaning of life?", answer)
    assert not ok and corrected == "43"


def test_correct_until_valid():
    model = MockProvider(script=["not json", '{"ok": true}'])

    def validate(text):
        return None if text.startswith("{") else "must be JSON"

    assert correct_until_valid(model, "emit json", validate) == '{"ok": true}'
