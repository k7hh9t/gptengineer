"""Exception hierarchy for the platform.

Subsystems raise these so callers can route failures (retry, escalate to a
human, degrade gracefully) based on type rather than string matching.
"""
from __future__ import annotations


class AgentumError(Exception):
    """Base class for all platform errors."""


class ConfigurationError(AgentumError):
    """Invalid or missing configuration."""


class ModelError(AgentumError):
    """A model provider call failed."""

    def __init__(self, message: str, *, provider: str = "", retryable: bool = True):
        super().__init__(message)
        self.provider = provider
        self.retryable = retryable


class ToolError(AgentumError):
    """A tool failed to validate or execute."""

    def __init__(self, message: str, *, tool_name: str = "", retryable: bool = False):
        super().__init__(message)
        self.tool_name = tool_name
        self.retryable = retryable


class ToolNotFoundError(ToolError):
    pass


class PermissionDeniedError(AgentumError):
    """An action was blocked by RBAC or tool-permission policy."""


class ApprovalRequiredError(AgentumError):
    """Execution paused pending human approval."""

    def __init__(self, message: str, *, approval_id: str = ""):
        super().__init__(message)
        self.approval_id = approval_id


class WorkflowError(AgentumError):
    """Graph construction or execution failure."""


class InterruptedError_(WorkflowError):
    """A workflow hit an interrupt point and checkpointed for resume."""

    def __init__(self, message: str, *, checkpoint_id: str = ""):
        super().__init__(message)
        self.checkpoint_id = checkpoint_id


class MaxIterationsError(AgentumError):
    """The agent loop hit its iteration budget without completing."""


class BudgetExceededError(AgentumError):
    """A cost/token/time budget was exhausted."""


class CircuitOpenError(AgentumError):
    """Circuit breaker is open; calls are being short-circuited."""


class QuotaExceededError(AgentumError):
    """Tenant or workspace exceeded its usage quota."""


class RateLimitedError(AgentumError):
    """Request rejected by rate limiter."""

    def __init__(self, message: str, *, retry_after: float = 0.0):
        super().__init__(message)
        self.retry_after = retry_after
