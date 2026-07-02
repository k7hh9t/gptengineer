"""Resilience primitives: retries with backoff, circuit breakers, fallbacks.

These wrap any callable (model calls, tool calls, workflow nodes) so failure
policy is declared once and applied uniformly across the platform.
"""
from __future__ import annotations

import functools
import random
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable, TypeVar

from ..core.errors import CircuitOpenError

T = TypeVar("T")


@dataclass
class RetryPolicy:
    max_attempts: int = 3
    base_delay_s: float = 0.5
    max_delay_s: float = 30.0
    multiplier: float = 2.0
    jitter: float = 0.1  # +/- fraction of the delay
    retry_on: tuple[type[BaseException], ...] = (Exception,)

    def delay(self, attempt: int) -> float:
        raw = min(self.base_delay_s * (self.multiplier ** attempt), self.max_delay_s)
        return max(0.0, raw * (1 + random.uniform(-self.jitter, self.jitter)))


def retry(policy: RetryPolicy | None = None,
          sleep: Callable[[float], None] = time.sleep):
    """Decorator applying exponential backoff with jitter.

        @retry(RetryPolicy(max_attempts=5))
        def flaky(): ...
    """
    pol = policy or RetryPolicy()

    def decorator(fn: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> T:
            last: BaseException | None = None
            for attempt in range(pol.max_attempts):
                try:
                    return fn(*args, **kwargs)
                except pol.retry_on as exc:
                    retryable = getattr(exc, "retryable", True)
                    last = exc
                    if not retryable or attempt == pol.max_attempts - 1:
                        raise
                    sleep(pol.delay(attempt))
            raise last  # pragma: no cover - loop always returns or raises
        return wrapper
    return decorator


class CircuitBreaker:
    """Classic three-state circuit breaker.

    closed -> (failures >= threshold) -> open -> (cooldown elapses)
    -> half-open -> one probe call -> closed on success / open on failure.
    """

    def __init__(self, failure_threshold: int = 5, cooldown_s: float = 30.0,
                 clock: Callable[[], float] = time.monotonic):
        self.failure_threshold = failure_threshold
        self.cooldown_s = cooldown_s
        self._clock = clock
        self._failures = 0
        self._opened_at: float | None = None
        self._lock = threading.RLock()

    @property
    def state(self) -> str:
        with self._lock:
            if self._opened_at is None:
                return "closed"
            if self._clock() - self._opened_at >= self.cooldown_s:
                return "half-open"
            return "open"

    def call(self, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        state = self.state
        if state == "open":
            raise CircuitOpenError("circuit breaker is open")
        try:
            result = fn(*args, **kwargs)
        except Exception:
            with self._lock:
                self._failures += 1
                if self._failures >= self.failure_threshold or state == "half-open":
                    self._opened_at = self._clock()
            raise
        with self._lock:
            self._failures = 0
            self._opened_at = None
        return result

    def guard(self, fn: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> T:
            return self.call(fn, *args, **kwargs)
        return wrapper


def with_fallbacks(primary: Callable[..., T],
                   fallbacks: Iterable[Callable[..., T]]) -> Callable[..., T]:
    """Return a callable that tries alternatives in order until one succeeds."""
    chain = [primary, *fallbacks]

    def wrapper(*args: Any, **kwargs: Any) -> T:
        last: BaseException | None = None
        for fn in chain:
            try:
                return fn(*args, **kwargs)
            except Exception as exc:
                last = exc
        assert last is not None
        raise last
    return wrapper
