"""Retry policy with exponential backoff and jitter.

Used by the LLM router (rate limits, transient 5xx), the HTTP client and the
plan scheduler (step-level retry strategy).
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, TypeVar

T = TypeVar("T")


def _default_retryable(exc: BaseException) -> bool:
    """Retry anything explicitly flagged retryable, plus network/timeout errors."""
    if getattr(exc, "retryable", False):
        return True
    return isinstance(exc, (TimeoutError, ConnectionError, OSError))


@dataclass(slots=True)
class RetryPolicy:
    """Declarative backoff configuration.

    ``delay(attempt)`` yields ``base * factor**(attempt-1)`` capped at ``max_delay``
    with up to ``jitter`` fractional randomisation, which keeps several agents
    (or several parallel tool calls) from retrying in lockstep.
    """

    attempts: int = 3
    base_delay: float = 0.5
    max_delay: float = 20.0
    factor: float = 2.0
    jitter: float = 0.25
    retry_on: Callable[[BaseException], bool] = field(default=_default_retryable)

    def delay_for(self, attempt: int) -> float:
        """Seconds to sleep before ``attempt`` (1-based) is retried."""
        raw = min(self.base_delay * (self.factor ** max(0, attempt - 1)), self.max_delay)
        if self.jitter <= 0:
            return raw
        spread = raw * self.jitter
        return max(0.0, raw + random.uniform(-spread, spread))

    def should_retry(self, exc: BaseException, attempt: int) -> bool:
        return attempt < self.attempts and self.retry_on(exc)

    @classmethod
    def none(cls) -> "RetryPolicy":
        return cls(attempts=1)


async def retry_async(
    func: Callable[[], Awaitable[T]],
    policy: RetryPolicy | None = None,
    *,
    on_retry: Callable[[BaseException, int, float], Any] | None = None,
) -> T:
    """Call ``func`` until it succeeds or the policy is exhausted.

    ``on_retry(exc, attempt, delay)`` is invoked before each sleep so callers can
    log or emit events without wrapping the whole thing.
    """
    policy = policy or RetryPolicy()
    last: BaseException | None = None
    for attempt in range(1, policy.attempts + 1):
        try:
            return await func()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - policy decides what is retryable
            last = exc
            if not policy.should_retry(exc, attempt):
                raise
            delay = getattr(exc, "retry_after", None) or policy.delay_for(attempt)
            if on_retry is not None:
                result = on_retry(exc, attempt, delay)
                if hasattr(result, "__await__"):
                    await result  # type: ignore[misc]
            await asyncio.sleep(delay)
    assert last is not None  # noqa: S101 - unreachable guard
    raise last


__all__ = ["RetryPolicy", "retry_async"]
