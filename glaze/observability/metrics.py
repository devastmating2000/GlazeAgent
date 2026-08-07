"""In-process metrics: counters, timers and LLM token accounting.

Deliberately tiny and dependency-free.  The registry exposes a snapshot that the
CLI prints (``glaze stats``) and that a future exporter (Prometheus, OTLP) can
translate without touching call sites.
"""

from __future__ import annotations

import threading
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from glaze.core.utils.timing import Stopwatch


@dataclass(slots=True)
class TokenUsage:
    """Prompt/completion token accounting for one or many LLM calls."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    calls: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def add(self, other: "TokenUsage") -> "TokenUsage":
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.cached_tokens += other.cached_tokens
        self.calls += other.calls or 1
        return self

    def to_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cached_tokens,
            "total_tokens": self.total_tokens,
            "calls": self.calls,
        }

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            cached_tokens=self.cached_tokens + other.cached_tokens,
            calls=self.calls + other.calls,
        )


@dataclass(slots=True)
class Timer:
    """Aggregated duration statistics for a named operation."""

    count: int = 0
    total: float = 0.0
    min: float = float("inf")
    max: float = 0.0

    def observe(self, seconds: float) -> None:
        self.count += 1
        self.total += seconds
        self.min = min(self.min, seconds)
        self.max = max(self.max, seconds)

    @property
    def mean(self) -> float:
        return self.total / self.count if self.count else 0.0

    def to_dict(self) -> dict[str, float | int]:
        return {
            "count": self.count,
            "total_s": round(self.total, 4),
            "mean_s": round(self.mean, 4),
            "min_s": round(self.min, 4) if self.count else 0.0,
            "max_s": round(self.max, 4),
        }


class MetricsRegistry:
    """Thread-safe counters, timers and per-model token usage."""

    def __init__(self) -> None:
        self._counters: dict[str, float] = defaultdict(float)
        self._timers: dict[str, Timer] = defaultdict(Timer)
        self._tokens: dict[str, TokenUsage] = defaultdict(TokenUsage)
        self._gauges: dict[str, float] = {}
        self._lock = threading.Lock()

    def increment(self, name: str, value: float = 1.0, **labels: Any) -> None:
        with self._lock:
            self._counters[_key(name, labels)] += value

    def gauge(self, name: str, value: float, **labels: Any) -> None:
        with self._lock:
            self._gauges[_key(name, labels)] = value

    def observe(self, name: str, seconds: float, **labels: Any) -> None:
        with self._lock:
            self._timers[_key(name, labels)].observe(seconds)

    def time(self, name: str, **labels: Any) -> "_TimerContext":
        """``with metrics.time("tool.execute", tool=name): ...``"""
        return _TimerContext(self, name, labels)

    def record_tokens(self, model: str, usage: TokenUsage) -> None:
        with self._lock:
            self._tokens[model].add(usage)

    @property
    def total_tokens(self) -> TokenUsage:
        with self._lock:
            total = TokenUsage()
            for usage in self._tokens.values():
                total.prompt_tokens += usage.prompt_tokens
                total.completion_tokens += usage.completion_tokens
                total.cached_tokens += usage.cached_tokens
                total.calls += usage.calls
            return total

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "counters": dict(self._counters),
                "gauges": dict(self._gauges),
                "timers": {k: v.to_dict() for k, v in self._timers.items()},
                "tokens": {k: v.to_dict() for k, v in self._tokens.items()},
            }

    def reset(self) -> None:
        with self._lock:
            self._counters.clear()
            self._timers.clear()
            self._tokens.clear()
            self._gauges.clear()


@dataclass
class _TimerContext:
    registry: MetricsRegistry
    name: str
    labels: dict[str, Any] = field(default_factory=dict)
    _watch: Stopwatch | None = None

    def __enter__(self) -> "_TimerContext":
        self._watch = Stopwatch()
        return self

    def __exit__(self, *exc: object) -> None:
        if self._watch is not None:
            self.registry.observe(self.name, self._watch.stop(), **self.labels)

    async def __aenter__(self) -> "_TimerContext":
        return self.__enter__()

    async def __aexit__(self, *exc: object) -> None:
        self.__exit__(*exc)


def _key(name: str, labels: dict[str, Any]) -> str:
    if not labels:
        return name
    parts = ",".join(f"{k}={v}" for k, v in sorted(labels.items()) if v is not None)
    return f"{name}{{{parts}}}" if parts else name


_global_registry = MetricsRegistry()


def get_metrics() -> MetricsRegistry:
    """Process-wide registry.

    Components should prefer an injected registry; this exists for call sites
    (decorators, module-level helpers) where injection is impractical.
    """
    return _global_registry


__all__ = ["MetricsRegistry", "Timer", "TokenUsage", "get_metrics"]
