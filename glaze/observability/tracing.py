"""Lightweight span tracing for agent runs.

Every meaningful unit of work — an LLM call, a tool execution, a plan step, a
memory retrieval — opens a span.  Spans nest via a contextvar, carry attributes,
and on close emit a structured log line plus a timing metric.  The result is a
replayable tree of what the agent did and how long each part took, with no
external tracing backend required.

The API mirrors OpenTelemetry closely enough that swapping in a real exporter
later is a drop-in change.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from glaze.core.types import new_id, utc_now
from glaze.observability.logging import get_logger
from glaze.observability.metrics import MetricsRegistry, get_metrics
from glaze.core.utils.timing import Stopwatch

_log = get_logger("trace")
_current_span: ContextVar["Span | None"] = ContextVar("glaze_current_span", default=None)


@dataclass
class Span:
    """One timed, attributed unit of work."""

    name: str
    span_id: str = field(default_factory=lambda: new_id("span"))
    trace_id: str = field(default_factory=lambda: new_id("trace"))
    parent_id: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    status: str = "ok"
    error: str | None = None
    _watch: Stopwatch = field(default_factory=Stopwatch, repr=False)

    def set(self, **attributes: Any) -> "Span":
        self.attributes.update(attributes)
        return self

    def add_event(self, name: str, **attributes: Any) -> "Span":
        self.events.append(
            {"name": name, "ts": utc_now().isoformat(), "attributes": attributes}
        )
        return self

    def record_error(self, exc: BaseException) -> "Span":
        self.status = "error"
        self.error = f"{type(exc).__name__}: {exc}"
        return self

    @property
    def duration(self) -> float:
        return self._watch.elapsed

    def to_dict(self) -> dict[str, Any]:
        return {
            "span": self.name,
            "span_id": self.span_id,
            "trace_id": self.trace_id,
            "parent_id": self.parent_id,
            "duration_s": round(self.duration, 4),
            "status": self.status,
            "error": self.error,
            **self.attributes,
        }


class Tracer:
    """Creates spans, links them into a tree and emits them on close."""

    def __init__(self, metrics: MetricsRegistry | None = None, *, enabled: bool = True) -> None:
        self._metrics = metrics or get_metrics()
        self.enabled = enabled
        self.finished: list[Span] = []
        self.keep_finished = 500

    @contextlib.contextmanager
    def span(self, name: str, **attributes: Any) -> Iterator[Span]:
        """Open a span; nesting is automatic via contextvars."""
        parent = _current_span.get()
        span = Span(
            name=name,
            parent_id=parent.span_id if parent else None,
            trace_id=parent.trace_id if parent else new_id("trace"),
            attributes=dict(attributes),
        )
        token = _current_span.set(span)
        try:
            yield span
        except Exception as exc:
            span.record_error(exc)
            raise
        finally:
            _current_span.reset(token)
            span._watch.stop()
            self._finish(span)

    def _finish(self, span: Span) -> None:
        self._metrics.observe(f"span.{span.name}", span.duration)
        if not self.enabled:
            return
        self.finished.append(span)
        if len(self.finished) > self.keep_finished:
            del self.finished[: len(self.finished) - self.keep_finished]
        level = _log.error if span.status == "error" else _log.debug
        level("span finished", extra=span.to_dict())

    def tree(self, trace_id: str | None = None) -> list[dict[str, Any]]:
        """Finished spans for a trace, in completion order (for ``--debug`` dumps)."""
        spans = self.finished
        if trace_id:
            spans = [s for s in spans if s.trace_id == trace_id]
        return [s.to_dict() for s in spans]

    def clear(self) -> None:
        self.finished.clear()


_global_tracer = Tracer()


def get_tracer() -> Tracer:
    return _global_tracer


def current_span() -> Span | None:
    return _current_span.get()


def current_trace_id() -> str | None:
    span = _current_span.get()
    return span.trace_id if span else None


__all__ = ["Span", "Tracer", "current_span", "current_trace_id", "get_tracer"]
