"""Structured logging, metrics and tracing.

Glaze logs *everything* an agent does — prompts, responses, tool calls, token
usage, memory retrievals, timings and errors — as structured records, so a run
can be replayed and audited after the fact.
"""

from __future__ import annotations

from glaze.observability.logging import configure_logging, get_logger, log_context
from glaze.observability.metrics import MetricsRegistry, TokenUsage, get_metrics
from glaze.observability.tracing import Span, Tracer, current_span, get_tracer

__all__ = [
    "MetricsRegistry",
    "Span",
    "TokenUsage",
    "Tracer",
    "configure_logging",
    "current_span",
    "get_logger",
    "get_metrics",
    "get_tracer",
    "log_context",
]
