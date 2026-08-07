"""Framework primitives shared by every Glaze subsystem.

The core layer is intentionally free of any dependency on LLM vendors, audio
stacks or operating-system automation.  It provides the wiring — events, DI,
lifecycle, errors, typed primitives and an HTTP client — that the outer layers
compose.
"""

from __future__ import annotations

from glaze.core.container import Container, inject
from glaze.core.errors import GlazeError
from glaze.core.events import Event, EventBus, Subscription
from glaze.core.lifecycle import Service, ServiceManager
from glaze.core.types import Permission, RiskLevel, utc_now

__all__ = [
    "Container",
    "Event",
    "EventBus",
    "GlazeError",
    "Permission",
    "RiskLevel",
    "Service",
    "ServiceManager",
    "Subscription",
    "inject",
    "utc_now",
]
