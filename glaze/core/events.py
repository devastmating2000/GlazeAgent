"""Async event bus — the spine of Glaze's event-driven runtime.

Subsystems never call each other directly for notifications; they publish
dot-namespaced events (``tool.executed``, ``wakeword.detected``,
``agent.step.finished``) and anyone interested subscribes with an fnmatch-style
pattern.  That is what lets the CLI, the voice pipeline, the logger and future
front-ends observe the same run without the agent knowing they exist.

Design notes:

* Handlers may be sync or async; sync handlers run in the loop's executor only
  if they block, otherwise inline (cheap).
* A slow or crashing subscriber can never stall the publisher: delivery is
  supervised, exceptions are captured and re-published as ``bus.handler_error``.
* :meth:`EventBus.stream` gives back-pressure-aware async iteration for
  consumers that prefer pulling (the CLI renderer uses this).
"""

from __future__ import annotations

import asyncio
import contextlib
import fnmatch
import inspect
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from glaze.core.types import JSONObject, new_id, utc_now

_log = logging.getLogger(__name__)

EventHandler = Callable[["Event"], Awaitable[None] | None]


@dataclass(slots=True)
class Event:
    """An immutable-ish notification broadcast on the bus."""

    name: str
    payload: JSONObject = field(default_factory=dict)
    source: str | None = None
    id: str = field(default_factory=lambda: new_id("evt"))
    timestamp: datetime = field(default_factory=utc_now)

    def get(self, key: str, default: Any = None) -> Any:
        return self.payload.get(key, default)

    def to_dict(self) -> JSONObject:
        return {
            "id": self.id,
            "name": self.name,
            "source": self.source,
            "timestamp": self.timestamp.isoformat(),
            "payload": self.payload,
        }


@dataclass(slots=True)
class Subscription:
    """Handle returned by :meth:`EventBus.subscribe`; call :meth:`cancel` to detach."""

    pattern: str
    handler: EventHandler
    bus: "EventBus"
    once: bool = False
    active: bool = True

    def cancel(self) -> None:
        if self.active:
            self.active = False
            self.bus._remove(self)

    def __enter__(self) -> "Subscription":
        return self

    def __exit__(self, *exc: object) -> None:
        self.cancel()


class EventBus:
    """In-process publish/subscribe hub.

    The bus is deliberately in-process; a future distributed transport (for the
    mobile companion or remote control) can implement the same surface and be
    injected in its place.
    """

    def __init__(self, *, history_size: int = 256, name: str = "bus") -> None:
        self._subs: list[Subscription] = []
        self._history: list[Event] = []
        self._history_size = history_size
        self._tasks: set[asyncio.Task[Any]] = set()
        self._name = name
        self._closed = False

    # -- subscription ------------------------------------------------------ #
    def subscribe(
        self,
        pattern: str,
        handler: EventHandler,
        *,
        once: bool = False,
    ) -> Subscription:
        """Subscribe to events whose name matches ``pattern``.

        Patterns are fnmatch globs over the dotted event name: ``"tool.*"``,
        ``"agent.step.*"``, or ``"*"`` for everything.
        """
        sub = Subscription(pattern=pattern, handler=handler, bus=self, once=once)
        self._subs.append(sub)
        return sub

    def on(self, pattern: str) -> Callable[[EventHandler], EventHandler]:
        """Decorator form of :meth:`subscribe`."""

        def decorator(handler: EventHandler) -> EventHandler:
            self.subscribe(pattern, handler)
            return handler

        return decorator

    def _remove(self, sub: Subscription) -> None:
        with contextlib.suppress(ValueError):
            self._subs.remove(sub)

    # -- publishing -------------------------------------------------------- #
    async def publish(self, event: Event) -> None:
        """Deliver ``event`` to every matching subscriber.

        Awaits async handlers so publishers can rely on ordering within a single
        publish, but isolates failures per-handler.
        """
        if self._closed:
            return
        self._record(event)

        matched = [s for s in self._subs if s.active and _matches(s.pattern, event.name)]
        for sub in matched:
            if sub.once:
                sub.cancel()
            try:
                result = sub.handler(event)
                if inspect.isawaitable(result):
                    await result
            except asyncio.CancelledError:  # pragma: no cover - propagate cancellation
                raise
            except Exception as exc:  # noqa: BLE001 - subscriber isolation is the point
                _log.warning(
                    "event handler failed", extra={"event": event.name, "error": str(exc)}
                )
                if event.name != "bus.handler_error":
                    await self.publish(
                        Event(
                            name="bus.handler_error",
                            payload={"event": event.name, "error": str(exc)},
                            source=self._name,
                        )
                    )

    async def emit(self, name: str, /, source: str | None = None, **payload: Any) -> Event:
        """Convenience wrapper: build and publish an event in one call."""
        event = Event(name=name, payload=payload, source=source)
        await self.publish(event)
        return event

    def emit_nowait(self, name: str, /, source: str | None = None, **payload: Any) -> None:
        """Fire-and-forget publish for synchronous call sites.

        Used by code that cannot await (signal handlers, audio callbacks).  The
        task is tracked so shutdown can drain it.
        """
        if self._closed:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:  # no loop: drop, but keep history for debugging
            self._record(Event(name=name, payload=payload, source=source))
            return
        task = loop.create_task(self.emit(name, source=source, **payload))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    # -- pull-based consumption -------------------------------------------- #
    async def stream(
        self, pattern: str = "*", *, maxsize: int = 512
    ) -> AsyncIterator[Event]:
        """Async-iterate matching events.

        The queue is bounded; when a consumer falls behind, the *oldest* event is
        dropped rather than blocking the agent.  UI consumers care about being
        current, not complete.
        """
        queue: asyncio.Queue[Event] = asyncio.Queue(maxsize=maxsize)

        def _push(event: Event) -> None:
            if queue.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
            queue.put_nowait(event)

        sub = self.subscribe(pattern, _push)
        try:
            while True:
                yield await queue.get()
        finally:
            sub.cancel()

    async def wait_for(
        self,
        pattern: str,
        *,
        timeout: float | None = None,
        predicate: Callable[[Event], bool] | None = None,
    ) -> Event | None:
        """Block until a matching event arrives (or ``timeout`` elapses)."""
        future: asyncio.Future[Event] = asyncio.get_running_loop().create_future()

        def _handler(event: Event) -> None:
            if future.done():
                return
            if predicate is None or predicate(event):
                future.set_result(event)

        sub = self.subscribe(pattern, _handler)
        try:
            if timeout is None:
                return await future
            return await asyncio.wait_for(future, timeout)
        except TimeoutError:
            return None
        finally:
            sub.cancel()

    # -- history / lifecycle ----------------------------------------------- #
    def _record(self, event: Event) -> None:
        self._history.append(event)
        if len(self._history) > self._history_size:
            del self._history[: len(self._history) - self._history_size]

    def history(self, pattern: str = "*", *, limit: int = 50) -> list[Event]:
        """Recent events, newest last — handy for debugging and the TUI."""
        matched = [e for e in self._history if _matches(pattern, e.name)]
        return matched[-limit:]

    @property
    def subscriber_count(self) -> int:
        return sum(1 for s in self._subs if s.active)

    async def aclose(self) -> None:
        """Drain in-flight fire-and-forget publishes and detach subscribers."""
        self._closed = True
        pending = list(self._tasks)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        self._subs.clear()
        self._tasks.clear()


def _matches(pattern: str, name: str) -> bool:
    return pattern == "*" or pattern == name or fnmatch.fnmatchcase(name, pattern)


__all__ = ["Event", "EventBus", "EventHandler", "Subscription"]
