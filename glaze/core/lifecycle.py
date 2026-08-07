"""Service lifecycle management.

Long-lived subsystems (wake-word listener, voice pipeline, background workers,
memory store) implement :class:`Service`.  :class:`ServiceManager` starts them
in registration order and stops them in reverse, with per-service timeouts so a
wedged audio driver can never hang shutdown.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol, runtime_checkable

_log = logging.getLogger(__name__)


class ServiceState(str, Enum):
    CREATED = "created"
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"
    FAILED = "failed"


@runtime_checkable
class Service(Protocol):
    """Anything with an async start/stop lifecycle."""

    name: str

    async def start(self) -> None: ...

    async def stop(self) -> None: ...


class BaseService:
    """Convenience base implementing the boilerplate of :class:`Service`.

    Subclasses override :meth:`_on_start` / :meth:`_on_stop`.  Background loops
    should be created with :meth:`spawn` so they are cancelled automatically.
    """

    name: str = "service"

    def __init__(self, name: str | None = None) -> None:
        if name:
            self.name = name
        self.state = ServiceState.CREATED
        self._tasks: set[asyncio.Task[None]] = set()

    async def start(self) -> None:
        if self.state in (ServiceState.RUNNING, ServiceState.STARTING):
            return
        self.state = ServiceState.STARTING
        try:
            await self._on_start()
        except Exception:
            self.state = ServiceState.FAILED
            raise
        self.state = ServiceState.RUNNING

    async def stop(self) -> None:
        if self.state in (ServiceState.STOPPED, ServiceState.CREATED):
            return
        self.state = ServiceState.STOPPING
        for task in list(self._tasks):
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
            self._tasks.clear()
        with contextlib.suppress(Exception):
            await self._on_stop()
        self.state = ServiceState.STOPPED

    async def _on_start(self) -> None:  # pragma: no cover - default no-op
        return None

    async def _on_stop(self) -> None:  # pragma: no cover - default no-op
        return None

    def spawn(self, coro, *, name: str | None = None) -> asyncio.Task:
        """Run ``coro`` as a supervised background task tied to this service."""
        task = asyncio.create_task(coro, name=name or f"{self.name}-task")
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    @property
    def running(self) -> bool:
        return self.state is ServiceState.RUNNING


@dataclass
class _Entry:
    service: Service
    critical: bool = True
    started: bool = False


@dataclass
class ServiceManager:
    """Starts and stops a set of services as a unit."""

    start_timeout: float = 30.0
    stop_timeout: float = 10.0
    _entries: list[_Entry] = field(default_factory=list)

    def add(self, service: Service, *, critical: bool = True) -> Service:
        """Register ``service``.

        Non-critical services (voice, wake word) are allowed to fail at startup:
        the agent still works in text mode if the microphone is missing.
        """
        self._entries.append(_Entry(service=service, critical=critical))
        return service

    @property
    def services(self) -> list[Service]:
        return [e.service for e in self._entries]

    async def start_all(self) -> list[tuple[str, Exception]]:
        """Start every service in order; returns failures of non-critical ones."""
        failures: list[tuple[str, Exception]] = []
        for entry in self._entries:
            name = getattr(entry.service, "name", type(entry.service).__name__)
            try:
                await asyncio.wait_for(entry.service.start(), timeout=self.start_timeout)
                entry.started = True
                _log.debug("service started", extra={"service": name})
            except Exception as exc:  # noqa: BLE001
                if entry.critical:
                    await self.stop_all()
                    raise
                _log.warning(
                    "optional service failed to start",
                    extra={"service": name, "error": str(exc)},
                )
                failures.append((name, exc))
        return failures

    async def stop_all(self) -> None:
        """Stop started services in reverse order, never raising."""
        for entry in reversed(self._entries):
            if not entry.started:
                continue
            name = getattr(entry.service, "name", type(entry.service).__name__)
            try:
                await asyncio.wait_for(entry.service.stop(), timeout=self.stop_timeout)
            except Exception as exc:  # noqa: BLE001 - shutdown must not explode
                _log.warning("service stop failed", extra={"service": name, "error": str(exc)})
            finally:
                entry.started = False

    async def __aenter__(self) -> "ServiceManager":
        await self.start_all()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.stop_all()


__all__ = ["BaseService", "Service", "ServiceManager", "ServiceState"]
