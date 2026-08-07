"""Async helpers: bounded concurrency, cancellation, timeouts, periodic work."""

from __future__ import annotations

import asyncio
import contextlib
import functools
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Iterable, Sequence
from typing import Any, TypeVar

T = TypeVar("T")


async def to_thread(func: Callable[..., T], /, *args: Any, **kwargs: Any) -> T:
    """Run a blocking callable off the event loop.

    Glaze is async-first, but a lot of the OS surface it drives (sqlite,
    subprocess, pyautogui, sounddevice) is blocking.  Everything that touches it
    goes through here so the loop never stalls.
    """
    return await asyncio.to_thread(functools.partial(func, *args, **kwargs))


async def with_timeout(
    awaitable: Awaitable[T],
    timeout: float | None,
    *,
    on_timeout: Callable[[], T] | None = None,
) -> T:
    """``asyncio.wait_for`` with an optional fallback value instead of raising."""
    if timeout is None:
        return await awaitable
    try:
        return await asyncio.wait_for(awaitable, timeout)
    except TimeoutError:
        if on_timeout is not None:
            return on_timeout()
        raise


async def gather_limited(
    coros: Sequence[Coroutine[Any, Any, T]] | Iterable[Coroutine[Any, Any, T]],
    *,
    limit: int = 4,
    return_exceptions: bool = True,
) -> list[T | BaseException]:
    """``asyncio.gather`` with a concurrency ceiling.

    Used for parallel tool execution: several read-only tools can run at once,
    but we never want to spawn an unbounded number of subprocesses.
    """
    semaphore = asyncio.Semaphore(max(1, limit))

    async def _run(coro: Coroutine[Any, Any, T]) -> T:
        async with semaphore:
            return await coro

    return await asyncio.gather(
        *(_run(c) for c in coros), return_exceptions=return_exceptions
    )


async def periodic(
    interval: float,
    func: Callable[[], Awaitable[None]],
    *,
    immediate: bool = False,
    stop: "CancellationToken | None" = None,
) -> None:
    """Call ``func`` every ``interval`` seconds until cancelled.

    Errors are swallowed (and left to the callee to log) so a single bad tick
    cannot kill a background worker.
    """
    if immediate:
        with contextlib.suppress(Exception):
            await func()
    while True:
        if stop is not None and stop.cancelled:
            return
        await asyncio.sleep(interval)
        if stop is not None and stop.cancelled:
            return
        with contextlib.suppress(Exception):
            await func()


def run_sync(coro: Coroutine[Any, Any, T]) -> T:
    """Run ``coro`` to completion from synchronous code.

    Refuses to nest inside a running loop — that is always a bug, and a clear
    error beats a deadlock.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    raise RuntimeError("run_sync() cannot be called from inside a running event loop")


class CancellationToken:
    """Cooperative cancellation shared across the agent loop and tool calls.

    Voice barge-in and Ctrl-C both flip the same token; long-running steps poll
    :attr:`cancelled` or await :meth:`wait`.
    """

    def __init__(self, reason: str | None = None) -> None:
        self._event = asyncio.Event()
        self._reason = reason

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    @property
    def reason(self) -> str | None:
        return self._reason

    def cancel(self, reason: str | None = None) -> None:
        self._reason = reason or self._reason or "cancelled"
        self._event.set()

    def reset(self) -> None:
        self._event = asyncio.Event()
        self._reason = None

    async def wait(self) -> None:
        await self._event.wait()

    async def guard(self, awaitable: Awaitable[T]) -> T:
        """Await ``awaitable``, aborting early if the token is cancelled."""
        task: asyncio.Task[T] = asyncio.ensure_future(awaitable)
        waiter = asyncio.ensure_future(self._event.wait())
        done, _ = await asyncio.wait({task, waiter}, return_when=asyncio.FIRST_COMPLETED)
        if task in done:
            waiter.cancel()
            return task.result()
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        raise asyncio.CancelledError(self._reason or "cancelled")


async def aenumerate(iterable: AsyncIterator[T], start: int = 0) -> AsyncIterator[tuple[int, T]]:
    """``enumerate`` for async iterators."""
    index = start
    async for item in iterable:
        yield index, item
        index += 1


__all__ = [
    "CancellationToken",
    "aenumerate",
    "gather_limited",
    "periodic",
    "run_sync",
    "to_thread",
    "with_timeout",
]
