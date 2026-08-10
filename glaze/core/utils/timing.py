"""Timing helpers used by tracing, metrics and the CLI."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field


@dataclass(slots=True)
class Stopwatch:
    """Monotonic elapsed-time helper.

    ``Stopwatch`` is started on construction; ``elapsed`` is always live, and
    ``stop()`` freezes it.
    """

    _start: float = field(default_factory=time.perf_counter)
    _end: float | None = None

    def reset(self) -> Stopwatch:
        self._start = time.perf_counter()
        self._end = None
        return self

    def stop(self) -> float:
        if self._end is None:
            self._end = time.perf_counter()
        return self.elapsed

    @property
    def elapsed(self) -> float:
        end = self._end if self._end is not None else time.perf_counter()
        return end - self._start

    @property
    def elapsed_ms(self) -> float:
        return self.elapsed * 1000.0

    def __enter__(self) -> Stopwatch:
        return self.reset()

    def __exit__(self, *exc: object) -> None:
        self.stop()


@contextmanager
def measure(sink: list[float] | None = None) -> Iterator[Stopwatch]:
    """Context manager yielding a :class:`Stopwatch`, optionally appending to ``sink``."""
    watch = Stopwatch()
    try:
        yield watch
    finally:
        watch.stop()
        if sink is not None:
            sink.append(watch.elapsed)


def humanize_duration(seconds: float) -> str:
    """Human friendly duration: ``820ms``, ``3.4s``, ``2m 5s``, ``1h 12m``."""
    if seconds < 0:
        return "0ms"
    if seconds < 1:
        return f"{seconds * 1000:.0f}ms"
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, secs = divmod(int(seconds), 60)
    if minutes < 60:
        return f"{minutes}m {secs}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes}m"


def humanize_bytes(size: float) -> str:
    """Human friendly byte count used by filesystem and system tools."""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(size) < 1024 or unit == "TB":
            return f"{size:.0f}{unit}" if unit == "B" else f"{size:.1f}{unit}"
        size /= 1024
    return f"{size:.1f}PB"  # pragma: no cover - unreachable


__all__ = ["Stopwatch", "humanize_bytes", "humanize_duration", "measure"]
