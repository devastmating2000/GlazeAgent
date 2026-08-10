"""The always-on wake-word listener.

This is the one component that runs continuously, so its cost profile matters
more than its features. Three things keep it cheap:

* **one frame stream, no copies** — frames are small (32ms) and handed straight
  to the engine;
* **the engine gates itself** — the transcription fallback only invokes a
  recogniser after its VAD sees speech, so silence costs an RMS calculation;
* **no polling loops** — everything is driven by the audio callback through an
  asyncio queue.

On top of that the listener adds the behaviour a *usable* wake word needs:
debounce (ignore repeat triggers), consecutive-frame confirmation (ignore the
television), pause/resume (do not trigger on the assistant's own voice), and a
follow-up window so the user can keep talking without saying "Glaze" every time.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from glaze.config.schema import WakeWordConfig
from glaze.core.events import EventBus
from glaze.core.lifecycle import BaseService
from glaze.observability.logging import get_logger
from glaze.observability.metrics import MetricsRegistry, get_metrics
from glaze.voice.audio import AudioSource, NullAudioSource
from glaze.wakeword.base import Detection, WakeWordEngine

_log = get_logger("wakeword")


@dataclass(slots=True)
class ListenerStats:
    frames: int = 0
    detections: int = 0
    suppressed: int = 0
    errors: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "frames": self.frames,
            "detections": self.detections,
            "suppressed": self.suppressed,
            "errors": self.errors,
        }


class WakeWordListener(BaseService):
    """Listens for the wake word and publishes ``wakeword.detected``."""

    name = "wakeword"

    def __init__(
        self,
        engine: WakeWordEngine,
        source: AudioSource | None = None,
        config: WakeWordConfig | None = None,
        *,
        events: EventBus | None = None,
        metrics: MetricsRegistry | None = None,
    ) -> None:
        super().__init__()
        self.engine = engine
        self.source = source or NullAudioSource()
        self.config = config or WakeWordConfig()
        self._events = events
        self._metrics = metrics or get_metrics()
        self.stats = ListenerStats()

        self._detections: asyncio.Queue[Detection] = asyncio.Queue(maxsize=8)
        self._paused = False
        self._last_detection = 0.0
        self._streak = 0
        #: Until this monotonic timestamp, speech is accepted without the wake word.
        self._follow_up_until = 0.0

    # -- lifecycle --------------------------------------------------------- #
    async def _on_start(self) -> None:
        await self.engine.start()
        await self.source.start()
        self.spawn(self._listen(), name="wakeword-listen")
        _log.info(
            "wake word listener started",
            extra={
                "engine": self.engine.name,
                "keyword": self.config.keyword,
                "sensitivity": self.config.sensitivity,
            },
        )

    async def _on_stop(self) -> None:
        await self.source.stop()
        await self.engine.stop()
        _log.debug("wake word listener stopped", extra=self.stats.to_dict())

    # -- control ----------------------------------------------------------- #
    def pause(self) -> None:
        """Stop detecting — used while the assistant is speaking or working."""
        self._paused = True
        self.engine.reset()

    def resume(self, *, follow_up_window: bool = False) -> None:
        """Resume detection.

        ``follow_up_window`` opens a period during which any speech is treated
        as addressed to the assistant, so a conversation does not require the
        wake word before every sentence.
        """
        self._paused = False
        self._streak = 0
        self.engine.reset()
        if follow_up_window and self.config.resume_listening_s > 0:
            loop = asyncio.get_event_loop()
            self._follow_up_until = loop.time() + self.config.resume_listening_s

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def in_follow_up_window(self) -> bool:
        try:
            return asyncio.get_event_loop().time() < self._follow_up_until
        except RuntimeError:  # pragma: no cover - no loop yet
            return False

    def set_sensitivity(self, value: float) -> None:
        self.config.sensitivity = max(0.0, min(1.0, value))
        self.engine.set_sensitivity(self.config.sensitivity)

    def trigger(self, *, trailing_text: str = "") -> bool:
        """Fire manually — push-to-talk hotkey, CLI, or a remote command.

        The detection is enqueued directly rather than routed through the audio
        loop. Push-to-talk is the fallback precisely when no usable microphone
        exists, so a manual trigger must never depend on frames arriving.
        """
        detection = Detection(
            keyword=self.config.keyword,
            confidence=1.0,
            engine="manual",
            trailing_text=trailing_text,
        )
        self.stats.detections += 1
        self._metrics.increment("wakeword.detections", engine="manual")
        if self._events is not None:
            self._events.emit_nowait(
                "wakeword.detected", source="wakeword", **detection.to_dict()
            )
        with contextlib.suppress(asyncio.QueueFull):
            self._detections.put_nowait(detection)
        return True

    # -- detection --------------------------------------------------------- #
    async def detections(self) -> AsyncIterator[Detection]:
        """Async-iterate wake-word detections."""
        while True:
            yield await self._detections.get()

    async def wait_for_detection(self, timeout: float | None = None) -> Detection | None:
        try:
            return await asyncio.wait_for(self._detections.get(), timeout)
        except TimeoutError:
            return None

    async def _listen(self) -> None:
        loop = asyncio.get_running_loop()
        async for frame in self.source.frames():
            self.stats.frames += 1
            if self._paused:
                continue
            try:
                detection = await self.engine.process(frame)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - one bad frame must not kill listening
                self.stats.errors += 1
                _log.warning("wake word engine error", extra={"error": str(exc)})
                continue

            if detection is None:
                self._streak = 0
                continue

            if detection.confidence < self.config.min_confidence:
                self.stats.suppressed += 1
                continue

            # Require N consecutive positive frames. Raising this is the fix for
            # a listener that keeps waking up to a television.
            self._streak += 1
            if self._streak < self.config.consecutive_frames:
                continue
            self._streak = 0

            now = loop.time()
            if now - self._last_detection < self.config.cooldown_s:
                self.stats.suppressed += 1
                _log.debug("wake word suppressed by cooldown")
                continue
            self._last_detection = now

            self.stats.detections += 1
            self._metrics.increment("wakeword.detections", engine=self.engine.name)
            _log.info("wake word detected", extra=detection.to_dict())
            if self._events is not None:
                await self._events.emit(
                    "wakeword.detected", source="wakeword", **detection.to_dict()
                )
            with contextlib.suppress(asyncio.QueueFull):
                self._detections.put_nowait(detection)
            self.engine.reset()

    def describe(self) -> dict[str, Any]:
        return {
            "engine": self.engine.name,
            "available": self.engine.available,
            "keyword": self.config.keyword,
            "sensitivity": self.config.sensitivity,
            "consecutive_frames": self.config.consecutive_frames,
            "cooldown_s": self.config.cooldown_s,
            "push_to_talk": self.config.push_to_talk,
            "paused": self._paused,
            "stats": self.stats.to_dict(),
        }


__all__ = ["ListenerStats", "WakeWordListener"]
