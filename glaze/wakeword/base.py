"""Wake-word engine contract.

An engine consumes audio frames and reports when the trigger phrase was heard.
Engines are frame-at-a-time and stateless-looking on purpose: that lets the
listener feed the same frame stream to several consumers and keeps idle CPU low.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from glaze.core.types import utc_now
from glaze.voice.audio import AudioFrame


@dataclass(slots=True)
class Detection:
    """A wake-word hit."""

    keyword: str
    confidence: float = 1.0
    engine: str = "unknown"
    at: datetime = field(default_factory=utc_now)
    #: Audio captured just before the trigger — engines that transcribe use it
    #: to recover a command spoken in the same breath ("Glaze, what time is it").
    preroll: bytes = b""
    #: Anything the utterance contained after the wake word, if known.
    trailing_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "keyword": self.keyword,
            "confidence": round(self.confidence, 3),
            "engine": self.engine,
            "at": self.at.isoformat(),
            "trailing_text": self.trailing_text,
        }


class WakeWordEngine(ABC):
    """Detects a trigger phrase in a stream of audio frames."""

    name: str = "engine"

    def __init__(self, keyword: str = "glaze", *, sensitivity: float = 0.6) -> None:
        self.keyword = keyword
        self.sensitivity = sensitivity

    @property
    def required_sample_rate(self) -> int:
        """Sample rate the engine needs; the listener resamples if it must."""
        return 16000

    @property
    def frame_length(self) -> int | None:
        """Exact samples per frame the engine requires, or ``None`` for any."""
        return None

    @property
    def available(self) -> bool:
        return True

    @abstractmethod
    async def process(self, frame: AudioFrame) -> Detection | None:
        """Feed one frame; return a :class:`Detection` when the word is heard."""

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    def set_sensitivity(self, value: float) -> None:
        self.sensitivity = max(0.0, min(1.0, value))

    def reset(self) -> None:
        """Clear internal state after a detection or a pause."""
        return None


class NullWakeWordEngine(WakeWordEngine):
    """Never fires — used when wake word is disabled or unavailable."""

    name = "null"

    @property
    def available(self) -> bool:
        return False

    async def process(self, frame: AudioFrame) -> Detection | None:
        return None


class ManualWakeWordEngine(WakeWordEngine):
    """Fires only when :meth:`trigger` is called.

    Backs push-to-talk, the ``glaze listen --once`` flow and every wake-word
    test — no audio required.
    """

    name = "manual"

    def __init__(self, keyword: str = "glaze", **kwargs: Any) -> None:
        super().__init__(keyword, **kwargs)
        self._pending: Detection | None = None

    def trigger(self, *, trailing_text: str = "") -> None:
        self._pending = Detection(
            keyword=self.keyword, confidence=1.0, engine=self.name, trailing_text=trailing_text
        )

    async def process(self, frame: AudioFrame) -> Detection | None:
        detection, self._pending = self._pending, None
        return detection


__all__ = ["Detection", "ManualWakeWordEngine", "NullWakeWordEngine", "WakeWordEngine"]
