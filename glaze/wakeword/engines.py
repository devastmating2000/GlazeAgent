"""Wake-word engines.

Three real options, chosen automatically by ``wakeword.engine: auto``:

* **Porcupine** (``pvporcupine``) — the best trade-off available: genuinely
  low-power, very low false-accept rate, fully offline. Needs a free Picovoice
  access key, and a custom ``.ppn`` model for the word "Glaze".
* **openWakeWord** — offline, no key, trainable. Slightly heavier per frame.
* **VAD-gated transcription** — the universal fallback: an energy/webrtc VAD
  gate means the recogniser only runs on actual speech (so idle CPU stays near
  zero), and short utterances are transcribed and matched against the keyword
  and its homophones.

The fallback is the reason wake-word works on a fresh install: no key, no model
download, no training. It is less precise than Porcupine, which is why
``consecutive_frames`` and ``cooldown_s`` exist.
"""

from __future__ import annotations

import re
from collections import deque
from typing import Any

from glaze.config.schema import WakeWordConfig
from glaze.core.errors import DependencyMissing
from glaze.core.optional import have
from glaze.observability.logging import get_logger
from glaze.voice.audio import AudioFrame, concat
from glaze.voice.vad import VoiceActivityDetector
from glaze.wakeword.base import (
    Detection,
    ManualWakeWordEngine,
    NullWakeWordEngine,
    WakeWordEngine,
)

_log = get_logger("wakeword.engines")


class PorcupineEngine(WakeWordEngine):
    """Picovoice Porcupine — the recommended production engine."""

    name = "porcupine"

    def __init__(
        self,
        keyword: str = "glaze",
        *,
        sensitivity: float = 0.6,
        access_key: str | None = None,
        model_path: str | None = None,
    ) -> None:
        super().__init__(keyword, sensitivity=sensitivity)
        self.access_key = access_key
        self.model_path = model_path
        self._handle: Any = None
        self._buffer = bytearray()

    @property
    def available(self) -> bool:
        return have("pvporcupine") and bool(self.access_key)

    @property
    def required_sample_rate(self) -> int:
        return self._handle.sample_rate if self._handle else 16000

    @property
    def frame_length(self) -> int | None:
        return self._handle.frame_length if self._handle else 512

    async def start(self) -> None:
        if not have("pvporcupine"):
            raise DependencyMissing("pvporcupine", feature="wake word detection", extra="wakeword")
        import pvporcupine  # noqa: PLC0415

        if not self.access_key:
            raise DependencyMissing(
                "a Picovoice access key",
                feature="the porcupine wake word engine",
            )
        kwargs: dict[str, Any] = {
            "access_key": self.access_key,
            "sensitivities": [self.sensitivity],
        }
        if self.model_path:
            kwargs["keyword_paths"] = [str(self.model_path)]
        else:
            # "Glaze" is not a built-in keyword; fall back to the closest one
            # and tell the user how to get the real thing.
            builtin = "computer" if "computer" in pvporcupine.KEYWORDS else sorted(pvporcupine.KEYWORDS)[0]
            kwargs["keywords"] = [builtin]
            _log.warning(
                "no custom Porcupine model for %r; using the built-in keyword %r instead. "
                "Train a .ppn for your wake word at console.picovoice.ai and set "
                "wakeword.model_path.",
                self.keyword,
                builtin,
            )
        self._handle = pvporcupine.create(**kwargs)

    async def stop(self) -> None:
        if self._handle is not None:
            self._handle.delete()
            self._handle = None

    async def process(self, frame: AudioFrame) -> Detection | None:
        if self._handle is None:
            return None
        import struct  # noqa: PLC0415

        # Porcupine demands exactly frame_length samples; buffer to fit.
        self._buffer.extend(frame.pcm)
        needed = self._handle.frame_length * 2
        detection: Detection | None = None
        while len(self._buffer) >= needed:
            chunk = bytes(self._buffer[:needed])
            del self._buffer[:needed]
            samples = struct.unpack_from(f"{self._handle.frame_length}h", chunk)
            if self._handle.process(samples) >= 0:
                detection = Detection(
                    keyword=self.keyword, confidence=1.0, engine=self.name
                )
        return detection

    def reset(self) -> None:
        self._buffer.clear()


class OpenWakeWordEngine(WakeWordEngine):
    """openWakeWord — offline, no key required."""

    name = "openwakeword"

    def __init__(
        self,
        keyword: str = "glaze",
        *,
        sensitivity: float = 0.6,
        model_path: str | None = None,
    ) -> None:
        super().__init__(keyword, sensitivity=sensitivity)
        self.model_path = model_path
        self._model: Any = None

    @property
    def available(self) -> bool:
        return have("openwakeword")

    async def start(self) -> None:
        if not have("openwakeword"):
            raise DependencyMissing("openwakeword", feature="wake word detection", extra="wakeword")
        import openwakeword  # noqa: PLC0415
        from openwakeword.model import Model  # noqa: PLC0415

        try:
            openwakeword.utils.download_models()
        except Exception as exc:  # noqa: BLE001 - offline installs already have them
            _log.debug("openwakeword model download skipped", extra={"error": str(exc)})
        self._model = (
            Model(wakeword_models=[self.model_path]) if self.model_path else Model()
        )

    async def stop(self) -> None:
        self._model = None

    async def process(self, frame: AudioFrame) -> Detection | None:
        if self._model is None:
            return None
        import numpy as np  # noqa: PLC0415

        scores = self._model.predict(np.frombuffer(frame.pcm, dtype=np.int16))
        for name, score in scores.items():
            if score >= self.sensitivity:
                return Detection(
                    keyword=name, confidence=float(score), engine=self.name
                )
        return None

    def reset(self) -> None:
        if self._model is not None and hasattr(self._model, "reset"):
            self._model.reset()


class TranscriptionEngine(WakeWordEngine):
    """VAD-gated transcription fallback.

    Runs a cheap voice-activity gate over every frame and only invokes the
    speech recogniser on a completed short utterance, so the CPU cost while the
    room is quiet is a few RMS computations per second.

    When the wake word *and* a command arrive together ("Glaze, what's the
    weather"), the remainder of the transcript is returned in
    :attr:`Detection.trailing_text` and the pipeline uses it directly instead of
    prompting again.
    """

    name = "transcription"

    def __init__(
        self,
        keyword: str = "glaze",
        *,
        sensitivity: float = 0.6,
        aliases: tuple[str, ...] = (),
        stt: Any = None,
        vad: VoiceActivityDetector | None = None,
        max_utterance_ms: int = 3000,
        silence_ms: int = 400,
    ) -> None:
        super().__init__(keyword, sensitivity=sensitivity)
        self.aliases = tuple({keyword.lower(), *(a.lower() for a in aliases)})
        self._stt = stt
        self._vad = vad or VoiceActivityDetector()
        self._collected: list[AudioFrame] = []
        self._silence_ms = 0.0
        self._speaking = False
        self.max_utterance_ms = max_utterance_ms
        self.silence_ms = silence_ms
        self._preroll: deque[AudioFrame] = deque(maxlen=8)

    @property
    def available(self) -> bool:
        return self._stt is not None and getattr(self._stt, "available", False)

    async def process(self, frame: AudioFrame) -> Detection | None:
        speaking = self._vad.is_speech(frame)

        if not self._speaking:
            self._preroll.append(frame)
            if speaking:
                self._speaking = True
                self._collected = [*self._preroll, frame]
                self._preroll.clear()
                self._silence_ms = 0.0
            return None

        self._collected.append(frame)
        if speaking:
            self._silence_ms = 0.0
        else:
            self._silence_ms += frame.duration_ms

        total_ms = sum(f.duration_ms for f in self._collected)
        if self._silence_ms < self.silence_ms and total_ms < self.max_utterance_ms:
            return None

        pcm = concat(self._collected)
        self._collected = []
        self._speaking = False
        self._silence_ms = 0.0

        if self._stt is None or len(pcm) < frame.sample_rate:  # under ~0.5s
            return None

        transcript = await self._stt.transcribe(pcm, sample_rate=frame.sample_rate)
        return self._match(transcript.text)

    def _match(self, text: str) -> Detection | None:
        """Look for the keyword at the start of the utterance."""
        normalised = re.sub(r"[^a-z0-9 ]", " ", (text or "").lower()).strip()
        if not normalised:
            return None
        words = normalised.split()
        # Only accept the wake word in the first few words: mid-sentence
        # mentions are almost always background conversation.
        window = " ".join(words[:3])
        for alias in self.aliases:
            if alias in window:
                position = normalised.find(alias)
                trailing = normalised[position + len(alias) :].strip(" ,.")
                return Detection(
                    keyword=self.keyword,
                    confidence=0.8,
                    engine=self.name,
                    trailing_text=trailing,
                )
        return None

    def reset(self) -> None:
        self._collected = []
        self._preroll.clear()
        self._speaking = False
        self._silence_ms = 0.0


class EnergyEngine(WakeWordEngine):
    """Loud-speech trigger of last resort.

    Fires when sustained speech-level audio is detected. It cannot tell "Glaze"
    from any other word, so it is only selected when nothing else is installed
    *and* transcription is unavailable — it exists so ``glaze listen`` does
    something rather than nothing on a bare install.
    """

    name = "energy"

    def __init__(self, keyword: str = "glaze", *, sensitivity: float = 0.6, frames: int = 8) -> None:
        super().__init__(keyword, sensitivity=sensitivity)
        self._vad = VoiceActivityDetector()
        self._streak = 0
        self._required = frames

    async def process(self, frame: AudioFrame) -> Detection | None:
        if self._vad.is_speech(frame):
            self._streak += 1
        else:
            self._streak = 0
        if self._streak >= self._required:
            self._streak = 0
            return Detection(keyword=self.keyword, confidence=0.3, engine=self.name)
        return None

    def reset(self) -> None:
        self._streak = 0


def create_engine(
    config: WakeWordConfig, *, stt: Any = None
) -> WakeWordEngine:
    """Build the configured wake-word engine.

    ``auto`` prefers accuracy: Porcupine (if keyed) → openWakeWord →
    transcription (if an STT backend exists) → energy → null.
    """
    if not config.enabled:
        return NullWakeWordEngine(config.keyword)
    if config.push_to_talk:
        return ManualWakeWordEngine(config.keyword)

    choice = config.engine
    if choice == "auto":
        if have("pvporcupine") and config.access_key:
            choice = "porcupine"
        elif have("openwakeword"):
            choice = "openwakeword"
        elif stt is not None and getattr(stt, "available", False):
            choice = "transcription"
        else:
            _log.info(
                "no offline wake-word engine installed; falling back to push-to-talk. "
                "Install glaze-agent[wakeword] or an STT backend for hands-free triggering."
            )
            return ManualWakeWordEngine(config.keyword)

    if choice == "porcupine":
        return PorcupineEngine(
            config.keyword,
            sensitivity=config.sensitivity,
            access_key=config.access_key,
            model_path=str(config.model_path) if config.model_path else None,
        )
    if choice == "openwakeword":
        return OpenWakeWordEngine(
            config.keyword,
            sensitivity=config.sensitivity,
            model_path=str(config.model_path) if config.model_path else None,
        )
    if choice == "transcription":
        return TranscriptionEngine(
            config.keyword,
            sensitivity=config.sensitivity,
            aliases=tuple(config.aliases),
            stt=stt,
        )
    if choice == "energy":
        return EnergyEngine(config.keyword, sensitivity=config.sensitivity)
    if choice == "push_to_talk":
        return ManualWakeWordEngine(config.keyword)
    return NullWakeWordEngine(config.keyword)


__all__ = [
    "EnergyEngine",
    "OpenWakeWordEngine",
    "PorcupineEngine",
    "TranscriptionEngine",
    "create_engine",
]
