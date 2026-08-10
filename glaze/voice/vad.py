"""Voice activity detection and utterance segmentation.

VAD decides *when the user is talking*, which drives three things: gating the
wake-word engine so it only runs on speech, knowing when an utterance has ended
so transcription can finish, and detecting barge-in so the assistant stops
talking the instant the user does.

``webrtcvad`` is used when installed; otherwise an adaptive energy detector
that calibrates its noise floor from the first second of audio.  The energy
detector is less accurate but has no dependencies and costs almost nothing per
frame, which matters for an always-on listener.
"""

from __future__ import annotations

from collections import deque
from collections.abc import AsyncIterator
from dataclasses import dataclass
from enum import Enum
from typing import Any

from glaze.config.schema import VadConfig
from glaze.core.optional import have
from glaze.observability.logging import get_logger
from glaze.voice.audio import AudioFrame, concat

_log = get_logger("voice.vad")


class SpeechState(str, Enum):
    SILENCE = "silence"
    SPEAKING = "speaking"


@dataclass(slots=True)
class Utterance:
    """A complete stretch of speech, ready for transcription."""

    pcm: bytes
    sample_rate: int
    duration_ms: float
    #: Peak RMS during the utterance — useful for rejecting distant chatter.
    energy: float = 0.0

    @property
    def is_empty(self) -> bool:
        return len(self.pcm) < 2


class VoiceActivityDetector:
    """Frame-level speech/silence classification."""

    def __init__(self, config: VadConfig | None = None, *, sample_rate: int = 16000) -> None:
        self.config = config or VadConfig()
        self.sample_rate = sample_rate
        self._backend = self._select(self.config.backend)
        self._webrtc: Any = None
        #: Rolling noise floor for the energy backend.
        self._noise_floor = self.config.energy_threshold
        self._calibration: deque[float] = deque(maxlen=30)
        if self._backend == "webrtc":
            import webrtcvad  # noqa: PLC0415

            self._webrtc = webrtcvad.Vad(self.config.aggressiveness)

    @staticmethod
    def _select(preference: str) -> str:
        if preference != "auto":
            return preference
        return "webrtc" if have("webrtcvad") else "energy"

    @property
    def backend(self) -> str:
        return self._backend

    def is_speech(self, frame: AudioFrame) -> bool:
        """Classify one frame."""
        if self._backend == "null":
            return False
        if self._backend == "webrtc" and self._webrtc is not None:
            # webrtcvad accepts only 10/20/30ms frames at 8/16/32/48kHz.
            for window_ms in (30, 20, 10):
                size = int(frame.sample_rate * window_ms / 1000) * 2
                if len(frame.pcm) >= size:
                    try:
                        return self._webrtc.is_speech(frame.pcm[:size], frame.sample_rate)
                    except Exception:  # noqa: BLE001 - fall through to energy
                        break
        return self._energy_is_speech(frame)

    def _energy_is_speech(self, frame: AudioFrame) -> bool:
        rms = frame.rms
        # Adapt to the room: track the quietest recent frames as the floor.
        self._calibration.append(rms)
        if len(self._calibration) >= 10:
            quiet = sorted(self._calibration)[: max(3, len(self._calibration) // 4)]
            ambient = sum(quiet) / len(quiet)
            self._noise_floor = 0.9 * self._noise_floor + 0.1 * ambient
        threshold = max(self.config.energy_threshold, self._noise_floor * 3.0)
        return rms > threshold

    def reset(self) -> None:
        self._calibration.clear()
        self._noise_floor = self.config.energy_threshold


class UtteranceSegmenter:
    """Turns a frame stream into complete utterances.

    Keeps a short pre-roll buffer so the first syllable — spoken before the
    detector fires — is not clipped, which is the single most common cause of
    "it didn't hear the first word".
    """

    def __init__(
        self,
        detector: VoiceActivityDetector | None = None,
        *,
        config: VadConfig | None = None,
        sample_rate: int = 16000,
        max_utterance_ms: int = 30000,
        preroll_ms: int = 300,
    ) -> None:
        self.config = config or (detector.config if detector else VadConfig())
        self.detector = detector or VoiceActivityDetector(self.config, sample_rate=sample_rate)
        self.sample_rate = sample_rate
        self.max_utterance_ms = max_utterance_ms
        self.state = SpeechState.SILENCE
        self._preroll: deque[AudioFrame] = deque(maxlen=max(1, preroll_ms // 20))
        self._collected: list[AudioFrame] = []
        self._silence_ms = 0.0
        self._speech_ms = 0.0
        self._peak = 0.0

    def feed(self, frame: AudioFrame) -> Utterance | None:
        """Feed one frame; returns an :class:`Utterance` when speech ends."""
        speaking = self.detector.is_speech(frame)

        if self.state is SpeechState.SILENCE:
            self._preroll.append(frame)
            if speaking:
                self.state = SpeechState.SPEAKING
                self._collected = [*self._preroll]
                self._preroll.clear()
                self._silence_ms = 0.0
                self._speech_ms = frame.duration_ms
                self._peak = frame.rms
            return None

        # Speaking.
        self._collected.append(frame)
        self._peak = max(self._peak, frame.rms)
        if speaking:
            self._speech_ms += frame.duration_ms
            self._silence_ms = 0.0
        else:
            self._silence_ms += frame.duration_ms

        total_ms = sum(f.duration_ms for f in self._collected)
        ended = self._silence_ms >= self.config.silence_ms
        overlong = total_ms >= self.max_utterance_ms

        if not (ended or overlong):
            return None

        utterance = self._finish()
        if overlong:
            _log.debug("utterance hit the length cap", extra={"ms": total_ms})
        # Too short to be speech: almost always a cough, a door or a keystroke.
        if self._speech_ms < self.config.min_speech_ms:
            self.reset()
            return None
        self.reset()
        return utterance

    def _finish(self) -> Utterance:
        pcm = concat(self._collected)
        return Utterance(
            pcm=pcm,
            sample_rate=self.sample_rate,
            duration_ms=len(pcm) / 2 / self.sample_rate * 1000 if self.sample_rate else 0.0,
            energy=self._peak,
        )

    def reset(self) -> None:
        self.state = SpeechState.SILENCE
        self._collected = []
        self._preroll.clear()
        self._silence_ms = 0.0
        self._speech_ms = 0.0
        self._peak = 0.0

    async def segment(self, frames: AsyncIterator[AudioFrame]) -> AsyncIterator[Utterance]:
        """Yield utterances from a frame stream."""
        async for frame in frames:
            utterance = self.feed(frame)
            if utterance is not None and not utterance.is_empty:
                yield utterance


__all__ = [
    "SpeechState",
    "Utterance",
    "UtteranceSegmenter",
    "VoiceActivityDetector",
]
