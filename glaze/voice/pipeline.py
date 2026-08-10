"""Full-duplex voice interaction.

The loop is:

    wake word → listen → transcribe → agent → speak
                  ↑                              │
                  └────── follow-up window ──────┘

Two properties make it feel like a conversation rather than a command line:

**Barge-in.** While the assistant is speaking, the microphone stays open and a
VAD watches for the user. The instant they start talking, playback stops and the
in-flight agent run is cancelled. Without this, interrupting means waiting for a
paragraph of synthesised speech to finish.

**Follow-up window.** After a reply, the wake word is optional for a few
seconds, so "Glaze, what's the weather?" → "…" → "and tomorrow?" works.

Every stage is injected, so the whole pipeline runs in tests against a buffer
audio source, a scripted STT and a recording TTS — no hardware, no network.
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass
from enum import Enum
from typing import Any

from glaze.config.schema import VoiceConfig
from glaze.core.events import EventBus
from glaze.core.lifecycle import BaseService
from glaze.core.types import Modality
from glaze.observability.logging import get_logger
from glaze.voice.audio import AudioFrame, AudioSink, AudioSource, NullAudioSource
from glaze.voice.base import SttProvider, TtsProvider
from glaze.voice.tts import SystemTts, split_sentences
from glaze.voice.vad import UtteranceSegmenter, VoiceActivityDetector
from glaze.wakeword.listener import WakeWordListener

_log = get_logger("voice.pipeline")


class VoiceState(str, Enum):
    IDLE = "idle"
    """Waiting for the wake word."""

    LISTENING = "listening"
    """Capturing the user's request."""

    THINKING = "thinking"
    """The agent is working."""

    SPEAKING = "speaking"
    """Playing the reply (interruptible)."""


@dataclass
class VoiceStats:
    utterances: int = 0
    interruptions: int = 0
    empty_transcripts: int = 0
    spoken_replies: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "utterances": self.utterances,
            "interruptions": self.interruptions,
            "empty_transcripts": self.empty_transcripts,
            "spoken_replies": self.spoken_replies,
        }


class VoicePipeline(BaseService):
    """Turns speech into agent runs and agent answers back into speech."""

    name = "voice"

    def __init__(
        self,
        *,
        agent: Any,
        stt: SttProvider,
        tts: TtsProvider,
        source: AudioSource | None = None,
        sink: AudioSink | None = None,
        listener: WakeWordListener | None = None,
        config: VoiceConfig | None = None,
        events: EventBus | None = None,
    ) -> None:
        super().__init__()
        self.agent = agent
        self.stt = stt
        self.tts = tts
        self.config = config or VoiceConfig()
        self.source = source or NullAudioSource()
        self.sink = sink or AudioSink(device=self.config.output_device)
        self.listener = listener
        self._events = events
        self.state = VoiceState.IDLE
        self.stats = VoiceStats()

        self._segmenter = UtteranceSegmenter(
            config=self.config.vad, sample_rate=getattr(self.source, "sample_rate", 16000),
            max_utterance_ms=int(self.config.max_utterance_s * 1000),
        )
        #: Separate detector for barge-in, so its adaptive state is not
        #: disturbed by the segmenter's.
        self._barge_vad = VoiceActivityDetector(self.config.vad)
        self._barge_streak = 0
        self._speaking_task: asyncio.Task[None] | None = None

    # -- lifecycle --------------------------------------------------------- #
    async def _on_start(self) -> None:
        if self.listener is None:
            await self.source.start()
        _log.info(
            "voice pipeline ready",
            extra={
                "stt": self.stt.name,
                "tts": self.tts.name,
                "vad": self._segmenter.detector.backend,
                "barge_in": self.config.barge_in,
            },
        )

    async def _on_stop(self) -> None:
        self.sink.stop()
        if isinstance(self.tts, SystemTts):
            self.tts.stop()
        if self.listener is None:
            await self.source.stop()
        with contextlib.suppress(Exception):
            await self.stt.aclose()
            await self.tts.aclose()

    @property
    def available(self) -> bool:
        return self.stt.available

    # -- main loop --------------------------------------------------------- #
    async def run_forever(self) -> None:
        """Wake → listen → answer, indefinitely."""
        if self.listener is None:
            raise RuntimeError("run_forever needs a wake word listener")
        async for detection in self.listener.detections():
            with contextlib.suppress(asyncio.CancelledError):
                await self.handle_detection(detection)

    async def handle_detection(self, detection: Any) -> str | None:
        """Handle one wake-word hit end to end; returns the spoken reply."""
        trailing = (getattr(detection, "trailing_text", "") or "").strip()
        if trailing:
            # The user said the wake word and the request in one breath.
            _log.debug("using trailing text from the wake utterance", extra={"text": trailing})
            return await self.handle_request(trailing)

        if self.config.greeting:
            await self.speak(self.config.greeting, interruptible=False)

        transcript = await self.listen_once(timeout=self.config.listen_timeout_s)
        if not transcript:
            self.stats.empty_transcripts += 1
            await self._set_state(VoiceState.IDLE)
            if self.listener is not None:
                self.listener.resume()
            return None
        return await self.handle_request(transcript)

    async def listen_once(self, *, timeout: float | None = None) -> str:
        """Capture and transcribe a single utterance."""
        await self._set_state(VoiceState.LISTENING)
        if self.listener is not None:
            self.listener.pause()  # our own capture owns the mic now

        self._segmenter.reset()
        try:
            utterance = await asyncio.wait_for(self._capture(), timeout)
        except TimeoutError:
            _log.debug("listening timed out with no speech")
            return ""
        finally:
            if self.listener is not None:
                self.listener.resume()

        if utterance is None or utterance.is_empty:
            return ""

        self.stats.utterances += 1
        await self._emit("voice.utterance", duration_ms=round(utterance.duration_ms))
        result = await self.stt.transcribe(utterance.pcm, sample_rate=utterance.sample_rate)
        text = result.text.strip()
        _log.info("transcribed", extra={"text": text, "confidence": result.confidence})
        if text:
            await self._emit("voice.transcript", text=text, confidence=result.confidence)
        return text

    async def _capture(self) -> Any:
        async for frame in self.source.frames():
            utterance = self._segmenter.feed(frame)
            if utterance is not None:
                return utterance
        return None

    async def handle_request(self, text: str) -> str:
        """Run the agent on ``text`` and speak the answer."""
        await self._set_state(VoiceState.THINKING)
        await self._emit("voice.request", text=text)

        # Watch for barge-in while the agent works and while we speak.
        watcher = asyncio.create_task(self._watch_for_interruption(), name="glaze-bargein")
        try:
            state = await self.agent.run(text, modality=Modality.VOICE)
            answer = state.answer or state.error or ""
        finally:
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)

        if answer:
            await self.speak(answer)
        await self._set_state(VoiceState.IDLE)
        if self.listener is not None:
            self.listener.resume(follow_up_window=True)
        return answer

    # -- speaking ---------------------------------------------------------- #
    async def speak(self, text: str, *, interruptible: bool = True) -> bool:
        """Speak ``text``. Returns ``False`` if the user interrupted."""
        if not text.strip() or not self.tts.available:
            return True

        await self._set_state(VoiceState.SPEAKING)
        await self._emit("voice.speaking", text=text[:200])

        watcher: asyncio.Task[None] | None = None
        if interruptible and self.config.barge_in:
            watcher = asyncio.create_task(self._watch_for_interruption(), name="glaze-bargein")

        completed = True
        try:
            # Sentence-by-sentence so playback starts fast and an interruption
            # lands within a sentence rather than a paragraph.
            for sentence in split_sentences(text):
                if self.sink.playing and not completed:
                    break
                if isinstance(self.tts, SystemTts):
                    completed = await self.tts.speak(sentence)
                else:
                    audio = await self.tts.synthesize(sentence)
                    if not audio.pcm:
                        continue
                    completed = await self.sink.play(audio.pcm, sample_rate=audio.sample_rate)
                if not completed:
                    self.stats.interruptions += 1
                    break
        except Exception as exc:  # noqa: BLE001 - speech failing must not lose the answer
            _log.warning("speech synthesis failed", extra={"error": str(exc)})
            completed = False
        finally:
            if watcher is not None:
                watcher.cancel()
                await asyncio.gather(watcher, return_exceptions=True)

        if completed:
            self.stats.spoken_replies += 1
        await self._emit("voice.spoken", completed=completed)
        return completed

    def interrupt(self) -> None:
        """Stop speaking and cancel the current run (barge-in, Ctrl-C)."""
        self.sink.stop()
        if isinstance(self.tts, SystemTts):
            self.tts.stop()
        cancel = getattr(self.agent, "cancel", None)
        if callable(cancel):
            cancel("the user interrupted")

    async def _watch_for_interruption(self) -> None:
        """Cancel playback when the user starts speaking over the assistant."""
        if not self.config.barge_in:
            return
        self._barge_streak = 0
        try:
            async for frame in self.source.frames():
                if self.state not in (VoiceState.SPEAKING, VoiceState.THINKING):
                    return
                if self._is_user_speaking(frame):
                    self._barge_streak += 1
                    # Several frames in a row: a single spike is a keystroke or
                    # the assistant's own audio bleeding into the mic.
                    if self._barge_streak >= 4:
                        _log.info("barge-in detected")
                        await self._emit("voice.interrupted")
                        self.interrupt()
                        return
                else:
                    self._barge_streak = 0
        except asyncio.CancelledError:
            return

    def _is_user_speaking(self, frame: AudioFrame) -> bool:
        # Require clearly-above-threshold audio while we are talking, to avoid
        # triggering on our own output picked up by the microphone.
        if not self._barge_vad.is_speech(frame):
            return False
        return frame.rms > max(self.config.vad.energy_threshold * 2.0, 0.04)

    # -- helpers ----------------------------------------------------------- #
    async def _set_state(self, state: VoiceState) -> None:
        if state is self.state:
            return
        self.state = state
        await self._emit("voice.state", state=state.value)

    async def _emit(self, name: str, **payload: Any) -> None:
        if self._events is not None:
            await self._events.emit(name, source="voice", **payload)

    def describe(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "stt": self.stt.name,
            "stt_available": self.stt.available,
            "tts": self.tts.name,
            "tts_available": self.tts.available,
            "vad": self._segmenter.detector.backend,
            "barge_in": self.config.barge_in,
            "stats": self.stats.to_dict(),
        }


__all__ = ["VoicePipeline", "VoiceState", "VoiceStats"]
