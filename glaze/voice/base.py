"""Speech-to-text and text-to-speech contracts.

Providers are swapped through configuration alone (``voice.stt.provider``,
``voice.tts.provider``).  Both protocols support streaming: STT yields partial
transcripts so the UI can show words as they are spoken, and TTS yields audio
chunks so playback starts before the whole sentence is synthesised — which is
what makes a spoken reply feel immediate rather than laggy.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass

from glaze.voice.audio import AudioFrame


@dataclass(slots=True)
class Transcript:
    """A recognition result, partial or final."""

    text: str
    is_final: bool = True
    confidence: float = 1.0
    language: str | None = None
    duration_ms: float = 0.0

    @property
    def empty(self) -> bool:
        return not self.text.strip()


@dataclass(slots=True)
class SpeechAudio:
    """Synthesised speech."""

    pcm: bytes
    sample_rate: int = 22050
    #: Format hint when the backend returns an encoded container instead of PCM.
    encoding: str = "pcm_s16le"


class SttProvider(ABC):
    """Speech recognition."""

    name: str = "stt"

    @abstractmethod
    async def transcribe(self, pcm: bytes, *, sample_rate: int = 16000) -> Transcript:
        """Transcribe a complete utterance."""

    async def stream(
        self, frames: AsyncIterator[AudioFrame], *, sample_rate: int = 16000
    ) -> AsyncIterator[Transcript]:
        """Stream transcripts as audio arrives.

        The default buffers everything and transcribes once, so a
        non-streaming backend still satisfies the interface.
        """
        chunks: list[bytes] = []
        async for frame in frames:
            chunks.append(frame.pcm)
        yield await self.transcribe(b"".join(chunks), sample_rate=sample_rate)

    @property
    def available(self) -> bool:
        return True

    async def aclose(self) -> None:
        return None


class TtsProvider(ABC):
    """Speech synthesis."""

    name: str = "tts"

    @abstractmethod
    async def synthesize(self, text: str, *, voice: str | None = None) -> SpeechAudio:
        """Synthesise a complete utterance."""

    async def stream(
        self, text: str, *, voice: str | None = None
    ) -> AsyncIterator[SpeechAudio]:
        """Stream synthesised audio; defaults to one chunk."""
        yield await self.synthesize(text, voice=voice)

    async def voices(self) -> list[str]:
        return []

    @property
    def available(self) -> bool:
        return True

    async def aclose(self) -> None:
        return None


class NullStt(SttProvider):
    """Recognises nothing — used when no backend is installed."""

    name = "null"

    async def transcribe(self, pcm: bytes, *, sample_rate: int = 16000) -> Transcript:
        return Transcript(text="", is_final=True, confidence=0.0)

    @property
    def available(self) -> bool:
        return False


class NullTts(TtsProvider):
    """Produces silence — the assistant still replies in text."""

    name = "null"

    async def synthesize(self, text: str, *, voice: str | None = None) -> SpeechAudio:
        return SpeechAudio(pcm=b"", sample_rate=22050)

    @property
    def available(self) -> bool:
        return False


class EchoStt(SttProvider):
    """Returns scripted transcripts — the STT test double."""

    name = "echo"

    def __init__(self, transcripts: list[str] | None = None) -> None:
        self._queue = list(transcripts or [])
        self.calls: list[int] = []

    def push(self, *texts: str) -> EchoStt:
        self._queue.extend(texts)
        return self

    async def transcribe(self, pcm: bytes, *, sample_rate: int = 16000) -> Transcript:
        self.calls.append(len(pcm))
        text = self._queue.pop(0) if self._queue else ""
        return Transcript(text=text, is_final=True, confidence=1.0 if text else 0.0)


class RecordingTts(TtsProvider):
    """Captures what would have been spoken — the TTS test double."""

    name = "recording"

    def __init__(self) -> None:
        self.spoken: list[str] = []

    async def synthesize(self, text: str, *, voice: str | None = None) -> SpeechAudio:
        self.spoken.append(text)
        from glaze.voice.audio import synth_tone

        return SpeechAudio(pcm=synth_tone(duration_ms=20), sample_rate=16000)


__all__ = [
    "EchoStt",
    "NullStt",
    "NullTts",
    "RecordingTts",
    "SpeechAudio",
    "SttProvider",
    "Transcript",
    "TtsProvider",
]
