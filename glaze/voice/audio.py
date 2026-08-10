"""Audio capture and playback.

Everything upstream (wake word, VAD, STT) consumes :class:`AudioFrame` objects
from an :class:`AudioSource`, so the same code drives a real microphone, a WAV
file or a synthetic test signal.  That is what makes the voice stack testable
without hardware.

Frames are 16-bit mono PCM at a fixed sample rate — the format every wake-word
engine and speech recogniser accepts.
"""

from __future__ import annotations

import array
import asyncio
import contextlib
import math
import wave
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from glaze.core.errors import AudioError, DependencyMissing
from glaze.core.optional import have
from glaze.observability.logging import get_logger

_log = get_logger("voice.audio")

DEFAULT_SAMPLE_RATE = 16000
DEFAULT_FRAME_MS = 32


@dataclass(slots=True)
class AudioFrame:
    """A short block of 16-bit mono PCM."""

    pcm: bytes
    sample_rate: int = DEFAULT_SAMPLE_RATE
    #: Sequence number since the source started; useful for debugging drops.
    index: int = 0

    @property
    def samples(self) -> int:
        return len(self.pcm) // 2

    @property
    def duration_ms(self) -> float:
        return self.samples / self.sample_rate * 1000 if self.sample_rate else 0.0

    def to_int16(self) -> array.array:
        values = array.array("h")
        values.frombytes(self.pcm)
        return values

    @property
    def rms(self) -> float:
        """Root-mean-square amplitude, normalised to 0..1.

        This is the cheap signal the energy VAD and the fallback wake-word
        engine run on — computing it in pure Python costs microseconds per
        frame, which is what keeps idle CPU near zero.
        """
        values = self.to_int16()
        if not values:
            return 0.0
        total = 0
        for value in values:
            total += value * value
        return math.sqrt(total / len(values)) / 32768.0

    @property
    def peak(self) -> float:
        values = self.to_int16()
        return (max(abs(v) for v in values) / 32768.0) if values else 0.0


@runtime_checkable
class AudioSource(Protocol):
    """Anything that yields audio frames."""

    sample_rate: int

    async def start(self) -> None: ...

    async def stop(self) -> None: ...

    def frames(self) -> AsyncIterator[AudioFrame]: ...


class NullAudioSource:
    """Silence generator — the default when no microphone is available.

    Used in tests and on headless machines: the voice pipeline still starts and
    reports itself as unavailable rather than crashing.
    """

    def __init__(
        self,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        frame_ms: int = DEFAULT_FRAME_MS,
        *,
        frames_to_emit: int | None = 0,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self._running = False
        self._frames_to_emit = frames_to_emit

    async def start(self) -> None:
        self._running = True

    async def stop(self) -> None:
        self._running = False

    async def frames(self) -> AsyncIterator[AudioFrame]:
        size = int(self.sample_rate * self.frame_ms / 1000) * 2
        emitted = 0
        while self._running:
            if self._frames_to_emit is not None and emitted >= self._frames_to_emit:
                await asyncio.sleep(0.05)
                continue
            await asyncio.sleep(self.frame_ms / 1000)
            emitted += 1
            yield AudioFrame(pcm=b"\x00" * size, sample_rate=self.sample_rate, index=emitted)


class BufferAudioSource:
    """Replays a fixed PCM buffer — the workhorse of the voice test-suite."""

    def __init__(
        self,
        pcm: bytes,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        frame_ms: int = DEFAULT_FRAME_MS,
        *,
        loop: bool = False,
        realtime: bool = False,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self._pcm = pcm
        self._loop = loop
        self._realtime = realtime
        self._running = False

    @classmethod
    def from_wav(cls, path: str | Path, **kwargs: Any) -> BufferAudioSource:
        with wave.open(str(path), "rb") as handle:
            if handle.getsampwidth() != 2 or handle.getnchannels() != 1:
                raise AudioError(f"{path} must be 16-bit mono PCM")
            return cls(handle.readframes(handle.getnframes()), handle.getframerate(), **kwargs)

    async def start(self) -> None:
        self._running = True

    async def stop(self) -> None:
        self._running = False

    async def frames(self) -> AsyncIterator[AudioFrame]:
        size = int(self.sample_rate * self.frame_ms / 1000) * 2
        index = 0
        while self._running:
            offset = 0
            while offset < len(self._pcm) and self._running:
                chunk = self._pcm[offset : offset + size]
                offset += size
                index += 1
                if self._realtime:
                    await asyncio.sleep(self.frame_ms / 1000)
                else:
                    await asyncio.sleep(0)
                yield AudioFrame(pcm=chunk, sample_rate=self.sample_rate, index=index)
            if not self._loop:
                return


class MicrophoneSource:
    """Live microphone capture via ``sounddevice``.

    The PortAudio callback runs on its own thread and must never block, so it
    only does a thread-safe queue put; all processing happens on the loop.
    """

    def __init__(
        self,
        *,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        frame_ms: int = DEFAULT_FRAME_MS,
        device: str | int | None = None,
        queue_size: int = 64,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.device = device
        self._queue: asyncio.Queue[AudioFrame] = asyncio.Queue(maxsize=queue_size)
        self._stream: Any = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._index = 0
        self._dropped = 0

    @property
    def blocksize(self) -> int:
        return int(self.sample_rate * self.frame_ms / 1000)

    async def start(self) -> None:
        if not have("sounddevice"):
            raise DependencyMissing("sounddevice", feature="microphone capture", extra="voice")
        import sounddevice  # noqa: PLC0415

        self._loop = asyncio.get_running_loop()

        def _callback(indata: Any, _frames: int, _time: Any, status: Any) -> None:
            if status:  # over/underflow — log once in a while, never raise
                _log.debug("audio callback status", extra={"status": str(status)})
            frame = AudioFrame(
                pcm=bytes(indata), sample_rate=self.sample_rate, index=self._index
            )
            self._index += 1
            loop = self._loop
            if loop is None:
                return
            # RuntimeError here means the loop closed during shutdown.
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(self._push, frame)

        try:
            self._stream = sounddevice.RawInputStream(
                samplerate=self.sample_rate,
                blocksize=self.blocksize,
                device=self.device,
                dtype="int16",
                channels=1,
                callback=_callback,
            )
            self._stream.start()
        except Exception as exc:  # noqa: BLE001 - device errors are common and varied
            raise AudioError(
                f"could not open the microphone: {exc}",
                details={"device": self.device, "sample_rate": self.sample_rate},
            ) from exc
        _log.info(
            "microphone open",
            extra={"device": str(self.device or "default"), "sample_rate": self.sample_rate},
        )

    def _push(self, frame: AudioFrame) -> None:
        if self._queue.full():
            # Drop the oldest frame: for wake-word and VAD, being current
            # matters far more than being complete.
            with contextlib.suppress(asyncio.QueueEmpty):
                self._queue.get_nowait()
            self._dropped += 1
        self._queue.put_nowait(frame)

    async def stop(self) -> None:
        if self._stream is not None:
            with contextlib.suppress(Exception):
                self._stream.stop()
                self._stream.close()
            self._stream = None
        if self._dropped:
            _log.debug("audio frames dropped", extra={"count": self._dropped})

    async def frames(self) -> AsyncIterator[AudioFrame]:
        while True:
            yield await self._queue.get()

    @staticmethod
    def list_devices() -> list[dict[str, Any]]:
        """Enumerate input devices for ``glaze doctor`` and config help."""
        if not have("sounddevice"):
            return []
        import sounddevice  # noqa: PLC0415

        devices = []
        for index, device in enumerate(sounddevice.query_devices()):
            if device.get("max_input_channels", 0) > 0:
                devices.append(
                    {
                        "index": index,
                        "name": device.get("name"),
                        "channels": device.get("max_input_channels"),
                        "sample_rate": int(device.get("default_samplerate", 0)),
                    }
                )
        return devices


class AudioSink:
    """Plays PCM through the speakers, interruptibly.

    :meth:`stop` is what makes barge-in possible: the pipeline calls it the
    moment the user starts speaking, and playback ends within one block.
    """

    def __init__(self, *, sample_rate: int = 22050, device: str | int | None = None) -> None:
        self.sample_rate = sample_rate
        self.device = device
        self._playing = False
        self._cancel = asyncio.Event()

    @property
    def playing(self) -> bool:
        return self._playing

    async def play(self, pcm: bytes, *, sample_rate: int | None = None) -> bool:
        """Play a buffer. Returns ``False`` if it was interrupted."""
        if not pcm:
            return True
        if not have("sounddevice"):
            raise DependencyMissing("sounddevice", feature="audio playback", extra="voice")
        import numpy as np  # noqa: PLC0415
        import sounddevice  # noqa: PLC0415

        rate = sample_rate or self.sample_rate
        samples = np.frombuffer(pcm, dtype=np.int16)
        self._cancel.clear()
        self._playing = True
        try:
            block = rate // 10  # 100ms blocks: fine-grained enough to stop fast
            stream = sounddevice.OutputStream(
                samplerate=rate, channels=1, dtype="int16", device=self.device
            )
            stream.start()
            try:
                for offset in range(0, len(samples), block):
                    if self._cancel.is_set():
                        return False
                    await asyncio.to_thread(stream.write, samples[offset : offset + block])
            finally:
                await asyncio.to_thread(stream.stop)
                stream.close()
        finally:
            self._playing = False
        return True

    def stop(self) -> None:
        """Interrupt playback immediately (barge-in)."""
        self._cancel.set()


def pcm_to_wav(pcm: bytes, sample_rate: int = DEFAULT_SAMPLE_RATE) -> bytes:
    """Wrap raw PCM in a WAV container — most STT APIs want a real file."""
    import io

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm)
    return buffer.getvalue()


def concat(frames: Sequence[AudioFrame]) -> bytes:
    return b"".join(f.pcm for f in frames)


def synth_tone(
    frequency: float = 440.0,
    duration_ms: int = 500,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    amplitude: float = 0.3,
) -> bytes:
    """Generate a sine tone — test fixture and audible fallback for TTS."""
    count = int(sample_rate * duration_ms / 1000)
    values = array.array(
        "h",
        (
            int(amplitude * 32767 * math.sin(2 * math.pi * frequency * i / sample_rate))
            for i in range(count)
        ),
    )
    return values.tobytes()


__all__ = [
    "DEFAULT_FRAME_MS",
    "DEFAULT_SAMPLE_RATE",
    "AudioFrame",
    "AudioSink",
    "AudioSource",
    "BufferAudioSource",
    "MicrophoneSource",
    "NullAudioSource",
    "concat",
    "pcm_to_wav",
    "synth_tone",
]
