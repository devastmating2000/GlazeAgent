"""Speech-to-text backends.

* ``faster_whisper`` — local, offline, good quality. The default when installed.
* ``whisper_api`` — OpenAI's transcription endpoint (or any compatible one).
* ``vosk`` — lightweight, fully streaming, runs on very modest hardware.

``auto`` picks the best installed backend and falls back to
:class:`~glaze.voice.base.NullStt`, which reports itself unavailable rather than
raising at startup.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

from glaze.config.schema import SttConfig
from glaze.core.errors import DependencyMissing, ProviderError
from glaze.core.optional import have
from glaze.observability.logging import get_logger
from glaze.voice.audio import AudioFrame, pcm_to_wav
from glaze.voice.base import NullStt, SttProvider, Transcript

_log = get_logger("voice.stt")


class FasterWhisperStt(SttProvider):
    """Local Whisper inference via ``faster-whisper`` (CTranslate2)."""

    name = "faster_whisper"

    def __init__(
        self,
        model: str = "base",
        *,
        device: str = "auto",
        compute_type: str = "int8",
        language: str | None = None,
    ) -> None:
        self.model_name = model
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self._model: Any = None
        self._lock = asyncio.Lock()

    @property
    def available(self) -> bool:
        return have("faster_whisper")

    async def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        async with self._lock:
            if self._model is None:
                if not have("faster_whisper"):
                    raise DependencyMissing(
                        "faster-whisper", feature="local speech recognition", extra="stt"
                    )
                from faster_whisper import WhisperModel  # noqa: PLC0415

                _log.info("loading whisper model", extra={"model": self.model_name})
                # Model load is heavy (disk + CPU); keep it off the event loop.
                self._model = await asyncio.to_thread(
                    WhisperModel,
                    self.model_name,
                    device="auto" if self.device == "auto" else self.device,
                    compute_type=self.compute_type,
                )
        return self._model

    async def transcribe(self, pcm: bytes, *, sample_rate: int = 16000) -> Transcript:
        if not pcm:
            return Transcript(text="", confidence=0.0)
        model = await self._ensure_model()

        def _run() -> tuple[str, float, str]:
            import numpy as np  # noqa: PLC0415

            audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
            segments, info = model.transcribe(
                audio,
                language=self.language,
                beam_size=5,
                vad_filter=True,
                condition_on_previous_text=False,
            )
            parts = list(segments)
            text = " ".join(s.text.strip() for s in parts).strip()
            confidence = (
                sum(getattr(s, "avg_logprob", 0.0) for s in parts) / len(parts) if parts else 0.0
            )
            # avg_logprob is negative; map roughly onto 0..1 for the caller.
            return text, max(0.0, min(1.0, 1.0 + confidence)), getattr(info, "language", "")

        text, confidence, language = await asyncio.to_thread(_run)
        return Transcript(
            text=text,
            is_final=True,
            confidence=confidence,
            language=language or self.language,
            duration_ms=len(pcm) / 2 / sample_rate * 1000,
        )


class WhisperApiStt(SttProvider):
    """OpenAI-compatible ``/audio/transcriptions`` endpoint."""

    name = "whisper_api"

    def __init__(
        self,
        model: str = "whisper-1",
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        language: str | None = None,
        http_client: Any = None,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = (base_url or "https://api.openai.com/v1").rstrip("/")
        self.language = language
        if http_client is None:
            from glaze.core.http import HttpClient

            http_client = HttpClient(timeout=120)
            self._owns_http = True
        else:
            self._owns_http = False
        self._http = http_client

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    async def transcribe(self, pcm: bytes, *, sample_rate: int = 16000) -> Transcript:
        if not pcm:
            return Transcript(text="", confidence=0.0)
        if not self.api_key:
            raise ProviderError("whisper_api needs voice.stt.api_key")

        wav = pcm_to_wav(pcm, sample_rate)
        boundary = "----glazeaudioboundary"
        parts: list[bytes] = []

        def _field(name: str, value: str) -> None:
            parts.append(
                f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'
                f"{value}\r\n".encode()
            )

        _field("model", self.model)
        if self.language:
            _field("language", self.language)
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
            f'filename="audio.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode()
        )
        parts.append(wav)
        parts.append(f"\r\n--{boundary}--\r\n".encode())

        response = await self._http.post(
            f"{self.base_url}/audio/transcriptions",
            data=b"".join(parts),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
            },
            timeout=120,
        )
        if not response.ok:
            raise ProviderError(f"transcription failed ({response.status}): {response.text[:200]}")
        return Transcript(
            text=(response.json().get("text") or "").strip(),
            is_final=True,
            duration_ms=len(pcm) / 2 / sample_rate * 1000,
        )

    async def aclose(self) -> None:
        if self._owns_http:
            await self._http.aclose()


class VoskStt(SttProvider):
    """Vosk — small, fast, genuinely streaming."""

    name = "vosk"

    def __init__(self, model_path: str | None = None, *, sample_rate: int = 16000) -> None:
        self.model_path = model_path
        self.sample_rate = sample_rate
        self._model: Any = None

    @property
    def available(self) -> bool:
        return have("vosk")

    async def _ensure_model(self) -> Any:
        if self._model is None:
            if not have("vosk"):
                raise DependencyMissing("vosk", feature="speech recognition", extra="stt")
            import vosk  # noqa: PLC0415

            vosk.SetLogLevel(-1)
            self._model = await asyncio.to_thread(
                vosk.Model, self.model_path
            ) if self.model_path else await asyncio.to_thread(vosk.Model, lang="en-us")
        return self._model

    async def transcribe(self, pcm: bytes, *, sample_rate: int = 16000) -> Transcript:
        import json  # noqa: PLC0415

        model = await self._ensure_model()

        def _run() -> str:
            import vosk  # noqa: PLC0415

            recogniser = vosk.KaldiRecognizer(model, sample_rate)
            recogniser.AcceptWaveform(pcm)
            return json.loads(recogniser.FinalResult()).get("text", "")

        text = await asyncio.to_thread(_run)
        return Transcript(text=text.strip(), is_final=True)

    async def stream(
        self, frames: AsyncIterator[AudioFrame], *, sample_rate: int = 16000
    ) -> AsyncIterator[Transcript]:
        """True streaming: emit partials as Vosk produces them."""
        import json  # noqa: PLC0415

        model = await self._ensure_model()
        import vosk  # noqa: PLC0415

        recogniser = vosk.KaldiRecognizer(model, sample_rate)
        async for frame in frames:
            complete = await asyncio.to_thread(recogniser.AcceptWaveform, frame.pcm)
            if complete:
                text = json.loads(recogniser.Result()).get("text", "")
                if text:
                    yield Transcript(text=text, is_final=True)
            else:
                partial = json.loads(recogniser.PartialResult()).get("partial", "")
                if partial:
                    yield Transcript(text=partial, is_final=False)
        final = json.loads(recogniser.FinalResult()).get("text", "")
        if final:
            yield Transcript(text=final, is_final=True)


def create_stt(config: SttConfig, *, http_client: Any = None) -> SttProvider:
    """Build the configured STT provider, falling back gracefully."""
    provider = config.provider
    if provider == "auto":
        if have("faster_whisper"):
            provider = "faster_whisper"
        elif config.api_key:
            provider = "whisper_api"
        elif have("vosk"):
            provider = "vosk"
        else:
            _log.info("no speech recognition backend installed; voice input disabled")
            return NullStt()

    if provider == "faster_whisper":
        return FasterWhisperStt(
            config.model,
            device=config.device,
            compute_type=config.compute_type,
            language=config.language,
        )
    if provider == "whisper_api":
        return WhisperApiStt(
            config.model if config.model != "base" else "whisper-1",
            api_key=config.api_key,
            base_url=config.base_url,
            language=config.language,
            http_client=http_client,
        )
    if provider == "vosk":
        return VoskStt(sample_rate=config.sample_rate)
    return NullStt()


__all__ = ["FasterWhisperStt", "VoskStt", "WhisperApiStt", "create_stt"]
