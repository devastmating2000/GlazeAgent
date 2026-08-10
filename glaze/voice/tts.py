"""Text-to-speech backends.

* ``piper`` — local neural TTS, fast and offline. Preferred when installed.
* ``system`` — the OS voice (``say``, ``espeak-ng``, SAPI). Always available on
  a desktop, needs nothing extra, and speaks directly rather than returning PCM.
* ``openai`` / ``elevenlabs`` — hosted voices, higher quality, needs a key.

Long replies are split into sentences so playback can begin on the first one
while the rest is still being synthesised.
"""

from __future__ import annotations

import asyncio
import re
import shutil
from typing import Any

from glaze.config.schema import TtsConfig
from glaze.core.errors import ProviderError
from glaze.core.optional import have, platform_name, which
from glaze.observability.logging import get_logger
from glaze.voice.base import NullTts, SpeechAudio, TtsProvider

_log = get_logger("voice.tts")

_SENTENCE = re.compile(r"(?<=[.!?…])\s+|\n{2,}")


def split_sentences(text: str, *, max_chars: int = 240) -> list[str]:
    """Split into speakable chunks, keeping sentences intact where possible."""
    chunks: list[str] = []
    for sentence in _SENTENCE.split(text.strip()):
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) <= max_chars:
            chunks.append(sentence)
            continue
        # Overlong sentence: break on commas, then hard-wrap.
        buffer = ""
        for part in re.split(r"(?<=,)\s+", sentence):
            if len(buffer) + len(part) + 1 > max_chars and buffer:
                chunks.append(buffer.strip())
                buffer = part
            else:
                buffer = f"{buffer} {part}".strip()
        if buffer:
            chunks.append(buffer.strip())
    return chunks


class SystemTts(TtsProvider):
    """Speaks through the operating system's own voice.

    Unlike the other backends this one plays audio itself rather than returning
    PCM — that is how the platform tools work.  :meth:`speak` is the entry point
    the pipeline uses; :meth:`synthesize` returns empty audio.
    """

    name = "system"

    def __init__(self, *, voice: str | None = None, rate: float = 1.0) -> None:
        self.voice = voice if voice and voice != "default" else None
        self.rate = rate
        self._process: asyncio.subprocess.Process | None = None

    @property
    def available(self) -> bool:
        system = platform_name()
        if system == "macos":
            return bool(which("say"))
        if system == "windows":
            return bool(which("powershell"))
        return bool(which("espeak-ng") or which("espeak") or which("spd-say"))

    def _command(self, text: str) -> list[str] | None:
        system = platform_name()
        if system == "macos" and which("say"):
            command = ["say"]
            if self.voice:
                command += ["-v", self.voice]
            command += ["-r", str(int(175 * self.rate)), text]
            return command
        if system == "windows" and which("powershell"):
            escaped = text.replace("'", "''")
            return [
                "powershell", "-NoProfile", "-Command",
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                f"$s.Rate = {int((self.rate - 1) * 5)}; $s.Speak('{escaped}')",
            ]
        for binary in ("espeak-ng", "espeak"):
            if which(binary):
                command = [binary, "-s", str(int(175 * self.rate))]
                if self.voice:
                    command += ["-v", self.voice]
                return [*command, text]
        if which("spd-say"):
            return ["spd-say", "-w", text]
        return None

    async def synthesize(self, text: str, *, voice: str | None = None) -> SpeechAudio:
        # This backend plays directly; nothing to hand back to the sink.
        return SpeechAudio(pcm=b"", sample_rate=22050)

    async def speak(self, text: str) -> bool:
        """Speak ``text``; returns ``False`` if interrupted."""
        command = self._command(text)
        if command is None:
            raise ProviderError("no system speech backend found (install espeak-ng)")
        self._process = await asyncio.create_subprocess_exec(
            *command, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL
        )
        try:
            await self._process.wait()
        except asyncio.CancelledError:
            self.stop()
            return False
        finally:
            interrupted = self._process is None
            self._process = None
        return not interrupted

    def stop(self) -> None:
        if self._process is not None and self._process.returncode is None:
            self._process.kill()
        self._process = None

    async def voices(self) -> list[str]:
        if platform_name() == "macos" and which("say"):
            process = await asyncio.create_subprocess_exec(
                "say", "-v", "?", stdout=asyncio.subprocess.PIPE
            )
            out, _ = await process.communicate()
            return [line.split()[0] for line in out.decode().splitlines() if line.strip()]
        return []


class PiperTts(TtsProvider):
    """Local neural TTS via the ``piper`` binary or Python package."""

    name = "piper"

    def __init__(self, *, voice: str = "en_US-amy-medium", model_path: str | None = None) -> None:
        self.voice = voice
        self.model_path = model_path

    @property
    def available(self) -> bool:
        return bool(which("piper")) or have("piper")

    async def synthesize(self, text: str, *, voice: str | None = None) -> SpeechAudio:
        binary = shutil.which("piper")
        if binary is None:
            raise ProviderError(
                "piper is not installed. Install the binary from "
                "https://github.com/rhasspy/piper or pip install 'glaze-agent[tts]'"
            )
        command = [binary, "--output_raw"]
        model = self.model_path or (voice or self.voice)
        if model:
            command += ["--model", model]
        process = await asyncio.create_subprocess_exec(
            *command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        pcm, err = await process.communicate(text.encode("utf-8"))
        if process.returncode != 0:
            raise ProviderError(f"piper failed: {err.decode(errors='replace')[:200]}")
        return SpeechAudio(pcm=pcm, sample_rate=22050)


class OpenAiTts(TtsProvider):
    """OpenAI's ``/audio/speech`` endpoint."""

    name = "openai"

    def __init__(
        self,
        *,
        voice: str = "alloy",
        model: str = "tts-1",
        api_key: str | None = None,
        base_url: str | None = None,
        speed: float = 1.0,
        http_client: Any = None,
    ) -> None:
        self.voice = voice if voice != "default" else "alloy"
        self.model = model
        self.api_key = api_key
        self.base_url = (base_url or "https://api.openai.com/v1").rstrip("/")
        self.speed = speed
        if http_client is None:
            from glaze.core.http import HttpClient

            http_client = HttpClient(timeout=60)
            self._owns_http = True
        else:
            self._owns_http = False
        self._http = http_client

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    async def synthesize(self, text: str, *, voice: str | None = None) -> SpeechAudio:
        if not self.api_key:
            raise ProviderError("openai tts needs voice.tts.api_key")
        response = await self._http.post(
            f"{self.base_url}/audio/speech",
            json={
                "model": self.model,
                "input": text,
                "voice": voice or self.voice,
                "response_format": "pcm",  # 24kHz signed 16-bit mono
                "speed": max(0.25, min(4.0, self.speed)),
            },
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=60,
        )
        if not response.ok:
            raise ProviderError(f"speech synthesis failed ({response.status})")
        return SpeechAudio(pcm=response.content, sample_rate=24000)

    async def voices(self) -> list[str]:
        return ["alloy", "echo", "fable", "onyx", "nova", "shimmer"]

    async def aclose(self) -> None:
        if self._owns_http:
            await self._http.aclose()


class ElevenLabsTts(TtsProvider):
    """ElevenLabs, for the most natural voices."""

    name = "elevenlabs"

    def __init__(
        self,
        *,
        voice: str = "21m00Tcm4TlvDq8ikWAM",
        model: str = "eleven_turbo_v2_5",
        api_key: str | None = None,
        http_client: Any = None,
    ) -> None:
        self.voice = voice
        self.model = model
        self.api_key = api_key
        if http_client is None:
            from glaze.core.http import HttpClient

            http_client = HttpClient(timeout=60)
            self._owns_http = True
        else:
            self._owns_http = False
        self._http = http_client

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    async def synthesize(self, text: str, *, voice: str | None = None) -> SpeechAudio:
        if not self.api_key:
            raise ProviderError("elevenlabs tts needs voice.tts.api_key")
        voice_id = voice or self.voice
        response = await self._http.post(
            f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
            "?output_format=pcm_22050",
            json={"text": text, "model_id": self.model},
            headers={"xi-api-key": self.api_key, "Accept": "audio/pcm"},
            timeout=60,
        )
        if not response.ok:
            raise ProviderError(f"elevenlabs synthesis failed ({response.status})")
        return SpeechAudio(pcm=response.content, sample_rate=22050)

    async def aclose(self) -> None:
        if self._owns_http:
            await self._http.aclose()


def create_tts(config: TtsConfig, *, http_client: Any = None) -> TtsProvider:
    """Build the configured TTS provider, falling back gracefully."""
    provider = config.provider
    if provider == "auto":
        if which("piper"):
            provider = "piper"
        elif config.api_key:
            provider = "openai"
        else:
            system = SystemTts(voice=config.voice, rate=config.rate)
            if system.available:
                return system
            _log.info("no speech synthesis backend found; replies will be text only")
            return NullTts()

    if provider == "piper":
        return PiperTts(voice=config.voice if config.voice != "default" else "en_US-amy-medium")
    if provider == "openai":
        return OpenAiTts(
            voice=config.voice,
            model=config.model or "tts-1",
            api_key=config.api_key,
            base_url=config.base_url,
            speed=config.rate,
            http_client=http_client,
        )
    if provider == "elevenlabs":
        return ElevenLabsTts(
            voice=config.voice if config.voice != "default" else "21m00Tcm4TlvDq8ikWAM",
            model=config.model or "eleven_turbo_v2_5",
            api_key=config.api_key,
            http_client=http_client,
        )
    if provider == "system":
        return SystemTts(voice=config.voice, rate=config.rate)
    return NullTts()


__all__ = [
    "ElevenLabsTts",
    "OpenAiTts",
    "PiperTts",
    "SystemTts",
    "create_tts",
    "split_sentences",
]
