"""Audio, VAD, wake word and the full-duplex voice pipeline.

Everything here runs against buffer audio sources and scripted STT/TTS — no
microphone, no speakers, no model downloads.
"""

from __future__ import annotations

import asyncio

import pytest

from glaze.config.schema import VadConfig, VoiceConfig, WakeWordConfig
from glaze.core.types import Modality
from glaze.voice.audio import (
    AudioFrame,
    BufferAudioSource,
    NullAudioSource,
    concat,
    pcm_to_wav,
    synth_tone,
)
from glaze.voice.base import EchoStt, NullStt, NullTts, RecordingTts
from glaze.voice.pipeline import VoicePipeline, VoiceState
from glaze.voice.tts import split_sentences
from glaze.voice.vad import UtteranceSegmenter, VoiceActivityDetector
from glaze.wakeword.base import Detection, ManualWakeWordEngine, NullWakeWordEngine
from glaze.wakeword.engines import EnergyEngine, TranscriptionEngine, create_engine
from glaze.wakeword.listener import WakeWordListener

SAMPLE_RATE = 16000
FRAME_MS = 32


def silence(ms: int = 320) -> bytes:
    return b"\x00\x00" * int(SAMPLE_RATE * ms / 1000)


def speech(ms: int = 320, amplitude: float = 0.5) -> bytes:
    return synth_tone(frequency=220, duration_ms=ms, sample_rate=SAMPLE_RATE, amplitude=amplitude)


def frame_of(pcm: bytes) -> AudioFrame:
    return AudioFrame(pcm=pcm, sample_rate=SAMPLE_RATE)


class TestAudioFrame:
    def test_rms_of_silence_is_zero(self) -> None:
        assert frame_of(silence(32)).rms == 0.0

    def test_rms_of_a_tone_is_positive(self) -> None:
        assert frame_of(speech(32)).rms > 0.1

    def test_duration_is_derived_from_sample_count(self) -> None:
        assert frame_of(silence(100)).duration_ms == pytest.approx(100, abs=1)

    def test_wav_wrapping_produces_a_valid_header(self) -> None:
        wav = pcm_to_wav(speech(50), SAMPLE_RATE)
        assert wav.startswith(b"RIFF") and b"WAVE" in wav[:16]


class TestAudioSources:
    async def test_buffer_source_replays_frames(self) -> None:
        source = BufferAudioSource(speech(320), SAMPLE_RATE, FRAME_MS)
        await source.start()
        frames = [f async for f in source.frames()]
        await source.stop()
        assert len(frames) == 10
        assert len(concat(frames)) == len(speech(320))

    async def test_null_source_yields_nothing_by_default(self) -> None:
        source = NullAudioSource()
        await source.start()
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(anext(source.frames()), timeout=0.2)
        await source.stop()


class TestVad:
    def test_energy_detector_distinguishes_speech_from_silence(self) -> None:
        detector = VoiceActivityDetector(VadConfig(backend="energy"))
        assert not detector.is_speech(frame_of(silence(32)))
        assert detector.is_speech(frame_of(speech(32)))

    def test_null_backend_never_detects(self) -> None:
        detector = VoiceActivityDetector(VadConfig(backend="null"))
        assert not detector.is_speech(frame_of(speech(32)))

    def test_segmenter_emits_an_utterance_after_silence(self) -> None:
        segmenter = UtteranceSegmenter(
            config=VadConfig(backend="energy", silence_ms=100, min_speech_ms=50),
            sample_rate=SAMPLE_RATE,
        )
        utterance = None
        for _ in range(10):  # ~320ms of speech
            utterance = segmenter.feed(frame_of(speech(32)))
            assert utterance is None
        for _ in range(6):  # ~190ms of silence closes it
            utterance = segmenter.feed(frame_of(silence(32)))
            if utterance is not None:
                break
        assert utterance is not None and not utterance.is_empty

    def test_segmenter_rejects_a_too_short_burst(self) -> None:
        """A cough or a keystroke must not become an utterance."""
        segmenter = UtteranceSegmenter(
            config=VadConfig(backend="energy", silence_ms=100, min_speech_ms=500),
            sample_rate=SAMPLE_RATE,
        )
        segmenter.feed(frame_of(speech(32)))
        results = [segmenter.feed(frame_of(silence(32))) for _ in range(5)]
        assert all(r is None for r in results)

    def test_segmenter_includes_preroll(self) -> None:
        """The first syllable arrives before the detector fires."""
        segmenter = UtteranceSegmenter(
            config=VadConfig(backend="energy", silence_ms=100, min_speech_ms=50),
            sample_rate=SAMPLE_RATE,
            preroll_ms=200,
        )
        for _ in range(5):
            segmenter.feed(frame_of(silence(32)))
        for _ in range(6):
            segmenter.feed(frame_of(speech(32)))
        utterance = None
        for _ in range(4):
            utterance = segmenter.feed(frame_of(silence(32)))
            if utterance is not None:
                break
        assert utterance is not None
        # Longer than the speech alone, because pre-roll frames were kept.
        assert utterance.duration_ms > 6 * FRAME_MS


class TestWakeWordEngines:
    async def test_manual_engine_fires_only_when_triggered(self) -> None:
        engine = ManualWakeWordEngine("glaze")
        assert await engine.process(frame_of(silence(32))) is None
        engine.trigger()
        detection = await engine.process(frame_of(silence(32)))
        assert detection is not None and detection.keyword == "glaze"
        assert await engine.process(frame_of(silence(32))) is None

    async def test_null_engine_never_fires(self) -> None:
        engine = NullWakeWordEngine()
        assert await engine.process(frame_of(speech(32))) is None
        assert not engine.available

    async def test_energy_engine_needs_sustained_speech(self) -> None:
        engine = EnergyEngine(frames=4)
        for _ in range(3):
            assert await engine.process(frame_of(speech(32))) is None
        assert await engine.process(frame_of(speech(32))) is not None

    async def test_energy_engine_resets_on_silence(self) -> None:
        engine = EnergyEngine(frames=4)
        await engine.process(frame_of(speech(32)))
        await engine.process(frame_of(speech(32)))
        await engine.process(frame_of(silence(32)))
        for _ in range(3):
            assert await engine.process(frame_of(speech(32))) is None

    def test_transcription_engine_matches_the_keyword(self) -> None:
        engine = TranscriptionEngine("glaze", aliases=("glace",), stt=EchoStt())
        assert engine._match("glaze what time is it") is not None  # noqa: SLF001
        assert engine._match("glace open spotify") is not None  # noqa: SLF001

    def test_transcription_engine_extracts_the_trailing_command(self) -> None:
        """"Glaze, what's the weather" should not require a second prompt."""
        engine = TranscriptionEngine("glaze", stt=EchoStt())
        detection = engine._match("glaze what is the weather")  # noqa: SLF001
        assert detection is not None
        assert detection.trailing_text == "what is the weather"

    def test_transcription_engine_ignores_mid_sentence_mentions(self) -> None:
        """Background conversation about glaze must not wake the assistant."""
        engine = TranscriptionEngine("glaze", stt=EchoStt())
        assert engine._match("I was reading about ceramic glaze yesterday") is None  # noqa: SLF001

    def test_auto_selection_falls_back_to_push_to_talk(self) -> None:
        engine = create_engine(WakeWordConfig(engine="auto"), stt=NullStt())
        assert isinstance(engine, ManualWakeWordEngine)

    def test_disabled_config_gives_a_null_engine(self) -> None:
        assert isinstance(create_engine(WakeWordConfig(enabled=False)), NullWakeWordEngine)

    def test_push_to_talk_config_gives_a_manual_engine(self) -> None:
        engine = create_engine(WakeWordConfig(push_to_talk=True))
        assert isinstance(engine, ManualWakeWordEngine)


class TestListener:
    async def _listener(self, engine, source, config: WakeWordConfig, events) -> WakeWordListener:
        listener = WakeWordListener(engine, source, config, events=events)
        await listener.start()
        return listener

    async def test_detection_is_published(self, events) -> None:
        engine = ManualWakeWordEngine("glaze")
        source = BufferAudioSource(silence(1000), SAMPLE_RATE, FRAME_MS, loop=True)
        listener = await self._listener(engine, source, WakeWordConfig(), events)
        try:
            seen: list[str] = []
            events.subscribe("wakeword.detected", lambda e: seen.append(e.get("keyword")))
            engine.trigger()
            detection = await listener.wait_for_detection(timeout=2)
            assert detection is not None
            assert seen == ["glaze"]
        finally:
            await listener.stop()

    async def test_cooldown_suppresses_rapid_repeats(self, events) -> None:
        engine = ManualWakeWordEngine("glaze")
        source = BufferAudioSource(silence(2000), SAMPLE_RATE, FRAME_MS, loop=True)
        listener = await self._listener(
            engine, source, WakeWordConfig(cooldown_s=10.0), events
        )
        try:
            engine.trigger()
            assert await listener.wait_for_detection(timeout=2) is not None
            engine.trigger()
            assert await listener.wait_for_detection(timeout=0.5) is None
            assert listener.stats.suppressed >= 1
        finally:
            await listener.stop()

    async def test_consecutive_frames_requirement(self, events) -> None:
        """Raising this is the fix for a listener that wakes to a television."""
        engine = EnergyEngine(frames=1)
        source = BufferAudioSource(speech(2000), SAMPLE_RATE, FRAME_MS, loop=True)
        listener = await self._listener(
            engine, source, WakeWordConfig(consecutive_frames=3, min_confidence=0.0), events
        )
        try:
            assert await listener.wait_for_detection(timeout=2) is not None
            assert listener.stats.detections >= 1
        finally:
            await listener.stop()

    async def test_low_confidence_detections_are_suppressed(self, events) -> None:
        engine = EnergyEngine(frames=1)  # confidence 0.3
        source = BufferAudioSource(speech(600), SAMPLE_RATE, FRAME_MS, loop=True)
        listener = await self._listener(
            engine, source, WakeWordConfig(min_confidence=0.9), events
        )
        try:
            assert await listener.wait_for_detection(timeout=0.5) is None
            assert listener.stats.suppressed > 0
        finally:
            await listener.stop()

    async def test_pause_stops_detection(self, events) -> None:
        engine = ManualWakeWordEngine("glaze")
        source = BufferAudioSource(silence(2000), SAMPLE_RATE, FRAME_MS, loop=True)
        listener = await self._listener(engine, source, WakeWordConfig(), events)
        try:
            listener.pause()
            engine.trigger()
            assert await listener.wait_for_detection(timeout=0.4) is None
            listener.resume()
            engine.trigger()
            assert await listener.wait_for_detection(timeout=2) is not None
        finally:
            await listener.stop()

    async def test_manual_trigger_works_without_audio(self, events) -> None:
        listener = WakeWordListener(
            ManualWakeWordEngine("glaze"), NullAudioSource(), WakeWordConfig(), events=events
        )
        await listener.start()
        try:
            listener.trigger(trailing_text="what time is it")
            detection = await listener.wait_for_detection(timeout=2)
            assert detection is not None
        finally:
            await listener.stop()


class TestTtsHelpers:
    def test_splits_on_sentence_boundaries(self) -> None:
        assert split_sentences("One. Two! Three?") == ["One.", "Two!", "Three?"]

    def test_breaks_up_overlong_sentences(self) -> None:
        chunks = split_sentences("a, " * 200, max_chars=100)
        assert len(chunks) > 1
        assert all(len(c) <= 120 for c in chunks)

    def test_ignores_blank_input(self) -> None:
        assert split_sentences("   ") == []


class _StubAgent:
    """Minimal agent stand-in for pipeline tests."""

    def __init__(self, answer: str = "the answer") -> None:
        self.answer = answer
        self.requests: list[str] = []
        self.cancelled = False

    async def run(self, text: str, *, modality: Modality = Modality.TEXT):
        self.requests.append(text)

        class _State:
            answer = self.answer
            error = None

        return _State()

    def cancel(self, reason: str = "") -> bool:
        self.cancelled = True
        return True


class TestVoicePipeline:
    def _pipeline(self, *, transcripts: list[str], answer: str = "done") -> tuple:
        agent = _StubAgent(answer)
        stt = EchoStt(transcripts)
        tts = RecordingTts()
        source = BufferAudioSource(
            speech(400) + silence(400), SAMPLE_RATE, FRAME_MS, loop=True
        )
        pipeline = VoicePipeline(
            agent=agent,
            stt=stt,
            tts=tts,
            source=source,
            config=VoiceConfig(
                barge_in=False,
                greeting=None,
                vad=VadConfig(backend="energy", silence_ms=100, min_speech_ms=50),
            ),
        )
        return pipeline, agent, tts, source

    async def test_listen_once_transcribes(self) -> None:
        pipeline, _agent, _tts, source = self._pipeline(transcripts=["what time is it"])
        await source.start()
        await pipeline.start()
        try:
            text = await pipeline.listen_once(timeout=3)
            assert text == "what time is it"
            assert pipeline.stats.utterances == 1
        finally:
            await pipeline.stop()
            await source.stop()

    async def test_handle_request_runs_the_agent_and_speaks(self) -> None:
        pipeline, agent, tts, source = self._pipeline(
            transcripts=[], answer="It is three o'clock."
        )
        await source.start()
        await pipeline.start()
        try:
            answer = await pipeline.handle_request("what time is it")
            assert agent.requests == ["what time is it"]
            assert answer == "It is three o'clock."
            assert tts.spoken == ["It is three o'clock."]
            assert pipeline.state is VoiceState.IDLE
        finally:
            await pipeline.stop()
            await source.stop()

    async def test_trailing_text_skips_the_listen_step(self) -> None:
        """"Glaze, what's the weather" is one utterance, not two."""
        pipeline, agent, _tts, source = self._pipeline(transcripts=[])
        await source.start()
        await pipeline.start()
        try:
            detection = Detection(keyword="glaze", trailing_text="what is the weather")
            await pipeline.handle_detection(detection)
            assert agent.requests == ["what is the weather"]
        finally:
            await pipeline.stop()
            await source.stop()

    async def test_empty_transcript_is_counted_and_ignored(self) -> None:
        pipeline, agent, _tts, source = self._pipeline(transcripts=[""])
        await source.start()
        await pipeline.start()
        try:
            result = await pipeline.handle_detection(Detection(keyword="glaze"))
            assert result is None
            assert agent.requests == []
            assert pipeline.stats.empty_transcripts == 1
        finally:
            await pipeline.stop()
            await source.stop()

    async def test_interrupt_cancels_the_agent(self) -> None:
        pipeline, agent, _tts, _source = self._pipeline(transcripts=[])
        pipeline.interrupt()
        assert agent.cancelled

    async def test_events_track_state_transitions(self, events) -> None:
        agent = _StubAgent("ok")
        pipeline = VoicePipeline(
            agent=agent,
            stt=EchoStt([]),
            tts=RecordingTts(),
            source=NullAudioSource(),
            config=VoiceConfig(barge_in=False, greeting=None),
            events=events,
        )
        states: list[str] = []
        events.subscribe("voice.state", lambda e: states.append(e.get("state")))
        await pipeline.start()
        try:
            await pipeline.handle_request("hello")
        finally:
            await pipeline.stop()
        assert "thinking" in states and "idle" in states

    async def test_silent_tts_still_returns_the_answer(self) -> None:
        """Text mode must survive a missing speech backend."""
        agent = _StubAgent("written answer")
        pipeline = VoicePipeline(
            agent=agent,
            stt=EchoStt([]),
            tts=NullTts(),
            source=NullAudioSource(),
            config=VoiceConfig(barge_in=False, greeting=None),
        )
        await pipeline.start()
        try:
            assert await pipeline.handle_request("x") == "written answer"
        finally:
            await pipeline.stop()

    def test_describe_reports_backends(self) -> None:
        pipeline = VoicePipeline(
            agent=_StubAgent(),
            stt=NullStt(),
            tts=NullTts(),
            source=NullAudioSource(),
            config=VoiceConfig(),
        )
        described = pipeline.describe()
        assert described["stt"] == "null"
        assert described["stt_available"] is False
