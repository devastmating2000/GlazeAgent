"""Voice: microphone capture, VAD, speech recognition, synthesis and the
full-duplex conversation pipeline."""

from __future__ import annotations

from glaze.voice.audio import (
    AudioFrame,
    AudioSink,
    AudioSource,
    BufferAudioSource,
    MicrophoneSource,
    NullAudioSource,
    pcm_to_wav,
)
from glaze.voice.base import (
    EchoStt,
    NullStt,
    NullTts,
    RecordingTts,
    SpeechAudio,
    SttProvider,
    Transcript,
    TtsProvider,
)
from glaze.voice.pipeline import VoicePipeline, VoiceState
from glaze.voice.stt import create_stt
from glaze.voice.tts import create_tts, split_sentences
from glaze.voice.vad import Utterance, UtteranceSegmenter, VoiceActivityDetector

__all__ = [
    "AudioFrame",
    "AudioSink",
    "AudioSource",
    "BufferAudioSource",
    "EchoStt",
    "MicrophoneSource",
    "NullAudioSource",
    "NullStt",
    "NullTts",
    "RecordingTts",
    "SpeechAudio",
    "SttProvider",
    "Transcript",
    "TtsProvider",
    "Utterance",
    "UtteranceSegmenter",
    "VoiceActivityDetector",
    "VoicePipeline",
    "VoiceState",
    "create_stt",
    "create_tts",
    "pcm_to_wav",
    "split_sentences",
]
