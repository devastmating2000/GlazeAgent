# Voice and wake word

The target is a conversation, not a command line: say *"Glaze"*, ask, interrupt
when you have heard enough, and carry on without repeating the wake word.

```bash
pip install -e '.[voice,stt,tts]'
glaze devices     # find your microphone
glaze listen
```

```yaml
voice:
  enabled: true
wakeword:
  enabled: true
  keyword: glaze
```

## The loop

```
wake word ──▶ listen ──▶ transcribe ──▶ agent ──▶ speak
     ▲                                              │
     └──────────── follow-up window ────────────────┘
```

Two behaviours make it feel conversational.

**Barge-in.** While Glaze is speaking, the microphone stays open. The instant
you start talking, playback stops and the in-flight task is cancelled. Without
it, interrupting means waiting out a paragraph of synthesised speech.

**Follow-up window.** For a few seconds after a reply the wake word is optional,
so *"Glaze, what's the weather?"* → *"…"* → *"and tomorrow?"* works.

There is also a shortcut worth knowing: if you say the wake word and the request
in one breath — *"Glaze, what time is it"* — the transcription engine extracts
the trailing text and skips the listening step entirely.

## Wake-word engines

`engine: auto` picks the best *installed* option and never silently stops
listening.

| engine | offline | key needed | notes |
| --- | --- | --- | --- |
| `porcupine` | yes | free Picovoice key | best accuracy and lowest power. Recommended. |
| `openwakeword` | yes | no | good, trainable, slightly heavier per frame |
| `transcription` | yes | no | VAD-gated recogniser; the universal fallback |
| `energy` | yes | no | triggers on any sustained speech — last resort |
| `push_to_talk` | — | no | press a key instead |

**Porcupine** needs a custom `.ppn` model for the word "Glaze"; train one free at
[console.picovoice.ai](https://console.picovoice.ai):

```yaml
wakeword:
  engine: porcupine
  access_key: ${PICOVOICE_ACCESS_KEY}
  model_path: ~/glaze.ppn
```

Without a custom model it falls back to a built-in keyword and says so, rather
than pretending to listen for "Glaze".

**Transcription** is why wake word works on a fresh install with no key and no
model download. It only invokes the recogniser after its VAD sees speech, so
idle cost stays near zero, and it accepts homophones:

```yaml
wakeword:
  engine: transcription
  aliases: [glaze, glace, glazed, blaze]
```

With nothing installed, Glaze falls back to **push-to-talk** rather than
pretending:

```bash
glaze listen --push-to-talk    # press Enter to speak
```

## Keeping idle cost near zero

The listener is the one component that runs continuously, so its cost profile
matters more than its features:

- 32 ms frames handed straight to the engine, no copies;
- the engine gates itself — silence costs one RMS computation per frame;
- no polling loops; everything is driven by the audio callback through an
  asyncio queue;
- when a consumer falls behind, the *oldest* frame is dropped. For wake word and
  VAD, being current matters more than being complete.

## Tuning

```yaml
wakeword:
  sensitivity: 0.6          # higher = easier to trigger, more false positives
  consecutive_frames: 1     # frames above threshold required to fire
  cooldown_s: 1.5           # ignore repeat triggers within this window
  min_confidence: 0.5
  resume_listening_s: 8     # follow-up window
```

| problem | fix |
| --- | --- |
| wakes to the television | `consecutive_frames: 3`, `sensitivity: 0.4` |
| misses you in a quiet room | `sensitivity: 0.8`, `consecutive_frames: 1` |
| fires twice per utterance | raise `cooldown_s` |
| cuts off your first word | it should not — pre-roll is kept. Raise `vad.silence_ms` if it ends the *utterance* early |
| ends your sentence during a pause | `voice.vad.silence_ms: 1000` |

## Speech recognition

| provider | offline | notes |
| --- | --- | --- |
| `faster_whisper` | yes | default when installed. Good quality, reasonable CPU. |
| `whisper_api` | no | OpenAI-compatible endpoint |
| `vosk` | yes | lightweight, genuinely streaming, runs on very modest hardware |

```yaml
voice:
  stt:
    provider: faster_whisper
    model: base            # tiny · base · small · medium · large-v3
    language: en           # null auto-detects, but pinning is faster and better
    compute_type: int8     # int8 (CPU) · float16 (GPU)
```

`base` is the sweet spot for command-and-control. `tiny` is noticeably worse on
proper nouns; `small` and above are worth it only with a GPU.

## Speech synthesis

| provider | offline | notes |
| --- | --- | --- |
| `piper` | yes | local neural TTS, fast, good. Preferred when installed. |
| `system` | yes | `say` / `espeak-ng` / SAPI — always available, robotic |
| `openai` | no | natural, cheap |
| `elevenlabs` | no | the most natural, most expensive |

```yaml
voice:
  tts:
    provider: piper
    voice: en_US-amy-medium
    rate: 1.0
```

Long replies are split into sentences so playback starts on the first one while
the rest is still synthesising — and so an interruption lands within a sentence
rather than a paragraph.

## Voice activity detection

```yaml
voice:
  vad:
    backend: auto           # auto | webrtc | energy
    aggressiveness: 2       # webrtc only, 0-3
    silence_ms: 700         # silence that ends an utterance
    min_speech_ms: 200      # shorter bursts are ignored
    energy_threshold: 0.02
```

`webrtcvad` is used when installed. The energy fallback calibrates its noise
floor from the first second of audio, so it adapts to the room; it costs almost
nothing per frame, which is what makes an always-on listener viable.

`min_speech_ms` is what stops a cough or a keystroke becoming an utterance.

## Programmatic use

```python
async with await GlazeApp.create(config, start_voice=True) as app:
    text = await app.voice.listen_once(timeout=10)
    answer = await app.voice.handle_request(text)
    await app.voice.speak("Anything else?")

    app.wakeword.trigger()          # simulate the wake word
    app.wakeword.pause()            # stop detecting
    app.wakeword.set_sensitivity(0.8)
```

Subscribe to `voice.state`, `voice.transcript`, `voice.interrupted` and
`wakeword.detected` on the event bus to drive a UI.

## Troubleshooting

**`glaze devices` shows nothing** — install `pip install -e '.[voice]'`. On Linux
you may also need `libportaudio2`.

**Wake word never fires** — `glaze doctor` shows the selected engine. `manual`
means nothing suitable was installed; use `--push-to-talk` or install
`glaze-agent[wakeword]`.

**Barge-in triggers on Glaze's own voice** — headphones fix it properly; raising
`voice.vad.energy_threshold` helps with speakers.

**Transcription is slow** — `base` on CPU takes ~1s for a short command. Use
`vosk` for lower latency, or `whisper_api` to offload it.

**It answers a question I did not ask** — the follow-up window is open and it
heard nearby conversation. Lower `resume_listening_s` or set it to 0.
