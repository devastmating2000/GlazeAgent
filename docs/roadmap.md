# Roadmap

What Glaze is architected for but has not built. Each entry names the seam it
would plug into, so the work is additive rather than a rewrite.

## Near term

**Desktop application.** The CLI is one consumer of `GlazeApp`, subscribing to
the event bus. A Tauri or Electron shell would subscribe to the same events
(`agent.thinking`, `tool.started`, `voice.state`) and call the same methods. No
core changes; the approval broker becomes a dialog instead of a terminal prompt.

**Richer computer use.** Accessibility-tree inspection (AT-SPI, UIAutomation,
macOS AX) alongside OCR grounding. Reading the real widget tree beats reading
pixels where it is available; `UIGrounder` already ranks strategies, so this is
a fourth source rather than a redesign.

**Knowledge base (RAG).** Document indexing over the existing memory store —
`MemoryKind.DOCUMENT`, chunking on ingest, and the hybrid search already in
place. The main new work is chunking strategy and a citation format.

**Code execution sandbox.** A `sandbox` skill running Python or shell in a
container with no network and a scratch filesystem. `shell.exec` is deliberately
coarse today; a real sandbox would let `confirm_at` be raised safely.

## Integrations

Each is a skill; none touches the core.

- **Home Assistant** — REST + WebSocket; entity control and state queries.
- **Discord / Slack** — a bot front-end plus a skill for posting. The interesting
  part is multi-user identity: memory is single-user today.
- **VS Code extension** — talk to a local `GlazeApp` over a socket; the editor
  becomes both a front-end and a source of context.
- **Browser extension** — page context and DOM actions, replacing OCR grounding
  for web targets.
- **Mobile companion** — the event bus is in-process; this needs a transport.
  `EventBus` is a class with a small surface precisely so a networked
  implementation can be substituted.

## Agent capabilities

**Multi-agent collaboration.** `AgentContext` is already per-run and the tool
registry supports filtered views, so a supervisor agent delegating to
specialists with narrower tool sets is a natural extension. The open questions
are result aggregation and shared memory scoping, not plumbing.

**Self-improvement through new skills.** The agent writing a skill file into
`skills_dir` and hot-reloading it. Mechanically this already works — hot reload
is implemented and tested. What is missing is the guardrail: generated code
should be reviewed before it gains permissions, so this needs a review-and-
approve flow before it is safe to enable.

**Workflow automation.** Saving a successful plan as a named, replayable
workflow. Episodic memory already stores plans and outcomes; this is a
promotion mechanism plus parameterisation.

**Better habit mining.** Today's is frequency counting over episodes. Sequence
mining ("you open VS Code after boot") and time-of-day clustering would make
proactive suggestions genuinely useful rather than merely plausible.

## Models

**Local GPU inference.** `faster-whisper` already supports CUDA; the LLM side is
served by Ollama and vLLM through existing adapters. What is missing is
first-class device management and memory-aware model selection.

**Vision-language grounding.** `UIGrounder` can already fall back to a VLM for
element location. Models trained specifically for UI grounding would slot into
the same interface and improve icon-only controls, where OCR has nothing to
match.

**Image generation.** A skill over any of the usual endpoints. Straightforward;
mostly a question of where generated files go and how they surface in the UI.

**Voice emotion.** Prosody control in TTS and emotion detection in STT. The
`SpeechAudio` and `Transcript` types would gain optional fields; providers that
cannot supply them simply do not.

## Operations

**Remote control.** A local HTTP/WebSocket API exposing `GlazeApp`. The security
model needs thought before the transport: an authenticated remote channel to
something that can run shell commands deserves more than a token.

**Prompt-injection defences.** Today's mitigation is permissions — content
fetched from the web cannot send email if `email.send` is not granted. Worth
adding: provenance tracking on tool output, and a stricter policy for actions
taken shortly after reading untrusted content.

**Multi-user memory.** Records carry a `session_id`; a `user_id` and scoped
recall would follow the same shape. Needed before any shared deployment.

**Cost controls.** Token usage is already tracked per model. Budgets, per-run
caps and a spend report are a small addition on top.

## Explicitly not planned

- **A hosted service.** Glaze runs on your machine, with your files. That is the
  point.
- **Telemetry.** Logs stay local. There is no phone-home and there will not be.
- **Bundling model weights.** Point it at Ollama or an API; do not ship a
  gigabyte in a pip package.

## Contributing

The most useful contributions right now are skills — they are self-contained,
need no core changes, and each one makes the assistant meaningfully more
capable. See [skills.md](skills.md).

Also welcome: provider adapters, wake-word engine bindings, and platform
coverage for the desktop skill (Wayland and Windows are less tested than X11 and
macOS).
