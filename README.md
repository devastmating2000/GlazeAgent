# Glaze

**A local operating-system copilot.** Say *"Glaze"* and it wakes up, listens,
plans, and does the thing — reading your files, driving your apps, checking the
weather, tidying your downloads — then tells you what it did.

Glaze is a Python framework first and an assistant second. It runs in your
terminal today and is architected so a desktop app is a new front-end, not a
rewrite: the CLI is one consumer of a `GlazeApp`, subscribing to the same event
bus any other UI would.

```
you › tidy up my downloads folder and tell me what you moved

Glaze ›
  ✓ filesystem.list_directory
  ✓ filesystem.organise
  Moved 47 files into type folders: 23 images, 15 documents, 6 archives and
  3 videos. Nothing was deleted — say the word if you want the empty folders
  cleaned up too.
```

---

## Why it is built this way

Four decisions shape everything else:

**It works before you configure it.** A fresh clone runs with no API key, no
model download and no audio stack. The bundled `scripted` LLM backend really
drives the ReAct loop, really calls tools and really returns their output — so
you can see the machinery work before deciding which model to point it at.
Every optional dependency degrades to a clear message instead of an
`ImportError` at startup.

**The model proposes; the safety layer disposes.** Tools declare what they need
(`filesystem.write`, `shell.exec`) and how much damage they could do. A single
policy — not scattered `if` statements — turns that into *allow*, *confirm* or
*deny*, inspecting arguments as it goes: `shell.run` is medium risk until the
command is `rm -rf /`, at which point it is refused outright regardless of what
the tool declared.

**Look before you act.** Clicking fixed coordinates breaks the moment a window
moves. `desktop.click_text("Save")` screenshots the display, grounds the label
with OCR, and clicks the resolved point — so automation survives different
resolutions, themes and window positions.

**Failures are observations, not exceptions.** A tool that errors, times out or
is refused comes back as text the model can reason about and route around. The
agent loop is designed to recover, not to crash.

---

## Start

Two launchers, one for each front end. They make a virtual environment, install
what is missing, and start — nothing to set up first.

| | Windows | macOS · Linux |
| --- | --- | --- |
| terminal | `glaze-cli.cmd` | `./glaze-cli.sh` |
| window | `glaze-desktop.cmd` | `./glaze-desktop.sh` |

```bash
./glaze-cli.sh                    # chat in the terminal
./glaze-cli.sh doctor             # any glaze subcommand works
./glaze-desktop.sh ~/code/my-app  # open the window on a project
```

Both are thin wrappers over `scripts/launch.py`, which works anywhere Python
does: `python scripts/launch.py cli`. The desktop one also needs
[Node.js](https://nodejs.org); the terminal one does not. Set `GLAZE_NO_VENV=1`
to use the interpreter you already have — conda, uv, your own environment.

## Install it yourself

The launchers are a convenience, not a requirement:

```bash
git clone https://github.com/devastmating2000/GlazeAgent
cd GlazeAgent
pip install -e .
glaze doctor          # tells you exactly what works and what needs installing
```

The core needs only `pydantic` and `PyYAML`. Add capabilities as you want them:

| you want | install |
| --- | --- |
| a nicer terminal | `pip install -e '.[cli]'` |
| faster HTTP | `pip install -e '.[http]'` |
| voice in and out | `pip install -e '.[voice,stt,tts]'` |
| offline wake word | `pip install -e '.[wakeword]'` |
| screen reading | `pip install -e '.[vision]'` + the `tesseract` binary |
| mouse and keyboard | `pip install -e '.[desktop]'` |
| system telemetry | `pip install -e '.[system]'` |
| everything | `pip install -e '.[all]'` |

## Point it at a model

```bash
glaze config init                 # writes ~/.config/glaze/config.yaml
```

```yaml
llm:
  default: local                  # or openai / anthropic / gemini / openrouter / lmstudio
  providers:
    local:
      type: ollama
      model: llama3.1
```

`OPENAI_API_KEY`, `ANTHROPIC_API_KEY` and friends are picked up automatically —
the shipped config references them with `${VAR}` expansion, so the file is safe
to commit. Verify with `glaze doctor`.

## Use it

```bash
glaze                                    # interactive chat
glaze run "summarise the README"         # one task, then exit
glaze listen                             # wait for the wake word
glaze tools weather                      # what can it do?
glaze skills                             # what is loaded, and is it healthy?
glaze memory search "browser"            # what does it remember?
glaze doctor                             # what is missing?
```

Inside the chat, `/help` lists the slash commands (`/tools`, `/memory`,
`/plan`, `/voice`, `/listen`, `/stats`). Ctrl-C interrupts the current task
without ending the session.

## Embed it

```python
import asyncio
from glaze import GlazeApp, load_config

async def main() -> None:
    async with await GlazeApp.create(load_config()) as app:
        print(await app.ask("how much disk space do I have left?"))

        async for chunk in app.stream("summarise my calendar"):
            print(chunk, end="", flush=True)

asyncio.run(main())
```

---

## How it works

```
        "Glaze"                    ┌──────────────┐
   ───────────────▶ wake word ────▶│              │
                        │          │  agent loop  │
   microphone ──▶ VAD ──┴──▶ STT ─▶│              │──▶ TTS ──▶ speakers
                                   │  think       │
   terminal ──────────────────────▶│  plan        │──▶ text
                                   │  act ────────┼──▶ tools ──▶ safety ──▶ OS
                                   │  observe     │      ▲
                                   │  reflect     │      │
                                   └──────┬───────┘   skills
                                          │
                              memory  ◀───┴───▶  LLM router ──▶ any provider
```

**Wake word** runs continuously at near-zero idle cost: a VAD gate means the
recogniser only runs on actual speech. Porcupine and openWakeWord are used when
installed; otherwise a transcription fallback keeps it working with no key and
no model download, and push-to-talk is the floor. Debounce, a
consecutive-frames threshold and a cooldown are what stop it waking to a
television.

**Voice** is full duplex. Barge-in means the moment you start talking, playback
stops and the in-flight task is cancelled — no waiting for a paragraph of
synthesised speech. After a reply, a follow-up window lets you keep talking
without saying "Glaze" again.

**Planning** happens only when it earns its keep. A complexity heuristic reads
the request; single-action requests go straight to the loop, multi-step ones get
a dependency graph whose independent steps run in parallel and whose failures
trigger a genuine re-plan rather than a retry of the same steps.

**Memory** has four layers over one SQLite store: the conversation window
(summarised, not truncated, when it overflows), durable preferences, episodes of
completed tasks, and learned facts. Search is hybrid — embeddings for paraphrase,
FTS for exact tokens. The default embedder is offline and dependency-free.

**Skills** are the unit of distribution and of permission. Fifty-one ship
built in (369 tools); a new one is a folder with a `SKILL` object dropped into
`~/.local/share/glaze/skills/`, picked up on next start or immediately with hot
reload. The core never changes.

Past about fifty tools a catalogue stops fitting in a prompt, and a model shown
three hundred options chooses worse than one shown thirty. The **tool router**
shortlists by relevance to the request using the metadata every tool already
declares. Below `agent.max_visible_tools` it does nothing and everything is
offered.

**Providers** are equally pluggable: OpenAI, Anthropic, Gemini, Ollama,
OpenRouter, LM Studio, anything OpenAI-compatible. Backends without native
function calling are driven through a JSON tool protocol, so the agent never
branches on provider capabilities.

**Two front ends, one runtime.** `glaze chat` and Glaze Desktop are both
clients of the same agent. The desktop app talks to it over a documented
JSON protocol (`glaze serve`), so the interface holds no agent logic and the
agent holds no rendering logic — a capability added to one appears in both.

The window is a development tool rather than a chat box: a project launcher
with recents and new projects, a file tree, a command palette, diffs of what
the agent changed alongside what version control sees, and settings that switch
model, edit any provider and change agent behaviour without a restart. The
settings forms are generated from the config schema, so a new knob in
`glaze/config/schema.py` appears in the window with its own help text.

Full details in [`docs/architecture.md`](docs/architecture.md); the desktop app
is in [`desktop/`](desktop/README.md).

## What it can do

| skill | what it does |
| --- | --- |
| `filesystem` | read, write, search, move, compress, organise |
| `shell` | run commands, classified and sandboxed |
| `system` | CPU, memory, disks, battery, network, temperatures, processes |
| `desktop` | click by label, type, hotkeys, drag, window management |
| `vision` | screenshots, OCR, UI element grounding, visual Q&A |
| `apps` | launch, list and close applications |
| `browser` | web search, page reading and summarising, downloads |
| `weather` | conditions and forecasts, with automatic location |
| `calendar` | events and free-slot finding in a local `.ics` |
| `email` | read, summarise, draft, send (confirmed) |
| `spotify` / `media` | playback, search, playlists, volume |
| `clipboard` | read, write, session history |
| `notifications` | desktop notifications, reminders, timers |
| `memory` | remember, recall, forget, habits |
| `datetime` | time, timezones, date arithmetic, timers |
| `notes` / `tasks` / `contacts` | Markdown notes, to-dos with due dates, address book |
| `suggestions` | what Glaze noticed unprompted, and the rules behind it |
| `undo` / `jobs` | reverse recent changes; track background work |

**Developer and systems work**

| skill | what it does |
| --- | --- |
| `git` / `github` | history, diffs, branches, blame; issues and PRs (read-only) |
| `code` | search, symbols, structure, definitions |
| `build` | compile C/C++, parse diagnostics, explain linker errors, CMake, include graphs |
| `binary` | ELF/PE/Mach-O headers, sections, imports, strings, entropy, hardening |
| `disasm` | disassembly, symbols, demangling, C→assembly, call graphs |
| `quality` | complexity, duplication, dead code, comment quality, naming, TODOs |
| `advisor` | expert review: kernel, hypervisor, C++ lifetimes, concurrency, UB, ImGui, crashes |
| `edit` | change code by anchored snippet, atomically, reversibly |
| `lsp` | definitions, references, types, call hierarchy and semantic rename |
| `debug` | breakpoints, stepping, stack frames, variables, expression evaluation |
| `docker` / `packages` / `environment` | containers, package managers, environment variables |
| `data` / `text` / `math` | CSV/JSON/SQLite, transforms and encodings, safe expression evaluation |

**System and web**

| skill | what it does |
| --- | --- |
| `services` | list, inspect, start, stop and restart system services |
| `power` | battery, lock, sleep, shutdown, restart |
| `hardware` | CPU features, GPU, displays, audio devices, drives, USB |
| `registry` | read, search and edit the Windows registry |
| `files` | compare, deduplicate, measure, watch, hash, read spreadsheets |
| `webauto` | drive a real browser: click, fill forms, read rendered pages, tabs, cookies |
| `network` / `security` / `feeds` | connectivity and DNS, hashing and secret scanning, RSS |
| `images` / `documents` / `ai` | image editing, PDF/DOCX extraction, summarise and classify |

`glaze tools` lists all 369 with their risk level and whether your permissions
currently allow them.

## Safety

Nothing outside `filesystem.read`, `system.info`, `clipboard`, `network`,
`notifications` and `memory.write` is permitted until you say so:

```yaml
safety:
  permissions: [filesystem.read, filesystem.write, shell.exec]
  confirm_at: high        # safe | low | medium | high | critical
  denied_paths: [~/.ssh, ~/.gnupg]
  shell_denylist: [mkfs, dd, shutdown]
  dry_run: false          # confirm every side effect, execute nothing
```

Deleting files, sending email and installing software prompt before they run.
Destructive shell commands are refused outright. Secrets are redacted from logs
by pattern *and* by exact value — every API key Glaze loads is registered with
the redactor at startup. See [`docs/safety.md`](docs/safety.md).

## Documentation

| | |
| --- | --- |
| [architecture.md](docs/architecture.md) | how the layers fit together and why |
| [capabilities.md](docs/capabilities.md) | subsystem-by-subsystem audit: what exists, and what was deliberately not built |
| [getting-started.md](docs/getting-started.md) | install, configure, first tasks |
| [configuration.md](docs/configuration.md) | every setting, explained |
| [skills.md](docs/skills.md) | writing and distributing a skill |
| [providers.md](docs/providers.md) | adding an LLM backend |
| [safety.md](docs/safety.md) | the permission and approval model |
| [voice.md](docs/voice.md) | wake word, STT, TTS, barge-in |
| [roadmap.md](docs/roadmap.md) | what is designed for but not built |

## Development

```bash
pip install -e '.[dev]'
pytest              # 354 tests, fully offline — no network, mic or display
ruff check glaze
mypy glaze
```

The suite runs against the scripted provider, in-memory SQLite and buffer audio
sources, so it is deterministic and fast.

## Licence

Apache 2.0.
