# Getting started

## 1. Install

```bash
git clone https://github.com/devastmating2000/GlazeAgent
cd GlazeAgent
pip install -e .
```

The core needs only `pydantic` and `PyYAML`. Everything heavy is optional.

```bash
glaze doctor
```

`doctor` is the single source of truth for what works on your machine. It
reports every skill's health, which audio and vision backends were found, and
whether your model is reachable. Run it whenever something is unexpectedly
unavailable.

## 2. Try it with no configuration at all

```bash
glaze --provider scripted run "what time is it?"
```

The `scripted` provider is a deterministic offline backend that ships with
Glaze. It genuinely runs the ReAct loop, picks a tool by keyword and returns its
real output. It cannot reason about free-form questions — that is what a real
model is for — but it proves the machinery works before you configure anything.

## 3. Point it at a model

```bash
glaze config init
```

That writes a commented `~/.config/glaze/config.yaml`. Pick a provider:

**Local, private, free** — install [Ollama](https://ollama.com), then:

```bash
ollama pull llama3.1
```

```yaml
llm:
  default: local
  providers:
    local:
      type: ollama
      model: llama3.1
```

Tool calling needs a model that supports it: `llama3.1`, `llama3.3`, `qwen2.5`,
`mistral` and `command-r` all do. Glaze infers this from the model name and
falls back to a JSON tool protocol when a model cannot.

**Hosted** — set the environment variable and select the provider:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

```yaml
llm:
  default: anthropic
```

The shipped config already references `${ANTHROPIC_API_KEY}`, `${OPENAI_API_KEY}`
and friends, so nothing else is needed. Check it:

```bash
glaze config validate
glaze doctor
```

## 4. Talk to it

```bash
glaze
```

```
you › what's using my disk space?
you › read the last 30 lines of ~/.local/share/glaze/logs/glaze.jsonl
you › remember that I prefer Firefox
you › search for the python 3.13 release notes and summarise them
```

Useful slash commands inside the session:

| | |
| --- | --- |
| `/tools [query]` | what it can do, and whether permissions allow it |
| `/memory [query]` | what it remembers |
| `/plan <goal>` | force planning for one request |
| `/stats` | tokens, timings, tool counts |
| `/listen` | capture one spoken request |
| `/help` | everything |

Ctrl-C interrupts the current task without ending the session. Ctrl-D exits.

## 5. Grant it capabilities

By default Glaze can read files, inspect the system, use the clipboard, reach
the network and post notifications. Anything with real consequences is off until
you enable it:

```yaml
safety:
  permissions:
    - filesystem.read
    - filesystem.write     # let it write and move files
    - shell.exec           # let it run commands
    - app.control          # let it open and close applications
    - screen.capture       # let it see the screen
    - desktop.control      # let it click and type
    - calendar
    - location             # let weather infer where you are
```

High-risk actions still ask before running. Change that threshold with
`safety.confirm_at`, or set `safety.dry_run: true` to see what it *would* do
without doing any of it.

Check what a permission unlocked:

```bash
glaze tools            # the 'enabled' column reflects your permissions
```

## 6. Add voice

```bash
pip install -e '.[voice,stt,tts]'
```

```yaml
voice:
  enabled: true
wakeword:
  enabled: true
  keyword: glaze
```

```bash
glaze devices          # find your microphone
glaze listen           # wait for "Glaze"
```

Speak the wake word, then your request — or both in one breath: *"Glaze, what's
the weather?"* works without a second prompt. Interrupt at any time by talking
over the reply.

With no wake-word engine installed, Glaze falls back to push-to-talk rather than
pretending to listen:

```bash
glaze listen --push-to-talk    # press Enter to speak
```

See [voice.md](voice.md) for engine choices, sensitivity tuning and barge-in.

## 7. Automate

Background routines are ordinary agent runs on a schedule:

```yaml
scheduler:
  enabled: true
  tasks:
    - name: morning-brief
      prompt: "Summarise today's calendar and the weather."
      at: "08:00"
      announce: true
    - name: inbox-triage
      prompt: "Check for unread email and summarise anything urgent."
      every: 30m
```

They obey the same permissions and confirmations as anything you ask directly —
a scheduled task cannot do something you could not have asked for interactively.

## Where things live

| | |
| --- | --- |
| config | `~/.config/glaze/config.yaml` |
| memory database | `~/.local/share/glaze/memory.db` |
| logs | `~/.local/share/glaze/logs/glaze.jsonl` |
| your skills | `~/.local/share/glaze/skills/` |
| your prompt overrides | `~/.local/share/glaze/prompts/` |

(macOS: `~/Library/Application Support/glaze`; Windows: `%APPDATA%\glaze`.)

## Troubleshooting

**"all providers failed"** — `glaze doctor` shows the underlying error. For
Ollama, check it is running (`ollama serve`) and the model is pulled.

**A tool says "blocked by safety policy"** — the message names the missing
permission or the path outside the sandbox. Add it to `safety.permissions` or
`safety.allowed_paths`.

**A skill shows "unavailable"** — `glaze skills` explains why: a missing package,
absent credentials, or no display. The install hint is in the detail column.

**It picks the wrong tool** — you are probably on the `scripted` provider, which
matches keywords rather than reasoning. Configure a real model.

**Wake word triggers on the television** — raise `wakeword.consecutive_frames`
to 2 or 3 and lower `wakeword.sensitivity`.

**Everything is too chatty** — `general.verbosity: terse`, or run with `-q`.
