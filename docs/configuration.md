# Configuration

## Where it comes from

Later layers win:

1. packaged defaults (`glaze/config/defaults.yaml`)
2. the first file found: `./glaze.yaml`, `./config/glaze.yaml`,
   `~/.config/glaze/config.yaml`, `~/.glaze/config.yaml` — or `$GLAZE_CONFIG`,
   or `--config`
3. `GLAZE_*` environment variables
4. programmatic overrides

```bash
glaze config init          # write a commented starter file
glaze config path          # which file is in use
glaze config validate      # check it, with field-level errors
glaze config show          # the effective config, secrets redacted
glaze config schema        # JSON Schema, for editor completion
```

Unknown keys are **rejected**, so a typo fails at startup with the field path
rather than being silently ignored.

## Environment variables

Nest with double underscores:

```bash
GLAZE_LLM__DEFAULT=openai
GLAZE_AGENT__MAX_ITERATIONS=20
GLAZE_LOGGING__DEBUG=true
GLAZE_SAFETY__PERMISSIONS='["*"]'
```

Values are parsed as YAML scalars, so `true`, `3`, `null` and `[a, b]` all
arrive with the right type.

Inside the file, `${VAR}` and `${VAR:-fallback}` expand — which is why the
shipped config can reference `${OPENAI_API_KEY}` and still be safe to commit.

## general

```yaml
general:
  assistant_name: Glaze
  user_name: null              # personalises replies
  language: en                 # BCP-47; drives STT/TTS and reply language
  timezone: null               # IANA, e.g. Europe/Lisbon; auto-detected if null
  verbosity: normal            # terse | normal | explanatory
  persona: >-                  # free text appended to the system prompt
    A calm, competent desktop copilot.
```

## paths

```yaml
paths:
  data_dir: ~/.local/share/glaze    # databases and state
  logs_dir: null                    # defaults to <data_dir>/logs
  cache_dir: null                   # defaults to <data_dir>/cache
  skills_dir: null                  # defaults to <data_dir>/skills
  workspace: ~                      # default cwd for file and shell tools
```

macOS defaults to `~/Library/Application Support/glaze`, Windows to
`%APPDATA%\glaze`.

## llm

See [providers.md](providers.md) for the full picture.

```yaml
llm:
  default: local
  fallbacks: []                # tried in order on failure
  roles:                       # agent | planner | summarizer | vision
    planner: anthropic
  stream: true
  max_retries: 3
  providers:
    local:
      type: ollama
      model: llama3.1
      base_url: http://localhost:11434
      temperature: 0.2
      max_tokens: null
      timeout: 120
      supports_tools: null     # override capability inference
      max_context: null
      headers: {}              # extra HTTP headers
      extra: {}                # provider-specific body parameters
```

## agent

```yaml
agent:
  max_iterations: 16           # hard ceiling on think→act cycles
  max_consecutive_errors: 3    # stop after this many failures in a row
  parallel_tools: true         # run independent read-only tools concurrently
  max_parallel_tools: 4
  tool_timeout: 120
  reflection: true             # reflect after each observation
  stream_responses: true
  include_memory: true         # inject the memory block into the system prompt
  max_observation_chars: 8000  # truncation budget for tool output
  system_prompt_extra: null    # appended to the system prompt
  verify_answers: true         # audit the answer against the goal before returning
  ask_when_unsure: true        # ask rather than guess when confidence is low
  max_visible_tools: 48        # above this, the router shortlists by relevance
  working_memory: true         # carry distilled facts between steps of a run
  rollback: true               # snapshot files before destructive calls
  planner:
    mode: auto                 # auto | always | never
    max_steps: 12
    allow_parallel: true
    max_parallel: 3
    replan_on_failure: true
    max_replans: 2
    step_retries: 2
    complexity_threshold: 2    # in auto mode, plan at or above this
```

`verify_answers` costs one extra model call, and only when the outcome is
genuinely open — a plain question answered from one successful read is not
audited. `max_visible_tools` matters once the catalogue is large: with 338
built-in tools, offering every schema every turn would dominate the context
window, so the router picks the relevant ones. Raise it if you would rather the
model saw everything.

Turning `reflection` off saves a model call per iteration at the cost of worse
stopping decisions. `planner.mode: never` is fastest and fine for
single-action use.

## memory

```yaml
memory:
  enabled: true
  database: null               # defaults to <data_dir>/memory.db
  short_term_max_tokens: 6000
  short_term_max_messages: 60
  summarize_after_tokens: 4500 # older turns are summarised past this
  recall_top_k: 6
  recall_min_score: 0.15
  episodic: true
  semantic: true
  long_term: true
  retention_days: null         # prune below this age; null keeps everything
  embeddings:
    provider: hashing          # hashing (offline) | openai | ollama | lmstudio
    model: text-embedding-3-small
    dimensions: 384
    api_key: null
```

Preferences and high-importance facts are never pruned.

## safety

Covered in [safety.md](safety.md).

```yaml
safety:
  permissions: [filesystem.read, system.info, clipboard, network,
                notifications, memory.write, notes, tasks, vcs.read]
  confirm_at: high             # safe | low | medium | high | critical
  deny_at: null
  approvals: console           # console | auto | deny
  approval_timeout_s: 120
  allow: []                    # tool globs that never prompt
  confirm: []                  # tool globs that always prompt
  deny: []                     # tool globs that are blocked
  allowed_paths: []            # empty = home + the launch directory
  denied_paths: [~/.ssh, ~/.gnupg]
  shell_allowlist: []          # non-empty = only these binaries may run
  shell_denylist: [mkfs, dd, shutdown, reboot, fdisk, diskutil]
  dry_run: false
```

## triggers

Proactivity: when Glaze may say something you did not ask for. Triggers only
ever *propose* — accepting one is what runs it.

```yaml
triggers:
  enabled: true
  quiet_hours: true            # say nothing unprompted in the window below
  quiet_start: "22:00"
  quiet_end: "08:00"
  max_pending: 5               # suggestions allowed to queue up unread
  min_gap_minutes: 5           # minimum gap between non-urgent suggestions
  sweep_interval_s: 300        # how often state-watching triggers are evaluated
  disabled: []                 # trigger names to switch off entirely
```

Urgency buys past the rate limit but never past quiet hours: a broken build at
3am is still not worth waking someone for. Dismissing a suggestion suppresses
that trigger for six hours, and three dismissals disable it — `suggestions.rules`
lists what is on and turns them back on.

## wakeword and voice

Covered in [voice.md](voice.md).

```yaml
wakeword:
  enabled: true
  engine: auto                 # auto | porcupine | openwakeword | transcription | energy | push_to_talk
  keyword: glaze
  aliases: [glaze, glace, glazed]
  sensitivity: 0.6
  min_confidence: 0.5
  consecutive_frames: 1        # raise in noisy rooms
  cooldown_s: 1.5
  frame_ms: 32
  input_device: null
  access_key: ${PICOVOICE_ACCESS_KEY}
  model_path: null
  push_to_talk: false
  hotkey: ctrl+space
  resume_listening_s: 8        # follow-up window

voice:
  enabled: false
  input_device: null
  output_device: null
  barge_in: true
  greeting: "Yes?"
  max_utterance_s: 30
  listen_timeout_s: 8
  stt:
    provider: auto             # auto | faster_whisper | whisper_api | vosk
    model: base
    language: null
    device: auto               # auto | cpu | cuda
    compute_type: int8
    sample_rate: 16000
  tts:
    provider: auto             # auto | piper | openai | elevenlabs | system
    voice: default
    rate: 1.0
    volume: 1.0
  vad:
    backend: auto              # auto | webrtc | energy
    aggressiveness: 2
    energy_threshold: 0.02
    silence_ms: 700
    min_speech_ms: 200
```

## vision

```yaml
vision:
  enabled: true
  capture_backend: auto        # auto | mss | pillow
  ocr_engine: auto             # auto | tesseract | easyocr
  monitor: 0                   # 0 = all, 1 = primary
  max_image_dimension: 1600    # downscale before sending to a model
  ocr_language: eng
  element_detection: true      # combine OCR with contour detection
```

## skills

```yaml
skills:
  enabled: ["*"]               # name globs
  disabled: []
  paths: []                    # extra folders scanned for skills
  autoload_builtin: true
  hot_reload: false
  settings:
    weather:
      units: metric
      default_location: null
    spotify:
      client_id: ${SPOTIFY_CLIENT_ID}
      client_secret: ${SPOTIFY_CLIENT_SECRET}
      refresh_token: ${SPOTIFY_REFRESH_TOKEN}
    email:
      imap_host: imap.gmail.com
      smtp_host: smtp.gmail.com
      smtp_port: 587
      username: ${EMAIL_USER}
      password: ${EMAIL_APP_PASSWORD}
    calendar:
      path: null               # defaults to <data_dir>/calendar.ics
```

## logging

```yaml
logging:
  level: INFO                  # DEBUG | INFO | WARNING | ERROR | CRITICAL
  debug: false                 # shorthand for level=DEBUG + verbose
  directory: null              # defaults to <data_dir>/logs
  json_file: true              # newline-delimited JSON
  console: true
  verbose: false               # structured fields on the console
  redact_secrets: true
  max_bytes: 10485760
  backup_count: 5
  log_prompts: true            # persist full prompts and completions
```

The console and the file have independent levels: the terminal stays quiet
during normal use while the JSON log keeps the full record. `--verbose` and
`--debug` raise the console level only.

## scheduler

```yaml
scheduler:
  enabled: false
  tasks:
    - name: morning-brief
      prompt: "Summarise today's calendar and the weather."
      at: "08:00"              # daily wall-clock time
      announce: true           # speak/print the result
    - name: inbox-triage
      prompt: "Check for unread email and summarise anything urgent."
      every: 30m               # interval: 15m, 2h, 1d
```

Scheduled runs obey the same permissions and confirmations as interactive ones.

## CLI overrides

```bash
glaze --provider openai --model gpt-4o run "..."
glaze --debug --verbose chat
glaze --dry-run run "tidy my downloads"
glaze -y run "..."             # auto-approve everything (careful)
glaze -q run "..."             # suppress decorative output
glaze --config ./project.yaml chat
```
