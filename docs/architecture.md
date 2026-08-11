# Architecture

Glaze is a small dependency-light core surrounded by pluggable layers. Nothing
in the core knows about a specific LLM vendor, audio backend or operating-system
API; those live behind protocols that configuration selects at startup.

```
                       ┌───────────────────────────────┐
  front-ends           │  cli  ·  (future: desktop UI) │
                       └───────────────┬───────────────┘
                                       │  events + GlazeApp API
                       ┌───────────────▼───────────────┐
  orchestration        │  runtime.GlazeApp             │  composition root
                       │  runtime.TaskScheduler        │  background routines
                       └───────────────┬───────────────┘
             ┌─────────────────────────┼─────────────────────────┐
             ▼                         ▼                         ▼
   ┌──────────────────┐    ┌────────────────────┐    ┌────────────────────┐
   │ agent            │    │ voice + wakeword   │    │ skills             │
   │  loop (ReAct)    │    │  pipeline, VAD     │    │  loader, manifests │
   │  reflection      │    │  STT / TTS         │    │  16 built-ins      │
   └────────┬─────────┘    └────────────────────┘    └─────────┬──────────┘
            │                                                  │
    ┌───────┴────────┬───────────────┬──────────────┐          │
    ▼                ▼               ▼              ▼          ▼
┌────────┐   ┌─────────────┐   ┌──────────┐   ┌────────┐  ┌────────┐
│ planner│   │ memory      │   │ llm      │   │ safety │  │ tools  │
│ graph  │   │ 4 layers    │   │ router   │   │ policy │  │registry│
│ sched. │   │ sqlite+vec  │   │ providers│   │approval│  │executor│
└────────┘   └─────────────┘   └──────────┘   └────────┘  └────────┘
    └────────────────┴───────────────┴──────────────┴──────────┘
                                 │
                       ┌─────────▼─────────┐
  foundation           │ core              │  events · DI · lifecycle
                       │ observability     │  logging · metrics · tracing
                       │ config            │  schema · layered loader
                       └───────────────────┘
```

Dependencies point downward only. `glaze.core` imports nothing from the layers
above it, which is what keeps every component testable in isolation.

## The composition root

`GlazeApp` is the only place that knows which concrete class backs which
protocol. It reads configuration, constructs the implementations, registers them
in a DI container, starts services in order and stops them in reverse.

Everything else takes its collaborators as constructor arguments. There is no
global state and no service locator inside business logic — `Container` is used
at composition time only. That is why the test suite can build an agent with a
scripted model, an in-memory database and a fake clipboard without touching a
single module-level singleton.

## The agent loop

```
think → plan → choose tools → execute → observe → reflect → continue → finish
```

Standard ReAct with three additions that matter in practice.

**Planning is conditional.** Planning costs a model call. `Planner.should_plan`
estimates complexity from linguistic signals — sequencing words, enumerations,
conjunctions, length — and skips it for the many requests that are one tool
call. "What time is it?" goes straight to the loop; "read my calendar, check the
weather and build me a schedule" gets a plan first.

**Reflection is conditional too.** Without it a loop has two failure modes:
stopping as soon as a tool succeeds (declaring victory on a partial answer), and
grinding forever on an approach that cannot work. The reflector guards both, but
it is skipped when the signal is unambiguous — three consecutive tool failures
trigger a re-plan structurally, with no tokens spent asking.

**The final answer is toolless.** When the work is done, the answer is requested
with tools switched off. At that point the model's job is to report, not to
start another action.

The loop terminates on a final answer, the iteration budget, cancellation
(Ctrl-C or a voice barge-in), or too many consecutive failures. It always
returns a `RunState`; failures are reported, never raised at the caller.

## Plans as dependency graphs

A `Plan` is a small DAG. That buys two things a flat list cannot:

- **Parallelism** — independent steps run at once, bounded by a semaphore.
- **Precise recovery** — when a step fails, the scheduler knows exactly which
  downstream steps to mark *skipped* and which are unaffected, so the run
  reports what was and was not achieved rather than hanging on pending work.

Re-planning feeds the failed plan *and* the successful steps back to the model
with an explicit instruction to find a different approach — the common failure
of naive re-planning is producing the same steps again.

## The tool contract

A tool declares — once, in code — its name, description, Pydantic argument
schema, required permissions and risk level. Everything else is handled by
`ToolExecutor`:

1. arguments validated against the schema;
2. safety policy consulted, human asked when it says *confirm*;
3. timeout applied, cancellation honoured;
4. failures converted into observations, never exceptions;
5. timings, events and traces recorded.

A tool body is therefore just the capability. Two styles are supported: a `Tool`
subclass for full control, or the `@tool` decorator, which derives the schema
from a function signature.

Tools are namespaced by their owning skill (`filesystem.read_file`), which keeps
names collision-free and lets a whole skill be unloaded atomically. The registry
resolves a bare name when it is unambiguous, because models routinely drop the
namespace.

## Safety as a single decision point

Every call passes through `SafetyPolicy.evaluate`, which combines four
independent signals:

1. **granted permissions** — has the user enabled this capability at all?
2. **declared risk** — the tool's own baseline;
3. **argument inspection** — path sandboxing, shell classification. A "medium
   risk" `shell.run` becomes CRITICAL when the command is `rm -rf /`, and
   chained commands are classified by their most dangerous segment, so
   `ls && rm -rf /` is not judged by its harmless first half;
4. **user rules** — explicit allow/confirm/deny globs, which take precedence.

Nothing else in the codebase decides whether an action is safe.

## Memory

Four layers over one SQLite store, distinguished by a `kind` column:

| layer | holds |
| --- | --- |
| short-term | the conversation window |
| long-term | durable preferences (`browser`, `work hours`) |
| episodic | completed tasks, with plan and outcome |
| semantic | facts learned about the user |

One row type means one index, one search path, one retention policy.

The conversation buffer **summarises rather than truncates** when it exceeds its
token budget, so the thread of a long session survives at a fixed context cost.
It never orphans a tool result from the assistant turn that requested it —
providers reject that.

Search is hybrid: a cosine score over embeddings blended with an FTS keyword
score. Embeddings alone miss exact tokens (a filename, an ID); keywords alone
miss paraphrase.

The default embedder is a feature-hashing implementation: deterministic,
offline, zero dependencies. It is lexical, not semantic — good enough for recall
over a personal store where the query usually shares vocabulary with the memory.
Swap in OpenAI or Ollama embeddings when that stops being true.

SQLite rather than a vector database because a personal assistant's memory is
thousands of rows, not millions; brute-force cosine over a few thousand vectors
takes single-digit milliseconds. The `MemoryStore` protocol is the seam for when
that changes.

## Provider abstraction

The agent speaks in `ChatMessage` / `ToolCall` / `Completion`. Each adapter
translates to and from its vendor's wire format — Anthropic's typed content
blocks, Gemini's `contents`/`parts`, Ollama's newline-delimited JSON stream.

`LLMRouter` adds four things above that:

- **role routing** — `role="planner"` picks whichever provider the config maps
  to that role, so a cheap model can summarise while a strong one plans;
- **resilience** — retry with backoff, then failover down the fallback chain.
  Typed errors decide which: a 429 backs off, a 401 fails over immediately
  because a bad key will not fix itself;
- **capability levelling** — providers without native function calling are
  driven through a JSON tool protocol, so the loop never branches on
  capabilities. The same layer rescues a model that *has* tool calling and
  writes the call as prose anyway: small local models routinely print a fenced
  JSON block instead of using the tool channel, and a tool-shaped reply to a
  request that offered tools is treated as the call it plainly is. Text that
  might still turn out to be one is held back while it streams, so nobody
  watches a JSON object type itself out before the tool runs;
- **observability** — every call traced, timed and token-counted.

## Events

Subsystems never call each other directly for notification. They publish
dot-namespaced events (`tool.executed`, `wakeword.detected`,
`agent.step.finished`) and interested parties subscribe with fnmatch patterns.

That is what lets the CLI render live tool activity, the logger record it and a
future desktop UI observe the same run — without the agent knowing any of them
exist. A slow or crashing subscriber can never stall the publisher: delivery is
supervised and exceptions are re-published as `bus.handler_error`.

## Observability

Everything is logged as structured records: prompts, responses, tool calls,
token usage, memory retrievals, timings and errors. Two sinks — a quiet human
console and newline-delimited JSON on disk — with independent levels, so the
terminal stays clean while the log keeps the full record.

Spans nest via contextvars and emit a timing metric on close, producing a
replayable tree of what the agent did with no external tracing backend. The API
mirrors OpenTelemetry closely enough that swapping in a real exporter is a
drop-in change.

Secrets are redacted at the formatter, by pattern *and* by registered value, so
a key cannot reach disk even if a subsystem logs a whole request payload.

## Optional dependencies

The rule: **never import a heavy package at module scope.** Skills import inside
the tool body via `core.optional.require`, so a missing package becomes an
actionable message delivered to the model as an observation, and a headless
machine still starts every skill — degraded, and honest about it in
`glaze doctor`.

## Extension points

| to add | do this | core changes |
| --- | --- | --- |
| a tool | subclass `Tool` or use `@tool` | none |
| a skill | folder with a `SKILL` object in `skills.paths` | none |
| an LLM provider | `@register_provider("name")` on an `LLMProvider` | none |
| a distributed skill or provider | publish to the `glaze.skills` / `glaze.llm_providers` entry-point group | none |
| an STT/TTS backend | implement the protocol, extend `create_stt` / `create_tts` | one factory |
| a wake-word engine | subclass `WakeWordEngine`, extend `create_engine` | one factory |
| a memory backend | implement `MemoryStore` | none |
| a front-end | consume `GlazeApp` + the event bus | none |
