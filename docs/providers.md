# LLM providers

Glaze is provider-agnostic. The agent speaks in `ChatMessage` / `ToolCall` /
`Completion`; each adapter translates to and from its vendor's wire format.

## Bundled adapters

| `type` | endpoint | tools | vision | streaming |
| --- | --- | --- | --- | --- |
| `openai` | api.openai.com | yes | yes | yes |
| `anthropic` | api.anthropic.com | yes | yes | yes |
| `gemini` | generativelanguage.googleapis.com | yes | yes | yes |
| `ollama` | localhost:11434 | model-dependent | model-dependent | yes |
| `openrouter` | openrouter.ai | yes | model-dependent | yes |
| `lmstudio` | localhost:1234 | yes | model-dependent | yes |
| `openai_compatible` | anything | yes | configurable | yes |
| `scripted` | none — offline | yes | no | yes |

```bash
glaze providers    # what is registered in your installation
```

## Configuring one

```yaml
llm:
  default: anthropic
  fallbacks: [openai]        # tried in order when the primary fails
  providers:
    anthropic:
      type: anthropic
      model: claude-sonnet-4-5
      api_key: ${ANTHROPIC_API_KEY}
      max_tokens: 4096
    openai:
      type: openai
      model: gpt-4o-mini
      api_key: ${OPENAI_API_KEY}
```

`${VAR}` expansion (and `${VAR:-default}`) means the file is safe to commit.

## Role routing

Different parts of the agent can use different models without any code change:

```yaml
llm:
  default: local            # cheap and fast for ordinary turns
  roles:
    planner: anthropic      # a strong model for decomposition
    summarizer: local       # cheap for conversation compaction
    vision: openai          # the only one that can see images
```

Unmapped roles fall back to `default`. The roles in use are `agent`, `planner`,
`summarizer` and `vision`.

## Local models

**Ollama** is the default. Tool calling needs a model that supports it —
`llama3.1`, `llama3.2`, `llama3.3`, `qwen2.5`, `qwen3`, `mistral`, `command-r`
and `hermes3` all do. Glaze infers this from the model name:

```yaml
llm:
  providers:
    local:
      type: ollama
      model: llama3.1
      base_url: http://localhost:11434
```

Override the inference for a model Glaze does not recognise:

```yaml
      supports_tools: true
      supports_vision: false
      max_context: 32768
```

**Anything OpenAI-compatible** — vLLM, llama.cpp's server, Together, Groq,
DeepSeek, Fireworks:

```yaml
    custom:
      type: openai_compatible
      model: my-model
      base_url: http://localhost:8000/v1
      api_key: ${MY_API_KEY}
```

## Models without tool calling

Glaze does not give up on them. `LLMRouter` injects a JSON tool protocol into
the system prompt and parses the reply back into a `ToolCall`:

```json
{"tool": "weather.current", "arguments": {"city": "Lisbon"}}
```

The agent loop never sees the difference. Quality is lower than native function
calling — small models drift out of the format — but it works, and it means a
7B local model is usable.

## Resilience

The router distinguishes error types, because the right response differs:

| condition | response |
| --- | --- |
| rate limit (429) | back off and retry, honouring `retry-after` |
| server error (5xx) | retry with exponential backoff and jitter |
| authentication (401/403) | **fail over immediately** — a bad key will not fix itself |
| context window exceeded | surfaced as a typed error, not a retry |
| all providers exhausted | one `LLMError` naming what was tried |

```yaml
llm:
  max_retries: 3
  fallbacks: [openai, local]
```

Streaming does not retry mid-stream — partial output has already reached the
user — but a failure *before* the first token falls back to a non-streaming call,
which does retry and fail over.

## Writing an adapter

Two methods are mandatory; everything else has a working default.

```python
from glaze.llm.base import (
    Completion, CompletionRequest, LLMProvider, ProviderCapabilities,
)
from glaze.llm.registry import register_provider


@register_provider("mybackend")
class MyProvider(LLMProvider):
    def __init__(self, name, model, *, api_key=None, base_url=None,
                 http_client=None, **options):
        super().__init__(name=name, model=model)
        self.api_key = api_key
        self._http = http_client or HttpClient()

    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(tools=True, streaming=True, vision=False)

    async def complete(self, request: CompletionRequest) -> Completion:
        response = await self._http.post_json(..., json=self._encode(request))
        return self._decode(response)
```

Notes that save time:

- **Take `http_client` as a parameter.** Injecting `FakeHttpClient` is how the
  entire adapter suite is tested without a network.
- **Translate errors into Glaze's typed errors** (`RateLimitError`,
  `AuthenticationError`, `ContextWindowExceeded`, `LLMError(retryable=...)`).
  The router's retry-versus-failover decision depends on them.
- **`stream()` is optional.** The default wraps `complete()` and emits one text
  chunk plus the `DONE` chunk, so callers never branch on capability.
- **Emit a `DONE` chunk** carrying the assembled `Completion` if you do
  implement streaming — that is where tool calls and token usage arrive.

Distribute it as a package with an entry point; no core changes:

```toml
[project.entry-points."glaze.llm_providers"]
mybackend = "glaze_mybackend:MyProvider"
```

## The scripted provider

`type: scripted` is a deterministic offline backend used by the test suite,
`glaze doctor` and first-run demos. Given tool schemas it picks one by keyword
overlap, then summarises the result — so a fresh checkout genuinely exercises
the ReAct loop with no API key.

In tests it doubles as a scripting seam:

```python
provider = ScriptedProvider(heuristics=False)
provider.push(
    ToolCall("filesystem.read_file", {"path": "/tmp/x"}),
    "The file contains three lines.",
)
```

It is not intelligent and does not pretend to be. Its job is to make the
machinery observable before any model exists.

## Cost and latency

- Map `summarizer` to a cheap model — conversation compaction is frequent and
  undemanding.
- `agent.planner.mode: auto` (the default) skips planning for single-action
  requests, saving a call on most turns.
- `agent.reflection: false` removes a call per iteration at the cost of worse
  stopping decisions.
- `memory.embeddings.provider: hashing` (the default) costs nothing and needs no
  network.

`glaze` tracks tokens per model; see `/stats` in the REPL or the `tokens`
section of `glaze doctor`.
