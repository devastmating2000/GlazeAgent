"""The single entry point the rest of Glaze uses to talk to a model.

:class:`LLMRouter` owns four concerns that would otherwise be smeared across
every call site:

* **role routing** — ``router.complete(..., role="planner")`` picks whichever
  provider the config maps to that role;
* **resilience** — retries with backoff, then failover down the configured
  fallback chain, with typed errors deciding which is appropriate;
* **capability levelling** — providers without native function calling are
  driven through a JSON tool protocol, and a model that *has* tool calling but
  writes the call as text anyway is understood all the same, so the agent loop
  never has to care;
* **observability** — every call is traced, timed, token-counted and (optionally)
  logged with its full prompt.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import AsyncIterator, Sequence
from typing import Any

from glaze.config.schema import LLMConfig
from glaze.core.errors import (
    AuthenticationError,
    LLMError,
    ProviderNotFound,
)
from glaze.core.events import EventBus
from glaze.core.utils.retry import RetryPolicy, retry_async
from glaze.core.utils.text import extract_json, truncate
from glaze.llm.base import (
    ChatMessage,
    ChunkType,
    Completion,
    CompletionChunk,
    CompletionRequest,
    FinishReason,
    FunctionSchema,
    LLMProvider,
    Role,
    ToolCall,
)
from glaze.llm.registry import create_provider
from glaze.observability.logging import get_logger
from glaze.observability.metrics import MetricsRegistry, get_metrics
from glaze.observability.tracing import Tracer, get_tracer

_log = get_logger("llm.router")

#: Appended to the system prompt for providers without native tool calling.
JSON_TOOL_PROTOCOL = """
You can use tools. When you want to call one, reply with ONLY a JSON object:

{"tool": "<tool name>", "arguments": {<arguments>}}

Reply with plain text (no JSON) when you are answering the user directly.
Never mix prose and the JSON call in the same reply.

Available tools:
{tools}
""".strip()

#: How much text is held back while it might still be a tool call. A model
#: writing a long JSON *answer* must not be silenced waiting for a call that is
#: never coming.
TOOL_CALL_HOLD_BYTES = 4096


class LLMRouter:
    """Provider-agnostic façade with retry, failover and capability levelling."""

    def __init__(
        self,
        config: LLMConfig,
        *,
        events: EventBus | None = None,
        metrics: MetricsRegistry | None = None,
        tracer: Tracer | None = None,
        http_client: Any = None,
        log_prompts: bool = True,
    ) -> None:
        self.config = config
        self._events = events
        self._metrics = metrics or get_metrics()
        self._tracer = tracer or get_tracer()
        self._http = http_client
        self._log_prompts = log_prompts
        self._providers: dict[str, LLMProvider] = {}
        self._retry = RetryPolicy(attempts=config.max_retries)

    # -- provider access --------------------------------------------------- #
    def provider(self, name: str | None = None, *, role: str | None = None) -> LLMProvider:
        """Resolve (and lazily construct) a provider by name or role."""
        key = name or (self.config.for_role(role) if role else self.config.default)
        if key not in self._providers:
            spec = self.config.providers.get(key)
            if spec is None:
                raise ProviderNotFound(
                    f"provider {key!r} is not configured",
                    details={"available": sorted(self.config.providers)},
                )
            self._providers[key] = create_provider(key, spec, http_client=self._http)
            _log.debug(
                "provider initialised",
                extra={"provider": key, "type": spec.type, "model": spec.model},
            )
        return self._providers[key]

    async def reload(self, name: str | None = None) -> None:
        """Rebuild providers from configuration on their next use.

        Configuration is mutable while Glaze runs — the desktop app can switch
        model, re-key a provider or point it at another endpoint mid-session —
        and a provider instance built from the old settings would keep using
        them for the life of the process. Dropping the cached instance is what
        makes a settings change take effect on the very next request.

        Sockets are closed here rather than left to the garbage collector,
        because re-keying a provider ten times should not leak ten pools.
        """
        targets = [name] if name else list(self._providers)
        for key in targets:
            backend = self._providers.pop(key, None)
            if backend is not None:
                with contextlib.suppress(Exception):
                    await backend.aclose()

    def chain(self, name: str | None = None, *, role: str | None = None) -> list[str]:
        """Primary provider followed by its fallbacks, de-duplicated."""
        primary = name or (self.config.for_role(role) if role else self.config.default)
        ordered = [primary, *[f for f in self.config.fallbacks if f != primary]]
        return [p for p in ordered if p in self.config.providers] or [primary]

    # -- completion -------------------------------------------------------- #
    async def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        tools: Sequence[FunctionSchema] = (),
        role: str | None = None,
        provider: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
        tool_choice: str | None = None,
        stop: Sequence[str] = (),
        extra: dict[str, Any] | None = None,
    ) -> Completion:
        """Complete once, retrying and failing over as configured."""
        request = CompletionRequest(
            messages=list(messages),
            tools=list(tools),
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
            tool_choice=tool_choice,
            stop=list(stop),
            extra=extra or {},
        )
        last_error: Exception | None = None

        for candidate in self.chain(provider, role=role):
            backend = self.provider(candidate)
            prepared, emulated = self._prepare(request, backend)
            try:
                completion = await retry_async(
                    lambda b=backend, r=prepared: self._call(b, r, role),
                    self._retry,
                    on_retry=lambda exc, attempt, delay, p=candidate: self._on_retry(
                        p, exc, attempt, delay
                    ),
                )
            except AuthenticationError as exc:
                # A bad key will not fix itself: skip straight to the next provider.
                last_error = exc
                _log.warning(
                    "provider auth failed, failing over",
                    extra={"provider": candidate, "error": str(exc)},
                )
                continue
            except Exception as exc:  # noqa: BLE001 - try the next provider
                last_error = exc
                _log.warning(
                    "provider call failed",
                    extra={"provider": candidate, "error": str(exc)},
                )
                continue

            return _recover_tool_call(
                completion, emulated=emulated, offered=bool(request.tools)
            )

        raise LLMError(
            f"all providers failed ({', '.join(self.chain(provider, role=role))})",
            details={"last_error": str(last_error) if last_error else None},
        ) from last_error

    async def stream(
        self,
        messages: Sequence[ChatMessage],
        *,
        tools: Sequence[FunctionSchema] = (),
        role: str | None = None,
        provider: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
        tool_choice: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> AsyncIterator[CompletionChunk]:
        """Stream a completion from the primary provider.

        Streaming does not retry mid-stream — partial output has already reached
        the user.  A failure *before* the first chunk falls back to
        :meth:`complete`, which does retry and fail over.
        """
        request = CompletionRequest(
            messages=list(messages),
            tools=list(tools),
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
            tool_choice=tool_choice,
            extra=extra or {},
        )
        candidate = self.chain(provider, role=role)[0]
        backend = self.provider(candidate)
        prepared, emulated = self._prepare(request, backend)

        if not backend.capabilities.streaming or not self.config.stream:
            completion = await self.complete(
                messages,
                tools=tools,
                role=role,
                provider=provider,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=json_mode,
                tool_choice=tool_choice,
                extra=extra,
            )
            if completion.text:
                yield CompletionChunk(type=ChunkType.TEXT, text=completion.text)
            for call in completion.tool_calls:
                yield CompletionChunk(type=ChunkType.TOOL_CALL, tool_call=call)
            yield CompletionChunk(type=ChunkType.DONE, completion=completion)
            return

        started = False
        # Text that might still turn out to be a tool call written as prose is
        # held back rather than shown. Without this the user watches a JSON
        # object type itself out and *then* sees the tool run.
        held: list[str] = []
        holding = bool(request.tools)

        with self._tracer.span(
            "llm.stream", provider=candidate, model=backend.model, role=role or "agent"
        ) as span:
            await self._emit("llm.request", provider=candidate, model=backend.model, role=role, stream=True)
            try:
                async for chunk in backend.stream(prepared):
                    started = True

                    if holding and chunk.type is ChunkType.TEXT and chunk.text:
                        held.append(chunk.text)
                        buffered = "".join(held)
                        if _might_be_tool_call(buffered) and len(buffered) < TOOL_CALL_HOLD_BYTES:
                            continue
                        # Prose after all — release it in one piece and never
                        # buffer again on this stream.
                        holding = False
                        held.clear()
                        yield CompletionChunk(type=ChunkType.TEXT, text=buffered)
                        continue

                    if chunk.type is ChunkType.DONE and chunk.completion is not None:
                        completion = chunk.completion
                        completion = _recover_tool_call(
                            completion, emulated=emulated, offered=bool(request.tools)
                        )
                        if held and not completion.tool_calls:
                            # Held text that was not a tool call still belongs to
                            # the user.
                            yield CompletionChunk(type=ChunkType.TEXT, text="".join(held))
                        held.clear()
                        chunk = CompletionChunk(type=ChunkType.DONE, completion=completion)
                        self._record(completion, span, candidate, role)
                    yield chunk
            except Exception as exc:
                span.record_error(exc)
                if started:
                    raise
                _log.warning(
                    "stream failed before first token; falling back to non-streaming",
                    extra={"provider": candidate, "error": str(exc)},
                )
                completion = await self.complete(
                    messages,
                    tools=tools,
                    role=role,
                    provider=provider,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    json_mode=json_mode,
                    tool_choice=tool_choice,
                    extra=extra,
                )
                if completion.text:
                    yield CompletionChunk(type=ChunkType.TEXT, text=completion.text)
                for call in completion.tool_calls:
                    yield CompletionChunk(type=ChunkType.TOOL_CALL, tool_call=call)
                yield CompletionChunk(type=ChunkType.DONE, completion=completion)

    async def complete_json(
        self,
        messages: Sequence[ChatMessage],
        *,
        role: str | None = None,
        retries: int = 2,
        **kwargs: Any,
    ) -> Any:
        """Complete and parse JSON, re-asking on malformed output.

        Used by the planner and the reflector.  Returns ``None`` if the model
        never produces parsable JSON, letting callers fall back gracefully
        rather than crash a run.
        """
        conversation = list(messages)
        for attempt in range(retries + 1):
            completion = await self.complete(
                conversation, role=role, json_mode=True, **kwargs
            )
            parsed = extract_json(completion.text)
            if parsed is not None:
                return parsed
            if attempt == retries:
                break
            _log.debug("model returned non-JSON, re-asking", extra={"attempt": attempt + 1})
            conversation = [
                *conversation,
                completion.to_message(),
                ChatMessage.user(
                    "That was not valid JSON. Reply with ONLY the JSON object, no prose, "
                    "no code fences."
                ),
            ]
        return None

    # -- helpers ----------------------------------------------------------- #
    def _prepare(
        self, request: CompletionRequest, backend: LLMProvider
    ) -> tuple[CompletionRequest, bool]:
        """Adapt the request to the backend's capabilities.

        Returns ``(request, emulated)`` where ``emulated`` means tool calls must
        be parsed out of the text response afterwards.
        """
        if not request.tools or backend.capabilities.tools:
            return request, False

        catalogue = "\n".join(
            f"- {tool.name}: {tool.description}\n  parameters: "
            f"{json.dumps(tool.parameters.get('properties', {}), default=str)}"
            for tool in request.tools
        )
        instructions = JSON_TOOL_PROTOCOL.replace("{tools}", catalogue)
        messages = list(request.messages)
        for index, message in enumerate(messages):
            if message.role is Role.SYSTEM:
                messages[index] = ChatMessage.system(f"{message.content}\n\n{instructions}")
                break
        else:
            messages.insert(0, ChatMessage.system(instructions))

        adapted = CompletionRequest(
            messages=messages,
            tools=[],
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            top_p=request.top_p,
            stop=request.stop,
            json_mode=False,
            extra=request.extra,
        )
        return adapted, True

    async def _call(
        self, backend: LLMProvider, request: CompletionRequest, role: str | None
    ) -> Completion:
        with self._tracer.span(
            "llm.complete",
            provider=backend.name,
            model=backend.model,
            role=role or "agent",
            messages=len(request.messages),
            tools=len(request.tools),
        ) as span:
            await self._emit(
                "llm.request",
                provider=backend.name,
                model=backend.model,
                role=role,
                messages=len(request.messages),
            )
            if self._log_prompts:
                _log.debug(
                    "llm request",
                    extra={
                        "provider": backend.name,
                        "model": backend.model,
                        "role": role,
                        "prompt": [m.to_dict() for m in request.messages],
                    },
                )
            completion = await backend.complete(request)
            self._record(completion, span, backend.name, role)
            return completion

    def _record(
        self, completion: Completion, span: Any, provider: str, role: str | None
    ) -> None:
        self._metrics.increment("llm.calls", provider=provider, role=role or "agent")
        self._metrics.record_tokens(completion.model or provider, completion.usage)
        span.set(
            prompt_tokens=completion.usage.prompt_tokens,
            completion_tokens=completion.usage.completion_tokens,
            finish_reason=completion.finish_reason.value,
            tool_calls=len(completion.tool_calls),
        )
        if self._log_prompts:
            _log.debug(
                "llm response",
                extra={
                    "provider": provider,
                    "model": completion.model,
                    "finish_reason": completion.finish_reason.value,
                    "tokens": completion.usage.to_dict(),
                    "text": truncate(completion.text, 2000),
                    "tool_calls": [c.to_dict() for c in completion.tool_calls],
                },
            )
        if self._events is not None:
            self._events.emit_nowait(
                "llm.response",
                source="llm",
                provider=provider,
                model=completion.model,
                tokens=completion.usage.total_tokens,
                tool_calls=[c.name for c in completion.tool_calls],
                latency_s=round(completion.latency_s, 3),
            )

    def _on_retry(self, provider: str, exc: BaseException, attempt: int, delay: float) -> None:
        self._metrics.increment("llm.retries", provider=provider)
        _log.warning(
            "retrying llm call",
            extra={
                "provider": provider,
                "attempt": attempt,
                "delay_s": round(delay, 2),
                "error": str(exc),
            },
        )

    async def _emit(self, name: str, **payload: Any) -> None:
        if self._events is not None:
            await self._events.emit(name, source="llm", **payload)

    @property
    def token_usage(self) -> dict[str, Any]:
        return self._metrics.total_tokens.to_dict()

    async def aclose(self) -> None:
        for backend in self._providers.values():
            # Shutdown must not raise, whatever a provider does on close.
            with contextlib.suppress(Exception):
                await backend.aclose()
        self._providers.clear()


def _might_be_tool_call(text: str) -> bool:
    """Whether streamed text could still turn out to be a tool call.

    Deliberately narrow. Only a response that *begins* with a brace, a bracket
    or a code fence is held back, so ordinary prose is released the moment its
    first character arrives and streaming feels no different.
    """
    stripped = text.lstrip()
    if not stripped:
        return True  # nothing to judge yet
    if stripped[0] in "{[":
        return True
    return "```".startswith(stripped[:3])


def _recover_tool_call(
    completion: Completion, *, emulated: bool, offered: bool
) -> Completion:
    """Turn a tool call the model wrote as text into a real one.

    Two situations need this, and only one of them was handled before.

    The expected one is a backend with no native function calling, driven
    through :data:`JSON_TOOL_PROTOCOL`: it was *told* to reply with JSON, so
    anything tool-shaped is a tool call.

    The other is a model that has native tool calling and does not use it. Small
    local models do this constantly — they print the call as a fenced JSON block
    instead of emitting it on the tool channel — and the result is the agent
    showing the user a JSON object where an action should have happened. Since
    tools were offered, the honest reading of a tool-shaped reply is that the
    model meant to call one, so it is treated as a call rather than as an
    answer. If it names a tool that does not exist, the executor says so and the
    loop can correct itself — which is a great deal better than the user reading
    JSON.

    That second case is held to a stricter shape (both a name and an arguments
    key) so a model legitimately answering *with* JSON is not misread as calling
    something.
    """
    if completion.tool_calls or not completion.text.strip():
        return completion
    if not emulated and not offered:
        return completion

    payload = extract_json(completion.text)
    items = payload if isinstance(payload, list) else [payload]
    calls: list[ToolCall] = []

    for item in items:
        if not isinstance(item, dict):
            continue
        name = item.get("tool") or item.get("name") or item.get("function")
        arguments = item.get("arguments", item.get("args", item.get("parameters")))

        # Models copy the OpenAI wire format they were trained on.
        if isinstance(name, dict):
            inner = name
            name = inner.get("name")
            arguments = inner.get("arguments", arguments)
        if isinstance(arguments, str):
            parsed = extract_json(arguments)
            arguments = parsed if isinstance(parsed, dict) else {"value": arguments}

        if not isinstance(name, str) or not name:
            continue
        if not emulated and arguments is None:
            continue  # too loose a shape to call a tool on
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            arguments = {"value": arguments}
        calls.append(ToolCall(name=name, arguments=arguments))

    if not calls:
        return completion

    _log.debug(
        "recovered a tool call the model wrote as text",
        extra={"tools": [call.name for call in calls], "emulated": emulated},
    )
    completion.tool_calls = calls
    completion.finish_reason = FinishReason.TOOL_CALLS
    completion.text = ""
    return completion


__all__ = ["JSON_TOOL_PROTOCOL", "TOOL_CALL_HOLD_BYTES", "LLMRouter"]
