"""Anthropic Messages API adapter.

Differences from the OpenAI shape that this adapter absorbs:

* the system prompt is a top-level field, not a message;
* content is always a list of typed blocks (``text``, ``tool_use``, ``tool_result``);
* tool results are ``user`` messages containing ``tool_result`` blocks;
* ``max_tokens`` is mandatory.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from glaze.core.errors import (
    AuthenticationError,
    ContextWindowExceeded,
    LLMError,
    RateLimitError,
)
from glaze.core.http import HttpClient, HttpError
from glaze.core.utils.timing import Stopwatch
from glaze.llm.base import (
    ChatMessage,
    ChunkType,
    Completion,
    CompletionChunk,
    CompletionRequest,
    FinishReason,
    LLMProvider,
    ProviderCapabilities,
    Role,
    ToolCall,
)
from glaze.llm.registry import register_provider
from glaze.observability.metrics import TokenUsage

DEFAULT_MAX_TOKENS = 4096
API_VERSION = "2023-06-01"


@register_provider("anthropic")
class AnthropicProvider(LLMProvider):
    """api.anthropic.com/v1/messages."""

    default_base_url = "https://api.anthropic.com/v1"
    requires_api_key = True

    def __init__(
        self,
        name: str,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float | None = 0.2,
        max_tokens: int | None = None,
        top_p: float | None = None,
        timeout: float = 120.0,
        headers: dict[str, str] | None = None,
        extra: dict[str, Any] | None = None,
        supports_tools: bool | None = None,
        supports_vision: bool | None = None,
        max_context: int | None = None,
        http_client: Any = None,
        **_ignored: Any,
    ) -> None:
        super().__init__(name=name, model=model)
        self.api_key = api_key
        self.base_url = (base_url or self.default_base_url).rstrip("/")
        self.temperature = temperature
        self.max_tokens = max_tokens or DEFAULT_MAX_TOKENS
        self.top_p = top_p
        self.timeout = timeout
        self.extra = extra or {}
        self._extra_headers = headers or {}
        self._http = http_client or HttpClient(timeout=timeout)
        self._owns_http = http_client is None
        self._caps = ProviderCapabilities(
            tools=True if supports_tools is None else supports_tools,
            streaming=True,
            vision=True if supports_vision is None else supports_vision,
            json_mode=False,  # steered by prompt + tool schemas instead
            max_context=max_context or 200_000,
        )

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._caps

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "anthropic-version": API_VERSION,
            **self._extra_headers,
        }
        if self.api_key:
            headers["x-api-key"] = self.api_key
        return headers

    # -- encoding ---------------------------------------------------------- #
    def _payload(self, request: CompletionRequest, *, stream: bool) -> dict[str, Any]:
        system_parts = [m.content for m in request.messages if m.role is Role.SYSTEM and m.content]
        body: dict[str, Any] = {
            "model": self.model,
            "messages": self._encode_messages(request.messages),
            "max_tokens": request.max_tokens or self.max_tokens,
            "stream": stream,
        }
        if system_parts:
            body["system"] = "\n\n".join(system_parts)
        temperature = request.temperature if request.temperature is not None else self.temperature
        if temperature is not None:
            body["temperature"] = temperature
        top_p = request.top_p if request.top_p is not None else self.top_p
        if top_p is not None:
            body["top_p"] = top_p
        if request.stop:
            body["stop_sequences"] = request.stop
        if request.tools and self._caps.tools:
            body["tools"] = [t.to_anthropic() for t in request.tools]
            if request.tool_choice == "required":
                body["tool_choice"] = {"type": "any"}
            elif request.tool_choice and request.tool_choice not in ("auto", "none"):
                body["tool_choice"] = {"type": "tool", "name": request.tool_choice}
        body.update(self.extra)
        body.update(request.extra)
        return body

    def _encode_messages(self, messages: list[ChatMessage]) -> list[dict[str, Any]]:
        """Convert Glaze messages to Anthropic's block format.

        Consecutive tool results are merged into a single ``user`` message,
        which is what the API expects after a parallel tool-use turn.
        """
        encoded: list[dict[str, Any]] = []
        pending_results: list[dict[str, Any]] = []

        def _flush_results() -> None:
            if pending_results:
                encoded.append({"role": "user", "content": list(pending_results)})
                pending_results.clear()

        for message in messages:
            if message.role is Role.SYSTEM:
                continue
            if message.role is Role.TOOL:
                pending_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": message.tool_call_id or "",
                        "content": message.content or "",
                    }
                )
                continue

            _flush_results()
            blocks: list[dict[str, Any]] = []
            for image in message.images:
                blocks.append(
                    {
                        "type": "image",
                        "source": (
                            {"type": "url", "url": image.url}
                            if image.url
                            else {
                                "type": "base64",
                                "media_type": image.media_type,
                                "data": image.to_base64(),
                            }
                        ),
                    }
                )
            if message.content:
                blocks.append({"type": "text", "text": message.content})
            for call in message.tool_calls:
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": call.id,
                        "name": call.name,
                        "input": call.arguments,
                    }
                )
            if not blocks:
                continue
            encoded.append({"role": message.role.value, "content": blocks})

        _flush_results()
        return encoded

    # -- completion -------------------------------------------------------- #
    async def complete(self, request: CompletionRequest) -> Completion:
        watch = Stopwatch()
        try:
            response = await self._http.post(
                f"{self.base_url}/messages",
                json=self._payload(request, stream=False),
                headers=self._headers(),
                timeout=self.timeout,
            )
        except HttpError as exc:
            raise self._translate(exc) from exc
        if not response.ok:
            raise self._translate(
                HttpError(f"HTTP {response.status}", status=response.status, body=response.text)
            )
        return self._parse(response.json(), watch.stop())

    def _parse(self, data: dict[str, Any], latency: float) -> Completion:
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in data.get("content") or []:
            if block.get("type") == "text":
                text_parts.append(block.get("text", ""))
            elif block.get("type") == "tool_use":
                tool_calls.append(
                    ToolCall(
                        name=block.get("name", ""),
                        arguments=block.get("input") or {},
                        id=block.get("id") or "",
                    )
                )
        return Completion(
            text="".join(text_parts),
            tool_calls=tool_calls,
            finish_reason=_finish_reason(data.get("stop_reason"), bool(tool_calls)),
            model=data.get("model") or self.model,
            provider=self.name,
            usage=_usage(data.get("usage")),
            raw=data,
            latency_s=latency,
        )

    # -- streaming --------------------------------------------------------- #
    async def stream(self, request: CompletionRequest) -> AsyncIterator[CompletionChunk]:
        watch = Stopwatch()
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        # tool_use arrives as a start block plus incremental partial-JSON deltas.
        pending: dict[int, dict[str, Any]] = {}
        usage = TokenUsage()
        stop_reason: str | None = None
        model = self.model

        try:
            async for payload in self._http.stream_sse(
                f"{self.base_url}/messages",
                json=self._payload(request, stream=True),
                headers=self._headers(),
                timeout=self.timeout,
            ):
                try:
                    event = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                kind = event.get("type")

                if kind == "message_start":
                    message = event.get("message") or {}
                    model = message.get("model") or model
                    usage = _usage(message.get("usage"))
                elif kind == "content_block_start":
                    block = event.get("content_block") or {}
                    if block.get("type") == "tool_use":
                        pending[event.get("index", 0)] = {
                            "id": block.get("id", ""),
                            "name": block.get("name", ""),
                            "json": "",
                        }
                elif kind == "content_block_delta":
                    delta = event.get("delta") or {}
                    if delta.get("type") == "text_delta":
                        chunk = delta.get("text", "")
                        if chunk:
                            text_parts.append(chunk)
                            yield CompletionChunk(type=ChunkType.TEXT, text=chunk)
                    elif delta.get("type") == "input_json_delta":
                        slot = pending.setdefault(
                            event.get("index", 0), {"id": "", "name": "", "json": ""}
                        )
                        slot["json"] += delta.get("partial_json", "")
                elif kind == "content_block_stop":
                    slot = pending.pop(event.get("index", -1), None)
                    if slot and slot.get("name"):
                        call = ToolCall.from_json_arguments(
                            slot["name"], slot["json"] or "{}", slot["id"]
                        )
                        tool_calls.append(call)
                        yield CompletionChunk(type=ChunkType.TOOL_CALL, tool_call=call)
                elif kind == "message_delta":
                    stop_reason = (event.get("delta") or {}).get("stop_reason") or stop_reason
                    extra_usage = _usage(event.get("usage"))
                    usage.completion_tokens += extra_usage.completion_tokens
                elif kind == "error":
                    raise LLMError(
                        f"{self.name}: {(event.get('error') or {}).get('message', 'stream error')}"
                    )
        except HttpError as exc:
            raise self._translate(exc) from exc

        yield CompletionChunk(
            type=ChunkType.DONE,
            completion=Completion(
                text="".join(text_parts),
                tool_calls=tool_calls,
                finish_reason=_finish_reason(stop_reason, bool(tool_calls)),
                model=model,
                provider=self.name,
                usage=usage,
                latency_s=watch.stop(),
            ),
        )

    def _translate(self, exc: HttpError) -> Exception:
        status = exc.status
        body = (exc.body or "")[:400]
        details = {"provider": self.name, "model": self.model, "body": body}
        if status in (401, 403):
            return AuthenticationError(f"{self.name}: authentication failed", details=details)
        if status == 429:
            return RateLimitError(f"{self.name}: rate limited", details=details)
        if status == 400 and "prompt is too long" in body.lower():
            return ContextWindowExceeded(f"{self.name}: context window exceeded", details=details)
        if status is not None and status >= 500:
            return LLMError(f"{self.name}: server error ({status})", details=details, retryable=True)
        return LLMError(f"{self.name}: {exc.message}", details=details, retryable=exc.retryable)

    async def aclose(self) -> None:
        if self._owns_http:
            await self._http.aclose()


def _finish_reason(raw: str | None, has_tools: bool) -> FinishReason:
    if raw == "tool_use" or has_tools:
        return FinishReason.TOOL_CALLS
    if raw == "max_tokens":
        return FinishReason.LENGTH
    return FinishReason.STOP


def _usage(raw: dict[str, Any] | None) -> TokenUsage:
    if not raw:
        return TokenUsage()
    return TokenUsage(
        prompt_tokens=int(raw.get("input_tokens") or 0),
        completion_tokens=int(raw.get("output_tokens") or 0),
        cached_tokens=int(raw.get("cache_read_input_tokens") or 0),
        calls=1,
    )


__all__ = ["AnthropicProvider"]
