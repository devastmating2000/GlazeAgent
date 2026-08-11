"""Google Gemini (generativelanguage.googleapis.com) adapter.

Gemini's shape differs again: ``contents`` with ``parts``, the assistant role is
called ``model``, tools are ``functionDeclarations``, and tool results are
``functionResponse`` parts.  Streaming uses SSE when ``?alt=sse`` is requested.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from typing import Any

from glaze.core.errors import AuthenticationError, LLMError, RateLimitError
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


@register_provider("gemini")
@register_provider("google")
class GeminiProvider(LLMProvider):
    default_base_url = "https://generativelanguage.googleapis.com/v1beta"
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
        self.max_tokens = max_tokens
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
            json_mode=True,
            max_context=max_context or 1_000_000,
            embeddings=True,
        )

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._caps

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", **self._extra_headers}
        if self.api_key:
            headers["x-goog-api-key"] = self.api_key
        return headers

    def _url(self, method: str, *, stream: bool = False) -> str:
        suffix = "?alt=sse" if stream else ""
        return f"{self.base_url}/models/{self.model}:{method}{suffix}"

    # -- encoding ---------------------------------------------------------- #
    def _payload(self, request: CompletionRequest) -> dict[str, Any]:
        system_parts = [m.content for m in request.messages if m.role is Role.SYSTEM and m.content]
        generation: dict[str, Any] = {}
        temperature = request.temperature if request.temperature is not None else self.temperature
        if temperature is not None:
            generation["temperature"] = temperature
        if request.max_tokens or self.max_tokens:
            generation["maxOutputTokens"] = request.max_tokens or self.max_tokens
        top_p = request.top_p if request.top_p is not None else self.top_p
        if top_p is not None:
            generation["topP"] = top_p
        if request.stop:
            generation["stopSequences"] = request.stop
        if request.json_mode:
            generation["responseMimeType"] = "application/json"

        body: dict[str, Any] = {"contents": self._encode_messages(request.messages)}
        if generation:
            body["generationConfig"] = generation
        if system_parts:
            body["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
        if request.tools and self._caps.tools:
            body["tools"] = [{"functionDeclarations": [t.to_gemini() for t in request.tools]}]
            if request.tool_choice == "required":
                body["toolConfig"] = {"functionCallingConfig": {"mode": "ANY"}}
            elif request.tool_choice == "none":
                body["toolConfig"] = {"functionCallingConfig": {"mode": "NONE"}}
        body.update(self.extra)
        body.update(request.extra)
        return body

    def _encode_messages(self, messages: list[ChatMessage]) -> list[dict[str, Any]]:
        contents: list[dict[str, Any]] = []
        for message in messages:
            if message.role is Role.SYSTEM:
                continue
            if message.role is Role.TOOL:
                contents.append(
                    {
                        "role": "user",
                        "parts": [
                            {
                                "functionResponse": {
                                    "name": message.name or "tool",
                                    "response": _as_response_object(message.content),
                                }
                            }
                        ],
                    }
                )
                continue

            parts: list[dict[str, Any]] = []
            if message.content:
                parts.append({"text": message.content})
            for image in message.images:
                if image.data is not None:
                    parts.append(
                        {"inlineData": {"mimeType": image.media_type, "data": image.to_base64()}}
                    )
                elif image.url:
                    parts.append(
                        {"fileData": {"mimeType": image.media_type, "fileUri": image.url}}
                    )
            for call in message.tool_calls:
                parts.append({"functionCall": {"name": call.name, "args": call.arguments}})
            if not parts:
                continue
            contents.append(
                {"role": "model" if message.role is Role.ASSISTANT else "user", "parts": parts}
            )
        return contents

    # -- completion -------------------------------------------------------- #
    async def complete(self, request: CompletionRequest) -> Completion:
        watch = Stopwatch()
        try:
            response = await self._http.post(
                self._url("generateContent"),
                json=self._payload(request),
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
        text_parts, tool_calls, finish = _extract(data)
        return Completion(
            text="".join(text_parts),
            tool_calls=tool_calls,
            finish_reason=_finish_reason(finish, bool(tool_calls)),
            model=data.get("modelVersion") or self.model,
            provider=self.name,
            usage=_usage(data.get("usageMetadata")),
            raw=data,
            latency_s=latency,
        )

    async def stream(self, request: CompletionRequest) -> AsyncIterator[CompletionChunk]:
        watch = Stopwatch()
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        usage = TokenUsage()
        finish: str | None = None

        try:
            async for payload in self._http.stream_sse(
                self._url("streamGenerateContent", stream=True),
                json=self._payload(request),
                headers=self._headers(),
                timeout=self.timeout,
            ):
                try:
                    event = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                chunk_text, chunk_calls, chunk_finish = _extract(event)
                finish = chunk_finish or finish
                if event.get("usageMetadata"):
                    usage = _usage(event["usageMetadata"])
                for text in chunk_text:
                    if text:
                        text_parts.append(text)
                        yield CompletionChunk(type=ChunkType.TEXT, text=text)
                for call in chunk_calls:
                    tool_calls.append(call)
                    yield CompletionChunk(type=ChunkType.TOOL_CALL, tool_call=call)
        except HttpError as exc:
            raise self._translate(exc) from exc

        yield CompletionChunk(
            type=ChunkType.DONE,
            completion=Completion(
                text="".join(text_parts),
                tool_calls=tool_calls,
                finish_reason=_finish_reason(finish, bool(tool_calls)),
                model=self.model,
                provider=self.name,
                usage=usage,
                latency_s=watch.stop(),
            ),
        )

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            response = await self._http.post(
                f"{self.base_url}/models/text-embedding-004:embedContent",
                json={"content": {"parts": [{"text": text}]}},
                headers=self._headers(),
                timeout=self.timeout,
            )
            response.raise_for_status()
            vectors.append((response.json().get("embedding") or {}).get("values", []))
        return vectors

    def _translate(self, exc: HttpError) -> Exception:
        status = exc.status
        details = {"provider": self.name, "model": self.model, "body": (exc.body or "")[:400]}
        if status in (401, 403):
            return AuthenticationError(f"{self.name}: authentication failed", details=details)
        if status == 429:
            return RateLimitError(f"{self.name}: rate limited", details=details)
        if status is not None and status >= 500:
            return LLMError(f"{self.name}: server error ({status})", details=details, retryable=True)
        return LLMError(f"{self.name}: {exc.message}", details=details, retryable=exc.retryable)

    async def aclose(self) -> None:
        if self._owns_http:
            await self._http.aclose()


def _extract(data: dict[str, Any]) -> tuple[list[str], list[ToolCall], str | None]:
    texts: list[str] = []
    calls: list[ToolCall] = []
    finish: str | None = None
    for candidate in data.get("candidates") or []:
        finish = candidate.get("finishReason") or finish
        for part in (candidate.get("content") or {}).get("parts") or []:
            if "text" in part:
                texts.append(part["text"])
            elif "functionCall" in part:
                function = part["functionCall"]
                calls.append(
                    ToolCall(name=function.get("name", ""), arguments=function.get("args") or {})
                )
    return texts, calls, finish


def _as_response_object(content: str) -> dict[str, Any]:
    """Gemini requires functionResponse.response to be an object."""
    try:
        parsed = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return {"result": content}
    return parsed if isinstance(parsed, dict) else {"result": parsed}


def _finish_reason(raw: str | None, has_tools: bool) -> FinishReason:
    if has_tools:
        return FinishReason.TOOL_CALLS
    if raw == "MAX_TOKENS":
        return FinishReason.LENGTH
    if raw in ("SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT"):
        return FinishReason.CONTENT_FILTER
    return FinishReason.STOP


def _usage(raw: dict[str, Any] | None) -> TokenUsage:
    if not raw:
        return TokenUsage()
    return TokenUsage(
        prompt_tokens=int(raw.get("promptTokenCount") or 0),
        completion_tokens=int(raw.get("candidatesTokenCount") or 0),
        cached_tokens=int(raw.get("cachedContentTokenCount") or 0),
        calls=1,
    )


__all__ = ["GeminiProvider"]
