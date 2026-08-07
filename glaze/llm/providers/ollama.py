"""Ollama adapter — the default backend, so Glaze works offline out of the box.

Uses Ollama's native ``/api/chat`` (rather than its OpenAI shim) because that is
where tool calling, streaming NDJSON and the local embeddings endpoint live.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from typing import Any

from glaze.core.errors import LLMError, ProviderError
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

#: Model families known to support Ollama's tool-calling API.
_TOOL_CAPABLE = ("llama3.1", "llama3.2", "llama3.3", "qwen2.5", "qwen3", "mistral", "firefunction", "command-r", "hermes3", "granite")
#: Model families that accept images.
_VISION_CAPABLE = ("llava", "bakllava", "moondream", "llama3.2-vision", "minicpm-v", "gemma3")


@register_provider("ollama")
class OllamaProvider(LLMProvider):
    default_base_url = "http://localhost:11434"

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
        timeout: float = 300.0,
        headers: dict[str, str] | None = None,
        extra: dict[str, Any] | None = None,
        supports_tools: bool | None = None,
        supports_vision: bool | None = None,
        max_context: int | None = None,
        http_client: Any = None,
        **_ignored: Any,
    ) -> None:
        super().__init__(name=name, model=model)
        self.base_url = (base_url or self.default_base_url).rstrip("/")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = top_p
        # Local models on CPU are slow; a short default timeout is the #1 cause
        # of "Ollama doesn't work" reports.
        self.timeout = max(timeout, 300.0)
        self.extra = extra or {}
        self._headers_extra = headers or {}
        self._api_key = api_key
        self._http = http_client or HttpClient(timeout=self.timeout)
        self._owns_http = http_client is None
        model_lower = model.lower()
        self._caps = ProviderCapabilities(
            tools=(
                supports_tools
                if supports_tools is not None
                else any(family in model_lower for family in _TOOL_CAPABLE)
            ),
            streaming=True,
            vision=(
                supports_vision
                if supports_vision is not None
                else any(family in model_lower for family in _VISION_CAPABLE)
            ),
            json_mode=True,
            max_context=max_context or 32_768,
            embeddings=True,
        )

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._caps

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", **self._headers_extra}
        if self._api_key:  # some hosted Ollama proxies require auth
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _payload(self, request: CompletionRequest, *, stream: bool) -> dict[str, Any]:
        options: dict[str, Any] = dict(self.extra.get("options", {}))
        temperature = request.temperature if request.temperature is not None else self.temperature
        if temperature is not None:
            options["temperature"] = temperature
        if request.max_tokens or self.max_tokens:
            options["num_predict"] = request.max_tokens or self.max_tokens
        top_p = request.top_p if request.top_p is not None else self.top_p
        if top_p is not None:
            options["top_p"] = top_p
        if request.stop:
            options["stop"] = request.stop

        body: dict[str, Any] = {
            "model": self.model,
            "messages": [self._encode(m) for m in request.messages],
            "stream": stream,
        }
        if options:
            body["options"] = options
        if request.json_mode:
            body["format"] = "json"
        if request.tools and self._caps.tools:
            body["tools"] = [t.to_openai() for t in request.tools]
        for key, value in self.extra.items():
            if key != "options":
                body[key] = value
        body.update(request.extra)
        return body

    def _encode(self, message: ChatMessage) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "role": "tool" if message.role is Role.TOOL else message.role.value,
            "content": message.content or "",
        }
        if message.images:
            payload["images"] = [img.to_base64() for img in message.images if img.data]
        if message.tool_calls:
            payload["tool_calls"] = [
                {"function": {"name": call.name, "arguments": call.arguments}}
                for call in message.tool_calls
            ]
        return payload

    # -- completion -------------------------------------------------------- #
    async def complete(self, request: CompletionRequest) -> Completion:
        watch = Stopwatch()
        try:
            response = await self._http.post(
                f"{self.base_url}/api/chat",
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
        message = data.get("message") or {}
        tool_calls = [
            ToolCall.from_json_arguments(
                (call.get("function") or {}).get("name", ""),
                (call.get("function") or {}).get("arguments", {}),
            )
            for call in (message.get("tool_calls") or [])
            if (call.get("function") or {}).get("name")
        ]
        return Completion(
            text=message.get("content") or "",
            tool_calls=tool_calls,
            finish_reason=(
                FinishReason.TOOL_CALLS
                if tool_calls
                else (FinishReason.LENGTH if data.get("done_reason") == "length" else FinishReason.STOP)
            ),
            model=data.get("model") or self.model,
            provider=self.name,
            usage=_usage(data),
            raw=data,
            latency_s=latency,
        )

    async def stream(self, request: CompletionRequest) -> AsyncIterator[CompletionChunk]:
        """Ollama streams newline-delimited JSON objects, not SSE."""
        watch = Stopwatch()
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        usage = TokenUsage()
        done_reason: str | None = None
        model = self.model

        try:
            async for line in self._http.stream_lines(
                "POST",
                f"{self.base_url}/api/chat",
                json=self._payload(request, stream=True),
                headers=self._headers(),
                timeout=self.timeout,
            ):
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get("error"):
                    raise LLMError(f"{self.name}: {event['error']}")
                model = event.get("model") or model
                message = event.get("message") or {}
                content = message.get("content") or ""
                if content:
                    text_parts.append(content)
                    yield CompletionChunk(type=ChunkType.TEXT, text=content)
                for call in message.get("tool_calls") or []:
                    function = call.get("function") or {}
                    if function.get("name"):
                        parsed = ToolCall.from_json_arguments(
                            function["name"], function.get("arguments", {})
                        )
                        tool_calls.append(parsed)
                        yield CompletionChunk(type=ChunkType.TOOL_CALL, tool_call=parsed)
                if event.get("done"):
                    usage = _usage(event)
                    done_reason = event.get("done_reason")
        except HttpError as exc:
            raise self._translate(exc) from exc

        yield CompletionChunk(
            type=ChunkType.DONE,
            completion=Completion(
                text="".join(text_parts),
                tool_calls=tool_calls,
                finish_reason=(
                    FinishReason.TOOL_CALLS
                    if tool_calls
                    else (FinishReason.LENGTH if done_reason == "length" else FinishReason.STOP)
                ),
                model=model,
                provider=self.name,
                usage=usage,
                latency_s=watch.stop(),
            ),
        )

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        response = await self._http.post(
            f"{self.base_url}/api/embed",
            json={"model": self.options.get("embedding_model", self.model), "input": list(texts)},
            headers=self._headers(),
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json().get("embeddings", [])

    async def list_models(self) -> list[str]:
        """Locally pulled models — used by ``glaze doctor`` to explain 404s."""
        try:
            response = await self._http.get(f"{self.base_url}/api/tags", timeout=10)
            return [m["name"] for m in response.json().get("models", [])]
        except Exception:  # noqa: BLE001
            return []

    def _translate(self, exc: HttpError) -> Exception:
        details = {"provider": self.name, "model": self.model, "body": (exc.body or "")[:400]}
        if exc.status is None:
            return ProviderError(
                f"{self.name}: cannot reach Ollama at {self.base_url}. "
                "Is it running? (`ollama serve`)",
                details=details,
                retryable=True,
            )
        if exc.status == 404:
            return LLMError(
                f"{self.name}: model {self.model!r} is not pulled. Run: ollama pull {self.model}",
                details=details,
            )
        if exc.status >= 500:
            return LLMError(f"{self.name}: server error", details=details, retryable=True)
        return LLMError(f"{self.name}: {exc.message}", details=details, retryable=exc.retryable)

    async def aclose(self) -> None:
        if self._owns_http:
            await self._http.aclose()


def _usage(data: dict[str, Any]) -> TokenUsage:
    return TokenUsage(
        prompt_tokens=int(data.get("prompt_eval_count") or 0),
        completion_tokens=int(data.get("eval_count") or 0),
        calls=1,
    )


__all__ = ["OllamaProvider"]
