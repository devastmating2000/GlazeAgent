"""OpenAI-compatible Chat Completions adapter.

This one class backs OpenAI itself plus every service that speaks the same
protocol — OpenRouter, LM Studio, vLLM, llama.cpp's server, Groq, Together,
DeepSeek, Ollama's ``/v1`` shim.  Subclasses only change defaults (base URL,
auth header, capability flags).
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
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
    ImagePart,
    LLMProvider,
    ProviderCapabilities,
    Role,
    ToolCall,
    finalize_tool_calls,
    merge_tool_call_deltas,
)
from glaze.llm.registry import register_provider
from glaze.observability.logging import get_logger
from glaze.observability.metrics import TokenUsage

_log = get_logger("llm.openai")


@register_provider("openai_compatible")
class OpenAICompatibleProvider(LLMProvider):
    """Chat Completions client with streaming and native tool calling."""

    default_base_url = "http://localhost:8000/v1"
    auth_scheme = "Bearer"
    requires_api_key = False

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
            vision=bool(supports_vision),
            json_mode=True,
            max_context=max_context or 128_000,
        )
        if self.requires_api_key and not api_key:
            _log.warning(
                "provider configured without an API key",
                extra={"provider": name, "type": self.type_name},
            )

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._caps

    # -- HTTP plumbing ----------------------------------------------------- #
    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", **self._extra_headers}
        if self.api_key:
            headers["Authorization"] = f"{self.auth_scheme} {self.api_key}"
        return headers

    def _endpoint(self, path: str = "/chat/completions") -> str:
        return f"{self.base_url}{path}"

    def _payload(self, request: CompletionRequest, *, stream: bool) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [self._encode_message(m) for m in request.messages],
            "stream": stream,
        }
        temperature = request.temperature if request.temperature is not None else self.temperature
        if temperature is not None:
            body["temperature"] = temperature
        max_tokens = request.max_tokens or self.max_tokens
        if max_tokens:
            body["max_tokens"] = max_tokens
        top_p = request.top_p if request.top_p is not None else self.top_p
        if top_p is not None:
            body["top_p"] = top_p
        if request.stop:
            body["stop"] = request.stop
        if request.tools and self._caps.tools:
            body["tools"] = [t.to_openai() for t in request.tools]
            if request.tool_choice:
                body["tool_choice"] = (
                    request.tool_choice
                    if request.tool_choice in ("auto", "none", "required")
                    else {"type": "function", "function": {"name": request.tool_choice}}
                )
        if request.json_mode and self._caps.json_mode:
            body["response_format"] = {"type": "json_object"}
        if stream:
            # Ask for usage on the final chunk; harmless on servers that ignore it.
            body["stream_options"] = {"include_usage": True}
        body.update(self.extra)
        body.update(request.extra)
        return body

    def _encode_message(self, message: ChatMessage) -> dict[str, Any]:
        if message.role is Role.TOOL:
            return {
                "role": "tool",
                "content": message.content,
                "tool_call_id": message.tool_call_id or "",
            }

        payload: dict[str, Any] = {"role": message.role.value}
        if message.images:
            parts: list[dict[str, Any]] = []
            if message.content:
                parts.append({"type": "text", "text": message.content})
            for image in message.images:
                parts.append({"type": "image_url", "image_url": {"url": _image_url(image)}})
            payload["content"] = parts
        else:
            payload["content"] = message.content
        if message.name:
            payload["name"] = message.name
        if message.tool_calls:
            import json

            payload["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(call.arguments, default=str),
                    },
                }
                for call in message.tool_calls
            ]
            payload.setdefault("content", message.content or None)
        return payload

    # -- completion -------------------------------------------------------- #
    async def complete(self, request: CompletionRequest) -> Completion:
        watch = Stopwatch()
        try:
            response = await self._http.post(
                self._endpoint(),
                json=self._payload(request, stream=False),
                headers=self._headers(),
                timeout=self.timeout,
            )
        except HttpError as exc:
            raise self._translate(exc) from exc
        if not response.ok:
            raise self._translate(
                HttpError(
                    f"HTTP {response.status}",
                    status=response.status,
                    body=response.text,
                    url=response.url,
                )
            )
        return self._parse_completion(response.json(), watch.stop())

    def _parse_completion(self, data: dict[str, Any], latency: float) -> Completion:
        choices = data.get("choices") or []
        if not choices:
            raise LLMError("provider returned no choices", details={"response": str(data)[:500]})
        choice = choices[0]
        message = choice.get("message") or {}
        tool_calls = [
            ToolCall.from_json_arguments(
                (call.get("function") or {}).get("name", ""),
                (call.get("function") or {}).get("arguments", "{}"),
                call.get("id"),
            )
            for call in (message.get("tool_calls") or [])
            if (call.get("function") or {}).get("name")
        ]
        content = message.get("content") or ""
        if isinstance(content, list):  # some servers return content parts
            content = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        return Completion(
            text=content,
            tool_calls=tool_calls,
            finish_reason=_finish_reason(choice.get("finish_reason"), bool(tool_calls)),
            model=data.get("model") or self.model,
            provider=self.name,
            usage=_usage(data.get("usage")),
            raw=data,
            latency_s=latency,
        )

    # -- streaming --------------------------------------------------------- #
    async def stream(self, request: CompletionRequest) -> AsyncIterator[CompletionChunk]:
        import json

        watch = Stopwatch()
        text_parts: list[str] = []
        tool_accumulator: dict[int, dict[str, Any]] = {}
        finish: str | None = None
        usage = TokenUsage()
        model = self.model

        try:
            async for payload in self._http.stream_sse(
                self._endpoint(),
                json=self._payload(request, stream=True),
                headers=self._headers(),
                timeout=self.timeout,
            ):
                try:
                    event = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                model = event.get("model") or model
                if event.get("usage"):
                    usage = _usage(event["usage"])
                for choice in event.get("choices") or []:
                    delta = choice.get("delta") or {}
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]
                    content = delta.get("content")
                    if content:
                        text_parts.append(content)
                        yield CompletionChunk(type=ChunkType.TEXT, text=content)
                    for call in delta.get("tool_calls") or []:
                        function = call.get("function") or {}
                        merge_tool_call_deltas(
                            tool_accumulator,
                            call.get("index", 0),
                            id=call.get("id"),
                            name=function.get("name"),
                            arguments=function.get("arguments"),
                        )
        except HttpError as exc:
            raise self._translate(exc) from exc

        tool_calls = finalize_tool_calls(tool_accumulator)
        for call in tool_calls:
            yield CompletionChunk(type=ChunkType.TOOL_CALL, tool_call=call)

        completion = Completion(
            text="".join(text_parts),
            tool_calls=tool_calls,
            finish_reason=_finish_reason(finish, bool(tool_calls)),
            model=model,
            provider=self.name,
            usage=usage,
            latency_s=watch.stop(),
        )
        yield CompletionChunk(type=ChunkType.DONE, completion=completion)

    # -- embeddings -------------------------------------------------------- #
    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        response = await self._http.post(
            self._endpoint("/embeddings"),
            json={"model": self.options.get("embedding_model", self.model), "input": list(texts)},
            headers=self._headers(),
            timeout=self.timeout,
        )
        if not response.ok:
            raise self._translate(
                HttpError(f"HTTP {response.status}", status=response.status, body=response.text)
            )
        data = response.json()
        return [item["embedding"] for item in data.get("data", [])]

    # -- errors ------------------------------------------------------------ #
    def _translate(self, exc: HttpError) -> Exception:
        """Map transport failures onto Glaze's typed errors.

        The router relies on these types to decide between retry, failover and
        immediate abort, so a 401 fails fast while a 429 backs off.
        """
        status = exc.status
        body = (exc.body or "")[:400]
        details = {"provider": self.name, "model": self.model, "body": body}
        if status in (401, 403):
            return AuthenticationError(
                f"{self.name}: authentication failed — check the API key", details=details
            )
        if status == 429:
            return RateLimitError(f"{self.name}: rate limited", details=details)
        if status == 400 and any(
            token in body.lower() for token in ("context length", "too many tokens", "maximum context")
        ):
            return ContextWindowExceeded(f"{self.name}: context window exceeded", details=details)
        if status is not None and status >= 500:
            return LLMError(f"{self.name}: server error ({status})", details=details, retryable=True)
        return LLMError(f"{self.name}: {exc.message}", details=details, retryable=exc.retryable)

    async def aclose(self) -> None:
        if self._owns_http:
            await self._http.aclose()


@register_provider("openai")
class OpenAIProvider(OpenAICompatibleProvider):
    """api.openai.com."""

    default_base_url = "https://api.openai.com/v1"
    requires_api_key = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if kwargs.get("supports_vision") is None:
            # gpt-4o / gpt-4.1 / o-series all accept images.
            self._caps.vision = not self.model.startswith(("gpt-3.5", "text-"))
        self._caps.embeddings = True


@register_provider("openrouter")
class OpenRouterProvider(OpenAICompatibleProvider):
    """openrouter.ai — one key, hundreds of models."""

    default_base_url = "https://openrouter.ai/api/v1"
    requires_api_key = True

    def _headers(self) -> dict[str, str]:
        headers = super()._headers()
        # OpenRouter uses these for attribution and rankings.
        headers.setdefault("HTTP-Referer", "https://github.com/devastmating2000/GlazeAgent")
        headers.setdefault("X-Title", "Glaze Agent")
        return headers


@register_provider("lmstudio")
class LMStudioProvider(OpenAICompatibleProvider):
    """LM Studio's local server (default port 1234)."""

    default_base_url = "http://localhost:1234/v1"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._caps.embeddings = True


@register_provider("local")
@register_provider("vllm")
class LocalOpenAIProvider(OpenAICompatibleProvider):
    """Any self-hosted OpenAI-compatible server (vLLM, llama.cpp, TGI…)."""

    default_base_url = "http://localhost:8000/v1"


def _image_url(image: ImagePart) -> str:
    if image.url:
        return image.url
    return f"data:{image.media_type};base64,{image.to_base64()}"


def _finish_reason(raw: str | None, has_tools: bool) -> FinishReason:
    if has_tools or raw == "tool_calls":
        return FinishReason.TOOL_CALLS
    if raw == "length":
        return FinishReason.LENGTH
    if raw == "content_filter":
        return FinishReason.CONTENT_FILTER
    return FinishReason.STOP


def _usage(raw: dict[str, Any] | None) -> TokenUsage:
    if not raw:
        return TokenUsage()
    details = raw.get("prompt_tokens_details") or {}
    return TokenUsage(
        prompt_tokens=int(raw.get("prompt_tokens") or 0),
        completion_tokens=int(raw.get("completion_tokens") or 0),
        cached_tokens=int(details.get("cached_tokens") or 0),
        calls=1,
    )


__all__ = [
    "LMStudioProvider",
    "LocalOpenAIProvider",
    "OpenAICompatibleProvider",
    "OpenAIProvider",
    "OpenRouterProvider",
]
