"""Provider-agnostic LLM abstractions.

Nothing above this module knows whether it is talking to OpenAI, Anthropic,
Gemini, Ollama or a local llama.cpp server.  The agent speaks in
:class:`ChatMessage` / :class:`ToolCall` / :class:`Completion`; each provider
adapter translates that vocabulary to and from its own wire format.

Tool calling is normalised too: providers that support native function calling
use it, and those that do not are driven through a JSON protocol by
:class:`~glaze.llm.router.LLMRouter`, so the agent loop never branches on
provider capabilities.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from glaze.core.types import JSONObject, new_id
from glaze.core.utils.text import approx_token_count
from glaze.observability.metrics import TokenUsage


class Role(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


@dataclass(slots=True)
class ToolCall:
    """A model's request to invoke a tool."""

    name: str
    arguments: JSONObject = field(default_factory=dict)
    id: str = field(default_factory=lambda: new_id("call"))

    @classmethod
    def from_json_arguments(cls, name: str, raw: str | dict[str, Any], call_id: str | None = None) -> ToolCall:
        """Build from a provider payload whose arguments may be a JSON string."""
        if isinstance(raw, str):
            try:
                arguments = json.loads(raw) if raw.strip() else {}
            except json.JSONDecodeError:
                # Some models emit almost-JSON. Keep the raw text so the tool
                # executor can report a precise validation error instead of a
                # generic parse failure.
                arguments = {"__raw__": raw}
        else:
            arguments = dict(raw or {})
        return cls(name=name, arguments=arguments, id=call_id or new_id("call"))

    def to_dict(self) -> JSONObject:
        return {"id": self.id, "name": self.name, "arguments": self.arguments}


@dataclass(slots=True)
class ImagePart:
    """An image attached to a message (screenshots, webcam frames)."""

    data: bytes | None = None
    url: str | None = None
    media_type: str = "image/png"

    def to_base64(self) -> str:
        import base64

        if self.data is None:
            raise ValueError("image part has no inline data")
        return base64.b64encode(self.data).decode("ascii")


@dataclass(slots=True)
class ChatMessage:
    """One turn in a conversation."""

    role: Role
    content: str = ""
    name: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    images: list[ImagePart] = field(default_factory=list)
    metadata: JSONObject = field(default_factory=dict)

    @classmethod
    def system(cls, content: str) -> ChatMessage:
        return cls(role=Role.SYSTEM, content=content)

    @classmethod
    def user(cls, content: str, *, images: Sequence[ImagePart] = ()) -> ChatMessage:
        return cls(role=Role.USER, content=content, images=list(images))

    @classmethod
    def assistant(
        cls, content: str = "", *, tool_calls: Sequence[ToolCall] = ()
    ) -> ChatMessage:
        return cls(role=Role.ASSISTANT, content=content, tool_calls=list(tool_calls))

    @classmethod
    def tool(cls, content: str, *, tool_call_id: str, name: str | None = None) -> ChatMessage:
        return cls(role=Role.TOOL, content=content, tool_call_id=tool_call_id, name=name)

    @property
    def token_estimate(self) -> int:
        total = approx_token_count(self.content)
        for call in self.tool_calls:
            total += approx_token_count(json.dumps(call.arguments, default=str)) + 8
        total += 800 * len(self.images)  # a rough per-image cost
        return total + 4

    def to_dict(self) -> JSONObject:
        payload: JSONObject = {"role": self.role.value, "content": self.content}
        if self.name:
            payload["name"] = self.name
        if self.tool_calls:
            payload["tool_calls"] = [c.to_dict() for c in self.tool_calls]
        if self.tool_call_id:
            payload["tool_call_id"] = self.tool_call_id
        if self.images:
            payload["images"] = len(self.images)
        return payload


@dataclass(slots=True)
class FunctionSchema:
    """A tool advertised to the model, in JSON-Schema form.

    Deliberately *not* the same object as :class:`~glaze.tools.base.Tool`: the
    LLM layer must not depend on the tool layer.  ``ToolRegistry.schemas()``
    produces these.
    """

    name: str
    description: str
    parameters: JSONObject = field(default_factory=lambda: {"type": "object", "properties": {}})

    def to_openai(self) -> JSONObject:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def to_anthropic(self) -> JSONObject:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.parameters,
        }

    def to_gemini(self) -> JSONObject:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": _strip_unsupported_schema(self.parameters),
        }


class FinishReason(str, Enum):
    STOP = "stop"
    TOOL_CALLS = "tool_calls"
    LENGTH = "length"
    CONTENT_FILTER = "content_filter"
    ERROR = "error"


@dataclass(slots=True)
class Completion:
    """A finished model response."""

    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: FinishReason = FinishReason.STOP
    model: str = ""
    provider: str = ""
    usage: TokenUsage = field(default_factory=TokenUsage)
    raw: JSONObject = field(default_factory=dict)
    latency_s: float = 0.0

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)

    def to_message(self) -> ChatMessage:
        return ChatMessage.assistant(self.text, tool_calls=self.tool_calls)

    def to_dict(self) -> JSONObject:
        return {
            "text": self.text,
            "tool_calls": [c.to_dict() for c in self.tool_calls],
            "finish_reason": self.finish_reason.value,
            "model": self.model,
            "provider": self.provider,
            "usage": self.usage.to_dict(),
            "latency_s": round(self.latency_s, 3),
        }


class ChunkType(str, Enum):
    TEXT = "text"
    TOOL_CALL = "tool_call"
    USAGE = "usage"
    DONE = "done"


@dataclass(slots=True)
class CompletionChunk:
    """One streamed increment.

    Providers emit ``TEXT`` deltas as they arrive, then a single ``DONE`` chunk
    carrying the assembled :class:`Completion` — so consumers can render tokens
    live and still get exact tool calls and usage at the end.
    """

    type: ChunkType = ChunkType.TEXT
    text: str = ""
    tool_call: ToolCall | None = None
    completion: Completion | None = None


@dataclass(slots=True)
class ProviderCapabilities:
    """What a backend can actually do; used for routing and graceful degradation."""

    tools: bool = True
    streaming: bool = True
    vision: bool = False
    json_mode: bool = True
    parallel_tool_calls: bool = True
    max_context: int = 128_000
    embeddings: bool = False


@dataclass(slots=True)
class CompletionRequest:
    """Everything a provider needs for one call."""

    messages: list[ChatMessage]
    tools: list[FunctionSchema] = field(default_factory=list)
    temperature: float | None = None
    max_tokens: int | None = None
    top_p: float | None = None
    stop: list[str] = field(default_factory=list)
    json_mode: bool = False
    tool_choice: str | None = None
    extra: JSONObject = field(default_factory=dict)

    def estimated_tokens(self) -> int:
        return sum(m.token_estimate for m in self.messages)


class LLMProvider(ABC):
    """Base class every backend adapter implements."""

    #: Registry key, e.g. ``"openai"``.
    type_name: str = "base"

    #: Endpoint used when configuration does not name one.  Declared here rather
    #: than per-adapter because a front-end configuring a provider needs to show
    #: what it will talk to *before* the adapter is ever constructed.
    default_base_url: str = ""

    #: Whether a credential is mandatory.  Local backends say False, which is
    #: what lets an interface hide the key field for Ollama and demand it for
    #: OpenAI without hard-coding a list of names.
    requires_api_key: bool = False

    def __init__(self, name: str, model: str, **options: Any) -> None:
        self.name = name
        self.model = model
        self.options = options

    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities()

    @abstractmethod
    async def complete(self, request: CompletionRequest) -> Completion:
        """Return a full completion."""

    async def stream(self, request: CompletionRequest) -> AsyncIterator[CompletionChunk]:
        """Stream a completion.

        The default implementation degrades gracefully: providers that cannot
        stream get a single text chunk plus the ``DONE`` chunk, so callers never
        need to check :attr:`ProviderCapabilities.streaming`.
        """
        completion = await self.complete(request)
        if completion.text:
            yield CompletionChunk(type=ChunkType.TEXT, text=completion.text)
        for call in completion.tool_calls:
            yield CompletionChunk(type=ChunkType.TOOL_CALL, tool_call=call)
        yield CompletionChunk(type=ChunkType.DONE, completion=completion)

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed ``texts``; only meaningful when ``capabilities.embeddings``."""
        raise NotImplementedError(f"{self.type_name} does not provide embeddings")

    async def aclose(self) -> None:
        """Release sockets/handles.  Safe to call more than once."""
        return None

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<{type(self).__name__} name={self.name!r} model={self.model!r}>"


# --------------------------------------------------------------------------- #
# Helpers shared by adapters
# --------------------------------------------------------------------------- #
def merge_tool_call_deltas(
    accumulator: dict[int, dict[str, Any]], index: int, *, id: str | None = None,
    name: str | None = None, arguments: str | None = None,
) -> None:
    """Accumulate OpenAI-style streamed tool-call fragments in place.

    Streamed function calls arrive as partial JSON split across chunks, keyed by
    index; this stitches them back together.
    """
    slot = accumulator.setdefault(index, {"id": None, "name": "", "arguments": ""})
    if id:
        slot["id"] = id
    if name:
        slot["name"] += name
    if arguments:
        slot["arguments"] += arguments


def finalize_tool_calls(accumulator: dict[int, dict[str, Any]]) -> list[ToolCall]:
    calls: list[ToolCall] = []
    for _index, slot in sorted(accumulator.items()):
        if not slot.get("name"):
            continue
        calls.append(
            ToolCall.from_json_arguments(slot["name"], slot.get("arguments") or "{}", slot.get("id"))
        )
    return calls


def _strip_unsupported_schema(schema: JSONObject) -> JSONObject:
    """Remove JSON-Schema keywords Gemini's function declarations reject."""
    unsupported = {
        "additionalProperties", "$schema", "$defs", "definitions", "title",
        "default", "examples", "const", "allOf", "anyOf", "oneOf", "not",
        "exclusiveMinimum", "exclusiveMaximum",
    }

    def _clean(node: Any) -> Any:
        if isinstance(node, dict):
            return {k: _clean(v) for k, v in node.items() if k not in unsupported}
        if isinstance(node, list):
            return [_clean(v) for v in node]
        return node

    cleaned = _clean(schema)
    return cleaned if isinstance(cleaned, dict) else {"type": "object", "properties": {}}


__all__ = [
    "ChatMessage",
    "ChunkType",
    "Completion",
    "CompletionChunk",
    "CompletionRequest",
    "FinishReason",
    "FunctionSchema",
    "ImagePart",
    "LLMProvider",
    "ProviderCapabilities",
    "Role",
    "ToolCall",
    "finalize_tool_calls",
    "merge_tool_call_deltas",
]
