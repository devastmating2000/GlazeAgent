"""Provider-agnostic language model layer.

Importing this package registers all built-in providers, so
``glaze.llm.registry.available_providers()`` is accurate immediately.
"""

from __future__ import annotations

from glaze.llm import providers as _providers  # noqa: F401  (registration side effect)
from glaze.llm.base import (
    ChatMessage,
    ChunkType,
    Completion,
    CompletionChunk,
    CompletionRequest,
    FinishReason,
    FunctionSchema,
    ImagePart,
    LLMProvider,
    ProviderCapabilities,
    Role,
    ToolCall,
)
from glaze.llm.registry import (
    available_providers,
    create_provider,
    get_provider_class,
    register_provider,
)
from glaze.llm.router import LLMRouter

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
    "LLMRouter",
    "ProviderCapabilities",
    "Role",
    "ToolCall",
    "available_providers",
    "create_provider",
    "get_provider_class",
    "register_provider",
]
