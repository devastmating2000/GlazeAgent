"""Built-in LLM provider adapters.

Importing this package registers every bundled adapter with
:mod:`glaze.llm.registry`.  Third-party adapters register themselves through the
``glaze.llm_providers`` entry-point group and need no changes here.
"""

from __future__ import annotations

from glaze.llm.providers.anthropic import AnthropicProvider
from glaze.llm.providers.gemini import GeminiProvider
from glaze.llm.providers.ollama import OllamaProvider
from glaze.llm.providers.openai_compatible import (
    LMStudioProvider,
    LocalOpenAIProvider,
    OpenAICompatibleProvider,
    OpenAIProvider,
    OpenRouterProvider,
)
from glaze.llm.providers.scripted import ScriptedProvider

__all__ = [
    "AnthropicProvider",
    "GeminiProvider",
    "LMStudioProvider",
    "LocalOpenAIProvider",
    "OllamaProvider",
    "OpenAICompatibleProvider",
    "OpenAIProvider",
    "OpenRouterProvider",
    "ScriptedProvider",
]
