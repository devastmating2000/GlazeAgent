"""Deterministic, offline provider used for tests, demos and ``glaze doctor``.

It has two modes:

* **scripted** — you queue exact responses; the agent loop, planner and CLI can
  then be tested end-to-end with zero network and zero flakiness;
* **heuristic** (when the queue is empty) — a tiny rule-based "model" that reads
  the available tool schemas and picks a plausible one by keyword overlap, then
  summarises the tool result.

The heuristic mode is not intelligent and does not pretend to be.  Its job is to
make a fresh checkout do something useful before any API key exists: ``glaze
chat`` with ``llm.default: scripted`` really runs the ReAct loop, really calls
tools and really returns their output.
"""

from __future__ import annotations

import json
import re
from collections import deque
from collections.abc import AsyncIterator, Sequence
from typing import Any

from glaze.core.utils.text import approx_token_count
from glaze.llm.base import (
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

ScriptEntry = "Completion | str | ToolCall | Callable[[CompletionRequest], Completion]"

_STOPWORDS = frozenset(
    ["a", "an", "the", "my", "me", "i", "you", "your", "of", "for", "to", "in", "on", "at", "is", "are", "was", "were", "do", "does", "did", "can", "could", "would", "should", "please", "just", "now", "what", "whats", "what's", "how", "hows", "tell", "show", "get", "give", "find", "and", "or", "with", "from", "about", "into", "it", "its", "this", "that", "there", "here"]
)


@register_provider("scripted")
@register_provider("mock")
class ScriptedProvider(LLMProvider):
    """Offline provider with queued or heuristic responses."""

    def __init__(
        self,
        name: str = "scripted",
        model: str = "scripted-v1",
        *,
        script: Sequence[Any] | None = None,
        heuristics: bool = True,
        **_ignored: Any,
    ) -> None:
        super().__init__(name=name, model=model)
        self._script: deque[Any] = deque(script or [])
        self.heuristics = heuristics
        #: Every request the provider saw — assertions read this in tests.
        self.requests: list[CompletionRequest] = []

    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            tools=True, streaming=True, vision=False, json_mode=True, max_context=32_000
        )

    # -- scripting API ----------------------------------------------------- #
    def push(self, *entries: Any) -> ScriptedProvider:
        """Queue responses. Accepts text, :class:`ToolCall`, :class:`Completion` or a callable."""
        self._script.extend(entries)
        return self

    def push_tool_call(self, name: str, **arguments: Any) -> ScriptedProvider:
        return self.push(ToolCall(name=name, arguments=arguments))

    @property
    def pending(self) -> int:
        return len(self._script)

    def reset(self) -> None:
        self._script.clear()
        self.requests.clear()

    # -- provider API ------------------------------------------------------ #
    async def complete(self, request: CompletionRequest) -> Completion:
        self.requests.append(request)
        if self._script:
            return self._materialise(self._script.popleft(), request)
        if self.heuristics:
            return self._heuristic(request)
        return self._finish("")

    async def stream(self, request: CompletionRequest) -> AsyncIterator[CompletionChunk]:
        completion = await self.complete(request)
        # Emit word-by-word so streaming consumers are exercised realistically.
        if completion.text:
            for token in re.findall(r"\S+\s*", completion.text):
                yield CompletionChunk(type=ChunkType.TEXT, text=token)
        for call in completion.tool_calls:
            yield CompletionChunk(type=ChunkType.TOOL_CALL, tool_call=call)
        yield CompletionChunk(type=ChunkType.DONE, completion=completion)

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        from glaze.memory.embeddings import HashingEmbedder

        return await HashingEmbedder(dimensions=384).embed(list(texts))

    # -- internals --------------------------------------------------------- #
    def _materialise(self, entry: Any, request: CompletionRequest) -> Completion:
        if callable(entry) and not isinstance(entry, (Completion, ToolCall)):
            entry = entry(request)
        if isinstance(entry, Completion):
            entry.provider = entry.provider or self.name
            entry.model = entry.model or self.model
            return entry
        if isinstance(entry, ToolCall):
            return self._finish("", tool_calls=[entry])
        if isinstance(entry, (list, tuple)) and all(isinstance(e, ToolCall) for e in entry):
            return self._finish("", tool_calls=list(entry))
        return self._finish(str(entry), request=request)

    def _finish(
        self,
        text: str,
        *,
        tool_calls: list[ToolCall] | None = None,
        request: CompletionRequest | None = None,
    ) -> Completion:
        return Completion(
            text=text,
            tool_calls=tool_calls or [],
            finish_reason=FinishReason.TOOL_CALLS if tool_calls else FinishReason.STOP,
            model=self.model,
            provider=self.name,
            usage=TokenUsage(
                prompt_tokens=request.estimated_tokens() if request else 0,
                completion_tokens=approx_token_count(text),
                calls=1,
            ),
        )

    # -- heuristic "reasoning" --------------------------------------------- #
    def _heuristic(self, request: CompletionRequest) -> Completion:
        """Pick a tool by keyword overlap, or summarise the last tool result.

        Only the *current* turn is considered — everything from the last user
        message onward. Scanning the whole history would make the provider
        answer a new question with the previous turn's observation.
        """
        messages = request.messages
        last_user_index = max(
            (i for i, m in enumerate(messages) if m.role is Role.USER), default=-1
        )
        last_user = messages[last_user_index] if last_user_index >= 0 else None

        # A planner/reflection prompt asked for JSON — answer in the right shape.
        if request.json_mode:
            return self._finish(
                json.dumps(self._json_answer(request, last_user.content if last_user else "")),
                request=request,
            )

        # No tools offered means the agent is asking for the final answer, so
        # report the most recent observation from anywhere in the history.
        if not request.tools:
            observation = next((m for m in reversed(messages) if m.role is Role.TOOL), None)
            if observation is not None:
                return self._finish(
                    _summarise_observation(observation.content), request=request
                )
        else:
            # Mid-turn: only look at this turn, or a new question gets answered
            # with the previous turn's observation.
            turn = messages[last_user_index:] if last_user_index >= 0 else messages
            observation = next((m for m in reversed(turn) if m.role is Role.TOOL), None)
            if observation is not None:
                return self._finish(
                    _summarise_observation(observation.content), request=request
                )
            already_called = {
                call.name
                for message in turn
                if message.role is Role.ASSISTANT
                for call in message.tool_calls
            }
            if last_user is not None:
                match = _best_tool(last_user.content, request.tools, exclude=already_called)
                if match is not None:
                    tool, arguments = match
                    return self._finish("", tool_calls=[ToolCall(name=tool, arguments=arguments)])

        text = (last_user.content if last_user else "").strip()
        if not text:
            return self._finish("I'm here. What would you like me to do?", request=request)
        return self._finish(
            "I'm running on the offline scripted backend, so I can use tools but I can't "
            "reason about free-form questions. Configure a real provider in your config "
            f"(`llm.default`) to answer: {text[:200]}",
            request=request,
        )

    def _json_answer(self, request: CompletionRequest, goal: str) -> dict[str, Any]:
        """Minimal valid payloads for the planner and reflector prompts."""
        system = " ".join(m.content for m in request.messages if m.role is Role.SYSTEM).lower()
        if "reflect" in system or "reflection" in system:
            return {"assessment": "observation recorded", "next_action": "finish", "reason": "offline backend"}
        return {
            "goal": goal or "assist the user",
            "reasoning": "single-step plan produced by the offline scripted backend",
            "steps": [
                {
                    "id": "step-1",
                    "title": goal[:80] or "respond to the user",
                    "description": goal or "respond to the user",
                    "depends_on": [],
                }
            ],
        }


def _tokenise(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOPWORDS and len(w) > 2}


def _best_tool(
    text: str, tools: Sequence[Any], *, exclude: set[str] = frozenset()
) -> tuple[str, dict[str, Any]] | None:
    """Score tools by keyword overlap with the request; return the best fit.

    Two weightings do most of the work. Tool *names* count triple, because a
    name match ("weather", "screenshot") is nearly always the real intent. And
    only the **first sentence** of the description is considered: later
    sentences are usage caveats full of incidental words ("use this for
    anything time-sensitive") that otherwise steal matches from the tool that
    is actually about that word.
    """
    words = _tokenise(text)
    if not words:
        return None

    best: tuple[float, str, dict[str, Any]] | None = None
    for tool in tools:
        if tool.name in exclude:
            continue
        name_words = _tokenise(tool.name.replace(".", " ").replace("_", " "))
        headline = re.split(r"(?<=[.!?])\s", (tool.description or "").strip(), maxsplit=1)[0]
        description_words = _tokenise(headline)

        name_hits = words & name_words
        description_hits = (words & description_words) - name_hits
        # Partial credit for near-misses, which are common because users say
        # the domain rather than the module name: "files" → `filesystem`,
        # "time" → `datetime`. Substring rather than prefix, since the useful
        # word is often at the end of a compound name.
        prefix_hits = {
            word
            for word in words - name_hits
            if len(word) >= 4
            and any(word in n or n in word for n in name_words if len(n) >= 4)
        }
        if not name_hits and not description_hits and not prefix_hits:
            continue

        # Prefix hits rank below exact description hits: "time" partially
        # matching `list_timers` must not beat `now`, whose description says
        # "date and time" outright.
        score = 3.0 * len(name_hits) + len(description_hits) + 0.75 * len(prefix_hits)
        arguments = _fill_required(tool, text)
        if arguments is None:
            continue  # cannot satisfy required arguments from the prompt alone
        # Fewer required arguments means less guessing; break ties that way.
        required = len((getattr(tool, "parameters", {}) or {}).get("required") or [])
        score -= 0.1 * required
        if best is None or score > best[0]:
            best = (score, tool.name, arguments)
    return (best[1], best[2]) if best else None


#: Required string parameters that can sensibly receive the user's utterance
#: verbatim. Deliberately excludes things like ``command`` and ``path``, where
#: passing raw prose would be wrong (and, for ``command``, dangerous).
_PASSTHROUGH_FIELDS = frozenset(
    {"query", "question", "text", "prompt", "message", "content", "input", "goal", "description"}
)


def _fill_required(tool: Any, text: str) -> dict[str, Any] | None:
    """Populate required parameters, or bail out when we cannot."""
    schema = getattr(tool, "parameters", {}) or {}
    required = schema.get("required") or []
    properties = schema.get("properties") or {}
    arguments: dict[str, Any] = {}
    for field in required:
        spec = properties.get(field, {})
        if "default" in spec:
            arguments[field] = spec["default"]
        elif field in _PASSTHROUGH_FIELDS:
            arguments[field] = text
        elif spec.get("enum"):
            arguments[field] = spec["enum"][0]
        elif spec.get("type") == "boolean":
            arguments[field] = False
        elif spec.get("type") in ("integer", "number"):
            arguments[field] = 1
        else:
            return None
    return arguments


def _summarise_observation(content: str) -> str:
    """Turn a tool result into a short natural-language answer."""
    text = (content or "").strip()
    if not text:
        return "The tool ran but returned nothing."
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return text if len(text) <= 600 else text[:600] + "…"
    if isinstance(data, dict):
        for key in ("summary", "message", "text", "result", "answer", "output"):
            if isinstance(data.get(key), str) and data[key].strip():
                return data[key].strip()
        pairs = ", ".join(f"{k}: {v}" for k, v in list(data.items())[:8] if not isinstance(v, (dict, list)))
        if pairs:
            return pairs
    if isinstance(data, list):
        return "\n".join(f"• {item}" for item in data[:10]) or "(empty result)"
    return str(data)[:600]


__all__ = ["ScriptedProvider"]
