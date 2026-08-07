"""Short-term memory: the conversation window.

The buffer keeps recent turns verbatim and, once the token budget is exceeded,
compresses the oldest ones into a running summary rather than dropping them.
That preserves the thread of a long session ("the file we were editing", "the
name you gave me an hour ago") within a fixed context cost.

Summarisation is delegated to the LLM router under the ``summarizer`` role, so
it can be pointed at a cheap fast model.  With no router configured the buffer
degrades to plain truncation — never to an error.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from glaze.llm.base import ChatMessage, Role
from glaze.observability.logging import get_logger

if TYPE_CHECKING:  # pragma: no cover - typing only
    from glaze.llm.router import LLMRouter

_log = get_logger("memory.short_term")

SUMMARY_PROMPT = (
    "You are compressing an assistant conversation to save context. Write a "
    "compact third-person summary that preserves: the user's goals and "
    "constraints, decisions made, facts established, file paths, names and "
    "numbers, and anything still outstanding. Drop pleasantries. "
    "Under 200 words."
)


@dataclass
class ConversationBuffer:
    """Token-budgeted rolling window of the current conversation."""

    max_tokens: int = 6000
    max_messages: int = 60
    summarize_after_tokens: int = 4500
    #: Turns always kept verbatim, however tight the budget.
    keep_recent: int = 8
    messages: list[ChatMessage] = field(default_factory=list)
    summary: str = ""
    _summarised_count: int = 0

    # -- mutation ---------------------------------------------------------- #
    def add(self, message: ChatMessage) -> None:
        self.messages.append(message)

    def extend(self, messages: Sequence[ChatMessage]) -> None:
        self.messages.extend(messages)

    def add_user(self, content: str) -> None:
        self.add(ChatMessage.user(content))

    def add_assistant(self, content: str) -> None:
        self.add(ChatMessage.assistant(content))

    def clear(self) -> None:
        self.messages.clear()
        self.summary = ""
        self._summarised_count = 0

    # -- inspection -------------------------------------------------------- #
    @property
    def token_estimate(self) -> int:
        from glaze.core.utils.text import approx_token_count

        base = approx_token_count(self.summary) if self.summary else 0
        return base + sum(m.token_estimate for m in self.messages)

    @property
    def needs_compaction(self) -> bool:
        return (
            self.token_estimate > self.summarize_after_tokens
            or len(self.messages) > self.max_messages
        )

    def last_user_message(self) -> ChatMessage | None:
        return next((m for m in reversed(self.messages) if m.role is Role.USER), None)

    # -- rendering --------------------------------------------------------- #
    def render(self, *, system: str | None = None) -> list[ChatMessage]:
        """Build the message list for a model call.

        Order: system prompt → conversation summary (if any) → recent turns.
        """
        rendered: list[ChatMessage] = []
        if system:
            rendered.append(ChatMessage.system(system))
        if self.summary:
            rendered.append(
                ChatMessage.system(f"Summary of the earlier conversation:\n{self.summary}")
            )
        rendered.extend(self.messages)
        return rendered

    # -- compaction -------------------------------------------------------- #
    async def compact(self, llm: "LLMRouter | None" = None) -> bool:
        """Compress old turns.  Returns ``True`` when anything was compacted."""
        if not self.needs_compaction:
            return False

        keep = max(self.keep_recent, 2)
        older, recent = self.messages[:-keep], self.messages[-keep:]
        if not older:
            # Nothing old enough to summarise; hard-trim to respect the budget.
            self.messages = self.messages[-self.max_messages :]
            return False

        # Never orphan a tool result from the assistant turn that requested it —
        # providers reject that, and the model loses the link.
        while recent and recent[0].role is Role.TOOL:
            older.append(recent.pop(0))
            if not recent:
                break

        transcript = "\n".join(
            f"{m.role.value}: {m.content}"
            + (f" [tools: {', '.join(c.name for c in m.tool_calls)}]" if m.tool_calls else "")
            for m in older
            if m.content or m.tool_calls
        )

        if llm is not None and transcript.strip():
            try:
                completion = await llm.complete(
                    [
                        ChatMessage.system(SUMMARY_PROMPT),
                        ChatMessage.user(
                            (f"Previous summary:\n{self.summary}\n\n" if self.summary else "")
                            + f"New conversation to fold in:\n{transcript}"
                        ),
                    ],
                    role="summarizer",
                    temperature=0.2,
                    max_tokens=400,
                )
                self.summary = completion.text.strip() or self.summary
            except Exception as exc:  # noqa: BLE001 - summarisation is best-effort
                _log.warning("conversation summarisation failed", extra={"error": str(exc)})
                self.summary = _fallback_summary(self.summary, older)
        else:
            self.summary = _fallback_summary(self.summary, older)

        self._summarised_count += len(older)
        self.messages = recent
        _log.debug(
            "conversation compacted",
            extra={"summarised": len(older), "remaining": len(recent), "tokens": self.token_estimate},
        )
        return True

    def stats(self) -> dict[str, int | bool]:
        return {
            "messages": len(self.messages),
            "tokens": self.token_estimate,
            "summarised_messages": self._summarised_count,
            "has_summary": bool(self.summary),
        }


def _fallback_summary(existing: str, messages: Sequence[ChatMessage]) -> str:
    """Extractive fallback when no model is available for summarisation."""
    from glaze.core.utils.text import truncate

    points = [
        f"- {m.role.value}: {truncate(m.content.strip(), 160)}"
        for m in messages
        if m.content and m.content.strip() and m.role in (Role.USER, Role.ASSISTANT)
    ]
    body = "\n".join(points[-12:])
    combined = f"{existing}\n{body}" if existing else body
    return truncate(combined, 2000)


__all__ = ["ConversationBuffer", "SUMMARY_PROMPT"]
