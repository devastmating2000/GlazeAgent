"""Human-in-the-loop approval brokers.

When :class:`~glaze.safety.policy.SafetyPolicy` returns *confirm*, the tool
executor asks an :class:`ApprovalBroker`.  Which broker is installed depends on
the front-end: the CLI uses :class:`ConsoleApprovalBroker`, the voice pipeline a
:class:`CallbackApprovalBroker` that speaks the question and listens for a
yes/no, tests use :class:`AutoApproveBroker`.

Brokers can also remember a decision for the rest of the session ("always allow
``filesystem.write``"), which is how the agent stops asking about the same class
of action fifty times during a long task.
"""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from glaze.core.types import RiskLevel, new_id, utc_now
from glaze.observability.logging import get_logger
from glaze.safety.policy import Decision

_log = get_logger("safety.approvals")


@dataclass(slots=True)
class ApprovalRequest:
    """Everything a human needs to make the call."""

    tool: str
    summary: str
    risk: RiskLevel
    reason: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: new_id("apr"))
    session_id: str | None = None
    timestamp: Any = field(default_factory=utc_now)

    @classmethod
    def from_decision(
        cls,
        tool: str,
        decision: Decision,
        arguments: dict[str, Any] | None = None,
        *,
        session_id: str | None = None,
    ) -> ApprovalRequest:
        return cls(
            tool=tool,
            summary=decision.summary or f"run {tool}",
            risk=decision.risk,
            reason=decision.reason,
            arguments=arguments or {},
            session_id=session_id,
        )

    def render(self) -> str:
        """One-paragraph description used by console and voice prompts."""
        lines = [f"{self.summary}", f"  tool: {self.tool}", f"  risk: {self.risk.label}"]
        if self.reason:
            lines.append(f"  why:  {self.reason}")
        if self.arguments:
            preview = ", ".join(
                f"{k}={_short(v)}" for k, v in list(self.arguments.items())[:6]
            )
            lines.append(f"  args: {preview}")
        return "\n".join(lines)


@dataclass(slots=True)
class ApprovalResponse:
    approved: bool
    remember: bool = False
    note: str | None = None


@runtime_checkable
class ApprovalBroker(Protocol):
    """Asks a human (or a policy stand-in) to confirm an action."""

    async def request(self, request: ApprovalRequest) -> ApprovalResponse: ...


class _RememberMixin:
    """Session-scoped memory of ``always allow`` / ``always deny`` answers."""

    def __init__(self) -> None:
        self._remembered: dict[str, bool] = {}

    def recall(self, tool: str) -> bool | None:
        return self._remembered.get(tool)

    def remember(self, tool: str, approved: bool) -> None:
        self._remembered[tool] = approved

    def forget_all(self) -> None:
        self._remembered.clear()


class AutoApproveBroker(_RememberMixin):
    """Approves everything.

    Intended for tests and for explicitly unattended runs (``--yes``).  Logs at
    WARNING so an accidental unattended production run is visible.
    """

    def __init__(self, *, quiet: bool = False) -> None:
        super().__init__()
        self._quiet = quiet

    async def request(self, request: ApprovalRequest) -> ApprovalResponse:
        if not self._quiet:
            _log.warning(
                "auto-approving action",
                extra={"tool": request.tool, "risk": request.risk.label},
            )
        return ApprovalResponse(approved=True)


class DenyAllBroker(_RememberMixin):
    """Refuses everything that needs confirmation (fully sandboxed operation)."""

    async def request(self, request: ApprovalRequest) -> ApprovalResponse:
        return ApprovalResponse(approved=False, note="approvals are disabled")


class CallbackApprovalBroker(_RememberMixin):
    """Delegates to a caller-supplied coroutine — the voice/GUI integration point."""

    def __init__(
        self,
        callback: Callable[[ApprovalRequest], Awaitable[bool] | bool],
        *,
        timeout: float | None = 120.0,
        default: bool = False,
    ) -> None:
        super().__init__()
        self._callback = callback
        self._timeout = timeout
        self._default = default

    async def request(self, request: ApprovalRequest) -> ApprovalResponse:
        remembered = self.recall(request.tool)
        if remembered is not None:
            return ApprovalResponse(approved=remembered, note="remembered for this session")

        async def _invoke() -> bool:
            result = self._callback(request)
            if asyncio.iscoroutine(result) or isinstance(result, asyncio.Future):
                return bool(await result)
            return bool(result)

        try:
            approved = await asyncio.wait_for(_invoke(), self._timeout)
        except TimeoutError:
            _log.warning("approval timed out", extra={"tool": request.tool})
            return ApprovalResponse(approved=self._default, note="timed out")
        return ApprovalResponse(approved=approved)


class ConsoleApprovalBroker(_RememberMixin):
    """Interactive terminal prompt: ``[y]es / [n]o / [a]lways / [never]``."""

    def __init__(
        self,
        *,
        timeout: float | None = None,
        default: bool = False,
        stream: Any = None,
    ) -> None:
        super().__init__()
        self._timeout = timeout
        self._default = default
        self._stream = stream or sys.stderr
        self._lock = asyncio.Lock()

    async def request(self, request: ApprovalRequest) -> ApprovalResponse:
        remembered = self.recall(request.tool)
        if remembered is not None:
            return ApprovalResponse(approved=remembered, note="remembered for this session")

        # Serialised: parallel tool calls must not interleave their prompts.
        async with self._lock:
            prompt = (
                "\n┌─ Glaze needs your approval ─────────────────────────────\n"
                + "\n".join(f"│ {line}" for line in request.render().splitlines())
                + "\n└─ [y]es / [n]o / [a]lways / [N]ever > "
            )
            try:
                answer = await asyncio.wait_for(
                    asyncio.to_thread(self._read, prompt), self._timeout
                )
            except TimeoutError:
                self._write("\n(no answer — declining)\n")
                return ApprovalResponse(approved=self._default, note="timed out")
            except (EOFError, KeyboardInterrupt):
                return ApprovalResponse(approved=False, note="interrupted")

        choice = (answer or "").strip().lower()
        if choice in ("a", "always"):
            self.remember(request.tool, True)
            return ApprovalResponse(approved=True, remember=True)
        if choice in ("never",):
            self.remember(request.tool, False)
            return ApprovalResponse(approved=False, remember=True)
        if choice in ("y", "yes"):
            return ApprovalResponse(approved=True)
        if choice in ("n", "no", ""):
            return ApprovalResponse(approved=self._default if choice == "" else False)
        return ApprovalResponse(approved=False, note=f"unrecognised answer {choice!r}")

    def _read(self, prompt: str) -> str:
        self._write(prompt)
        return sys.stdin.readline()

    def _write(self, text: str) -> None:
        try:
            self._stream.write(text)
            self._stream.flush()
        except Exception:  # noqa: BLE001 - never let UI break the agent
            pass


def _short(value: Any, limit: int = 60) -> str:
    text = str(value)
    return text if len(text) <= limit else text[: limit - 1] + "…"


__all__ = [
    "ApprovalBroker",
    "ApprovalRequest",
    "ApprovalResponse",
    "AutoApproveBroker",
    "CallbackApprovalBroker",
    "ConsoleApprovalBroker",
    "DenyAllBroker",
]
