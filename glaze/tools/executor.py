"""Tool execution: validation, safety, timeouts, parallelism and observation.

This is the only place tools are actually invoked.  Centralising it means every
call — from the ReAct loop, the plan scheduler or a voice shortcut — gets the
same guarantees:

1. arguments validated against the tool's schema;
2. the safety policy consulted, and a human asked when it says *confirm*;
3. a timeout applied and cancellation honoured;
4. failures converted into observations the model can act on, never exceptions
   that kill the run;
5. timings, events and traces recorded.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from glaze.core.errors import (
    ApprovalDenied,
    GlazeError,
    PermissionDenied,
    ToolNotFound,
    ToolTimeout,
    ToolValidationError,
)
from glaze.core.events import EventBus
from glaze.core.types import JSONObject
from glaze.core.utils.timing import Stopwatch
from glaze.llm.base import ToolCall
from glaze.observability.logging import get_logger
from glaze.observability.metrics import MetricsRegistry, get_metrics
from glaze.observability.tracing import Tracer, get_tracer
from glaze.safety.approvals import ApprovalBroker, ApprovalRequest
from glaze.safety.policy import SafetyPolicy
from glaze.tools.base import Tool, ToolContext, ToolResult
from glaze.tools.registry import ToolRegistry

_log = get_logger("tools.executor")


@dataclass(slots=True)
class ExecutionOptions:
    default_timeout: float = 120.0
    max_parallel: int = 4
    parallel: bool = True
    observation_limit: int = 8000


class ToolExecutor:
    """Runs tools safely on behalf of the agent."""

    def __init__(
        self,
        registry: ToolRegistry,
        *,
        policy: SafetyPolicy | None = None,
        approvals: ApprovalBroker | None = None,
        events: EventBus | None = None,
        metrics: MetricsRegistry | None = None,
        tracer: Tracer | None = None,
        options: ExecutionOptions | None = None,
    ) -> None:
        self.registry = registry
        self.policy = policy or SafetyPolicy()
        self.approvals = approvals
        self._events = events
        self._metrics = metrics or get_metrics()
        self._tracer = tracer or get_tracer()
        self.options = options or ExecutionOptions()

    # -- single call ------------------------------------------------------- #
    async def execute(
        self,
        name: str,
        arguments: JSONObject | None = None,
        ctx: ToolContext | None = None,
        *,
        call_id: str | None = None,
    ) -> ToolResult:
        """Execute one tool and always return a :class:`ToolResult`.

        Never raises for tool-level problems: an unknown tool, bad arguments, a
        denied permission and a timeout all come back as failed results with a
        message the model can reason about.
        """
        context = ctx or ToolContext()
        arguments = dict(arguments or {})
        watch = Stopwatch()

        try:
            tool = self.registry.get(name)
        except ToolNotFound as exc:
            # `exc.message`, not `str(exc)`: the latter appends the details dict,
            # so the one sentence the model needs arrives buried in sixty tool
            # names. A short list of close matches recovers the turn; the whole
            # catalogue just costs context.
            suggestions = exc.details.get("suggestions") or []
            hint = (
                f"Closest tools: {', '.join(suggestions)}"
                if suggestions
                else "Use one of the tools offered in this request, exactly as named."
            )
            return ToolResult.failure(name, exc.message, code=exc.code, hint=hint)

        qualified = tool.qualified_name
        with self._tracer.span("tool.execute", tool=qualified) as span:
            # 1. Validate before anything else — a schema error is cheap to report.
            try:
                validated = tool.validate_arguments(arguments)
            except ToolValidationError as exc:
                await self._emit("tool.rejected", tool=qualified, reason="validation")
                span.set(outcome="invalid_arguments")
                invalid = ToolResult.failure(
                    qualified,
                    str(exc),
                    code=exc.code,
                    hint=f"Expected parameters: {list(tool.args_model.model_fields)}",
                )
                if call_id:
                    invalid.call_id = call_id
                return invalid

            # 2. Safety.
            decision = self.policy.evaluate(
                qualified,
                risk=tool.risk,
                permissions=tool.permissions,
                arguments=validated.model_dump(),
            )
            span.set(verdict=decision.verdict.value, risk=decision.risk.label)

            if decision.denied:
                await self._emit(
                    "tool.denied", tool=qualified, reason=decision.reason, risk=decision.risk.label
                )
                self._metrics.increment("tool.denied", tool=qualified)
                denied = ToolResult.failure(
                    qualified,
                    f"blocked by safety policy: {decision.reason}",
                    code=PermissionDenied.code,
                    hint=_denial_hint(decision),
                )
                if call_id:
                    denied.call_id = call_id
                return denied

            if decision.needs_confirmation:
                approved = await self._confirm(qualified, decision, validated.model_dump(), context)
                if not approved:
                    await self._emit("tool.declined", tool=qualified)
                    self._metrics.increment("tool.declined", tool=qualified)
                    declined = ToolResult.failure(
                        qualified,
                        "the user declined this action",
                        code=ApprovalDenied.code,
                        hint="Ask what they would prefer instead; do not retry the same action.",
                    )
                    if call_id:
                        declined.call_id = call_id
                    return declined
                if self.policy.dry_run:
                    return ToolResult.success(
                        qualified,
                        f"[dry-run] would have executed {qualified} with {validated.model_dump()}",
                        dry_run=True,
                    )

            # 3. Execute, retrying only failures the tool declared transient.
            await self._emit("tool.started", tool=qualified, arguments=validated.model_dump())
            timeout = tool.timeout or self.options.default_timeout
            attempts = max(1, tool.retries + 1)
            for attempt in range(attempts):
                result, retryable = await self._attempt(
                    tool, validated, context, timeout=timeout, span=span, qualified=qualified
                )
                if result.ok or attempt == attempts - 1 or not retryable:
                    break
                delay = tool.retry_backoff * (2**attempt)
                _log.debug(
                    "retrying tool",
                    extra={"tool": qualified, "attempt": attempt + 1, "error": result.error},
                )
                await self._emit(
                    "tool.retry", tool=qualified, attempt=attempt + 1, error=result.error
                )
                self._metrics.increment("tool.retries", tool=qualified)
                await asyncio.sleep(delay)

            result.duration_s = watch.stop()
            if call_id:
                result.call_id = call_id
            span.set(ok=result.ok, duration_s=round(result.duration_s, 3))
            self._metrics.observe("tool.duration", result.duration_s, tool=qualified)
            self._metrics.increment(
                "tool.calls", tool=qualified, outcome="ok" if result.ok else "error"
            )
            await self._emit(
                "tool.finished",
                tool=qualified,
                ok=result.ok,
                duration_s=round(result.duration_s, 3),
                error=result.error,
            )
            _log.info(
                "tool executed",
                extra={
                    "tool": qualified,
                    "ok": result.ok,
                    "duration_s": round(result.duration_s, 3),
                    "error": result.error,
                },
            )
            return result

    async def _attempt(
        self,
        tool: Tool,
        validated: Any,
        context: ToolContext,
        *,
        timeout: float,
        span: Any,
        qualified: str,
    ) -> tuple[ToolResult, bool]:
        """One execution attempt.

        Never raises: every outcome comes back as a :class:`ToolResult` plus a
        flag saying whether trying again could plausibly help.
        """
        try:
            if context.cancelled:
                raise asyncio.CancelledError("cancelled before execution")
            coroutine = tool.execute(validated, context)
            output = (
                await context.cancellation.guard(asyncio.wait_for(coroutine, timeout))
                if context.cancellation is not None
                else await asyncio.wait_for(coroutine, timeout)
            )
            return _coerce_result(qualified, output, None), False
        except TimeoutError:
            span.set(outcome="timeout")
            self._metrics.increment("tool.timeout", tool=qualified)
            return (
                ToolResult.failure(
                    qualified,
                    f"timed out after {timeout:.0f}s",
                    code=ToolTimeout.code,
                    hint="Try a narrower request or raise agent.tool_timeout.",
                ),
                True,
            )
        except asyncio.CancelledError:
            span.set(outcome="cancelled")
            # Never retry a cancellation: the user asked for it to stop.
            return ToolResult.failure(qualified, "cancelled", code="cancelled"), False
        except GlazeError as exc:
            span.record_error(exc)
            return (
                ToolResult.failure(qualified, exc.message, code=exc.code, **exc.details),
                exc.retryable,
            )
        except Exception as exc:  # noqa: BLE001 - surfaced to the model, not raised
            span.record_error(exc)
            _log.exception("tool raised", extra={"tool": qualified})
            return (
                ToolResult.failure(
                    qualified, f"{type(exc).__name__}: {exc}", code="tool_execution_error"
                ),
                False,
            )

    # -- batches ----------------------------------------------------------- #
    async def execute_calls(
        self, calls: Sequence[ToolCall], ctx: ToolContext | None = None
    ) -> list[ToolResult]:
        """Execute a batch of model tool calls, in parallel where it is safe.

        Ordering of results always matches ``calls``.  Tools marked
        ``parallel_safe = False`` (anything driving the mouse/keyboard, or a
        confirmation prompt) run sequentially, and a single unsafe tool forces
        the rest of the batch to serialise behind it — which is the correct
        conservative choice when the desktop is shared state.
        """
        if not calls:
            return []
        if len(calls) == 1 or not self.options.parallel:
            return [await self.execute(c.name, c.arguments, ctx, call_id=c.id) for c in calls]

        unsafe = any(not self._is_parallel_safe(c.name) for c in calls)
        if unsafe:
            return [await self.execute(c.name, c.arguments, ctx, call_id=c.id) for c in calls]

        semaphore = asyncio.Semaphore(max(1, self.options.max_parallel))

        async def _run(call: ToolCall) -> ToolResult:
            async with semaphore:
                return await self.execute(call.name, call.arguments, ctx, call_id=call.id)

        return list(await asyncio.gather(*(_run(c) for c in calls)))

    def _is_parallel_safe(self, name: str) -> bool:
        tool = self.registry.try_get(name)
        if tool is None:
            return True  # unknown tools fail fast; no side effects to serialise
        if not tool.parallel_safe:
            return False
        # A tool that will prompt for approval must not race other prompts.
        decision = self.policy.evaluate(
            tool.qualified_name, risk=tool.risk, permissions=tool.permissions
        )
        return not decision.needs_confirmation

    # -- helpers ----------------------------------------------------------- #
    async def _confirm(
        self, tool: str, decision: Any, arguments: JSONObject, ctx: ToolContext
    ) -> bool:
        if self.approvals is None:
            _log.warning(
                "action needs confirmation but no approval broker is installed; refusing",
                extra={"tool": tool},
            )
            return False
        request = ApprovalRequest.from_decision(
            tool, decision, arguments, session_id=ctx.session_id
        )
        await self._emit("approval.requested", tool=tool, summary=request.summary)
        response = await self.approvals.request(request)
        await self._emit("approval.resolved", tool=tool, approved=response.approved)
        return response.approved

    async def _emit(self, name: str, **payload: Any) -> None:
        if self._events is not None:
            await self._events.emit(name, source="tools", **payload)


def _coerce_result(tool: str, output: Any, call_id: str | None) -> ToolResult:
    """Let tools return a bare value, or a fully-formed :class:`ToolResult`."""
    if isinstance(output, ToolResult):
        if not output.tool:
            output.tool = tool
        if call_id:
            output.call_id = call_id
        return output
    result = ToolResult(tool=tool, ok=True, output=output)
    if call_id:
        result.call_id = call_id
    return result


def _denial_hint(decision: Any) -> str:
    missing = decision.details.get("missing_permissions")
    if missing:
        return (
            "Ask the user to grant "
            f"{', '.join(missing)} in safety.permissions, then try again."
        )
    if decision.details.get("allowed_roots"):
        return "That path is outside the configured workspace; work inside it instead."
    return "Choose a different approach; this one is blocked by policy."


__all__ = ["ExecutionOptions", "ToolExecutor"]
