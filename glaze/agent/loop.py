"""The agent loop.

    think → plan → choose tools → execute → observe → reflect → continue → finish

:class:`Agent` implements ReAct with three additions that matter in practice:

* **Planning up front** for multi-step goals, so the model commits to an approach
  before it starts touching the machine, and so the user can see it.
* **Reflection after observations**, so the loop neither stops early on a partial
  answer nor grinds forever on an approach that cannot work.
* **Streaming**, so the user sees tokens and tool activity as they happen rather
  than a spinner.

The loop terminates on: a final answer, the iteration budget, cancellation
(Ctrl-C or a voice barge-in), or too many consecutive failures.  It always
returns a :class:`~glaze.agent.context.RunState` — failures are reported, never
raised at the caller.
"""

from __future__ import annotations

import asyncio
import platform
from collections.abc import AsyncIterator, Sequence
from typing import Any

from glaze import prompts
from glaze.agent.context import AgentContext, RunState, ToolInvocation
from glaze.agent.reflection import NextAction, Reflection, Reflector
from glaze.agent.verification import TaskVerifier, UncertaintyPolicy, estimate_confidence
from glaze.core.errors import Cancelled
from glaze.core.types import Modality, RiskLevel, TaskStatus
from glaze.core.utils.text import truncate
from glaze.llm.base import (
    ChatMessage,
    ChunkType,
    Completion,
    FunctionSchema,
    ToolCall,
)
from glaze.observability.logging import get_logger, log_context
from glaze.observability.tracing import Tracer, get_tracer
from glaze.planner.models import Plan, PlanStep
from glaze.planner.planner import Planner
from glaze.planner.scheduler import PlanScheduler
from glaze.tools.base import ToolContext

_log = get_logger("agent")


class Agent:
    """The reasoning loop that turns a request into actions and an answer."""

    def __init__(
        self,
        context: AgentContext,
        *,
        planner: Planner | None = None,
        reflector: Reflector | None = None,
        verifier: TaskVerifier | None = None,
        tracer: Tracer | None = None,
    ) -> None:
        self.ctx = context
        self.config = context.config
        self._tracer = tracer or get_tracer()
        self.planner = planner or Planner(
            context.llm,
            context.config.agent.planner,
            assistant_name=context.config.general.assistant_name,
            tracer=self._tracer,
        )
        self.reflector = reflector or Reflector(
            context.llm,
            assistant_name=context.config.general.assistant_name,
            enabled=context.config.agent.reflection,
        )
        self.verifier = verifier or TaskVerifier(
            context.llm,
            assistant_name=context.config.general.assistant_name,
            enabled=context.config.agent.verify_answers,
        )
        self.uncertainty = UncertaintyPolicy()
        self._scheduler = PlanScheduler(
            self._execute_plan_step,
            max_parallel=context.config.agent.planner.max_parallel,
            allow_parallel=context.config.agent.planner.allow_parallel,
            events=context.events,
            tracer=self._tracer,
        )
        #: The run currently in flight, so voice/Ctrl-C can cancel it.
        self.current_run: RunState | None = None

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    async def run(
        self,
        goal: str,
        *,
        modality: Modality = Modality.TEXT,
        plan: bool | None = None,
    ) -> RunState:
        """Handle one request end to end."""
        state = RunState(
            goal=goal.strip(), session_id=self.ctx.session_id, modality=modality
        )
        self.current_run = state
        with log_context(run_id=state.id, session_id=self.ctx.session_id):
            try:
                await self._run(state, plan=plan)
            except asyncio.CancelledError:
                state.cancel("interrupted")
                _log.info("run cancelled", extra={"goal": truncate(goal, 120)})
            except Cancelled as exc:
                state.cancel(exc.message)
            except Exception as exc:  # noqa: BLE001 - surfaced to the user, not raised
                _log.exception("agent run failed", extra={"goal": truncate(goal, 120)})
                state.fail(f"{type(exc).__name__}: {exc}")
                state.answer = state.answer or (
                    "Something went wrong while working on that: "
                    f"{exc}. Nothing further was changed."
                )
            finally:
                await self._finalise(state)
                self.current_run = None
        return state

    async def stream(
        self, goal: str, *, modality: Modality = Modality.TEXT
    ) -> AsyncIterator[str]:
        """Run a request, yielding assistant text as it is produced.

        Tool activity is published on the event bus rather than interleaved into
        this stream, so a UI can render the two separately.
        """
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        state = RunState(goal=goal.strip(), session_id=self.ctx.session_id, modality=modality)
        self.current_run = state

        async def _drive() -> None:
            with log_context(run_id=state.id, session_id=self.ctx.session_id):
                try:
                    await self._run(state, sink=queue)
                except asyncio.CancelledError:
                    state.cancel("interrupted")
                except Exception as exc:  # noqa: BLE001
                    _log.exception("streaming run failed")
                    state.fail(f"{type(exc).__name__}: {exc}")
                    await queue.put(f"\n[error: {exc}]")
                finally:
                    await self._finalise(state)
                    await queue.put(None)
                    self.current_run = None

        task = asyncio.create_task(_drive(), name="glaze-agent-stream")
        try:
            while True:
                chunk = await queue.get()
                if chunk is None:
                    break
                yield chunk
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    def cancel(self, reason: str = "cancelled by the user") -> bool:
        """Interrupt the in-flight run (Ctrl-C, or the user speaking over a reply)."""
        if self.current_run is not None and not self.current_run.cancellation.cancelled:
            self.current_run.cancellation.cancel(reason)
            _log.info("cancellation requested", extra={"reason": reason})
            return True
        return False

    # ------------------------------------------------------------------ #
    # Core loop
    # ------------------------------------------------------------------ #
    async def _run(
        self,
        state: RunState,
        *,
        sink: asyncio.Queue[str | None] | None = None,
        plan: bool | None = None,
    ) -> None:
        goal = state.goal
        if not goal:
            state.finish("I didn't catch that — could you say it again?")
            return

        state.status = TaskStatus.RUNNING
        state.goals.add(goal)
        await self._emit("agent.started", run_id=state.id, goal=goal)

        memory = self.ctx.memory
        memory.conversation.add_user(goal)

        tools = self._visible_tools(goal)
        memory_block = (
            await memory.context_for(goal) if self.config.agent.include_memory else ""
        )

        # -- plan ------------------------------------------------------- #
        should_plan = plan if plan is not None else self.planner.should_plan(goal)
        if should_plan:
            state.plan = await self.planner.plan(goal, tools=tools, context=memory_block)
            await self._emit(
                "agent.plan", run_id=state.id, plan=state.plan.to_dict(), steps=len(state.plan.steps)
            )
            if len(state.plan.steps) == 1:
                # A one-step plan is just the ReAct loop with extra ceremony.
                state.plan = None

        if state.plan is not None:
            # Plan steps are the sub-goals; tracking them separately is what lets
            # a replan change the *how* without losing sight of the *what*.
            state.goals.decompose(state.goals.root, [step.title for step in state.plan.steps])
            await self._run_planned(state, tools, memory_block, sink)
        else:
            await self._run_react(state, tools, memory_block, sink)

        await self._settle(state)

    async def _settle(self, state: RunState) -> None:
        """Score the answer, audit it if the outcome is in doubt, then close goals.

        This is the difference between "the last tool returned ok" and "the user
        got what they asked for".  A run that fails verification says so rather
        than reporting a confident non-answer.
        """
        if state.status is TaskStatus.CANCELLED:
            state.goals.abandon_open("run cancelled")
            return

        state.confidence = estimate_confidence(
            state.answer,
            tool_calls=state.tool_calls,
            iterations=state.iterations,
            replanned=state.plan is not None and bool(state.plan.failed_steps),
        )

        criteria = state.goals.root.criteria if state.goals.root else []
        if self.config.agent.verify_answers and self.verifier.should_verify(
            criteria=criteria, tool_calls=state.tool_calls, confidence=state.confidence
        ):
            state.verdict = await self.verifier.verify(
                state.goal, state.answer, criteria=criteria, evidence=state.tool_calls
            )
            state.confidence = state.verdict.confidence
            await self._emit("agent.verified", run_id=state.id, **state.verdict.to_dict())

        verdict = state.verdict
        if verdict is not None and not verdict.achieved:
            if self.config.agent.ask_when_unsure:
                clarification = self.uncertainty.clarification_for(state.goal, verdict)
                if clarification is not None and self.uncertainty.should_ask(
                    state.confidence, risk=self._run_risk(state)
                ):
                    state.answer = f"{state.answer}\n\n{clarification.render()}".strip()
                    await self._emit(
                        "agent.clarification", run_id=state.id, **clarification.to_dict()
                    )
            if state.goals.root is not None:
                state.goals.fail(state.goals.root, verdict.reason)
        elif state.goals.root is not None and state.status is TaskStatus.SUCCEEDED:
            state.goals.achieve(state.goals.root, truncate(state.answer, 200))

        state.answer = self.uncertainty.qualify(
            state.answer, state.confidence, risk=self._run_risk(state)
        )

    def _run_risk(self, state: RunState) -> RiskLevel:
        """The blast radius of what this run actually did — not what it might have."""
        worst = RiskLevel.SAFE
        for call in state.tool_calls:
            tool = self.ctx.tools.try_get(call.name)
            if tool is not None and tool.risk > worst:
                worst = tool.risk
        return worst

    async def _run_react(
        self,
        state: RunState,
        tools: Sequence[FunctionSchema],
        memory_block: str,
        sink: asyncio.Queue[str | None] | None,
    ) -> None:
        """Plain ReAct: think, call tools, observe, reflect, repeat."""
        memory = self.ctx.memory
        system = self._system_prompt(memory_block, plan=state.plan, state=state)
        history: list[str] = []

        for iteration in range(1, self.config.agent.max_iterations + 1):
            if state.cancelled:
                raise Cancelled(state.cancellation.reason or "cancelled")
            state.iterations = iteration

            with self._tracer.span("agent.iteration", n=iteration) as span:
                await self._emit("agent.thinking", run_id=state.id, iteration=iteration)
                messages = memory.conversation.render(system=system)
                completion = await self._think(messages, tools, sink, state)
                span.set(tool_calls=len(completion.tool_calls))

                memory.conversation.add(completion.to_message())
                state.usage = state.usage + completion.usage

                # No tool calls → the model is answering.
                if not completion.tool_calls:
                    answer = completion.text.strip()
                    if answer:
                        state.finish(answer)
                        return
                    # Empty, toolless reply: nudge once, then give up.
                    if iteration >= 2:
                        state.finish(
                            "I wasn't able to work out how to do that. Could you rephrase it?"
                        )
                        return
                    memory.conversation.add(
                        ChatMessage.user(
                            "You replied with nothing. Either use a tool or answer directly."
                        )
                    )
                    continue

                results = await self._invoke_tools(completion.tool_calls, state)
                observation = "\n\n".join(
                    f"{call.name}: {result}" for call, result in zip(completion.tool_calls, results, strict=False)
                )
                history.append(truncate(observation, 300))

                # -- reflect -------------------------------------------- #
                reflection = await self._reflect(state, observation, history)
                if reflection.should_finish:
                    answer = await self._final_answer(state, system, sink)
                    state.finish(answer)
                    return
                if reflection.should_replan and self.config.agent.planner.replan_on_failure:
                    revised = await self.planner.replan(
                        state.plan or Plan.single_step(state.goal),
                        failure=reflection.reason or observation,
                        tools=tools,
                        context=memory_block,
                    )
                    if revised.revision <= self.config.agent.planner.max_replans:
                        state.plan = revised
                        await self._emit(
                            "agent.replanned", run_id=state.id, plan=revised.to_dict()
                        )
                        await self._run_planned(state, tools, memory_block, sink)
                        return

                if state.consecutive_failures >= self.config.agent.max_consecutive_errors:
                    state.finish(
                        "I hit the same problem several times in a row and stopped rather "
                        f"than keep retrying. The last error was: {truncate(observation, 300)}",
                        status=TaskStatus.FAILED,
                    )
                    return

        # Budget exhausted: answer with what we have rather than saying nothing.
        answer = await self._final_answer(
            state, self._system_prompt(memory_block, state=state), sink
        )
        state.finish(
            answer
            or f"I reached my {self.config.agent.max_iterations}-step limit without finishing.",
            status=TaskStatus.FAILED,
        )

    async def _run_planned(
        self,
        state: RunState,
        tools: Sequence[FunctionSchema],
        memory_block: str,
        sink: asyncio.Queue[str | None] | None,
    ) -> None:
        """Execute a plan step by step, then summarise the outcome."""
        assert state.plan is not None  # noqa: S101 - guarded by the caller
        self._active_state = state  # consumed by _execute_plan_step
        report = await self._scheduler.run(state.plan, cancellation=state.cancellation)

        if state.cancelled:
            raise Cancelled(state.cancellation.reason or "cancelled")

        if (
            not report.succeeded
            and self.config.agent.planner.replan_on_failure
            and state.plan.revision < self.config.agent.planner.max_replans
        ):
            revised = await self.planner.replan(
                state.plan,
                failure=report.summary,
                tools=tools,
                context=memory_block,
            )
            state.plan = revised
            await self._emit("agent.replanned", run_id=state.id, plan=revised.to_dict())
            report = await self._scheduler.run(revised, cancellation=state.cancellation)

        system = self._system_prompt(memory_block, plan=state.plan, state=state)
        answer = await self._final_answer(state, system, sink)
        state.finish(
            answer or report.summary,
            status=TaskStatus.SUCCEEDED if report.succeeded else TaskStatus.FAILED,
        )

    async def _execute_plan_step(self, step: PlanStep, plan: Plan) -> tuple[bool, Any]:
        """Satisfy one plan step using the model and its tools.

        A step is a mini ReAct loop with a tight iteration budget: it either
        produces a tool result or a short textual conclusion.
        """
        state = getattr(self, "_active_state", None)
        if state is None:  # pragma: no cover - scheduler is always driven by a run
            return False, "no active run"

        memory = self.ctx.memory
        tools = self._visible_tools()
        instruction = (
            f"Current step ({step.id}): {step.title}\n{step.description}\n\n"
            f"{plan.summary_for_model()}\n\n"
            "Do exactly this step. Use a tool if one applies; otherwise state the "
            "result in one or two sentences. Do not do later steps."
        )
        if step.tool:
            instruction += f"\nSuggested tool: {step.tool}"

        messages = [
            *memory.conversation.render(system=self._system_prompt("", plan=plan)),
            ChatMessage.user(instruction),
        ]

        for _ in range(3):
            if state.cancelled:
                return False, "cancelled"
            completion = await self.ctx.llm.complete(
                messages, tools=tools, role="agent", temperature=0.2
            )
            state.usage = state.usage + completion.usage

            if not completion.tool_calls:
                text = completion.text.strip()
                memory.conversation.add(completion.to_message())
                return (bool(text), text or "the model produced no output for this step")

            messages.append(completion.to_message())
            memory.conversation.add(completion.to_message())
            results = await self._invoke_tools(completion.tool_calls, state)
            for call, result in zip(completion.tool_calls, results, strict=False):
                message = ChatMessage.tool(result, tool_call_id=call.id, name=call.name)
                messages.append(message)
                memory.conversation.add(message)

            failed = [
                invocation
                for invocation in state.tool_calls[-len(completion.tool_calls) :]
                if not invocation.ok
            ]
            if not failed:
                return True, truncate("; ".join(results), 500)
            # Let the model see the error and try once more within this step.

        return False, "the step did not complete after several attempts"

    # ------------------------------------------------------------------ #
    # Model interaction
    # ------------------------------------------------------------------ #
    async def _think(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[FunctionSchema],
        sink: asyncio.Queue[str | None] | None,
        state: RunState,
    ) -> Completion:
        """One model turn, streamed to ``sink`` when streaming is enabled.

        With streaming disabled the sink still receives the finished text in one
        piece: ``Agent.stream()`` promises to yield the assistant's words, and
        that promise must not depend on a performance setting.
        """
        if sink is None:
            return await self.ctx.llm.complete(messages, tools=tools, role="agent")

        if not self.config.agent.stream_responses:
            completion = await self.ctx.llm.complete(messages, tools=tools, role="agent")
            if completion.text:
                await sink.put(completion.text)
            return completion

        completion: Completion | None = None
        async for chunk in self.ctx.llm.stream(messages, tools=tools, role="agent"):
            if state.cancelled:
                raise Cancelled(state.cancellation.reason or "cancelled")
            if chunk.type is ChunkType.TEXT and chunk.text:
                await sink.put(chunk.text)
            elif chunk.type is ChunkType.DONE and chunk.completion is not None:
                completion = chunk.completion
        return completion or Completion()

    async def _final_answer(
        self,
        state: RunState,
        system: str,
        sink: asyncio.Queue[str | None] | None,
    ) -> str:
        """Ask for the user-facing answer, with tools switched off.

        Disabling tools here is deliberate: at this point the work is done and
        the model's job is to report, not to start another action.
        """
        memory = self.ctx.memory
        messages = [
            *memory.conversation.render(system=system),
            ChatMessage.user(
                "Give the user your final answer now, based on what the tools returned. "
                "Be specific and brief. Do not call any more tools."
            ),
        ]
        completion = await self._think(messages, (), sink, state)
        state.usage = state.usage + completion.usage
        answer = completion.text.strip()
        if answer:
            memory.conversation.add_assistant(answer)
        return answer

    async def _reflect(
        self, state: RunState, observation: str, history: Sequence[str]
    ) -> Reflection:
        if not self.config.agent.reflection:
            return Reflection(assessment="", next_action=NextAction.CONTINUE)
        reflection = await self.reflector.reflect(
            state.goal,
            observation=observation,
            history=history,
            consecutive_failures=state.consecutive_failures,
        )
        await self._emit("agent.reflection", run_id=state.id, **reflection.to_dict())
        return reflection

    # ------------------------------------------------------------------ #
    # Tools
    # ------------------------------------------------------------------ #
    async def _invoke_tools(self, calls: Sequence[ToolCall], state: RunState) -> list[str]:
        """Execute tool calls and append their observations to the conversation."""
        tool_context = ToolContext(
            config=self.config,
            events=self.ctx.events,
            memory=self.ctx.memory,
            llm=self.ctx.llm,
            http=self.ctx.http,
            workspace=self.config.paths.workspace,
            session_id=self.ctx.session_id,
            run_id=state.id,
            cancellation=state.cancellation,
            scratch=state.scratch,
            journal=self.ctx.journal,
            jobs=self.ctx.jobs,
            working=state.working,
            triggers=self.ctx.triggers,
        )
        results = await self.ctx.executor.execute_calls(list(calls), tool_context)

        observations: list[str] = []
        for call, result in zip(calls, results, strict=False):
            tool = self.ctx.tools.try_get(call.name)
            if tool is not None:
                # Per-skill settings are resolved per call so hot-reloaded
                # settings take effect without restarting the agent.
                tool_context.settings = self.config.skills.settings.get(tool.skill or "", {})
            observation = result.to_observation(limit=self.config.agent.max_observation_chars)
            observations.append(observation)
            state.record(
                ToolInvocation(
                    name=call.name,
                    arguments=call.arguments,
                    ok=result.ok,
                    output=truncate(observation, 500),
                    duration_s=result.duration_s,
                    error=result.error,
                )
            )
            self.ctx.memory.conversation.add(
                ChatMessage.tool(observation, tool_call_id=call.id, name=call.name)
            )
            if self.ctx.router is not None:
                self.ctx.router.record_use(call.name, ok=result.ok)
            if result.ok:
                # Keep a one-line trace of what each tool established. The full
                # observation may be dropped from the prompt later; this stays.
                state.working.note(
                    call.name.replace(".", "_"),
                    truncate(observation, 200),
                    source=call.name,
                )
        return observations

    def _visible_tools(self, goal: str = "") -> list[FunctionSchema]:
        """The tool schemas offered to the model for this request.

        With a large catalogue the whole thing will not fit — and a model given
        every option chooses worse than one given the relevant thirty — so the
        router shortlists when there is a goal to route against.  Without a
        router, or without a goal, the behaviour is unchanged: offer everything.
        """
        granted = self.config.safety.granted_permissions()
        if self.ctx.router is not None and goal:
            tools = self.ctx.router.select(
                goal, limit=self.config.agent.max_visible_tools, granted=granted
            )
            denied = set(self.config.safety.deny)
            return [
                tool.schema()
                for tool in tools
                if tool.qualified_name not in denied and tool.name not in denied
            ]
        return self.ctx.tools.schemas(granted=granted, exclude=self.config.safety.deny)

    # ------------------------------------------------------------------ #
    # Prompt assembly
    # ------------------------------------------------------------------ #
    def _system_prompt(
        self,
        memory_block: str,
        *,
        plan: Plan | None = None,
        state: RunState | None = None,
    ) -> str:
        general = self.config.general
        verbosity = {
            "terse": "one or two sentences unless asked for more",
            "normal": "a short paragraph is usually right",
            "explanatory": "explain your reasoning as you go",
        }[general.verbosity]

        environment_lines = [
            f"- Operating system: {platform.system()} {platform.release()}",
            f"- Working directory: {self.config.paths.workspace}",
        ]
        if general.user_name:
            environment_lines.append(f"- The user's name is {general.user_name}.")
        if general.timezone:
            environment_lines.append(f"- Timezone: {general.timezone}")
        granted = sorted(p.value for p in self.config.safety.granted_permissions())
        environment_lines.append(f"- Granted capabilities: {', '.join(granted) or 'none'}")

        extra = self.config.agent.system_prompt_extra or ""
        if plan is not None:
            extra = f"{extra}\n\n# Current plan\n\n{plan.summary_for_model()}".strip()
        if state is not None:
            # The objective and the distilled facts, so a long run can drop the
            # raw observations that produced them without losing the thread.
            objective = state.goals.summary_for_model()
            if objective and plan is None:
                extra = f"{extra}\n\n# Objective\n\n{objective}".strip()
            if self.config.agent.working_memory:
                working = state.working.render()
                if working:
                    extra = f"{extra}\n\n# This run so far\n\n{working}".strip()

        return prompts.render(
            "system",
            assistant_name=general.assistant_name,
            persona=general.persona,
            verbosity_hint=verbosity,
            environment="# Environment\n\n" + "\n".join(environment_lines),
            memory=f"# What you remember\n\n{memory_block}" if memory_block else "",
            extra=extra,
        )

    # ------------------------------------------------------------------ #
    # Bookkeeping
    # ------------------------------------------------------------------ #
    async def _finalise(self, state: RunState) -> None:
        """Persist the episode, compact memory, emit the closing event."""
        try:
            await self.ctx.memory.compact_conversation(self.ctx.llm)
        except Exception as exc:  # noqa: BLE001 - never fail a run on housekeeping
            _log.warning("conversation compaction failed", extra={"error": str(exc)})

        if state.status is not TaskStatus.PENDING and self.ctx.memory.config.episodic:
            try:
                await self.ctx.memory.record_episode(
                    state.goal,
                    outcome=truncate(state.answer or state.error or "no outcome", 300),
                    success=state.status is TaskStatus.SUCCEEDED,
                    steps=[s.title for s in (state.plan.steps if state.plan else [])],
                    tools_used=state.tools_used,
                    duration_s=state.duration_s,
                    session_id=self.ctx.session_id,
                )
            except Exception as exc:  # noqa: BLE001
                _log.warning("episode recording failed", extra={"error": str(exc)})

        _log.info("run finished", extra=state.to_dict())
        await self._emit("agent.finished", **state.to_dict())

    async def _emit(self, name: str, **payload: Any) -> None:
        if self.ctx.events is not None:
            await self.ctx.events.emit(name, source="agent", **payload)


__all__ = ["Agent"]
