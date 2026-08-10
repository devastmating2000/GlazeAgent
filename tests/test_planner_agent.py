"""Planning, scheduling and the ReAct agent loop."""

from __future__ import annotations

import asyncio

import pytest
from conftest import EchoTool, FailingTool

from glaze.agent.loop import Agent
from glaze.agent.reflection import NextAction, Reflector
from glaze.core.errors import PlanValidationError
from glaze.core.types import TaskStatus
from glaze.llm.base import ToolCall
from glaze.llm.providers.scripted import ScriptedProvider
from glaze.planner.models import Plan, PlanStep
from glaze.planner.planner import Planner
from glaze.planner.scheduler import PlanScheduler
from glaze.tools.registry import ToolRegistry


class TestPlanGraph:
    def test_validate_rejects_duplicate_ids(self) -> None:
        plan = Plan(goal="g", steps=[PlanStep(title="a", id="s1"), PlanStep(title="b", id="s1")])
        with pytest.raises(PlanValidationError, match="duplicate"):
            plan.validate()

    def test_validate_rejects_unknown_dependency(self) -> None:
        plan = Plan(goal="g", steps=[PlanStep(title="a", id="s1", depends_on=["ghost"])])
        with pytest.raises(PlanValidationError, match="unknown step"):
            plan.validate()

    def test_validate_rejects_cycles(self) -> None:
        plan = Plan(
            goal="g",
            steps=[
                PlanStep(title="a", id="s1", depends_on=["s2"]),
                PlanStep(title="b", id="s2", depends_on=["s1"]),
            ],
        )
        with pytest.raises(PlanValidationError, match="cycle"):
            plan.validate()

    def test_topological_order_respects_dependencies(self) -> None:
        plan = Plan(
            goal="g",
            steps=[
                PlanStep(title="third", id="c", depends_on=["b"]),
                PlanStep(title="first", id="a"),
                PlanStep(title="second", id="b", depends_on=["a"]),
            ],
        )
        assert [s.id for s in plan.topological_order()] == ["a", "b", "c"]

    def test_ready_steps_only_when_dependencies_succeed(self) -> None:
        plan = Plan(
            goal="g",
            steps=[PlanStep(title="a", id="a"), PlanStep(title="b", id="b", depends_on=["a"])],
        )
        assert [s.id for s in plan.ready_steps()] == ["a"]
        plan.step("a").mark_succeeded("done")
        assert [s.id for s in plan.ready_steps()] == ["b"]

    def test_blocked_steps_propagate_transitively(self) -> None:
        """A failure must not leave the rest of the plan pending forever."""
        plan = Plan(
            goal="g",
            steps=[
                PlanStep(title="a", id="a"),
                PlanStep(title="b", id="b", depends_on=["a"]),
                PlanStep(title="c", id="c", depends_on=["b"]),
            ],
        )
        plan.step("a").mark_failed("nope")
        assert {s.id for s in plan.blocked_steps()} == {"b", "c"}

    def test_progress_and_completion(self) -> None:
        plan = Plan(goal="g", steps=[PlanStep(title="a", id="a"), PlanStep(title="b", id="b")])
        assert plan.progress == (0, 2)
        plan.step("a").mark_succeeded()
        assert plan.progress == (1, 2) and not plan.complete
        plan.step("b").mark_succeeded()
        assert plan.complete and plan.succeeded


class TestPlanParsing:
    def test_parses_a_well_formed_plan(self) -> None:
        plan = Plan.from_dict(
            {
                "goal": "organise my day",
                "reasoning": "gather then summarise",
                "steps": [
                    {"id": "step-1", "title": "read calendar", "tool": "calendar.list_events"},
                    {"id": "step-2", "title": "check weather", "depends_on": []},
                    {"id": "step-3", "title": "summarise", "depends_on": ["step-1", "step-2"]},
                ],
            }
        )
        assert len(plan.steps) == 3
        assert plan.steps[2].depends_on == ["step-1", "step-2"]
        assert plan.steps[0].tool == "calendar.list_events"

    def test_tolerates_numeric_dependency_references(self) -> None:
        """Models often number steps rather than using the declared ids."""
        plan = Plan.from_dict(
            {
                "goal": "g",
                "steps": [
                    {"id": "a", "title": "one"},
                    {"id": "b", "title": "two", "depends_on": [1]},
                ],
            }
        )
        assert plan.steps[1].depends_on == ["a"]

    def test_tolerates_comma_separated_dependencies(self) -> None:
        plan = Plan.from_dict(
            {
                "goal": "g",
                "steps": [
                    {"id": "a", "title": "one"},
                    {"id": "b", "title": "two", "depends_on": "a"},
                ],
            }
        )
        assert plan.steps[1].depends_on == ["a"]

    def test_tolerates_bare_string_steps(self) -> None:
        plan = Plan.from_dict({"goal": "g", "steps": ["do the thing", "do another"]})
        assert [s.title for s in plan.steps] == ["do the thing", "do another"]

    def test_self_dependency_is_dropped(self) -> None:
        plan = Plan.from_dict(
            {"goal": "g", "steps": [{"id": "a", "title": "one", "depends_on": ["a"]}]}
        )
        assert plan.steps[0].depends_on == []

    def test_rejects_empty_steps(self) -> None:
        with pytest.raises(PlanValidationError, match="non-empty"):
            Plan.from_dict({"goal": "g", "steps": []})

    def test_respects_max_steps(self) -> None:
        payload = {"goal": "g", "steps": [{"title": f"s{i}"} for i in range(30)]}
        assert len(Plan.from_dict(payload, max_steps=5).steps) == 5


class TestComplexityHeuristic:
    @pytest.mark.parametrize(
        "goal",
        ["what time is it?", "open spotify", "read notes.txt"],
    )
    def test_simple_requests_score_low(self, goal: str) -> None:
        assert Planner.estimate_complexity(goal) < 2

    @pytest.mark.parametrize(
        "goal",
        [
            "read my calendar, then check the weather and build me a schedule",
            "organise my downloads and then email me a summary",
            "research the topic, compare the options and write it up",
        ],
    )
    def test_multi_step_requests_score_high(self, goal: str) -> None:
        assert Planner.estimate_complexity(goal) >= 2

    def test_mode_never_skips_planning(self, router) -> None:
        from glaze.config.schema import PlannerConfig

        planner = Planner(router, PlannerConfig(mode="never"))
        assert not planner.should_plan("do a and then b and then c")

    def test_mode_always_forces_planning(self, router) -> None:
        from glaze.config.schema import PlannerConfig

        planner = Planner(router, PlannerConfig(mode="always"))
        assert planner.should_plan("hi")


class TestPlanner:
    async def test_builds_a_plan_from_model_json(self, router, scripted) -> None:
        scripted.push(
            '{"goal": "tidy up", "reasoning": "two steps", '
            '"steps": [{"id": "s1", "title": "list files"}, '
            '{"id": "s2", "title": "move files", "depends_on": ["s1"]}]}'
        )
        plan = await Planner(router).plan("tidy my downloads")
        assert len(plan.steps) == 2
        assert plan.steps[1].depends_on == ["s1"]

    async def test_falls_back_to_a_single_step_on_bad_json(self, router, scripted) -> None:
        """A degraded plan still lets the loop work; an exception ends the request."""
        scripted.push("I'm afraid I can't do that", "still not json", "nope")
        plan = await Planner(router).plan("do something")
        assert len(plan.steps) == 1
        assert plan.goal == "do something"

    async def test_replan_increments_revision_and_records_the_failure(
        self, router, scripted
    ) -> None:
        original = Plan(goal="g", steps=[PlanStep(title="a", id="a")])
        original.step("a").mark_failed("permission denied")
        scripted.push('{"goal": "g", "steps": [{"id": "b", "title": "different approach"}]}')
        revised = await Planner(router).replan(original, failure="permission denied")
        assert revised.revision == 1
        assert revised.metadata["previous_plan"] == original.id
        assert revised.steps[0].title == "different approach"


class TestScheduler:
    async def test_runs_steps_in_dependency_order(self) -> None:
        order: list[str] = []

        async def execute(step: PlanStep, plan: Plan) -> tuple[bool, str]:
            order.append(step.id)
            return True, "ok"

        plan = Plan(
            goal="g",
            steps=[
                PlanStep(title="c", id="c", depends_on=["b"]),
                PlanStep(title="a", id="a"),
                PlanStep(title="b", id="b", depends_on=["a"]),
            ],
        )
        report = await PlanScheduler(execute).run(plan)
        assert order == ["a", "b", "c"]
        assert report.succeeded and report.completed == 3

    async def test_independent_steps_run_in_parallel(self) -> None:
        active = 0
        peak = 0

        async def execute(step: PlanStep, plan: Plan) -> tuple[bool, str]:
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.02)
            active -= 1
            return True, "ok"

        plan = Plan(goal="g", steps=[PlanStep(title=f"s{i}", id=f"s{i}") for i in range(3)])
        await PlanScheduler(execute, max_parallel=3).run(plan)
        assert peak > 1

    async def test_failed_step_is_retried_then_marked_failed(self) -> None:
        attempts: list[str] = []

        async def execute(step: PlanStep, plan: Plan) -> tuple[bool, str]:
            attempts.append(step.id)
            return False, "always fails"

        step = PlanStep(title="a", id="a", max_attempts=2)
        report = await PlanScheduler(execute).run(Plan(goal="g", steps=[step]))
        assert len(attempts) == 2
        assert step.status is TaskStatus.FAILED
        assert not report.succeeded

    async def test_dependents_of_a_failed_step_are_skipped(self) -> None:
        async def execute(step: PlanStep, plan: Plan) -> tuple[bool, str]:
            return (step.id != "a"), "boom" if step.id == "a" else "ok"

        plan = Plan(
            goal="g",
            steps=[
                PlanStep(title="a", id="a", max_attempts=1),
                PlanStep(title="b", id="b", depends_on=["a"]),
                PlanStep(title="c", id="c"),
            ],
        )
        report = await PlanScheduler(execute).run(plan)
        assert plan.step("b").status is TaskStatus.SKIPPED
        assert plan.step("c").status is TaskStatus.SUCCEEDED
        assert report.failed == 1 and report.skipped == 1

    async def test_exceptions_are_captured_not_propagated(self) -> None:
        async def execute(step: PlanStep, plan: Plan) -> tuple[bool, str]:
            raise RuntimeError("kaboom")

        plan = Plan(goal="g", steps=[PlanStep(title="a", id="a", max_attempts=1)])
        report = await PlanScheduler(execute).run(plan)
        assert not report.succeeded
        assert "kaboom" in plan.step("a").error

    async def test_cancellation_stops_the_plan(self) -> None:
        from glaze.core.utils.asyncio_utils import CancellationToken

        token = CancellationToken()
        token.cancel("stop")

        async def execute(step: PlanStep, plan: Plan) -> tuple[bool, str]:  # pragma: no cover
            return True, "should not run"

        plan = Plan(goal="g", steps=[PlanStep(title="a", id="a")])
        await PlanScheduler(execute).run(plan, cancellation=token)
        assert plan.step("a").status is TaskStatus.CANCELLED


class TestReflector:
    async def test_repeated_failures_trigger_replanning_without_a_model_call(
        self, router, scripted
    ) -> None:
        reflection = await Reflector(router).reflect(
            "goal", observation="failed again", consecutive_failures=3
        )
        assert reflection.next_action is NextAction.REPLAN
        assert scripted.requests == []  # decided structurally, no tokens spent

    async def test_parses_the_model_decision(self, router, scripted) -> None:
        scripted.push('{"assessment": "done", "next_action": "finish", "reason": "answered"}')
        reflection = await Reflector(router).reflect("goal", observation="the answer is 42")
        assert reflection.should_finish

    async def test_unparsable_response_continues(self, router, scripted) -> None:
        scripted.push("no idea", "still no idea")
        reflection = await Reflector(router).reflect("goal", observation="x")
        assert reflection.next_action is NextAction.CONTINUE

    async def test_disabled_reflector_always_continues(self, router) -> None:
        reflection = await Reflector(router, enabled=False).reflect("g", observation="x")
        assert reflection.next_action is NextAction.CONTINUE


class TestAgentLoop:
    async def test_direct_answer_without_tools(
        self, agent: Agent, scripted: ScriptedProvider
    ) -> None:
        scripted.push("The answer is 42.")
        state = await agent.run("what is the answer?")
        assert state.status is TaskStatus.SUCCEEDED
        assert state.answer == "The answer is 42."
        assert state.tool_calls == []

    async def test_tool_call_then_answer(
        self, agent: Agent, scripted: ScriptedProvider, registry: ToolRegistry
    ) -> None:
        registry.register(EchoTool(), skill="t")
        scripted.push(
            ToolCall("t.echo", {"text": "hello from the tool"}),
            "The tool said: hello from the tool",
        )
        state = await agent.run("use the echo tool")
        assert state.tools_used == ["t.echo"]
        assert "hello from the tool" in state.answer

    async def test_tool_failure_is_fed_back_as_an_observation(
        self, agent: Agent, scripted: ScriptedProvider, registry: ToolRegistry
    ) -> None:
        registry.register(FailingTool(), skill="t")
        registry.register(EchoTool(), skill="t")
        scripted.push(
            ToolCall("t.boom", {}),
            ToolCall("t.echo", {"text": "recovered"}),
            "I recovered after the failure.",
        )
        state = await agent.run("try something that breaks")
        assert state.tools_used == ["t.boom", "t.echo"]
        assert state.status is TaskStatus.SUCCEEDED

    async def test_unknown_tool_does_not_kill_the_run(
        self, agent: Agent, scripted: ScriptedProvider
    ) -> None:
        scripted.push(ToolCall("nope.ghost", {}), "I could not find that tool.")
        state = await agent.run("use a nonexistent tool")
        assert state.status is TaskStatus.SUCCEEDED
        assert not state.tool_calls[0].ok

    async def test_iteration_budget_is_enforced(
        self, agent: Agent, scripted: ScriptedProvider, registry: ToolRegistry, config
    ) -> None:
        """A model that only ever calls tools must still terminate."""
        registry.register(EchoTool(), skill="t")
        config.agent.max_iterations = 3
        for _ in range(20):
            scripted.push(ToolCall("t.echo", {"text": "again"}))
        state = await agent.run("loop forever")
        assert state.iterations <= 3
        assert state.status is TaskStatus.FAILED

    async def test_consecutive_failures_stop_the_run(
        self, agent: Agent, scripted: ScriptedProvider, registry: ToolRegistry, config
    ) -> None:
        registry.register(FailingTool(), skill="t")
        config.agent.max_consecutive_errors = 2
        for _ in range(10):
            scripted.push(ToolCall("t.boom", {}))
        state = await agent.run("keep failing")
        assert state.status is TaskStatus.FAILED
        assert len(state.tool_calls) <= 3

    async def test_parallel_tool_calls_in_one_turn(
        self, agent: Agent, scripted: ScriptedProvider, registry: ToolRegistry
    ) -> None:
        registry.register(EchoTool(), skill="t")
        scripted.push(
            [ToolCall("t.echo", {"text": "a"}), ToolCall("t.echo", {"text": "b"})],
            "Both tools ran.",
        )
        state = await agent.run("do two things")
        assert len(state.tool_calls) == 2

    async def test_streaming_yields_text(
        self, agent: Agent, scripted: ScriptedProvider, config
    ) -> None:
        config.agent.stream_responses = True
        scripted.push("Streaming works nicely.")
        chunks = [chunk async for chunk in agent.stream("say something")]
        assert "".join(chunks).strip().startswith("Streaming works")

    async def test_cancellation_stops_the_run(
        self, agent: Agent, scripted: ScriptedProvider, registry: ToolRegistry
    ) -> None:
        from conftest import SlowTool

        registry.register(SlowTool(), skill="t")
        scripted.push(ToolCall("t.slow", {}), "done")

        async def cancel_soon() -> None:
            await asyncio.sleep(0.02)
            agent.cancel("user pressed stop")

        asyncio.create_task(cancel_soon())
        state = await agent.run("start something slow")
        assert state.status in (TaskStatus.CANCELLED, TaskStatus.FAILED)

    async def test_empty_goal_asks_for_clarification(self, agent: Agent) -> None:
        state = await agent.run("   ")
        assert "didn't catch" in state.answer

    async def test_episode_is_recorded(
        self, agent: Agent, scripted: ScriptedProvider, memory
    ) -> None:
        scripted.push("All done.")
        await agent.run("do a memorable thing")
        from glaze.memory.base import MemoryKind

        episodes = await memory.store.list(kind=MemoryKind.EPISODE)
        assert episodes and "do a memorable thing" in episodes[0].content

    async def test_memory_context_reaches_the_prompt(
        self, agent: Agent, scripted: ScriptedProvider, memory
    ) -> None:
        await memory.set_preference("browser", "Firefox")
        scripted.push("Noted.")
        await agent.run("which browser should I use?")
        system = scripted.requests[0].messages[0].content
        assert "Firefox" in system

    async def test_events_are_published(
        self, agent: Agent, scripted: ScriptedProvider, events
    ) -> None:
        seen: list[str] = []
        events.subscribe("agent.*", lambda e: seen.append(e.name))
        scripted.push("done")
        await agent.run("something")
        assert "agent.started" in seen and "agent.finished" in seen

    async def test_planned_run_executes_every_step(
        self, agent: Agent, scripted: ScriptedProvider, registry: ToolRegistry, config
    ) -> None:
        registry.register(EchoTool(), skill="t")
        config.agent.planner.mode = "always"
        scripted.push(
            # 1. the plan
            '{"goal": "two things", "steps": ['
            '{"id": "s1", "title": "first"}, {"id": "s2", "title": "second"}]}',
            # 2. step one
            ToolCall("t.echo", {"text": "step one done"}),
            # 3. step two
            ToolCall("t.echo", {"text": "step two done"}),
            # 4. the final answer
            "Both steps completed.",
        )
        state = await agent.run("do two separate things")
        assert state.plan is not None
        assert len(state.plan.steps) == 2
        assert all(s.status is TaskStatus.SUCCEEDED for s in state.plan.steps)
        assert state.status is TaskStatus.SUCCEEDED
