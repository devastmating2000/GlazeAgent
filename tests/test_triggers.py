"""The trigger engine: initiative, and the rules that keep it quiet.

Most of these tests are about *not* speaking. That is the point — the hard part
of proactivity is not noticing things, it is deciding that most of what you
noticed is not worth interrupting for.
"""

from __future__ import annotations

from datetime import datetime, time, timedelta

import pytest

from glaze.core.errors import ToolExecutionError
from glaze.core.events import EventBus
from glaze.core.types import utc_now
from glaze.runtime.triggers import (
    DISMISSALS_BEFORE_DISABLE,
    QuietHours,
    Suggestion,
    Trigger,
    TriggerEngine,
    Urgency,
    default_triggers,
)
from glaze.skills.builtin.suggestions import SKILL
from glaze.skills.context import SkillContext
from glaze.tools.base import ToolContext


def engine(**kwargs) -> TriggerEngine:
    kwargs.setdefault("quiet_hours", QuietHours(enabled=False))
    kwargs.setdefault("min_gap", timedelta(0))
    return TriggerEngine(**kwargs)


def always(name: str = "test", **kwargs) -> Trigger:
    kwargs.setdefault("say", "something happened")
    kwargs.setdefault("cooldown", timedelta(0))
    return Trigger(name=name, **kwargs)


async def tools():
    await SKILL.setup(SkillContext())
    return {tool.name: tool for tool in SKILL.build_tools()}


# --------------------------------------------------------------------------- #
# Firing
# --------------------------------------------------------------------------- #
class TestFiring:
    async def test_a_trigger_produces_a_suggestion(self):
        eng = engine()
        trigger = eng.add(always())
        suggestion = await eng.consider(trigger, {})
        assert suggestion is not None
        assert suggestion.text == "something happened"
        assert eng.pending == [suggestion]

    async def test_a_predicate_that_is_false_says_nothing(self):
        eng = engine()
        trigger = eng.add(always(when=lambda ctx: ctx.get("ready", False)))
        assert await eng.consider(trigger, {"ready": False}) is None
        assert eng.pending == []

    async def test_the_message_can_be_computed_from_context(self):
        eng = engine()
        trigger = eng.add(always(say=lambda ctx: f"disk at {ctx['free']}%"))
        suggestion = await eng.consider(trigger, {"free": 4})
        assert suggestion.text == "disk at 4%"

    async def test_an_empty_message_is_not_a_suggestion(self):
        eng = engine()
        trigger = eng.add(always(say=lambda ctx: "   "))
        assert await eng.consider(trigger, {}) is None

    async def test_a_broken_predicate_does_not_stop_the_engine(self):
        eng = engine()
        broken = eng.add(always("broken", when=lambda ctx: 1 / 0))
        working = eng.add(always("working"))
        assert await eng.consider(broken, {}) is None
        assert await eng.consider(working, {}) is not None

    async def test_a_broken_renderer_does_not_stop_the_engine(self):
        eng = engine()
        trigger = eng.add(always(say=lambda ctx: ctx["missing"]))
        assert await eng.consider(trigger, {}) is None

    async def test_an_async_predicate_works(self):
        async def ready(ctx):
            return True

        eng = engine()
        trigger = eng.add(always(when=ready))
        assert await eng.consider(trigger, {}) is not None

    async def test_events_reach_matching_triggers_only(self):
        bus = EventBus()
        eng = engine(events=bus)
        eng.add(always("jobs", on="job.*"))
        eng.add(always("tools", on="tool.*"))
        await eng.on_event(_event("job.failed", {"job": "index"}))
        assert [s.trigger for s in eng.pending] == ["jobs"]

    async def test_the_sweep_only_runs_stateful_triggers(self):
        eng = engine()
        eng.add(always("evented", on="job.*"))
        eng.add(always("swept"))
        eng.context_provider = lambda: {"x": 1}
        raised = await eng.sweep()
        assert [s.trigger for s in raised] == ["swept"]


# --------------------------------------------------------------------------- #
# Staying quiet
# --------------------------------------------------------------------------- #
class TestSilence:
    async def test_cooldown_stops_a_second_firing(self):
        eng = engine()
        trigger = eng.add(always(cooldown=timedelta(hours=1)))
        assert await eng.consider(trigger, {}) is not None
        assert await eng.consider(trigger, {}) is None

    async def test_a_disabled_trigger_never_fires(self):
        eng = engine()
        trigger = eng.add(always(enabled=False))
        assert await eng.consider(trigger, {}) is None

    async def test_quiet_hours_silence_everything_including_urgent(self):
        eng = engine(quiet_hours=QuietHours(start=time(0, 0), end=time(23, 59)))
        trigger = eng.add(always(urgency=Urgency.URGENT))
        assert await eng.consider(trigger, {}) is None

    def test_quiet_hours_wrap_midnight(self):
        window = QuietHours(start=time(22, 0), end=time(8, 0))
        assert window.active(datetime(2026, 1, 1, 23, 30))
        assert window.active(datetime(2026, 1, 1, 3, 0))
        assert not window.active(datetime(2026, 1, 1, 12, 0))

    def test_a_daytime_window_does_not_wrap(self):
        window = QuietHours(start=time(9, 0), end=time(17, 0))
        assert window.active(datetime(2026, 1, 1, 12, 0))
        assert not window.active(datetime(2026, 1, 1, 20, 0))

    async def test_the_rate_limit_holds_back_non_urgent_suggestions(self):
        eng = engine(min_gap=timedelta(hours=1))
        first = eng.add(always("first"))
        second = eng.add(always("second"))
        assert await eng.consider(first, {}) is not None
        assert await eng.consider(second, {}) is None

    async def test_urgency_buys_past_the_rate_limit(self):
        eng = engine(min_gap=timedelta(hours=1))
        eng.add(always("first"))
        urgent = eng.add(always("urgent", urgency=Urgency.URGENT))
        await eng.consider(eng.get("first"), {})
        assert await eng.consider(urgent, {}) is not None

    async def test_the_pending_queue_is_capped(self):
        eng = engine(max_pending=2)
        for index in range(4):
            eng.add(always(f"t{index}"))
        for trigger in eng.triggers:
            await eng.consider(trigger, {})
        assert len(eng.pending) == 2

    async def test_may_speak_explains_why_not(self):
        eng = engine(quiet_hours=QuietHours(start=time(0, 0), end=time(23, 59)))
        allowed, reason = eng.may_speak(Urgency.NOTABLE)
        assert not allowed and reason == "quiet hours"


# --------------------------------------------------------------------------- #
# Accepting and dismissing
# --------------------------------------------------------------------------- #
class TestFeedback:
    async def test_accepting_returns_what_to_run(self):
        eng = engine()
        trigger = eng.add(always(prompt="clean up the logs"))
        suggestion = await eng.consider(trigger, {})
        accepted = eng.accept(suggestion.id)
        assert accepted.prompt == "clean up the logs"
        assert eng.pending == []

    async def test_dismissing_suppresses_the_trigger(self):
        eng = engine()
        trigger = eng.add(always())
        suggestion = await eng.consider(trigger, {})
        assert eng.dismiss(suggestion.id)
        assert trigger.suppressed_until is not None
        assert not trigger.ready()

    async def test_repeated_dismissal_disables_the_trigger(self):
        eng = engine()
        trigger = eng.add(always())
        for _ in range(DISMISSALS_BEFORE_DISABLE):
            trigger.suppressed_until = None
            suggestion = await eng.consider(trigger, {})
            eng.dismiss(suggestion.id)
        assert not trigger.enabled

    async def test_accepting_forgives_earlier_dismissals(self):
        eng = engine()
        trigger = eng.add(always())
        trigger.dismissals = 2
        trigger.suppressed_until = utc_now() - timedelta(days=1)
        suggestion = await eng.consider(trigger, {})
        eng.accept(suggestion.id)
        assert trigger.dismissals == 0
        assert trigger.suppressed_until is None

    async def test_dismissing_an_unknown_suggestion(self):
        assert not engine().dismiss("sug_nope")

    async def test_accepting_an_unknown_suggestion(self):
        assert engine().accept("sug_nope") is None

    async def test_take_clears_the_queue(self):
        eng = engine()
        eng.add(always())
        await eng.consider(eng.get("test"), {})
        assert len(eng.take()) == 1
        assert eng.pending == []

    async def test_take_can_collect_only_the_urgent_ones(self):
        eng = engine()
        calm = eng.add(always("calm"))
        loud = eng.add(always("loud", urgency=Urgency.URGENT))
        await eng.consider(calm, {})
        await eng.consider(loud, {})
        taken = eng.take(urgent_only=True)
        assert [s.trigger for s in taken] == ["loud"]
        assert [s.trigger for s in eng.pending] == ["calm"]


# --------------------------------------------------------------------------- #
# The shipped rules
# --------------------------------------------------------------------------- #
class TestDefaultTriggers:
    def test_each_one_is_documented(self):
        for trigger in default_triggers():
            assert trigger.name and trigger.description
            assert len(trigger.description) > 20, trigger.name

    def test_names_are_unique(self):
        names = [trigger.name for trigger in default_triggers()]
        assert len(names) == len(set(names))

    async def test_a_failed_job_is_reported(self):
        eng = engine()
        eng.extend(default_triggers())
        await eng.on_event(_event("job.failed", {"job": "reindex", "error": "disk full"}))
        assert "reindex" in eng.pending[0].text

    async def test_a_successful_tool_call_is_not_reported(self):
        eng = engine()
        eng.extend(default_triggers())
        await eng.on_event(_event("tool.finished", {"tool": "fs.read", "ok": True}))
        assert eng.pending == []

    async def test_a_failing_tool_is_reported(self):
        eng = engine()
        eng.extend(default_triggers())
        await eng.on_event(_event("tool.finished", {"tool": "fs.read", "ok": False, "error": "denied"}))
        assert "fs.read" in eng.pending[0].text

    async def test_a_full_disk_is_urgent(self):
        eng = engine()
        eng.extend(default_triggers())
        eng.context_provider = lambda: {"disk_free_percent": 3}
        raised = await eng.sweep()
        disk = next(s for s in raised if s.trigger == "disk_almost_full")
        assert disk.urgency is Urgency.URGENT

    async def test_plenty_of_disk_says_nothing(self):
        eng = engine()
        eng.extend(default_triggers())
        eng.context_provider = lambda: {"disk_free_percent": 60}
        assert not [s for s in await eng.sweep() if s.trigger == "disk_almost_full"]

    async def test_a_charging_low_battery_is_not_a_problem(self):
        eng = engine()
        eng.extend(default_triggers())
        eng.context_provider = lambda: {"battery_percent": 5, "plugged_in": True}
        assert not [s for s in await eng.sweep() if s.trigger == "battery_critical"]

    async def test_a_missing_context_key_does_not_fire(self):
        """The sweep runs with whatever the provider could gather, which may be nothing."""
        eng = engine()
        eng.extend(default_triggers())
        eng.context_provider = dict
        assert await eng.sweep() == []


# --------------------------------------------------------------------------- #
# Service lifecycle
# --------------------------------------------------------------------------- #
class TestService:
    async def test_start_subscribes_and_stop_detaches(self):
        bus = EventBus()
        eng = engine(events=bus, sweep_interval=3600)
        eng.add(always("jobs", on="job.*"))
        await eng.start()
        await bus.emit("job.failed", source="test", job="x")
        assert len(eng.pending) == 1
        await eng.stop()
        eng.take()
        await bus.emit("job.failed", source="test", job="y")
        assert eng.pending == []

    async def test_a_suggestion_is_published_as_an_event(self):
        bus = EventBus()
        eng = engine(events=bus)
        seen = []
        bus.subscribe("trigger.suggestion", lambda event: seen.append(event))
        eng.add(always())
        await eng.consider(eng.get("test"), {})
        assert seen and seen[0].payload["trigger"] == "test"


# --------------------------------------------------------------------------- #
# The skill
# --------------------------------------------------------------------------- #
class TestSuggestionsSkill:
    async def test_listing_without_an_engine_explains(self):
        registry = await tools()
        with pytest.raises(ToolExecutionError, match=r"triggers\.enabled"):
            await registry["list"].execute(registry["list"].args_model(), ToolContext())

    async def test_listing_when_there_is_nothing(self):
        registry = await tools()
        result = await registry["list"].execute(
            registry["list"].args_model(), ToolContext(triggers=engine())
        )
        assert result["count"] == 0
        assert "Nothing to mention" in result["summary"]

    async def test_accept_returns_the_prompt(self):
        eng = engine()
        eng.add(always(prompt="tidy the downloads folder"))
        suggestion = await eng.consider(eng.get("test"), {})
        registry = await tools()
        result = await registry["accept"].execute(
            registry["accept"].Args(id=suggestion.id), ToolContext(triggers=eng)
        )
        assert result["prompt"] == "tidy the downloads folder"

    async def test_accepting_an_unknown_id(self):
        registry = await tools()
        with pytest.raises(ToolExecutionError, match="no pending suggestion"):
            await registry["accept"].execute(
                registry["accept"].Args(id="sug_x"), ToolContext(triggers=engine())
            )

    async def test_dismiss(self):
        eng = engine()
        eng.add(always())
        suggestion = await eng.consider(eng.get("test"), {})
        registry = await tools()
        message = await registry["dismiss"].execute(
            registry["dismiss"].Args(id=suggestion.id), ToolContext(triggers=eng)
        )
        assert "not raise that again" in message

    async def test_rules_can_be_switched_off_and_on(self):
        eng = engine()
        eng.extend(default_triggers())
        registry = await tools()
        ctx = ToolContext(triggers=eng)
        await registry["rules"].execute(
            registry["rules"].Args(disable="job_finished"), ctx
        )
        assert not eng.get("job_finished").enabled
        await registry["rules"].execute(registry["rules"].Args(enable="job_finished"), ctx)
        assert eng.get("job_finished").enabled

    async def test_an_unknown_rule_is_reported(self):
        registry = await tools()
        with pytest.raises(ToolExecutionError, match="no rule named"):
            await registry["rules"].execute(
                registry["rules"].Args(disable="nope"), ToolContext(triggers=engine())
            )

    async def test_every_tool_is_safe_and_needs_no_permission(self):
        for tool in (await tools()).values():
            assert not tool.permissions, tool.name
            assert tool.risk.name in {"SAFE", "LOW"}, tool.name
            assert len(tool.description) > 20


class TestRendering:
    def test_a_suggestion_with_a_prompt_offers_it(self):
        rendered = Suggestion(text="Disk is full", trigger="t", prompt="clear the cache").render()
        assert "say yes and I'll clear the cache" in rendered

    def test_a_suggestion_without_a_prompt_is_just_the_text(self):
        assert Suggestion(text="Build finished", trigger="t").render() == "Build finished"


def _event(name: str, payload: dict):
    class _E:
        pass

    event = _E()
    event.name = name
    event.payload = payload
    return event
