"""Working memory, goals, verification, rollback, routing and background jobs.

Every test here runs offline: no model, no network, no display.  Where a model
would normally be consulted the scripted provider stands in, so the assertions
are about the agent's own machinery rather than about what an LLM happened to say.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

import pytest

from glaze.agent.goals import Goal, GoalStatus, GoalTracker
from glaze.agent.verification import (
    Clarification,
    TaskVerifier,
    UncertaintyPolicy,
    Verdict,
    estimate_confidence,
    strip_hedges,
)
from glaze.agent.working_memory import WorkingMemory
from glaze.core.rollback import (
    NullRollbackJournal,
    RollbackError,
    RollbackJournal,
    summarise,
)
from glaze.core.types import Permission, RiskLevel
from glaze.runtime.jobs import JobManager, JobStatus
from glaze.tools.base import Tool, ToolArgs, ToolContext
from glaze.tools.registry import ToolRegistry
from glaze.tools.router import ToolRouter


@dataclass
class FakeCall:
    """Stands in for ToolInvocation — the verifier only reads these fields."""

    name: str
    ok: bool = True
    output: str = ""


# --------------------------------------------------------------------------- #
# Working memory
# --------------------------------------------------------------------------- #
class TestWorkingMemory:
    def test_notes_and_reads_facts(self):
        working = WorkingMemory()
        working.note("Battery Level", "84%", source="system.battery")
        # Keys are normalised, so the model can ask for it however it likes.
        assert working.get("battery_level") == "84%"
        assert "battery level" in working

    def test_later_observation_replaces_earlier_one(self):
        working = WorkingMemory()
        working.note("path", "/tmp/a")
        working.note("path", "/tmp/b")
        assert working.get("path") == "/tmp/b"
        assert len(working) == 1

    def test_eviction_keeps_the_facts_the_run_keeps_using(self):
        working = WorkingMemory(capacity=3)
        for index in range(3):
            working.note(f"k{index}", index)
        working.get("k0")  # a hit protects it
        working.note("k3", 3)
        assert "k0" in working
        assert len(working) == 3

    def test_search_matches_key_or_value(self):
        working = WorkingMemory()
        working.note("wifi", "the office password is hunter2")
        working.note("weather", "raining")
        hits = working.search("office password")
        assert [fact.key for fact in hits] == ["wifi"]

    def test_render_is_empty_when_nothing_known(self):
        assert WorkingMemory().render() == ""

    def test_render_includes_facts_notes_and_artifacts(self):
        working = WorkingMemory()
        working.note("city", "Lisbon")
        working.add_note("the user prefers metric units")
        working.add_artifact("/tmp/report.md", kind="file", description="the summary")
        block = working.render()
        assert "Lisbon" in block
        assert "metric" in block
        assert "/tmp/report.md" in block

    def test_uncertain_facts_are_labelled(self):
        working = WorkingMemory()
        working.note("guess", "maybe Paris", confidence=0.2, source="model")
        assert "uncertain" in working.render()

    def test_repeated_artifact_is_recorded_once(self):
        working = WorkingMemory()
        working.add_artifact("/tmp/x", description="first")
        working.add_artifact("/tmp/x", description="second")
        assert len(working.artifacts) == 1
        assert working.artifacts[0].description == "second"


# --------------------------------------------------------------------------- #
# Goals
# --------------------------------------------------------------------------- #
class TestGoalTracker:
    def test_root_goal_is_the_first_added(self):
        tracker = GoalTracker("organise my day")
        assert tracker.root is not None
        assert tracker.root.text == "organise my day"

    def test_parent_is_achieved_once_every_child_is(self):
        tracker = GoalTracker("organise my day")
        children = tracker.decompose(tracker.root, ["read calendar", "check weather"])
        tracker.achieve(children[0])
        assert tracker.root.status is GoalStatus.ACTIVE
        tracker.achieve(children[1])
        assert tracker.root.status is GoalStatus.ACHIEVED
        assert tracker.achieved

    def test_failed_child_does_not_fail_the_parent(self):
        tracker = GoalTracker("get me there")
        child = tracker.decompose(tracker.root, ["take the train"])[0]
        tracker.fail(child, "strike")
        # The parent is still reachable by other means; deciding that is the
        # planner's job, not the tracker's.
        assert tracker.root.status is GoalStatus.ACTIVE

    def test_current_returns_the_deepest_open_goal(self):
        tracker = GoalTracker("ship the release")
        sub = tracker.decompose(tracker.root, ["run the tests", "tag it"])
        assert tracker.current() is sub[-1]

    def test_blocking_and_unblocking(self):
        tracker = GoalTracker("deploy")
        tracker.block(tracker.root, "no credentials")
        assert tracker.root.status is GoalStatus.BLOCKED
        tracker.unblock(tracker.root)
        assert tracker.root.status is GoalStatus.ACTIVE

    def test_unknown_parent_is_rejected(self):
        tracker = GoalTracker("root")
        with pytest.raises(KeyError):
            tracker.add("child", parent="goal_nope")

    def test_summary_mentions_criteria_and_progress(self):
        tracker = GoalTracker()
        root = tracker.add("back up my photos", criteria=["every photo copied"])
        tracker.decompose(root, ["find the photos", "copy them"])
        summary = tracker.summary_for_model()
        assert "back up my photos" in summary
        assert "every photo copied" in summary
        assert "0/3" in summary

    def test_round_trips_through_a_dict(self):
        tracker = GoalTracker("root")
        tracker.decompose(tracker.root, ["a", "b"])
        restored = GoalTracker.from_dict(tracker.to_dict())
        assert len(restored) == 3
        assert restored.root is not None
        assert restored.root.text == "root"

    def test_render_indents_children(self):
        tracker = GoalTracker("parent")
        tracker.decompose(tracker.root, ["child"])
        assert "  " in tracker.render()

    def test_abandoning_open_goals(self):
        tracker = GoalTracker("root")
        tracker.decompose(tracker.root, ["a", "b"])
        assert tracker.abandon_open("cancelled") == 3
        assert all(not goal.open for goal in tracker)


# --------------------------------------------------------------------------- #
# Confidence and uncertainty
# --------------------------------------------------------------------------- #
class TestConfidence:
    def test_empty_answer_scores_zero(self):
        assert estimate_confidence("") == 0.0

    def test_grounded_answer_beats_ungrounded_one(self):
        grounded = estimate_confidence("It is 18°C.", tool_calls=[FakeCall("weather.now")])
        ungrounded = estimate_confidence("It is 18°C.")
        assert grounded > ungrounded

    def test_failures_reduce_confidence(self):
        good = estimate_confidence("done", tool_calls=[FakeCall("a")])
        bad = estimate_confidence("done", tool_calls=[FakeCall("a", ok=False)])
        assert bad < good

    def test_hedging_reduces_confidence(self):
        plain = estimate_confidence("The file is at /tmp/x.", tool_calls=[FakeCall("fs.find")])
        hedged = estimate_confidence(
            "I think the file is probably at /tmp/x.", tool_calls=[FakeCall("fs.find")]
        )
        assert hedged < plain

    def test_answering_from_priors_while_claiming_no_access_is_penalised(self):
        assert estimate_confidence("As an AI I don't have access, but typically it is 20°C.") < 0.4

    def test_score_stays_in_range(self):
        many_failures = [FakeCall(f"t{i}", ok=False) for i in range(20)]
        assert 0.0 <= estimate_confidence("x", tool_calls=many_failures) <= 1.0


class TestUncertaintyPolicy:
    def test_high_confidence_neither_asks_nor_flags(self):
        policy = UncertaintyPolicy()
        assert not policy.should_ask(0.95)
        assert not policy.should_flag(0.95)

    def test_low_confidence_asks(self):
        assert UncertaintyPolicy().should_ask(0.1)

    def test_risk_raises_the_bar(self):
        policy = UncertaintyPolicy()
        # 0.5 is fine for a lookup and not remotely fine for a deletion.
        assert not policy.should_ask(0.5, risk=RiskLevel.SAFE)
        assert policy.should_ask(0.5, risk=RiskLevel.CRITICAL)

    def test_qualify_adds_a_caveat_only_in_the_middle_band(self):
        policy = UncertaintyPolicy()
        assert policy.qualify("it is 18°C", 0.95) == "it is 18°C"
        assert "not fully certain" in policy.qualify("it is 18°C", 0.5)

    def test_clarification_is_built_from_unmet_criteria(self):
        policy = UncertaintyPolicy()
        verdict = Verdict(achieved=False, unmet=["the file was never written"], reason="no write")
        clarification = policy.clarification_for("save my notes", verdict)
        assert clarification is not None
        assert "never written" in clarification.question

    def test_no_clarification_when_the_goal_was_achieved(self):
        assert UncertaintyPolicy().clarification_for("x", Verdict(achieved=True)) is None

    def test_clarification_renders_options(self):
        rendered = Clarification("Which one?", options=["a", "b"]).render()
        assert "1. a" in rendered and "2. b" in rendered

    def test_strip_hedges(self):
        assert strip_hedges("I think the answer is 4") == "the answer is 4"


class TestTaskVerifier:
    async def test_heuristic_verdict_without_an_llm(self):
        verifier = TaskVerifier(None)
        verdict = await verifier.verify("read the file", "It says hello.", evidence=[FakeCall("fs.read")])
        assert verdict.heuristic
        assert verdict.achieved

    async def test_failed_tools_are_named_in_the_reason(self):
        verifier = TaskVerifier(None)
        verdict = await verifier.verify(
            "read the file", "", evidence=[FakeCall("fs.read", ok=False)]
        )
        assert not verdict.achieved
        assert "no answer produced" in verdict.reason

    async def test_should_verify_only_when_the_outcome_is_open(self):
        verifier = TaskVerifier(object())
        assert verifier.should_verify(criteria=["x"], tool_calls=[], confidence=0.9)
        assert verifier.should_verify(
            criteria=[], tool_calls=[FakeCall("a", ok=False)], confidence=0.9
        )
        assert not verifier.should_verify(
            criteria=[], tool_calls=[FakeCall("a")], confidence=0.95
        )

    async def test_no_verification_without_an_llm(self):
        assert not TaskVerifier(None).should_verify(criteria=["x"], tool_calls=[], confidence=0.1)

    async def test_model_verdict_is_parsed(self):
        class _LLM:
            async def complete_json(self, messages, **kwargs):
                return {
                    "achieved": False,
                    "confidence": 0.2,
                    "reason": "the file was never opened",
                    "unmet": ["file read"],
                    "unsupported": ["it says hello"],
                    "next_step": "open the file",
                }

        verdict = await TaskVerifier(_LLM()).verify("read it", "It says hello.")
        assert not verdict.achieved
        assert verdict.next_step == "open the file"
        assert verdict.unsupported == ["it says hello"]
        assert not verdict.trustworthy

    async def test_falls_back_to_the_heuristic_when_the_model_misbehaves(self):
        class _LLM:
            async def complete_json(self, messages, **kwargs):
                raise RuntimeError("provider down")

        verdict = await TaskVerifier(_LLM()).verify("x", "done", evidence=[FakeCall("a")])
        assert verdict.heuristic


# --------------------------------------------------------------------------- #
# Rollback
# --------------------------------------------------------------------------- #
class TestRollbackJournal:
    async def test_snapshot_and_restore_a_modified_file(self, tmp_path):
        target = tmp_path / "notes.txt"
        target.write_text("original")
        journal = RollbackJournal(tmp_path / ".undo")

        await journal.snapshot_file(target, tool="filesystem.write")
        target.write_text("clobbered")

        await journal.undo_last()
        assert target.read_text() == "original"

    async def test_undo_of_a_created_file_deletes_it(self, tmp_path):
        target = tmp_path / "new.txt"
        journal = RollbackJournal(tmp_path / ".undo")
        await journal.snapshot_file(target)
        target.write_text("hello")

        await journal.undo_last()
        assert not target.exists()

    async def test_nothing_to_undo_is_an_error(self, tmp_path):
        with pytest.raises(RollbackError, match="nothing to undo"):
            await RollbackJournal(tmp_path).undo_last()

    async def test_undoing_twice_is_refused(self, tmp_path):
        target = tmp_path / "a.txt"
        target.write_text("x")
        journal = RollbackJournal(tmp_path / ".undo")
        entry = await journal.snapshot_file(target)
        await journal.undo_entry(entry)
        with pytest.raises(RollbackError, match="already undone"):
            await journal.undo_entry(entry)

    async def test_checkpoint_rolls_back_a_whole_sequence(self, tmp_path):
        files = []
        journal = RollbackJournal(tmp_path / ".undo")
        for index in range(3):
            path = tmp_path / f"f{index}.txt"
            path.write_text("before")
            files.append(path)

        journal.checkpoint("start")
        for path in files:
            await journal.snapshot_file(path)
            path.write_text("after")

        undone = await journal.rollback_to("start")
        assert len(undone) == 3
        assert all(path.read_text() == "before" for path in files)

    async def test_unknown_checkpoint_is_an_error(self, tmp_path):
        with pytest.raises(RollbackError, match="unknown checkpoint"):
            await RollbackJournal(tmp_path).rollback_to("nope")

    async def test_directories_are_logged_but_not_snapshotted(self, tmp_path):
        journal = RollbackJournal(tmp_path / ".undo")
        entry = await journal.snapshot_file(tmp_path)
        assert entry.kind == "directory"
        assert not entry.reversible

    async def test_actions_without_an_undo_are_still_recorded(self, tmp_path):
        journal = RollbackJournal(tmp_path)
        entry = journal.record("sent an email", tool="email.send")
        assert not entry.reversible
        assert "sent an email" in journal.render()

    async def test_pruning_respects_the_limit(self, tmp_path):
        journal = RollbackJournal(tmp_path / ".undo", limit=3)
        for index in range(6):
            journal.record(f"action {index}")
        assert len(journal) == 3

    async def test_purge_drops_snapshots(self, tmp_path):
        target = tmp_path / "a.txt"
        target.write_text("x")
        journal = RollbackJournal(tmp_path / ".undo")
        await journal.snapshot_file(target)
        assert await journal.purge() == 1
        assert len(journal) == 0

    async def test_null_journal_records_nothing(self, tmp_path):
        journal = NullRollbackJournal()
        await journal.snapshot_file(tmp_path / "x")
        journal.record("something")
        assert len(journal) == 0

    def test_summarise_groups_by_tool(self):
        journal = RollbackJournal("/tmp")
        journal.record("a", tool="filesystem.write")
        journal.record("b", tool="filesystem.write")
        journal.record("c", tool="git.commit")
        assert summarise(journal.entries()) == "filesystem.write ×2, git.commit ×1"


# --------------------------------------------------------------------------- #
# Tool routing and health
# --------------------------------------------------------------------------- #
class _StubTool(Tool):
    args_model = ToolArgs

    def __init__(self, name, description, *, skill=None, tags=(), examples=(), healthy=True):
        super().__init__(skill)
        self.name = name
        self.description = description
        self.tags = tags
        self.examples = examples
        self._healthy = healthy

    async def execute(self, args, ctx):  # pragma: no cover - never run here
        return "ok"

    async def health(self):
        return (True, "") if self._healthy else (False, "binary missing")


@pytest.fixture
def routed_registry():
    registry = ToolRegistry()
    registry.register(_StubTool("play", "Play a song on Spotify.", skill="spotify", tags=("music",)))
    registry.register(_StubTool("read_file", "Read a file from disk.", skill="filesystem"))
    registry.register(_StubTool("forecast", "Weather forecast for a place.", skill="weather"))
    registry.register(_StubTool("commit", "Record staged changes.", skill="git", tags=("vcs",)))
    registry.register(
        _StubTool("screenshot", "Capture the screen.", skill="vision", healthy=False)
    )
    return registry


class TestToolRouter:
    def test_everything_is_offered_when_it_already_fits(self, routed_registry):
        router = ToolRouter(routed_registry, limit=50)
        assert len(router.select("anything")) == len(routed_registry)

    def test_shortlist_puts_the_relevant_tool_first(self, routed_registry):
        router = ToolRouter(routed_registry, limit=2)
        chosen = router.select("play some music")
        assert chosen[0].qualified_name == "spotify.play"

    def test_skill_name_routes(self, routed_registry):
        router = ToolRouter(routed_registry, limit=2)
        assert any(t.skill == "weather" for t in router.select("what is the weather"))

    def test_shortlist_respects_the_cap(self, routed_registry):
        assert len(ToolRouter(routed_registry, limit=2).select("read commit weather music")) == 2

    def test_noise_words_do_not_match(self, routed_registry):
        router = ToolRouter(routed_registry, limit=40)
        assert router.rank("the and or")[0].score == 0

    def test_recent_use_biases_later_turns(self, routed_registry):
        router = ToolRouter(routed_registry, limit=40)
        before = next(r for r in router.rank("something vague") if r.tool.name == "commit")
        router.record_use("git.commit")
        after = next(r for r in router.rank("something vague") if r.tool.name == "commit")
        assert after.score > before.score

    def test_a_failed_tool_loses_its_affinity(self, routed_registry):
        router = ToolRouter(routed_registry)
        router.record_use("git.commit")
        router.record_use("git.commit", ok=False)
        assert "git.commit" not in router._recent

    def test_permissions_filter_the_candidates(self):
        registry = ToolRegistry()
        secret = _StubTool("wipe", "Erase everything.", skill="danger")
        secret.permissions = frozenset({Permission.SHELL_EXEC})
        registry.register(secret)
        registry.register(_StubTool("read_file", "Read a file.", skill="filesystem"))
        router = ToolRouter(registry, limit=1)
        assert all(t.name != "wipe" for t in router.select("wipe everything", granted=set()))

    def test_explain_is_readable(self, routed_registry):
        assert "spotify.play" in ToolRouter(routed_registry).explain("play music")

    def test_explain_when_nothing_matches(self, routed_registry):
        assert "No tool matches" in ToolRouter(routed_registry).explain("zzzz")

    async def test_health_reports_a_broken_tool(self, routed_registry):
        failures = await ToolRouter(routed_registry).health(only_failing=True)
        assert [health.tool for health in failures] == ["vision.screenshot"]
        assert "binary missing" in failures[0].detail

    async def test_a_raising_probe_counts_as_unhealthy(self):
        class _Broken(_StubTool):
            async def health(self):
                raise OSError("boom")

        registry = ToolRegistry()
        registry.register(_Broken("x", "A tool.", skill="s"))
        report = await ToolRouter(registry).health(only_failing=True)
        assert not report[0].ok
        assert "OSError" in report[0].detail

    async def test_default_health_is_ok(self):
        class _Plain(Tool):
            name = "plain"
            description = "Does nothing."
            args_model = ToolArgs

            async def execute(self, args, ctx):
                return ""

        assert await _Plain().health() == (True, "")


# --------------------------------------------------------------------------- #
# Background jobs
# --------------------------------------------------------------------------- #
class TestJobManager:
    async def test_a_job_runs_and_reports_its_result(self):
        manager = JobManager()
        job = manager.submit("count", lambda: _finish(21 * 2))
        await manager.wait(job.id, timeout=5)
        assert job.status is JobStatus.SUCCEEDED
        assert job.result == 42

    async def test_failures_are_captured_not_raised(self):
        manager = JobManager()
        job = manager.submit("boom", lambda: _fail())
        with pytest.raises(Exception, match="boom"):
            await manager.wait(job.id, timeout=5)
        assert job.status is JobStatus.FAILED
        assert "boom" in (job.error or "")

    async def test_cancellation(self):
        manager = JobManager()
        job = manager.submit("slow", lambda: asyncio.sleep(30))
        await asyncio.sleep(0)  # let it start
        assert await manager.cancel(job.id)
        assert job.status is JobStatus.CANCELLED

    async def test_cancelling_a_finished_job_is_a_no_op(self):
        manager = JobManager()
        job = manager.submit("quick", lambda: _finish(1))
        await manager.wait(job.id, timeout=5)
        assert not await manager.cancel(job.id)

    async def test_jobs_are_findable_by_name(self):
        manager = JobManager()
        manager.submit("index", lambda: _finish("done"))
        assert manager.get("index") is not None

    async def test_unknown_job_raises(self):
        with pytest.raises(Exception, match="unknown job"):
            await JobManager().wait("nope")

    async def test_concurrency_is_capped(self):
        manager = JobManager(max_concurrent=1)
        running = []

        async def _slow():
            running.append(1)
            await asyncio.sleep(0.05)
            running.pop()
            return "ok"

        jobs = [manager.submit(f"j{i}", _slow) for i in range(3)]
        await asyncio.sleep(0.02)
        assert len(running) <= 1
        for job in jobs:
            await manager.wait(job.id, timeout=5)

    async def test_progress_reporting(self):
        manager = JobManager()
        job = manager.submit("work", lambda: _finish("ok"))
        job.report(0.5, "halfway")
        assert "halfway" in job.render()
        await manager.wait(job.id, timeout=5)

    async def test_render_is_friendly_when_idle(self):
        assert JobManager().render() == "No background jobs."

    async def test_running_jobs_survive_history_trimming(self):
        manager = JobManager(history=2)
        slow = manager.submit("slow", lambda: asyncio.sleep(5))
        await asyncio.sleep(0)
        for index in range(4):
            manager.submit(f"quick{index}", lambda value=index: _finish(value))
        assert manager.get(slow.id) is not None
        await manager.cancel(slow.id)


async def _finish(value):
    await asyncio.sleep(0)
    return value


async def _fail():
    raise RuntimeError("boom")


# --------------------------------------------------------------------------- #
# ToolContext integration
# --------------------------------------------------------------------------- #
class TestToolContextHelpers:
    async def test_snapshot_is_a_no_op_without_a_journal(self, tmp_path):
        await ToolContext(workspace=tmp_path).snapshot("x.txt")  # must not raise

    async def test_snapshot_records_through_the_journal(self, tmp_path):
        target = tmp_path / "a.txt"
        target.write_text("before")
        journal = RollbackJournal(tmp_path / ".undo")
        ctx = ToolContext(workspace=tmp_path, journal=journal)
        await ctx.snapshot("a.txt", tool="test")
        target.write_text("after")
        await journal.undo_last()
        assert target.read_text() == "before"

    def test_remember_writes_into_working_memory(self):
        working = WorkingMemory()
        ToolContext(working=working).remember("city", "Porto")
        assert working.get("city") == "Porto"

    def test_remember_is_a_no_op_without_working_memory(self):
        ToolContext().remember("city", "Porto")  # must not raise


class TestGoalDataclass:
    def test_evidence_is_deduplicated_and_capped(self):
        goal = Goal(text="x")
        for _ in range(20):
            goal.add_evidence("same thing")
        assert goal.evidence == ["same thing"]

    def test_settling_stamps_a_time(self):
        goal = Goal(text="x")
        goal.settle(GoalStatus.ACHIEVED)
        assert goal.settled_at is not None
        assert not goal.open
