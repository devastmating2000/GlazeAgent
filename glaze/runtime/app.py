"""The composition root.

:class:`GlazeApp` is the only place that knows which concrete implementations
back the framework's protocols.  It builds them from configuration, registers
them in a DI container, starts the services in order and hands out a ready
:class:`~glaze.agent.loop.Agent`.

Everything else in Glaze takes its collaborators as constructor arguments, which
is why the rest of the codebase has no global state and is testable piece by
piece.
"""

from __future__ import annotations

import asyncio
import contextlib
from datetime import time as dtime
from datetime import timedelta
from typing import Any

from glaze.agent.context import AgentContext, RunState
from glaze.agent.loop import Agent
from glaze.config.loader import load_config
from glaze.config.schema import AppConfig
from glaze.core.container import Container
from glaze.core.events import EventBus
from glaze.core.http import HttpClient
from glaze.core.lifecycle import ServiceManager
from glaze.core.rollback import NullRollbackJournal, RollbackJournal
from glaze.core.types import Modality, RiskLevel
from glaze.llm.router import LLMRouter
from glaze.memory.manager import MemoryManager, NullMemoryManager
from glaze.observability.logging import configure_logging, get_logger
from glaze.observability.metrics import MetricsRegistry, get_metrics
from glaze.observability.tracing import Tracer, get_tracer
from glaze.runtime.jobs import JobManager
from glaze.runtime.triggers import QuietHours, TriggerEngine, default_triggers
from glaze.safety.approvals import (
    ApprovalBroker,
    AutoApproveBroker,
    ConsoleApprovalBroker,
    DenyAllBroker,
)
from glaze.safety.policy import SafetyPolicy
from glaze.skills.context import SkillContext
from glaze.skills.loader import SkillLoader
from glaze.tools.executor import ExecutionOptions, ToolExecutor
from glaze.tools.registry import ToolRegistry
from glaze.tools.router import ToolRouter

_log = get_logger("runtime")


class GlazeApp:
    """A fully wired Glaze instance."""

    def __init__(self, config: AppConfig, *, approvals: ApprovalBroker | None = None) -> None:
        self.config = config
        self.container = Container()
        self.events = EventBus()
        self.metrics: MetricsRegistry = get_metrics()
        self.tracer: Tracer = get_tracer()
        self.services = ServiceManager()
        self.http = HttpClient(timeout=60)

        self.policy = self._build_policy(config)
        self.approvals = approvals or self._build_approvals(config)
        self.registry = ToolRegistry()
        self.llm = LLMRouter(
            config.llm,
            events=self.events,
            metrics=self.metrics,
            tracer=self.tracer,
            http_client=None,  # providers manage their own pooled clients
            log_prompts=config.logging.log_prompts,
        )
        self.memory: Any = (
            MemoryManager(
                config.memory,
                events=self.events,
                tracer=self.tracer,
                http_client=self.http,
            )
            if config.memory.enabled
            else NullMemoryManager()
        )
        self.executor = ToolExecutor(
            self.registry,
            policy=self.policy,
            approvals=self.approvals,
            events=self.events,
            metrics=self.metrics,
            tracer=self.tracer,
            options=ExecutionOptions(
                default_timeout=config.agent.tool_timeout,
                max_parallel=config.agent.max_parallel_tools,
                parallel=config.agent.parallel_tools,
                observation_limit=config.agent.max_observation_chars,
            ),
        )
        self.skills = SkillLoader(
            self.registry, config.skills, context_factory=self._skill_context
        )
        self.router = ToolRouter(self.registry, limit=config.agent.max_visible_tools)
        self.journal: RollbackJournal = (
            RollbackJournal(config.paths.data_dir / "undo")
            if config.agent.rollback
            else NullRollbackJournal()
        )
        self.jobs = JobManager(events=self.events, max_concurrent=config.agent.max_parallel_tools)
        self.triggers = _build_triggers(config, self.events)
        self.agent: Agent | None = None
        self.wakeword: Any = None
        self.voice: Any = None
        self.scheduler: Any = None
        self._watch_task: asyncio.Task[None] | None = None
        self._started = False

    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #
    @classmethod
    async def create(
        cls,
        config: AppConfig | None = None,
        *,
        approvals: ApprovalBroker | None = None,
        configure_logs: bool = True,
        start_voice: bool = False,
        console_level: str | None = None,
    ) -> GlazeApp:
        """Build and start an app in one call.

        ``console_level`` lets a front-end keep the terminal quiet while the
        JSON log still records everything.
        """
        config = config or load_config()
        if configure_logs:
            configure_logging(
                level=config.logging.level,
                console_level=console_level,
                directory=config.logging.directory,
                json_file=config.logging.json_file,
                console=config.logging.console,
                verbose=config.logging.verbose,
                max_bytes=config.logging.max_bytes,
                backup_count=config.logging.backup_count,
                redact=config.logging.redact_secrets,
            )
        app = cls(config, approvals=approvals)
        await app.start(with_voice=start_voice)
        return app

    def _trigger_context(self) -> dict[str, Any]:
        """State the sweeping triggers watch: disk, battery, uncommitted work.

        Cheap and best-effort — this runs on a timer, so anything that could
        block or fail is skipped rather than allowed to hold up the sweep.
        """
        import shutil

        context: dict[str, Any] = {}
        with contextlib.suppress(Exception):
            usage = shutil.disk_usage(str(self.config.paths.workspace))
            context["disk_free_percent"] = round(usage.free / usage.total * 100, 1)
        with contextlib.suppress(Exception):
            import psutil

            battery = psutil.sensors_battery()
            if battery is not None:
                context["battery_percent"] = round(battery.percent, 1)
                context["plugged_in"] = bool(battery.power_plugged)
        return context

    def _skill_context(self, name: str, settings: dict[str, Any]) -> SkillContext:
        return SkillContext(
            settings=settings,
            config=self.config,
            events=self.events,
            http=self.http,
            llm=self.llm,
            memory=self.memory,
            data_dir=self.config.paths.data_dir / "skills" / name,
        )

    def rebuild_policy(self) -> SafetyPolicy:
        """Re-derive the safety policy from the current configuration.

        The policy resolves permissions, risk thresholds and path sandboxes when
        it is constructed, so a permission granted at runtime — from the desktop
        settings window, say — only counts once the policy is rebuilt. The
        executor is handed the new one directly, which is what makes the very
        next tool call judged by the new rules.
        """
        self.policy = self._build_policy(self.config)
        self.executor.policy = self.policy
        return self.policy

    @staticmethod
    def _build_policy(config: AppConfig) -> SafetyPolicy:
        safety = config.safety
        return SafetyPolicy(
            granted_permissions=safety.granted_permissions(),
            confirm_at=RiskLevel.parse(safety.confirm_at),
            deny_at=RiskLevel.parse(safety.deny_at) if safety.deny_at else None,
            allow_rules=safety.allow,
            confirm_rules=safety.confirm,
            deny_rules=safety.deny,
            allowed_paths=safety.allowed_paths,
            denied_paths=safety.denied_paths,
            shell_allowlist=safety.shell_allowlist,
            shell_denylist=safety.shell_denylist,
            dry_run=safety.dry_run,
        )

    @staticmethod
    def _build_approvals(config: AppConfig) -> ApprovalBroker:
        mode = config.safety.approvals
        if mode == "auto":
            return AutoApproveBroker()
        if mode == "deny":
            return DenyAllBroker()
        return ConsoleApprovalBroker(timeout=config.safety.approval_timeout_s)

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    async def start(self, *, with_voice: bool = False) -> GlazeApp:
        if self._started:
            return self
        from glaze import prompts

        prompts.set_override_directory(self.config.paths.data_dir / "prompts")

        await self.memory.start()
        await self.skills.load_all()

        context = AgentContext(
            config=self.config,
            llm=self.llm,
            tools=self.registry,
            executor=self.executor,
            memory=self.memory,
            events=self.events,
            policy=self.policy,
            http=self.http,
            router=self.router,
            journal=self.journal,
            jobs=self.jobs,
            triggers=self.triggers,
        )
        self.agent = Agent(context, tracer=self.tracer)
        self.services.add(self.jobs, critical=False)
        if self.triggers is not None:
            self.triggers.context_provider = self._trigger_context
            self.services.add(self.triggers, critical=False)

        self._register_services(context)

        if with_voice or self.config.voice.enabled or self.config.wakeword.enabled:
            await self._build_voice(with_voice=with_voice)

        if self.config.scheduler.enabled and self.config.scheduler.tasks:
            from glaze.runtime.scheduler import TaskScheduler

            self.scheduler = TaskScheduler(
                self.agent,
                self.config.scheduler,
                events=self.events,
                announce=self._announce_task,
            )
            self.services.add(self.scheduler, critical=False)
            self.container.register_instance("scheduler", self.scheduler)

        if self.config.skills.hot_reload:
            # Keep the reference so the watcher is not garbage-collected, and
            # so `stop()` can cancel it.
            self._watch_task = asyncio.create_task(
                self.skills.watch(), name="glaze-skill-watch"
            )

        failures = await self.services.start_all()
        for name, error in failures:
            _log.warning("optional subsystem unavailable", extra={"service": name, "error": str(error)})

        self._started = True
        _log.info(
            "glaze ready",
            extra={
                "skills": len(self.skills.loaded),
                "tools": len(self.registry),
                "provider": self.config.llm.default,
            },
        )
        await self.events.emit("app.ready", source="runtime", tools=len(self.registry))
        return self

    def _register_services(self, context: AgentContext) -> None:
        self.container.register_instance(AppConfig, self.config)
        self.container.register_instance(EventBus, self.events)
        self.container.register_instance(LLMRouter, self.llm)
        self.container.register_instance(ToolRegistry, self.registry)
        self.container.register_instance(ToolExecutor, self.executor)
        self.container.register_instance(SafetyPolicy, self.policy)
        self.container.register_instance(SkillLoader, self.skills)
        self.container.register_instance(AgentContext, context)
        self.container.register_instance("memory", self.memory)
        self.container.register_instance("http", self.http)
        self.container.register_instance(ToolRouter, self.router)
        self.container.register_instance(RollbackJournal, self.journal)
        self.container.register_instance(JobManager, self.jobs)
        if self.triggers is not None:
            self.container.register_instance(TriggerEngine, self.triggers)
        if self.agent is not None:
            self.container.register_instance(Agent, self.agent)

    async def _build_voice(self, *, with_voice: bool) -> None:
        """Construct the audio stack, degrading to text-only on failure."""
        from glaze.voice.audio import MicrophoneSource, NullAudioSource
        from glaze.voice.pipeline import VoicePipeline
        from glaze.voice.stt import create_stt
        from glaze.voice.tts import create_tts
        from glaze.wakeword.engines import create_engine
        from glaze.wakeword.listener import WakeWordListener

        try:
            stt = create_stt(self.config.voice.stt, http_client=self.http)
            tts = create_tts(self.config.voice.tts, http_client=self.http)

            # Probe rather than construct-and-hope: MicrophoneSource only fails
            # at start(), which would surface as a scary "service failed"
            # warning on every headless machine.
            from glaze.core.optional import have

            source: Any
            if have("sounddevice"):
                source = MicrophoneSource(
                    sample_rate=self.config.voice.stt.sample_rate,
                    frame_ms=self.config.wakeword.frame_ms,
                    device=self.config.voice.input_device or self.config.wakeword.input_device,
                )
            else:
                _log.info(
                    "no audio input backend; voice input disabled "
                    "(pip install 'glaze-agent[voice]')"
                )
                source = NullAudioSource()

            engine = create_engine(self.config.wakeword, stt=stt)
            self.wakeword = WakeWordListener(
                engine,
                source,
                self.config.wakeword,
                events=self.events,
                metrics=self.metrics,
            )
            self.voice = VoicePipeline(
                agent=self.agent,
                stt=stt,
                tts=tts,
                source=source,
                listener=self.wakeword,
                config=self.config.voice,
                events=self.events,
            )
            if self.config.wakeword.enabled:
                self.services.add(self.wakeword, critical=False)
            if with_voice or self.config.voice.enabled:
                self.services.add(self.voice, critical=False)
            self.container.register_instance("voice", self.voice)
            self.container.register_instance("wakeword", self.wakeword)
        except Exception as exc:  # noqa: BLE001 - text mode must always work
            _log.warning("voice subsystem disabled", extra={"error": str(exc)})
            self.voice = None
            self.wakeword = None

    async def _announce_task(self, task: Any, answer: str) -> None:
        """Surface a scheduled routine's result — spoken if voice is up."""
        await self.events.emit(
            "scheduler.announcement", source="runtime", task=task.name, text=answer
        )
        if self.voice is not None and getattr(self.voice, "available", False):
            with contextlib.suppress(Exception):
                await self.voice.speak(answer)

    async def stop(self) -> None:
        if not self._started:
            return
        if self._watch_task is not None:
            self._watch_task.cancel()
            await asyncio.gather(self._watch_task, return_exceptions=True)
            self._watch_task = None
        await self.services.stop_all()
        await self.skills.unload_all()
        await self.memory.stop()
        await self.llm.aclose()
        await self.http.aclose()
        await self.events.aclose()
        self._started = False
        _log.info("glaze stopped")

    async def __aenter__(self) -> GlazeApp:
        if not self._started:
            await self.start()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.stop()

    # ------------------------------------------------------------------ #
    # Convenience API
    # ------------------------------------------------------------------ #
    async def ask(self, text: str, *, modality: Modality = Modality.TEXT) -> str:
        """Run one request and return the answer."""
        state = await self.run(text, modality=modality)
        return state.answer or state.error or ""

    async def run(self, text: str, *, modality: Modality = Modality.TEXT) -> RunState:
        if self.agent is None:
            raise RuntimeError("GlazeApp.start() must be called before running requests")
        return await self.agent.run(text, modality=modality)

    async def stream(self, text: str):
        """Stream the answer token by token."""
        if self.agent is None:
            raise RuntimeError("GlazeApp.start() must be called before running requests")
        async for chunk in self.agent.stream(text):
            yield chunk

    async def listen_forever(self) -> None:
        """Run the voice loop until cancelled."""
        if self.voice is None:
            raise RuntimeError("the voice subsystem is not available")
        await self.voice.run_forever()

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #
    async def health(self) -> dict[str, Any]:
        """Everything ``glaze doctor`` reports."""
        report: dict[str, Any] = {
            "version": __import__("glaze.version", fromlist=["__version__"]).__version__,
            "config": self.config.summary(),
            "tools": len(self.registry),
            "skills": await self.skills.health_report(),
            "http_backend": self.http.backend,
            "memory": await self.memory.stats(),
            "metrics": self.metrics.snapshot(),
            "safety": self.policy.describe(),
        }
        if self.wakeword is not None:
            report["wakeword"] = self.wakeword.describe()
        if self.voice is not None:
            report["voice"] = self.voice.describe()
        report["llm"] = {
            "default": self.config.llm.default,
            "fallbacks": self.config.llm.fallbacks,
            "providers": sorted(self.config.llm.providers),
        }
        return report

    async def check_llm(self) -> tuple[bool, str]:
        """Probe the configured model with a trivial prompt."""
        from glaze.llm.base import ChatMessage

        try:
            completion = await asyncio.wait_for(
                self.llm.complete(
                    [ChatMessage.user("Reply with the single word: ok")], max_tokens=10
                ),
                timeout=30,
            )
        except Exception as exc:  # noqa: BLE001
            return False, str(exc)
        return True, f"{completion.provider}/{completion.model}: {completion.text.strip()[:60]}"


async def run_once(prompt: str, config: AppConfig | None = None) -> str:
    """One-shot helper: build an app, answer, tear down."""
    app = await GlazeApp.create(config, approvals=AutoApproveBroker(quiet=True))
    try:
        return await app.ask(prompt)
    finally:
        with contextlib.suppress(Exception):
            await app.stop()


__all__ = ["GlazeApp", "run_once"]


def _build_triggers(config: AppConfig, events: EventBus) -> TriggerEngine | None:
    """The proactivity engine, or None when the user has switched it off."""
    settings = config.triggers
    if not settings.enabled:
        return None

    def _parse(value: str) -> dtime:
        hour, _, minute = value.partition(":")
        return dtime(int(hour), int(minute))

    engine = TriggerEngine(
        events=events,
        quiet_hours=QuietHours(
            start=_parse(settings.quiet_start),
            end=_parse(settings.quiet_end),
            enabled=settings.quiet_hours,
        ),
        max_pending=settings.max_pending,
        min_gap=timedelta(minutes=settings.min_gap_minutes),
        sweep_interval=settings.sweep_interval_s,
    )
    disabled = set(settings.disabled)
    for trigger in default_triggers():
        if trigger.name in disabled:
            trigger.enabled = False
        engine.add(trigger)
    return engine
