"""Shared fixtures.

Everything here is offline and hardware-free: the scripted LLM provider, an
in-memory SQLite store, buffer audio sources and fake HTTP. A full `pytest` run
touches no network, no microphone and no display.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from glaze.agent.context import AgentContext
from glaze.agent.loop import Agent
from glaze.config.schema import (
    AgentConfig,
    AppConfig,
    LLMConfig,
    MemoryConfig,
    PathsConfig,
    PlannerConfig,
    ProviderConfig,
    SafetyConfig,
    SkillsConfig,
)
from glaze.core.events import EventBus
from glaze.core.http import FakeHttpClient
from glaze.core.types import Permission, RiskLevel
from glaze.llm.providers.scripted import ScriptedProvider
from glaze.llm.router import LLMRouter
from glaze.memory.manager import MemoryManager
from glaze.memory.store import SqliteMemoryStore
from glaze.safety.approvals import AutoApproveBroker, DenyAllBroker
from glaze.safety.policy import SafetyPolicy
from glaze.tools.base import Tool, ToolArgs, ToolContext
from glaze.tools.executor import ToolExecutor
from glaze.tools.registry import ToolRegistry


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@pytest.fixture
def config(tmp_path: Path) -> AppConfig:
    """A fully offline configuration rooted in a temp directory."""
    return AppConfig(
        paths=PathsConfig(data_dir=tmp_path / "data", workspace=tmp_path / "work"),
        llm=LLMConfig(
            default="scripted",
            providers={"scripted": ProviderConfig(type="scripted", model="scripted-v1")},
        ),
        agent=AgentConfig(
            max_iterations=6,
            stream_responses=False,
            reflection=False,
            planner=PlannerConfig(mode="never"),
        ),
        memory=MemoryConfig(database=tmp_path / "memory.db"),
        safety=SafetyConfig(permissions=["*"], approvals="auto"),
        skills=SkillsConfig(enabled=["*"], autoload_builtin=False),
    )


@pytest.fixture
def workspace(config: AppConfig) -> Path:
    config.paths.workspace.mkdir(parents=True, exist_ok=True)
    return config.paths.workspace


# --------------------------------------------------------------------------- #
# Infrastructure
# --------------------------------------------------------------------------- #
@pytest.fixture
def events() -> EventBus:
    return EventBus()


@pytest.fixture
def http() -> FakeHttpClient:
    return FakeHttpClient()


@pytest.fixture
def scripted() -> ScriptedProvider:
    """The offline LLM. Push responses with ``scripted.push(...)``."""
    return ScriptedProvider(heuristics=False)


@pytest.fixture
def router(config: AppConfig, scripted: ScriptedProvider, events: EventBus) -> LLMRouter:
    router = LLMRouter(config.llm, events=events)
    # Pre-seed the cache so the router uses our instrumented provider.
    router._providers["scripted"] = scripted  # noqa: SLF001 - deliberate test seam
    return router


@pytest.fixture
async def memory(config: AppConfig, events: EventBus):
    manager = MemoryManager(config.memory, store=SqliteMemoryStore(":memory:"), events=events)
    await manager.start()
    yield manager
    await manager.stop()


@pytest.fixture
def registry() -> ToolRegistry:
    return ToolRegistry()


@pytest.fixture
def policy(config: AppConfig) -> SafetyPolicy:
    return SafetyPolicy(
        granted_permissions=config.safety.granted_permissions(),
        confirm_at=RiskLevel.HIGH,
    )


@pytest.fixture
def executor(
    registry: ToolRegistry, policy: SafetyPolicy, events: EventBus
) -> ToolExecutor:
    return ToolExecutor(
        registry, policy=policy, approvals=AutoApproveBroker(quiet=True), events=events
    )


@pytest.fixture
def tool_context(config: AppConfig, events: EventBus, workspace: Path) -> ToolContext:
    return ToolContext(config=config, events=events, workspace=workspace)


@pytest.fixture
def agent(
    config: AppConfig,
    router: LLMRouter,
    registry: ToolRegistry,
    executor: ToolExecutor,
    memory: MemoryManager,
    events: EventBus,
) -> Agent:
    context = AgentContext(
        config=config,
        llm=router,
        tools=registry,
        executor=executor,
        memory=memory,
        events=events,
    )
    return Agent(context)


# --------------------------------------------------------------------------- #
# Example tools
# --------------------------------------------------------------------------- #
class EchoTool(Tool):
    """Returns its input — the simplest possible successful tool."""

    name = "echo"
    description = "Echo the given text back."
    risk = RiskLevel.SAFE

    class Args(ToolArgs):
        text: str

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        return args.text


class FailingTool(Tool):
    name = "boom"
    description = "Always raises."
    risk = RiskLevel.SAFE
    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> str:
        raise RuntimeError("intentional failure")


class SlowTool(Tool):
    name = "slow"
    description = "Sleeps longer than its timeout."
    risk = RiskLevel.SAFE
    timeout = 0.05
    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> str:
        await asyncio.sleep(5)
        return "never"


class DangerousTool(Tool):
    name = "wipe"
    description = "A high-risk action requiring confirmation."
    risk = RiskLevel.HIGH
    permissions = frozenset({Permission.FILESYSTEM_WRITE})
    parallel_safe = False
    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> str:
        return "wiped"


class CountingTool(Tool):
    """Records concurrency so parallel execution can be asserted."""

    name = "count"
    description = "Sleeps briefly and records overlap."
    risk = RiskLevel.SAFE

    class Args(ToolArgs):
        delay: float = 0.05

    args_model = Args

    def __init__(self, skill: str | None = None) -> None:
        super().__init__(skill)
        self.active = 0
        self.max_active = 0
        self.calls = 0

    async def execute(self, args: Args, ctx: ToolContext) -> int:
        self.calls += 1
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            await asyncio.sleep(args.delay)
            return self.calls
        finally:
            self.active -= 1


@pytest.fixture
def echo_tool(registry: ToolRegistry) -> EchoTool:
    tool = EchoTool()
    registry.register(tool, skill="test")
    return tool


@pytest.fixture
def deny_broker() -> DenyAllBroker:
    return DenyAllBroker()
