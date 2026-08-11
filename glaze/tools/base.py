"""Tool abstractions.

A *tool* is one capability the agent can invoke: read a file, click a button,
fetch the weather.  Tools declare — in code, once — their name, description,
argument schema, required permissions and risk level.  Everything else
(validation, permission checks, approvals, timeouts, retries, tracing) is
handled by :mod:`glaze.tools.executor`, so a tool body is just the capability.

Two ways to write one:

*Class form* — full control::

    class ReadFile(Tool):
        name = "read_file"
        description = "Read a UTF-8 text file."
        permissions = frozenset({Permission.FILESYSTEM_READ})

        class Args(ToolArgs):
            path: str = Field(description="Absolute or ~-relative path.")

        args_model = Args

        async def execute(self, args: Args, ctx: ToolContext) -> str:
            return Path(args.path).expanduser().read_text()

*Decorator form* — the schema is derived from the signature::

    @tool(description="Read a UTF-8 text file.",
          permissions={Permission.FILESYSTEM_READ})
    async def read_file(path: str, encoding: str = "utf-8") -> str:
        ...
"""

from __future__ import annotations

import asyncio
import inspect
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, get_type_hints

from pydantic import BaseModel, ConfigDict, ValidationError, create_model

from glaze.core.errors import ToolValidationError
from glaze.core.types import JSONObject, Permission, RiskLevel, new_id
from glaze.core.utils.text import to_json, truncate_middle
from glaze.llm.base import FunctionSchema

if TYPE_CHECKING:  # pragma: no cover - typing only, avoids import cycles
    from glaze.config.schema import AppConfig
    from glaze.core.events import EventBus
    from glaze.core.utils.asyncio_utils import CancellationToken
    from glaze.llm.router import LLMRouter
    from glaze.memory.manager import MemoryManager


class ToolArgs(BaseModel):
    """Base class for tool argument models.

    ``extra="forbid"`` matters: when a model hallucinates a parameter, we want a
    precise validation error fed back as an observation ("unexpected argument
    ``recursive``") rather than a silently ignored intent.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class EmptyArgs(ToolArgs):
    """Schema for tools that take no arguments."""


@dataclass
class ToolContext:
    """Ambient services a tool may use.

    Passed by the executor; tools never reach for globals.  Everything is
    optional so a tool can be unit-tested with ``ToolContext()``.
    """

    config: AppConfig | None = None
    events: EventBus | None = None
    memory: MemoryManager | None = None
    llm: LLMRouter | None = None
    http: Any = None
    workspace: Path = field(default_factory=Path.cwd)
    session_id: str | None = None
    run_id: str | None = None
    cancellation: CancellationToken | None = None
    #: Settings for the owning skill, from ``skills.settings.<skill>``.
    settings: JSONObject = field(default_factory=dict)
    #: Free-form per-run scratch space shared between tools in one task.
    scratch: JSONObject = field(default_factory=dict)
    #: Snapshot store for reversible mutations. A tool that changes a file
    #: should call ``await ctx.snapshot(path)`` before touching it.
    journal: Any = None
    #: Background job manager, for work that should outlive the tool call.
    jobs: Any = None
    #: This run's distilled facts, so a tool can leave a note for later steps.
    working: Any = None
    #: Proactivity engine, for surfacing what was noticed unprompted.
    triggers: Any = None

    def setting(self, key: str, default: Any = None) -> Any:
        return self.settings.get(key, default)

    def resolve_path(self, path: str | Path) -> Path:
        """Expand ``~`` and resolve relative paths against the workspace."""
        candidate = Path(path).expanduser()
        if not candidate.is_absolute():
            candidate = (self.workspace / candidate).resolve()
        return candidate

    @property
    def cancelled(self) -> bool:
        return self.cancellation is not None and self.cancellation.cancelled

    async def emit(self, name: str, **payload: Any) -> None:
        if self.events is not None:
            await self.events.emit(name, source="tool", **payload)

    async def snapshot(self, path: str | Path, *, tool: str | None = None) -> None:
        """Preserve ``path`` so this call can be undone. No-op without a journal."""
        if self.journal is not None:
            await self.journal.snapshot_file(self.resolve_path(path), tool=tool)

    def remember(self, key: str, value: Any, *, confidence: float = 1.0) -> None:
        """Leave a distilled fact for later steps in the same run."""
        if self.working is not None:
            self.working.note(key, value, source="tool", confidence=confidence)


@dataclass(slots=True)
class ToolResult:
    """Outcome of one tool invocation."""

    tool: str
    ok: bool = True
    output: Any = None
    error: str | None = None
    error_code: str | None = None
    duration_s: float = 0.0
    call_id: str = field(default_factory=lambda: new_id("call"))
    metadata: JSONObject = field(default_factory=dict)
    #: Files or images produced (screenshots, downloads) for UIs to surface.
    artifacts: list[str] = field(default_factory=list)

    @classmethod
    def success(cls, tool: str, output: Any = None, **metadata: Any) -> ToolResult:
        return cls(tool=tool, ok=True, output=output, metadata=metadata)

    @classmethod
    def failure(
        cls, tool: str, error: str, *, code: str | None = None, **metadata: Any
    ) -> ToolResult:
        return cls(tool=tool, ok=False, error=error, error_code=code, metadata=metadata)

    def to_observation(self, *, limit: int = 8000) -> str:
        """Render for the model.

        Failures are phrased as actionable observations — the agent's ability to
        recover depends entirely on this text being specific.
        """
        if not self.ok:
            code = f" [{self.error_code}]" if self.error_code else ""
            hint = self.metadata.get("hint")
            return f"ERROR{code}: {self.error}" + (f"\nHint: {hint}" if hint else "")
        if self.output is None:
            return "OK (no output)"
        text = self.output if isinstance(self.output, str) else to_json(self.output, indent=2)
        return truncate_middle(text, limit)

    def to_dict(self) -> JSONObject:
        return {
            "tool": self.tool,
            "ok": self.ok,
            "output": self.output if isinstance(self.output, (str, int, float, bool, type(None))) else to_json(self.output, limit=4000),
            "error": self.error,
            "error_code": self.error_code,
            "duration_s": round(self.duration_s, 4),
            "call_id": self.call_id,
            "metadata": self.metadata,
            "artifacts": self.artifacts,
        }


class Tool(ABC):
    """Base class for every capability the agent can invoke."""

    #: Bare name, unique within its skill (``read_file``).
    name: ClassVar[str] = ""
    #: One or two sentences. This is what the model sees — write it for the model.
    description: ClassVar[str] = ""
    #: Pydantic model describing the arguments.
    args_model: ClassVar[type[BaseModel]] = EmptyArgs
    #: Capabilities the user must have granted.
    permissions: ClassVar[frozenset[Permission]] = frozenset()
    #: Baseline blast radius; the safety policy may escalate it per-call.
    risk: ClassVar[RiskLevel] = RiskLevel.LOW
    #: Safe to run concurrently with other tools?  False for anything that
    #: moves the mouse, types, or mutates shared state.
    parallel_safe: ClassVar[bool] = True
    #: Per-call timeout in seconds; ``None`` uses the agent default.
    timeout: ClassVar[float | None] = None
    tags: ClassVar[tuple[str, ...]] = ()
    #: Natural-language examples shown to the model in the tool catalogue.
    examples: ClassVar[tuple[str, ...]] = ()
    #: Extra attempts the executor may make after a *transient* failure — a
    #: timeout, or an error the tool marked retryable.  Zero for anything with
    #: side effects: retrying a send is how a user gets two emails.
    retries: ClassVar[int] = 0
    #: Seconds before the first retry; doubles on each subsequent attempt.
    retry_backoff: ClassVar[float] = 0.5

    def __init__(self, skill: str | None = None) -> None:
        self.skill = skill

    # -- identity ---------------------------------------------------------- #
    @property
    def qualified_name(self) -> str:
        """``skill.tool``, or just ``tool`` for unowned tools."""
        return f"{self.skill}.{self.name}" if self.skill else self.name

    # -- execution --------------------------------------------------------- #
    @abstractmethod
    async def execute(self, args: Any, ctx: ToolContext) -> Any:
        """Perform the capability and return its result.

        Raise on failure — the executor converts exceptions into a failed
        :class:`ToolResult` with the message preserved for the model.
        """

    def validate_arguments(self, arguments: JSONObject) -> BaseModel:
        """Coerce and validate raw model-supplied arguments."""
        try:
            return self.args_model.model_validate(arguments or {})
        except ValidationError as exc:
            raise ToolValidationError(
                f"invalid arguments for {self.qualified_name}: {_format_errors(exc)}",
                details={"tool": self.qualified_name, "arguments": arguments, "errors": exc.errors()},
            ) from exc

    async def __call__(self, arguments: JSONObject, ctx: ToolContext) -> Any:
        """Validate then execute — the path used by :class:`~glaze.tools.executor.ToolExecutor`."""
        return await self.execute(self.validate_arguments(arguments), ctx)

    # -- health ------------------------------------------------------------ #
    async def health(self) -> tuple[bool, str]:
        """Is this tool usable right now?

        Override where a tool depends on something that can be absent — a
        binary, a display, an API key.  The check must be cheap and must not
        touch the user's data: ``doctor`` runs it across the whole catalogue.
        The default reports healthy without doing any work.
        """
        return True, ""

    # -- schema ------------------------------------------------------------ #
    def schema(self) -> FunctionSchema:
        """The catalogue entry advertised to the model."""
        parameters = self.args_model.model_json_schema()
        parameters.pop("title", None)
        _inline_defs(parameters)
        description = self.description.strip()
        if self.examples:
            description += "\nExamples: " + " | ".join(self.examples)
        return FunctionSchema(
            name=self.qualified_name, description=description, parameters=parameters
        )

    def describe(self) -> JSONObject:
        """Human-facing metadata for ``glaze tools show``."""
        return {
            "name": self.qualified_name,
            "skill": self.skill,
            "description": self.description.strip(),
            "risk": self.risk.label,
            "permissions": sorted(p.value for p in self.permissions),
            "parallel_safe": self.parallel_safe,
            "timeout": self.timeout,
            "tags": list(self.tags),
            "examples": list(self.examples),
            "parameters": self.args_model.model_json_schema().get("properties", {}),
        }

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<Tool {self.qualified_name} risk={self.risk.label}>"


class FunctionTool(Tool):
    """A :class:`Tool` wrapping a plain function (see :func:`tool`)."""

    def __init__(
        self,
        func: Callable[..., Any],
        *,
        name: str,
        description: str,
        args_model: type[BaseModel],
        skill: str | None = None,
        wants_context: bool = False,
    ) -> None:
        super().__init__(skill=skill)
        self._func = func
        self._wants_context = wants_context
        self.name = name
        self.description = description
        self.args_model = args_model

    async def execute(self, args: Any, ctx: ToolContext) -> Any:
        kwargs = args.model_dump(exclude_unset=False)
        if self._wants_context:
            kwargs["ctx"] = ctx
        result = self._func(**kwargs)
        if inspect.isawaitable(result):
            return await result
        # Sync tool bodies run off-loop so a blocking call cannot stall the agent.
        return result


def tool(
    *,
    name: str | None = None,
    description: str | None = None,
    permissions: Iterable[Permission | str] = (),
    risk: RiskLevel | str = RiskLevel.LOW,
    parallel_safe: bool = True,
    timeout: float | None = None,
    tags: Iterable[str] = (),
    examples: Iterable[str] = (),
) -> Callable[[Callable[..., Any]], type[Tool]]:
    """Turn a function into a :class:`Tool` class.

    The argument schema is derived from the signature's type hints and defaults;
    the docstring becomes the description unless one is given.  A parameter
    named ``ctx`` is injected with the :class:`ToolContext` instead of being
    exposed to the model.
    """

    def decorator(func: Callable[..., Any]) -> type[Tool]:
        tool_name = name or func.__name__
        tool_description = (description or inspect.getdoc(func) or "").strip()
        args_model, wants_context = _model_from_signature(func, tool_name)

        resolved_permissions = frozenset(Permission.parse(p) for p in permissions)
        resolved_risk = RiskLevel.parse(risk)
        is_async = inspect.iscoroutinefunction(func)

        class _Generated(FunctionTool):
            permissions = resolved_permissions
            risk = resolved_risk

            def __init__(self, skill: str | None = None) -> None:
                super().__init__(
                    func,
                    name=tool_name,
                    description=tool_description,
                    args_model=args_model,
                    skill=skill,
                    wants_context=wants_context,
                )

            async def execute(self, args: Any, ctx: ToolContext) -> Any:
                kwargs = args.model_dump()
                if wants_context:
                    kwargs["ctx"] = ctx
                if is_async:
                    return await func(**kwargs)
                return await asyncio.to_thread(lambda: func(**kwargs))

        _Generated.__name__ = f"{tool_name.title().replace('_', '')}Tool"
        _Generated.__qualname__ = _Generated.__name__
        _Generated.__doc__ = tool_description
        _Generated.parallel_safe = parallel_safe
        _Generated.timeout = timeout
        _Generated.tags = tuple(tags)
        _Generated.examples = tuple(examples)
        return _Generated

    return decorator


def _model_from_signature(func: Callable[..., Any], name: str) -> tuple[type[BaseModel], bool]:
    """Build a Pydantic args model from a function signature."""
    signature = inspect.signature(func)
    try:
        hints = get_type_hints(func)
    except Exception:  # noqa: BLE001 - unresolvable forward refs
        hints = {}

    fields: dict[str, Any] = {}
    wants_context = False
    for param_name, param in signature.parameters.items():
        if param_name in ("self", "cls"):
            continue
        if param_name == "ctx":
            wants_context = True
            continue
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        annotation = hints.get(param_name, str)
        default = ... if param.default is inspect.Parameter.empty else param.default
        fields[param_name] = (annotation, default)

    model = create_model(  # type: ignore[call-overload]
        f"{name.title().replace('_', '')}Args",
        __base__=ToolArgs,
        **fields,
    )
    return model, wants_context


def _inline_defs(schema: JSONObject) -> None:
    """Inline ``$defs``/``$ref`` so provider schema validators stay happy.

    Several function-calling APIs reject ``$ref``; nested models are common in
    tool arguments, so we flatten them once at schema-generation time.
    """
    defs = schema.pop("$defs", None) or schema.pop("definitions", None)
    if not defs:
        return

    def _resolve(node: Any, depth: int = 0) -> Any:
        if depth > 8:  # guard against recursive models
            return {"type": "object"}
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.startswith(("#/$defs/", "#/definitions/")):
                target = defs.get(ref.rsplit("/", 1)[-1], {})
                merged = {**_resolve(target, depth + 1)}
                merged.update({k: v for k, v in node.items() if k != "$ref"})
                return merged
            return {k: _resolve(v, depth + 1) for k, v in node.items()}
        if isinstance(node, list):
            return [_resolve(v, depth + 1) for v in node]
        return node

    resolved = _resolve(schema)
    schema.clear()
    schema.update(resolved)


def _format_errors(exc: ValidationError) -> str:
    parts = []
    for error in exc.errors():
        location = ".".join(str(p) for p in error["loc"]) or "<args>"
        parts.append(f"{location}: {error['msg']}")
    return "; ".join(parts)


__all__ = [
    "EmptyArgs",
    "FunctionTool",
    "Tool",
    "ToolArgs",
    "ToolContext",
    "ToolResult",
    "tool",
]
