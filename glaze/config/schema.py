"""Typed configuration schema.

Everything Glaze can be told to do is described here as Pydantic models, which
gives three things for free: validation with useful error messages, JSON-schema
generation for editor completion (``glaze config schema``), and a single place
to document each knob.

Sections use ``extra="forbid"`` so a typo in ``config.yaml`` fails loudly at
startup instead of being silently ignored.  Sections that intentionally accept
arbitrary keys (provider ``extra``, per-skill settings) are plain dicts.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from glaze.core.types import Permission, RiskLevel
from glaze.version import WAKE_WORD_DEFAULT


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


# --------------------------------------------------------------------------- #
# Paths & general
# --------------------------------------------------------------------------- #
def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _default_data_dir() -> Path:
    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming"
        return Path(base) / "glaze"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "glaze"
    base = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
    return Path(base) / "glaze"


class PathsConfig(_Section):
    """Where Glaze keeps state.  All paths are expanded and created at startup."""

    data_dir: Path = Field(default_factory=_default_data_dir, description="Databases and state.")
    logs_dir: Path | None = Field(default=None, description="Defaults to <data_dir>/logs.")
    cache_dir: Path | None = Field(default=None, description="Defaults to <data_dir>/cache.")
    skills_dir: Path | None = Field(
        default=None, description="User skills; defaults to <data_dir>/skills."
    )
    workspace: Path = Field(
        default_factory=lambda: Path.home(),
        description="Default working directory for file and shell tools.",
    )

    @model_validator(mode="after")
    def _derive(self) -> PathsConfig:
        object.__setattr__(self, "data_dir", Path(self.data_dir).expanduser())
        for name, default in (
            ("logs_dir", self.data_dir / "logs"),
            ("cache_dir", self.data_dir / "cache"),
            ("skills_dir", self.data_dir / "skills"),
        ):
            value = getattr(self, name)
            object.__setattr__(self, name, Path(value).expanduser() if value else default)
        object.__setattr__(self, "workspace", Path(self.workspace).expanduser())
        return self

    def ensure(self) -> PathsConfig:
        """Create the directories Glaze writes to."""
        for path in (self.data_dir, self.logs_dir, self.cache_dir, self.skills_dir):
            if path:
                Path(path).mkdir(parents=True, exist_ok=True)
        return self


class GeneralConfig(_Section):
    """Who the assistant is talking to, and how it should present itself."""

    assistant_name: str = "Glaze"
    user_name: str | None = Field(default=None, description="Used to personalise responses.")
    language: str = Field(default="en", description="BCP-47 language tag for STT/TTS and replies.")
    timezone: str | None = Field(default=None, description="IANA timezone; auto-detected if unset.")
    persona: str = Field(
        default=(
            "A calm, competent desktop copilot. Concise by default, explains itself when the "
            "action is risky or the user asks."
        ),
        description="Free-text personality appended to the system prompt.",
    )
    verbosity: Literal["terse", "normal", "explanatory"] = "normal"


# --------------------------------------------------------------------------- #
# LLM
# --------------------------------------------------------------------------- #
class ProviderConfig(_Section):
    """One configured LLM backend.

    ``type`` selects the registered adapter (``openai``, ``anthropic``,
    ``gemini``, ``ollama``, ``lmstudio``, ``openrouter``, ``openai_compatible``,
    ``scripted``); ``model`` is passed through verbatim.
    """

    type: str = "openai_compatible"
    model: str = "gpt-4o-mini"
    api_key: str | None = None
    base_url: str | None = None
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, gt=0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    timeout: float = Field(default=120.0, gt=0)
    supports_tools: bool | None = Field(
        default=None,
        description="Override tool-calling capability detection for exotic endpoints.",
    )
    supports_vision: bool | None = None
    max_context: int | None = Field(default=None, gt=0)
    headers: dict[str, str] = Field(default_factory=dict)
    extra: dict[str, Any] = Field(
        default_factory=dict, description="Provider-specific body parameters."
    )


class LLMConfig(_Section):
    """Provider selection and routing.

    ``roles`` lets different parts of the agent use different models — a cheap
    fast model for summarising, a strong one for planning — without any code
    change.  Unmapped roles fall back to ``default``.
    """

    default: str = "local"
    fallbacks: list[str] = Field(
        default_factory=list,
        description="Providers tried in order when the primary fails.",
    )
    roles: dict[str, str] = Field(
        default_factory=dict,
        description="Role → provider name (roles: agent, planner, summarizer, vision, embed).",
    )
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)
    stream: bool = True
    max_retries: int = Field(default=3, ge=1, le=10)
    parallel_tool_calls: bool = True

    @model_validator(mode="after")
    def _check_default_exists(self) -> LLMConfig:
        if self.providers and self.default not in self.providers:
            raise ValueError(
                f"llm.default={self.default!r} is not defined in llm.providers "
                f"(available: {', '.join(sorted(self.providers)) or 'none'})"
            )
        for role, name in self.roles.items():
            if self.providers and name not in self.providers:
                raise ValueError(f"llm.roles.{role}={name!r} is not defined in llm.providers")
        for name in self.fallbacks:
            if self.providers and name not in self.providers:
                raise ValueError(f"llm.fallbacks contains unknown provider {name!r}")
        return self

    def for_role(self, role: str) -> str:
        return self.roles.get(role, self.default)


# --------------------------------------------------------------------------- #
# Memory
# --------------------------------------------------------------------------- #
class EmbeddingsConfig(_Section):
    """Embedding backend for semantic memory search.

    ``hashing`` is the default: deterministic, offline, zero dependencies and
    good enough for recall over a personal memory store.  Swap in ``openai`` or
    ``ollama`` for better semantics.
    """

    provider: Literal["hashing", "openai", "ollama", "lmstudio"] = "hashing"
    model: str = "text-embedding-3-small"
    dimensions: int = Field(default=384, ge=32, le=4096)
    base_url: str | None = None
    api_key: str | None = None
    batch_size: int = Field(default=32, ge=1)


class MemoryConfig(_Section):
    enabled: bool = True
    database: Path | None = Field(default=None, description="Defaults to <data_dir>/memory.db")
    short_term_max_tokens: int = Field(default=6000, ge=512)
    short_term_max_messages: int = Field(default=60, ge=4)
    summarize_after_tokens: int = Field(
        default=4500, ge=256, description="Older turns are summarised past this budget."
    )
    recall_top_k: int = Field(default=6, ge=1, le=50)
    recall_min_score: float = Field(default=0.15, ge=0.0, le=1.0)
    episodic: bool = True
    semantic: bool = True
    long_term: bool = True
    retention_days: int | None = Field(
        default=None, description="Prune records older than this; null keeps everything."
    )
    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)


# --------------------------------------------------------------------------- #
# Planning & agent
# --------------------------------------------------------------------------- #
class PlannerConfig(_Section):
    """How much up-front planning happens before tools run."""

    mode: Literal["auto", "always", "never"] = Field(
        default="auto",
        description=(
            "'auto' plans only for multi-step requests, 'always' plans everything, "
            "'never' goes straight to the ReAct loop."
        ),
    )
    max_steps: int = Field(default=12, ge=1, le=100)
    allow_parallel: bool = True
    max_parallel: int = Field(default=3, ge=1, le=16)
    replan_on_failure: bool = True
    max_replans: int = Field(default=2, ge=0, le=10)
    step_retries: int = Field(default=2, ge=0, le=10)
    complexity_threshold: int = Field(
        default=2,
        ge=1,
        description="In 'auto' mode, plan when the estimated step count meets this.",
    )


class AgentConfig(_Section):
    max_iterations: int = Field(default=16, ge=1, le=200)
    max_consecutive_errors: int = Field(default=3, ge=1, le=20)
    parallel_tools: bool = True
    max_parallel_tools: int = Field(default=4, ge=1, le=32)
    tool_timeout: float = Field(default=120.0, gt=0)
    reflection: bool = Field(
        default=True, description="Reflect after each observation to decide continue/replan/finish."
    )
    stream_responses: bool = True
    include_memory: bool = True
    max_observation_chars: int = Field(default=8000, ge=500)
    system_prompt_extra: str | None = None
    verify_answers: bool = Field(
        default=True,
        description="Audit the answer against the goal before returning it. "
        "Costs one extra model call, and only when the outcome is in doubt.",
    )
    ask_when_unsure: bool = Field(
        default=True,
        description="Ask a clarifying question instead of guessing when confidence is low.",
    )
    max_visible_tools: int = Field(
        default=48,
        ge=4,
        le=512,
        description="Upper bound on tool schemas offered to the model per turn. "
        "Above this the router shortlists by relevance to the request.",
    )
    working_memory: bool = Field(
        default=True, description="Carry distilled facts between steps of a run."
    )
    rollback: bool = Field(
        default=True, description="Snapshot files before destructive tool calls so they can be undone."
    )
    planner: PlannerConfig = Field(default_factory=PlannerConfig)


# --------------------------------------------------------------------------- #
# Wake word & voice
# --------------------------------------------------------------------------- #
class WakeWordConfig(_Section):
    """Always-on, low-CPU trigger.

    The default engine is ``auto``: Glaze picks the best *installed* offline
    engine (Porcupine → openWakeWord → energy gate) and falls back to
    push-to-talk if none is available, so it never silently stops responding.
    """

    enabled: bool = True
    engine: Literal["auto", "porcupine", "openwakeword", "energy", "push_to_talk", "null"] = "auto"
    keyword: str = WAKE_WORD_DEFAULT
    aliases: list[str] = Field(
        default_factory=lambda: ["glaze", "glace", "glazed"],
        description="Homophones accepted by transcription-based engines.",
    )
    sensitivity: float = Field(
        default=0.6, ge=0.0, le=1.0, description="Higher = more triggers, more false positives."
    )
    min_confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    cooldown_s: float = Field(
        default=1.5, ge=0.0, description="Ignore repeat triggers within this window."
    )
    consecutive_frames: int = Field(
        default=1,
        ge=1,
        le=10,
        description="Frames above threshold required to fire; raise it to ignore background chatter.",
    )
    frame_ms: int = Field(default=32, ge=10, le=120)
    input_device: str | int | None = None
    access_key: str | None = Field(default=None, description="Porcupine access key.")
    model_path: Path | None = None
    push_to_talk: bool = False
    hotkey: str = "ctrl+space"
    resume_listening_s: float = Field(
        default=8.0,
        ge=0.0,
        description="Seconds after a reply during which follow-ups need no wake word.",
    )


class SttConfig(_Section):
    provider: Literal["auto", "faster_whisper", "whisper_api", "vosk", "null"] = "auto"
    model: str = "base"
    language: str | None = None
    device: Literal["auto", "cpu", "cuda"] = "auto"
    compute_type: str = "int8"
    base_url: str | None = None
    api_key: str | None = None
    sample_rate: int = 16000
    streaming: bool = True


class TtsConfig(_Section):
    provider: Literal["auto", "piper", "openai", "elevenlabs", "system", "null"] = "auto"
    voice: str = "default"
    model: str | None = None
    rate: float = Field(default=1.0, gt=0.1, le=4.0)
    volume: float = Field(default=1.0, ge=0.0, le=1.0)
    base_url: str | None = None
    api_key: str | None = None
    streaming: bool = True


class VadConfig(_Section):
    backend: Literal["auto", "webrtc", "energy", "null"] = "auto"
    aggressiveness: int = Field(default=2, ge=0, le=3)
    energy_threshold: float = Field(default=0.02, ge=0.0, le=1.0)
    silence_ms: int = Field(default=700, ge=100, description="Silence that ends an utterance.")
    min_speech_ms: int = Field(default=200, ge=50)


class VoiceConfig(_Section):
    """Full-duplex speech interaction."""

    enabled: bool = False
    input_device: str | int | None = None
    output_device: str | int | None = None
    barge_in: bool = Field(
        default=True, description="Stop speaking the moment the user starts talking."
    )
    greeting: str | None = "Yes?"
    max_utterance_s: float = Field(default=30.0, gt=0)
    listen_timeout_s: float = Field(default=8.0, gt=0)
    stt: SttConfig = Field(default_factory=SttConfig)
    tts: TtsConfig = Field(default_factory=TtsConfig)
    vad: VadConfig = Field(default_factory=VadConfig)


class VisionConfig(_Section):
    enabled: bool = True
    capture_backend: Literal["auto", "mss", "pillow", "null"] = "auto"
    ocr_engine: Literal["auto", "tesseract", "easyocr", "null"] = "auto"
    monitor: int = Field(default=0, ge=0, description="0 = all monitors, 1 = primary, …")
    max_image_dimension: int = Field(default=1600, ge=256)
    ocr_language: str = "eng"
    element_detection: bool = Field(
        default=True, description="Combine OCR boxes with contour detection to ground UI clicks."
    )


# --------------------------------------------------------------------------- #
# Safety, skills, logging, scheduler
# --------------------------------------------------------------------------- #
class SafetyConfig(_Section):
    """Permission grants, risk thresholds and sandboxes.

    ``permissions`` is the master switch: a skill whose declared permission is
    not granted here cannot run at all, regardless of the other settings.
    """

    permissions: list[str] = Field(
        default_factory=lambda: [
            Permission.FILESYSTEM_READ.value,
            Permission.SYSTEM_INFO.value,
            Permission.CLIPBOARD.value,
            Permission.NETWORK.value,
            Permission.NOTIFICATIONS.value,
            Permission.MEMORY_WRITE.value,
            Permission.NOTES.value,
            Permission.TASKS.value,
            Permission.VCS_READ.value,
        ]
    )
    confirm_at: str = Field(default="high", description="Risk level requiring confirmation.")
    deny_at: str | None = Field(default=None, description="Risk level refused outright.")
    approvals: Literal["console", "auto", "deny", "callback"] = "console"
    approval_timeout_s: float | None = 120.0
    allow: list[str] = Field(
        default_factory=list, description="Tool name globs that never need confirmation."
    )
    confirm: list[str] = Field(
        default_factory=list, description="Tool name globs that always need confirmation."
    )
    deny: list[str] = Field(default_factory=list, description="Tool name globs that are blocked.")
    allowed_paths: list[Path] = Field(
        default_factory=list, description="Restrict file tools to these roots (empty = home)."
    )
    denied_paths: list[Path] = Field(default_factory=list)
    shell_allowlist: list[str] = Field(default_factory=list)
    shell_denylist: list[str] = Field(
        default_factory=lambda: ["mkfs", "dd", "shutdown", "reboot", "fdisk", "diskutil"]
    )
    dry_run: bool = Field(default=False, description="Confirm every side effect, run nothing.")

    @field_validator("confirm_at")
    @classmethod
    def _validate_confirm(cls, value: str) -> str:
        RiskLevel.parse(value)
        return value

    @field_validator("deny_at")
    @classmethod
    def _validate_deny(cls, value: str | None) -> str | None:
        if value is not None:
            RiskLevel.parse(value)
        return value

    @field_validator("permissions")
    @classmethod
    def _validate_permissions(cls, values: list[str]) -> list[str]:
        for value in values:
            if value == "*":
                continue
            Permission.parse(value)
        return values

    def granted_permissions(self) -> set[Permission]:
        if "*" in self.permissions:
            return set(Permission)
        return {Permission.parse(p) for p in self.permissions}


class SkillsConfig(_Section):
    """Which skill packages are loaded, and their per-skill settings."""

    enabled: list[str] = Field(
        default_factory=lambda: ["*"],
        description="Skill name globs to load; '*' loads everything discovered.",
    )
    disabled: list[str] = Field(default_factory=list)
    paths: list[Path] = Field(
        default_factory=list, description="Extra directories scanned for skills."
    )
    autoload_builtin: bool = True
    hot_reload: bool = Field(
        default=False, description="Watch skill directories and reload on change."
    )
    settings: dict[str, dict[str, Any]] = Field(
        default_factory=dict, description="Per-skill configuration, keyed by skill name."
    )


class LoggingConfig(_Section):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    directory: Path | None = None
    json_file: bool = True
    console: bool = True
    verbose: bool = Field(default=False, description="Include structured fields on the console.")
    debug: bool = Field(default=False, description="Shorthand for level=DEBUG + verbose.")
    redact_secrets: bool = True
    max_bytes: int = Field(default=10 * 1024 * 1024, ge=1024)
    backup_count: int = Field(default=5, ge=0)
    log_prompts: bool = Field(
        default=True, description="Persist full prompts and completions to the JSON log."
    )

    @model_validator(mode="after")
    def _apply_debug(self) -> LoggingConfig:
        if self.debug:
            object.__setattr__(self, "level", "DEBUG")
            object.__setattr__(self, "verbose", True)
        return self


class ScheduledTaskConfig(_Section):
    """An autonomous background routine."""

    name: str
    prompt: str
    every: str | None = Field(default=None, description="Interval like '15m', '2h', '1d'.")
    at: str | None = Field(default=None, description="Daily wall-clock time, 'HH:MM'.")
    enabled: bool = True
    announce: bool = Field(default=False, description="Speak/print the result when it finishes.")


class TriggersConfig(_Section):
    """Proactivity: when Glaze may say something you did not ask for."""

    enabled: bool = Field(
        default=True,
        description="Let triggers raise suggestions. They only ever propose; "
        "nothing runs until you accept it.",
    )
    quiet_hours: bool = Field(
        default=True, description="Say nothing unprompted between the hours below."
    )
    quiet_start: str = Field(default="22:00", pattern=r"^\d{1,2}:\d{2}$")
    quiet_end: str = Field(default="08:00", pattern=r"^\d{1,2}:\d{2}$")
    max_pending: int = Field(
        default=5, ge=1, le=50, description="Suggestions allowed to queue up unread."
    )
    min_gap_minutes: float = Field(
        default=5.0, gt=0, description="Minimum gap between non-urgent suggestions."
    )
    sweep_interval_s: float = Field(
        default=300.0, gt=0, description="How often state-watching triggers are evaluated."
    )
    disabled: list[str] = Field(
        default_factory=list, description="Trigger names to switch off entirely."
    )


class SchedulerConfig(_Section):
    enabled: bool = False
    tasks: list[ScheduledTaskConfig] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Root
# --------------------------------------------------------------------------- #
class AppConfig(_Section):
    """The complete Glaze configuration tree."""

    version: int = 1
    general: GeneralConfig = Field(default_factory=GeneralConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    voice: VoiceConfig = Field(default_factory=VoiceConfig)
    wakeword: WakeWordConfig = Field(default_factory=WakeWordConfig)
    vision: VisionConfig = Field(default_factory=VisionConfig)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)
    skills: SkillsConfig = Field(default_factory=SkillsConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)
    triggers: TriggersConfig = Field(default_factory=TriggersConfig)

    #: Populated by the loader; never set in a config file.
    source_path: Path | None = Field(default=None, exclude=True)

    @model_validator(mode="after")
    def _derive_paths(self) -> AppConfig:
        if self.logging.directory is None:
            self.logging.directory = self.paths.logs_dir
        if self.memory.database is None:
            self.memory.database = self.paths.data_dir / "memory.db"
        if not self.safety.allowed_paths:
            # Default sandbox: the home tree plus wherever Glaze was launched
            # from. Running it inside a project outside $HOME is normal, and
            # silently refusing every file there is more confusing than useful.
            roots = [Path.home()]
            cwd = Path.cwd().resolve()
            if not _is_within(cwd, Path.home()):
                roots.append(cwd)
            self.safety.allowed_paths = roots
        if self.paths.skills_dir and self.paths.skills_dir not in self.skills.paths:
            self.skills.paths = [*self.skills.paths, self.paths.skills_dir]
        return self

    def secrets(self) -> list[str]:
        """Every credential in the tree, for redaction registration."""
        found: list[str] = []
        for provider in self.llm.providers.values():
            if provider.api_key:
                found.append(provider.api_key)
        for candidate in (
            self.memory.embeddings.api_key,
            self.voice.stt.api_key,
            self.voice.tts.api_key,
            self.wakeword.access_key,
        ):
            if candidate:
                found.append(candidate)
        return found

    def summary(self) -> dict[str, Any]:
        """Short, secret-free overview used by ``glaze doctor``."""
        return {
            "assistant": self.general.assistant_name,
            "llm": f"{self.llm.default} ({self.llm.providers.get(self.llm.default).model})"
            if self.llm.default in self.llm.providers
            else self.llm.default,
            "providers": sorted(self.llm.providers),
            "wake_word": self.wakeword.keyword if self.wakeword.enabled else "disabled",
            "voice": self.voice.enabled,
            "memory": self.memory.enabled,
            "skills": self.skills.enabled,
            "permissions": self.safety.permissions,
            "confirm_at": self.safety.confirm_at,
            "data_dir": str(self.paths.data_dir),
            "config_file": str(self.source_path) if self.source_path else "(defaults)",
        }


__all__ = [
    "AgentConfig",
    "AppConfig",
    "EmbeddingsConfig",
    "GeneralConfig",
    "LLMConfig",
    "LoggingConfig",
    "MemoryConfig",
    "PathsConfig",
    "PlannerConfig",
    "ProviderConfig",
    "SafetyConfig",
    "ScheduledTaskConfig",
    "SchedulerConfig",
    "SkillsConfig",
    "SttConfig",
    "TtsConfig",
    "VadConfig",
    "VisionConfig",
    "VoiceConfig",
    "WakeWordConfig",
]
