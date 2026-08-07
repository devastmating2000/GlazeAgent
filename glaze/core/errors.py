"""Exception hierarchy for Glaze.

Every failure raised by the framework derives from :class:`GlazeError` so that
embedders can catch a single base class.  Errors carry a machine readable
``code`` and a free-form ``details`` mapping; the agent loop feeds those back to
the model as observations, which is what makes self-recovery possible.
"""

from __future__ import annotations

from typing import Any


class GlazeError(Exception):
    """Base class for all Glaze errors."""

    #: Stable, machine readable identifier used in logs and model observations.
    code: str = "glaze_error"
    #: Whether retrying the same operation could plausibly succeed.
    retryable: bool = False

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        details: dict[str, Any] | None = None,
        retryable: bool | None = None,
        cause: BaseException | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code
        if retryable is not None:
            self.retryable = retryable
        self.details: dict[str, Any] = details or {}
        if cause is not None:
            self.__cause__ = cause

    def to_dict(self) -> dict[str, Any]:
        """Serialise the error for logs, events and model observations."""
        return {
            "error": type(self).__name__,
            "code": self.code,
            "message": self.message,
            "retryable": self.retryable,
            "details": self.details,
        }

    def __str__(self) -> str:  # pragma: no cover - trivial
        if self.details:
            return f"{self.message} ({self.details})"
        return self.message


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
class ConfigError(GlazeError):
    """Raised when configuration is missing, malformed or contradictory."""

    code = "config_error"


class DependencyMissing(GlazeError):
    """An optional third-party dependency is required but not installed.

    Glaze keeps heavy packages (audio, vision, desktop automation) optional so
    the core stays installable everywhere.  Anything that needs one raises this
    with an actionable ``pip install`` hint instead of an ``ImportError``.
    """

    code = "dependency_missing"

    def __init__(self, package: str, *, feature: str, extra: str | None = None) -> None:
        hint = f"pip install 'glaze-agent[{extra}]'" if extra else f"pip install {package}"
        super().__init__(
            f"{feature} requires the optional dependency {package!r}. Install it with: {hint}",
            details={"package": package, "feature": feature, "extra": extra},
        )
        self.package = package
        self.feature = feature
        self.extra = extra


# --------------------------------------------------------------------------- #
# Providers / LLM
# --------------------------------------------------------------------------- #
class ProviderError(GlazeError):
    """Base class for provider (LLM, STT, TTS, wake word) failures."""

    code = "provider_error"


class ProviderNotFound(ProviderError):
    """A provider was requested by name but is not registered."""

    code = "provider_not_found"


class LLMError(ProviderError):
    """The language model backend failed to produce a completion."""

    code = "llm_error"


class LLMTimeout(LLMError):
    code = "llm_timeout"
    retryable = True


class RateLimitError(LLMError):
    """Provider rate limit hit; the router will back off and/or fail over."""

    code = "rate_limited"
    retryable = True

    def __init__(self, message: str, *, retry_after: float | None = None, **kwargs: Any) -> None:
        super().__init__(message, **kwargs)
        self.retry_after = retry_after


class AuthenticationError(ProviderError):
    code = "authentication_error"


class ContextWindowExceeded(LLMError):
    code = "context_window_exceeded"


# --------------------------------------------------------------------------- #
# Tools & skills
# --------------------------------------------------------------------------- #
class ToolError(GlazeError):
    code = "tool_error"


class ToolNotFound(ToolError):
    code = "tool_not_found"


class ToolValidationError(ToolError):
    """The model called a tool with arguments that failed schema validation."""

    code = "tool_validation_error"


class ToolExecutionError(ToolError):
    code = "tool_execution_error"


class ToolTimeout(ToolError):
    code = "tool_timeout"
    retryable = True


class SkillError(GlazeError):
    code = "skill_error"


class SkillLoadError(SkillError):
    code = "skill_load_error"


# --------------------------------------------------------------------------- #
# Safety
# --------------------------------------------------------------------------- #
class SafetyError(GlazeError):
    code = "safety_error"


class PermissionDenied(SafetyError):
    """A tool asked for a capability the user has not granted."""

    code = "permission_denied"


class ApprovalDenied(SafetyError):
    """A high-impact action was refused by the user."""

    code = "approval_denied"


class ApprovalTimeout(SafetyError):
    code = "approval_timeout"


class SandboxViolation(SafetyError):
    """An action tried to escape its configured sandbox (path, host, command)."""

    code = "sandbox_violation"


# --------------------------------------------------------------------------- #
# Memory / planning / agent
# --------------------------------------------------------------------------- #
class MemoryStoreError(GlazeError):
    code = "memory_error"


class PlanningError(GlazeError):
    code = "planning_error"


class PlanValidationError(PlanningError):
    code = "plan_validation_error"


class AgentError(GlazeError):
    code = "agent_error"


class MaxIterationsExceeded(AgentError):
    """The ReAct loop hit its iteration budget without finishing."""

    code = "max_iterations_exceeded"


class Cancelled(GlazeError):
    """The user (or a barge-in) cancelled the running task."""

    code = "cancelled"


# --------------------------------------------------------------------------- #
# Audio / IO
# --------------------------------------------------------------------------- #
class AudioError(GlazeError):
    code = "audio_error"


class DeviceNotFound(AudioError):
    code = "device_not_found"


__all__ = [
    "AgentError",
    "ApprovalDenied",
    "ApprovalTimeout",
    "AudioError",
    "AuthenticationError",
    "Cancelled",
    "ConfigError",
    "ContextWindowExceeded",
    "DependencyMissing",
    "DeviceNotFound",
    "GlazeError",
    "LLMError",
    "LLMTimeout",
    "MaxIterationsExceeded",
    "MemoryStoreError",
    "PermissionDenied",
    "PlanValidationError",
    "PlanningError",
    "ProviderError",
    "ProviderNotFound",
    "RateLimitError",
    "SafetyError",
    "SandboxViolation",
    "SkillError",
    "SkillLoadError",
    "ToolError",
    "ToolExecutionError",
    "ToolNotFound",
    "ToolTimeout",
    "ToolValidationError",
]
