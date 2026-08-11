"""Primitive types shared across every layer of Glaze."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from enum import Enum
from typing import Any, TypeAlias

JSONValue: TypeAlias = "str | int | float | bool | list[JSONValue] | dict[str, JSONValue] | None"
JSONObject: TypeAlias = dict[str, Any]


def utc_now() -> datetime:
    """Timezone-aware ``now``; Glaze never stores naive timestamps."""
    return datetime.now(UTC)


def new_id(prefix: str = "") -> str:
    """Short, sortable-enough unique identifier used for runs, spans and records."""
    raw = uuid.uuid4().hex[:12]
    return f"{prefix}_{raw}" if prefix else raw


class RiskLevel(int, Enum):
    """How much damage an action could do if it goes wrong.

    The safety policy maps risk onto one of *allow*, *confirm* or *deny*.
    Ordering matters: comparisons like ``risk >= RiskLevel.HIGH`` are used
    throughout, so the enum derives from :class:`int`.
    """

    SAFE = 0
    """Read-only, no side effects (e.g. get the time)."""

    LOW = 1
    """Local side effects that are trivially reversible (write a scratch file)."""

    MEDIUM = 2
    """Meaningful side effects: move files, control apps, post notifications."""

    HIGH = 3
    """Hard to reverse or user-visible externally: delete files, send email."""

    CRITICAL = 4
    """Potentially destructive to the system: format disks, run installers."""

    @classmethod
    def parse(cls, value: str | int | RiskLevel) -> RiskLevel:
        if isinstance(value, RiskLevel):
            return value
        if isinstance(value, int):
            return cls(value)
        try:
            return cls[str(value).strip().upper()]
        except KeyError as exc:  # pragma: no cover - defensive
            raise ValueError(f"unknown risk level: {value!r}") from exc

    @property
    def label(self) -> str:
        return self.name.lower()


class Permission(str, Enum):
    """Capabilities a skill must declare before its tools can run.

    Permissions are coarse on purpose: they are what a *user* is asked to grant,
    not a fine-grained ACL.  Fine-grained limits (which paths, which commands)
    live in :mod:`glaze.safety.policy`.
    """

    FILESYSTEM_READ = "filesystem.read"
    FILESYSTEM_WRITE = "filesystem.write"
    SHELL_EXEC = "shell.exec"
    NETWORK = "network"
    DESKTOP_CONTROL = "desktop.control"
    SCREEN_CAPTURE = "screen.capture"
    CLIPBOARD = "clipboard"
    MICROPHONE = "microphone"
    CAMERA = "camera"
    NOTIFICATIONS = "notifications"
    LOCATION = "location"
    EMAIL_READ = "email.read"
    EMAIL_SEND = "email.send"
    CALENDAR = "calendar"
    MEDIA_CONTROL = "media.control"
    SYSTEM_INFO = "system.info"
    PROCESS_CONTROL = "process.control"
    MEMORY_WRITE = "memory.write"
    APP_CONTROL = "app.control"

    # Local personal stores. `notes` and `tasks` live in Glaze's own data
    # directory and are granted by default: they are reversible, private to
    # this machine, and an assistant that cannot keep a to-do list is much less
    # useful. `contacts` holds other people's details, so it stays opt-in.
    NOTES = "notes"
    TASKS = "tasks"
    CONTACTS = "contacts"

    # Source control. Reading history is separate from rewriting it or pushing.
    VCS_READ = "vcs.read"
    VCS_WRITE = "vcs.write"

    # Installing software is its own decision, distinct from running a command.
    PACKAGE_MANAGE = "package.manage"

    # Changing what the machine itself does: services, power state, registry.
    # Reading any of it falls under `system.info`; changing it does not, because
    # stopping a service or suspending the machine takes capability away from
    # whatever the user was doing.
    SYSTEM_CONTROL = "system.control"
    REGISTRY_READ = "registry.read"
    REGISTRY_WRITE = "registry.write"
    #: Driving a real browser: navigating, clicking, filling forms. Distinct
    #: from `network`, which is only fetching a URL.
    BROWSER_CONTROL = "browser.control"

    @classmethod
    def parse(cls, value: str | Permission) -> Permission:
        if isinstance(value, Permission):
            return value
        normalised = str(value).strip().lower().replace("_", ".")
        for member in cls:
            if member.value == normalised or member.name.lower() == str(value).strip().lower():
                return member
        raise ValueError(f"unknown permission: {value!r}")

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.value


class Modality(str, Enum):
    """How the user is currently interacting with the agent."""

    TEXT = "text"
    VOICE = "voice"
    API = "api"


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    BLOCKED = "blocked"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"
    CANCELLED = "cancelled"

    @property
    def terminal(self) -> bool:
        return self in {
            TaskStatus.SUCCEEDED,
            TaskStatus.FAILED,
            TaskStatus.SKIPPED,
            TaskStatus.CANCELLED,
        }


__all__ = [
    "JSONObject",
    "JSONValue",
    "Modality",
    "Permission",
    "RiskLevel",
    "TaskStatus",
    "new_id",
    "utc_now",
]
