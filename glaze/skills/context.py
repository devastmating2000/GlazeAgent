"""Services handed to a skill at setup time."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from glaze.core.types import JSONObject

if TYPE_CHECKING:  # pragma: no cover - typing only
    from glaze.config.schema import AppConfig
    from glaze.core.events import EventBus
    from glaze.llm.router import LLMRouter
    from glaze.memory.manager import MemoryManager


@dataclass(slots=True)
class SkillContext:
    """What a skill may depend on.

    Deliberately narrow: skills get configuration, an event bus, an HTTP client
    and (optionally) the LLM and memory.  They do *not* get the tool executor or
    the safety policy — a skill cannot execute other tools or widen its own
    permissions.
    """

    #: This skill's slice of ``skills.settings.<name>``.
    settings: JSONObject = field(default_factory=dict)
    config: "AppConfig | None" = None
    events: "EventBus | None" = None
    http: Any = None
    llm: "LLMRouter | None" = None
    memory: "MemoryManager | None" = None
    #: Per-skill writable directory, created on demand.
    data_dir: Path | None = None

    def setting(self, key: str, default: Any = None) -> Any:
        return self.settings.get(key, default)

    def require(self, key: str) -> Any:
        """Fetch a mandatory setting, with an actionable error when absent."""
        if key not in self.settings or self.settings[key] in (None, ""):
            from glaze.core.errors import SkillLoadError

            raise SkillLoadError(
                f"missing required setting {key!r}",
                details={"setting": key},
            )
        return self.settings[key]

    def ensure_data_dir(self) -> Path:
        path = self.data_dir or Path.cwd() / ".glaze"
        path.mkdir(parents=True, exist_ok=True)
        return path


__all__ = ["SkillContext"]
