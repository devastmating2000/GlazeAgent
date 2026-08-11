"""Settings: changing how the agent is configured, while it is running.

A desktop app that cannot change the model is a demo. This module is what lets
the interface switch provider, re-key a backend, point it at another endpoint
and turn agent behaviour on and off — without restarting the process and without
the UI knowing a single field name.

Three ideas hold it together.

**The schema is the interface.** Editable sections are described by the same
Pydantic models the config file is validated against, and their JSON schema is
handed to the UI verbatim. A new setting in :mod:`glaze.config.schema` appears
in the settings window with its title, type, bounds and description already
correct, because there is no second description of it anywhere.

**Validate, then apply, then persist — in that order.** A patch is validated by
constructing the section model from the merged values, so a bad value is
rejected before anything is mutated. Only then is the live object updated, and
only then is the file written. A settings dialog that half-applies a change and
leaves the agent in a state no config file could produce is worse than one that
refuses.

**Secrets go one way.** Keys enter from the UI and are written to the config
file; they never come back out. What the interface is told is whether a key is
set and its last four characters, which is enough to tell "wrong key" from "no
key" and not enough to leak one to a screen recording.
"""

from __future__ import annotations

import asyncio
import contextlib
from datetime import time as dtime
from datetime import timedelta
from pathlib import Path
from typing import Any

import yaml

from glaze.config.loader import default_config_path
from glaze.config.schema import (
    AgentConfig,
    AppConfig,
    GeneralConfig,
    LoggingConfig,
    MemoryConfig,
    ProviderConfig,
    SafetyConfig,
    TriggersConfig,
    VisionConfig,
    VoiceConfig,
)
from glaze.core.errors import GlazeError
from glaze.core.types import JSONObject
from glaze.llm.registry import available_providers, get_provider_class
from glaze.observability.logging import get_logger

_log = get_logger("server.settings")


class SettingsError(GlazeError):
    code = "settings_error"


#: Sections the desktop may edit, in the order the settings window shows them.
#:
#: ``paths`` and ``llm`` are absent on purpose. The workspace moves by opening a
#: project, and providers have their own editor below — a generic form is the
#: wrong shape for a dict of credentialed backends.
EDITABLE: tuple[tuple[str, type[Any], str], ...] = (
    ("general", GeneralConfig, "Who the assistant is and how it speaks."),
    ("agent", AgentConfig, "How hard it thinks, and how much it is allowed to try."),
    ("safety", SafetyConfig, "What it may do, and what it must ask about first."),
    ("memory", MemoryConfig, "What it remembers between sessions."),
    ("triggers", TriggersConfig, "When it may speak without being asked."),
    ("voice", VoiceConfig, "Speech in and speech out."),
    ("vision", VisionConfig, "Screen capture, OCR and UI grounding."),
    ("logging", LoggingConfig, "What is written to the log, and how much."),
)

EDITABLE_BY_NAME: dict[str, type[Any]] = {name: model for name, model, _ in EDITABLE}

#: What the UI is shown in place of a stored secret.
REDACTED = "••••••••"

_SECRET_FIELDS = frozenset({"api_key", "access_key", "token", "password", "secret"})

#: Starting points offered when adding a provider. Not a catalogue of every
#: model a backend has ever had — that goes stale in a week and the field is
#: free text anyway. These are the ones worth defaulting to.
SUGGESTED_MODELS: dict[str, tuple[str, ...]] = {
    "openai": ("gpt-4o", "gpt-4o-mini", "o3-mini"),
    "anthropic": (
        "claude-sonnet-4-5",
        "claude-opus-4-1",
        "claude-haiku-4-5",
    ),
    "gemini": ("gemini-2.0-flash", "gemini-1.5-pro"),
    "google": ("gemini-2.0-flash", "gemini-1.5-pro"),
    "ollama": ("llama3.1", "qwen2.5-coder", "deepseek-r1"),
    "lmstudio": ("local-model",),
    "openrouter": ("anthropic/claude-sonnet-4.5", "openai/gpt-4o"),
    "openai_compatible": ("gpt-4o-mini",),
    "local": ("local-model",),
    "vllm": ("local-model",),
}

#: Roles the router understands. Anything unmapped falls back to the default.
ROLES: tuple[str, ...] = ("agent", "planner", "summarizer", "vision", "embed")

#: A connection probe should answer "is this reachable and authorised" in the
#: time someone is willing to watch a spinner, not in the model's own time.
PROBE_TIMEOUT = 20.0


def _mask(secret: str | None) -> str:
    """Enough of a key to recognise it, not enough to use it."""
    if not secret:
        return ""
    return f"…{secret[-4:]}" if len(secret) > 4 else "…"


class SettingsService:
    """Reads and changes configuration on a running :class:`GlazeApp`."""

    def __init__(self, app: Any) -> None:
        self.app = app

    @property
    def config(self) -> AppConfig:
        return self.app.config

    # -- reads ---------------------------------------------------------------- #
    def sections(self) -> list[JSONObject]:
        """Every editable section: its schema, and its current values.

        The schema comes straight from Pydantic, so the form the UI draws is
        generated from the same declaration that validates the file on disk.
        """
        payload: list[JSONObject] = []
        for name, model, description in EDITABLE:
            section = getattr(self.config, name)
            payload.append(
                {
                    "name": name,
                    "title": name.replace("_", " ").title(),
                    "description": description,
                    "schema": model.model_json_schema(),
                    "values": _redact_values(section.model_dump(mode="json")),
                }
            )
        return payload

    def provider_types(self) -> list[JSONObject]:
        """Adapters this build can instantiate, with what each one needs."""
        types: list[JSONObject] = []
        for name in available_providers():
            if name in {"scripted", "mock"}:
                continue  # a test double is not something to configure
            try:
                cls = get_provider_class(name)
            except GlazeError:  # pragma: no cover - registry is consistent
                continue
            base_url = getattr(cls, "default_base_url", "")
            types.append(
                {
                    "type": name,
                    "requires_key": bool(getattr(cls, "requires_api_key", False)),
                    "default_base_url": base_url,
                    "local": _is_local(base_url),
                    "models": list(SUGGESTED_MODELS.get(name, ())),
                }
            )
        return types

    def providers(self) -> JSONObject:
        """The configured backends, the roles they serve, and what is selectable."""
        llm = self.config.llm
        configured = [
            {
                "name": name,
                "type": spec.type,
                "model": spec.model,
                "base_url": spec.base_url or getattr(
                    _provider_class(spec.type), "default_base_url", ""
                ),
                "has_key": bool(spec.api_key),
                "key_hint": _mask(spec.api_key),
                "temperature": spec.temperature,
                "max_tokens": spec.max_tokens,
                "active": name == llm.default,
                "fallback": name in llm.fallbacks,
                "roles": sorted(role for role, target in llm.roles.items() if target == name),
                "models": list(SUGGESTED_MODELS.get(spec.type, ())),
            }
            for name, spec in llm.providers.items()
        ]
        configured.sort(key=lambda entry: (not entry["active"], str(entry["name"])))
        return {
            "default": llm.default,
            "providers": configured,
            "fallbacks": list(llm.fallbacks),
            "roles": {role: llm.for_role(role) for role in ROLES},
            "types": self.provider_types(),
            "stream": llm.stream,
            "source": str(self.config.source_path) if self.config.source_path else "",
        }

    # -- provider changes ------------------------------------------------------ #
    async def select_provider(self, name: str) -> JSONObject:
        """Make ``name`` the default the agent talks to."""
        if name not in self.config.llm.providers:
            raise SettingsError(f"{name!r} is not a configured provider")
        self.config.llm.default = name
        await self._reload(name)
        _log.info("default provider changed", extra={"provider": name})
        return self.providers()

    async def set_model(self, name: str, model: str) -> JSONObject:
        """Point one provider at a different model."""
        spec = self.config.llm.providers.get(name)
        if spec is None:
            raise SettingsError(f"{name!r} is not a configured provider")
        if not model.strip():
            raise SettingsError("a model name is required")
        spec.model = model.strip()
        await self._reload(name)
        return self.providers()

    async def upsert_provider(self, name: str, values: JSONObject) -> JSONObject:
        """Add a provider, or change one that exists.

        An omitted ``api_key`` keeps the stored one, so saving a form that shows
        a masked key does not wipe the credential behind it. An empty string is
        a deliberate clear.
        """
        key = name.strip()
        if not key:
            raise SettingsError("a provider needs a name")
        if not key.replace("_", "").replace("-", "").isalnum():
            raise SettingsError(
                f"{key!r} is not a usable provider name — letters, digits, - and _ only"
            )

        existing = self.config.llm.providers.get(key)
        merged: JSONObject = existing.model_dump() if existing else {}
        for field, value in values.items():
            if field == "api_key" and value is None:
                continue  # not supplied by the form; keep what is stored
            merged[field] = value
        merged.pop("name", None)

        type_name = str(merged.get("type") or "openai_compatible")
        try:
            get_provider_class(type_name)
        except GlazeError as exc:
            raise SettingsError(str(exc)) from exc

        try:
            spec = ProviderConfig.model_validate(merged)
        except Exception as exc:  # noqa: BLE001 - reported to the UI as a message
            raise SettingsError(_describe(exc)) from exc

        self.config.llm.providers[key] = spec
        if len(self.config.llm.providers) == 1:
            # The first provider configured is the one to use; making the user
            # add it and then also select it is a step with one possible answer.
            self.config.llm.default = key
        await self._reload(key)
        _log.info("provider saved", extra={"provider": key, "type": spec.type})
        return self.providers()

    async def remove_provider(self, name: str) -> JSONObject:
        """Forget a provider, refusing to leave the agent with nothing to talk to."""
        llm = self.config.llm
        if name not in llm.providers:
            raise SettingsError(f"{name!r} is not a configured provider")
        if len(llm.providers) == 1:
            raise SettingsError(
                "that is the only configured provider — add another before removing it"
            )
        # Order matters. ``LLMConfig`` validates on assignment and its rules are
        # cross-field: every role, fallback and default must name a provider
        # that exists. Removing the provider first would make the very next
        # assignment fail against a model that still points at it, so the
        # references go first and the entry itself goes last.
        llm.roles = {role: target for role, target in llm.roles.items() if target != name}
        llm.fallbacks = [entry for entry in llm.fallbacks if entry != name]
        if llm.default == name:
            llm.default = next(other for other in llm.providers if other != name)
        llm.providers.pop(name)
        await self._reload(name)
        return self.providers()

    async def set_roles(self, roles: JSONObject) -> JSONObject:
        """Route parts of the agent to different providers.

        An empty value means "use the default", which is expressed by removing
        the mapping rather than pointing it at the default by name — otherwise
        changing the default silently leaves the role behind.
        """
        updated = dict(self.config.llm.roles)
        for role, target in roles.items():
            if role not in ROLES:
                raise SettingsError(f"unknown role {role!r}")
            name = str(target or "").strip()
            if not name:
                updated.pop(role, None)
                continue
            if name not in self.config.llm.providers:
                raise SettingsError(f"{name!r} is not a configured provider")
            updated[role] = name
        self.config.llm.roles = updated
        return self.providers()

    async def set_fallbacks(self, names: list[str]) -> JSONObject:
        """Set the chain tried when the primary provider fails."""
        for name in names:
            if name not in self.config.llm.providers:
                raise SettingsError(f"{name!r} is not a configured provider")
        self.config.llm.fallbacks = list(dict.fromkeys(names))
        return self.providers()

    async def probe(self, name: str) -> JSONObject:
        """Ask a provider to say one word, and report what happened.

        This is the difference between a settings dialog and a form: a key can
        be wrong, an endpoint can be down, and a local server can be off, and
        the only honest way to know is to try. The prompt is deliberately
        trivial so the check costs a token or two.
        """
        from glaze.llm.base import ChatMessage

        spec = self.config.llm.providers.get(name)
        if spec is None:
            raise SettingsError(f"{name!r} is not a configured provider")

        started = asyncio.get_running_loop().time()
        try:
            completion = await asyncio.wait_for(
                self.app.llm.complete(
                    [ChatMessage.user("Reply with the single word: ok")],
                    provider=name,
                    max_tokens=16,
                    temperature=0.0,
                ),
                PROBE_TIMEOUT,
            )
        except TimeoutError:
            return {
                "ok": False,
                "provider": name,
                "error": f"no response within {PROBE_TIMEOUT:.0f}s",
            }
        except Exception as exc:  # noqa: BLE001 - the failure *is* the result
            return {"ok": False, "provider": name, "error": _describe(exc)}

        return {
            "ok": True,
            "provider": name,
            "model": completion.model or spec.model,
            "reply": completion.text.strip()[:120],
            "latency_s": round(asyncio.get_running_loop().time() - started, 2),
            "tokens": completion.usage.total_tokens,
        }

    # -- section changes -------------------------------------------------------- #
    def patch(self, section: str, values: JSONObject) -> JSONObject:
        """Merge ``values`` into one config section, validating the whole result.

        Validation runs against the merged section rather than the incoming
        fields alone, because constraints are cross-field: ``quiet_start``
        without ``quiet_end`` is meaningless, and a planner mode is only valid
        beside a step count.
        """
        model = EDITABLE_BY_NAME.get(section)
        if model is None:
            raise SettingsError(
                f"{section!r} is not editable from the desktop "
                f"(editable: {', '.join(name for name, _, _ in EDITABLE)})"
            )
        current = getattr(self.config, section)
        merged = _deep_merge(current.model_dump(), _drop_redacted(values))
        try:
            updated = model.model_validate(merged)
        except Exception as exc:  # noqa: BLE001 - reported to the UI as a message
            raise SettingsError(_describe(exc)) from exc

        setattr(self.config, section, updated)
        applied = self._apply_live(section)
        _log.info("settings changed", extra={"section": section, "applied": applied})
        return {
            "section": section,
            "values": _redact_values(updated.model_dump(mode="json")),
            "applied": applied,
            "restart_required": not applied,
        }

    def _apply_live(self, section: str) -> bool:
        """Re-wire the running app for a changed section.

        Returns whether the change took effect now. Saying so is the point:
        a toggle that silently needs a restart is a toggle that looks broken.
        """
        config = self.config
        if section == "agent":
            options = self.app.executor.options
            options.default_timeout = config.agent.tool_timeout
            options.max_parallel = config.agent.max_parallel_tools
            options.parallel = config.agent.parallel_tools
            options.observation_limit = config.agent.max_observation_chars
            self.app.router.limit = config.agent.max_visible_tools
            return True
        if section == "safety":
            # The policy snapshots its rules at construction, so a changed
            # permission set means a new policy.
            self.app.rebuild_policy()
            return True
        if section == "logging":
            import logging

            logging.getLogger("glaze").setLevel(config.logging.level)
            return True
        if section == "triggers":
            engine = getattr(self.app, "triggers", None)
            if engine is None:
                # Proactivity was off when the app was built, so there is no
                # engine to re-point. Switching it on needs a restart, and
                # saying so beats a toggle that does nothing.
                return not config.triggers.enabled
            engine.enabled = config.triggers.enabled
            engine.max_pending = config.triggers.max_pending
            engine.min_gap = timedelta(minutes=config.triggers.min_gap_minutes)
            engine.quiet_hours.enabled = config.triggers.quiet_hours
            engine.quiet_hours.start = _parse_clock(config.triggers.quiet_start)
            engine.quiet_hours.end = _parse_clock(config.triggers.quiet_end)
            silenced = set(config.triggers.disabled)
            for trigger in engine.triggers:
                trigger.enabled = trigger.name not in silenced
            return True
        # ``general``, ``memory`` and ``vision`` are read from config at the
        # point of use, so they are already live. Voice owns running audio
        # devices, and changing those means restarting it.
        return section in {"general", "memory", "vision"}

    # -- persistence -------------------------------------------------------------- #
    def save(self, *, path: str | Path | None = None) -> Path:
        """Write the live configuration back to disk, secrets and all.

        The file is the user's own; masking keys on the way out would corrupt
        it. What is never written is the redaction placeholder — a value the UI
        did not change comes back as the real one because :meth:`patch` drops
        placeholders before merging.
        """
        target = Path(path).expanduser() if path else (self.config.source_path or default_config_path())
        target.parent.mkdir(parents=True, exist_ok=True)
        data = self.config.model_dump(mode="json", exclude_none=False)
        data.pop("source_path", None)
        text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True, default_flow_style=False)
        temporary = target.with_name(target.name + ".tmp")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(target)
        with contextlib.suppress(OSError):
            # A config file holds API keys; it has no business being world-readable.
            target.chmod(0o600)
        self.config.source_path = target
        _log.info("configuration saved", extra={"path": str(target)})
        return target

    # -- internals ------------------------------------------------------------------ #
    async def _reload(self, name: str | None = None) -> None:
        reload = getattr(self.app.llm, "reload", None)
        if reload is not None:
            await reload(name)

    def summary(self) -> JSONObject:
        """What the status bar shows: the active provider, in one line."""
        llm = self.config.llm
        spec = llm.providers.get(llm.default)
        return {
            "provider": llm.default,
            "type": spec.type if spec else "",
            "model": spec.model if spec else llm.default,
            "providers": sorted(llm.providers),
        }


def _provider_class(type_name: str) -> Any:
    try:
        return get_provider_class(type_name)
    except GlazeError:
        return object


def _parse_clock(value: str) -> dtime:
    hour, _, minute = value.partition(":")
    return dtime(int(hour), int(minute))


def _is_local(base_url: str) -> bool:
    return any(host in base_url for host in ("localhost", "127.0.0.1", "::1", "0.0.0.0"))


def _redact_values(values: Any) -> Any:
    """Replace secrets with a placeholder, recursively."""
    if isinstance(values, dict):
        return {
            key: REDACTED if key in _SECRET_FIELDS and value else _redact_values(value)
            for key, value in values.items()
        }
    if isinstance(values, list):
        return [_redact_values(item) for item in values]
    return values


def _drop_redacted(values: Any) -> Any:
    """Remove fields the UI sent back unchanged as placeholders.

    Without this, opening the settings window and pressing Save would overwrite
    every stored key with a row of bullets.
    """
    if isinstance(values, dict):
        return {
            key: _drop_redacted(value)
            for key, value in values.items()
            if not (key in _SECRET_FIELDS and value == REDACTED)
        }
    if isinstance(values, list):
        return [_drop_redacted(item) for item in values]
    return values


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in overlay.items():
        existing = result.get(key)
        if isinstance(existing, dict) and isinstance(value, dict):
            result[key] = _deep_merge(existing, value)
        else:
            result[key] = value
    return result


def _describe(exc: Exception) -> str:
    """A validation failure the way a person would say it."""
    errors = getattr(exc, "errors", None)
    if callable(errors):
        with contextlib.suppress(Exception):
            return "; ".join(
                f"{'.'.join(str(part) for part in item['loc']) or 'value'}: {item['msg']}"
                for item in errors()
            )[:500]
    return str(exc)[:500]


__all__ = [
    "EDITABLE",
    "EDITABLE_BY_NAME",
    "PROBE_TIMEOUT",
    "REDACTED",
    "ROLES",
    "SUGGESTED_MODELS",
    "SettingsError",
    "SettingsService",
]
