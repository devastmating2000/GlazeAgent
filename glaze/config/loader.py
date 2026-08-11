"""Layered configuration loading.

Resolution order (later layers win):

1. packaged defaults (``glaze/config/defaults.yaml``)
2. the first config file found in :data:`CONFIG_SEARCH_PATHS` (or an explicit path)
3. ``GLAZE_*`` environment variables (``GLAZE_LLM__DEFAULT=openai``)
4. programmatic overrides passed to :func:`load_config`

String values support ``${VAR}`` and ``${VAR:-fallback}`` expansion, so a config
file can be committed to a repo while the keys live in the environment.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from glaze.config.schema import AppConfig
from glaze.core.errors import ConfigError

ENV_PREFIX = "GLAZE_"
NESTED_SEPARATOR = "__"

#: ``GLAZE_*`` variables that are *not* configuration.
#:
#: The env-override mechanism turns every ``GLAZE_SECTION__FIELD`` into a config
#: key, and ``AppConfig`` forbids unknown keys so that a typo fails loudly. That
#: is the right trade until something else in the project claims the same
#: prefix: the desktop shell reads ``GLAZE_PYTHON`` to know which interpreter to
#: spawn the agent with, and the agent it spawns inherits the variable — so
#: without this list, documenting that escape hatch would break every start that
#: used it.
NON_CONFIG_ENV = frozenset(
    {
        "GLAZE_CONFIG",  # selects the file rather than a setting
        "GLAZE_PYTHON",  # interpreter the desktop shell spawns the agent with
        "GLAZE_CWD",  # working directory for that child process
        "GLAZE_NO_VENV",  # launcher: use the current interpreter
        "GLAZE_NO_PAUSE",  # launcher: do not hold the window open on exit
    }
)

#: Searched in order; the first existing file wins.
CONFIG_SEARCH_PATHS: tuple[Path, ...] = (
    Path("glaze.yaml"),
    Path("glaze.toml"),
    Path("config/glaze.yaml"),
    Path("config/glaze.toml"),
    Path.home() / ".config" / "glaze" / "config.yaml",
    Path.home() / ".config" / "glaze" / "config.toml",
    Path.home() / ".glaze" / "config.yaml",
)

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
_PACKAGED_DEFAULTS = Path(__file__).with_name("defaults.yaml")
_EXAMPLE_CONFIG = Path(__file__).with_name("example.yaml")


def default_config_path() -> Path:
    """Where ``glaze config init`` writes by default."""
    return Path.home() / ".config" / "glaze" / "config.yaml"


def find_config_file(explicit: str | Path | None = None) -> Path | None:
    """Locate the config file to use, honouring ``$GLAZE_CONFIG``."""
    if explicit:
        path = Path(explicit).expanduser()
        if not path.exists():
            raise ConfigError(f"config file not found: {path}", details={"path": str(path)})
        return path
    env_path = os.environ.get("GLAZE_CONFIG")
    if env_path:
        path = Path(env_path).expanduser()
        if not path.exists():
            raise ConfigError(
                f"GLAZE_CONFIG points at a missing file: {path}", details={"path": str(path)}
            )
        return path
    for candidate in CONFIG_SEARCH_PATHS:
        expanded = candidate.expanduser()
        if expanded.is_file():
            return expanded
    return None


def load_config(
    path: str | Path | None = None,
    *,
    overrides: Mapping[str, Any] | None = None,
    use_env: bool = True,
    ensure_dirs: bool = True,
    register_secrets: bool = True,
) -> AppConfig:
    """Build the validated :class:`~glaze.config.schema.AppConfig`.

    Raises :class:`ConfigError` with the offending field paths when validation
    fails — startup should fail fast and legibly rather than half-configured.
    """
    data = _read_file(_PACKAGED_DEFAULTS) if _PACKAGED_DEFAULTS.exists() else {}

    source = find_config_file(path)
    if source is not None:
        data = deep_merge(data, _read_file(source))

    if use_env:
        data = deep_merge(data, env_overrides())

    if overrides:
        data = deep_merge(data, dict(overrides))

    data = expand_env_vars(data)
    data.pop("source_path", None)

    try:
        config = AppConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(
            "invalid configuration:\n" + _format_validation_error(exc),
            details={"path": str(source) if source else None, "errors": exc.errors()},
        ) from exc

    config.source_path = source

    if ensure_dirs:
        config.paths.ensure()

    if register_secrets:
        from glaze.safety.redaction import get_redactor

        redactor = get_redactor()
        for secret in config.secrets():
            redactor.register_secret(secret)

    return config


def dump_config(config: AppConfig, *, redact: bool = True) -> str:
    """Serialise a config back to YAML (secrets masked unless asked otherwise)."""
    data = config.model_dump(mode="json", exclude_none=False)
    if redact:
        from glaze.safety.redaction import get_redactor

        data = get_redactor().redact_obj(data)
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True, default_flow_style=False)


def write_default_config(destination: str | Path | None = None, *, force: bool = False) -> Path:
    """Write a commented starter config; returns the path written."""
    target = Path(destination).expanduser() if destination else default_config_path()
    if target.exists() and not force:
        raise ConfigError(
            f"{target} already exists (pass force=True to overwrite)",
            details={"path": str(target)},
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    template = _EXAMPLE_CONFIG if _EXAMPLE_CONFIG.exists() else _PACKAGED_DEFAULTS
    target.write_text(template.read_text(encoding="utf-8"), encoding="utf-8")
    return target


# --------------------------------------------------------------------------- #
# Layer helpers
# --------------------------------------------------------------------------- #
def _read_file(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    try:
        if suffix == ".toml":
            import tomllib

            return tomllib.loads(text) or {}
        return yaml.safe_load(text) or {}
    except Exception as exc:  # noqa: BLE001 - surfaced as ConfigError
        raise ConfigError(
            f"could not parse {path}: {exc}", details={"path": str(path)}
        ) from exc


def deep_merge(base: Mapping[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``overlay`` onto ``base``.

    Dicts merge key-wise; every other type (including lists) replaces wholesale,
    which is what users expect from ``permissions:`` or ``fallbacks:``.
    """
    result = dict(base)
    for key, value in overlay.items():
        existing = result.get(key)
        if isinstance(existing, Mapping) and isinstance(value, Mapping):
            result[key] = deep_merge(existing, value)
        else:
            result[key] = value
    return result


def env_overrides(prefix: str = ENV_PREFIX, environ: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Translate ``GLAZE_SECTION__FIELD=value`` variables into a nested dict.

    :data:`NON_CONFIG_ENV` is excluded — those variables belong to the launcher
    and the desktop shell, not to the configuration tree. Values are parsed as
    YAML scalars, so ``true``, ``3``, ``[a, b]`` and ``null`` all arrive with
    the right type.
    """
    env = environ if environ is not None else os.environ
    result: dict[str, Any] = {}
    for raw_key, raw_value in env.items():
        if not raw_key.startswith(prefix) or raw_key in NON_CONFIG_ENV:
            continue
        path = raw_key[len(prefix) :].lower().split(NESTED_SEPARATOR)
        if not path or not path[0]:
            continue
        cursor = result
        for part in path[:-1]:
            nxt = cursor.get(part)
            if not isinstance(nxt, dict):
                nxt = {}
                cursor[part] = nxt
            cursor = nxt
        cursor[path[-1]] = _parse_scalar(raw_value)
    return result


def expand_env_vars(value: Any) -> Any:
    """Recursively expand ``${VAR}`` / ``${VAR:-default}`` inside string values.

    An unset variable with no default expands to an empty string, which
    Pydantic then reports as a missing/invalid field — clearer than a literal
    ``"${OPENAI_API_KEY}"`` reaching an HTTP header.
    """
    if isinstance(value, str):
        def _replace(match: re.Match[str]) -> str:
            name, fallback = match.group(1), match.group(2)
            return os.environ.get(name, fallback if fallback is not None else "")

        expanded = _ENV_PATTERN.sub(_replace, value)
        return None if expanded == "" and _ENV_PATTERN.fullmatch(value) else expanded
    if isinstance(value, dict):
        return {k: expand_env_vars(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env_vars(v) for v in value]
    return value


def _parse_scalar(raw: str) -> Any:
    try:
        return yaml.safe_load(raw)
    except Exception:  # noqa: BLE001
        return raw


def _format_validation_error(exc: ValidationError) -> str:
    lines = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error["loc"])
        lines.append(f"  • {location or '<root>'}: {error['msg']}")
    return "\n".join(lines)


__all__ = [
    "CONFIG_SEARCH_PATHS",
    "NON_CONFIG_ENV",
    "deep_merge",
    "default_config_path",
    "dump_config",
    "env_overrides",
    "expand_env_vars",
    "find_config_file",
    "load_config",
    "write_default_config",
]
