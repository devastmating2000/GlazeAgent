"""Structured logging with contextual run/session correlation.

Two sinks by default:

* **console** — human readable, quiet by default, colourised when ``rich`` is
  installed;
* **file** — newline-delimited JSON under ``logs/glaze.jsonl``, rotated, with
  every field needed to reconstruct a run (run id, session id, span, tool,
  tokens, duration).

Secrets are redacted at the formatter level, so an API key can never reach disk
even if a subsystem logs a whole request payload.
"""

from __future__ import annotations

import contextlib
import json
import logging
import logging.handlers
import sys
from collections.abc import Iterator
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Final

from glaze.core.types import utc_now

#: Correlation fields injected into every record emitted inside the context.
# The default is never mutated in place: `log_context` copies, updates and
# `.set()`s a new dict, so one shared empty mapping is safe here.
_EMPTY_CONTEXT: Final[dict[str, Any]] = {}
_context: ContextVar[dict[str, Any]] = ContextVar(
    "glaze_log_context", default=_EMPTY_CONTEXT
)

_RESERVED = frozenset(
    {
        "args", "asctime", "created", "exc_info", "exc_text", "filename", "funcName",
        "levelname", "levelno", "lineno", "message", "module", "msecs", "msg", "name",
        "pathname", "process", "processName", "relativeCreated", "stack_info",
        "taskName", "thread", "threadName",
    }
)

_configured = False


@contextlib.contextmanager
def log_context(**fields: Any) -> Iterator[None]:
    """Attach ``fields`` to every log record emitted inside the block.

    The agent loop wraps each run in ``log_context(run_id=..., session_id=...)``
    so downstream logs correlate without threading a logger through every call.
    """
    current = dict(_context.get())
    current.update({k: v for k, v in fields.items() if v is not None})
    token = _context.set(current)
    try:
        yield
    finally:
        _context.reset(token)


def get_log_context() -> dict[str, Any]:
    return dict(_context.get())


class ContextFilter(logging.Filter):
    """Merge the contextvar payload into each record."""

    def filter(self, record: logging.LogRecord) -> bool:
        for key, value in _context.get().items():
            if not hasattr(record, key):
                setattr(record, key, value)
        return True


class JsonFormatter(logging.Formatter):
    """Newline-delimited JSON, one object per record."""

    def __init__(self, *, redactor: Any = None) -> None:
        super().__init__()
        self._redactor = redactor

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": utc_now().isoformat(),
            "level": record.levelname.lower(),
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key in _RESERVED or key.startswith("_"):
                continue
            payload[key] = _safe(value)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        text = json.dumps(payload, default=str, ensure_ascii=False)
        if self._redactor is not None:
            text = self._redactor.redact(text)
        return text


class ConsoleFormatter(logging.Formatter):
    """Compact single-line console output: ``12:03:41 INFO  agent  message  k=v``."""

    COLOURS = {
        "DEBUG": "\033[38;5;245m",
        "INFO": "\033[38;5;39m",
        "WARNING": "\033[38;5;214m",
        "ERROR": "\033[38;5;203m",
        "CRITICAL": "\033[1;38;5;197m",
    }
    RESET = "\033[0m"

    def __init__(self, *, colour: bool = True, verbose: bool = False, redactor: Any = None) -> None:
        super().__init__(datefmt="%H:%M:%S")
        self.colour = colour
        self.verbose = verbose
        self._redactor = redactor

    def format(self, record: logging.LogRecord) -> str:
        stamp = self.formatTime(record, self.datefmt)
        level = record.levelname
        prefix = f"{stamp} {level:<7} {record.name.removeprefix('glaze.'):<18}"
        if self.colour:
            colour = self.COLOURS.get(level, "")
            prefix = f"{colour}{prefix}{self.RESET}"
        line = f"{prefix} {record.getMessage()}"
        if self.verbose:
            extras = {
                k: v
                for k, v in record.__dict__.items()
                if k not in _RESERVED and not k.startswith("_")
            }
            if extras:
                line += "  " + " ".join(f"{k}={_safe(v)}" for k, v in extras.items())
        if record.exc_info:
            line += "\n" + self.formatException(record.exc_info)
        if self._redactor is not None:
            line = self._redactor.redact(line)
        return line


def configure_logging(
    *,
    level: str = "INFO",
    console_level: str | None = None,
    directory: str | Path | None = None,
    json_file: bool = True,
    console: bool = True,
    verbose: bool = False,
    colour: bool | None = None,
    max_bytes: int = 10 * 1024 * 1024,
    backup_count: int = 5,
    redact: bool = True,
) -> logging.Logger:
    """Install Glaze's handlers on the ``glaze`` logger tree.

    ``console_level`` is separate from ``level`` on purpose: the terminal should
    stay quiet during normal use while the JSON log keeps the full record of
    prompts, tool calls and timings. The logger itself is set to the more
    permissive of the two so neither sink is starved.

    Idempotent: calling it twice replaces the handlers rather than duplicating
    output (important because the CLI and the embedded API both configure).
    """
    global _configured

    redactor = None
    if redact:
        from glaze.safety.redaction import get_redactor

        redactor = get_redactor()

    file_level = logging.DEBUG if (directory and json_file) else _level_of(level)
    terminal_level = _level_of(console_level if console_level is not None else level)

    root = logging.getLogger("glaze")
    root.setLevel(min(_level_of(level), terminal_level, file_level))
    root.propagate = False
    for handler in list(root.handlers):
        root.removeHandler(handler)
        with contextlib.suppress(Exception):
            handler.close()

    context_filter = ContextFilter()

    if console:
        stream = logging.StreamHandler(sys.stderr)
        use_colour = colour if colour is not None else sys.stderr.isatty()
        stream.setFormatter(
            ConsoleFormatter(colour=use_colour, verbose=verbose, redactor=redactor)
        )
        stream.addFilter(context_filter)
        stream.setLevel(terminal_level)
        root.addHandler(stream)

    if directory and json_file:
        log_dir = Path(directory).expanduser()
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.handlers.RotatingFileHandler(
            log_dir / "glaze.jsonl",
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler.setFormatter(JsonFormatter(redactor=redactor))
        file_handler.addFilter(context_filter)
        file_handler.setLevel(logging.DEBUG)
        root.addHandler(file_handler)

    _configured = True
    return root


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced logger (``glaze.<name>`` unless already prefixed)."""
    if not name.startswith("glaze"):
        name = f"glaze.{name}"
    return logging.getLogger(name)


def is_configured() -> bool:
    return _configured


def _level_of(level: str | int) -> int:
    if isinstance(level, int):
        return level
    return getattr(logging, str(level).upper(), logging.INFO)


def _safe(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value][:50]
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in list(value.items())[:50]}
    for attr in ("model_dump", "to_dict"):
        method = getattr(value, attr, None)
        if callable(method):
            with contextlib.suppress(Exception):
                return _safe(method())
    return str(value)


__all__ = [
    "ConsoleFormatter",
    "ContextFilter",
    "JsonFormatter",
    "configure_logging",
    "get_log_context",
    "get_logger",
    "is_configured",
    "log_context",
]
