"""Secret redaction for logs, traces and model prompts.

Two complementary strategies:

* **pattern matching** for well-known credential shapes (``sk-...``, bearer
  tokens, AWS keys, ``password=``, private key blocks);
* **exact-value registration** — the config loader registers every resolved API
  key, so even a novel token format is masked once Glaze knows it.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

MASK = "«redacted»"

#: (name, compiled pattern, group index to mask) — group 0 masks the whole match.
_PATTERNS: list[tuple[str, re.Pattern[str], int]] = [
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}\b"), 0),
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{16,}\b"), 0),
    ("google_key", re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}\b"), 0),
    ("openrouter_key", re.compile(r"\bsk-or-v1-[A-Za-z0-9]{16,}\b"), 0),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{16,}\b"), 0),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{16,}\b"), 0),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}\b"), 0),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), 0),
    ("bearer", re.compile(r"(?i)\b(bearer\s+)([A-Za-z0-9._\-]{20,})"), 2),
    (
        "assignment",
        re.compile(
            r"(?i)\b(api[_-]?key|apikey|secret|token|password|passwd|client[_-]?secret)"
            r"(\"?\s*[:=]\s*\"?)([^\s\"',}]{6,})"
        ),
        3,
    ),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.DOTALL), 0),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b"), 0),
]


class Redactor:
    """Masks secrets in arbitrary text.

    Instances are cheap and thread-safe for reads; ``register_secret`` is used at
    startup (config load) and occasionally at runtime (OAuth refresh).
    """

    def __init__(self, *, extra_values: Iterable[str] = (), mask: str = MASK) -> None:
        self._values: set[str] = set()
        self._mask = mask
        for value in extra_values:
            self.register_secret(value)

    def register_secret(self, value: str | None, *, min_length: int = 8) -> None:
        """Remember a literal secret so it is masked wherever it appears.

        Short values are ignored: masking ``"1234"`` would shred normal text.
        """
        if value and isinstance(value, str) and len(value.strip()) >= min_length:
            self._values.add(value.strip())

    def redact(self, text: str) -> str:
        if not text:
            return text
        result = text
        for value in self._values:
            if value in result:
                result = result.replace(value, self._mask)
        for _name, pattern, group in _PATTERNS:
            result = pattern.sub(lambda m, g=group: _mask_group(m, g, self._mask), result)
        return result

    def redact_obj(self, obj: object) -> object:
        """Recursively redact strings inside dicts/lists (for structured logs)."""
        if isinstance(obj, str):
            return self.redact(obj)
        if isinstance(obj, dict):
            return {
                key: (
                    self._mask
                    if _is_sensitive_key(str(key))
                    else self.redact_obj(value)
                )
                for key, value in obj.items()
            }
        if isinstance(obj, (list, tuple)):
            return type(obj)(self.redact_obj(v) for v in obj)
        return obj

    def __call__(self, text: str) -> str:  # pragma: no cover - sugar
        return self.redact(text)


_SENSITIVE_KEYS = re.compile(
    r"(?i)(api[_-]?key|apikey|secret|token|password|passwd|credential|authorization)"
)


def _is_sensitive_key(key: str) -> bool:
    return bool(_SENSITIVE_KEYS.search(key))


def _mask_group(match: re.Match[str], group: int, mask: str) -> str:
    if group == 0 or group > (match.re.groups or 0):
        return mask
    start, end = match.span(group)
    if start < 0:
        return match.group(0)
    offset = match.start()
    return match.group(0)[: start - offset] + mask + match.group(0)[end - offset :]


_default = Redactor()


def get_redactor() -> Redactor:
    """Process-wide redactor.

    Shared on purpose: the config loader registers resolved API keys here and
    the log formatters read from the same instance, so a key registered at
    startup is masked in every sink for the rest of the process.
    """
    return _default


def redact(text: str) -> str:
    """Redact using the process-wide redactor."""
    return _default.redact(text)


def register_secret(value: str | None) -> None:
    """Register a secret with the process-wide redactor."""
    _default.register_secret(value)


__all__ = ["MASK", "Redactor", "get_redactor", "redact", "register_secret"]
