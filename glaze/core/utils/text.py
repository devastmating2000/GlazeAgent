"""Text utilities: token estimation, JSON extraction from model output, slugs."""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any

_WHITESPACE = re.compile(r"\s+")
_SLUG_STRIP = re.compile(r"[^a-z0-9]+")
_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)


def approx_token_count(text: str) -> int:
    """Cheap token estimate (~4 chars/token) with no tokenizer dependency.

    Used for context budgeting.  Providers report exact usage after the fact;
    this only needs to be good enough to decide what to trim.
    """
    if not text:
        return 0
    # Blend character and word heuristics: better than either alone for code
    # (dense punctuation) and prose (long words) simultaneously.
    chars = len(text)
    words = len(text.split())
    return max(1, int((chars / 4 + words * 0.75) / 2) + 1)


def truncate(text: str, max_chars: int, *, suffix: str = "…") -> str:
    """Hard-truncate, preferring a word boundary within the last 15%."""
    if len(text) <= max_chars:
        return text
    cut = text[: max(0, max_chars - len(suffix))]
    window = int(max_chars * 0.15)
    space = cut.rfind(" ")
    if space > len(cut) - window:
        cut = cut[:space]
    return cut + suffix


def truncate_middle(text: str, max_chars: int) -> str:
    """Keep the head and tail of long tool output — the middle is rarely useful."""
    if len(text) <= max_chars:
        return text
    keep = (max_chars - 20) // 2
    omitted = len(text) - 2 * keep
    return f"{text[:keep]}\n… [{omitted} characters omitted] …\n{text[-keep:]}"


def slugify(value: str, *, max_length: int = 64) -> str:
    """ASCII slug used for skill ids, log file names and memory keys."""
    normalised = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()
    slug = _SLUG_STRIP.sub("-", normalised.lower()).strip("-")
    return slug[:max_length] or "item"


def normalise_whitespace(text: str) -> str:
    return _WHITESPACE.sub(" ", text).strip()


def extract_json(text: str) -> Any:
    """Pull the first JSON value out of a model response.

    Models wrap JSON in prose or code fences even when told not to, so the
    planner never parses raw output directly: it comes through here, which tries
    (in order) a direct parse, fenced blocks, and balanced-brace scanning.
    Returns ``None`` when nothing parses — callers treat that as "ask again".
    """
    if not text:
        return None
    candidate = text.strip()

    try:
        return json.loads(candidate)
    except (json.JSONDecodeError, ValueError):
        pass

    for match in _FENCE.finditer(candidate):
        block = match.group(1).strip()
        try:
            return json.loads(block)
        except (json.JSONDecodeError, ValueError):
            continue

    for opener, closer in (("{", "}"), ("[", "]")):
        start = candidate.find(opener)
        while start != -1:
            depth = 0
            in_string = False
            escape = False
            for index in range(start, len(candidate)):
                char = candidate[index]
                if in_string:
                    if escape:
                        escape = False
                    elif char == "\\":
                        escape = True
                    elif char == '"':
                        in_string = False
                    continue
                if char == '"':
                    in_string = True
                elif char == opener:
                    depth += 1
                elif char == closer:
                    depth -= 1
                    if depth == 0:
                        blob = candidate[start : index + 1]
                        try:
                            return json.loads(blob)
                        except (json.JSONDecodeError, ValueError):
                            break
            start = candidate.find(opener, start + 1)
    return None


def to_json(value: Any, *, indent: int | None = None, limit: int | None = None) -> str:
    """Serialise anything to JSON, falling back to ``repr`` for exotic objects."""
    try:
        text = json.dumps(value, indent=indent, default=_json_default, ensure_ascii=False)
    except (TypeError, ValueError):
        text = repr(value)
    if limit is not None and len(text) > limit:
        text = truncate_middle(text, limit)
    return text


def _json_default(value: Any) -> Any:
    for attr in ("model_dump", "to_dict", "_asdict"):
        method = getattr(value, attr, None)
        if callable(method):
            try:
                return method()
            except Exception:  # noqa: BLE001
                break
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if isinstance(value, (set, frozenset)):
        return sorted(str(v) for v in value)
    return str(value)


def html_to_text(html: str, *, max_chars: int | None = None) -> str:
    """Very small HTML → text reducer for page summarisation.

    Deliberately dependency-free: strips script/style, converts block tags to
    newlines, unescapes entities and collapses whitespace.  When
    ``beautifulsoup4`` is installed the browser skill prefers it.
    """
    text = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", html)
    text = re.sub(r"(?i)<br\s*/?>", "\n", text)
    text = re.sub(r"(?i)</(p|div|li|tr|h[1-6]|section|article)>", "\n", text)
    text = re.sub(r"(?i)<li[^>]*>", "\n• ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    import html as _html

    text = _html.unescape(text)
    lines = [normalise_whitespace(line) for line in text.splitlines()]
    result = "\n".join(line for line in lines if line)
    result = re.sub(r"\n{3,}", "\n\n", result)
    if max_chars:
        result = truncate(result, max_chars)
    return result


__all__ = [
    "approx_token_count",
    "extract_json",
    "html_to_text",
    "normalise_whitespace",
    "slugify",
    "to_json",
    "truncate",
    "truncate_middle",
]
