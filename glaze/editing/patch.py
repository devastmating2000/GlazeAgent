"""Anchor-based edits: changing code without line numbers.

Line numbers are the wrong coordinate system for an agent. The model reads a
file, thinks for three tool calls, and writes back to "line 42" — which by then
is a different line, because something else edited the file, or because an
earlier edit in the same batch shifted everything below it. The result is an
edit that applies cleanly to the wrong place, which is the worst failure mode
available: no error, wrong code.

So an :class:`Edit` locates its target by *content*. The anchor is a snippet
the model just read; resolving it is a search, and a search that finds two
matches is an error rather than a coin flip.

Three resolution strategies, tried in order and never mixed:

1. Exact substring. What you read is what you edit.
2. Whitespace-normalised. Survives re-indentation and tabs-versus-spaces, which
   is the difference the model most often gets wrong when repeating a snippet.
3. Fuzzy, by similarity ratio, above a threshold and only when it is unique by a
   clear margin. This one reports its confidence, because a near-match is a
   guess and the caller deserves to know.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from glaze.core.errors import GlazeError
from glaze.core.types import JSONObject
from glaze.core.utils.text import truncate

#: Below this similarity a fuzzy match is not a match, it is a different piece
#: of code that happens to share some tokens.
FUZZY_THRESHOLD = 0.85

#: A fuzzy match must beat the runner-up by this much to count as unambiguous.
FUZZY_MARGIN = 0.05


class EditError(GlazeError):
    code = "edit_failed"


class AnchorError(EditError):
    """The anchor could not be resolved to exactly one location."""

    code = "anchor_unresolved"


class EditKind(str, Enum):
    REPLACE = "replace"
    INSERT_BEFORE = "insert_before"
    INSERT_AFTER = "insert_after"
    DELETE = "delete"
    CREATE = "create"
    APPEND = "append"

    @property
    def needs_anchor(self) -> bool:
        return self not in {EditKind.CREATE, EditKind.APPEND}

    @property
    def needs_content(self) -> bool:
        return self is not EditKind.DELETE


@dataclass(slots=True)
class Match:
    """Where an anchor resolved to, and how sure we are."""

    start: int
    end: int
    strategy: str
    confidence: float = 1.0

    @property
    def exact(self) -> bool:
        return self.strategy == "exact"


@dataclass(slots=True)
class Edit:
    """One change to one file, located by content rather than by position."""

    path: str
    kind: EditKind = EditKind.REPLACE
    #: The text to find. Must appear exactly once unless ``occurrence`` is set.
    anchor: str = ""
    #: What to put there (or insert, or create the file with).
    content: str = ""
    #: 1-based: which occurrence to target when the anchor legitimately repeats.
    occurrence: int | None = None
    #: Set by resolution, for reporting.
    match: Match | None = field(default=None, compare=False)

    def validate(self) -> Edit:
        if not self.path:
            raise EditError("an edit needs a path")
        if self.kind.needs_anchor and not self.anchor.strip():
            raise EditError(
                f"{self.kind.value} needs an anchor — the text to find. "
                "Pass a snippet you have actually read from the file."
            )
        if self.kind.needs_content and not self.content and self.kind is not EditKind.CREATE:
            raise EditError(f"{self.kind.value} needs content")
        if self.occurrence is not None and self.occurrence < 1:
            raise EditError("occurrence is 1-based")
        return self

    def describe(self) -> str:
        target = truncate(self.anchor.strip().splitlines()[0] if self.anchor.strip() else "", 60)
        return f"{self.kind.value} in {self.path}" + (f" at {target!r}" if target else "")

    def to_dict(self) -> JSONObject:
        return {
            "path": self.path,
            "kind": self.kind.value,
            "anchor": truncate(self.anchor, 200),
            "content": truncate(self.content, 200),
            "occurrence": self.occurrence,
            "matched": self.match.strategy if self.match else None,
            "confidence": round(self.match.confidence, 2) if self.match else None,
        }

    @classmethod
    def from_dict(cls, payload: JSONObject) -> Edit:
        return cls(
            path=str(payload.get("path", "")),
            kind=EditKind(str(payload.get("kind", "replace"))),
            anchor=str(payload.get("anchor", "")),
            content=str(payload.get("content", "")),
            occurrence=payload.get("occurrence"),
        ).validate()


# --------------------------------------------------------------------------- #
# Anchor resolution
# --------------------------------------------------------------------------- #
def resolve(text: str, anchor: str, *, occurrence: int | None = None) -> Match:
    """Find ``anchor`` in ``text``, or explain why that is not possible.

    Raises :class:`AnchorError` rather than guessing.  The messages are written
    for the model: each one says what to do differently, because the model is
    the thing that will read them and retry.
    """
    if not anchor:
        raise AnchorError("empty anchor")

    exact = _find_all(text, anchor)
    if exact:
        return _pick(exact, anchor, occurrence, strategy="exact")

    loose = _find_normalised(text, anchor)
    if loose:
        return _pick(loose, anchor, occurrence, strategy="whitespace")

    fuzzy = _find_fuzzy(text, anchor)
    if fuzzy is not None:
        return fuzzy

    raise AnchorError(
        f"could not find {truncate(anchor.strip(), 120)!r} in the file. "
        "Read the file again — it may have changed, or the snippet may have "
        "been reformatted since you read it."
    )


def _find_all(text: str, needle: str) -> list[tuple[int, int]]:
    spans, start = [], 0
    while (index := text.find(needle, start)) != -1:
        spans.append((index, index + len(needle)))
        start = index + 1
    return spans


def _find_normalised(text: str, anchor: str) -> list[tuple[int, int]]:
    """Match ignoring how much whitespace separates the tokens.

    Built as a regex over the anchor's tokens so the span maps back to real
    offsets in the original text — normalising the text itself would lose them.
    """
    tokens = anchor.split()
    if not tokens:
        return []
    pattern = re.compile(r"\s+".join(re.escape(token) for token in tokens))
    return [(match.start(), match.end()) for match in pattern.finditer(text)]


def _find_fuzzy(text: str, anchor: str) -> Match | None:
    """Best near-match among windows of the same shape as the anchor.

    Only line-aligned windows are considered: a match starting mid-line is
    almost always a coincidence, and replacing across a line boundary produces
    syntactically broken output.
    """
    anchor_lines = anchor.strip().splitlines()
    if not anchor_lines:
        return None
    lines = text.splitlines(keepends=True)
    if len(lines) < len(anchor_lines):
        return None

    needle = "\n".join(line.strip() for line in anchor_lines)
    offsets, position = [], 0
    for line in lines:
        offsets.append(position)
        position += len(line)
    offsets.append(position)

    scored: list[tuple[float, int, int]] = []
    window = len(anchor_lines)
    for index in range(len(lines) - window + 1):
        candidate = "\n".join(line.strip() for line in lines[index : index + window])
        ratio = difflib.SequenceMatcher(None, needle, candidate).ratio()
        if ratio >= FUZZY_THRESHOLD:
            scored.append((ratio, offsets[index], offsets[index + window]))

    if not scored:
        return None
    scored.sort(reverse=True)
    best = scored[0]
    if len(scored) > 1 and best[0] - scored[1][0] < FUZZY_MARGIN:
        raise AnchorError(
            f"{truncate(anchor.strip(), 80)!r} approximately matches "
            f"{len(scored)} places with no clear winner. Include more "
            "surrounding context in the anchor so it is unique."
        )
    return Match(start=best[1], end=best[2], strategy="fuzzy", confidence=best[0])


def _pick(
    spans: list[tuple[int, int]], anchor: str, occurrence: int | None, *, strategy: str
) -> Match:
    if occurrence is not None:
        if occurrence > len(spans):
            raise AnchorError(
                f"asked for occurrence {occurrence} of "
                f"{truncate(anchor.strip(), 60)!r} but there are only {len(spans)}"
            )
        start, end = spans[occurrence - 1]
        return Match(start=start, end=end, strategy=strategy)
    if len(spans) > 1:
        raise AnchorError(
            f"{truncate(anchor.strip(), 80)!r} appears {len(spans)} times. "
            "Add surrounding lines to the anchor to make it unique, or pass "
            "occurrence to choose one."
        )
    start, end = spans[0]
    return Match(start=start, end=end, strategy=strategy)


# --------------------------------------------------------------------------- #
# Application
# --------------------------------------------------------------------------- #
def apply_edit(text: str, edit: Edit) -> str:
    """Return ``text`` with ``edit`` applied. Pure — no file is touched."""
    edit.validate()

    if edit.kind is EditKind.CREATE:
        return edit.content
    if edit.kind is EditKind.APPEND:
        separator = "" if not text or text.endswith("\n") else "\n"
        return text + separator + edit.content

    match = resolve(text, edit.anchor, occurrence=edit.occurrence)
    edit.match = match
    before, after = text[: match.start], text[match.end :]

    if edit.kind is EditKind.REPLACE:
        return before + edit.content + after
    if edit.kind is EditKind.DELETE:
        return before + _heal_deletion(before, after)
    if edit.kind is EditKind.INSERT_BEFORE:
        # Insert whole lines: land above the anchor's line, at its indentation.
        line_start = text.rfind("\n", 0, match.start) + 1
        indent = _indent_of(text, match.start)
        return text[:line_start] + _reindent(edit.content, indent) + "\n" + text[line_start:]

    # INSERT_AFTER
    line_end = text.find("\n", match.end)
    line_end = len(text) if line_end == -1 else line_end
    indent = _indent_for_insertion(text, match.start, line_end)
    return text[:line_end] + "\n" + _reindent(edit.content, indent) + text[line_end:]


def _heal_deletion(before: str, after: str) -> str:
    """Avoid leaving a blank line where deleted content used to be."""
    if before.endswith("\n") and after.startswith("\n"):
        return after[1:]
    return after


def _indent_for_insertion(text: str, anchor_start: int, line_end: int) -> str:
    """Where a block inserted *after* a line should sit.

    Not simply the anchor's own indentation.  Inserting after ``def f():`` must
    land inside the body, and inserting after the last statement of a block must
    stay in that block rather than following the dedent that comes next.

    So: take the next non-blank line's indentation when it is *deeper* than the
    anchor's — that means the anchor opened a block — and the anchor's own
    otherwise.
    """
    own = _indent_of(text, anchor_start)
    for line in text[line_end:].splitlines()[1:]:
        if not line.strip():
            continue
        following = line[: len(line) - len(line.lstrip())]
        return following if len(following) > len(own) else own
    return own


def _indent_of(text: str, offset: int) -> str:
    """The leading whitespace of the line containing ``offset``.

    The whole line, not the part before ``offset``: an anchor that includes its
    own leading whitespace starts at column 0, and measuring only what precedes
    it would report no indentation at all.
    """
    line_start = text.rfind("\n", 0, offset) + 1
    line_end = text.find("\n", line_start)
    line = text[line_start : line_end if line_end != -1 else len(text)]
    return line[: len(line) - len(line.lstrip())]


def _reindent(content: str, indent: str) -> str:
    """Re-indent a block to sit at ``indent``, preserving its internal shape."""
    lines = content.splitlines()
    if not lines:
        return content
    existing = min(
        (len(line) - len(line.lstrip()) for line in lines if line.strip()),
        default=0,
    )
    return "\n".join(
        (indent + line[existing:]) if line.strip() else "" for line in lines
    )


def unified_diff(path: str, before: str, after: str, *, context: int = 3) -> str:
    """A standard unified diff, for showing a change before it is applied."""
    return "".join(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
            n=context,
        )
    )


def diff_stats(before: str, after: str) -> dict[str, Any]:
    added = removed = 0
    for line in difflib.unified_diff(
        before.splitlines(keepends=True), after.splitlines(keepends=True), n=0
    ):
        if line.startswith("+") and not line.startswith("+++"):
            added += 1
        elif line.startswith("-") and not line.startswith("---"):
            removed += 1
    return {"added": added, "removed": removed}


__all__ = [
    "FUZZY_MARGIN",
    "FUZZY_THRESHOLD",
    "AnchorError",
    "Edit",
    "EditError",
    "EditKind",
    "Match",
    "apply_edit",
    "diff_stats",
    "resolve",
    "unified_diff",
]
