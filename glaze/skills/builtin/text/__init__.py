"""Text manipulation that should never cost a model call.

Encoding, hashing, regex, case conversion, diffing and JSON/YAML round-tripping
are exact operations. Asking a language model to base64-encode a string is slow,
costs money and is occasionally *wrong*; these tools are none of those things.

Every tool here is pure computation — no permissions, no side effects, SAFE risk.
"""

from __future__ import annotations

import base64
import binascii
import difflib
import hashlib
import html
import json
import re
import unicodedata
import urllib.parse
import uuid
from collections import Counter
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.types import RiskLevel
from glaze.core.utils.text import slugify, truncate
from glaze.skills.base import Skill, SkillManifest
from glaze.tools.base import Tool, ToolArgs, ToolContext

EMAIL_PATTERN = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
URL_PATTERN = re.compile(r"https?://[^\s<>\"'\])}]+")
PHONE_PATTERN = re.compile(r"(?<!\d)(?:\+\d{1,3}[\s-]?)?(?:\(?\d{2,4}\)?[\s.-]?){2,4}\d{2,4}(?!\d)")
IPV4_PATTERN = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


class _TextTool(Tool):
    """Pure computation: no permissions, no side effects."""

    risk = RiskLevel.SAFE
    tags = ("text", "utility")


class TransformTool(_TextTool):
    name = "transform"
    description = (
        "Change the case or shape of text: upper, lower, title, sentence, snake, "
        "kebab, camel, pascal, reverse, strip, or collapse whitespace."
    )
    examples = ("make this snake_case", "convert to title case")

    class Args(ToolArgs):
        text: str
        operation: Literal[
            "upper", "lower", "title", "sentence", "snake", "kebab", "camel",
            "pascal", "reverse", "strip", "collapse_whitespace", "slug",
        ]

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, str]:
        text = args.text
        words = re.findall(r"[A-Za-z0-9]+", re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text))
        result = {
            "upper": text.upper(),
            "lower": text.lower(),
            "title": text.title(),
            "sentence": text[:1].upper() + text[1:].lower() if text else "",
            "snake": "_".join(w.lower() for w in words),
            "kebab": "-".join(w.lower() for w in words),
            "camel": (words[0].lower() + "".join(w.capitalize() for w in words[1:]))
            if words
            else "",
            "pascal": "".join(w.capitalize() for w in words),
            "reverse": text[::-1],
            "strip": text.strip(),
            "collapse_whitespace": re.sub(r"\s+", " ", text).strip(),
            "slug": slugify(text),
        }[args.operation]
        return {"operation": args.operation, "result": result, "summary": result}


class RegexTool(_TextTool):
    name = "regex"
    description = (
        "Find, extract or replace with a regular expression. Returns every match "
        "and its capture groups."
    )
    examples = ("pull all the dates out of this text",)

    class Args(ToolArgs):
        text: str
        pattern: str = Field(description="Python regular expression.")
        operation: Literal["find", "replace", "split", "match"] = "find"
        replacement: str = Field(default="", description="For operation='replace'.")
        ignore_case: bool = False
        limit: int = Field(default=100, ge=1, le=1000)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        flags = re.IGNORECASE if args.ignore_case else 0
        try:
            pattern = re.compile(args.pattern, flags)
        except re.error as exc:
            raise ToolExecutionError(f"invalid regular expression: {exc}") from exc

        if args.operation == "replace":
            result, count = pattern.subn(args.replacement, args.text)
            return {"result": result, "replacements": count, "summary": result[:2000]}
        if args.operation == "split":
            parts = pattern.split(args.text)[: args.limit]
            return {"parts": parts, "count": len(parts), "summary": "\n".join(parts[:40])}
        if args.operation == "match":
            match = pattern.match(args.text)
            return {
                "matched": match is not None,
                "groups": list(match.groups()) if match else [],
                "summary": "Matches." if match else "Does not match.",
            }

        matches = []
        for match in pattern.finditer(args.text):
            matches.append(
                {
                    "text": match.group(0),
                    "start": match.start(),
                    "groups": list(match.groups()),
                    "named": match.groupdict(),
                }
            )
            if len(matches) >= args.limit:
                break
        return {
            "count": len(matches),
            "matches": matches,
            "summary": "\n".join(m["text"] for m in matches[:40]) or "No matches.",
        }


class ExtractTool(_TextTool):
    name = "extract"
    description = (
        "Pull structured items out of free text: emails, URLs, phone numbers, "
        "IP addresses, numbers or hashtags."
    )
    examples = ("get all the links out of this page",)

    class Args(ToolArgs):
        text: str
        kind: Literal["emails", "urls", "phones", "ips", "numbers", "hashtags", "mentions"]
        unique: bool = True

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        patterns = {
            "emails": EMAIL_PATTERN,
            "urls": URL_PATTERN,
            "phones": PHONE_PATTERN,
            "ips": IPV4_PATTERN,
            "numbers": re.compile(r"-?\d+(?:[.,]\d+)?"),
            "hashtags": re.compile(r"#\w+"),
            "mentions": re.compile(r"@\w+"),
        }
        found = [m.strip() for m in patterns[args.kind].findall(args.text)]
        if args.kind == "ips":
            # Reject 999.1.1.1 and friends; the regex is deliberately loose.
            found = [
                ip for ip in found if all(0 <= int(part) <= 255 for part in ip.split("."))
            ]
        if args.unique:
            found = list(dict.fromkeys(found))
        return {
            "kind": args.kind,
            "count": len(found),
            "items": found,
            "summary": "\n".join(found[:50]) or f"No {args.kind} found.",
        }


class EncodeTool(_TextTool):
    name = "encode"
    description = (
        "Encode or decode text: base64, base32, hex, URL, HTML entities or ROT13."
    )
    examples = ("decode this base64 string",)

    class Args(ToolArgs):
        text: str
        scheme: Literal["base64", "base32", "hex", "url", "html", "rot13"]
        decode: bool = Field(default=False, description="Decode instead of encode.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, str]:
        text, scheme = args.text, args.scheme
        try:
            if args.decode:
                result = {
                    "base64": lambda: base64.b64decode(_pad(text)).decode("utf-8", "replace"),
                    "base32": lambda: base64.b32decode(_pad(text, 8)).decode("utf-8", "replace"),
                    "hex": lambda: bytes.fromhex(text.strip()).decode("utf-8", "replace"),
                    "url": lambda: urllib.parse.unquote(text),
                    "html": lambda: html.unescape(text),
                    "rot13": lambda: _rot13(text),
                }[scheme]()
            else:
                result = {
                    "base64": lambda: base64.b64encode(text.encode()).decode(),
                    "base32": lambda: base64.b32encode(text.encode()).decode(),
                    "hex": lambda: text.encode().hex(),
                    "url": lambda: urllib.parse.quote(text, safe=""),
                    "html": lambda: html.escape(text),
                    "rot13": lambda: _rot13(text),
                }[scheme]()
        except (binascii.Error, ValueError) as exc:
            raise ToolExecutionError(
                f"could not {'decode' if args.decode else 'encode'} as {scheme}: {exc}"
            ) from exc
        return {"scheme": scheme, "result": result, "summary": truncate(result, 2000)}


class HashTool(_TextTool):
    name = "hash"
    description = "Hash text with md5, sha1, sha256, sha512 or blake2b."

    class Args(ToolArgs):
        text: str
        algorithm: Literal["md5", "sha1", "sha256", "sha512", "blake2b"] = "sha256"

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, str]:
        digest = hashlib.new(args.algorithm, args.text.encode()).hexdigest()
        return {"algorithm": args.algorithm, "hash": digest, "summary": digest}


class DiffTool(_TextTool):
    name = "diff"
    description = "Compare two blocks of text and show what changed, as a unified diff."
    examples = ("what changed between these two versions?",)

    class Args(ToolArgs):
        before: str
        after: str
        context_lines: int = Field(default=3, ge=0, le=20)
        label_before: str = "before"
        label_after: str = "after"

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        before = args.before.splitlines()
        after = args.after.splitlines()
        diff = list(
            difflib.unified_diff(
                before, after,
                fromfile=args.label_before, tofile=args.label_after,
                lineterm="", n=args.context_lines,
            )
        )
        added = sum(1 for line in diff if line.startswith("+") and not line.startswith("+++"))
        removed = sum(1 for line in diff if line.startswith("-") and not line.startswith("---"))
        ratio = difflib.SequenceMatcher(None, args.before, args.after).ratio()
        return {
            "identical": args.before == args.after,
            "added_lines": added,
            "removed_lines": removed,
            "similarity": round(ratio, 4),
            "diff": "\n".join(diff[:400]),
            "summary": "Identical."
            if args.before == args.after
            else f"+{added} −{removed} lines ({ratio:.0%} similar)\n" + "\n".join(diff[:60]),
        }


class JsonTool(_TextTool):
    name = "json"
    description = (
        "Validate, pretty-print, minify or query JSON. Queries use dotted paths "
        "with array indices, e.g. 'items.0.name'."
    )
    examples = ("is this valid JSON?", "pretty print this")

    class Args(ToolArgs):
        text: str
        operation: Literal["format", "minify", "validate", "query", "keys"] = "format"
        path: str | None = Field(default=None, description="Dotted path for operation='query'.")
        indent: int = Field(default=2, ge=0, le=8)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        try:
            data = json.loads(args.text)
        except json.JSONDecodeError as exc:
            if args.operation == "validate":
                return {
                    "valid": False,
                    "error": str(exc),
                    "line": exc.lineno,
                    "column": exc.colno,
                    "summary": f"Invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}",
                }
            raise ToolExecutionError(
                f"invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}"
            ) from exc

        if args.operation == "validate":
            return {"valid": True, "type": type(data).__name__, "summary": "Valid JSON."}
        if args.operation == "minify":
            result = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
            return {"result": result, "summary": truncate(result, 2000)}
        if args.operation == "keys":
            keys = sorted(data) if isinstance(data, dict) else []
            return {"keys": keys, "count": len(keys), "summary": ", ".join(keys) or "not an object"}
        if args.operation == "query":
            if not args.path:
                raise ToolExecutionError("operation='query' needs a `path`")
            value = _dig(data, args.path)
            rendered = json.dumps(value, indent=2, ensure_ascii=False, default=str)
            return {"path": args.path, "value": value, "summary": truncate(rendered, 2000)}

        result = json.dumps(data, indent=args.indent, ensure_ascii=False, sort_keys=False)
        return {"result": result, "summary": truncate(result, 4000)}


class YamlTool(_TextTool):
    name = "yaml"
    description = "Validate YAML, or convert between YAML and JSON."

    class Args(ToolArgs):
        text: str
        operation: Literal["validate", "to_json", "from_json", "format"] = "validate"

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        import yaml

        if args.operation == "from_json":
            try:
                data = json.loads(args.text)
            except json.JSONDecodeError as exc:
                raise ToolExecutionError(f"invalid JSON: {exc}") from exc
            result = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
            return {"result": result, "summary": truncate(result, 4000)}

        try:
            data = yaml.safe_load(args.text)
        except yaml.YAMLError as exc:
            if args.operation == "validate":
                return {"valid": False, "error": str(exc)[:400], "summary": f"Invalid YAML: {exc}"}
            raise ToolExecutionError(f"invalid YAML: {exc}") from exc

        if args.operation == "validate":
            return {"valid": True, "type": type(data).__name__, "summary": "Valid YAML."}
        if args.operation == "to_json":
            result = json.dumps(data, indent=2, ensure_ascii=False, default=str)
            return {"result": result, "summary": truncate(result, 4000)}
        result = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
        return {"result": result, "summary": truncate(result, 4000)}


class CountTool(_TextTool):
    name = "count"
    description = (
        "Word, line, character and sentence counts, plus the most frequent words "
        "and an estimated reading time."
    )
    examples = ("how long is this article?",)

    class Args(ToolArgs):
        text: str
        top_words: int = Field(default=10, ge=0, le=50)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        text = args.text
        words = re.findall(r"\b[\w'-]+\b", text.lower())
        sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
        stop = {
            "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "at", "is",
            "are", "was", "were", "it", "this", "that", "for", "with", "as", "by",
        }
        common = Counter(w for w in words if w not in stop and len(w) > 2)
        return {
            "characters": len(text),
            "characters_no_spaces": len(text.replace(" ", "")),
            "words": len(words),
            "unique_words": len(set(words)),
            "lines": len(text.splitlines()),
            "paragraphs": len([p for p in re.split(r"\n\s*\n", text) if p.strip()]),
            "sentences": len(sentences),
            "reading_time_minutes": round(len(words) / 220, 1),
            "top_words": common.most_common(args.top_words),
            "summary": f"{len(words):,} words, {len(text):,} characters, "
            f"{len(sentences)} sentences, ~{max(1, round(len(words) / 220))} min read",
        }


class UuidTool(_TextTool):
    name = "uuid"
    description = "Generate UUIDs (v4 random, or v5 derived from a name)."

    class Args(ToolArgs):
        count: int = Field(default=1, ge=1, le=100)
        version: Literal[4, 5] = 4
        name: str | None = Field(default=None, description="Required for version 5.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        if args.version == 5:
            if not args.name:
                raise ToolExecutionError("version 5 UUIDs need a `name`")
            values = [str(uuid.uuid5(uuid.NAMESPACE_DNS, args.name))]
        else:
            values = [str(uuid.uuid4()) for _ in range(args.count)]
        return {"uuids": values, "summary": "\n".join(values)}


class TemplateTool(_TextTool):
    name = "template"
    description = (
        "Fill a template using ${placeholders}. Reports any placeholder that was "
        "left unfilled instead of silently producing broken output."
    )

    class Args(ToolArgs):
        template: str = Field(description="Text containing ${name} placeholders.")
        values: dict[str, str] = Field(default_factory=dict)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        from string import Template

        placeholders = set(re.findall(r"\$\{?([a-zA-Z_][a-zA-Z0-9_]*)\}?", args.template))
        missing = sorted(placeholders - set(args.values))
        result = Template(args.template).safe_substitute(args.values)
        return {
            "result": result,
            "placeholders": sorted(placeholders),
            "missing": missing,
            "summary": result
            + (f"\n\n(unfilled: {', '.join(missing)})" if missing else ""),
        }


class NormaliseTool(_TextTool):
    name = "normalise"
    description = (
        "Clean up text: strip accents, remove control characters, normalise "
        "Unicode, or convert smart quotes to plain ASCII."
    )

    class Args(ToolArgs):
        text: str
        strip_accents: bool = False
        ascii_only: bool = False
        remove_control: bool = True
        form: Literal["NFC", "NFD", "NFKC", "NFKD"] = "NFC"

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        text = unicodedata.normalize(args.form, args.text)
        if args.strip_accents or args.ascii_only:
            decomposed = unicodedata.normalize("NFKD", text)
            text = "".join(c for c in decomposed if not unicodedata.combining(c))
        if args.ascii_only:
            replacements = {"‘": "'", "’": "'", "“": '"', "”": '"',
                            "–": "-", "—": "-", "…": "..."}
            for source, target in replacements.items():
                text = text.replace(source, target)
            text = text.encode("ascii", "ignore").decode()
        if args.remove_control:
            text = "".join(c for c in text if c == "\n" or c == "\t" or not unicodedata.category(c).startswith("C"))
        return {"result": text, "changed": text != args.text, "summary": truncate(text, 2000)}


class WrapTool(_TextTool):
    name = "wrap"
    description = "Re-wrap text to a column width, optionally with an indent or prefix."

    class Args(ToolArgs):
        text: str
        width: int = Field(default=80, ge=20, le=200)
        prefix: str = Field(default="", description="Prepended to each line, e.g. '> '.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, str]:
        import textwrap

        paragraphs = re.split(r"\n\s*\n", args.text)
        wrapped = "\n\n".join(
            textwrap.fill(
                p.strip(),
                width=args.width,
                initial_indent=args.prefix,
                subsequent_indent=args.prefix,
            )
            for p in paragraphs
            if p.strip()
        )
        return {"result": wrapped, "summary": wrapped[:2000]}


class SortLinesTool(_TextTool):
    name = "sort_lines"
    description = "Sort, deduplicate, number or shuffle the lines of a block of text."

    class Args(ToolArgs):
        text: str
        operation: Literal["sort", "sort_reverse", "unique", "shuffle", "number", "reverse"] = "sort"
        numeric: bool = Field(default=False, description="Sort numerically where possible.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        lines = args.text.splitlines()

        def _key(line: str) -> Any:
            if args.numeric:
                match = re.search(r"-?\d+(?:\.\d+)?", line)
                return float(match.group()) if match else float("inf")
            return line.lower()

        if args.operation in ("sort", "sort_reverse"):
            lines = sorted(lines, key=_key, reverse=args.operation == "sort_reverse")
        elif args.operation == "unique":
            lines = list(dict.fromkeys(lines))
        elif args.operation == "shuffle":
            import random

            random.shuffle(lines)
        elif args.operation == "reverse":
            lines.reverse()
        elif args.operation == "number":
            lines = [f"{i:>4}. {line}" for i, line in enumerate(lines, 1)]

        result = "\n".join(lines)
        return {"result": result, "lines": len(lines), "summary": truncate(result, 2000)}


def _pad(text: str, multiple: int = 4) -> str:
    """Restore stripped base64/base32 padding before decoding."""
    stripped = text.strip()
    remainder = len(stripped) % multiple
    return stripped + "=" * (multiple - remainder) if remainder else stripped


def _rot13(text: str) -> str:
    import codecs

    return codecs.encode(text, "rot_13")


def _dig(data: Any, path: str) -> Any:
    """Walk a dotted path, treating numeric segments as list indices."""
    current = data
    for part in path.split("."):
        if part == "":
            continue
        if isinstance(current, list):
            try:
                current = current[int(part)]
            except (ValueError, IndexError) as exc:
                raise ToolExecutionError(f"no element at {part!r} in path {path!r}") from exc
        elif isinstance(current, dict):
            if part not in current:
                raise ToolExecutionError(
                    f"key {part!r} not found; available: {', '.join(list(current)[:12])}"
                )
            current = current[part]
        else:
            raise ToolExecutionError(f"cannot descend into {type(current).__name__} at {part!r}")
    return current


class TextSkill(Skill):
    """Exact text operations, with no model in the loop."""

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="text",
            description="Case conversion, regex, extraction, encoding, hashing, "
            "diffing, JSON/YAML, counting, templating and wrapping.",
            version="1.0.0",
            permissions=frozenset(),
            examples=(
                "decode this base64",
                "pull all the emails out of this",
                "what changed between these two versions?",
                "how long is this article?",
            ),
            tags=("text", "utility"),
            builtin=True,
        )

    def build_tools(self) -> Sequence[Tool]:
        return [
            TransformTool(),
            RegexTool(),
            ExtractTool(),
            EncodeTool(),
            HashTool(),
            DiffTool(),
            JsonTool(),
            YamlTool(),
            CountTool(),
            UuidTool(),
            TemplateTool(),
            NormaliseTool(),
            WrapTool(),
            SortLinesTool(),
        ]


SKILL = TextSkill()

__all__ = ["SKILL", "TextSkill"]
