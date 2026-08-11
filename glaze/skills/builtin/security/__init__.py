"""Credentials, checksums and inspection of tokens.

Two rules shape this skill:

* **Generated secrets are never logged.** Password generation returns the value
  once and registers it with the redactor, so it cannot reappear in a log file
  or a transcript replay.
* **JWT decoding does not verify.** It reads the claims so you can see what a
  token says and when it expires; it makes no assertion that the token is
  genuine, and says so in the result.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import secrets
import string
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.types import Permission, RiskLevel
from glaze.core.utils.asyncio_utils import to_thread
from glaze.core.utils.timing import humanize_bytes
from glaze.skills.base import Skill, SkillManifest
from glaze.tools.base import Tool, ToolArgs, ToolContext

AMBIGUOUS = "0O1lI|`'\""

#: A short list of the passwords that appear at the top of every breach corpus.
COMMON_PASSWORDS = {
    "password", "123456", "123456789", "qwerty", "abc123", "letmein", "monkey",
    "111111", "iloveyou", "admin", "welcome", "login", "passw0rd", "dragon",
    "sunshine", "master", "hello", "freedom", "whatever", "trustno1",
}


class GeneratePasswordTool(Tool):
    name = "generate_password"
    description = (
        "Generate a cryptographically secure password or passphrase. The value is "
        "returned once and registered with the log redactor so it cannot leak."
    )
    risk = RiskLevel.LOW
    tags = ("security",)
    examples = ("make me a strong password",)

    class Args(ToolArgs):
        length: int = Field(default=20, ge=8, le=128)
        style: Literal["random", "passphrase", "pin"] = "random"
        symbols: bool = True
        exclude_ambiguous: bool = Field(
            default=True, description="Leave out 0/O, 1/l/I and quote characters."
        )
        words: int = Field(default=5, ge=3, le=12, description="For style='passphrase'.")

    args_model = Args

    #: A compact, memorable word list for passphrases.
    WORDS = ["amber", "anchor", "autumn", "banjo", "bishop", "bramble", "breeze", "cactus", "canyon", "cedar", "cinder", "clover", "cobalt", "copper", "coral", "crimson", "cypress", "dahlia", "dazzle", "delta", "ember", "falcon", "fern", "flint", "forest", "garnet", "ginger", "glacier", "granite", "harbor", "hazel", "heron", "indigo", "ivory", "jasper", "juniper", "kestrel", "lantern", "lilac", "linen", "marble", "meadow", "mercury", "mosaic", "nectar", "nimbus", "oakwood", "onyx", "opal", "orchid", "osprey", "pebble", "pewter", "pine", "quartz", "quill", "raven", "ridge", "river", "saffron", "sage", "sapphire", "shadow", "silver", "slate", "sparrow", "spruce", "sterling", "summit", "thistle", "thunder", "timber", "topaz", "tundra", "velvet", "walnut", "willow", "winter", "zephyr"]

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        from glaze.safety.redaction import register_secret

        if args.style == "passphrase":
            chosen = [secrets.choice(self.WORDS) for _ in range(args.words)]
            password = "-".join(chosen) + str(secrets.randbelow(90) + 10)
        elif args.style == "pin":
            password = "".join(secrets.choice(string.digits) for _ in range(args.length))
        else:
            alphabet = string.ascii_letters + string.digits
            if args.symbols:
                alphabet += "!@#$%^&*()-_=+[]{}<>?"
            if args.exclude_ambiguous:
                alphabet = "".join(c for c in alphabet if c not in AMBIGUOUS)
            password = "".join(secrets.choice(alphabet) for _ in range(args.length))

        register_secret(password)
        return {
            "password": password,
            "length": len(password),
            "style": args.style,
            "entropy_bits": round(_entropy(password), 1),
            "summary": f"Generated a {len(password)}-character {args.style} "
            f"(~{_entropy(password):.0f} bits of entropy). Store it somewhere safe — "
            "it is redacted from logs and will not be shown again.",
        }


class PasswordStrengthTool(Tool):
    name = "password_strength"
    description = (
        "Assess a password's strength and say what would improve it. The password "
        "is never logged."
    )
    risk = RiskLevel.LOW
    tags = ("security",)

    class Args(ToolArgs):
        password: str

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        from glaze.safety.redaction import register_secret

        register_secret(args.password)
        password = args.password
        entropy = _entropy(password)
        advice: list[str] = []

        if len(password) < 12:
            advice.append("use at least 12 characters — length matters more than symbols")
        if password.lower() in COMMON_PASSWORDS:
            advice.append("this is one of the most-guessed passwords in existence")
            entropy = min(entropy, 8)
        if not re.search(r"[a-z]", password):
            advice.append("add lower-case letters")
        if not re.search(r"[A-Z]", password):
            advice.append("add upper-case letters")
        if not re.search(r"\d", password):
            advice.append("add digits")
        if not re.search(r"[^\w\s]", password):
            advice.append("add symbols")
        if re.search(r"(.)\1{2,}", password):
            advice.append("avoid repeated characters")
        if re.search(r"(?:012|123|234|345|456|567|678|789|abc|qwe|asd)", password.lower()):
            advice.append("avoid keyboard or numeric sequences")

        verdict = (
            "very weak" if entropy < 28
            else "weak" if entropy < 40
            else "reasonable" if entropy < 60
            else "strong" if entropy < 80
            else "very strong"
        )
        return {
            "length": len(password),
            "entropy_bits": round(entropy, 1),
            "verdict": verdict,
            "advice": advice,
            "summary": f"{verdict} (~{entropy:.0f} bits)"
            + ("\n" + "\n".join(f"• {a}" for a in advice) if advice else ""),
        }


class HashFileTool(Tool):
    name = "hash_file"
    description = "Compute a file's checksum, streaming it rather than loading it into memory."
    permissions = frozenset({Permission.FILESYSTEM_READ})
    risk = RiskLevel.SAFE
    tags = ("security",)
    examples = ("what's the sha256 of this download?",)

    class Args(ToolArgs):
        path: str
        algorithm: Literal["md5", "sha1", "sha256", "sha512", "blake2b"] = "sha256"

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        path = ctx.resolve_path(args.path)
        if not path.is_file():
            raise ToolExecutionError(f"{path} does not exist")

        def _hash() -> str:
            digest = hashlib.new(args.algorithm)
            with path.open("rb") as handle:
                # Stream in 1 MiB blocks so a 10 GB file costs 1 MB of memory.
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
            return digest.hexdigest()

        checksum = await to_thread(_hash)
        size = path.stat().st_size
        return {
            "path": str(path),
            "algorithm": args.algorithm,
            "hash": checksum,
            "size": size,
            "summary": f"{args.algorithm} of {path.name} ({humanize_bytes(size)}):\n{checksum}",
        }


class VerifyChecksumTool(Tool):
    name = "verify_checksum"
    description = (
        "Check a file against an expected checksum. Compared in constant time so "
        "the result cannot be probed by timing."
    )
    permissions = frozenset({Permission.FILESYSTEM_READ})
    risk = RiskLevel.SAFE
    tags = ("security",)
    examples = ("does this download match the published hash?",)

    class Args(ToolArgs):
        path: str
        expected: str = Field(description="The published checksum.")
        algorithm: Literal["auto", "md5", "sha1", "sha256", "sha512"] = "auto"

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        path = ctx.resolve_path(args.path)
        if not path.is_file():
            raise ToolExecutionError(f"{path} does not exist")

        expected = args.expected.strip().lower()
        algorithm = args.algorithm
        if algorithm == "auto":
            # Infer from the digest length; this is what users actually paste.
            by_length = {32: "md5", 40: "sha1", 64: "sha256", 128: "sha512"}
            algorithm = by_length.get(len(expected), "")
            if not algorithm:
                raise ToolExecutionError(
                    f"cannot infer the algorithm from a {len(expected)}-character checksum; "
                    "pass `algorithm` explicitly"
                )

        def _hash() -> str:
            digest = hashlib.new(algorithm)
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
            return digest.hexdigest()

        actual = await to_thread(_hash)
        matches = hmac.compare_digest(actual, expected)
        return {
            "path": str(path),
            "algorithm": algorithm,
            "expected": expected,
            "actual": actual,
            "matches": matches,
            "summary": (
                f"✓ {path.name} matches the expected {algorithm}."
                if matches
                else f"✕ MISMATCH — {path.name} does not match.\n"
                f"  expected {expected}\n  actual   {actual}\n"
                "Do not trust this file."
            ),
        }


class DecodeJwtTool(Tool):
    name = "decode_jwt"
    description = (
        "Read the header and claims of a JWT, including when it expires. This "
        "does NOT verify the signature — it cannot tell you the token is genuine."
    )
    risk = RiskLevel.LOW
    tags = ("security", "development")
    examples = ("what's in this token?", "when does this JWT expire?")

    class Args(ToolArgs):
        token: str

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        from glaze.safety.redaction import register_secret

        register_secret(args.token)
        parts = args.token.strip().split(".")
        if len(parts) < 2:
            raise ToolExecutionError("that does not look like a JWT (expected header.payload.signature)")

        def _segment(text: str) -> dict[str, Any]:
            padded = text + "=" * (-len(text) % 4)
            try:
                return json.loads(base64.urlsafe_b64decode(padded))
            except (ValueError, json.JSONDecodeError) as exc:
                raise ToolExecutionError(f"could not decode a JWT segment: {exc}") from exc

        header, claims = _segment(parts[0]), _segment(parts[1])
        notes = []
        now = datetime.now(UTC)
        for field, _label in (("exp", "expires"), ("iat", "issued"), ("nbf", "not before")):
            if isinstance(claims.get(field), (int, float)):
                moment = datetime.fromtimestamp(claims[field], UTC)
                claims[f"{field}_readable"] = moment.isoformat()
                if field == "exp":
                    notes.append(
                        f"expired {_ago(now - moment)} ago"
                        if moment < now
                        else f"expires in {_ago(moment - now)}"
                    )
                elif field == "iat":
                    notes.append(f"issued {_ago(now - moment)} ago")

        return {
            "header": header,
            "claims": claims,
            "signature_verified": False,
            "notes": notes,
            "summary": f"alg={header.get('alg')} typ={header.get('typ')}\n"
            + json.dumps(claims, indent=2, default=str)[:2000]
            + ("\n" + "; ".join(notes) if notes else "")
            + "\n\nNote: the signature was NOT verified.",
        }


class GenerateTokenTool(Tool):
    name = "generate_token"
    description = "Generate a cryptographically secure random token, key or salt."
    risk = RiskLevel.LOW
    tags = ("security", "development")

    class Args(ToolArgs):
        bytes_length: int = Field(default=32, ge=8, le=256)
        encoding: Literal["hex", "base64", "urlsafe"] = "urlsafe"

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        from glaze.safety.redaction import register_secret

        raw = secrets.token_bytes(args.bytes_length)
        token = {
            "hex": raw.hex(),
            "base64": base64.b64encode(raw).decode(),
            "urlsafe": base64.urlsafe_b64encode(raw).decode().rstrip("="),
        }[args.encoding]
        register_secret(token)
        return {
            "token": token,
            "bytes": args.bytes_length,
            "encoding": args.encoding,
            "summary": f"{args.bytes_length * 8}-bit token ({args.encoding}):\n{token}",
        }


class HmacTool(Tool):
    name = "hmac"
    description = "Compute or verify an HMAC signature over a message."
    risk = RiskLevel.LOW
    tags = ("security", "development")

    class Args(ToolArgs):
        message: str
        key: str
        algorithm: Literal["sha256", "sha1", "sha512"] = "sha256"
        expected: str | None = Field(
            default=None, description="If given, verify instead of compute."
        )

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        from glaze.safety.redaction import register_secret

        register_secret(args.key)
        signature = hmac.new(
            args.key.encode(), args.message.encode(), getattr(hashlib, args.algorithm)
        ).hexdigest()

        if args.expected is not None:
            matches = hmac.compare_digest(signature, args.expected.strip().lower())
            return {
                "matches": matches,
                "signature": signature,
                "summary": "✓ Signature is valid." if matches else "✕ Signature does NOT match.",
            }
        return {"signature": signature, "algorithm": args.algorithm, "summary": signature}


class ScanSecretsTool(Tool):
    name = "scan_secrets"
    description = (
        "Scan files for accidentally committed credentials — API keys, tokens, "
        "private keys. Reports the location and kind, never the secret itself."
    )
    permissions = frozenset({Permission.FILESYSTEM_READ})
    risk = RiskLevel.SAFE
    tags = ("security", "development")
    examples = ("did I commit any API keys?",)

    class Args(ToolArgs):
        directory: str = "."
        limit: int = Field(default=100, ge=1, le=1000)

    args_model = Args

    #: Deliberately conservative: a false positive costs a glance, a false
    #: negative costs a leaked key.
    PATTERNS = (
        ("OpenAI key", re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}")),
        ("Anthropic key", re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{20,}")),
        ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}")),
        ("AWS access key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
        ("GitHub token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}")),
        ("Slack token", re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}")),
        ("private key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |PGP )?PRIVATE KEY-----")),
        ("hardcoded password", re.compile(r"(?i)(?:password|passwd|secret)\s*[:=]\s*['\"][^'\"]{8,}['\"]")),
        ("JWT", re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}")),
    )

    SKIP = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build"}

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        root = ctx.resolve_path(args.directory)
        if not root.is_dir():
            raise ToolExecutionError(f"{root} is not a directory")

        def _scan() -> list[dict[str, Any]]:
            findings: list[dict[str, Any]] = []
            for path in root.rglob("*"):
                if len(findings) >= args.limit:
                    break
                if not path.is_file() or path.stat().st_size > 2_000_000:
                    continue
                if any(part in self.SKIP for part in path.relative_to(root).parts):
                    continue
                try:
                    text = path.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                for kind, pattern in self.PATTERNS:
                    for match in pattern.finditer(text):
                        line = text.count("\n", 0, match.start()) + 1
                        findings.append(
                            {
                                "path": str(path.relative_to(root)),
                                "line": line,
                                "kind": kind,
                                # Never echo the secret: a fingerprint is enough
                                # to find it, and safe to put in a log.
                                "fingerprint": hashlib.sha256(
                                    match.group(0).encode()
                                ).hexdigest()[:12],
                            }
                        )
                        break  # one finding per pattern per file is enough
            return findings

        findings = await to_thread(_scan)
        return {
            "directory": str(root),
            "count": len(findings),
            "findings": findings,
            "summary": (
                f"⚠ {len(findings)} possible secret(s) found:\n"
                + "\n".join(f"  {f['path']}:{f['line']}  {f['kind']}" for f in findings[:30])
                + "\n\nRotate anything real, then remove it from the file and from git history."
            )
            if findings
            else "No credentials detected.",
        }


def _entropy(password: str) -> float:
    """Shannon-style entropy estimate from the character classes actually used."""
    import math

    if not password:
        return 0.0
    pool = 0
    if re.search(r"[a-z]", password):
        pool += 26
    if re.search(r"[A-Z]", password):
        pool += 26
    if re.search(r"\d", password):
        pool += 10
    if re.search(r"[^\w\s]", password):
        pool += 32
    if re.search(r"\s", password):
        pool += 1
    pool = max(pool, 2)
    entropy = len(password) * math.log2(pool)
    # Repetition means the real entropy is lower than the naive estimate.
    unique_ratio = len(set(password)) / len(password)
    return entropy * (0.5 + 0.5 * unique_ratio)


def _ago(delta: Any) -> str:
    seconds = abs(delta.total_seconds())
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{seconds / 60:.0f}m"
    if seconds < 86400:
        return f"{seconds / 3600:.1f}h"
    return f"{seconds / 86400:.1f}d"


class SecuritySkill(Skill):
    """Credentials, checksums and token inspection."""

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="security",
            description="Generate and assess passwords, hash and verify files, "
            "decode JWTs, and scan for committed secrets.",
            version="1.0.0",
            permissions=frozenset({Permission.FILESYSTEM_READ}),
            examples=(
                "generate a strong password",
                "does this download match the published sha256?",
                "did I commit any API keys?",
            ),
            tags=("security",),
            builtin=True,
        )

    def build_tools(self) -> Sequence[Tool]:
        return [
            GeneratePasswordTool(),
            PasswordStrengthTool(),
            GenerateTokenTool(),
            HashFileTool(),
            VerifyChecksumTool(),
            DecodeJwtTool(),
            HmacTool(),
            ScanSecretsTool(),
        ]


SKILL = SecuritySkill()

__all__ = ["SKILL", "SecuritySkill"]
