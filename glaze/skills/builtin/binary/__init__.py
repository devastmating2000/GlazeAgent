"""Binary analysis: what is this executable, and what does it do to the system?

Answers the questions asked of an unknown binary before anyone runs it — what
format and architecture, what it links against, what API calls it imports, what
strings it carries, whether it looks packed, and which exploit mitigations were
compiled in.

The parsing is in :mod:`._formats` and needs no third-party library, so this
works on a machine where nothing has been installed. Where a real toolchain is
present the `disasm` skill goes further; this skill is the part that always
works.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.types import Permission, RiskLevel
from glaze.core.utils.asyncio_utils import to_thread
from glaze.skills.base import Skill, SkillManifest
from glaze.skills.builtin.binary._formats import (
    BinaryFormatError,
    BinaryInfo,
    detect_format,
    entropy,
    parse,
)
from glaze.tools.base import Tool, ToolArgs, ToolContext

#: Imports worth pointing out: what a binary can do to the machine.
_INTERESTING_IMPORTS = {
    "process": (
        "CreateProcess", "CreateRemoteThread", "WriteProcessMemory", "ReadProcessMemory",
        "OpenProcess", "NtCreateThreadEx", "ptrace", "fork", "execve", "posix_spawn",
    ),
    "network": (
        "socket", "connect", "send", "recv", "WSAStartup", "InternetOpen",
        "HttpSendRequest", "URLDownloadToFile", "getaddrinfo", "curl_easy_perform",
    ),
    "persistence": (
        "RegSetValue", "RegCreateKey", "CreateService", "StartService",
        "SetWindowsHookEx", "schtasks", "crontab",
    ),
    "crypto": (
        "CryptEncrypt", "CryptDecrypt", "BCryptEncrypt", "EVP_Encrypt",
        "AES_encrypt", "SHA256", "RtlEncryptMemory",
    ),
    "anti-analysis": (
        "IsDebuggerPresent", "CheckRemoteDebuggerPresent", "NtQueryInformationProcess",
        "OutputDebugString", "GetTickCount", "QueryPerformanceCounter",
    ),
    "privilege": (
        "AdjustTokenPrivileges", "OpenProcessToken", "LookupPrivilegeValue",
        "setuid", "seteuid", "setgid", "CreateProcessAsUser",
    ),
}

_ASCII = re.compile(rb"[\x20-\x7e]{4,}")
# The lookbehind matters: without it a UTF-16 run directly after an ASCII
# string starts one byte early, pairing that string's last character with
# the NUL terminator and prefixing a stray letter onto the result.
_UTF16 = re.compile(rb"(?<![\x20-\x7e])(?:[\x20-\x7e]\x00){4,}")


class _BinaryTool(Tool):
    tags = ("binary", "reverse-engineering", "executable")
    permissions = frozenset({Permission.FILESYSTEM_READ})
    risk = RiskLevel.SAFE

    async def _load(self, ctx: ToolContext, path_arg: str, *, limit: int = 512 << 20) -> tuple[Path, bytes]:
        path = ctx.resolve_path(path_arg)
        if not await to_thread(path.is_file):
            raise ToolExecutionError(f"no such file: {path}")
        size = await to_thread(lambda: path.stat().st_size)
        if size > limit:
            raise ToolExecutionError(
                f"{path.name} is {size / 1e9:.1f} GB — too large to load into memory"
            )
        return path, await to_thread(path.read_bytes)


class IdentifyTool(_BinaryTool):
    name = "identify"
    description = (
        "Identify a file: its executable format, architecture, whether it is "
        "stripped, and which exploit mitigations it was built with."
    )
    examples = ("what is this file?", "is this binary 32 or 64 bit?", "is this stripped?")

    class Args(ToolArgs):
        path: str

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        path, data = await self._load(ctx, args.path)
        try:
            info = await to_thread(parse, path, data)
        except BinaryFormatError as exc:
            raise ToolExecutionError(str(exc)) from exc
        payload = info.to_dict()
        # The section list is long and rarely what "what is this?" is asking.
        payload.pop("sections", None)
        payload["summary"] = _summarise(info)
        return payload


class SectionsTool(_BinaryTool):
    name = "sections"
    description = (
        "List a binary's sections or segments with their address, size, "
        "permissions and entropy. High entropy in a code section means packed."
    )
    examples = ("is this binary packed?", "show me the sections")

    class Args(ToolArgs):
        path: str

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        path, data = await self._load(ctx, args.path)
        info = await to_thread(parse, path, data)
        if not info.sections:
            raise ToolExecutionError(f"{path.name} is {info.format}; it has no section table")

        suspicious = [
            section
            for section in info.sections
            if section.entropy > 7.2 and section.file_size > 4096
        ]
        writable_executable = [
            section
            for section in info.sections
            if "w" in section.permissions and "x" in section.permissions
        ]
        notes = []
        if suspicious:
            notes.append(
                "High-entropy sections ("
                + ", ".join(s.name for s in suspicious)
                + ") — compressed, encrypted or packed."
            )
        if writable_executable:
            notes.append(
                "Writable AND executable: "
                + ", ".join(s.name for s in writable_executable)
                + " — unusual outside a JIT, and a classic packer signature."
            )
        return {
            "path": str(path),
            "format": info.format,
            "count": len(info.sections),
            "sections": [section.to_dict() for section in info.sections],
            "notes": notes,
            "summary": "\n".join(
                [f"{'section':<20} {'vaddr':>12} {'size':>10}  perm entropy"]
                + [section.render() for section in info.sections]
                + (["", *notes] if notes else [])
            ),
        }


class ImportsTool(_BinaryTool):
    name = "imports"
    description = (
        "What a binary calls into: its dynamic libraries and the functions it "
        "imports from each, grouped by what those functions let it do."
    )
    examples = ("what does this binary import?", "does this program touch the network?")

    class Args(ToolArgs):
        path: str
        library: str = Field(default="", description="Only show imports from this library.")
        limit: int = Field(default=200, ge=1, le=5000)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        path, data = await self._load(ctx, args.path)
        info = await to_thread(parse, path, data)
        imports = info.imports
        if args.library:
            needle = args.library.lower()
            imports = {lib: syms for lib, syms in imports.items() if needle in lib.lower()}
        if not imports:
            return {
                "path": str(path),
                "count": 0,
                "summary": f"{path.name} imports nothing — it is statically linked or has no import table.",
            }

        all_symbols = [symbol for symbols in imports.values() for symbol in symbols]
        capabilities = _classify_imports(all_symbols)

        lines = []
        shown = 0
        for library, symbols in sorted(imports.items()):
            lines.append(f"{library} ({len(symbols)})")
            room = max(0, args.limit - shown)
            lines += [f"  {symbol}" for symbol in symbols[:room]]
            shown += min(room, len(symbols))
            if shown >= args.limit:
                remaining = len(all_symbols) - shown
                if remaining > 0:
                    lines.append(f"  … {remaining} more not shown")
                break

        if capabilities:
            lines.append("")
            lines.append("Capabilities implied by these imports:")
            lines += [
                f"  {area}: {', '.join(sorted(symbols)[:8])}"
                for area, symbols in sorted(capabilities.items())
            ]

        return {
            "path": str(path),
            "libraries": sorted(imports),
            "count": len(all_symbols),
            "imports": {lib: syms[:500] for lib, syms in imports.items()},
            "capabilities": {area: sorted(syms) for area, syms in capabilities.items()},
            "summary": "\n".join(lines),
        }


class ExportsTool(_BinaryTool):
    name = "exports"
    description = "The functions a library or executable makes available to others."
    examples = ("what does this DLL export?", "list the exported symbols")

    class Args(ToolArgs):
        path: str
        filter: str = Field(default="", description="Only exports containing this text.")
        limit: int = Field(default=200, ge=1, le=5000)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        path, data = await self._load(ctx, args.path)
        info = await to_thread(parse, path, data)
        exports = info.exports
        if args.filter:
            needle = args.filter.lower()
            exports = [name for name in exports if needle in name.lower()]
        shown = exports[: args.limit]
        return {
            "path": str(path),
            "count": len(exports),
            "exports": shown,
            "summary": "\n".join(shown)
            + (f"\n… {len(exports) - len(shown)} more" if len(exports) > len(shown) else "")
            or f"{path.name} exports nothing.",
        }


class StringsTool(_BinaryTool):
    name = "strings"
    description = (
        "Extract readable text from a binary — URLs, file paths, error messages, "
        "registry keys. Often the fastest way to see what a program does."
    )
    timeout = 120.0
    examples = ("what URLs are in this binary?", "run strings on this file")

    class Args(ToolArgs):
        path: str
        min_length: int = Field(default=6, ge=4, le=100)
        filter: str = Field(default="", description="Only strings matching this regex.")
        kind: str = Field(
            default="all",
            pattern="^(all|urls|paths|registry|ips|interesting)$",
            description="interesting = URLs, paths, registry keys and commands together.",
        )
        limit: int = Field(default=200, ge=1, le=5000)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        path, data = await self._load(ctx, args.path)

        def _extract() -> list[str]:
            found: list[str] = []
            seen: set[str] = set()
            for pattern, encoding in ((_ASCII, "ascii"), (_UTF16, "utf-16-le")):
                for match in pattern.finditer(data):
                    try:
                        text = match.group().decode(encoding, "ignore").rstrip("\x00")
                    except (UnicodeDecodeError, LookupError):
                        continue
                    if len(text) < args.min_length or text in seen:
                        continue
                    seen.add(text)
                    found.append(text)
            return found

        strings = await to_thread(_extract)
        strings = _filter_strings(strings, kind=args.kind, pattern=args.filter)
        shown = strings[: args.limit]
        return {
            "path": str(path),
            "count": len(strings),
            "strings": shown,
            "summary": "\n".join(shown)
            + (f"\n… {len(strings) - len(shown)} more" if len(strings) > len(shown) else "")
            or "No matching strings.",
        }


class HexdumpTool(_BinaryTool):
    name = "hexdump"
    description = "Show raw bytes at an offset, in hex with the ASCII alongside."
    examples = ("show me the first 256 bytes", "hexdump at offset 0x400")

    class Args(ToolArgs):
        path: str
        offset: int = Field(default=0, ge=0)
        length: int = Field(default=256, ge=1, le=65536)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        path, data = await self._load(ctx, args.path)
        if args.offset >= len(data):
            raise ToolExecutionError(
                f"offset {args.offset} is past the end — {path.name} is {len(data)} bytes"
            )
        chunk = data[args.offset : args.offset + args.length]
        lines = []
        for index in range(0, len(chunk), 16):
            row = chunk[index : index + 16]
            hexed = " ".join(f"{byte:02x}" for byte in row).ljust(47)
            text = "".join(chr(byte) if 0x20 <= byte < 0x7F else "." for byte in row)
            lines.append(f"{args.offset + index:08x}  {hexed}  |{text}|")
        return {
            "path": str(path),
            "offset": args.offset,
            "length": len(chunk),
            "summary": "\n".join(lines),
        }


class EntropyMapTool(_BinaryTool):
    name = "entropy"
    description = (
        "Entropy across the file, block by block. Flat and high means encrypted "
        "or compressed; a sharp rise partway through often means an appended payload."
    )
    examples = ("is there something hidden in this file?", "is this packed?")

    class Args(ToolArgs):
        path: str
        blocks: int = Field(default=32, ge=4, le=256)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        path, data = await self._load(ctx, args.path)
        if not data:
            raise ToolExecutionError(f"{path.name} is empty")
        block_size = max(1, len(data) // args.blocks)

        def _measure() -> list[dict[str, Any]]:
            return [
                {
                    "offset": start,
                    "entropy": round(entropy(data[start : start + block_size]), 3),
                }
                for start in range(0, len(data), block_size)
            ][: args.blocks]

        blocks = await to_thread(_measure)
        overall = round(await to_thread(entropy, data), 3)
        lines = [
            f"{block['offset']:08x}  {block['entropy']:5.2f}  "
            + "█" * int(block["entropy"] * 5)
            for block in blocks
        ]
        verdict = (
            "compressed, encrypted or packed"
            if overall > 7.2
            else "mixed code and data" if overall > 5.5 else "mostly text or sparse data"
        )
        return {
            "path": str(path),
            "overall_entropy": overall,
            "blocks": blocks,
            "verdict": verdict,
            "summary": f"Overall entropy {overall:.2f} — {verdict}.\n\n" + "\n".join(lines),
        }


class CompareBinariesTool(_BinaryTool):
    name = "diff"
    description = (
        "Compare two builds of the same program: which sections changed size, "
        "which imports and exports appeared or disappeared."
    )
    examples = ("what changed between these two builds?", "diff these binaries")

    class Args(ToolArgs):
        left: str
        right: str

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        left_path, left_data = await self._load(ctx, args.left)
        right_path, right_data = await self._load(ctx, args.right)
        left = await to_thread(parse, left_path, left_data)
        right = await to_thread(parse, right_path, right_data)

        left_sections = {s.name: s for s in left.sections}
        right_sections = {s.name: s for s in right.sections}
        changed = [
            {
                "section": name,
                "before": left_sections[name].file_size,
                "after": right_sections[name].file_size,
                "delta": right_sections[name].file_size - left_sections[name].file_size,
            }
            for name in sorted(set(left_sections) & set(right_sections))
            if left_sections[name].file_size != right_sections[name].file_size
        ]

        left_imports = {s for symbols in left.imports.values() for s in symbols}
        right_imports = {s for symbols in right.imports.values() for s in symbols}

        payload = {
            "left": str(left_path),
            "right": str(right_path),
            "identical": left_data == right_data,
            "size_delta": len(right_data) - len(left_data),
            "sections_added": sorted(set(right_sections) - set(left_sections)),
            "sections_removed": sorted(set(left_sections) - set(right_sections)),
            "sections_changed": changed,
            "imports_added": sorted(right_imports - left_imports),
            "imports_removed": sorted(left_imports - right_imports),
            "exports_added": sorted(set(right.exports) - set(left.exports)),
            "exports_removed": sorted(set(left.exports) - set(right.exports)),
        }
        if payload["identical"]:
            payload["summary"] = "The two files are byte-for-byte identical."
            return payload

        lines = [f"Size: {len(left_data):,} → {len(right_data):,} ({payload['size_delta']:+,})"]
        for label, key in (
            ("Sections added", "sections_added"),
            ("Sections removed", "sections_removed"),
            ("Imports added", "imports_added"),
            ("Imports removed", "imports_removed"),
            ("Exports added", "exports_added"),
            ("Exports removed", "exports_removed"),
        ):
            values = payload[key]
            if values:
                lines.append(f"{label} ({len(values)}): " + ", ".join(values[:20]))
        for entry in changed[:20]:
            lines.append(f"  {entry['section']}: {entry['before']:,} → {entry['after']:,} ({entry['delta']:+,})")
        payload["summary"] = "\n".join(lines)
        return payload


class HardeningTool(_BinaryTool):
    name = "hardening"
    description = (
        "Which exploit mitigations a binary was compiled with — NX, PIE/ASLR, "
        "RELRO, stack canaries, CFG — and what is missing."
    )
    examples = ("is this binary hardened?", "does it have ASLR?", "checksec this")

    class Args(ToolArgs):
        path: str

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        path, data = await self._load(ctx, args.path)
        info = await to_thread(parse, path, data)
        if not info.hardening:
            raise ToolExecutionError(
                f"{path.name} is {info.format}; hardening flags are not defined for that format"
            )

        missing = [
            key
            for key, value in info.hardening.items()
            if value is False and key not in {"no_isolation", "no_bind", "wdm_driver"}
        ]
        advice = {
            "nx": "compile with -z noexecstack (GCC/Clang) or /NXCOMPAT (MSVC)",
            "pie": "compile with -fPIE -pie, or /DYNAMICBASE on MSVC",
            "aslr": "link with /DYNAMICBASE",
            "stack_canary": "compile with -fstack-protector-strong",
            "fortify_source": "compile with -D_FORTIFY_SOURCE=2 -O2",
            "control_flow_guard": "compile with /guard:cf",
            "high_entropy_va": "link with /HIGHENTROPYVA (64-bit only)",
        }
        lines = [
            f"{key:<22} {'yes' if value is True else 'NO' if value is False else value}"
            for key, value in sorted(info.hardening.items())
        ]
        if missing:
            lines.append("")
            lines.append("Missing:")
            lines += [f"  {key} — {advice[key]}" for key in missing if key in advice]
        if info.hardening.get("relro") == "partial":
            lines.append("  relro is partial — link with -Wl,-z,relro,-z,now for full RELRO")
        return {
            "path": str(path),
            "format": info.format,
            "hardening": info.hardening,
            "missing": missing,
            "notes": info.notes,
            "summary": "\n".join(lines),
        }


class FileTypeTool(_BinaryTool):
    name = "filetype"
    description = (
        "Identify what a file is from its magic bytes, whatever its extension "
        "says. Answers 'is this actually a PDF?'"
    )
    examples = ("what type of file is this really?",)

    class Args(ToolArgs):
        path: str

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        path = ctx.resolve_path(args.path)
        if not await to_thread(path.is_file):
            raise ToolExecutionError(f"no such file: {path}")

        head = await to_thread(_read_head, path, 4096)
        detected = detect_format(head)
        if detected == "unknown":
            detected = _sniff(head)
        extension = path.suffix.lower().lstrip(".")
        mismatch = bool(extension) and extension not in detected.lower().replace("-", "")
        return {
            "path": str(path),
            "detected": detected,
            "extension": extension,
            "extension_matches": not mismatch,
            "summary": f"{path.name}: {detected}"
            + (
                f" — but the extension says .{extension}. The file is not what it claims."
                if mismatch and detected != "unknown"
                else ""
            ),
        }


def _read_head(path: Path, size: int) -> bytes:
    with path.open("rb") as handle:
        return handle.read(size)


_MAGIC = (
    (b"%PDF-", "PDF document"),
    (b"\x89PNG\r\n\x1a\n", "PNG image"),
    (b"\xff\xd8\xff", "JPEG image"),
    (b"GIF87a", "GIF image"),
    (b"GIF89a", "GIF image"),
    (b"RIFF", "RIFF container (WAV/AVI/WebP)"),
    (b"OggS", "Ogg media"),
    (b"fLaC", "FLAC audio"),
    (b"ID3", "MP3 audio"),
    (b"\x1f\x8b", "gzip archive"),
    (b"BZh", "bzip2 archive"),
    (b"\xfd7zXZ", "xz archive"),
    (b"7z\xbc\xaf\x27\x1c", "7-Zip archive"),
    (b"Rar!", "RAR archive"),
    (b"SQLite format 3", "SQLite database"),
    (b"\xd0\xcf\x11\xe0", "legacy Microsoft Office document"),
    (b"{\\rtf", "RTF document"),
    (b"\x00\x00\x01\x00", "Windows icon"),
    (b"MSCF", "Microsoft cabinet"),
    (b"\xed\xab\xee\xdb", "RPM package"),
    (b"!<arch>", "ar archive (static library or .deb)"),
)


def _sniff(head: bytes) -> str:
    for magic, description in _MAGIC:
        if head.startswith(magic):
            return description
    if head.startswith(b"#!"):
        interpreter = head[2:80].split(b"\n", 1)[0].decode("utf-8", "replace").strip()
        return f"script ({interpreter})"
    try:
        head.decode("utf-8")
    except UnicodeDecodeError:
        return "unknown binary data"
    return "UTF-8 text"


def _summarise(info: BinaryInfo) -> str:
    # Section listings belong to binary.sections; "what is this?" wants the
    # identity and what the binary can do.
    lines = [info.render(sections=False)]
    if info.import_count:
        capabilities = _classify_imports(
            [symbol for symbols in info.imports.values() for symbol in symbols]
        )
        if capabilities:
            lines.append("")
            lines.append("Capabilities: " + ", ".join(sorted(capabilities)))
    return "\n".join(lines)


def _classify_imports(symbols: Sequence[str]) -> dict[str, set[str]]:
    """Group imported symbols by what having them implies the binary can do."""
    found: dict[str, set[str]] = {}
    for symbol in symbols:
        for area, markers in _INTERESTING_IMPORTS.items():
            if any(marker.lower() in symbol.lower() for marker in markers):
                found.setdefault(area, set()).add(symbol)
    return found


_URL = re.compile(r"^(https?|ftp|ws)://", re.IGNORECASE)
_PATH = re.compile(r"^(/[\w.\-]+){2,}|^[A-Za-z]:\\")
_REGISTRY = re.compile(r"^(HKEY_|SOFTWARE\\|SYSTEM\\)", re.IGNORECASE)
_IP = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
_COMMAND = re.compile(r"\b(cmd\.exe|powershell|/bin/sh|/bin/bash|rundll32|regsvr32)\b", re.I)


def _filter_strings(strings: list[str], *, kind: str, pattern: str) -> list[str]:
    if pattern:
        try:
            regex = re.compile(pattern, re.IGNORECASE)
        except re.error as exc:
            raise ToolExecutionError(f"invalid regular expression: {exc}") from exc
        strings = [text for text in strings if regex.search(text)]

    matchers = {
        "urls": lambda t: bool(_URL.match(t)),
        "paths": lambda t: bool(_PATH.match(t)),
        "registry": lambda t: bool(_REGISTRY.match(t)),
        "ips": lambda t: bool(_IP.match(t)),
        "interesting": lambda t: bool(
            _URL.match(t) or _REGISTRY.match(t) or _COMMAND.search(t) or _IP.match(t)
        ),
    }
    matcher = matchers.get(kind)
    return [text for text in strings if matcher(text)] if matcher else strings


class BinarySkill(Skill):
    """Identify, inspect and compare executables without a toolchain."""

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="binary",
            description="Analyse executables: format, architecture, sections, "
            "imports, exports, strings, entropy and exploit mitigations.",
            version="1.0.0",
            permissions=frozenset({Permission.FILESYSTEM_READ}),
            examples=(
                "what is this file?",
                "what does this binary import?",
                "is this executable packed?",
                "is this binary hardened?",
            ),
            tags=("binary", "reverse-engineering", "security", "development"),
            builtin=True,
        )

    def build_tools(self) -> Sequence[Tool]:
        return [
            IdentifyTool(),
            FileTypeTool(),
            SectionsTool(),
            ImportsTool(),
            ExportsTool(),
            StringsTool(),
            HexdumpTool(),
            EntropyMapTool(),
            HardeningTool(),
            CompareBinariesTool(),
        ]


SKILL = BinarySkill()

__all__ = ["SKILL", "BinarySkill"]
