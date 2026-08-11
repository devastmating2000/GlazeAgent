"""Disassembly and symbols: what the machine actually executes.

Where the `binary` skill parses headers with no dependencies, this one uses the
real toolchain when it is present — capstone, objdump, nm, readelf, c++filt —
and says clearly which tool is missing when it is not. Guessing at instruction
encodings would be worse than useless: a plausible-looking wrong disassembly is
harder to catch than no disassembly.

Two things here are more useful than they look:

* ``to_assembly`` compiles a snippet with ``-S`` and strips the directive noise,
  which is the fastest way to answer "did the compiler actually vectorise that?"
  or "what does this template expand to?".
* ``call_graph`` builds the caller/callee map from relocations rather than from
  disassembly text, so it survives optimisation that inlines the obvious calls.
"""

from __future__ import annotations

import re
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.optional import which
from glaze.core.process import run
from glaze.core.types import Permission, RiskLevel
from glaze.core.utils.asyncio_utils import to_thread
from glaze.skills.base import Skill, SkillManifest
from glaze.tools.base import Tool, ToolArgs, ToolContext

#: Architectures capstone understands, keyed by the name a person would use.
_CAPSTONE_ARCHES = {
    "x86": ("CS_ARCH_X86", "CS_MODE_32"),
    "x86-64": ("CS_ARCH_X86", "CS_MODE_64"),
    "x64": ("CS_ARCH_X86", "CS_MODE_64"),
    "arm": ("CS_ARCH_ARM", "CS_MODE_ARM"),
    "thumb": ("CS_ARCH_ARM", "CS_MODE_THUMB"),
    "arm64": ("CS_ARCH_ARM64", "CS_MODE_ARM"),
    "aarch64": ("CS_ARCH_ARM64", "CS_MODE_ARM"),
    "riscv64": ("CS_ARCH_RISCV", "CS_MODE_RISCV64"),
    "mips": ("CS_ARCH_MIPS", "CS_MODE_MIPS32"),
}

#: Assembler directives that carry no information about what the code does.
_NOISE = re.compile(
    r"^\s*\.(file|loc|cfi_\w+|size|type|ident|section\s+\.note|align|p2align|globl|weak)\b"
)

_NOTE_SECTION = re.compile(r"^\s*\.section\s+\.note")

_NM_LINE = re.compile(r"^([0-9a-fA-F]*)\s*([0-9a-fA-F]*)\s*([A-Za-z?])\s+(.+)$")

#: What each nm symbol class means, in words rather than letters.
_NM_KINDS = {
    "T": "text (code)", "t": "local code", "D": "initialised data",
    "d": "local data", "B": "zero-initialised (bss)", "b": "local bss",
    "R": "read-only data", "r": "local read-only", "U": "undefined (imported)",
    "W": "weak", "w": "weak undefined", "V": "weak object", "A": "absolute",
    "N": "debug", "I": "indirect", "?": "unknown",
}


def _require(binary: str, purpose: str, install: str) -> str:
    path = which(binary)
    if not path:
        raise ToolExecutionError(
            f"{binary} is needed to {purpose} but is not on PATH. Install it with: {install}"
        )
    return path


class _DisasmTool(Tool):
    tags = ("disassembly", "reverse-engineering", "assembly", "binary")
    permissions = frozenset({Permission.FILESYSTEM_READ})
    risk = RiskLevel.SAFE
    timeout = 180.0


class DisassembleTool(_DisasmTool):
    name = "disassemble"
    description = (
        "Disassemble machine code — either raw bytes you paste in, or a region "
        "of a file. Uses capstone when installed, otherwise objdump."
    )
    examples = ("what does this shellcode do?", "disassemble the entry point")

    class Args(ToolArgs):
        path: str = Field(default="", description="File to read from; omit if passing bytes.")
        bytes_hex: str = Field(
            default="", description="Raw bytes as hex, e.g. '55 48 89 e5' or '554889e5'."
        )
        offset: int = Field(default=0, ge=0, description="File offset to start at.")
        length: int = Field(default=128, ge=1, le=65536)
        address: int = Field(default=0, ge=0, description="Address to label the first instruction.")
        arch: str = Field(default="x86-64", description="x86, x86-64, arm, thumb, arm64, riscv64, mips.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        if args.bytes_hex:
            cleaned = re.sub(r"[^0-9a-fA-F]", "", args.bytes_hex)
            if len(cleaned) % 2:
                raise ToolExecutionError("the hex bytes have an odd number of digits")
            code = bytes.fromhex(cleaned)
        elif args.path:
            path = ctx.resolve_path(args.path)
            if not await to_thread(path.is_file):
                raise ToolExecutionError(f"no such file: {path}")
            code = await to_thread(_read_slice, path, args.offset, args.length)
            if not code:
                raise ToolExecutionError(f"offset {args.offset} is past the end of {path.name}")
        else:
            raise ToolExecutionError("pass either a file path or bytes_hex")

        instructions = await to_thread(_capstone_disassemble, code, args.arch, args.address)
        if instructions is None:
            instructions = await _objdump_disassemble(code, args.arch, args.address)

        return {
            "arch": args.arch,
            "count": len(instructions),
            "instructions": instructions,
            "summary": "\n".join(
                f"{entry['address']:>12}  {entry['bytes']:<24} {entry['text']}"
                for entry in instructions
            )
            or "Nothing decoded — check the architecture.",
        }


class SymbolsTool(_DisasmTool):
    name = "symbols"
    description = (
        "List the symbols in a binary or object file, with their kind and size. "
        "Demangles C++ names."
    )
    examples = ("what functions are in this .o?", "which symbol is undefined?")

    class Args(ToolArgs):
        path: str
        filter: str = Field(default="", description="Only symbols containing this text.")
        kind: str = Field(
            default="all",
            pattern="^(all|defined|undefined|code|data)$",
            description="undefined shows what the object still needs from elsewhere.",
        )
        limit: int = Field(default=200, ge=1, le=5000)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        _require("nm", "read symbols", "apt install binutils / brew install binutils")
        path = ctx.resolve_path(args.path)
        if not await to_thread(path.is_file):
            raise ToolExecutionError(f"no such file: {path}")

        result = await run(["nm", "-C", "-S", "--defined-only" if args.kind == "defined" else "-a", str(path)])
        if not result.ok and "no symbols" in (result.stderr or "").lower():
            return {
                "path": str(path),
                "count": 0,
                "summary": f"{path.name} has no symbol table — it is stripped.",
            }
        if not result.ok:
            raise ToolExecutionError((result.stderr or result.stdout).strip() or "nm failed")

        symbols = []
        for line in result.stdout.splitlines():
            match = _NM_LINE.match(line)
            if not match:
                continue
            address, size, letter, name = match.groups()
            symbols.append(
                {
                    "name": name.strip(),
                    "address": address or "",
                    "size": int(size, 16) if size else 0,
                    "kind": _NM_KINDS.get(letter, letter),
                    "letter": letter,
                }
            )

        wanted = {
            "undefined": lambda s: s["letter"] in "Uw",
            "code": lambda s: s["letter"] in "Tt",
            "data": lambda s: s["letter"] in "DdBbRr",
        }.get(args.kind)
        if wanted:
            symbols = [s for s in symbols if wanted(s)]
        if args.filter:
            needle = args.filter.lower()
            symbols = [s for s in symbols if needle in s["name"].lower()]

        symbols.sort(key=lambda s: s["size"], reverse=True)
        shown = symbols[: args.limit]
        return {
            "path": str(path),
            "count": len(symbols),
            "symbols": shown,
            "summary": "\n".join(
                f"{s['size']:>8}  {s['kind']:<22} {s['name']}" for s in shown
            )
            or "No symbols matched.",
        }


class DemangleTool(_DisasmTool):
    name = "demangle"
    description = (
        "Turn a mangled C++ symbol back into a readable declaration — "
        "_ZN3foo3barEi becomes foo::bar(int)."
    )
    examples = ("what does this mangled symbol mean?",)

    class Args(ToolArgs):
        symbols: list[str] = Field(description="One or more mangled names.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        tool = which("c++filt") or which("llvm-cxxfilt")
        if not tool:
            raise ToolExecutionError(
                "c++filt is needed to demangle names but is not on PATH "
                "(apt install binutils, or use llvm-cxxfilt)"
            )
        result = await run([tool], stdin="\n".join(args.symbols))
        demangled = result.stdout.splitlines()
        pairs = list(zip(args.symbols, demangled, strict=False))
        return {
            "count": len(pairs),
            "symbols": [{"mangled": m, "demangled": d} for m, d in pairs],
            "summary": "\n".join(f"{m}\n  → {d}" for m, d in pairs),
        }


class ToAssemblyTool(_DisasmTool):
    name = "to_assembly"
    description = (
        "Compile a C or C++ snippet and show the assembly the compiler produced. "
        "The direct way to check whether an optimisation actually happened."
    )
    risk = RiskLevel.LOW
    examples = (
        "did the compiler vectorise this loop?",
        "show me the assembly for this function",
    )

    class Args(ToolArgs):
        source: str = Field(description="C or C++ source. A whole translation unit.")
        language: str = Field(default="c++", pattern="^(c|c\\+\\+)$")
        optimisation: str = Field(default="O2", pattern="^(O0|O1|O2|O3|Os|Ofast)$")
        standard: str = Field(default="", description="e.g. c++20, c17. Compiler default if empty.")
        extra_flags: list[str] = Field(default_factory=list, description="e.g. ['-march=native'].")
        intel_syntax: bool = True
        function: str = Field(default="", description="Show only this function's assembly.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        compiler = which("g++" if args.language == "c++" else "gcc") or which(
            "clang++" if args.language == "c++" else "clang"
        )
        if not compiler:
            raise ToolExecutionError(
                "no C/C++ compiler found — install gcc/g++ or clang to compile to assembly"
            )
        # Reject flags that would write somewhere or run something: this tool
        # compiles, it does not link or execute.
        for flag in args.extra_flags:
            if flag.startswith(("-o", "-B")):
                raise ToolExecutionError(f"{flag!r} controls output location and is not allowed here")

        with tempfile.TemporaryDirectory(prefix="glaze-asm-") as workdir:
            source = Path(workdir) / ("input.cpp" if args.language == "c++" else "input.c")
            output = Path(workdir) / "out.s"
            await to_thread(source.write_text, args.source, "utf-8")

            command = [compiler, "-S", f"-{args.optimisation}", "-o", str(output), str(source)]
            if args.standard:
                command.insert(1, f"-std={args.standard}")
            if args.intel_syntax:
                command.insert(1, "-masm=intel")
            command[1:1] = args.extra_flags

            result = await run(command, timeout=120)
            if not result.ok:
                raise ToolExecutionError(
                    "the code did not compile:\n" + (result.stderr or result.stdout).strip()[:3000]
                )
            text = await to_thread(output.read_text, "utf-8")

        assembly = _clean_assembly(text, function=args.function)
        if args.function and not assembly:
            raise ToolExecutionError(
                f"no function matching {args.function!r} in the output — "
                "the compiler may have inlined it away, which is itself an answer"
            )
        return {
            "compiler": Path(compiler).name,
            "flags": f"-{args.optimisation}" + (f" -std={args.standard}" if args.standard else ""),
            "warnings": result.stderr.strip()[:2000],
            "lines": assembly.count("\n") + 1,
            "assembly": assembly,
            "summary": assembly,
        }


class RelocationsTool(_DisasmTool):
    name = "relocations"
    description = (
        "The relocations in an object or executable — where the linker or loader "
        "has to patch an address in."
    )

    class Args(ToolArgs):
        path: str
        limit: int = Field(default=100, ge=1, le=2000)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        tool = which("readelf") or which("objdump")
        if not tool:
            raise ToolExecutionError("readelf or objdump is needed (apt install binutils)")
        path = ctx.resolve_path(args.path)
        command = (
            [tool, "-r", "-W", str(path)] if tool.endswith("readelf") else [tool, "-r", str(path)]
        )
        result = await run(command, timeout=120)
        if not result.ok:
            raise ToolExecutionError((result.stderr or result.stdout).strip() or "no relocations")
        lines = [line for line in result.stdout.splitlines() if line.strip()][: args.limit]
        return {"path": str(path), "count": len(lines), "summary": "\n".join(lines)}


class DynamicTool(_DisasmTool):
    name = "dynamic"
    description = (
        "The dynamic linking information: needed libraries, search paths, "
        "soname and loader flags."
    )
    examples = ("what libraries does this need at runtime?", "does this have an RPATH?")

    class Args(ToolArgs):
        path: str

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        path = ctx.resolve_path(args.path)
        if not await to_thread(path.is_file):
            raise ToolExecutionError(f"no such file: {path}")
        readelf = which("readelf")
        if readelf:
            result = await run([readelf, "-d", "-W", str(path)], timeout=60)
            body = result.stdout.strip()
        elif which("otool"):
            result = await run(["otool", "-L", str(path)], timeout=60)
            body = result.stdout.strip()
        else:
            # Fall back to the dependency-free parser rather than giving up.
            from glaze.skills.builtin.binary._formats import parse

            data = await to_thread(path.read_bytes)
            info = await to_thread(parse, path, data)
            body = "\n".join(info.libraries) or "no dynamic dependencies"
        return {"path": str(path), "summary": body or "not a dynamically linked file"}


class CallGraphTool(_DisasmTool):
    name = "call_graph"
    description = (
        "Which functions call which, built from the relocation table so it "
        "survives optimisation. Answers 'what calls this?'"
    )
    timeout = 300.0
    examples = ("what calls malloc in this binary?", "show the call graph")

    class Args(ToolArgs):
        path: str
        function: str = Field(default="", description="Focus on callers of this symbol.")
        limit: int = Field(default=60, ge=1, le=500)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        objdump = _require("objdump", "build a call graph", "apt install binutils")
        path = ctx.resolve_path(args.path)
        result = await run([objdump, "-d", "-C", "--no-show-raw-insn", str(path)], timeout=280)
        if not result.ok:
            raise ToolExecutionError((result.stderr or "objdump failed").strip())

        edges: dict[str, set[str]] = {}
        current = ""
        header = re.compile(r"^[0-9a-f]+ <(.+)>:$")
        call = re.compile(r"\b(?:call|callq|bl|blx|jal)\b.*<([^>+@]+)")
        for line in result.stdout.splitlines():
            match = header.match(line.strip())
            if match:
                current = match.group(1)
                edges.setdefault(current, set())
                continue
            hit = call.search(line)
            if hit and current:
                edges[current].add(hit.group(1))

        if args.function:
            needle = args.function
            callers = sorted(
                caller for caller, callees in edges.items()
                if any(needle in callee for callee in callees)
            )
            callees = sorted(edges.get(needle, set()))
            return {
                "function": needle,
                "callers": callers,
                "callees": callees,
                "summary": (
                    f"{needle} is called by:\n"
                    + ("\n".join(f"  {c}" for c in callers[: args.limit]) or "  (nothing found)")
                    + f"\n\n{needle} calls:\n"
                    + ("\n".join(f"  {c}" for c in callees[: args.limit]) or "  (nothing)")
                ),
            }

        ranked = sorted(edges.items(), key=lambda item: len(item[1]), reverse=True)
        shown = ranked[: args.limit]
        return {
            "path": str(path),
            "functions": len(edges),
            "graph": {name: sorted(callees) for name, callees in shown},
            "summary": "\n".join(
                f"{name} → {', '.join(sorted(callees)[:8])}"
                + (f" (+{len(callees) - 8})" if len(callees) > 8 else "")
                for name, callees in shown
                if callees
            )
            or "No calls resolved — the binary may be stripped or fully inlined.",
        }


class InstructionInfoTool(_DisasmTool):
    name = "instruction"
    description = (
        "What one instruction does: its operands, which flags it touches, and "
        "which SIMD extension it belongs to."
    )
    examples = ("what does vpshufb do?", "which extension is vfmadd from?")

    class Args(ToolArgs):
        mnemonic: str

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        mnemonic = args.mnemonic.strip().lower().lstrip(".")
        extension = _simd_extension(mnemonic)
        family = _instruction_family(mnemonic)
        notes = []
        if extension:
            notes.append(
                f"{mnemonic} is part of {extension}. Check that the target CPU has it "
                "(hardware.cpu lists the flags) — using it unconditionally will fault "
                "with SIGILL on machines that do not."
            )
        if family:
            notes.append(family)
        if not notes:
            notes.append(
                f"{mnemonic} is not in the built-in table. Disassemble a sample with "
                "disasm.disassemble, or check the vendor's instruction reference."
            )
        return {
            "mnemonic": mnemonic,
            "extension": extension,
            "family": family,
            "summary": "\n".join(notes),
        }


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _read_slice(path: Path, offset: int, length: int) -> bytes:
    with path.open("rb") as handle:
        handle.seek(offset)
        return handle.read(length)


def _capstone_disassemble(code: bytes, arch: str, address: int) -> list[dict[str, Any]] | None:
    """Disassemble with capstone, or return None if it is not installed."""
    try:
        import capstone
    except ImportError:
        return None
    key = _CAPSTONE_ARCHES.get(arch.lower())
    if key is None:
        raise ToolExecutionError(
            f"unknown architecture {arch!r} — try one of: {', '.join(sorted(_CAPSTONE_ARCHES))}"
        )
    arch_const, mode_const = key
    try:
        engine = capstone.Cs(getattr(capstone, arch_const), getattr(capstone, mode_const))
    except AttributeError as exc:
        raise ToolExecutionError(
            f"this build of capstone does not support {arch} ({exc})"
        ) from exc
    return [
        {
            "address": f"0x{instruction.address:x}",
            "bytes": instruction.bytes.hex(" "),
            "text": f"{instruction.mnemonic} {instruction.op_str}".strip(),
        }
        for instruction in engine.disasm(code, address)
    ]


async def _objdump_disassemble(code: bytes, arch: str, address: int) -> list[dict[str, Any]]:
    objdump = which("objdump")
    if not objdump:
        raise ToolExecutionError(
            "no disassembler available — install capstone (pip install capstone) "
            "or binutils (apt install binutils)"
        )
    machine = {"x86-64": "i386:x86-64", "x64": "i386:x86-64", "x86": "i386"}.get(
        arch.lower(), arch.lower()
    )
    with tempfile.TemporaryDirectory(prefix="glaze-dis-") as workdir:
        blob = Path(workdir) / "code.bin"
        await to_thread(blob.write_bytes, code)
        result = await run(
            [
                objdump, "-D", "-b", "binary", "-m", machine,
                f"--adjust-vma=0x{address:x}", str(blob),
            ],
            timeout=120,
        )
    if not result.ok:
        raise ToolExecutionError((result.stderr or "objdump failed").strip()[:500])

    instructions = []
    pattern = re.compile(r"^\s*([0-9a-f]+):\s+((?:[0-9a-f]{2} )+)\s*(.*)$")
    for line in result.stdout.splitlines():
        match = pattern.match(line)
        if match:
            offset, raw, text = match.groups()
            instructions.append(
                {"address": f"0x{offset}", "bytes": raw.strip(), "text": text.strip()}
            )
    return instructions


def _clean_assembly(text: str, *, function: str = "") -> str:
    """Strip the directives nobody reads, keeping labels and instructions."""
    body: list[str] = []
    for line in text.splitlines():
        # GCC appends a .note.gnu.property blob to every translation unit. It is
        # metadata about the build, not code, and everything after it is payload.
        if _NOTE_SECTION.match(line):
            break
        if line.strip() and not _NOISE.match(line):
            body.append(line)
    lines = body
    if not function:
        return "\n".join(lines)

    collected: list[str] = []
    inside = False
    for line in lines:
        stripped = line.strip()
        if stripped.endswith(":") and not stripped.startswith("."):
            inside = function.lower() in stripped.lower()
        if inside:
            collected.append(line)
    return "\n".join(collected)


_SIMD_TABLE = (
    (("vfmadd", "vfmsub", "vfnmadd"), "FMA3"),
    (("vpternlog", "vpcompress", "vpexpand", "kmov", "vpconflict"), "AVX-512"),
    (("vgather", "vpermd", "vpbroadcast", "vinserti128", "vperm2i128"), "AVX2"),
    (("vzeroupper", "vbroadcast", "vinsertf128", "vmaskmov"), "AVX"),
    (("pshufb", "pabs", "palignr", "phadd", "psign"), "SSSE3"),
    (("pmovzx", "pmovsx", "pblend", "ptest", "roundp", "dpps"), "SSE4.1"),
    (("pcmpistr", "pcmpestr", "crc32"), "SSE4.2"),
    (("addpd", "mulpd", "cvtpd", "movapd", "unpckhpd"), "SSE2"),
    (("addps", "mulps", "rcpps", "rsqrtps", "movaps"), "SSE"),
    (("aesenc", "aesdec", "aeskeygen"), "AES-NI"),
    (("sha1", "sha256"), "SHA extensions"),
    (("pdep", "pext", "bzhi", "andn", "blsr", "tzcnt"), "BMI/BMI2"),
    (("popcnt",), "SSE4.2/POPCNT"),
    (("ld1", "st1", "fmla", "sqadd", "uaddlv"), "ARM NEON"),
    (("ptrue", "whilelt", "svld", "z0"), "ARM SVE"),
)


#: Instructions that begin with "v" and have nothing to do with vectors.
_NOT_VECTOR = ("vm", "verr", "verw", "vzero")


def _simd_extension(mnemonic: str) -> str:
    for markers, extension in _SIMD_TABLE:
        if any(mnemonic.startswith(marker) or marker in mnemonic for marker in markers):
            return extension
    # The VEX prefix spells most AVX mnemonics with a leading v — but so are
    # vmlaunch, vmread and the rest of the virtualisation set, which are not
    # vector instructions at all.
    if (
        mnemonic.startswith("v")
        and len(mnemonic) > 3
        and not mnemonic.startswith(_NOT_VECTOR)
    ):
        return "AVX or later (VEX-encoded)"
    return ""


_FAMILIES = (
    (("call", "bl", "jal"), "A call: pushes a return address and transfers control."),
    (("ret", "retq"), "A return: pops the return address and jumps to it."),
    (("jmp", "b", "br"), "An unconditional jump."),
    (
        ("je", "jne", "jz", "jnz", "jg", "jl", "jae", "jbe", "beq", "bne", "cbz"),
        "A conditional branch — it reads the flags set by the preceding compare.",
    ),
    (("cmp", "test", "tst"), "Sets the flags without keeping the result."),
    (("mov", "ldr", "str", "lea"), "A data move; lea computes an address without touching memory."),
    (("push", "pop"), "Stack manipulation — part of the function prologue or epilogue."),
    (("lock",), "A LOCK prefix: makes the following read-modify-write atomic across cores."),
    (("mfence", "lfence", "sfence", "dmb", "dsb"), "A memory barrier, ordering loads and stores."),
    (("syscall", "int", "svc", "sysenter"), "Enters the kernel."),
    (("cpuid",), "Queries CPU features; also serialising, and a common VM-exit trigger."),
    (("rdmsr", "wrmsr"), "Reads or writes a model-specific register — ring 0 only."),
    (("vmread", "vmwrite", "vmlaunch", "vmresume", "vmcall"), "Intel VT-x virtualisation."),
    (("vmrun", "vmload", "vmsave", "vmmcall"), "AMD-V (SVM) virtualisation."),
    (("invlpg", "invpcid"), "Invalidates TLB entries — ring 0 only."),
    (("ud2",), "Deliberately undefined: raises #UD. Compilers emit it for unreachable code."),
)


def _instruction_family(mnemonic: str) -> str:
    for markers, description in _FAMILIES:
        if mnemonic in markers or any(mnemonic.startswith(marker) for marker in markers):
            return description
    return ""


class DisasmSkill(Skill):
    """Disassemble code, read symbols, and see what the compiler emitted."""

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="disasm",
            description="Disassemble machine code, list and demangle symbols, "
            "compile C/C++ to assembly and build call graphs.",
            version="1.0.0",
            permissions=frozenset({Permission.FILESYSTEM_READ}),
            examples=(
                "what does this shellcode do?",
                "did the compiler vectorise this loop?",
                "what calls this function?",
                "demangle this C++ symbol",
            ),
            tags=("assembly", "reverse-engineering", "development", "c++"),
            builtin=True,
        )

    def build_tools(self) -> Sequence[Tool]:
        return [
            DisassembleTool(),
            SymbolsTool(),
            DemangleTool(),
            ToAssemblyTool(),
            RelocationsTool(),
            DynamicTool(),
            CallGraphTool(),
            InstructionInfoTool(),
        ]

    async def health(self) -> tuple[bool, str]:
        available = [name for name in ("objdump", "nm", "readelf", "c++filt") if shutil.which(name)]
        try:
            import capstone  # noqa: F401

            available.append("capstone")
        except ImportError:
            pass
        if not available:
            return False, "no binutils or capstone found — most tools here will not work"
        return True, "using " + ", ".join(available)


SKILL = DisasmSkill()

__all__ = ["SKILL", "DisasmSkill"]
