"""Executable format parsers: ELF, PE and Mach-O, in pure Python.

No pefile, no pyelftools, no LIEF. Those are excellent libraries and none of
them is installed on the machine where somebody asks "what is this file?" — and
that question deserves an answer without a pip install first.

The parsers are deliberately partial. They read what identifies a binary and
what a person actually asks about it: architecture, entry point, sections,
what it imports, what it exports, and which hardening flags are set. They do
not attempt relocations, debug info or exception tables; when those are needed
the disasm skill shells out to the real toolchain.

Everything is bounds-checked against the file length. A malformed header is a
normal thing to encounter — that is what a corrupt download looks like — so
every read that could run off the end raises :class:`BinaryFormatError` with a
description rather than an IndexError.
"""

from __future__ import annotations

import math
import struct
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from glaze.core.errors import GlazeError


class BinaryFormatError(GlazeError):
    code = "binary_format_error"


# --------------------------------------------------------------------------- #
# Shared model
# --------------------------------------------------------------------------- #
@dataclass(slots=True)
class Section:
    name: str
    virtual_address: int = 0
    virtual_size: int = 0
    file_offset: int = 0
    file_size: int = 0
    permissions: str = ""
    entropy: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "virtual_address": hex(self.virtual_address),
            "virtual_size": self.virtual_size,
            "file_offset": self.file_offset,
            "file_size": self.file_size,
            "permissions": self.permissions,
            "entropy": round(self.entropy, 2),
        }

    def render(self) -> str:
        packed = " packed?" if self.entropy > 7.2 and self.file_size > 4096 else ""
        return (
            f"{self.name:<20} {hex(self.virtual_address):>12} "
            f"{self.file_size:>10,}  {self.permissions:<4} H={self.entropy:.2f}{packed}"
        )


@dataclass(slots=True)
class BinaryInfo:
    """What a binary is, in the terms someone would ask about it."""

    path: str
    format: str = "unknown"
    architecture: str = "unknown"
    bits: int = 0
    endian: str = "little"
    kind: str = ""
    entry_point: int = 0
    size: int = 0
    stripped: bool = True
    sections: list[Section] = field(default_factory=list)
    imports: dict[str, list[str]] = field(default_factory=dict)
    exports: list[str] = field(default_factory=list)
    libraries: list[str] = field(default_factory=list)
    hardening: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def import_count(self) -> int:
        return sum(len(symbols) for symbols in self.imports.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "format": self.format,
            "architecture": self.architecture,
            "bits": self.bits,
            "endian": self.endian,
            "kind": self.kind,
            "entry_point": hex(self.entry_point),
            "size": self.size,
            "stripped": self.stripped,
            "sections": [section.to_dict() for section in self.sections],
            "libraries": self.libraries,
            "imports": self.imports,
            "exports": self.exports[:500],
            "export_count": len(self.exports),
            "import_count": self.import_count,
            "hardening": self.hardening,
            "notes": self.notes,
        }

    def render(self, *, sections: bool = True) -> str:
        lines = [
            f"{Path(self.path).name}: {self.format} {self.bits}-bit {self.architecture}"
            f" ({self.kind}), entry {hex(self.entry_point)}",
            f"{self.size:,} bytes, {'stripped' if self.stripped else 'has symbols'}",
        ]
        if self.libraries:
            lines.append("Links against: " + ", ".join(self.libraries[:12]))
        if self.hardening:
            lines.append(
                "Hardening: "
                + ", ".join(
                    f"{key}={_flag(value)}" for key, value in sorted(self.hardening.items())
                )
            )
        if sections and self.sections:
            lines.append("")
            lines.append(f"{'section':<20} {'vaddr':>12} {'size':>10}  perm entropy")
            lines += [section.render() for section in self.sections]
        if self.notes:
            lines.append("")
            lines += [f"note: {note}" for note in self.notes]
        return "\n".join(lines)


def _flag(value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "NO"
    return str(value)


def entropy(data: bytes) -> float:
    """Shannon entropy in bits per byte. Above ~7.2 means compressed or encrypted."""
    if not data:
        return 0.0
    counts = Counter(data)
    length = len(data)
    return -sum((n / length) * math.log2(n / length) for n in counts.values())


# --------------------------------------------------------------------------- #
# Dispatch
# --------------------------------------------------------------------------- #
def detect_format(data: bytes) -> str:
    if data[:4] == b"\x7fELF":
        return "ELF"
    if data[:2] == b"MZ":
        return "PE"
    if data[:4] in (b"\xfe\xed\xfa\xce", b"\xfe\xed\xfa\xcf", b"\xce\xfa\xed\xfe", b"\xcf\xfa\xed\xfe"):
        return "Mach-O"
    if data[:4] in (b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca"):
        # Shared with Java class files, which start with the same magic.
        return "Mach-O universal" if len(data) > 8 and data[4:8] != b"\x00\x00\x00\x34" else "Java class"
    if data[:2] == b"#!":
        return "script"
    if data[:4] == b"PK\x03\x04":
        return "zip archive"
    if data[:4] == b"\x00asm":
        return "WebAssembly"
    return "unknown"


def parse(path: Path, data: bytes) -> BinaryInfo:
    """Identify and parse an executable, as far as its format is understood."""
    fmt = detect_format(data)
    info = BinaryInfo(path=str(path), format=fmt, size=len(data))
    if fmt == "ELF":
        return _parse_elf(info, data)
    if fmt == "PE":
        return _parse_pe(info, data)
    if fmt.startswith("Mach-O"):
        return _parse_macho(info, data)
    info.notes.append(f"{fmt} is recognised but not parsed in detail")
    return info


def _need(data: bytes, offset: int, length: int, what: str) -> bytes:
    if offset < 0 or offset + length > len(data):
        raise BinaryFormatError(
            f"truncated {what}: needs {length} bytes at offset {offset}, "
            f"file is {len(data)} bytes"
        )
    return data[offset : offset + length]


def _cstring(data: bytes, offset: int, *, limit: int = 512) -> str:
    if offset >= len(data):
        return ""
    end = data.find(b"\x00", offset, min(offset + limit, len(data)))
    raw = data[offset : end if end != -1 else min(offset + limit, len(data))]
    return raw.decode("utf-8", "replace")


# --------------------------------------------------------------------------- #
# ELF
# --------------------------------------------------------------------------- #
_ELF_MACHINES = {
    0x02: "SPARC", 0x03: "x86", 0x08: "MIPS", 0x14: "PowerPC", 0x15: "PowerPC64",
    0x16: "S390", 0x28: "ARM", 0x2A: "SuperH", 0x32: "IA-64", 0x3E: "x86-64",
    0xB7: "AArch64", 0xF3: "RISC-V", 0x101: "WDC 65C816",
}
_ELF_TYPES = {1: "relocatable object", 2: "executable", 3: "shared object", 4: "core dump"}
_PT_LOAD, _PT_DYNAMIC, _PT_INTERP = 1, 2, 3
_PT_GNU_STACK, _PT_GNU_RELRO = 0x6474E551, 0x6474E552
_SHT_SYMTAB, _SHT_DYNSYM = 2, 11
_DT_NEEDED, _DT_RPATH, _DT_RUNPATH, _DT_FLAGS, _DT_BIND_NOW = 1, 15, 29, 30, 24


def _parse_elf(info: BinaryInfo, data: bytes) -> BinaryInfo:
    ident = _need(data, 0, 16, "ELF identification")
    info.bits = 64 if ident[4] == 2 else 32
    info.endian = "big" if ident[5] == 2 else "little"
    prefix = ">" if info.endian == "big" else "<"
    wide = info.bits == 64

    header_fmt = prefix + ("HHIQQQIHHHHHH" if wide else "HHIIIIIHHHHHH")
    header_size = struct.calcsize(header_fmt)
    fields = struct.unpack(header_fmt, _need(data, 16, header_size, "ELF header"))
    (
        e_type, e_machine, _version, e_entry, e_phoff, e_shoff, _flags,
        _ehsize, e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx,
    ) = fields

    info.architecture = _ELF_MACHINES.get(e_machine, f"machine 0x{e_machine:x}")
    info.kind = _ELF_TYPES.get(e_type, f"type {e_type}")
    info.entry_point = e_entry

    # -- sections --------------------------------------------------------- #
    section_headers: list[tuple[int, int, int, int, int, int, int]] = []
    names_offset = 0
    if e_shoff and e_shnum and e_shstrndx < e_shnum:
        sh_fmt = prefix + ("IIQQQQIIQQ" if wide else "IIIIIIIIII")
        for index in range(e_shnum):
            raw = _need(data, e_shoff + index * e_shentsize, e_shentsize, "ELF section header")
            (
                sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size,
                sh_link, _sh_info, _align, sh_entsize,
            ) = struct.unpack(sh_fmt, raw[: struct.calcsize(sh_fmt)])
            section_headers.append(
                (sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size, sh_link, sh_entsize)
            )
        strtab = section_headers[e_shstrndx]
        names_offset = strtab[4]

    for entry in section_headers:
        sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size, _link, _entsize = entry
        name = _cstring(data, names_offset + sh_name) if names_offset else ""
        permissions = "".join(
            (
                "r",
                "w" if sh_flags & 0x1 else "-",
                "x" if sh_flags & 0x4 else "-",
            )
        )
        body = b"" if sh_type == 8 else data[sh_offset : sh_offset + min(sh_size, 1 << 22)]
        info.sections.append(
            Section(
                name=name or ("(null)" if len(info.sections) == 0 else f"section{len(info.sections)}"),
                virtual_address=sh_addr,
                virtual_size=sh_size,
                file_offset=sh_offset,
                file_size=sh_size,
                permissions=permissions,
                entropy=entropy(body),
            )
        )
        if sh_type == _SHT_SYMTAB:
            info.stripped = False

    # -- program headers, for hardening ------------------------------------ #
    has_interp = False
    nx = True
    relro = "none"
    if e_phoff and e_phnum:
        ph_fmt = prefix + ("IIQQQQQQ" if wide else "IIIIIIII")
        for index in range(e_phnum):
            raw = _need(data, e_phoff + index * e_phentsize, e_phentsize, "ELF program header")
            values = struct.unpack(ph_fmt, raw[: struct.calcsize(ph_fmt)])
            p_type = values[0]
            p_flags = values[1] if wide else values[6]
            if p_type == _PT_INTERP:
                has_interp = True
            elif p_type == _PT_GNU_STACK:
                nx = not bool(p_flags & 0x1)
            elif p_type == _PT_GNU_RELRO:
                relro = "partial"

    # -- dynamic symbols and needed libraries ------------------------------ #
    canary = fortify = False
    bind_now = False
    for entry in section_headers:
        sh_name, sh_type, _flags, _addr, sh_offset, sh_size, sh_link, sh_entsize = entry
        name = _cstring(data, names_offset + sh_name) if names_offset else ""

        if name == ".dynamic":
            info.libraries, rpath, bind_now = _elf_dynamic(data, sh_offset, sh_size, prefix, wide)
            if rpath:
                info.hardening["rpath"] = rpath
        elif sh_type == _SHT_DYNSYM and sh_entsize:
            strtab_offset = (
                section_headers[sh_link][4] if sh_link < len(section_headers) else 0
            )
            imported, exported = _elf_symbols(
                data, sh_offset, sh_size, sh_entsize, strtab_offset, prefix, wide
            )
            # ELF records undefined symbols without saying which DT_NEEDED
            # library resolves them, so they are grouped rather than
            # attributed. The libraries themselves are listed separately.
            info.imports.setdefault("(dynamic)", []).extend(imported)
            info.exports.extend(exported)
            canary = any("__stack_chk" in symbol for symbol in imported + exported)
            fortify = any(symbol.endswith("_chk") and "stack" not in symbol for symbol in imported)

    if relro == "partial" and bind_now:
        relro = "full"
    info.hardening.update(
        {
            "nx": nx,
            "pie": info.kind == "shared object" and has_interp,
            "relro": relro,
            "stack_canary": canary,
            "fortify_source": fortify,
        }
    )
    if info.hardening.get("rpath"):
        info.notes.append(
            "RPATH/RUNPATH is set — the loader will search that directory first, "
            "which is a library-hijacking risk if it is user-writable"
        )
    if not nx:
        info.notes.append("the stack is executable (no PT_GNU_STACK NX bit)")
    return info


def _elf_dynamic(
    data: bytes, offset: int, size: int, prefix: str, wide: bool
) -> tuple[list[str], str, bool]:
    """Read DT_NEEDED, DT_RPATH/RUNPATH and DT_BIND_NOW out of .dynamic."""
    entry_fmt = prefix + ("qQ" if wide else "iI")
    entry_size = struct.calcsize(entry_fmt)
    # The string table .dynamic refers to is at DT_STRTAB, but resolving a vaddr
    # to a file offset needs the program headers. .dynstr almost always follows
    # .dynamic in practice; when the lookup fails the name is simply skipped.
    needed_offsets: list[int] = []
    rpath_offset = -1
    bind_now = False
    strtab_vaddr = 0
    for position in range(offset, min(offset + size, len(data)) - entry_size + 1, entry_size):
        tag, value = struct.unpack(entry_fmt, data[position : position + entry_size])
        if tag == 0:
            break
        if tag == _DT_NEEDED:
            needed_offsets.append(value)
        elif tag in (_DT_RPATH, _DT_RUNPATH):
            rpath_offset = value
        elif tag == _DT_BIND_NOW or (tag == _DT_FLAGS and value & 0x8):  # DF_BIND_NOW
            bind_now = True
        elif tag == 5:  # DT_STRTAB
            strtab_vaddr = value

    libraries: list[str] = []
    rpath = ""
    if strtab_vaddr:
        # Section headers gave us file offsets; find the .dynstr blob by scanning
        # for the first NUL-terminated run at the recorded index.
        for candidate in needed_offsets:
            name = _cstring(data, _vaddr_to_offset(data, strtab_vaddr, prefix, wide) + candidate)
            if name:
                libraries.append(name)
        if rpath_offset >= 0:
            rpath = _cstring(
                data, _vaddr_to_offset(data, strtab_vaddr, prefix, wide) + rpath_offset
            )
    return libraries, rpath, bind_now


def _vaddr_to_offset(data: bytes, vaddr: int, prefix: str, wide: bool) -> int:
    """Translate a virtual address to a file offset using the PT_LOAD segments."""
    header_fmt = prefix + ("HHIQQQIHHHHHH" if wide else "HHIIIIIHHHHHH")
    try:
        fields = struct.unpack(header_fmt, data[16 : 16 + struct.calcsize(header_fmt)])
    except struct.error:
        return 0
    e_phoff, e_phentsize, e_phnum = fields[4], fields[8], fields[9]
    ph_fmt = prefix + ("IIQQQQQQ" if wide else "IIIIIIII")
    for index in range(e_phnum):
        start = e_phoff + index * e_phentsize
        if start + struct.calcsize(ph_fmt) > len(data):
            break
        values = struct.unpack(ph_fmt, data[start : start + struct.calcsize(ph_fmt)])
        p_type = values[0]
        p_offset, p_vaddr, p_filesz = (
            (values[2], values[3], values[5]) if wide else (values[1], values[2], values[4])
        )
        if p_type == _PT_LOAD and p_vaddr <= vaddr < p_vaddr + p_filesz:
            return p_offset + (vaddr - p_vaddr)
    return 0


def _elf_symbols(
    data: bytes,
    offset: int,
    size: int,
    entry_size: int,
    strtab_offset: int,
    prefix: str,
    wide: bool,
) -> tuple[list[str], list[str]]:
    """Split a symbol table into what it needs and what it provides."""
    fmt = prefix + ("IBBHQQ" if wide else "IIIIBBH")
    imported: list[str] = []
    exported: list[str] = []
    count = size // entry_size if entry_size else 0
    for index in range(min(count, 20000)):
        start = offset + index * entry_size
        if start + struct.calcsize(fmt) > len(data):
            break
        values = struct.unpack(fmt, data[start : start + struct.calcsize(fmt)])
        if wide:
            st_name, st_info, _other, st_shndx = values[0], values[1], values[2], values[3]
        else:
            st_name, _value, _size, st_info, _other, st_shndx = (
                values[0], values[1], values[2], values[4], values[5], values[6]
            )
        name = _cstring(data, strtab_offset + st_name) if strtab_offset else ""
        if not name:
            continue
        binding = st_info >> 4
        if st_shndx == 0:
            imported.append(name)
        elif binding in (1, 2):  # GLOBAL, WEAK
            exported.append(name)
    return imported, exported


# --------------------------------------------------------------------------- #
# PE
# --------------------------------------------------------------------------- #
_PE_MACHINES = {
    0x014C: "x86", 0x0200: "IA-64", 0x8664: "x86-64", 0x01C0: "ARM",
    0xAA64: "ARM64", 0x01C4: "ARMv7", 0x5032: "RISC-V 32", 0x5064: "RISC-V 64",
}
_PE_SUBSYSTEMS = {
    1: "native (driver)", 2: "Windows GUI", 3: "Windows console",
    5: "OS/2 console", 7: "POSIX console", 9: "Windows CE", 10: "EFI application",
    11: "EFI boot driver", 12: "EFI runtime driver", 13: "EFI ROM", 14: "Xbox",
}
_DLL_CHARACTERISTICS = {
    0x0020: "high_entropy_va", 0x0040: "aslr", 0x0080: "force_integrity",
    0x0100: "nx", 0x0200: "no_isolation", 0x0400: "no_seh", 0x0800: "no_bind",
    0x1000: "appcontainer", 0x2000: "wdm_driver", 0x4000: "control_flow_guard",
    0x8000: "terminal_server_aware",
}


def _parse_pe(info: BinaryInfo, data: bytes) -> BinaryInfo:
    e_lfanew = struct.unpack("<I", _need(data, 0x3C, 4, "PE offset"))[0]
    if _need(data, e_lfanew, 4, "PE signature") != b"PE\x00\x00":
        raise BinaryFormatError("MZ header present but no PE signature — this is a DOS executable")

    coff = e_lfanew + 4
    machine, section_count, _timestamp, symtab, symcount, opt_size, characteristics = struct.unpack(
        "<HHIIIHH", _need(data, coff, 20, "COFF header")
    )
    info.architecture = _PE_MACHINES.get(machine, f"machine 0x{machine:x}")
    info.stripped = symtab == 0 or symcount == 0
    info.kind = "DLL" if characteristics & 0x2000 else "executable"

    optional = coff + 20
    magic = struct.unpack("<H", _need(data, optional, 2, "optional header"))[0]
    plus = magic == 0x20B
    info.bits = 64 if plus else 32
    info.entry_point = struct.unpack("<I", _need(data, optional + 16, 4, "entry point"))[0]

    # Subsystem sits at the same offset in PE32 and PE32+: the fields that
    # widen (ImageBase and the stack/heap reserves) all come after it.
    subsystem_offset = optional + 68
    subsystem, dll_characteristics = struct.unpack(
        "<HH", _need(data, subsystem_offset, 4, "subsystem")
    )
    info.notes.append(f"subsystem: {_PE_SUBSYSTEMS.get(subsystem, subsystem)}")
    info.hardening = {
        name: bool(dll_characteristics & bit) for bit, name in _DLL_CHARACTERISTICS.items()
    }

    directories_offset = optional + (112 if plus else 96)
    directory_count = struct.unpack(
        "<I", _need(data, directories_offset - 4, 4, "directory count")
    )[0]
    directories = []
    for index in range(min(directory_count, 16)):
        rva, size = struct.unpack(
            "<II", _need(data, directories_offset + index * 8, 8, "data directory")
        )
        directories.append((rva, size))

    # -- sections ---------------------------------------------------------- #
    sections_offset = optional + opt_size
    for index in range(section_count):
        raw = _need(data, sections_offset + index * 40, 40, "section header")
        name = raw[:8].rstrip(b"\x00").decode("utf-8", "replace")
        virtual_size, virtual_address, raw_size, raw_offset = struct.unpack("<IIII", raw[8:24])
        flags = struct.unpack("<I", raw[36:40])[0]
        permissions = "".join(
            (
                "r" if flags & 0x40000000 else "-",
                "w" if flags & 0x80000000 else "-",
                "x" if flags & 0x20000000 else "-",
            )
        )
        body = data[raw_offset : raw_offset + min(raw_size, 1 << 22)]
        info.sections.append(
            Section(
                name=name,
                virtual_address=virtual_address,
                virtual_size=virtual_size,
                file_offset=raw_offset,
                file_size=raw_size,
                permissions=permissions,
                entropy=entropy(body),
            )
        )

    # -- imports and exports ------------------------------------------------ #
    if len(directories) > 1 and directories[1][0]:
        info.imports = _pe_imports(data, info.sections, directories[1][0], plus)
        info.libraries = sorted(info.imports)
    if directories and directories[0][0]:
        info.exports = _pe_exports(data, info.sections, directories[0][0])

    if not info.hardening.get("aslr"):
        info.notes.append("ASLR is off (no DYNAMIC_BASE) — the image loads at a fixed address")
    if not info.hardening.get("nx"):
        info.notes.append("DEP/NX is off (no NX_COMPAT)")
    return info


def _rva_to_offset(sections: list[Section], rva: int) -> int:
    for section in sections:
        if section.virtual_address <= rva < section.virtual_address + max(
            section.virtual_size, section.file_size
        ):
            return section.file_offset + (rva - section.virtual_address)
    return 0


def _pe_imports(
    data: bytes, sections: list[Section], rva: int, plus: bool
) -> dict[str, list[str]]:
    imports: dict[str, list[str]] = {}
    table = _rva_to_offset(sections, rva)
    if not table:
        return imports
    thunk_size = 8 if plus else 4
    ordinal_flag = 1 << (63 if plus else 31)

    for index in range(200):  # a real binary imports from well under 200 DLLs
        entry = table + index * 20
        if entry + 20 > len(data):
            break
        original_thunk, _timestamp, _chain, name_rva, first_thunk = struct.unpack(
            "<IIIII", data[entry : entry + 20]
        )
        if not (original_thunk or name_rva or first_thunk):
            break
        library = _cstring(data, _rva_to_offset(sections, name_rva)) or f"unknown{index}"
        symbols: list[str] = []
        thunk_offset = _rva_to_offset(sections, original_thunk or first_thunk)
        if thunk_offset:
            for slot in range(4000):
                position = thunk_offset + slot * thunk_size
                if position + thunk_size > len(data):
                    break
                value = int.from_bytes(data[position : position + thunk_size], "little")
                if value == 0:
                    break
                if value & ordinal_flag:
                    symbols.append(f"#{value & 0xFFFF}")
                else:
                    # IMAGE_IMPORT_BY_NAME: 2-byte hint, then the name.
                    symbols.append(_cstring(data, _rva_to_offset(sections, value) + 2))
        imports[library] = [symbol for symbol in symbols if symbol]
    return imports


def _pe_exports(data: bytes, sections: list[Section], rva: int) -> list[str]:
    table = _rva_to_offset(sections, rva)
    if not table or table + 40 > len(data):
        return []
    name_count, names_rva = struct.unpack("<II", data[table + 24 : table + 32])
    names_offset = _rva_to_offset(sections, names_rva)
    if not names_offset:
        return []
    exports: list[str] = []
    for index in range(min(name_count, 20000)):
        position = names_offset + index * 4
        if position + 4 > len(data):
            break
        name_rva = struct.unpack("<I", data[position : position + 4])[0]
        name = _cstring(data, _rva_to_offset(sections, name_rva))
        if name:
            exports.append(name)
    return exports


# --------------------------------------------------------------------------- #
# Mach-O
# --------------------------------------------------------------------------- #
_MACHO_CPUS = {
    7: "x86", 0x01000007: "x86-64", 12: "ARM", 0x0100000C: "ARM64",
    18: "PowerPC", 0x01000012: "PowerPC64",
}
_MACHO_TYPES = {1: "object", 2: "executable", 6: "shared library", 8: "bundle", 0xA: "dSYM"}
_LC_SEGMENT, _LC_SEGMENT_64, _LC_LOAD_DYLIB, _LC_SYMTAB = 0x1, 0x19, 0xC, 0x2


def _parse_macho(info: BinaryInfo, data: bytes) -> BinaryInfo:
    magic = data[:4]
    if magic in (b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca"):
        count = struct.unpack(">I", _need(data, 4, 4, "fat header"))[0]
        info.kind = f"universal binary with {count} architecture(s)"
        info.notes.append("this is a fat binary; each slice would need parsing separately")
        return info

    wide = magic in (b"\xfe\xed\xfa\xcf", b"\xcf\xfa\xed\xfe")
    prefix = "<" if magic in (b"\xce\xfa\xed\xfe", b"\xcf\xfa\xed\xfe") else ">"
    info.bits = 64 if wide else 32
    info.endian = "little" if prefix == "<" else "big"

    cputype, _subtype, filetype, ncmds, _sizeofcmds, flags = struct.unpack(
        prefix + "iiIIII", _need(data, 4, 24, "Mach-O header")
    )
    info.architecture = _MACHO_CPUS.get(cputype & 0xFFFFFFFF, f"cpu {cputype}")
    info.kind = _MACHO_TYPES.get(filetype, f"type {filetype}")
    info.hardening = {
        "pie": bool(flags & 0x200000),  # MH_PIE
        "no_heap_execution": bool(flags & 0x1000000),
    }

    offset = 32 if wide else 28
    for _ in range(min(ncmds, 4000)):
        if offset + 8 > len(data):
            break
        command, size = struct.unpack(prefix + "II", data[offset : offset + 8])
        if size < 8:
            break
        if command in (_LC_SEGMENT, _LC_SEGMENT_64):
            name = data[offset + 8 : offset + 24].rstrip(b"\x00").decode("utf-8", "replace")
            addr_fmt = prefix + ("QQQQ" if command == _LC_SEGMENT_64 else "IIII")
            width = struct.calcsize(addr_fmt)
            if offset + 24 + width <= len(data):
                vmaddr, vmsize, fileoff, filesize = struct.unpack(
                    addr_fmt, data[offset + 24 : offset + 24 + width]
                )
                info.sections.append(
                    Section(
                        name=name,
                        virtual_address=vmaddr,
                        virtual_size=vmsize,
                        file_offset=fileoff,
                        file_size=filesize,
                        entropy=entropy(data[fileoff : fileoff + min(filesize, 1 << 22)]),
                    )
                )
        elif command == _LC_LOAD_DYLIB and offset + 24 <= len(data):
            name_offset = struct.unpack(prefix + "I", data[offset + 8 : offset + 12])[0]
            info.libraries.append(_cstring(data, offset + name_offset))
        elif command == _LC_SYMTAB:
            info.stripped = False
        offset += size
    return info


__all__ = [
    "BinaryFormatError",
    "BinaryInfo",
    "Section",
    "detect_format",
    "entropy",
    "parse",
]
