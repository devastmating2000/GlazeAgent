"""The low-level developer skills: binary, disasm, build and quality.

The binary parsers are tested against synthesised headers rather than checked-in
executables, so the assertions say exactly which field is being read and the
suite carries no binaries. Tools that need a real toolchain skip when it is
absent, and assert the *error message* when the tool is missing — a clear "nm is
not installed" is part of the contract.
"""

from __future__ import annotations

import struct

import pytest

from glaze.core.errors import ToolExecutionError
from glaze.core.optional import which
from glaze.skills.builtin.binary import SKILL as BINARY_SKILL
from glaze.skills.builtin.binary._formats import (
    BinaryFormatError,
    detect_format,
    entropy,
    parse,
)
from glaze.skills.builtin.build import SKILL as BUILD_SKILL
from glaze.skills.builtin.disasm import SKILL as DISASM_SKILL
from glaze.skills.builtin.disasm import _instruction_family, _simd_extension
from glaze.skills.builtin.quality import SKILL as QUALITY_SKILL
from glaze.skills.builtin.quality import _brace_functions, _looks_like_code, _python_functions
from glaze.skills.context import SkillContext
from glaze.tools.base import ToolContext

HAS_COMPILER = bool(which("gcc") or which("clang"))
HAS_BINUTILS = bool(which("nm") and which("objdump"))


async def tools(skill, **settings):
    await skill.setup(SkillContext(settings=settings))
    return {tool.name: tool for tool in skill.build_tools()}


def make_elf(*, bits: int = 64, machine: int = 0x3E, kind: int = 2, entry: int = 0x401000) -> bytes:
    """A minimal but structurally valid ELF header."""
    ident = b"\x7fELF" + bytes([2 if bits == 64 else 1, 1, 1, 0]) + b"\x00" * 8
    if bits == 64:
        header = struct.pack(
            "<HHIQQQIHHHHHH", kind, machine, 1, entry, 64, 0, 0, 64, 56, 0, 64, 0, 0
        )
    else:
        header = struct.pack(
            "<HHIIIIIHHHHHH", kind, machine, 1, entry, 52, 0, 0, 52, 32, 0, 40, 0, 0
        )
    return ident + header + b"\x00" * 256


def make_pe(*, machine: int = 0x8664, dll_characteristics: int = 0x0140) -> bytes:
    """A minimal PE32+ with one section, enough to exercise the parser."""
    body = bytearray(b"MZ" + b"\x00" * 0x3E)
    pe_offset = 0x80
    body += b"\x00" * (pe_offset - len(body))
    struct.pack_into("<I", body, 0x3C, pe_offset)

    optional_size = 240
    body += b"PE\x00\x00"
    body += struct.pack("<HHIIIHH", machine, 1, 0, 0, 0, optional_size, 0x0022)

    optional = bytearray(optional_size)
    struct.pack_into("<H", optional, 0, 0x20B)          # PE32+
    struct.pack_into("<I", optional, 16, 0x1000)        # entry point
    struct.pack_into("<HH", optional, 68, 3, dll_characteristics)  # subsystem, flags
    struct.pack_into("<I", optional, 108, 16)           # NumberOfRvaAndSizes
    body += optional

    section = bytearray(40)
    section[:5] = b".text"
    struct.pack_into("<IIII", section, 8, 0x1000, 0x1000, 0x200, 0x400)
    struct.pack_into("<I", section, 36, 0x60000020)     # code, read, execute
    body += section
    body += b"\x00" * (0x600 - len(body))
    return bytes(body)


# --------------------------------------------------------------------------- #
# Format parsing
# --------------------------------------------------------------------------- #
class TestFormatDetection:
    @pytest.mark.parametrize(
        ("magic", "expected"),
        [
            (b"\x7fELF\x02\x01\x01", "ELF"),
            (b"MZ\x90\x00", "PE"),
            (b"\xcf\xfa\xed\xfe", "Mach-O"),
            (b"#!/bin/sh\n", "script"),
            (b"PK\x03\x04", "zip archive"),
            (b"\x00asm\x01", "WebAssembly"),
            (b"random bytes here", "unknown"),
        ],
    )
    def test_magic_bytes(self, magic, expected):
        assert detect_format(magic) == expected


class TestElf:
    def test_reads_the_header(self, tmp_path):
        info = parse(tmp_path / "a.out", make_elf())
        assert info.format == "ELF"
        assert info.bits == 64
        assert info.architecture == "x86-64"
        assert info.kind == "executable"
        assert info.entry_point == 0x401000

    def test_thirty_two_bit(self, tmp_path):
        info = parse(tmp_path / "a.out", make_elf(bits=32, machine=0x03))
        assert info.bits == 32
        assert info.architecture == "x86"

    def test_aarch64_shared_object(self, tmp_path):
        info = parse(tmp_path / "lib.so", make_elf(machine=0xB7, kind=3))
        assert info.architecture == "AArch64"
        assert info.kind == "shared object"

    def test_unknown_machine_is_reported_as_a_number(self, tmp_path):
        info = parse(tmp_path / "x", make_elf(machine=0x9999))
        assert "0x9999" in info.architecture

    def test_a_truncated_header_is_an_error_not_a_crash(self, tmp_path):
        with pytest.raises(BinaryFormatError, match="truncated"):
            parse(tmp_path / "x", b"\x7fELF\x02\x01\x01\x00")

    @pytest.mark.skipif(not which("ls"), reason="needs a real ELF binary")
    def test_a_real_binary_parses(self):
        from pathlib import Path

        path = Path(which("ls"))
        info = parse(path, path.read_bytes())
        assert info.format == "ELF"
        assert info.sections, "a real binary has sections"
        assert info.hardening["nx"] in (True, False)


class TestPe:
    def test_reads_the_header(self, tmp_path):
        info = parse(tmp_path / "a.exe", make_pe())
        assert info.format == "PE"
        assert info.bits == 64
        assert info.architecture == "x86-64"
        assert info.entry_point == 0x1000

    def test_sections_carry_permissions(self, tmp_path):
        info = parse(tmp_path / "a.exe", make_pe())
        assert info.sections[0].name == ".text"
        assert info.sections[0].permissions == "r-x"

    def test_hardening_flags_are_decoded(self, tmp_path):
        info = parse(tmp_path / "a.exe", make_pe(dll_characteristics=0x0140))
        assert info.hardening["aslr"] is True
        assert info.hardening["nx"] is True
        assert info.hardening["control_flow_guard"] is False

    def test_missing_mitigations_are_called_out(self, tmp_path):
        info = parse(tmp_path / "a.exe", make_pe(dll_characteristics=0))
        assert any("ASLR is off" in note for note in info.notes)
        assert any("DEP/NX is off" in note for note in info.notes)

    def test_a_dos_stub_without_pe_is_explained(self, tmp_path):
        body = bytearray(b"MZ" + b"\x00" * 0x100)
        struct.pack_into("<I", body, 0x3C, 0x80)
        with pytest.raises(BinaryFormatError, match="DOS executable"):
            parse(tmp_path / "old.exe", bytes(body))


class TestEntropy:
    def test_uniform_data_is_zero(self):
        assert entropy(b"\x00" * 1000) == 0.0

    def test_empty_is_zero(self):
        assert entropy(b"") == 0.0

    def test_all_byte_values_is_eight_bits(self):
        assert entropy(bytes(range(256))) == pytest.approx(8.0)

    def test_text_sits_in_the_middle(self):
        value = entropy(b"the quick brown fox jumps over the lazy dog" * 20)
        assert 3.0 < value < 5.0


# --------------------------------------------------------------------------- #
# binary skill
# --------------------------------------------------------------------------- #
class TestBinarySkill:
    async def test_identify_a_synthetic_elf(self, tmp_path):
        (tmp_path / "prog").write_bytes(make_elf())
        registry = await tools(BINARY_SKILL)
        tool = registry["identify"]
        result = await tool.execute(tool.Args(path="prog"), ToolContext(workspace=tmp_path))
        assert result["format"] == "ELF"
        assert result["architecture"] == "x86-64"
        # "What is this?" should not dump a section table.
        assert "section" not in result["summary"].lower()

    async def test_strings_finds_ascii_and_utf16(self, tmp_path):
        payload = b"\x00\x01" + b"https://example.com/beacon\x00" + "secret".encode("utf-16-le")
        (tmp_path / "blob.bin").write_bytes(payload)
        registry = await tools(BINARY_SKILL)
        tool = registry["strings"]
        result = await tool.execute(
            tool.Args(path="blob.bin", min_length=6), ToolContext(workspace=tmp_path)
        )
        assert "https://example.com/beacon" in result["strings"]
        assert "secret" in result["strings"]

    async def test_strings_can_filter_to_urls(self, tmp_path):
        (tmp_path / "b.bin").write_bytes(b"https://evil.example\x00just some text here\x00")
        registry = await tools(BINARY_SKILL)
        tool = registry["strings"]
        result = await tool.execute(
            tool.Args(path="b.bin", kind="urls"), ToolContext(workspace=tmp_path)
        )
        assert result["strings"] == ["https://evil.example"]

    async def test_hexdump_shows_offsets_and_ascii(self, tmp_path):
        (tmp_path / "d.bin").write_bytes(b"ABCD" + bytes(range(16)))
        registry = await tools(BINARY_SKILL)
        tool = registry["hexdump"]
        result = await tool.execute(
            tool.Args(path="d.bin", length=8), ToolContext(workspace=tmp_path)
        )
        assert "00000000" in result["summary"]
        assert "|ABCD" in result["summary"]

    async def test_hexdump_past_the_end_explains(self, tmp_path):
        (tmp_path / "s.bin").write_bytes(b"xy")
        registry = await tools(BINARY_SKILL)
        tool = registry["hexdump"]
        with pytest.raises(ToolExecutionError, match="past the end"):
            await tool.execute(
                tool.Args(path="s.bin", offset=100), ToolContext(workspace=tmp_path)
            )

    async def test_entropy_flags_random_data(self, tmp_path):
        import os

        (tmp_path / "packed.bin").write_bytes(os.urandom(20000))
        registry = await tools(BINARY_SKILL)
        tool = registry["entropy"]
        result = await tool.execute(
            tool.Args(path="packed.bin", blocks=4), ToolContext(workspace=tmp_path)
        )
        assert result["overall_entropy"] > 7.2
        assert "packed" in result["verdict"]

    async def test_filetype_catches_a_lying_extension(self, tmp_path):
        (tmp_path / "invoice.pdf").write_bytes(make_elf())
        registry = await tools(BINARY_SKILL)
        tool = registry["filetype"]
        result = await tool.execute(
            tool.Args(path="invoice.pdf"), ToolContext(workspace=tmp_path)
        )
        assert not result["extension_matches"]
        assert "not what it claims" in result["summary"]

    async def test_filetype_recognises_a_pdf(self, tmp_path):
        (tmp_path / "real.pdf").write_bytes(b"%PDF-1.7\n%...")
        registry = await tools(BINARY_SKILL)
        tool = registry["filetype"]
        result = await tool.execute(tool.Args(path="real.pdf"), ToolContext(workspace=tmp_path))
        assert result["detected"] == "PDF document"
        assert result["extension_matches"]

    async def test_diff_reports_identical_files(self, tmp_path):
        for name in ("a", "b"):
            (tmp_path / name).write_bytes(make_elf())
        registry = await tools(BINARY_SKILL)
        tool = registry["diff"]
        result = await tool.execute(
            tool.Args(left="a", right="b"), ToolContext(workspace=tmp_path)
        )
        assert result["identical"]

    async def test_diff_reports_a_size_change(self, tmp_path):
        (tmp_path / "a").write_bytes(make_elf())
        (tmp_path / "b").write_bytes(make_elf(entry=0x402000) + b"\x00" * 64)
        registry = await tools(BINARY_SKILL)
        tool = registry["diff"]
        result = await tool.execute(
            tool.Args(left="a", right="b"), ToolContext(workspace=tmp_path)
        )
        assert not result["identical"]
        assert result["size_delta"] == 64

    async def test_hardening_suggests_the_missing_flags(self, tmp_path):
        (tmp_path / "weak.exe").write_bytes(make_pe(dll_characteristics=0))
        registry = await tools(BINARY_SKILL)
        tool = registry["hardening"]
        result = await tool.execute(tool.Args(path="weak.exe"), ToolContext(workspace=tmp_path))
        assert "aslr" in result["missing"]
        assert "/DYNAMICBASE" in result["summary"]

    async def test_a_missing_file_is_reported(self, tmp_path):
        registry = await tools(BINARY_SKILL)
        tool = registry["identify"]
        with pytest.raises(ToolExecutionError, match="no such file"):
            await tool.execute(tool.Args(path="ghost"), ToolContext(workspace=tmp_path))


# --------------------------------------------------------------------------- #
# disasm skill
# --------------------------------------------------------------------------- #
class TestInstructionKnowledge:
    @pytest.mark.parametrize(
        ("mnemonic", "expected"),
        [
            ("vfmadd231ps", "FMA3"),
            ("vpternlogd", "AVX-512"),
            ("pshufb", "SSSE3"),
            ("aesenc", "AES-NI"),
            ("pdep", "BMI/BMI2"),
        ],
    )
    def test_simd_extension(self, mnemonic, expected):
        assert _simd_extension(mnemonic) == expected

    @pytest.mark.parametrize("mnemonic", ["vmlaunch", "vmresume", "vmread", "verr", "vmcall"])
    def test_virtualisation_mnemonics_are_not_mistaken_for_vectors(self, mnemonic):
        """They start with v but have nothing to do with SIMD."""
        assert _simd_extension(mnemonic) == ""

    @pytest.mark.parametrize(
        ("mnemonic", "fragment"),
        [
            ("vmlaunch", "VT-x"),
            ("vmrun", "AMD-V"),
            ("lock", "atomic"),
            ("ud2", "#UD"),
            ("rdmsr", "ring 0"),
            ("mfence", "barrier"),
            ("syscall", "kernel"),
        ],
    )
    def test_instruction_family(self, mnemonic, fragment):
        assert fragment in _instruction_family(mnemonic)

    def test_an_unknown_mnemonic_says_so(self):
        assert _instruction_family("zzznotreal") == ""


class TestDisasmSkill:
    async def test_disassembles_a_known_prologue(self):
        registry = await tools(DISASM_SKILL)
        tool = registry["disassemble"]
        try:
            result = await tool.execute(
                tool.Args(bytes_hex="55 48 89 e5 5d c3"), ToolContext()
            )
        except ToolExecutionError as exc:
            assert "no disassembler available" in str(exc)
            return
        text = result["summary"].lower()
        assert "push" in text
        assert "ret" in text

    async def test_odd_hex_is_rejected(self):
        registry = await tools(DISASM_SKILL)
        tool = registry["disassemble"]
        with pytest.raises(ToolExecutionError, match="odd number"):
            await tool.execute(tool.Args(bytes_hex="55 4"), ToolContext())

    async def test_neither_path_nor_bytes_is_rejected(self):
        registry = await tools(DISASM_SKILL)
        tool = registry["disassemble"]
        with pytest.raises(ToolExecutionError, match="either a file path or bytes"):
            await tool.execute(tool.Args(), ToolContext())

    @pytest.mark.skipif(not HAS_COMPILER, reason="needs gcc or clang")
    async def test_to_assembly_shows_real_output(self):
        registry = await tools(DISASM_SKILL)
        tool = registry["to_assembly"]
        result = await tool.execute(
            tool.Args(source="int square(int n){return n*n;}", language="c", optimisation="O2"),
            ToolContext(),
        )
        assert "square" in result["assembly"]
        # The GNU property note is metadata, not code.
        assert ".note.gnu" not in result["assembly"]

    @pytest.mark.skipif(not HAS_COMPILER, reason="needs gcc or clang")
    async def test_to_assembly_reports_a_compile_failure(self):
        registry = await tools(DISASM_SKILL)
        tool = registry["to_assembly"]
        with pytest.raises(ToolExecutionError, match="did not compile"):
            await tool.execute(
                tool.Args(source="int broken(", language="c"), ToolContext()
            )

    async def test_output_redirecting_flags_are_refused(self):
        registry = await tools(DISASM_SKILL)
        tool = registry["to_assembly"]
        with pytest.raises(ToolExecutionError, match="not allowed"):
            await tool.execute(
                tool.Args(source="int x;", extra_flags=["-o/etc/passwd"]), ToolContext()
            )

    @pytest.mark.skipif(not HAS_BINUTILS, reason="needs binutils")
    async def test_symbols_of_a_stripped_binary(self, tmp_path):
        (tmp_path / "empty").write_bytes(make_elf())
        registry = await tools(DISASM_SKILL)
        tool = registry["symbols"]
        result = await tool.execute(
            tool.Args(path="empty"), ToolContext(workspace=tmp_path)
        )
        assert result["count"] == 0 or "stripped" in result["summary"]

    async def test_health_names_what_it_found(self):
        ok, detail = await DISASM_SKILL.health()
        assert detail
        if not ok:
            assert "capstone" in detail or "binutils" in detail


# --------------------------------------------------------------------------- #
# build skill
# --------------------------------------------------------------------------- #
class TestBuildSkill:
    async def test_toolchain_never_fails(self):
        registry = await tools(BUILD_SKILL)
        tool = registry["toolchain"]
        result = await tool.execute(tool.args_model(), ToolContext())
        assert "found" in result and "missing" in result

    @pytest.mark.skipif(not HAS_COMPILER, reason="needs gcc or clang")
    async def test_compile_reports_structured_errors(self):
        registry = await tools(BUILD_SKILL)
        tool = registry["compile"]
        result = await tool.execute(
            tool.Args(source="int main(){return undefined_thing;}", language="c"), ToolContext()
        )
        assert not result["ok"]
        assert result["error_count"] >= 1
        assert result["diagnostics"][0]["line"] == 1

    @pytest.mark.skipif(not HAS_COMPILER, reason="needs gcc or clang")
    async def test_compile_succeeds_on_valid_code(self):
        registry = await tools(BUILD_SKILL)
        tool = registry["compile"]
        result = await tool.execute(
            tool.Args(source="int main(void){return 0;}", language="c"), ToolContext()
        )
        assert result["ok"]
        assert result["error_count"] == 0

    async def test_explain_undefined_reference(self):
        registry = await tools(BUILD_SKILL)
        tool = registry["explain_error"]
        result = await tool.execute(
            tool.Args(output="main.o: undefined reference to `Widget::draw() const'"),
            ToolContext(),
        )
        assert result["unresolved_symbols"] == ["Widget::draw() const"]
        assert "never defined" in result["summary"]

    async def test_explain_multiple_definition(self):
        registry = await tools(BUILD_SKILL)
        tool = registry["explain_error"]
        result = await tool.execute(
            tool.Args(output="b.o:(.text+0x0): multiple definition of `helper()'"), ToolContext()
        )
        assert "more than one translation unit" in result["summary"]
        assert any("inline" in check for entry in result["explanations"] for check in entry["check"])

    async def test_explain_msvc_link_error(self):
        registry = await tools(BUILD_SKILL)
        tool = registry["explain_error"]
        result = await tool.execute(
            tool.Args(output='main.obj : error LNK2019: unresolved external symbol "void __cdecl f(void)"'),
            ToolContext(),
        )
        assert "never defined" in result["summary"]

    async def test_explain_falls_back_gracefully(self):
        registry = await tools(BUILD_SKILL)
        tool = registry["explain_error"]
        result = await tool.execute(
            tool.Args(output="something entirely unrecognised happened"), ToolContext()
        )
        assert "No pattern matched" in result["summary"]

    async def test_explain_rejects_empty_input(self):
        registry = await tools(BUILD_SKILL)
        tool = registry["explain_error"]
        with pytest.raises(ToolExecutionError, match="paste the compiler output"):
            await tool.execute(tool.Args(output="   "), ToolContext())

    async def test_flags_explains_a_kernel_flag(self):
        registry = await tools(BUILD_SKILL)
        tool = registry["flags"]
        result = await tool.execute(tool.Args(flags=["-mno-red-zone"]), ToolContext())
        assert "red zone" in result["summary"]
        assert "kernel" in result["summary"]

    async def test_flags_recommends_a_hardened_build(self):
        registry = await tools(BUILD_SKILL)
        tool = registry["flags"]
        result = await tool.execute(tool.Args(goal="hardening"), ToolContext())
        assert "-fstack-protector-strong" in result["summary"]

    async def test_flags_derives_meaning_for_unknown_switches(self):
        registry = await tools(BUILD_SKILL)
        tool = registry["flags"]
        result = await tool.execute(tool.Args(flags=["-Ifoo/bar", "-lssl"]), ToolContext())
        assert "header search path" in result["summary"]
        assert "libssl" in result["summary"]

    async def test_flags_needs_something_to_do(self):
        registry = await tools(BUILD_SKILL)
        tool = registry["flags"]
        with pytest.raises(ToolExecutionError, match="flags to explain"):
            await tool.execute(tool.Args(), ToolContext())

    async def test_cmake_reads_a_project(self, tmp_path):
        (tmp_path / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.20)\n"
            "project(demo VERSION 1.0)\n"
            "set(CMAKE_CXX_STANDARD 20)\n"
            "option(BUILD_TESTS \"Build the tests\" ON)\n"
            "find_package(Threads REQUIRED)\n"
            "add_library(core src/core.cpp)\n"
            "add_executable(demo src/main.cpp)\n"
        )
        registry = await tools(BUILD_SKILL)
        tool = registry["cmake"]
        result = await tool.execute(tool.Args(directory="."), ToolContext(workspace=tmp_path))
        assert result["project"] == "demo"
        assert result["cxx_standard"] == "20"
        assert result["executables"] == ["demo"]
        assert result["libraries"] == ["core"]
        assert result["options"][0]["name"] == "BUILD_TESTS"
        assert "Threads" in result["find_package"]

    async def test_cmake_without_a_listfile(self, tmp_path):
        registry = await tools(BUILD_SKILL)
        tool = registry["cmake"]
        with pytest.raises(ToolExecutionError, match="no CMakeLists"):
            await tool.execute(tool.Args(directory="."), ToolContext(workspace=tmp_path))


# --------------------------------------------------------------------------- #
# quality skill
# --------------------------------------------------------------------------- #
class TestQualityAnalysis:
    def test_python_complexity_counts_branches(self, tmp_path):
        source = (
            "def f(n):\n"
            "    if n > 0:\n"
            "        for i in range(n):\n"
            "            if i % 2 and i > 3:\n"
            "                return i\n"
            "    return 0\n"
        )
        functions = _python_functions(tmp_path / "m.py", source)
        assert len(functions) == 1
        # 1 base + if + for + if + the `and`.
        assert functions[0]["complexity"] == 5
        assert functions[0]["exact"]

    def test_python_length_uses_the_real_extent(self, tmp_path):
        source = "def f():\n" + "    x = 1\n" * 10
        assert _python_functions(tmp_path / "m.py", source)[0]["lines"] == 11

    def test_a_syntax_error_yields_nothing_rather_than_raising(self, tmp_path):
        assert _python_functions(tmp_path / "broken.py", "def (:") == []

    def test_brace_functions_are_marked_inexact(self, tmp_path):
        source = "int add(int a, int b) {\n    return a + b;\n}\n"
        functions = _brace_functions(tmp_path / "m.c", source)
        assert functions[0]["name"] == "add"
        assert not functions[0]["exact"]

    def test_control_statements_are_not_mistaken_for_functions(self, tmp_path):
        source = "void run() {\n    if (x) {\n        go();\n    }\n}\n"
        names = [f["name"] for f in _brace_functions(tmp_path / "m.c", source)]
        assert names == ["run"]

    @pytest.mark.parametrize(
        "comment",
        ["return count;", "foo();", "int x = 5", "if (ready) {", "obj.method();"],
    )
    def test_commented_out_code_is_recognised(self, comment):
        assert _looks_like_code(comment)

    @pytest.mark.parametrize(
        "comment",
        [
            "This is here because the API returns null on the first call.",
            "See RFC 5322 section 3.4 for why this is not a simple regex.",
            "Do not reorder: the lock must be taken first.",
        ],
    )
    def test_real_prose_is_not_flagged_as_code(self, comment):
        assert not _looks_like_code(comment)


class TestQualitySkill:
    async def test_metrics_counts_by_language(self, tmp_path):
        (tmp_path / "a.py").write_text("# note\nx = 1\n\ny = 2\n")
        (tmp_path / "b.cpp").write_text("// note\nint main(){return 0;}\n")
        registry = await tools(QUALITY_SKILL)
        tool = registry["metrics"]
        result = await tool.execute(tool.Args(path="."), ToolContext(workspace=tmp_path))
        assert result["totals"]["files"] == 2
        assert "python" in result["by_language"]
        assert "c++" in result["by_language"]

    async def test_complexity_finds_the_worst_function(self, tmp_path):
        (tmp_path / "m.py").write_text(
            "def simple():\n    return 1\n\n"
            "def gnarly(n):\n"
            + "".join(f"    if n == {i}:\n        return {i}\n" for i in range(12))
        )
        registry = await tools(QUALITY_SKILL)
        tool = registry["complexity"]
        result = await tool.execute(
            tool.Args(path=".", threshold=5), ToolContext(workspace=tmp_path)
        )
        assert [f["name"] for f in result["functions"]] == ["gnarly"]

    async def test_long_functions(self, tmp_path):
        (tmp_path / "m.py").write_text("def big():\n" + "    x = 1\n" * 30)
        registry = await tools(QUALITY_SKILL)
        tool = registry["long_functions"]
        result = await tool.execute(
            tool.Args(path=".", threshold=20), ToolContext(workspace=tmp_path)
        )
        assert result["count"] == 1

    async def test_duplication_merges_overlapping_windows(self, tmp_path):
        block = "\n".join(f"    step_{i}(value, other)" for i in range(12))
        (tmp_path / "a.py").write_text(f"def one():\n{block}\n")
        (tmp_path / "b.py").write_text(f"def two():\n{block}\n")
        registry = await tools(QUALITY_SKILL)
        tool = registry["duplication"]
        result = await tool.execute(
            tool.Args(path=".", block_lines=6), ToolContext(workspace=tmp_path)
        )
        # One duplicated region, not seven overlapping windows of it.
        assert result["count"] == 1
        assert result["duplicates"][0]["occurrences"] == 2
        assert result["duplicates"][0]["lines"] == 12

    async def test_shared_imports_are_not_duplication(self, tmp_path):
        imports = "import os\nimport sys\nimport json\nimport re\nimport time\nimport enum\n"
        (tmp_path / "a.py").write_text(imports + "def a():\n    return 1\n")
        (tmp_path / "b.py").write_text(imports + "def b():\n    return 2\n")
        registry = await tools(QUALITY_SKILL)
        tool = registry["duplication"]
        result = await tool.execute(
            tool.Args(path=".", block_lines=6), ToolContext(workspace=tmp_path)
        )
        assert result["count"] == 0

    async def test_dead_code_finds_an_uncalled_function(self, tmp_path):
        (tmp_path / "m.py").write_text(
            "def used():\n    return 1\n\n"
            "def orphan():\n    return 2\n\n"
            "def main():\n    return used()\n"
        )
        registry = await tools(QUALITY_SKILL)
        tool = registry["dead_code"]
        result = await tool.execute(tool.Args(path="."), ToolContext(workspace=tmp_path))
        names = [entry["name"] for entry in result["unused"]]
        assert "orphan" in names
        assert "used" not in names

    async def test_dead_code_warns_about_dynamic_dispatch(self, tmp_path):
        (tmp_path / "m.py").write_text("def orphan():\n    return 2\n")
        registry = await tools(QUALITY_SKILL)
        tool = registry["dead_code"]
        result = await tool.execute(tool.Args(path="."), ToolContext(workspace=tmp_path))
        assert "getattr" in result["summary"]

    async def test_comments_flags_restatement(self, tmp_path):
        (tmp_path / "m.py").write_text(
            "# increment the counter\ncounter = counter + 1\n"
            "# Retry here because the vendor API 500s on the first call of the day.\n"
            "retry()\n"
        )
        registry = await tools(QUALITY_SKILL)
        tool = registry["comments"]
        result = await tool.execute(tool.Args(path="."), ToolContext(workspace=tmp_path))
        flagged = [entry["text"] for entry in result["restating"]]
        assert any("increment" in text for text in flagged)
        assert not any("vendor API" in text for text in flagged)

    async def test_comments_finds_commented_out_code(self, tmp_path):
        (tmp_path / "m.py").write_text("# old_function(argument);\nreal_call()\n")
        registry = await tools(QUALITY_SKILL)
        tool = registry["comments"]
        result = await tool.execute(tool.Args(path="."), ToolContext(workspace=tmp_path))
        assert result["commented_out"]

    async def test_naming_flags_placeholders(self, tmp_path):
        (tmp_path / "m.py").write_text("def process(tmp):\n    data = tmp\n    return data\n")
        registry = await tools(QUALITY_SKILL)
        tool = registry["naming"]
        result = await tool.execute(tool.Args(path="."), ToolContext(workspace=tmp_path))
        names = {entry["name"] for entry in result["placeholders"]}
        assert {"process", "tmp", "data"} & names

    async def test_naming_accepts_descriptive_names(self, tmp_path):
        (tmp_path / "m.py").write_text(
            "def parse_invoice_total(invoice_lines):\n    return sum(invoice_lines)\n"
        )
        registry = await tools(QUALITY_SKILL)
        tool = registry["naming"]
        result = await tool.execute(tool.Args(path="."), ToolContext(workspace=tmp_path))
        assert result["placeholder_count"] == 0

    async def test_todos_are_grouped_by_marker(self, tmp_path):
        (tmp_path / "m.py").write_text(
            "# TODO: handle the empty case\n"
            "# FIXME: this leaks a file handle\n"
            "# TODO: and this one\n"
        )
        registry = await tools(QUALITY_SKILL)
        tool = registry["todos"]
        result = await tool.execute(tool.Args(path="."), ToolContext(workspace=tmp_path))
        assert result["by_marker"] == {"TODO": 2, "FIXME": 1}

    async def test_todos_can_filter_by_marker(self, tmp_path):
        (tmp_path / "m.py").write_text("# TODO: a\n# FIXME: b\n")
        registry = await tools(QUALITY_SKILL)
        tool = registry["todos"]
        result = await tool.execute(
            tool.Args(path=".", kind="fixme"), ToolContext(workspace=tmp_path)
        )
        assert result["count"] == 1

    async def test_review_aggregates_every_check(self, tmp_path):
        (tmp_path / "m.py").write_text(
            "# TODO: fix\ndef f(n):\n" + "".join(f"    if n=={i}: return {i}\n" for i in range(15))
        )
        registry = await tools(QUALITY_SKILL)
        tool = registry["review"]
        result = await tool.execute(
            tool.Args(path=".", complexity_threshold=5), ToolContext(workspace=tmp_path)
        )
        assert result["findings"]
        assert any("complexity" in finding for finding in result["findings"])

    async def test_metrics_rejects_a_missing_path(self, tmp_path):
        registry = await tools(QUALITY_SKILL)
        tool = registry["metrics"]
        with pytest.raises(ToolExecutionError, match="no such path"):
            await tool.execute(tool.Args(path="nowhere"), ToolContext(workspace=tmp_path))


# --------------------------------------------------------------------------- #
# Contract
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "skill",
    [BINARY_SKILL, DISASM_SKILL, BUILD_SKILL, QUALITY_SKILL],
    ids=lambda s: s.manifest.name,
)
class TestLowLevelContract:
    def test_manifest_is_complete(self, skill):
        manifest = skill.manifest
        assert manifest.name and manifest.version and manifest.builtin
        assert len(manifest.description) > 20
        assert manifest.examples

    def test_tools_are_readable_and_safe_by_default(self, skill):
        for tool in skill.build_tools():
            assert len(tool.description) > 20, tool.name
            schema = tool.schema()
            assert schema.parameters["type"] == "object"
            assert "$defs" not in schema.parameters, f"{tool.name} leaks a $ref"
            # Analysis reads; nothing here should be able to modify the machine.
            assert tool.risk.name in {"SAFE", "LOW"}, tool.name

    def test_no_tool_requests_write_access(self, skill):
        from glaze.core.types import Permission

        for tool in skill.build_tools():
            assert Permission.FILESYSTEM_WRITE not in tool.permissions, tool.name
