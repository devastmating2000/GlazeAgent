"""Expert review domains.

The model half of these tools cannot be tested offline, so what is tested is
everything else: that the static traps fire on the mistakes they name and stay
quiet on correct code, that a review degrades to a static scan without an LLM
rather than failing, and that a model's answer is merged with the trap hits
without either side swallowing the other.
"""

from __future__ import annotations

import pytest

from glaze.core.errors import ToolExecutionError
from glaze.skills.builtin.advisor import SKILL, AdvisorTool
from glaze.skills.builtin.advisor._domains import BY_NAME, DOMAINS
from glaze.skills.context import SkillContext
from glaze.tools.base import ToolContext


class ScriptedLLM:
    """Returns one canned review, and records what it was asked."""

    def __init__(self, payload):
        self.payload = payload
        self.prompts: list[str] = []

    async def complete_json(self, messages, **kwargs):
        self.prompts.append(messages[0].content)
        return self.payload


async def advisor(name: str) -> AdvisorTool:
    await SKILL.setup(SkillContext())
    return next(tool for tool in SKILL.build_tools() if tool.name == name)


# --------------------------------------------------------------------------- #
# Domain definitions
# --------------------------------------------------------------------------- #
class TestDomains:
    def test_every_domain_is_complete(self):
        for domain in DOMAINS:
            assert domain.name and domain.title
            assert len(domain.description) > 20, domain.name
            assert domain.examples, domain.name
            assert len(domain.checklist) >= 8, f"{domain.name} checklist is thin"
            assert len(domain.role) > 40, domain.name

    def test_names_are_unique(self):
        names = [domain.name for domain in DOMAINS]
        assert len(names) == len(set(names))

    def test_the_systems_domains_are_present(self):
        for expected in ("kernel", "hypervisor", "imgui", "reverse", "concurrency"):
            assert expected in BY_NAME

    def test_prompt_carries_the_checklist_and_the_code(self):
        prompt = BY_NAME["kernel"].prompt("driver.c", "int x;", "")
        assert "IRQL" in prompt
        assert "int x;" in prompt
        assert "JSON only" in prompt

    def test_prompt_forbids_guessing(self):
        prompt = BY_NAME["cpp_memory"].prompt("x", "y", "")
        assert "Do not guess" in prompt


# --------------------------------------------------------------------------- #
# Static traps
# --------------------------------------------------------------------------- #
class TestKernelTraps:
    async def test_paged_pool_is_flagged(self):
        tool = await advisor("kernel")
        result = await tool.execute(
            tool.Args(code="p = ExAllocatePoolWithTag(PagedPool, 16, 'tag');", static_only=True),
            ToolContext(),
        )
        assert any("PagedPool" in hit["finding"] for hit in result["static_hits"])

    async def test_nx_pool_is_not_flagged(self):
        tool = await advisor("kernel")
        result = await tool.execute(
            tool.Args(
                code="p = ExAllocatePoolWithTag(NonPagedPoolNx, 16, 'tag');\nif (!p) return;",
                static_only=True,
            ),
            ToolContext(),
        )
        assert not any("PagedPool" in hit["finding"] for hit in result["static_hits"])

    async def test_unbounded_string_copy(self):
        tool = await advisor("kernel")
        result = await tool.execute(
            tool.Args(code="strcpy(dest, src);", static_only=True), ToolContext()
        )
        assert result["static_hits"][0]["severity"] == "high"

    async def test_clean_code_produces_nothing(self):
        tool = await advisor("kernel")
        result = await tool.execute(
            tool.Args(code="NTSTATUS Empty(void) { return STATUS_SUCCESS; }", static_only=True),
            ToolContext(),
        )
        assert result["static_hits"] == []
        assert "No mechanical issues" in result["summary"]


class TestCppTraps:
    async def test_capture_by_reference_into_a_thread(self):
        tool = await advisor("cpp_memory")
        result = await tool.execute(
            tool.Args(code="std::thread t([&]{ use(local); });", static_only=True), ToolContext()
        )
        assert any("outlives" in hit["finding"] for hit in result["static_hits"])

    async def test_dangling_string_view(self):
        tool = await advisor("cpp_memory")
        result = await tool.execute(
            tool.Args(code='std::string_view v = a + b;', static_only=True), ToolContext()
        )
        assert any("dangles" in hit["finding"] for hit in result["static_hits"])

    async def test_bare_new_is_flagged(self):
        tool = await advisor("cpp_memory")
        result = await tool.execute(
            tool.Args(code="Widget* w = new Widget(1);", static_only=True), ToolContext()
        )
        assert result["static_hits"]

    async def test_make_unique_is_not_flagged(self):
        tool = await advisor("cpp_memory")
        result = await tool.execute(
            tool.Args(code="auto w = std::make_unique<Widget>(1);", static_only=True),
            ToolContext(),
        )
        assert not any("Bare new" in hit["finding"] for hit in result["static_hits"])


class TestConcurrencyTraps:
    async def test_volatile_is_not_a_threading_primitive(self):
        tool = await advisor("concurrency")
        result = await tool.execute(
            tool.Args(code="volatile bool done = false;", static_only=True), ToolContext()
        )
        assert any("volatile" in hit["finding"] for hit in result["static_hits"])

    async def test_unjoined_thread(self):
        tool = await advisor("concurrency")
        result = await tool.execute(
            tool.Args(code="std::thread worker(run);\nreturn 0;", static_only=True), ToolContext()
        )
        assert any("joined nor detached" in hit["finding"] for hit in result["static_hits"])

    async def test_wait_without_a_predicate(self):
        tool = await advisor("concurrency")
        result = await tool.execute(
            tool.Args(code="cv.wait(lock);", static_only=True), ToolContext()
        )
        assert any("spurious" in hit["finding"] for hit in result["static_hits"])


class TestUndefinedBehaviourTraps:
    async def test_type_punning_cast(self):
        tool = await advisor("undefined_behaviour")
        result = await tool.execute(
            tool.Args(code="float f = *(float*)&bits;", static_only=True), ToolContext()
        )
        assert any("aliasing" in hit["finding"] for hit in result["static_hits"])

    async def test_oversized_shift(self):
        tool = await advisor("undefined_behaviour")
        result = await tool.execute(
            tool.Args(code="uint32_t v = 1u << 33;", static_only=True), ToolContext()
        )
        assert any("Shift amount" in hit["finding"] for hit in result["static_hits"])

    async def test_sizeof_a_pointer(self):
        tool = await advisor("undefined_behaviour")
        result = await tool.execute(
            tool.Args(code="memcpy(dst, src, sizeof(Widget*));", static_only=True), ToolContext()
        )
        assert any("sizeof of a pointer" in hit["finding"] for hit in result["static_hits"])


class TestImguiTraps:
    async def test_constant_label_in_a_loop(self):
        tool = await advisor("imgui")
        code = 'for (int i = 0; i < n; i++) {\n    ImGui::Button("Delete");\n}\n'
        result = await tool.execute(tool.Args(code=code, static_only=True), ToolContext())
        assert any("shares one ID" in hit["finding"] for hit in result["static_hits"])

    async def test_a_scoped_label_is_accepted(self):
        tool = await advisor("imgui")
        code = 'for (int i = 0; i < n; i++) {\n    ImGui::Button("Delete##row");\n}\n'
        result = await tool.execute(tool.Args(code=code, static_only=True), ToolContext())
        assert not any("shares one ID" in hit["finding"] for hit in result["static_hits"])

    async def test_format_string_from_data(self):
        tool = await advisor("imgui")
        result = await tool.execute(
            tool.Args(code="ImGui::Text(userSuppliedName);", static_only=True), ToolContext()
        )
        assert any("format" in hit["finding"] for hit in result["static_hits"])


class TestHypervisorTraps:
    async def test_virtual_address_in_a_bitmap_field(self):
        tool = await advisor("hypervisor")
        result = await tool.execute(
            tool.Args(code="vmwrite(MSR_BITMAP, (u64)bitmapVirtual);", static_only=True),
            ToolContext(),
        )
        assert any("physical addresses" in hit["finding"] for hit in result["static_hits"])

    async def test_generic_allocator_for_a_vmcs(self):
        tool = await advisor("hypervisor")
        result = await tool.execute(
            tool.Args(code="void* vmcs = kmalloc(4096, GFP_KERNEL);", static_only=True),
            ToolContext(),
        )
        assert any("4 KB aligned" in hit["finding"] for hit in result["static_hits"])


# --------------------------------------------------------------------------- #
# Review flow
# --------------------------------------------------------------------------- #
class TestReviewFlow:
    async def test_without_an_llm_it_degrades_to_a_static_scan(self):
        tool = await advisor("kernel")
        result = await tool.execute(
            tool.Args(code="strcpy(a, b);"), ToolContext()
        )
        assert result["static_hits"]
        assert "no language model is configured" in result["summary"]

    async def test_the_model_review_and_the_traps_are_merged(self):
        llm = ScriptedLLM(
            {
                "verdict": "Two problems, both memory safety.",
                "findings": [
                    {
                        "severity": "critical",
                        "where": "line 2",
                        "problem": "the length is taken from the source",
                        "why": "an attacker controls the write size",
                        "fix": "bound the copy by the destination size",
                    }
                ],
                "needs_to_see": ["the caller of this function"],
            }
        )
        tool = await advisor("kernel")
        result = await tool.execute(
            tool.Args(code="void f(void) {\n    int n = size();\n    strcpy(dst, src);\n}"),
            ToolContext(llm=llm),
        )
        problems = [finding["problem"] for finding in result["findings"]]
        assert "the length is taken from the source" in problems
        # The trap found something the model did not mention, on another line.
        assert any("Unbounded string copy" in problem for problem in problems)
        assert result["needs_to_see"] == ["the caller of this function"]

    async def test_a_trap_the_model_already_reported_is_not_repeated(self):
        """One line, one finding — the model's version wins, with its reasoning."""
        llm = ScriptedLLM(
            {
                "verdict": "",
                "findings": [
                    {
                        "severity": "critical",
                        "where": "line 1",
                        "problem": "strcpy with an attacker-controlled source",
                    }
                ],
            }
        )
        tool = await advisor("kernel")
        result = await tool.execute(
            tool.Args(code="strcpy(dst, src);"), ToolContext(llm=llm)
        )
        assert len(result["findings"]) == 1
        # The trap still appears in its own list, as the evidence behind it.
        assert result["static_hits"]

    async def test_findings_are_ordered_by_severity(self):
        llm = ScriptedLLM(
            {
                "verdict": "",
                "findings": [
                    {"severity": "low", "where": "1", "problem": "style"},
                    {"severity": "critical", "where": "2", "problem": "corruption"},
                    {"severity": "medium", "where": "3", "problem": "smell"},
                ],
            }
        )
        tool = await advisor("cpp_memory")
        result = await tool.execute(
            tool.Args(code="int x;"), ToolContext(llm=llm)
        )
        assert [f["severity"] for f in result["findings"]] == ["critical", "medium", "low"]

    async def test_trap_hits_are_shown_to_the_model(self):
        llm = ScriptedLLM({"verdict": "ok", "findings": []})
        tool = await advisor("kernel")
        await tool.execute(tool.Args(code="strcpy(a, b);"), ToolContext(llm=llm))
        assert "A static scan already flagged these" in llm.prompts[0]
        assert "not proof" in llm.prompts[0]

    async def test_a_specific_question_reaches_the_prompt(self):
        llm = ScriptedLLM({"verdict": "ok", "findings": []})
        tool = await advisor("concurrency")
        await tool.execute(
            tool.Args(code="int x;", question="can this deadlock on shutdown?"),
            ToolContext(llm=llm),
        )
        assert "can this deadlock on shutdown?" in llm.prompts[0]

    async def test_a_malformed_model_reply_falls_back_to_static(self):
        llm = ScriptedLLM("not a dict at all")
        tool = await advisor("kernel")
        result = await tool.execute(
            tool.Args(code="strcpy(a, b);"), ToolContext(llm=llm)
        )
        assert result["static_hits"]
        assert result["findings"] == []

    async def test_reviewing_a_file(self, tmp_path):
        (tmp_path / "driver.c").write_text("void f(void) { strcpy(a, b); }\n")
        tool = await advisor("kernel")
        result = await tool.execute(
            tool.Args(path="driver.c", static_only=True), ToolContext(workspace=tmp_path)
        )
        assert result["subject"].endswith("driver.c")
        assert result["static_hits"]

    async def test_a_missing_file_is_reported(self, tmp_path):
        tool = await advisor("kernel")
        with pytest.raises(ToolExecutionError, match="no such file"):
            await tool.execute(
                tool.Args(path="ghost.c"), ToolContext(workspace=tmp_path)
            )

    async def test_nothing_to_review_is_rejected(self):
        tool = await advisor("kernel")
        with pytest.raises(ToolExecutionError, match="either a path or the code"):
            await tool.execute(tool.Args(), ToolContext())

    async def test_whitespace_only_code_is_rejected(self):
        tool = await advisor("kernel")
        with pytest.raises(ToolExecutionError, match="nothing to review"):
            await tool.execute(tool.Args(code="   \n  "), ToolContext())


class TestDomainListing:
    async def test_lists_every_domain(self):
        await SKILL.setup(SkillContext())
        tool = next(t for t in SKILL.build_tools() if t.name == "domains")
        result = await tool.execute(tool.args_model(), ToolContext())
        assert result["count"] == len(DOMAINS)
        assert "advisor.kernel" in result["summary"]

    async def test_health_reports_the_catalogue_size(self):
        ok, detail = await SKILL.health()
        assert ok
        assert "domains" in detail and "checklist items" in detail


class TestAdvisorContract:
    async def test_every_tool_is_described_and_safe(self):
        await SKILL.setup(SkillContext())
        for tool in SKILL.build_tools():
            assert len(tool.description) > 20, tool.name
            assert tool.risk.name == "SAFE", tool.name
            schema = tool.schema()
            assert schema.parameters["type"] == "object"
            assert "$defs" not in schema.parameters

    async def test_one_tool_per_domain_plus_the_listing(self):
        await SKILL.setup(SkillContext())
        assert len(SKILL.build_tools()) == len(DOMAINS) + 1
