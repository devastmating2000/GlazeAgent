"""Expert review: domain knowledge applied to code the agent can actually see.

The other developer skills measure. This one judges — and judging needs
expertise, which lives in :mod:`._domains` as curated checklists and in the
model as reasoning ability. Neither alone is enough: a model asked to "review
this kernel driver" writes a generic code review, and a checklist without a
reader is a document.

Every tool here follows the same shape:

1. Read the code, from a path or pasted in.
2. Run the domain's regex traps — the mechanical mistakes, caught exactly and
   with no model call. An unchecked ``ExAllocatePool`` is found deterministically
   or not at all; it should not depend on the model's attention.
3. Hand the code, the checklist and the trap hits to the model, which is told to
   point at specific lines and to say what it cannot see rather than guess.

The traps run even when no LLM is configured, so these tools degrade to a
static linter rather than to nothing.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.types import Permission, RiskLevel
from glaze.core.utils.asyncio_utils import to_thread
from glaze.core.utils.text import truncate
from glaze.llm.base import ChatMessage
from glaze.skills.base import Skill, SkillManifest
from glaze.skills.builtin.advisor._domains import DOMAINS, Domain
from glaze.tools.base import Tool, ToolArgs, ToolContext

#: Beyond this the review stops being about the code and starts being about
#: whichever fragment happened to fit.
MAX_REVIEW_CHARS = 60_000

_SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3, "warning": 2, "info": 4}


class AdvisorTool(Tool):
    """One expert reviewer, configured by a :class:`Domain`."""

    permissions = frozenset({Permission.FILESYSTEM_READ})
    risk = RiskLevel.SAFE
    timeout = 300.0

    def __init__(self, domain: Domain) -> None:
        super().__init__()
        self.domain = domain
        self.name = domain.name
        self.description = domain.description
        self.examples = domain.examples
        self.tags = ("review", "expert", "development", domain.name)

    class Args(ToolArgs):
        path: str = Field(default="", description="File to review.")
        code: str = Field(default="", description="Code or output to review, pasted in.")
        question: str = Field(
            default="",
            description="A specific question to answer, if there is one. "
            "Without it the full checklist is applied.",
        )
        static_only: bool = Field(
            default=False,
            description="Run only the mechanical checks, with no model call.",
        )

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        subject, body = await self._load(args, ctx)
        if not body.strip():
            raise ToolExecutionError("nothing to review — pass a path or some code")

        traps = self._run_traps(body)
        if args.static_only or ctx.llm is None:
            return self._static_result(subject, traps, no_llm=ctx.llm is None)

        static_block = _render_traps(traps)
        prompt = self.domain.prompt(
            subject=subject + (f"\n\nSpecific question: {args.question}" if args.question else ""),
            body=truncate(body, MAX_REVIEW_CHARS),
            static=static_block,
        )
        payload = await ctx.llm.complete_json([ChatMessage.user(prompt)], role="reasoning")
        if not isinstance(payload, dict):
            return self._static_result(subject, traps, no_llm=False)

        findings = _normalise_findings(payload.get("findings"))
        # Trap hits are evidence, not opinion: they belong in the same list, and
        # they stay even when the model did not mention them.
        findings += [
            {
                "severity": trap["severity"],
                "where": f"line {trap['line']}",
                "problem": trap["finding"],
                "why": "",
                "fix": "",
                "source": "static check",
            }
            for trap in traps
            if trap["severity"] != "info"
            and not any(str(trap["line"]) in str(f.get("where", "")) for f in findings)
        ]
        findings.sort(key=lambda f: _SEVERITY_ORDER.get(str(f.get("severity")), 5))

        needs = [str(item) for item in payload.get("needs_to_see", []) if str(item).strip()]
        return {
            "domain": self.domain.name,
            "subject": subject,
            "verdict": str(payload.get("verdict", "")).strip(),
            "findings": findings,
            "static_hits": traps,
            "needs_to_see": needs,
            "summary": _render_review(
                self.domain.title, subject, str(payload.get("verdict", "")), findings, needs
            ),
        }

    # -- helpers ------------------------------------------------------------ #
    async def _load(self, args: Args, ctx: ToolContext) -> tuple[str, str]:
        if args.code:
            # Whitespace-only counts as "code was passed": the caller meant to
            # review something, and "nothing to review" is the honest error.
            return (f"pasted {self.domain.input_hint}", args.code)
        if not args.path:
            raise ToolExecutionError("pass either a path or the code itself")
        path = ctx.resolve_path(args.path)
        if not await to_thread(path.is_file):
            raise ToolExecutionError(f"no such file: {path}")
        text = await to_thread(path.read_text, "utf-8", "replace")
        return str(path), text

    def _run_traps(self, body: str) -> list[dict[str, Any]]:
        hits: list[dict[str, Any]] = []
        for trap in self.domain.traps:
            for line, excerpt in trap.scan(body):
                hits.append(
                    {
                        "line": line,
                        "severity": trap.severity,
                        "finding": trap.finding,
                        "code": excerpt,
                    }
                )
        hits.sort(key=lambda hit: (_SEVERITY_ORDER.get(hit["severity"], 5), hit["line"]))
        return hits

    def _static_result(
        self, subject: str, traps: list[dict[str, Any]], *, no_llm: bool
    ) -> dict[str, Any]:
        lines = [f"{self.domain.title} — {subject}", ""]
        if traps:
            lines += [
                f"line {hit['line']} [{hit['severity']}] {hit['finding']}\n    {hit['code']}"
                for hit in traps
            ]
        else:
            lines.append("No mechanical issues found by the static checks.")
        if no_llm:
            lines.append("")
            lines.append(
                "Static checks only — no language model is configured, so the "
                "checklist review was not run."
            )
        lines.append("")
        lines.append("Checklist this domain applies:")
        lines += [f"  {index}. {item.split(':')[0]}" for index, item in enumerate(self.domain.checklist, 1)]
        return {
            "domain": self.domain.name,
            "subject": subject,
            "findings": [],
            "static_hits": traps,
            "summary": "\n".join(lines),
        }


class ListDomainsTool(Tool):
    name = "domains"
    description = (
        "List the expert review domains available and what each one checks, so "
        "the right reviewer can be chosen for a piece of code."
    )
    risk = RiskLevel.SAFE
    tags = ("review", "expert", "development")
    examples = ("what kinds of review can you do?",)

    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> dict[str, Any]:
        return {
            "count": len(DOMAINS),
            "domains": [
                {
                    "name": domain.name,
                    "title": domain.title,
                    "description": domain.description,
                    "checks": len(domain.checklist),
                    "static_checks": len(domain.traps),
                }
                for domain in DOMAINS
            ],
            "summary": "\n".join(
                f"advisor.{domain.name:<20} {domain.title}\n"
                f"{'':22} {len(domain.checklist)} checklist items, "
                f"{len(domain.traps)} static checks"
                for domain in DOMAINS
            ),
        }


def _render_traps(traps: Sequence[dict[str, Any]]) -> str:
    if not traps:
        return ""
    lines = [
        "A static scan already flagged these. Confirm or dismiss each one — a "
        "pattern match is not proof:",
    ]
    lines += [f"  line {hit['line']}: {hit['finding']}" for hit in traps[:25]]
    return "\n".join(lines)


def _normalise_findings(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    findings = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        findings.append(
            {
                "severity": str(item.get("severity", "medium")).lower(),
                "where": str(item.get("where", "")),
                "problem": str(item.get("problem", "")).strip(),
                "why": str(item.get("why", "")).strip(),
                "fix": str(item.get("fix", "")).strip(),
                "source": "review",
            }
        )
    return [finding for finding in findings if finding["problem"]]


def _render_review(
    title: str,
    subject: str,
    verdict: str,
    findings: Sequence[dict[str, Any]],
    needs: Sequence[str],
) -> str:
    lines = [f"{title} — {subject}", ""]
    if verdict:
        lines += [verdict.strip(), ""]
    if not findings:
        lines.append("No findings.")
    for finding in findings:
        header = f"[{finding['severity']}] {finding['where']}".strip()
        lines.append(header)
        lines.append(f"  {finding['problem']}")
        if finding["why"]:
            lines.append(f"  → {finding['why']}")
        if finding["fix"]:
            lines.append(f"  fix: {finding['fix']}")
        lines.append("")
    if needs:
        lines.append("To finish the review I would need to see:")
        lines += [f"  - {item}" for item in needs]
    return "\n".join(lines).strip()


class AdvisorSkill(Skill):
    """Expert review across systems, C++, UI and reverse-engineering domains."""

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="advisor",
            description="Expert code review by domain: kernel, hypervisor, C++ "
            "ownership, concurrency, undefined behaviour, performance, ImGui, "
            "templates, reverse engineering, API design, architecture, crashes "
            "and security.",
            version="1.0.0",
            permissions=frozenset({Permission.FILESYSTEM_READ}),
            examples=(
                "review this driver for IRQL problems",
                "why does my VM-entry fail?",
                "is this code thread-safe?",
                "what does this bugcheck mean?",
                "why do my ImGui widgets share state?",
            ),
            tags=("review", "c++", "kernel", "development", "expert"),
            builtin=True,
        )

    def build_tools(self) -> Sequence[Tool]:
        return [ListDomainsTool(), *(AdvisorTool(domain) for domain in DOMAINS)]

    async def health(self) -> tuple[bool, str]:
        checks = sum(len(domain.checklist) for domain in DOMAINS)
        traps = sum(len(domain.traps) for domain in DOMAINS)
        return True, f"{len(DOMAINS)} domains, {checks} checklist items, {traps} static checks"


SKILL = AdvisorSkill()

__all__ = ["MAX_REVIEW_CHARS", "SKILL", "AdvisorSkill", "AdvisorTool"]
