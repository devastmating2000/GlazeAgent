"""Language operations, as explicit tools.

The agent can of course summarise or translate in its own reply. These tools
exist for when the operation is a *step* rather than the answer: summarise each
of forty files, classify every row, extract structured data mid-plan. Making
them tools means the result lands in the plan as an observation and can feed the
next step, instead of being buried in prose.

Every tool here uses the configured LLM and therefore costs a model call — the
descriptions say so, because the model should reach for `text.*` when an exact
operation would do.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.types import RiskLevel
from glaze.core.utils.text import truncate
from glaze.llm.base import ChatMessage
from glaze.skills.base import Skill, SkillManifest
from glaze.tools.base import Tool, ToolArgs, ToolContext

MAX_INPUT = 40000


class _AiTool(Tool):
    risk = RiskLevel.SAFE
    tags = ("ai", "language")

    @staticmethod
    def _llm(ctx: ToolContext) -> Any:
        if ctx.llm is None:
            raise ToolExecutionError("no language model is configured")
        return ctx.llm


class SummariseTool(_AiTool):
    name = "summarise"
    description = (
        "Summarise a block of text. Costs one model call — use this when the "
        "summary is an intermediate step, not when you are simply answering."
    )
    examples = ("summarise this document", "give me the gist of these notes")

    class Args(ToolArgs):
        text: str
        style: Literal["bullets", "paragraph", "one_line", "detailed"] = "bullets"
        focus: str | None = Field(default=None, description="What to pay attention to.")
        max_words: int = Field(default=200, ge=20, le=2000)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        if not args.text.strip():
            raise ToolExecutionError("nothing to summarise")
        shape = {
            "bullets": "5-8 bullet points",
            "paragraph": "a single tight paragraph",
            "one_line": "exactly one sentence",
            "detailed": "a structured summary with headings",
        }[args.style]
        instruction = (
            f"Summarise the following as {shape}, under {args.max_words} words. "
            "Keep names, numbers, dates and decisions. Do not add anything that is "
            "not in the source."
        )
        if args.focus:
            instruction += f" Focus specifically on: {args.focus}."

        completion = await self._llm(ctx).complete(
            [ChatMessage.system(instruction), ChatMessage.user(truncate(args.text, MAX_INPUT))],
            role="summarizer",
            temperature=0.2,
        )
        return {
            "summary": completion.text.strip(),
            "input_characters": len(args.text),
            "style": args.style,
        }


class ClassifyTool(_AiTool):
    name = "classify"
    description = (
        "Assign text to one of a fixed set of labels, with a confidence and a "
        "reason. Use for triage: urgency, sentiment, topic, spam."
    )
    examples = ("is this email urgent?", "what topic is this about?")

    class Args(ToolArgs):
        text: str
        labels: list[str] = Field(min_length=2, description="The allowed categories.")
        instructions: str | None = Field(default=None, description="Extra guidance on how to decide.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        labels = [label.strip() for label in args.labels if label.strip()]
        system = (
            "Classify the text into exactly one of these labels: "
            + ", ".join(labels)
            + ".\n"
            + (args.instructions + "\n" if args.instructions else "")
            + 'Reply with ONLY: {"label": "<one of the labels>", '
            '"confidence": <0..1>, "reason": "<one sentence>"}'
        )
        payload = await self._llm(ctx).complete_json(
            [ChatMessage.system(system), ChatMessage.user(truncate(args.text, MAX_INPUT))],
            role="summarizer",
            temperature=0.0,
        )
        if not isinstance(payload, dict) or "label" not in payload:
            raise ToolExecutionError("the model did not return a usable classification")

        label = str(payload["label"])
        if label not in labels:
            # Tolerate case and whitespace drift before giving up.
            match = next(
                (option for option in labels if option.lower() == label.lower().strip()),
                None,
            )
            if match is None:
                raise ToolExecutionError(
                    f"the model returned {label!r}, which is not one of {labels}"
                )
            label = match
        return {
            "label": label,
            "confidence": round(float(payload.get("confidence", 0.5)), 3),
            "reason": str(payload.get("reason", "")),
            "summary": f"{label} ({float(payload.get('confidence', 0.5)):.0%}) — "
            f"{payload.get('reason', '')}",
        }


class ExtractStructuredTool(_AiTool):
    name = "extract"
    description = (
        "Pull structured fields out of unstructured text — an invoice total, a "
        "meeting's attendees, an address. Returns JSON matching the fields you ask for."
    )
    examples = ("get the total and due date from this invoice",)

    class Args(ToolArgs):
        text: str
        fields: dict[str, str] = Field(
            description="Field name → what it means, e.g. {'total': 'the amount due in EUR'}"
        )
        allow_missing: bool = Field(
            default=True, description="Return null for fields not present rather than guessing."
        )

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        if not args.fields:
            raise ToolExecutionError("describe at least one field to extract")
        described = "\n".join(f"- {name}: {meaning}" for name, meaning in args.fields.items())
        system = (
            "Extract the following fields from the text:\n"
            + described
            + "\n\nReply with ONLY a JSON object using exactly these keys. "
            + (
                "Use null for any field that is genuinely not present — never invent a value."
                if args.allow_missing
                else "Give your best reading for every field."
            )
        )
        payload = await self._llm(ctx).complete_json(
            [ChatMessage.system(system), ChatMessage.user(truncate(args.text, MAX_INPUT))],
            role="summarizer",
            temperature=0.0,
        )
        if not isinstance(payload, dict):
            raise ToolExecutionError("the model did not return a JSON object")

        found = {name: payload.get(name) for name in args.fields}
        missing = [name for name, value in found.items() if value in (None, "", [])]
        return {
            "data": found,
            "missing": missing,
            "summary": json.dumps(found, indent=2, ensure_ascii=False, default=str)
            + (f"\n\nNot found: {', '.join(missing)}" if missing else ""),
        }


class TranslateTool(_AiTool):
    name = "translate"
    description = "Translate text into another language, preserving formatting and tone."
    examples = ("translate this to Portuguese",)

    class Args(ToolArgs):
        text: str
        to_language: str = Field(description="Target language, e.g. 'Portuguese', 'ja'.")
        formality: Literal["auto", "formal", "informal"] = "auto"

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        register = {
            "auto": "Match the register of the source.",
            "formal": "Use a formal register.",
            "informal": "Use an informal, conversational register.",
        }[args.formality]
        completion = await self._llm(ctx).complete(
            [
                ChatMessage.system(
                    f"Translate into {args.to_language}. {register} "
                    "Preserve Markdown, line breaks, names and code verbatim. "
                    "Reply with only the translation — no notes, no original."
                ),
                ChatMessage.user(truncate(args.text, MAX_INPUT)),
            ],
            role="summarizer",
            temperature=0.3,
        )
        return {
            "language": args.to_language,
            "translation": completion.text.strip(),
            "summary": completion.text.strip(),
        }


class RewriteTool(_AiTool):
    name = "rewrite"
    description = (
        "Rewrite text in a different tone or length — shorter, clearer, more "
        "formal, friendlier — keeping the meaning."
    )
    examples = ("make this email more polite", "shorten this to half the length")

    class Args(ToolArgs):
        text: str
        goal: str = Field(
            description="What to change, e.g. 'shorter and more direct', 'friendlier'."
        )
        preserve_meaning: bool = True

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        completion = await self._llm(ctx).complete(
            [
                ChatMessage.system(
                    f"Rewrite the text so it is: {args.goal}. "
                    + (
                        "Keep every fact and commitment intact — change the wording, not the meaning. "
                        if args.preserve_meaning
                        else ""
                    )
                    + "Reply with only the rewritten text."
                ),
                ChatMessage.user(truncate(args.text, MAX_INPUT)),
            ],
            temperature=0.5,
        )
        return {
            "original_length": len(args.text),
            "result": completion.text.strip(),
            "new_length": len(completion.text.strip()),
            "summary": completion.text.strip(),
        }


class AnswerFromTool(_AiTool):
    name = "answer_from"
    description = (
        "Answer a question using only the supplied text, and say so plainly when "
        "the text does not contain the answer. Use this to avoid guessing."
    )
    examples = ("does this contract mention a notice period?",)

    class Args(ToolArgs):
        question: str
        context: str = Field(description="The source material to answer from.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        completion = await self._llm(ctx).complete(
            [
                ChatMessage.system(
                    "Answer the question using ONLY the provided source. Quote the "
                    "relevant passage. If the source does not answer it, say exactly "
                    "'Not stated in the source.' and nothing more — do not use outside "
                    "knowledge and do not speculate."
                ),
                ChatMessage.user(
                    f"Source:\n{truncate(args.context, MAX_INPUT)}\n\nQuestion: {args.question}"
                ),
            ],
            temperature=0.0,
        )
        answer = completion.text.strip()
        return {
            "question": args.question,
            "answer": answer,
            "answered": "not stated in the source" not in answer.lower(),
            "summary": answer,
        }


class CompareTool(_AiTool):
    name = "compare"
    description = (
        "Compare two texts and describe the substantive differences — meaning, "
        "not characters. Use text.diff when you want an exact line diff."
    )
    examples = ("what changed between these two contract versions?",)

    class Args(ToolArgs):
        first: str
        second: str
        focus: str | None = Field(default=None, description="What to compare on.")
        label_first: str = "A"
        label_second: str = "B"

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        instruction = (
            "Compare the two texts. Report what is materially different: added, "
            "removed and changed content. Ignore pure rewording unless it changes "
            "the meaning. Be specific and brief."
        )
        if args.focus:
            instruction += f" Focus on: {args.focus}."
        completion = await self._llm(ctx).complete(
            [
                ChatMessage.system(instruction),
                ChatMessage.user(
                    f"=== {args.label_first} ===\n{truncate(args.first, MAX_INPUT // 2)}\n\n"
                    f"=== {args.label_second} ===\n{truncate(args.second, MAX_INPUT // 2)}"
                ),
            ],
            temperature=0.2,
        )
        return {"comparison": completion.text.strip(), "summary": completion.text.strip()}


class AiSkill(Skill):
    """Language operations as explicit, chainable steps."""

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="ai",
            description="Summarise, classify, extract structured data, translate, "
            "rewrite, compare and answer from a source, using the configured model.",
            version="1.0.0",
            permissions=frozenset(),
            examples=(
                "summarise this document",
                "is this email urgent?",
                "get the total and due date from this invoice",
                "translate this to Portuguese",
            ),
            tags=("ai", "language"),
            builtin=True,
        )

    def build_tools(self) -> Sequence[Tool]:
        return [
            SummariseTool(),
            ClassifyTool(),
            ExtractStructuredTool(),
            TranslateTool(),
            RewriteTool(),
            AnswerFromTool(),
            CompareTool(),
        ]


SKILL = AiSkill()

__all__ = ["SKILL", "AiSkill"]
