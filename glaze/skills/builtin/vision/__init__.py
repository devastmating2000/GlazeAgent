"""Seeing the screen: screenshots, OCR, UI inspection and visual Q&A.

These tools are what let the agent answer "what's on my screen?" and, more
usefully, feed the desktop skill: ``find_element`` returns the coordinates that
``desktop.click`` needs, and ``describe`` sends the actual pixels to a
vision-capable model.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.types import Permission, RiskLevel
from glaze.llm.base import ChatMessage
from glaze.skills.base import Skill, SkillManifest
from glaze.skills.context import SkillContext
from glaze.tools.base import Tool, ToolArgs, ToolContext, ToolResult
from glaze.vision.grounding import UIGrounder
from glaze.vision.ocr import OcrEngine
from glaze.vision.screen import ScreenCapture


class ScreenshotTool(Tool):
    name = "screenshot"
    description = (
        "Capture the screen. Optionally save it to disk. Use this before any "
        "GUI automation so you are acting on what is actually displayed."
    )
    permissions = frozenset({Permission.SCREEN_CAPTURE})
    risk = RiskLevel.MEDIUM
    examples = ("take a screenshot", "what's on my screen right now?")

    class Args(ToolArgs):
        monitor: int = Field(default=0, ge=0, description="0 = all monitors, 1 = primary.")
        save_to: str | None = Field(default=None, description="Optional path to write the PNG.")
        region: list[int] | None = Field(
            default=None,
            description="Optional [left, top, width, height] crop in screen pixels.",
        )

    args_model = Args

    def __init__(self, capture: ScreenCapture) -> None:
        super().__init__()
        self._capture = capture

    async def execute(self, args: Args, ctx: ToolContext) -> ToolResult:
        region = tuple(args.region) if args.region and len(args.region) == 4 else None
        shot = await self._capture.capture(monitor=args.monitor, region=region)  # type: ignore[arg-type]
        artifacts: list[str] = []
        if args.save_to:
            artifacts.append(str(shot.save(ctx.resolve_path(args.save_to))))
        # Stash the capture so a follow-up tool in the same run can reuse it
        # without paying for another grab.
        ctx.scratch["last_screenshot"] = shot
        return ToolResult.success(
            self.qualified_name,
            {
                "width": shot.width,
                "height": shot.height,
                "monitor": shot.monitor,
                "saved_to": artifacts[0] if artifacts else None,
                "summary": f"Captured {shot.width}x{shot.height} from monitor {shot.monitor}."
                + (f" Saved to {artifacts[0]}." if artifacts else ""),
            },
        )


class ReadScreenTool(Tool):
    name = "read_screen"
    description = (
        "OCR the screen and return the visible text. Cheaper and more precise "
        "than sending the image to a model when you only need the words."
    )
    permissions = frozenset({Permission.SCREEN_CAPTURE})
    risk = RiskLevel.MEDIUM
    examples = ("what does the error dialog say?", "read the text on screen")

    class Args(ToolArgs):
        monitor: int = Field(default=0, ge=0)
        region: list[int] | None = None
        include_boxes: bool = Field(
            default=False, description="Also return bounding boxes for each line."
        )

    args_model = Args

    def __init__(self, capture: ScreenCapture, ocr: OcrEngine) -> None:
        super().__init__()
        self._capture = capture
        self._ocr = ocr

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        if not self._ocr.available:
            raise ToolExecutionError(
                "no OCR engine installed. Install with: "
                "pip install 'glaze-agent[vision]' and the tesseract binary."
            )
        region = tuple(args.region) if args.region and len(args.region) == 4 else None
        shot = await self._capture.capture(monitor=args.monitor, region=region, downscale=False)  # type: ignore[arg-type]
        result = await self._ocr.recognise(shot.data)
        payload: dict[str, Any] = {
            "engine": result.engine,
            "text": result.text,
            "characters": len(result.text),
        }
        if args.include_boxes:
            payload["boxes"] = [b.to_dict() for b in result.boxes[:200]]
        return payload


class FindElementTool(Tool):
    name = "find_element"
    description = (
        "Locate a UI element on screen by description and return its click "
        "coordinates. Feed the result to desktop.click."
    )
    permissions = frozenset({Permission.SCREEN_CAPTURE})
    risk = RiskLevel.MEDIUM
    examples = ("where is the Save button?", "find the search box")

    class Args(ToolArgs):
        description: str = Field(description="What to look for, e.g. 'the Save button'.")
        monitor: int = Field(default=0, ge=0)

    args_model = Args

    def __init__(self, capture: ScreenCapture, grounder: UIGrounder) -> None:
        super().__init__()
        self._capture = capture
        self._grounder = grounder

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        shot = await self._capture.capture(monitor=args.monitor, downscale=False)
        element = await self._grounder.find(shot, args.description, llm=ctx.llm)
        if element is None:
            return {
                "found": False,
                "summary": f"Could not find {args.description!r} on screen.",
            }
        x, y = element.screen_point(shot)
        return {
            "found": True,
            **element.to_dict(),
            "screen_x": x,
            "screen_y": y,
            "summary": f"Found {element.label or args.description!r} at ({x}, {y}) "
            f"via {element.source} (confidence {element.confidence:.2f}).",
        }


class ListElementsTool(Tool):
    name = "list_elements"
    description = "Enumerate the interactable elements currently visible on screen."
    permissions = frozenset({Permission.SCREEN_CAPTURE})
    risk = RiskLevel.MEDIUM

    class Args(ToolArgs):
        monitor: int = Field(default=0, ge=0)
        limit: int = Field(default=40, ge=1, le=200)

    args_model = Args

    def __init__(self, capture: ScreenCapture, grounder: UIGrounder) -> None:
        super().__init__()
        self._capture = capture
        self._grounder = grounder

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        shot = await self._capture.capture(monitor=args.monitor, downscale=False)
        elements = await self._grounder.elements(shot)
        labelled = [e for e in elements if e.label.strip()][: args.limit]
        return {
            "count": len(labelled),
            "elements": [e.to_dict() for e in labelled],
            "summary": "\n".join(f"• {e.label} at {e.center}" for e in labelled[:20]),
        }


class DescribeScreenTool(Tool):
    name = "describe"
    description = (
        "Send the screen to a vision-capable model and ask about it. "
        "Use for layout, images and anything OCR cannot express. Costs a model call."
    )
    permissions = frozenset({Permission.SCREEN_CAPTURE})
    risk = RiskLevel.MEDIUM
    examples = ("what app is this?", "is the chart trending up?")

    class Args(ToolArgs):
        question: str = Field(
            default="Describe what is on screen and what the user is doing.",
            description="What to ask about the screenshot.",
        )
        monitor: int = Field(default=0, ge=0)

    args_model = Args

    def __init__(self, capture: ScreenCapture) -> None:
        super().__init__()
        self._capture = capture

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        if ctx.llm is None:
            raise ToolExecutionError("no language model is configured")
        provider = ctx.llm.provider(role="vision")
        if not provider.capabilities.vision:
            raise ToolExecutionError(
                f"the configured model ({provider.model}) cannot see images. "
                "Map a vision model in llm.roles.vision, or use vision.read_screen "
                "for text-only inspection."
            )
        shot = await self._capture.capture(monitor=args.monitor)
        completion = await ctx.llm.complete(
            [
                ChatMessage.system(
                    "You are looking at the user's screen. Answer precisely and "
                    "concretely; name applications and visible text where relevant."
                ),
                ChatMessage.user(args.question, images=[shot.to_image_part()]),
            ],
            role="vision",
            temperature=0.2,
        )
        return {"question": args.question, "answer": completion.text, "summary": completion.text}


class MonitorsTool(Tool):
    name = "monitors"
    description = "List attached monitors and their geometry."
    permissions = frozenset({Permission.SCREEN_CAPTURE})
    risk = RiskLevel.SAFE

    args_model = ToolArgs

    def __init__(self, capture: ScreenCapture) -> None:
        super().__init__()
        self._capture = capture

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> dict[str, Any]:
        monitors = await self._capture.monitors()
        return {
            "count": max(0, len(monitors) - 1),  # index 0 is the virtual union
            "monitors": [m.to_dict() for m in monitors],
        }


class VisionSkill(Skill):
    """Look at the screen."""

    def __init__(self) -> None:
        super().__init__()
        self._capture: ScreenCapture | None = None
        self._ocr: OcrEngine | None = None
        self._grounder: UIGrounder | None = None

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="vision",
            description="Screenshots, OCR, UI element detection and visual question answering.",
            version="1.0.0",
            permissions=frozenset({Permission.SCREEN_CAPTURE}),
            examples=(
                "what's on my screen?",
                "read the error message in that dialog",
                "where is the settings button?",
            ),
            requires=("mss", "pytesseract", "Pillow"),
            extra="vision",
            tags=("desktop", "vision"),
            builtin=True,
        )

    async def setup(self, ctx: SkillContext) -> None:
        await super().setup(ctx)
        config = ctx.config.vision if ctx.config else None
        self._capture = ScreenCapture(
            config.capture_backend if config else "auto",
            max_dimension=config.max_image_dimension if config else 1600,
        )
        self._ocr = OcrEngine(
            config.ocr_engine if config else "auto",
            language=config.ocr_language if config else "eng",
        )
        self._grounder = UIGrounder(
            self._ocr, use_contours=config.element_detection if config else True
        )
        if not self._capture.available:
            self.mark_unavailable("no screen capture backend or no display")

    def build_tools(self) -> Sequence[Tool]:
        assert self._capture and self._ocr and self._grounder  # noqa: S101
        return [
            ScreenshotTool(self._capture),
            ReadScreenTool(self._capture, self._ocr),
            FindElementTool(self._capture, self._grounder),
            ListElementsTool(self._capture, self._grounder),
            DescribeScreenTool(self._capture),
            MonitorsTool(self._capture),
        ]

    async def health(self) -> tuple[bool, str]:
        parts = []
        if self._capture is not None:
            parts.append(f"capture={self._capture.backend}")
        if self._ocr is not None:
            parts.append(f"ocr={self._ocr.engine}")
        ok = bool(self._capture and self._capture.available)
        return ok, ", ".join(parts) or "unconfigured"


SKILL = VisionSkill()

__all__ = ["SKILL", "VisionSkill"]
