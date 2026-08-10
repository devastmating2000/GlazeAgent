"""Computer control: mouse, keyboard and windows.

The design rule here is **look, then act**.  ``click_text`` and ``click_element``
take a screenshot, ground the target with OCR/vision, and click the resolved
point — so the agent works against what is actually on screen rather than
memorised coordinates.  Raw ``click`` at fixed pixels exists, but is the escape
hatch, not the main path.

Every tool in this skill is ``parallel_safe = False``: the pointer and the
keyboard are singleton shared state, and interleaving two automations produces
garbage.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from pydantic import Field

from glaze.core.errors import DependencyMissing, ToolExecutionError
from glaze.core.optional import have, is_headless, platform_name, require, which
from glaze.core.types import Permission, RiskLevel
from glaze.core.utils.asyncio_utils import to_thread
from glaze.skills.base import Skill, SkillManifest
from glaze.skills.context import SkillContext
from glaze.tools.base import Tool, ToolArgs, ToolContext
from glaze.vision.grounding import UIGrounder
from glaze.vision.ocr import OcrEngine
from glaze.vision.screen import ScreenCapture


def _pyautogui() -> Any:
    """Import pyautogui with the fail-safes configured the way Glaze wants."""
    module = require("pyautogui", feature="desktop control", extra="desktop")
    # Corner fail-safe: slamming the pointer into (0,0) aborts automation.
    module.FAILSAFE = True
    module.PAUSE = 0.05
    return module


class _DesktopTool(Tool):
    """Shared guard: desktop control needs a display."""

    parallel_safe = False
    permissions = frozenset({Permission.DESKTOP_CONTROL})

    @staticmethod
    def _guard() -> None:
        if is_headless():
            raise ToolExecutionError(
                "no graphical session detected — desktop control is unavailable here"
            )


class MoveMouseTool(_DesktopTool):
    name = "move_mouse"
    description = "Move the mouse pointer to absolute screen coordinates."
    risk = RiskLevel.MEDIUM

    class Args(ToolArgs):
        x: int
        y: int
        duration: float = Field(default=0.2, ge=0.0, le=5.0)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        self._guard()
        gui = _pyautogui()
        await to_thread(gui.moveTo, args.x, args.y, duration=args.duration)
        return f"Moved the pointer to ({args.x}, {args.y})."


class ClickTool(_DesktopTool):
    name = "click"
    description = (
        "Click at absolute screen coordinates. Prefer desktop.click_text when the "
        "target has a visible label — coordinates go stale, labels do not."
    )
    risk = RiskLevel.HIGH

    class Args(ToolArgs):
        x: int | None = Field(default=None, description="Omit to click where the pointer is.")
        y: int | None = None
        button: Literal["left", "right", "middle"] = "left"
        clicks: int = Field(default=1, ge=1, le=3)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        self._guard()
        gui = _pyautogui()
        if args.x is not None and args.y is not None:
            await to_thread(
                gui.click, args.x, args.y, clicks=args.clicks, button=args.button
            )
            where = f"({args.x}, {args.y})"
        else:
            await to_thread(gui.click, clicks=args.clicks, button=args.button)
            where = "the current pointer position"
        return f"{args.button.title()}-clicked {where}" + (
            f" {args.clicks} times." if args.clicks > 1 else "."
        )


class ClickTextTool(_DesktopTool):
    name = "click_text"
    description = (
        "Find on-screen text (a button, menu item or link) and click it. "
        "This is the reliable way to drive a GUI: it works across window "
        "positions, resolutions and themes."
    )
    risk = RiskLevel.HIGH
    permissions = frozenset({Permission.DESKTOP_CONTROL, Permission.SCREEN_CAPTURE})
    examples = ("click the Save button", "click 'Sign in'")

    class Args(ToolArgs):
        text: str = Field(description="Visible label of the thing to click.")
        button: Literal["left", "right", "middle"] = "left"
        double: bool = False
        monitor: int = Field(default=0, description="0 = all monitors.")

    args_model = Args

    def __init__(self, capture: ScreenCapture, grounder: UIGrounder) -> None:
        super().__init__()
        self._capture = capture
        self._grounder = grounder

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        self._guard()
        screenshot = await self._capture.capture(monitor=args.monitor, downscale=False)
        element = await self._grounder.find(screenshot, args.text, llm=ctx.llm)
        if element is None:
            raise ToolExecutionError(
                f"could not find {args.text!r} on screen. Take a screenshot with "
                "vision.screenshot to see what is actually displayed."
            )
        x, y = element.screen_point(screenshot)
        gui = _pyautogui()
        await to_thread(gui.click, x, y, clicks=2 if args.double else 1, button=args.button)
        return {
            "clicked": args.text,
            "matched_label": element.label,
            "position": [x, y],
            "confidence": element.confidence,
            "source": element.source,
            "summary": f"Clicked {element.label or args.text!r} at ({x}, {y}).",
        }


class TypeTextTool(_DesktopTool):
    name = "type"
    description = "Type text into whatever currently has keyboard focus."
    risk = RiskLevel.HIGH

    class Args(ToolArgs):
        text: str
        interval: float = Field(default=0.01, ge=0.0, le=1.0, description="Seconds between keys.")
        press_enter: bool = False

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        self._guard()
        gui = _pyautogui()
        await to_thread(gui.typewrite, args.text, interval=args.interval)
        if args.press_enter:
            await to_thread(gui.press, "enter")
        return f"Typed {len(args.text)} characters" + (" and pressed Enter." if args.press_enter else ".")


class HotkeyTool(_DesktopTool):
    name = "hotkey"
    description = (
        "Press a key combination, e.g. ['ctrl','c'] or ['cmd','space']. "
        "Use this for copy/paste, switching apps and menu shortcuts."
    )
    risk = RiskLevel.HIGH
    examples = ("copy the selection", "open spotlight")

    class Args(ToolArgs):
        keys: list[str] = Field(min_length=1, max_length=5, description="Keys pressed together.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        self._guard()
        gui = _pyautogui()
        await to_thread(gui.hotkey, *[k.lower() for k in args.keys])
        return f"Pressed {'+'.join(args.keys)}."


class ScrollTool(_DesktopTool):
    name = "scroll"
    description = "Scroll the window under the pointer."
    risk = RiskLevel.MEDIUM

    class Args(ToolArgs):
        amount: int = Field(description="Positive scrolls up, negative scrolls down.")
        x: int | None = None
        y: int | None = None

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        self._guard()
        gui = _pyautogui()
        if args.x is not None and args.y is not None:
            await to_thread(gui.scroll, args.amount, x=args.x, y=args.y)
        else:
            await to_thread(gui.scroll, args.amount)
        return f"Scrolled {'up' if args.amount > 0 else 'down'} by {abs(args.amount)}."


class DragTool(_DesktopTool):
    name = "drag"
    description = "Press at one point, drag to another, release. Used to move or resize things."
    risk = RiskLevel.HIGH

    class Args(ToolArgs):
        from_x: int
        from_y: int
        to_x: int
        to_y: int
        duration: float = Field(default=0.5, ge=0.0, le=10.0)
        button: Literal["left", "right", "middle"] = "left"

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        self._guard()
        gui = _pyautogui()

        def _drag() -> None:
            gui.moveTo(args.from_x, args.from_y)
            gui.dragTo(args.to_x, args.to_y, duration=args.duration, button=args.button)

        await to_thread(_drag)
        return f"Dragged from ({args.from_x}, {args.from_y}) to ({args.to_x}, {args.to_y})."


class MousePositionTool(_DesktopTool):
    name = "mouse_position"
    description = "Where the pointer is, and how big the screen is."
    risk = RiskLevel.SAFE
    permissions = frozenset({Permission.SCREEN_CAPTURE})

    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> dict[str, Any]:
        self._guard()
        gui = _pyautogui()
        position = await to_thread(gui.position)
        size = await to_thread(gui.size)
        return {
            "x": int(position[0]),
            "y": int(position[1]),
            "screen_width": int(size[0]),
            "screen_height": int(size[1]),
        }


class ListWindowsTool(Tool):
    name = "list_windows"
    description = "List open windows with their titles, positions and sizes."
    permissions = frozenset({Permission.APP_CONTROL})
    risk = RiskLevel.SAFE

    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> dict[str, Any]:
        windows = await to_thread(_list_windows)
        return {
            "count": len(windows),
            "windows": windows,
            "summary": "\n".join(f"• {w['title']}" for w in windows[:30]) or "No windows found.",
        }


class FocusWindowTool(Tool):
    name = "focus_window"
    description = "Bring a window to the front by (partial) title match."
    permissions = frozenset({Permission.APP_CONTROL})
    risk = RiskLevel.MEDIUM
    parallel_safe = False

    class Args(ToolArgs):
        title: str = Field(description="Part of the window title.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        return await to_thread(_focus_window, args.title)


class WindowStateTool(Tool):
    name = "window_state"
    description = "Maximise, minimise, restore or close a window by title."
    permissions = frozenset({Permission.APP_CONTROL})
    risk = RiskLevel.HIGH
    parallel_safe = False

    class Args(ToolArgs):
        title: str
        action: Literal["maximise", "minimise", "restore", "close"]

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        return await to_thread(_window_state, args.title, args.action)


# --------------------------------------------------------------------------- #
# Window management backends
# --------------------------------------------------------------------------- #
def _list_windows() -> list[dict[str, Any]]:
    if have("pygetwindow"):
        import pygetwindow  # noqa: PLC0415

        windows = []
        for window in pygetwindow.getAllWindows():
            if not (window.title or "").strip():
                continue
            windows.append(
                {
                    "title": window.title,
                    "left": window.left,
                    "top": window.top,
                    "width": window.width,
                    "height": window.height,
                    "active": bool(getattr(window, "isActive", False)),
                }
            )
        return windows

    system = platform_name()
    if system == "linux" and which("wmctrl"):
        import subprocess  # noqa: PLC0415

        output = subprocess.run(  # noqa: S603
            ["wmctrl", "-lG"], capture_output=True, text=True, timeout=10, check=False
        ).stdout
        windows = []
        for line in output.splitlines():
            parts = line.split(None, 7)
            if len(parts) >= 8:
                windows.append(
                    {
                        "id": parts[0],
                        "left": int(parts[2]),
                        "top": int(parts[3]),
                        "width": int(parts[4]),
                        "height": int(parts[5]),
                        "title": parts[7],
                    }
                )
        return windows

    raise DependencyMissing("pygetwindow", feature="window management", extra="desktop")


def _focus_window(title: str) -> str:
    needle = title.lower()
    if have("pygetwindow"):
        import pygetwindow  # noqa: PLC0415

        for window in pygetwindow.getAllWindows():
            if needle in (window.title or "").lower():
                window.activate()
                return f"Focused {window.title!r}."
        raise ToolExecutionError(f"no window matching {title!r}")

    if platform_name() == "linux" and which("wmctrl"):
        import subprocess  # noqa: PLC0415

        result = subprocess.run(  # noqa: S603
            ["wmctrl", "-a", title], capture_output=True, text=True, timeout=10, check=False
        )
        if result.returncode != 0:
            raise ToolExecutionError(f"no window matching {title!r}")
        return f"Focused {title!r}."

    raise DependencyMissing("pygetwindow", feature="window management", extra="desktop")


def _window_state(title: str, action: str) -> str:
    needle = title.lower()
    if have("pygetwindow"):
        import pygetwindow  # noqa: PLC0415

        for window in pygetwindow.getAllWindows():
            if needle in (window.title or "").lower():
                {
                    "maximise": window.maximize,
                    "minimise": window.minimize,
                    "restore": window.restore,
                    "close": window.close,
                }[action]()
                return f"{action.title()}d {window.title!r}."
        raise ToolExecutionError(f"no window matching {title!r}")

    if platform_name() == "linux" and which("wmctrl"):
        import subprocess  # noqa: PLC0415

        flags = {
            "maximise": ["-b", "add,maximized_vert,maximized_horz"],
            "minimise": ["-b", "add,hidden"],
            "restore": ["-b", "remove,maximized_vert,maximized_horz,hidden"],
        }
        if action == "close":
            subprocess.run(["wmctrl", "-c", title], timeout=10, check=False)  # noqa: S603
            return f"Closed {title!r}."
        subprocess.run(  # noqa: S603
            ["wmctrl", "-r", title, *flags[action]], timeout=10, check=False
        )
        return f"{action.title()}d {title!r}."

    raise DependencyMissing("pygetwindow", feature="window management", extra="desktop")


class DesktopSkill(Skill):
    """Drive the graphical interface like a person would."""

    def __init__(self) -> None:
        super().__init__()
        self._capture: ScreenCapture | None = None
        self._grounder: UIGrounder | None = None

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="desktop",
            description="Mouse, keyboard and window control, with OCR-grounded clicking.",
            version="1.0.0",
            permissions=frozenset(
                {Permission.DESKTOP_CONTROL, Permission.SCREEN_CAPTURE, Permission.APP_CONTROL}
            ),
            examples=(
                "click the Save button",
                "type my email address into the form",
                "maximise the browser window",
            ),
            requires=("pyautogui", "pygetwindow"),
            extra="desktop",
            tags=("desktop", "automation"),
            builtin=True,
        )

    async def setup(self, ctx: SkillContext) -> None:
        await super().setup(ctx)
        vision = ctx.config.vision if ctx.config else None
        self._capture = ScreenCapture(
            vision.capture_backend if vision else "auto",
            max_dimension=vision.max_image_dimension if vision else 1600,
        )
        self._grounder = UIGrounder(
            OcrEngine(
                vision.ocr_engine if vision else "auto",
                language=vision.ocr_language if vision else "eng",
            ),
            use_contours=vision.element_detection if vision else True,
        )
        if is_headless():
            self.mark_unavailable("no graphical session (DISPLAY unset)")

    def build_tools(self) -> Sequence[Tool]:
        assert self._capture is not None and self._grounder is not None  # noqa: S101
        return [
            ClickTextTool(self._capture, self._grounder),
            ClickTool(),
            MoveMouseTool(),
            TypeTextTool(),
            HotkeyTool(),
            ScrollTool(),
            DragTool(),
            MousePositionTool(),
            ListWindowsTool(),
            FocusWindowTool(),
            WindowStateTool(),
        ]

    async def health(self) -> tuple[bool, str]:
        if is_headless():
            return False, "headless session: no DISPLAY/WAYLAND_DISPLAY"
        if not have("pyautogui"):
            return False, "pyautogui not installed (pip install 'glaze-agent[desktop]')"
        return True, "ok"


SKILL = DesktopSkill()

__all__ = ["SKILL", "DesktopSkill"]
