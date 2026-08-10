"""Grounding: turning a description into a screen coordinate.

Clicking fixed coordinates breaks the moment a window moves or a theme changes.
Glaze grounds actions in what is actually on screen, using three strategies in
increasing order of cost:

1. **OCR text match** — the element has a visible label ("Save", "Sign in").
   Cheap, exact, and covers most real UI.
2. **Contour detection** (OpenCV, optional) — button-like rectangles for
   icon-only controls, scored against nearby text.
3. **Vision-language model** — ask a multimodal model where the thing is.  Slow
   and costs a call, so it is the last resort.

The result is always a :class:`UIElement` with a click point and a confidence,
so the caller (and the model) can decide whether to trust it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from glaze.core.optional import have
from glaze.core.utils.asyncio_utils import to_thread
from glaze.core.utils.text import extract_json
from glaze.observability.logging import get_logger
from glaze.vision.ocr import OcrEngine, OcrResult, TextBox
from glaze.vision.screen import Screenshot

_log = get_logger("vision.grounding")


@dataclass(slots=True)
class UIElement:
    """Something clickable, located on screen."""

    label: str
    left: int
    top: int
    width: int
    height: int
    confidence: float = 0.0
    kind: str = "text"
    #: How it was found: ``ocr``, ``contour`` or ``vlm``.
    source: str = "ocr"

    @property
    def center(self) -> tuple[int, int]:
        return (self.left + self.width // 2, self.top + self.height // 2)

    def screen_point(self, screenshot: Screenshot) -> tuple[int, int]:
        """Click point in absolute screen coordinates."""
        return screenshot.to_screen_coords(*self.center)

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "left": self.left,
            "top": self.top,
            "width": self.width,
            "height": self.height,
            "center": list(self.center),
            "confidence": round(self.confidence, 3),
            "kind": self.kind,
            "source": self.source,
        }


VLM_PROMPT = (
    "You are looking at a screenshot. Find the UI element the user describes. "
    "Reply with ONLY a JSON object:\n"
    '{"found": true, "left": <int>, "top": <int>, "width": <int>, "height": <int>, '
    '"label": "<visible text>", "confidence": <0..1>}\n'
    'If it is not visible, reply {"found": false, "reason": "<why>"}.\n'
    "Coordinates are pixels from the top-left of the image."
)


class UIGrounder:
    """Locates UI elements in a screenshot."""

    def __init__(self, ocr: OcrEngine | None = None, *, use_contours: bool = True) -> None:
        self.ocr = ocr or OcrEngine()
        self.use_contours = use_contours

    async def elements(self, screenshot: Screenshot) -> list[UIElement]:
        """Everything interactable we can find, best-effort."""
        found: list[UIElement] = []
        if self.ocr.available:
            result = await self.ocr.recognise(screenshot.data)
            found.extend(_from_text_boxes(result.boxes))
        if self.use_contours and have("cv2"):
            found.extend(await to_thread(_detect_contours, screenshot.data))
        return found

    async def find(
        self,
        screenshot: Screenshot,
        description: str,
        *,
        llm: Any = None,
        min_confidence: float = 0.4,
    ) -> UIElement | None:
        """Locate the element matching ``description``, escalating strategies."""
        target = description.strip().lower()
        if not target:
            return None

        ocr_result: OcrResult | None = None
        if self.ocr.available:
            ocr_result = await self.ocr.recognise(screenshot.data)
            match = _best_text_match(ocr_result, target)
            if match is not None and match.confidence >= min_confidence:
                return match

        if self.use_contours and have("cv2"):
            contours = await to_thread(_detect_contours, screenshot.data)
            scored = _score_contours(contours, ocr_result, target)
            if scored is not None and scored.confidence >= min_confidence:
                return scored

        if llm is not None:
            element = await self._ask_vlm(screenshot, description, llm)
            if element is not None:
                return element

        _log.debug("grounding failed", extra={"description": description})
        return None

    async def _ask_vlm(self, screenshot: Screenshot, description: str, llm: Any) -> UIElement | None:
        from glaze.llm.base import ChatMessage

        try:
            completion = await llm.complete(
                [
                    ChatMessage.system(VLM_PROMPT),
                    ChatMessage.user(
                        f"Find: {description}\n"
                        f"Image is {screenshot.width}x{screenshot.height} pixels.",
                        images=[screenshot.to_image_part()],
                    ),
                ],
                role="vision",
                temperature=0.0,
                json_mode=True,
            )
        except Exception as exc:  # noqa: BLE001 - grounding is best-effort
            _log.warning("vision model grounding failed", extra={"error": str(exc)})
            return None

        payload = extract_json(completion.text)
        if not isinstance(payload, dict) or not payload.get("found"):
            return None
        try:
            return UIElement(
                label=str(payload.get("label") or description),
                left=int(payload["left"]),
                top=int(payload["top"]),
                width=int(payload.get("width") or 40),
                height=int(payload.get("height") or 24),
                confidence=float(payload.get("confidence") or 0.6),
                kind="vlm",
                source="vlm",
            )
        except (KeyError, TypeError, ValueError):
            return None


def _from_text_boxes(boxes: Sequence[TextBox]) -> list[UIElement]:
    return [
        UIElement(
            label=box.text,
            left=box.left,
            top=box.top,
            width=box.width,
            height=box.height,
            confidence=box.confidence,
            kind="text",
            source="ocr",
        )
        for box in boxes
        if box.text.strip()
    ]


def _best_text_match(result: OcrResult, target: str) -> UIElement | None:
    """Exact match beats prefix beats substring beats token overlap."""
    candidates: list[tuple[float, TextBox]] = []
    target_tokens = set(target.split())
    for box in result.boxes:
        text = box.text.strip().lower()
        if not text:
            continue
        if text == target:
            score = 1.0
        elif text.startswith(target) or target.startswith(text):
            score = 0.85
        elif target in text:
            score = 0.75
        else:
            overlap = target_tokens & set(text.split())
            if not overlap:
                continue
            score = 0.5 * len(overlap) / max(1, len(target_tokens))
        # Blend with OCR confidence so a crisp match wins over a blurry one.
        candidates.append((score * (0.6 + 0.4 * max(box.confidence, 0.5)), box))

    if not candidates:
        return None
    score, box = max(candidates, key=lambda c: c[0])
    return UIElement(
        label=box.text,
        left=box.left,
        top=box.top,
        width=box.width,
        height=box.height,
        confidence=round(score, 3),
        kind="text",
        source="ocr",
    )


def _detect_contours(image: bytes) -> list[UIElement]:
    """Find button-like rectangles with OpenCV."""
    try:
        import cv2  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415
    except ImportError:  # pragma: no cover - guarded by caller
        return []

    array = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
    if array is None:
        return []
    grey = cv2.cvtColor(array, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(grey, (3, 3), 0), 50, 150)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3)))
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    elements: list[UIElement] = []
    height, width = grey.shape[:2]
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w < 24 or h < 14 or w > width * 0.9 or h > height * 0.5:
            continue
        ratio = w / h
        if not 1.2 <= ratio <= 12:  # button-ish proportions
            continue
        elements.append(
            UIElement(
                label="",
                left=int(x),
                top=int(y),
                width=int(w),
                height=int(h),
                confidence=0.35,
                kind="control",
                source="contour",
            )
        )
    return elements[:200]


def _score_contours(
    contours: Sequence[UIElement], ocr: OcrResult | None, target: str
) -> UIElement | None:
    """Pick the contour whose enclosed text best matches the target."""
    if not contours or ocr is None:
        return None
    best: tuple[float, UIElement] | None = None
    for element in contours:
        inner = [
            box
            for box in ocr.boxes
            if element.left <= box.left and box.right <= element.left + element.width
            and element.top <= box.top and box.bottom <= element.top + element.height
        ]
        if not inner:
            continue
        label = " ".join(b.text for b in sorted(inner, key=lambda b: b.left)).strip().lower()
        if target in label or label in target:
            score = 0.7 if target == label else 0.55
            candidate = UIElement(
                label=label,
                left=element.left,
                top=element.top,
                width=element.width,
                height=element.height,
                confidence=score,
                kind="control",
                source="contour",
            )
            if best is None or score > best[0]:
                best = (score, candidate)
    return best[1] if best else None


__all__ = ["VLM_PROMPT", "UIElement", "UIGrounder"]
