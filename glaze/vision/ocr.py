"""Optical character recognition with bounding boxes.

Bounding boxes matter more than the text: they are what turn "there's a button
labelled Save" into a coordinate the agent can click.  Every engine here returns
:class:`TextBox` objects in screenshot space.
"""

from __future__ import annotations

import io
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from glaze.core.errors import DependencyMissing
from glaze.core.optional import have, which
from glaze.core.utils.asyncio_utils import to_thread
from glaze.observability.logging import get_logger

_log = get_logger("vision.ocr")


@dataclass(slots=True)
class TextBox:
    """Recognised text and where it is."""

    text: str
    left: int
    top: int
    width: int
    height: int
    confidence: float = 0.0

    @property
    def center(self) -> tuple[int, int]:
        return (self.left + self.width // 2, self.top + self.height // 2)

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "left": self.left,
            "top": self.top,
            "width": self.width,
            "height": self.height,
            "center": list(self.center),
            "confidence": round(self.confidence, 3),
        }


@dataclass(slots=True)
class OcrResult:
    text: str
    boxes: list[TextBox] = field(default_factory=list)
    engine: str = "none"

    def find(self, needle: str, *, exact: bool = False) -> list[TextBox]:
        """Locate boxes containing ``needle`` (case-insensitive)."""
        target = needle.strip().lower()
        if not target:
            return []
        matches = [
            box
            for box in self.boxes
            if (box.text.strip().lower() == target if exact else target in box.text.strip().lower())
        ]
        # Prefer the closest match by length: "Save" should beat "Save as…".
        return sorted(matches, key=lambda b: abs(len(b.text.strip()) - len(needle)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine": self.engine,
            "text": self.text,
            "boxes": [b.to_dict() for b in self.boxes],
        }


class OcrEngine:
    """Text recognition over PNG bytes."""

    def __init__(self, engine: str = "auto", *, language: str = "eng") -> None:
        self.language = language
        self._engine = self._select(engine)

    @staticmethod
    def _select(preference: str) -> str:
        if preference != "auto":
            return preference
        if have("pytesseract") and which("tesseract"):
            return "tesseract"
        if have("easyocr"):
            return "easyocr"
        return "null"

    @property
    def engine(self) -> str:
        return self._engine

    @property
    def available(self) -> bool:
        return self._engine != "null"

    async def recognise(self, image: bytes) -> OcrResult:
        if self._engine == "tesseract":
            return await to_thread(self._tesseract, image)
        if self._engine == "easyocr":
            return await to_thread(self._easyocr, image)
        raise DependencyMissing(
            "pytesseract + tesseract",
            feature="OCR",
            extra="vision",
        )

    def _tesseract(self, image: bytes) -> OcrResult:
        import pytesseract  # noqa: PLC0415
        from PIL import Image  # noqa: PLC0415

        pil = Image.open(io.BytesIO(image))
        data = pytesseract.image_to_data(
            pil, lang=self.language, output_type=pytesseract.Output.DICT
        )
        boxes: list[TextBox] = []
        for index, text in enumerate(data.get("text", [])):
            cleaned = (text or "").strip()
            if not cleaned:
                continue
            try:
                confidence = float(data["conf"][index])
            except (ValueError, KeyError, IndexError):
                confidence = 0.0
            if confidence < 0:  # tesseract uses -1 for "no confidence"
                continue
            boxes.append(
                TextBox(
                    text=cleaned,
                    left=int(data["left"][index]),
                    top=int(data["top"][index]),
                    width=int(data["width"][index]),
                    height=int(data["height"][index]),
                    confidence=confidence / 100.0,
                )
            )
        return OcrResult(
            text=_reflow(boxes), boxes=_merge_lines(boxes), engine="tesseract"
        )

    def _easyocr(self, image: bytes) -> OcrResult:
        import easyocr  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415
        from PIL import Image  # noqa: PLC0415

        reader = easyocr.Reader([self.language[:2]], gpu=False, verbose=False)
        array = np.array(Image.open(io.BytesIO(image)).convert("RGB"))
        boxes: list[TextBox] = []
        for polygon, text, confidence in reader.readtext(array):
            xs = [int(p[0]) for p in polygon]
            ys = [int(p[1]) for p in polygon]
            boxes.append(
                TextBox(
                    text=text.strip(),
                    left=min(xs),
                    top=min(ys),
                    width=max(xs) - min(xs),
                    height=max(ys) - min(ys),
                    confidence=float(confidence),
                )
            )
        return OcrResult(text=_reflow(boxes), boxes=boxes, engine="easyocr")


def _reflow(boxes: Sequence[TextBox]) -> str:
    """Reconstruct reading order from word boxes: group by row, sort by column."""
    if not boxes:
        return ""
    ordered = sorted(boxes, key=lambda b: (b.top, b.left))
    lines: list[list[TextBox]] = []
    for box in ordered:
        if lines and abs(box.top - lines[-1][0].top) <= max(8, box.height // 2):
            lines[-1].append(box)
        else:
            lines.append([box])
    return "\n".join(
        " ".join(b.text for b in sorted(line, key=lambda b: b.left)) for line in lines
    )


def _merge_lines(boxes: Sequence[TextBox]) -> list[TextBox]:
    """Merge word boxes into line boxes, keeping both granularities.

    UI labels are usually multi-word ("Save as…", "Sign in with Google"), so
    matching against words alone misses them.
    """
    if not boxes:
        return []
    ordered = sorted(boxes, key=lambda b: (b.top, b.left))
    lines: list[list[TextBox]] = []
    for box in ordered:
        if lines and abs(box.top - lines[-1][0].top) <= max(8, box.height // 2):
            lines[-1].append(box)
        else:
            lines.append([box])

    merged: list[TextBox] = list(boxes)
    for line in lines:
        if len(line) < 2:
            continue
        left = min(b.left for b in line)
        top = min(b.top for b in line)
        right = max(b.right for b in line)
        bottom = max(b.bottom for b in line)
        merged.append(
            TextBox(
                text=" ".join(b.text for b in sorted(line, key=lambda b: b.left)),
                left=left,
                top=top,
                width=right - left,
                height=bottom - top,
                confidence=sum(b.confidence for b in line) / len(line),
            )
        )
    return merged


__all__ = ["OcrEngine", "OcrResult", "TextBox"]
