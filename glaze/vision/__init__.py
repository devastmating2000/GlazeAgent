"""Seeing the screen: capture, OCR and UI grounding.

The point of this package is that the agent should *look* before it clicks.
Fixed coordinates are brittle; a label found by OCR and converted to a click
point survives moved windows, different resolutions and theme changes.
"""

from __future__ import annotations

from glaze.vision.grounding import UIElement, UIGrounder
from glaze.vision.ocr import OcrEngine, OcrResult, TextBox
from glaze.vision.screen import Monitor, ScreenCapture, Screenshot

__all__ = [
    "Monitor",
    "OcrEngine",
    "OcrResult",
    "ScreenCapture",
    "Screenshot",
    "TextBox",
    "UIElement",
    "UIGrounder",
]
