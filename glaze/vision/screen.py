"""Screen capture across backends and monitors.

``mss`` is preferred (fast, multi-monitor, no X dependency beyond the display);
Pillow's ImageGrab is the fallback.  On a headless machine both are absent and
the capture raises a :class:`~glaze.core.errors.DependencyMissing` explaining
which extra to install — never a bare ImportError from deep inside a tool.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from glaze.core.errors import DependencyMissing, GlazeError
from glaze.core.optional import have, is_headless
from glaze.core.utils.asyncio_utils import to_thread
from glaze.observability.logging import get_logger

_log = get_logger("vision.screen")


@dataclass(slots=True)
class Monitor:
    index: int
    left: int
    top: int
    width: int
    height: int
    primary: bool = False

    @property
    def bounds(self) -> tuple[int, int, int, int]:
        return (self.left, self.top, self.left + self.width, self.top + self.height)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "left": self.left,
            "top": self.top,
            "width": self.width,
            "height": self.height,
            "primary": self.primary,
        }


@dataclass(slots=True)
class Screenshot:
    """A captured image plus the geometry needed to map coordinates back."""

    data: bytes
    width: int
    height: int
    #: Screen-space origin — click coordinates must be offset by this.
    left: int = 0
    top: int = 0
    monitor: int = 0
    media_type: str = "image/png"
    #: Downscale factor applied for model input (1.0 = original size).
    scale: float = 1.0

    def to_image_part(self) -> Any:
        from glaze.llm.base import ImagePart

        return ImagePart(data=self.data, media_type=self.media_type)

    def save(self, path: str | Path) -> Path:
        target = Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self.data)
        return target

    def to_screen_coords(self, x: float, y: float) -> tuple[int, int]:
        """Map a point in this screenshot to absolute screen coordinates."""
        return (int(self.left + x / self.scale), int(self.top + y / self.scale))


class ScreenCapture:
    """Backend-agnostic screen grabber."""

    def __init__(self, backend: str = "auto", *, max_dimension: int = 1600) -> None:
        self.max_dimension = max_dimension
        self._backend = self._select(backend)

    @staticmethod
    def _select(preference: str) -> str:
        if preference != "auto":
            return preference
        if have("mss"):
            return "mss"
        if have("PIL"):
            return "pillow"
        return "null"

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def available(self) -> bool:
        return self._backend != "null" and not is_headless()

    def _require(self) -> None:
        if self._backend == "null":
            raise DependencyMissing(
                "mss", feature="screen capture", extra="vision"
            )
        if is_headless():
            raise GlazeError(
                "no graphical display detected (DISPLAY/WAYLAND_DISPLAY unset); "
                "screen capture is unavailable in this session",
                code="headless",
            )

    async def monitors(self) -> list[Monitor]:
        self._require()
        return await to_thread(self._monitors_sync)

    def _monitors_sync(self) -> list[Monitor]:
        if self._backend == "mss":
            import mss  # noqa: PLC0415

            with mss.mss() as sct:
                # mss index 0 is the union of all monitors; 1.. are physical.
                return [
                    Monitor(
                        index=index,
                        left=m["left"],
                        top=m["top"],
                        width=m["width"],
                        height=m["height"],
                        primary=index == 1,
                    )
                    for index, m in enumerate(sct.monitors)
                ]
        from PIL import ImageGrab  # noqa: PLC0415

        image = ImageGrab.grab()
        return [Monitor(index=1, left=0, top=0, width=image.width, height=image.height, primary=True)]

    async def capture(
        self,
        *,
        monitor: int = 0,
        region: tuple[int, int, int, int] | None = None,
        downscale: bool = True,
    ) -> Screenshot:
        """Capture a monitor or an explicit ``(left, top, width, height)`` region."""
        self._require()
        return await to_thread(self._capture_sync, monitor, region, downscale)

    def _capture_sync(
        self,
        monitor: int,
        region: tuple[int, int, int, int] | None,
        downscale: bool,
    ) -> Screenshot:
        if self._backend == "mss":
            import mss  # noqa: PLC0415

            with mss.mss() as sct:
                if region is not None:
                    box = {"left": region[0], "top": region[1], "width": region[2], "height": region[3]}
                else:
                    index = monitor if 0 <= monitor < len(sct.monitors) else 0
                    box = sct.monitors[index]
                raw = sct.grab(box)
                png = _mss_to_png(raw)
                return self._finalise(png, raw.width, raw.height, box["left"], box["top"], monitor, downscale)

        from PIL import ImageGrab  # noqa: PLC0415

        if region is not None:
            image = ImageGrab.grab(bbox=(region[0], region[1], region[0] + region[2], region[1] + region[3]))
            left, top = region[0], region[1]
        else:
            image = ImageGrab.grab(all_screens=True)
            left = top = 0
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return self._finalise(buffer.getvalue(), image.width, image.height, left, top, monitor, downscale)

    def _finalise(
        self,
        png: bytes,
        width: int,
        height: int,
        left: int,
        top: int,
        monitor: int,
        downscale: bool,
    ) -> Screenshot:
        scale = 1.0
        if downscale and max(width, height) > self.max_dimension and have("PIL"):
            from PIL import Image  # noqa: PLC0415

            scale = self.max_dimension / max(width, height)
            image = Image.open(io.BytesIO(png))
            resized = image.resize((int(width * scale), int(height * scale)), Image.LANCZOS)
            buffer = io.BytesIO()
            resized.save(buffer, format="PNG", optimize=True)
            png = buffer.getvalue()
            width, height = resized.width, resized.height
        return Screenshot(
            data=png, width=width, height=height, left=left, top=top, monitor=monitor, scale=scale
        )


def _mss_to_png(raw: Any) -> bytes:
    """Convert an mss BGRA buffer to PNG."""
    if have("PIL"):
        from PIL import Image  # noqa: PLC0415

        image = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", optimize=True)
        return buffer.getvalue()

    import mss.tools  # noqa: PLC0415

    return mss.tools.to_png(raw.rgb, raw.size)


__all__ = ["Monitor", "ScreenCapture", "Screenshot"]
