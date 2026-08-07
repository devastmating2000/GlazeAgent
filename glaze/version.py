"""Single source of truth for the Glaze version."""

from __future__ import annotations

from typing import Final

__version__: Final[str] = "0.1.0"

#: Machine readable version tuple, e.g. ``(0, 1, 0)``.
version_info: Final[tuple[int, ...]] = tuple(
    int(part) for part in __version__.split(".") if part.isdigit()
)

APP_NAME: Final[str] = "glaze"
WAKE_WORD_DEFAULT: Final[str] = "glaze"
