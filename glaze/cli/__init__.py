"""Terminal front-end.

The CLI is one consumer of :class:`~glaze.runtime.app.GlazeApp`, not the app
itself — a desktop UI would subscribe to the same events and call the same
methods.
"""

from __future__ import annotations

from glaze.cli.app import build_parser, main
from glaze.cli.render import Console
from glaze.cli.repl import Repl

__all__ = ["Console", "Repl", "build_parser", "main"]
