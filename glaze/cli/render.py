"""Terminal rendering.

Uses ``rich`` when it is installed and degrades to plain ANSI otherwise, so the
CLI has no hard UI dependency.  All output goes through this module rather than
scattered ``print`` calls, which keeps colour handling, quiet mode and the
eventual GUI port in one place.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from typing import Any

from glaze.core.optional import have

_RICH = have("rich")

# Minimal ANSI palette for the no-rich path.
DIM = "\033[2m"
BOLD = "\033[1m"
RESET = "\033[0m"
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"
GREY = "\033[38;5;245m"


class Console:
    """Thin output wrapper."""

    def __init__(self, *, colour: bool | None = None, quiet: bool = False) -> None:
        self.quiet = quiet
        self._colour = colour if colour is not None else sys.stdout.isatty()
        self._rich: Any = None
        if _RICH:
            from rich.console import Console as RichConsole  # noqa: PLC0415

            self._rich = RichConsole(no_color=not self._colour, soft_wrap=True)

    # -- primitives -------------------------------------------------------- #
    def print(self, *values: Any, style: str | None = None) -> None:
        if self.quiet:
            return
        if self._rich is not None:
            self._rich.print(*values, style=style)
            return
        text = " ".join(str(v) for v in values)
        print(self._paint(text, style))

    def write(self, text: str) -> None:
        """Unbuffered write, used for streaming tokens."""
        if self.quiet:
            return
        sys.stdout.write(text)
        sys.stdout.flush()

    def rule(self, title: str = "") -> None:
        if self.quiet:
            return
        if self._rich is not None:
            self._rich.rule(title)
            return
        width = 72
        line = (
            f"── {title} " + "─" * max(0, width - len(title) - 4) if title else "─" * width
        )
        print(self._paint(line, "dim"))

    def _paint(self, text: str, style: str | None) -> str:
        if not self._colour or not style:
            return text
        mapping = {
            "dim": GREY,
            "bold": BOLD,
            "cyan": CYAN,
            "green": GREEN,
            "yellow": YELLOW,
            "red": RED,
            "bold cyan": BOLD + CYAN,
            "bold green": BOLD + GREEN,
            "bold red": BOLD + RED,
        }
        prefix = mapping.get(style, "")
        return f"{prefix}{text}{RESET}" if prefix else text

    # -- semantic helpers -------------------------------------------------- #
    def info(self, message: str) -> None:
        self.print(message)

    def hint(self, message: str) -> None:
        self.print(message, style="dim")

    def success(self, message: str) -> None:
        self.print(f"✓ {message}", style="green")

    def warn(self, message: str) -> None:
        self.print(f"! {message}", style="yellow")

    def error(self, message: str) -> None:
        self.print(f"✕ {message}", style="red")

    def assistant_prefix(self, name: str = "Glaze") -> None:
        self.write(self._paint(f"\n{name} › ", "bold cyan"))

    def tool_activity(self, tool: str, ok: bool | None = None, detail: str = "") -> None:
        if self.quiet:
            return
        marker = "…" if ok is None else ("✓" if ok else "✕")
        style = "dim" if ok is None else ("dim" if ok else "red")
        suffix = f" {detail}" if detail else ""
        self.print(f"  {marker} {tool}{suffix}", style=style)

    # -- structures -------------------------------------------------------- #
    def table(
        self, rows: Sequence[Sequence[Any]], *, headers: Sequence[str] = (), title: str = ""
    ) -> None:
        if self.quiet:
            return
        if not rows:
            self.hint("(nothing to show)")
            return
        if self._rich is not None:
            from rich.table import Table  # noqa: PLC0415

            table = Table(title=title or None, show_header=bool(headers), header_style="bold")
            for header in headers or [""] * len(rows[0]):
                table.add_column(str(header), overflow="fold")
            for row in rows:
                table.add_row(*[str(cell) for cell in row])
            self._rich.print(table)
            return

        columns = list(headers) if headers else [""] * len(rows[0])
        widths = [len(str(c)) for c in columns]
        for row in rows:
            for index, cell in enumerate(row):
                if index < len(widths):
                    widths[index] = max(widths[index], min(60, len(str(cell))))
        if title:
            print(self._paint(title, "bold"))
        if headers:
            print(self._paint("  ".join(str(c).ljust(widths[i]) for i, c in enumerate(columns)), "bold"))
            print(self._paint("  ".join("─" * w for w in widths), "dim"))
        for row in rows:
            print("  ".join(str(cell)[:60].ljust(widths[i]) for i, cell in enumerate(row) if i < len(widths)))

    def panel(self, body: str, *, title: str = "", style: str = "cyan") -> None:
        if self.quiet:
            return
        if self._rich is not None:
            from rich.panel import Panel  # noqa: PLC0415

            self._rich.print(Panel(body, title=title or None, border_style=style))
            return
        if title:
            print(self._paint(f"┌─ {title}", style))
        for line in body.splitlines():
            print(self._paint("│ ", style) + line)
        print(self._paint("└" + "─" * 40, style))

    def key_values(self, data: dict[str, Any], *, title: str = "") -> None:
        rows = [[key, _format(value)] for key, value in data.items()]
        self.table(rows, headers=("setting", "value"), title=title)

    def markdown(self, text: str) -> None:
        """Render assistant output; ``rich`` gives real Markdown formatting."""
        if self.quiet:
            return
        if self._rich is not None:
            from rich.markdown import Markdown  # noqa: PLC0415

            self._rich.print(Markdown(text))
            return
        print(text)


def _format(value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (list, tuple)):
        return ", ".join(str(v) for v in value) or "—"
    if isinstance(value, dict):
        return ", ".join(f"{k}={v}" for k, v in value.items()) or "—"
    if value is None:
        return "—"
    return str(value)


BANNER = r"""
   ___  _
  / _ \| |__ _ ______
 | (_) | / _` |_ / -_)
  \___/|_\__,_/__\___|   your local desktop copilot
"""


__all__ = ["BANNER", "Console"]
