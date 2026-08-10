"""The interactive chat REPL.

Streams the assistant's reply token by token, prints tool activity live from the
event bus, and supports slash-commands for the things you want mid-conversation
without leaving the session (``/tools``, ``/memory``, ``/plan``, ``/voice``).

Ctrl-C cancels the current run rather than exiting — interrupting a runaway task
is far more often what you want than killing the session.
"""

from __future__ import annotations

import asyncio
from typing import Any

from glaze.cli.render import Console
from glaze.core.events import Event
from glaze.observability.logging import get_logger

_log = get_logger("cli.repl")

HELP = """
Commands
  /help              show this
  /tools [query]     list available tools
  /skills            list loaded skills and their health
  /memory <query>    search memory (no query lists preferences)
  /forget <key>      delete a stored preference
  /plan <goal>       force planning for one request
  /voice             speak the last reply out loud
  /listen            capture one spoken request
  /stats             tokens, timings and tool counts
  /clear             clear the conversation context
  /quit              exit

Anything else is sent to the assistant.
"""


class Repl:
    """Terminal chat loop."""

    def __init__(self, app: Any, console: Console | None = None, *, show_tools: bool = True) -> None:
        self.app = app
        self.console = console or Console()
        self.show_tools = show_tools
        self._last_answer = ""
        self._subscription: Any = None

    async def run(self) -> None:
        self.console.hint(
            "Type a request, or /help for commands. Ctrl-C interrupts, Ctrl-D exits."
        )
        if self.show_tools and self.app.events is not None:
            self._subscription = self.app.events.subscribe("tool.*", self._on_tool_event)

        try:
            while True:
                try:
                    line = await asyncio.to_thread(input, "\n\033[1myou ›\033[0m ")
                except (EOFError, KeyboardInterrupt):
                    self.console.print("")
                    return

                text = line.strip()
                if not text:
                    continue
                if text.startswith("/"):
                    if await self._command(text):
                        return
                    continue

                await self._ask(text)
        finally:
            if self._subscription is not None:
                self._subscription.cancel()

    # -- interaction ------------------------------------------------------- #
    async def _ask(self, text: str, *, force_plan: bool | None = None) -> None:
        name = self.app.config.general.assistant_name
        self.console.assistant_prefix(name)
        buffer: list[str] = []
        task: asyncio.Task[None] | None = None

        async def _stream() -> None:
            async for chunk in self.app.agent.stream(text):
                buffer.append(chunk)
                self.console.write(chunk)

        try:
            if force_plan is not None:
                state = await self.app.agent.run(text, plan=force_plan)
                answer = state.answer or state.error or ""
                self.console.write(answer)
                buffer.append(answer)
            else:
                task = asyncio.create_task(_stream())
                await task
        except KeyboardInterrupt:
            # Interrupt the run, keep the session.
            self.app.agent.cancel("interrupted by the user")
            if task is not None and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            self.console.print("\n(interrupted)", style="yellow")
        except asyncio.CancelledError:
            self.console.print("\n(cancelled)", style="yellow")
        finally:
            self.console.write("\n")

        self._last_answer = "".join(buffer).strip()

    def _on_tool_event(self, event: Event) -> None:
        if event.name == "tool.started":
            self.console.write("\n")
            self.console.tool_activity(event.get("tool", "?"))
        elif event.name == "tool.finished":
            detail = "" if event.get("ok") else f"— {event.get('error', 'failed')}"
            self.console.tool_activity(event.get("tool", "?"), ok=event.get("ok"), detail=detail)
        elif event.name == "tool.denied":
            self.console.tool_activity(
                event.get("tool", "?"), ok=False, detail=f"blocked: {event.get('reason', '')}"
            )

    # -- slash commands ---------------------------------------------------- #
    async def _command(self, line: str) -> bool:
        """Handle a slash command. Returns ``True`` to exit the REPL."""
        parts = line[1:].split(maxsplit=1)
        command = parts[0].lower() if parts else ""
        argument = parts[1].strip() if len(parts) > 1 else ""

        if command in ("quit", "exit", "q"):
            return True

        if command in ("help", "h", "?"):
            self.console.print(HELP)
        elif command == "tools":
            tools = (
                self.app.registry.search(argument) if argument else self.app.registry.all()
            )
            self.console.table(
                [(t.qualified_name, t.risk.label, t.description.splitlines()[0][:70]) for t in tools],
                headers=("tool", "risk", "description"),
                title=f"{len(tools)} tool(s)",
            )
        elif command == "skills":
            report = await self.app.skills.health_report()
            self.console.table(
                [(r["skill"], "ok" if r["ok"] else "unavailable", r["tools"], r["detail"][:60]) for r in report],
                headers=("skill", "status", "tools", "detail"),
            )
        elif command == "memory":
            await self._show_memory(argument)
        elif command == "forget":
            if not argument:
                self.console.warn("usage: /forget <preference key>")
            else:
                removed = await self.app.memory.forget_preference(argument)
                self.console.success(f"forgot '{argument}'") if removed else self.console.warn(
                    f"no preference called '{argument}'"
                )
        elif command == "plan":
            if not argument:
                self.console.warn("usage: /plan <goal>")
            else:
                await self._ask(argument, force_plan=True)
        elif command == "voice":
            await self._speak_last()
        elif command == "listen":
            await self._listen_once()
        elif command == "stats":
            self.console.key_values(
                {
                    "tokens": self.app.metrics.total_tokens.to_dict(),
                    "tools": len(self.app.registry),
                    "conversation": self.app.memory.conversation.stats(),
                },
                title="session",
            )
        elif command == "clear":
            self.app.memory.conversation.clear()
            self.console.success("conversation context cleared")
        else:
            self.console.warn(f"unknown command /{command} — try /help")
        return False

    async def _show_memory(self, query: str) -> None:
        if not query:
            preferences = await self.app.memory.all_preferences()
            self.console.table(
                sorted(preferences.items()), headers=("preference", "value"), title="preferences"
            )
            return
        results = await self.app.memory.recall(query, limit=10)
        self.console.table(
            [(f"{r.score:.2f}", r.record.kind.value, r.record.content[:70]) for r in results],
            headers=("score", "kind", "memory"),
            title=f"memories matching {query!r}",
        )

    async def _speak_last(self) -> None:
        if self.app.voice is None:
            self.console.warn("the voice subsystem is not available")
            return
        if not self._last_answer:
            self.console.warn("nothing to speak yet")
            return
        await self.app.voice.speak(self._last_answer)

    async def _listen_once(self) -> None:
        if self.app.voice is None or not self.app.voice.available:
            self.console.warn(
                "speech input is not available — install glaze-agent[voice,stt]"
            )
            return
        self.console.hint("listening…")
        text = await self.app.voice.listen_once(timeout=self.app.config.voice.listen_timeout_s)
        if not text:
            self.console.warn("didn't catch that")
            return
        self.console.print(f"\033[1myou ›\033[0m {text}")
        await self._ask(text)


__all__ = ["Repl"]
