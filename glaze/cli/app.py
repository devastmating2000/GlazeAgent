"""``glaze`` — the command-line entry point.

Built on ``argparse`` rather than a CLI framework so the package installs with
two dependencies.  Every subcommand is a small async function taking parsed args
and returning an exit code.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import Any

from glaze.cli.render import BANNER, Console
from glaze.config.loader import (
    default_config_path,
    dump_config,
    find_config_file,
    load_config,
    write_default_config,
)
from glaze.core.errors import ConfigError, GlazeError
from glaze.observability.logging import configure_logging
from glaze.version import __version__


# --------------------------------------------------------------------------- #
# Parser
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="glaze",
        description="Glaze — a voice-first AI desktop agent that plans, uses tools "
        "and drives your computer.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  glaze                          start the interactive chat\n"
            "  glaze run 'tidy my downloads'  run one task and exit\n"
            "  glaze listen                   wait for the wake word\n"
            "  glaze doctor                   check the installation\n"
            "  glaze config init              write a starter config file\n"
        ),
    )
    parser.add_argument("--version", action="version", version=f"glaze {__version__}")
    parser.add_argument("-c", "--config", help="path to a config file")
    parser.add_argument("--provider", help="override llm.default for this run")
    parser.add_argument("--model", help="override the model of the selected provider")
    parser.add_argument("-v", "--verbose", action="store_true", help="verbose logging")
    parser.add_argument("--debug", action="store_true", help="debug logging and span output")
    parser.add_argument("-q", "--quiet", action="store_true", help="suppress decorative output")
    parser.add_argument(
        "-y", "--yes", action="store_true", help="auto-approve every confirmation (careful)"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="confirm side effects but execute nothing"
    )

    sub = parser.add_subparsers(dest="command")

    chat = sub.add_parser("chat", help="interactive conversation (default)")
    chat.add_argument("--no-tool-output", action="store_true", help="hide live tool activity")

    run = sub.add_parser("run", help="run a single request and exit")
    run.add_argument("prompt", nargs="+", help="what to do")
    run.add_argument("--json", action="store_true", help="emit the full run as JSON")
    run.add_argument("--plan", action="store_true", help="force planning")
    run.add_argument("--no-plan", action="store_true", help="skip planning")

    listen = sub.add_parser("listen", help="wait for the wake word and respond by voice")
    listen.add_argument("--once", action="store_true", help="handle one request then exit")
    listen.add_argument("--push-to-talk", action="store_true", help="trigger with Enter instead")

    tools = sub.add_parser("tools", help="inspect the tool catalogue")
    tools.add_argument("query", nargs="?", help="filter by name, description or tag")
    tools.add_argument("--show", help="print the full definition of one tool")
    tools.add_argument("--json", action="store_true")

    skills = sub.add_parser("skills", help="inspect installed skills")
    skills.add_argument("name", nargs="?", help="show one skill in detail")
    skills.add_argument("--json", action="store_true")

    memory = sub.add_parser("memory", help="inspect and edit memory")
    memory.add_argument(
        "action", nargs="?", default="stats",
        choices=["stats", "search", "preferences", "forget", "clear", "habits"],
    )
    memory.add_argument("argument", nargs="?", help="query or key")
    memory.add_argument("--json", action="store_true")

    config_cmd = sub.add_parser("config", help="view and create configuration")
    config_cmd.add_argument(
        "action", nargs="?", default="show", choices=["show", "init", "validate", "path", "schema"]
    )
    config_cmd.add_argument("--force", action="store_true", help="overwrite an existing file")
    config_cmd.add_argument("--output", help="where to write (config init)")
    config_cmd.add_argument("--secrets", action="store_true", help="do not redact secrets")

    serve = sub.add_parser(
        "serve", help="run the Agent API for the desktop app or another front end"
    )
    serve.add_argument("--host", default="127.0.0.1", help="loopback only")
    serve.add_argument("--port", type=int, default=8765, help="0 picks a free port")
    serve.add_argument(
        "--print-handshake",
        action="store_true",
        help="emit {url, token} as JSON on the first line, for a launcher to read",
    )

    sub.add_parser("doctor", help="check the installation and report what works")
    sub.add_parser("providers", help="list available LLM provider types")

    devices = sub.add_parser("devices", help="list audio input devices")
    devices.add_argument("--json", action="store_true")

    return parser


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #
async def cmd_chat(args: argparse.Namespace, console: Console) -> int:
    from glaze.cli.repl import Repl

    app = await _build_app(args)
    try:
        if not args.quiet:
            console.print(BANNER, style="cyan")
            summary = app.config.summary()
            console.hint(
                f"  model: {summary['llm']}   tools: {len(app.registry)}   "
                f"skills: {len(app.skills.loaded)}"
            )
            if app.wakeword is not None and app.config.wakeword.enabled:
                console.hint(f"  wake word: “{app.config.wakeword.keyword}” "
                             f"({app.wakeword.engine.name})")
        await Repl(app, console, show_tools=not getattr(args, "no_tool_output", False)).run()
    finally:
        await app.stop()
    return 0


async def cmd_run(args: argparse.Namespace, console: Console) -> int:
    prompt = " ".join(args.prompt)
    app = await _build_app(args)
    try:
        plan: bool | None = None
        if getattr(args, "plan", False):
            plan = True
        elif getattr(args, "no_plan", False):
            plan = False
        state = await app.agent.run(prompt, plan=plan)
        if getattr(args, "json", False):
            print(json.dumps(state.to_dict(), indent=2, default=str))
        else:
            if state.plan is not None and not args.quiet:
                console.panel(state.plan.render(), title="plan")
            console.markdown(state.answer or state.error or "(no answer)")
        return 0 if state.status.value == "succeeded" else 1
    finally:
        await app.stop()


async def cmd_listen(args: argparse.Namespace, console: Console) -> int:
    app = await _build_app(args, voice=True)
    try:
        if app.voice is None:
            console.error("the voice subsystem could not start")
            console.hint("install audio support:  pip install 'glaze-agent[voice,stt,tts]'")
            return 1
        if not app.voice.available:
            console.warn("no speech recognition backend is installed")
            console.hint("install one:  pip install 'glaze-agent[stt]'")

        keyword = app.config.wakeword.keyword
        engine = app.wakeword.engine.name if app.wakeword else "none"
        if args.push_to_talk or engine == "manual":
            console.info("Push-to-talk: press Enter to speak, Ctrl-C to quit.")
        else:
            console.info(f"Listening for “{keyword}” … (engine: {engine}, Ctrl-C to quit)")

        if args.once:
            detection = await app.wakeword.wait_for_detection(timeout=None)
            if detection is not None:
                await app.voice.handle_detection(detection)
            return 0

        if args.push_to_talk or engine == "manual":
            while True:
                await asyncio.to_thread(input, "")
                app.wakeword.trigger()
                detection = await app.wakeword.wait_for_detection(timeout=5)
                if detection is not None:
                    await app.voice.handle_detection(detection)
        else:
            await app.voice.run_forever()
        return 0
    except KeyboardInterrupt:
        console.print("")
        return 0
    finally:
        await app.stop()


async def cmd_tools(args: argparse.Namespace, console: Console) -> int:
    app = await _build_app(args)
    try:
        if args.show:
            tool = app.registry.try_get(args.show)
            if tool is None:
                console.error(f"no tool called {args.show!r}")
                return 1
            print(json.dumps(tool.describe(), indent=2, default=str))
            return 0

        tools = app.registry.search(args.query) if args.query else app.registry.all()
        if args.json:
            print(json.dumps([t.describe() for t in tools], indent=2, default=str))
            return 0
        granted = app.config.safety.granted_permissions()
        rows = []
        for tool in tools:
            usable = tool.permissions <= granted
            rows.append(
                (
                    tool.qualified_name,
                    tool.risk.label,
                    "yes" if usable else "needs permission",
                    tool.description.strip().splitlines()[0][:60],
                )
            )
        console.table(
            rows,
            headers=("tool", "risk", "enabled", "description"),
            title=f"{len(tools)} tool(s)",
        )
        return 0
    finally:
        await app.stop()


async def cmd_skills(args: argparse.Namespace, console: Console) -> int:
    app = await _build_app(args)
    try:
        if args.name:
            loaded = app.skills.get(args.name)
            if loaded is None:
                console.error(f"skill {args.name!r} is not loaded")
                return 1
            payload = {
                **loaded.manifest.to_dict(),
                "tools": loaded.tool_names,
                "source": loaded.source,
            }
            if args.json:
                print(json.dumps(payload, indent=2, default=str))
            else:
                console.key_values(payload, title=loaded.name)
            return 0

        report = await app.skills.health_report()
        if args.json:
            print(json.dumps(report, indent=2, default=str))
            return 0
        console.table(
            [(r["skill"], "ok" if r["ok"] else "unavailable", r["tools"], r["detail"][:60]) for r in report],
            headers=("skill", "status", "tools", "detail"),
            title=f"{len(app.skills.loaded)} skill(s) loaded",
        )
        return 0
    finally:
        await app.stop()


async def cmd_memory(args: argparse.Namespace, console: Console) -> int:
    app = await _build_app(args)
    try:
        memory = app.memory
        if args.action == "stats":
            stats = await memory.stats()
            print(json.dumps(stats, indent=2, default=str)) if args.json else console.key_values(
                stats, title="memory"
            )
        elif args.action == "search":
            if not args.argument:
                console.error("usage: glaze memory search <query>")
                return 1
            results = await memory.recall(args.argument, limit=15)
            if args.json:
                print(json.dumps([r.record.to_dict() for r in results], indent=2, default=str))
            else:
                console.table(
                    [(f"{r.score:.3f}", r.record.kind.value, r.record.content[:70]) for r in results],
                    headers=("score", "kind", "content"),
                )
        elif args.action == "preferences":
            preferences = await memory.all_preferences()
            print(json.dumps(preferences, indent=2)) if args.json else console.table(
                sorted(preferences.items()), headers=("key", "value")
            )
        elif args.action == "habits":
            for observation in await memory.habits():
                console.print(f"• {observation}")
        elif args.action == "forget":
            if not args.argument:
                console.error("usage: glaze memory forget <preference key>")
                return 1
            removed = await memory.forget_preference(args.argument)
            console.success(f"forgot {args.argument!r}") if removed else console.warn("not found")
        elif args.action == "clear":
            removed = await memory.clear()
            console.success(f"removed {removed} memory record(s)")
        return 0
    finally:
        await app.stop()


async def cmd_config(args: argparse.Namespace, console: Console) -> int:
    if args.action == "init":
        try:
            path = write_default_config(args.output, force=args.force)
        except ConfigError as exc:
            console.error(exc.message)
            return 1
        console.success(f"wrote {path}")
        console.hint("edit it, then run: glaze config validate")
        return 0

    if args.action == "path":
        found = find_config_file(args.config)
        console.print(str(found) if found else f"(none found; default: {default_config_path()})")
        return 0

    if args.action == "schema":
        from glaze.config.schema import AppConfig

        print(json.dumps(AppConfig.model_json_schema(), indent=2))
        return 0

    try:
        config = load_config(args.config, ensure_dirs=False)
    except ConfigError as exc:
        console.error(exc.message)
        return 2  # a configuration problem is a usage error, not a runtime one

    if args.action == "validate":
        console.success(f"configuration is valid ({config.source_path or 'packaged defaults'})")
        console.key_values(config.summary())
        return 0

    print(dump_config(config, redact=not args.secrets))
    return 0


async def cmd_serve(args: argparse.Namespace, console: Console) -> int:
    """Run the Agent API. The CLI is unaffected; this is a second front door."""
    from glaze.server import DesktopServer

    app = await _build_app(args)
    server = DesktopServer(app, host=args.host, port=args.port)
    await server.start()

    if args.print_handshake:
        # The desktop launcher reads this line to learn where to connect and
        # with what token. Printed before anything else so it is line one.
        print(json.dumps({"url": server.url, "token": server.token}), flush=True)
    else:
        console.print(BANNER, style="cyan")
        console.print(f"Agent API on {server.url}", style="bold")
        console.print(f"token: {server.token}", style="dim")
        console.print("")
        console.print(
            f"{len(app.skills.loaded)} skills, {len(app.registry)} tools, "
            f"project {app.config.paths.workspace}",
            style="dim",
        )
        console.print("Ctrl-C to stop.", style="dim")

    try:
        await server.serve_forever()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        await server.stop()
        await app.stop()
    return 0


async def cmd_doctor(args: argparse.Namespace, console: Console) -> int:
    console.print(BANNER, style="cyan")
    app = await _build_app(args)
    try:
        report = await app.health()
        console.rule("configuration")
        console.key_values(report["config"])

        console.rule("language model")
        ok, detail = await app.check_llm()
        console.success(detail) if ok else console.error(f"unreachable: {detail}")
        if not ok:
            console.hint(
                "Set a provider in your config (llm.default) and its API key, or run "
                "`ollama serve` for a local model. `llm.default: scripted` works offline."
            )

        console.rule("skills")
        console.table(
            [(r["skill"], "ok" if r["ok"] else "unavailable", r["tools"], r["detail"][:60])
             for r in report["skills"]],
            headers=("skill", "status", "tools", "detail"),
        )

        console.rule("subsystems")
        rows = [
            ("http backend", report["http_backend"]),
            ("tools registered", report["tools"]),
            ("memory records", report["memory"].get("total", "—")),
        ]
        if "wakeword" in report:
            wake = report["wakeword"]
            rows.append(
                ("wake word", f"{wake['engine']} — {'ready' if wake['available'] else 'unavailable'}")
            )
        if "voice" in report:
            voice = report["voice"]
            rows.append(("speech in", f"{voice['stt']} — {'ready' if voice['stt_available'] else 'unavailable'}"))
            rows.append(("speech out", f"{voice['tts']} — {'ready' if voice['tts_available'] else 'unavailable'}"))
        console.table(rows, headers=("component", "status"))

        console.rule("safety")
        console.key_values(report["safety"])
        return 0
    finally:
        await app.stop()


async def cmd_providers(args: argparse.Namespace, console: Console) -> int:
    from glaze.llm.registry import available_providers

    console.table(
        [(name,) for name in available_providers()],
        headers=("provider type",),
        title="set `type:` to one of these in llm.providers",
    )
    return 0


async def cmd_devices(args: argparse.Namespace, console: Console) -> int:
    from glaze.voice.audio import MicrophoneSource

    devices = MicrophoneSource.list_devices()
    if args.json:
        print(json.dumps(devices, indent=2))
        return 0
    if not devices:
        console.warn("no input devices found (is sounddevice installed?)")
        console.hint("pip install 'glaze-agent[voice]'")
        return 1
    console.table(
        [(d["index"], d["name"], d["channels"], d["sample_rate"]) for d in devices],
        headers=("index", "name", "channels", "default rate"),
        title="audio inputs — set voice.input_device to an index or name",
    )
    return 0


# --------------------------------------------------------------------------- #
# Wiring
# --------------------------------------------------------------------------- #
async def _build_app(args: argparse.Namespace, *, voice: bool = False) -> Any:
    from glaze.runtime.app import GlazeApp
    from glaze.safety.approvals import AutoApproveBroker

    config = load_config(args.config)
    if args.provider:
        if args.provider not in config.llm.providers:
            raise ConfigError(
                f"unknown provider {args.provider!r}; configured: "
                f"{', '.join(sorted(config.llm.providers))}"
            )
        config.llm.default = args.provider
    if args.model:
        config.llm.providers[config.llm.default].model = args.model
    if args.debug:
        config.logging.debug = True
        config.logging.level = "DEBUG"
        config.logging.verbose = True
    elif args.verbose:
        config.logging.verbose = True
    if args.dry_run:
        config.safety.dry_run = True

    approvals = AutoApproveBroker() if args.yes else None
    # The terminal stays quiet unless asked; the JSON log keeps everything.
    console_level = "DEBUG" if args.debug else ("INFO" if args.verbose else "WARNING")
    return await GlazeApp.create(
        config, approvals=approvals, start_voice=voice, console_level=console_level
    )


COMMANDS = {
    "chat": cmd_chat,
    "run": cmd_run,
    "listen": cmd_listen,
    "tools": cmd_tools,
    "skills": cmd_skills,
    "memory": cmd_memory,
    "config": cmd_config,
    "serve": cmd_serve,
    "doctor": cmd_doctor,
    "providers": cmd_providers,
    "devices": cmd_devices,
}


async def async_main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    console = Console(quiet=args.quiet)

    # `config` and `providers` must work before any subsystem is built, so
    # logging is configured minimally until an app is constructed.
    configure_logging(
        level="DEBUG" if args.debug else ("INFO" if args.verbose else "WARNING"),
        console=True,
        verbose=args.debug,
        json_file=False,
    )

    handler = COMMANDS.get(args.command or "chat")
    if handler is None:  # pragma: no cover - argparse restricts the choices
        parser.print_help()
        return 2

    try:
        return await handler(args, console)
    except ConfigError as exc:
        console.error(exc.message)
        console.hint("run `glaze config validate` to see the details")
        return 2
    except GlazeError as exc:
        console.error(str(exc))
        return 1
    except KeyboardInterrupt:
        console.print("")
        return 130


def main(argv: list[str] | None = None) -> int:
    """Console-script entry point."""
    try:
        return asyncio.run(async_main(argv))
    except KeyboardInterrupt:  # pragma: no cover - race during shutdown
        return 130


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
