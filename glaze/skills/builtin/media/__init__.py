"""Local media and volume control.

Works through whatever the desktop already exposes — MPRIS via ``playerctl`` on
Linux, AppleScript on macOS, media keys on Windows — so it controls *whatever is
playing*: Spotify, a browser tab, VLC, a podcast app.  The dedicated
:mod:`~glaze.skills.builtin.spotify` skill is for when you need Spotify's own
API (search, playlists, devices).
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.optional import platform_name, which
from glaze.core.types import Permission, RiskLevel
from glaze.skills.base import Skill, SkillManifest
from glaze.tools.base import Tool, ToolArgs, ToolContext


async def _run(*command: str, timeout: float = 10.0) -> tuple[int, str, str]:
    process = await asyncio.create_subprocess_exec(
        *command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    try:
        out, err = await asyncio.wait_for(process.communicate(), timeout=timeout)
    except TimeoutError:
        process.kill()
        raise ToolExecutionError(f"{command[0]} timed out") from None
    return process.returncode or 0, out.decode(errors="replace"), err.decode(errors="replace")


async def _playerctl(*args: str) -> str:
    if not which("playerctl"):
        raise ToolExecutionError(
            "media control on Linux needs playerctl (apt install playerctl)"
        )
    code, out, err = await _run("playerctl", *args)
    if code != 0:
        message = err.strip() or "no media player is running"
        raise ToolExecutionError(f"playerctl: {message}")
    return out.strip()


async def _osascript(script: str) -> str:
    if not which("osascript"):
        raise ToolExecutionError("osascript is unavailable")
    code, out, err = await _run("osascript", "-e", script)
    if code != 0:
        raise ToolExecutionError(f"AppleScript failed: {err.strip()}")
    return out.strip()


class PlaybackTool(Tool):
    name = "playback"
    description = (
        "Control whatever is currently playing: play, pause, toggle, next, "
        "previous or stop."
    )
    permissions = frozenset({Permission.MEDIA_CONTROL})
    risk = RiskLevel.LOW
    parallel_safe = False
    examples = ("pause the music", "skip this song", "next track")

    class Args(ToolArgs):
        action: Literal["play", "pause", "toggle", "next", "previous", "stop"]

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        system = platform_name()
        if system == "linux":
            command = {
                "play": "play", "pause": "pause", "toggle": "play-pause",
                "next": "next", "previous": "previous", "stop": "stop",
            }[args.action]
            await _playerctl(command)
            return f"Playback: {args.action}."

        if system == "macos":
            mapping = {
                "play": "play", "pause": "pause", "toggle": "playpause",
                "next": "next track", "previous": "previous track", "stop": "stop",
            }
            await _osascript(f'tell application "Music" to {mapping[args.action]}')
            return f"Playback: {args.action}."

        # Windows: synthesise the media keys.
        try:
            import pyautogui  # noqa: PLC0415

            key = {
                "play": "playpause", "pause": "playpause", "toggle": "playpause",
                "next": "nexttrack", "previous": "prevtrack", "stop": "stop",
            }[args.action]
            await asyncio.to_thread(pyautogui.press, key)
            return f"Playback: {args.action}."
        except ImportError as exc:
            raise ToolExecutionError(
                "media control on Windows needs pyautogui: pip install 'glaze-agent[desktop]'"
            ) from exc


class NowPlayingTool(Tool):
    name = "now_playing"
    description = "What is currently playing: title, artist and player state."
    permissions = frozenset({Permission.MEDIA_CONTROL})
    risk = RiskLevel.SAFE
    examples = ("what song is this?", "what's playing?")

    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> dict[str, Any]:
        system = platform_name()
        if system == "linux":
            try:
                metadata = await _playerctl(
                    "metadata", "--format",
                    "{{artist}}\t{{title}}\t{{album}}\t{{status}}\t{{playerName}}",
                )
            except ToolExecutionError:
                return {"playing": False, "summary": "Nothing is playing."}
            artist, title, album, status, player = (metadata.split("\t") + [""] * 5)[:5]
            return {
                "playing": status.lower() == "playing",
                "title": title,
                "artist": artist,
                "album": album,
                "player": player,
                "status": status,
                "summary": f"{title} — {artist}" + (f" ({status.lower()})" if status else ""),
            }

        if system == "macos":
            script = (
                'tell application "Music" to if it is running then '
                'return (get name of current track) & "\t" & (get artist of current track) '
                '& "\t" & (player state as string)'
            )
            try:
                output = await _osascript(script)
            except ToolExecutionError:
                return {"playing": False, "summary": "Nothing is playing."}
            title, artist, state = (output.split("\t") + [""] * 3)[:3]
            return {
                "playing": "playing" in state.lower(),
                "title": title,
                "artist": artist,
                "summary": f"{title} — {artist}",
            }

        return {
            "playing": False,
            "summary": "Reading now-playing metadata is not supported on this platform.",
        }


class VolumeTool(Tool):
    name = "volume"
    description = "Get or set the system output volume (0-100), or mute it."
    permissions = frozenset({Permission.MEDIA_CONTROL})
    risk = RiskLevel.LOW
    parallel_safe = False
    examples = ("turn the volume down", "set volume to 30%", "mute")

    class Args(ToolArgs):
        level: int | None = Field(default=None, ge=0, le=100, description="Target volume.")
        change: int | None = Field(
            default=None, ge=-100, le=100, description="Relative change, e.g. -10."
        )
        mute: bool | None = Field(default=None, description="Mute or unmute.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        system = platform_name()
        if system == "linux":
            return await self._linux(args)
        if system == "macos":
            return await self._macos(args)
        raise ToolExecutionError("volume control is not implemented for this platform")

    async def _linux(self, args: Args) -> dict[str, Any]:
        sink = "@DEFAULT_SINK@"
        if which("wpctl"):
            if args.mute is not None:
                await _run("wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", "1" if args.mute else "0")
            elif args.level is not None:
                await _run("wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", f"{args.level / 100:.2f}")
            elif args.change is not None:
                direction = "+" if args.change > 0 else "-"
                await _run(
                    "wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@",
                    f"{abs(args.change) / 100:.2f}{direction}",
                )
            _code, out, _err = await _run("wpctl", "get-volume", "@DEFAULT_AUDIO_SINK@")
            match = re.search(r"([\d.]+)", out)
            level = int(float(match.group(1)) * 100) if match else None
            return {"volume": level, "muted": "MUTED" in out, "summary": f"Volume is {level}%."}

        if which("pactl"):
            if args.mute is not None:
                await _run("pactl", "set-sink-mute", sink, "1" if args.mute else "0")
            elif args.level is not None:
                await _run("pactl", "set-sink-volume", sink, f"{args.level}%")
            elif args.change is not None:
                await _run("pactl", "set-sink-volume", sink, f"{args.change:+d}%")
            _code, out, _err = await _run("pactl", "get-sink-volume", sink)
            match = re.search(r"(\d+)%", out)
            level = int(match.group(1)) if match else None
            return {"volume": level, "summary": f"Volume is {level}%."}

        if which("amixer"):
            if args.mute is not None:
                await _run("amixer", "-q", "set", "Master", "mute" if args.mute else "unmute")
            elif args.level is not None:
                await _run("amixer", "-q", "set", "Master", f"{args.level}%")
            elif args.change is not None:
                await _run(
                    "amixer", "-q", "set", "Master",
                    f"{abs(args.change)}%{'+' if args.change > 0 else '-'}",
                )
            _code, out, _err = await _run("amixer", "get", "Master")
            match = re.search(r"\[(\d+)%\]", out)
            level = int(match.group(1)) if match else None
            return {"volume": level, "summary": f"Volume is {level}%."}

        raise ToolExecutionError("no volume backend found (install wireplumber, pulseaudio or alsa)")

    async def _macos(self, args: Args) -> dict[str, Any]:
        if args.mute is not None:
            await _osascript(f"set volume {'with' if args.mute else 'without'} output muted")
        elif args.level is not None:
            await _osascript(f"set volume output volume {args.level}")
        elif args.change is not None:
            current = int(await _osascript("output volume of (get volume settings)"))
            await _osascript(f"set volume output volume {max(0, min(100, current + args.change))}")
        level = int(await _osascript("output volume of (get volume settings)"))
        return {"volume": level, "summary": f"Volume is {level}%."}


class MediaSkill(Skill):
    """Control whatever is playing."""

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="media",
            description="Play/pause/skip the active media player and control system volume.",
            version="1.0.0",
            permissions=frozenset({Permission.MEDIA_CONTROL}),
            examples=("pause the music", "what's playing?", "turn it down a bit"),
            tags=("media", "desktop"),
            builtin=True,
        )

    def build_tools(self) -> Sequence[Tool]:
        return [PlaybackTool(), NowPlayingTool(), VolumeTool()]

    async def health(self) -> tuple[bool, str]:
        system = platform_name()
        if system == "linux":
            backends = [b for b in ("playerctl", "wpctl", "pactl", "amixer") if which(b)]
            if backends:
                return True, f"backends: {', '.join(backends)}"
            return False, "no media backend (install playerctl and pulseaudio/pipewire)"
        if system == "macos":
            return True, "osascript"
        return True, "media keys via pyautogui"


SKILL = MediaSkill()

__all__ = ["SKILL", "MediaSkill"]
