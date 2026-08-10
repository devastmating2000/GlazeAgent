"""Spotify Web API control.

Needs OAuth credentials in ``skills.settings.spotify`` (client id, secret and a
refresh token).  Without them the skill still loads, marks itself unavailable
and each tool explains exactly what is missing — a half-configured integration
should tell you what to do, not disappear.

For simple play/pause on whatever is running, :mod:`glaze.skills.builtin.media`
needs no credentials at all.
"""

from __future__ import annotations

import base64
import time
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.http import HttpClient
from glaze.core.types import Permission, RiskLevel
from glaze.skills.base import Skill, SkillManifest
from glaze.skills.context import SkillContext
from glaze.tools.base import Tool, ToolArgs, ToolContext

API = "https://api.spotify.com/v1"
TOKEN_URL = "https://accounts.spotify.com/api/token"

SETUP_HINT = (
    "Spotify is not configured. Add to your config:\n"
    "  skills.settings.spotify.client_id, .client_secret and .refresh_token\n"
    "Create an app at https://developer.spotify.com/dashboard and authorise it "
    "with the scopes: user-read-playback-state, user-modify-playback-state, "
    "playlist-read-private."
)


class SpotifyClient:
    """Minimal Web API client with refresh-token auth and token caching."""

    def __init__(self, settings: dict[str, Any], http: Any) -> None:
        self.client_id = settings.get("client_id")
        self.client_secret = settings.get("client_secret")
        self.refresh_token = settings.get("refresh_token")
        self._http = http
        self._token: str | None = None
        self._expires_at = 0.0

    @property
    def configured(self) -> bool:
        return bool(self.client_id and self.client_secret and self.refresh_token)

    async def token(self) -> str:
        if not self.configured:
            raise ToolExecutionError(SETUP_HINT)
        if self._token and time.time() < self._expires_at - 60:
            return self._token
        basic = base64.b64encode(f"{self.client_id}:{self.client_secret}".encode()).decode()
        response = await self._http.post(
            TOKEN_URL,
            data=f"grant_type=refresh_token&refresh_token={self.refresh_token}",
            headers={
                "Authorization": f"Basic {basic}",
                "Content-Type": "application/x-www-form-urlencoded",
            },
        )
        if not response.ok:
            raise ToolExecutionError(
                f"Spotify token refresh failed ({response.status}). "
                "Check client_id/client_secret/refresh_token."
            )
        payload = response.json()
        self._token = payload["access_token"]
        self._expires_at = time.time() + int(payload.get("expires_in", 3600))
        from glaze.safety.redaction import register_secret

        register_secret(self._token)
        return self._token

    async def request(self, method: str, path: str, **kwargs: Any) -> Any:
        token = await self.token()
        response = await self._http.request(
            method,
            f"{API}{path}",
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            **kwargs,
        )
        if response.status == 204:
            return None
        if response.status == 404:
            raise ToolExecutionError(
                "no active Spotify device. Start playback on a device first, or pass device_id."
            )
        if response.status == 403:
            raise ToolExecutionError(
                "Spotify refused the request — this usually means a missing OAuth scope "
                "or a non-Premium account."
            )
        if not response.ok:
            raise ToolExecutionError(f"Spotify API error {response.status}: {response.text[:200]}")
        return response.json() if response.content else None


class _SpotifyTool(Tool):
    permissions = frozenset({Permission.MEDIA_CONTROL, Permission.NETWORK})

    def __init__(self, client: SpotifyClient) -> None:
        super().__init__()
        self.client = client


class SpotifyPlaybackTool(_SpotifyTool):
    name = "playback"
    description = "Play, pause, skip or go back on Spotify."
    risk = RiskLevel.LOW
    parallel_safe = False

    class Args(ToolArgs):
        action: Literal["play", "pause", "next", "previous"]
        device_id: str | None = None

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        query = {"device_id": args.device_id} if args.device_id else None
        if args.action == "play":
            await self.client.request("PUT", "/me/player/play", params=query)
        elif args.action == "pause":
            await self.client.request("PUT", "/me/player/pause", params=query)
        elif args.action == "next":
            await self.client.request("POST", "/me/player/next", params=query)
        else:
            await self.client.request("POST", "/me/player/previous", params=query)
        return f"Spotify: {args.action}."


class SpotifyNowPlayingTool(_SpotifyTool):
    name = "now_playing"
    description = "The track Spotify is currently playing."
    risk = RiskLevel.SAFE

    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> dict[str, Any]:
        data = await self.client.request("GET", "/me/player/currently-playing")
        if not data or not data.get("item"):
            return {"playing": False, "summary": "Nothing is playing on Spotify."}
        item = data["item"]
        artists = ", ".join(a["name"] for a in item.get("artists", []))
        return {
            "playing": bool(data.get("is_playing")),
            "title": item.get("name"),
            "artist": artists,
            "album": (item.get("album") or {}).get("name"),
            "uri": item.get("uri"),
            "progress_ms": data.get("progress_ms"),
            "duration_ms": item.get("duration_ms"),
            "summary": f"{item.get('name')} — {artists}",
        }


class SpotifySearchTool(_SpotifyTool):
    name = "search"
    description = "Search Spotify for tracks, albums, artists or playlists."
    risk = RiskLevel.SAFE
    examples = ("find that song by Fleetwood Mac",)

    class Args(ToolArgs):
        query: str
        type: Literal["track", "album", "artist", "playlist"] = "track"
        limit: int = Field(default=5, ge=1, le=20)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        data = await self.client.request(
            "GET", "/search", params={"q": args.query, "type": args.type, "limit": args.limit}
        )
        items = (data or {}).get(f"{args.type}s", {}).get("items", [])
        results = []
        for item in items:
            if not item:
                continue
            artists = ", ".join(a["name"] for a in item.get("artists", []))
            results.append(
                {
                    "name": item.get("name"),
                    "artist": artists,
                    "uri": item.get("uri"),
                    "id": item.get("id"),
                }
            )
        return {
            "query": args.query,
            "results": results,
            "summary": "\n".join(
                f"{i}. {r['name']}" + (f" — {r['artist']}" if r["artist"] else "")
                for i, r in enumerate(results, 1)
            )
            or "No results.",
        }


class SpotifyPlayTool(_SpotifyTool):
    name = "play"
    description = (
        "Search for something and start playing it. The natural way to handle "
        "'play <anything>' in one step."
    )
    risk = RiskLevel.LOW
    parallel_safe = False
    examples = ("play Rumours by Fleetwood Mac", "play my discover weekly")

    class Args(ToolArgs):
        query: str = Field(description="Track, album, artist or playlist to play.")
        type: Literal["track", "album", "artist", "playlist"] = "track"
        device_id: str | None = None

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        data = await self.client.request(
            "GET", "/search", params={"q": args.query, "type": args.type, "limit": 1}
        )
        items = (data or {}).get(f"{args.type}s", {}).get("items", [])
        if not items or not items[0]:
            raise ToolExecutionError(f"nothing on Spotify matches {args.query!r}")
        item = items[0]
        uri = item["uri"]
        body = {"uris": [uri]} if args.type == "track" else {"context_uri": uri}
        await self.client.request(
            "PUT",
            "/me/player/play",
            json=body,
            params={"device_id": args.device_id} if args.device_id else None,
        )
        artists = ", ".join(a["name"] for a in item.get("artists", []))
        return {
            "playing": item.get("name"),
            "artist": artists,
            "uri": uri,
            "summary": f"Playing {item.get('name')}" + (f" by {artists}" if artists else "") + ".",
        }


class SpotifyVolumeTool(_SpotifyTool):
    name = "volume"
    description = "Set Spotify's playback volume (0-100). Requires Premium."
    risk = RiskLevel.LOW
    parallel_safe = False

    class Args(ToolArgs):
        level: int = Field(ge=0, le=100)
        device_id: str | None = None

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        params: dict[str, Any] = {"volume_percent": args.level}
        if args.device_id:
            params["device_id"] = args.device_id
        await self.client.request("PUT", "/me/player/volume", params=params)
        return f"Spotify volume set to {args.level}%."


class SpotifyPlaylistsTool(_SpotifyTool):
    name = "playlists"
    description = "List the user's playlists."
    risk = RiskLevel.SAFE

    class Args(ToolArgs):
        limit: int = Field(default=20, ge=1, le=50)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        data = await self.client.request("GET", "/me/playlists", params={"limit": args.limit})
        playlists = [
            {
                "name": p.get("name"),
                "tracks": (p.get("tracks") or {}).get("total", 0),
                "uri": p.get("uri"),
            }
            for p in (data or {}).get("items", [])
        ]
        return {
            "count": len(playlists),
            "playlists": playlists,
            "summary": "\n".join(f"• {p['name']} ({p['tracks']} tracks)" for p in playlists),
        }


class SpotifyDevicesTool(_SpotifyTool):
    name = "devices"
    description = "List devices Spotify can play on."
    risk = RiskLevel.SAFE

    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> dict[str, Any]:
        data = await self.client.request("GET", "/me/player/devices")
        devices = [
            {
                "id": d.get("id"),
                "name": d.get("name"),
                "type": d.get("type"),
                "active": d.get("is_active"),
                "volume": d.get("volume_percent"),
            }
            for d in (data or {}).get("devices", [])
        ]
        return {
            "count": len(devices),
            "devices": devices,
            "summary": "\n".join(
                f"• {d['name']} ({d['type']}){' — active' if d['active'] else ''}" for d in devices
            )
            or "No Spotify devices are available.",
        }


class SpotifySkill(Skill):
    """Spotify, through its own API."""

    def __init__(self) -> None:
        super().__init__()
        self._client: SpotifyClient | None = None
        self._http: Any = None
        self._owns_http = False

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="spotify",
            description="Control Spotify playback, search the catalogue and browse playlists.",
            version="1.0.0",
            permissions=frozenset({Permission.MEDIA_CONTROL, Permission.NETWORK}),
            examples=("play some jazz on Spotify", "what playlist is this from?"),
            tags=("media", "network"),
            builtin=True,
        )

    async def setup(self, ctx: SkillContext) -> None:
        await super().setup(ctx)
        self._http = ctx.http or HttpClient(timeout=20)
        self._owns_http = ctx.http is None
        self._client = SpotifyClient(self.settings, self._http)
        if not self._client.configured:
            self.mark_unavailable("credentials not configured")

    def build_tools(self) -> Sequence[Tool]:
        assert self._client is not None  # noqa: S101
        return [
            SpotifyPlayTool(self._client),
            SpotifyPlaybackTool(self._client),
            SpotifyNowPlayingTool(self._client),
            SpotifySearchTool(self._client),
            SpotifyVolumeTool(self._client),
            SpotifyPlaylistsTool(self._client),
            SpotifyDevicesTool(self._client),
        ]

    async def health(self) -> tuple[bool, str]:
        if self._client is None or not self._client.configured:
            return False, "not configured (see skills.settings.spotify)"
        return True, "credentials present"


SKILL = SpotifySkill()

__all__ = ["SKILL", "SpotifyClient", "SpotifySkill"]
