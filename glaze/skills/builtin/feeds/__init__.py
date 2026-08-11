"""RSS and Atom feeds — news, releases and blogs, without a browser.

Parsed with the standard library's XML parser rather than ``feedparser``, so
this works on a bare install. Both RSS 2.0 and Atom are handled, since real
subscription lists contain both.

Feeds are untrusted remote XML and the stdlib parser is vulnerable to
entity-expansion attacks, so ``defusedxml`` is used when installed. Without it,
any document declaring a DTD or entities is refused outright — real feeds never
need one, so the restriction costs nothing and closes the hole.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any
from xml.etree import ElementTree

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.http import HttpClient
from glaze.core.optional import have
from glaze.core.types import Permission, RiskLevel
from glaze.core.utils.asyncio_utils import gather_limited, to_thread
from glaze.core.utils.text import html_to_text, truncate
from glaze.skills.base import Skill, SkillManifest
from glaze.skills.builtin._store import JsonStore, resolve_store_path
from glaze.skills.context import SkillContext
from glaze.tools.base import Tool, ToolArgs, ToolContext

NAMESPACES = {
    "atom": "http://www.w3.org/2005/Atom",
    "content": "http://purl.org/rss/1.0/modules/content/",
    "dc": "http://purl.org/dc/elements/1.1/",
}


#: A DOCTYPE is the entry point for entity-expansion attacks ("billion laughs").
#: Real feeds never need one, so refusing them costs nothing and closes the hole
#: that the stdlib parser leaves open.
_DOCTYPE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)


def _parse_feed(xml: str) -> dict[str, Any]:
    """Parse RSS 2.0 or Atom into a common shape."""
    if not have("defusedxml") and _DOCTYPE.search(xml[:8192]):
        raise ToolExecutionError(
            "this feed declares a DTD or entities, which Glaze refuses to parse "
            "(entity expansion is a denial-of-service vector). Install defusedxml "
            "to handle such documents safely."
        )
    try:
        if have("defusedxml"):
            from defusedxml.ElementTree import fromstring  # noqa: PLC0415

            root = fromstring(xml)
        else:
            root = ElementTree.fromstring(xml)
    except ElementTree.ParseError as exc:
        raise ToolExecutionError(f"the feed is not valid XML: {exc}") from exc
    except ValueError as exc:  # defusedxml raises this family for unsafe documents
        raise ToolExecutionError(f"refused to parse an unsafe feed document: {exc}") from exc

    channel = root.find("channel")
    if channel is not None:  # RSS 2.0
        return {
            "title": _text(channel, "title"),
            "description": _text(channel, "description"),
            "link": _text(channel, "link"),
            "entries": [_rss_entry(item) for item in channel.findall("item")],
        }
    if root.tag.endswith("feed"):  # Atom
        return {
            "title": _text(root, "atom:title"),
            "description": _text(root, "atom:subtitle"),
            "link": _atom_link(root),
            "entries": [_atom_entry(entry) for entry in root.findall("atom:entry", NAMESPACES)],
        }
    raise ToolExecutionError("that document is neither RSS nor Atom")


def _text(node: Any, path: str) -> str:
    found = node.find(path, NAMESPACES) if ":" in path else node.find(path)
    return (found.text or "").strip() if found is not None and found.text else ""


def _rss_entry(item: Any) -> dict[str, Any]:
    body = _text(item, "content:encoded") or _text(item, "description")
    return {
        "title": _text(item, "title") or "(untitled)",
        "link": _text(item, "link"),
        "published": _text(item, "pubDate"),
        "author": _text(item, "author") or _text(item, "dc:creator"),
        "summary": truncate(html_to_text(body), 800),
        "categories": [c.text for c in item.findall("category") if c.text],
    }


def _atom_entry(entry: Any) -> dict[str, Any]:
    body = _text(entry, "atom:content") or _text(entry, "atom:summary")
    author = entry.find("atom:author/atom:name", NAMESPACES)
    return {
        "title": _text(entry, "atom:title") or "(untitled)",
        "link": _atom_link(entry),
        "published": _text(entry, "atom:published") or _text(entry, "atom:updated"),
        "author": (author.text or "").strip() if author is not None else "",
        "summary": truncate(html_to_text(body), 800),
        "categories": [
            c.get("term", "") for c in entry.findall("atom:category", NAMESPACES) if c.get("term")
        ],
    }


def _atom_link(node: Any) -> str:
    for link in node.findall("atom:link", NAMESPACES):
        if link.get("rel") in (None, "alternate"):
            return link.get("href", "")
    return ""


class FetchFeedTool(Tool):
    name = "fetch"
    description = (
        "Read an RSS or Atom feed and return its recent entries with titles, "
        "links and summaries."
    )
    permissions = frozenset({Permission.NETWORK})
    risk = RiskLevel.SAFE
    tags = ("news", "network")
    examples = ("what's new on this blog?", "check the release feed")

    class Args(ToolArgs):
        url: str
        limit: int = Field(default=10, ge=1, le=100)

    args_model = Args

    def __init__(self, http: Any) -> None:
        super().__init__()
        self._http = http

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        url = args.url if args.url.startswith(("http://", "https://")) else f"https://{args.url}"
        response = await self._http.get(url, timeout=25)
        if not response.ok:
            raise ToolExecutionError(f"could not fetch {url} (HTTP {response.status})")

        feed = await to_thread(_parse_feed, response.text)
        entries = feed["entries"][: args.limit]
        return {
            "feed": feed["title"],
            "link": feed["link"],
            "count": len(entries),
            "total_available": len(feed["entries"]),
            "entries": entries,
            "summary": f"{feed['title']} — {len(entries)} recent entries\n\n"
            + "\n".join(
                f"• {e['title']}"
                + (f"  ({e['published'][:16]})" if e["published"] else "")
                + (f"\n  {e['link']}" if e["link"] else "")
                for e in entries
            ),
        }


class SubscribeTool(Tool):
    name = "subscribe"
    description = "Save a feed so it can be checked later by name."
    permissions = frozenset({Permission.NETWORK, Permission.NOTES})
    risk = RiskLevel.LOW
    tags = ("news",)

    class Args(ToolArgs):
        url: str
        name: str | None = Field(default=None, description="Defaults to the feed's own title.")

    args_model = Args

    def __init__(self, http: Any, store: JsonStore) -> None:
        super().__init__()
        self._http = http
        self._store = store

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        url = args.url if args.url.startswith(("http://", "https://")) else f"https://{args.url}"
        response = await self._http.get(url, timeout=25)
        if not response.ok:
            raise ToolExecutionError(f"could not fetch {url} (HTTP {response.status})")
        feed = await to_thread(_parse_feed, response.text)

        existing = await self._store.find(url=url)
        if existing:
            return {**existing[0], "summary": f"Already subscribed to {existing[0]['name']}."}

        record = await self._store.add(
            {"name": args.name or feed["title"] or url, "url": url, "link": feed["link"]}
        )
        return {**record, "summary": f"Subscribed to {record['name']}."}


class ListSubscriptionsTool(Tool):
    name = "subscriptions"
    description = "List saved feed subscriptions."
    risk = RiskLevel.SAFE
    tags = ("news",)

    args_model = ToolArgs

    def __init__(self, store: JsonStore) -> None:
        super().__init__()
        self._store = store

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> dict[str, Any]:
        feeds = await self._store.all()
        return {
            "count": len(feeds),
            "feeds": feeds,
            "summary": "\n".join(f"{f['name']}  ({f['url']})" for f in feeds)
            or "No subscriptions yet — use feeds.subscribe.",
        }


class UnsubscribeTool(Tool):
    name = "unsubscribe"
    description = "Remove a saved feed subscription by its name or URL."
    permissions = frozenset({Permission.NOTES})
    risk = RiskLevel.LOW
    tags = ("news",)

    class Args(ToolArgs):
        name_or_url: str

    args_model = Args

    def __init__(self, store: JsonStore) -> None:
        super().__init__()
        self._store = store

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        needle = args.name_or_url.lower().strip()
        for feed in await self._store.all():
            if needle in feed["name"].lower() or needle in feed["url"].lower():
                await self._store.delete(feed["id"])
                return f"Unsubscribed from {feed['name']}."
        raise ToolExecutionError(f"no subscription matching {args.name_or_url!r}")


class CheckFeedsTool(Tool):
    name = "check"
    description = (
        "Fetch every subscribed feed and return the newest entries across all of "
        "them — a one-call news digest."
    )
    permissions = frozenset({Permission.NETWORK})
    risk = RiskLevel.SAFE
    timeout = 120.0
    tags = ("news",)
    examples = ("any news?", "what's new in my feeds?")

    class Args(ToolArgs):
        per_feed: int = Field(default=3, ge=1, le=20)

    args_model = Args

    def __init__(self, http: Any, store: JsonStore) -> None:
        super().__init__()
        self._http = http
        self._store = store

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        feeds = await self._store.all()
        if not feeds:
            return {
                "count": 0,
                "entries": [],
                "summary": "No subscriptions yet — use feeds.subscribe to add one.",
            }

        async def _one(feed: dict[str, Any]) -> dict[str, Any]:
            try:
                response = await self._http.get(feed["url"], timeout=20)
                if not response.ok:
                    return {"name": feed["name"], "error": f"HTTP {response.status}", "entries": []}
                parsed = await to_thread(_parse_feed, response.text)
                return {
                    "name": feed["name"],
                    "entries": parsed["entries"][: args.per_feed],
                    "error": None,
                }
            except Exception as exc:  # noqa: BLE001 - one bad feed must not fail the digest
                return {"name": feed["name"], "error": str(exc)[:120], "entries": []}

        results = await gather_limited([_one(f) for f in feeds], limit=6)
        sections, failures, total = [], [], 0
        for result in results:
            if isinstance(result, BaseException):
                continue
            if result["error"]:
                failures.append(f"{result['name']}: {result['error']}")
                continue
            total += len(result["entries"])
            if result["entries"]:
                sections.append(
                    f"{result['name']}\n"
                    + "\n".join(f"  • {e['title']}" for e in result["entries"])
                )

        return {
            "feeds_checked": len(feeds),
            "entries": total,
            "sections": [r for r in results if not isinstance(r, BaseException)],
            "failures": failures,
            "summary": "\n\n".join(sections)
            + ("\n\nCould not reach: " + "; ".join(failures) if failures else ""),
        }


class FeedsSkill(Skill):
    """Follow feeds without a reader app."""

    def __init__(self) -> None:
        super().__init__()
        self._http: Any = None
        self._store: JsonStore | None = None
        self._owns_http = False

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="feeds",
            description="Read RSS and Atom feeds, manage subscriptions and get a "
            "digest of what is new.",
            version="1.0.0",
            permissions=frozenset({Permission.NETWORK, Permission.NOTES}),
            examples=(
                "what's new on this blog?",
                "subscribe to this release feed",
                "any news in my feeds?",
            ),
            tags=("news", "network"),
            builtin=True,
        )

    async def setup(self, ctx: SkillContext) -> None:
        await super().setup(ctx)
        self._http = ctx.http or HttpClient(timeout=30)
        self._owns_http = ctx.http is None
        self._store = JsonStore(resolve_store_path(ctx, self.settings, "feeds.json"), prefix="feed")

    def build_tools(self) -> Sequence[Tool]:
        assert self._store is not None  # noqa: S101
        return [
            FetchFeedTool(self._http),
            CheckFeedsTool(self._http, self._store),
            SubscribeTool(self._http, self._store),
            ListSubscriptionsTool(self._store),
            UnsubscribeTool(self._store),
        ]

    async def teardown(self) -> None:
        if self._owns_http and self._http is not None:
            await self._http.aclose()

    async def health(self) -> tuple[bool, str]:
        parser = "defusedxml" if have("defusedxml") else "stdlib (entities refused)"
        return True, f"XML parser: {parser}"


SKILL = FeedsSkill()

__all__ = ["SKILL", "FeedsSkill"]
