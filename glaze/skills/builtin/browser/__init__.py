"""Web access: search, fetch, summarise, download, open in the real browser.

Search uses DuckDuckGo's HTML endpoint (no API key, no tracking cookie); page
extraction prefers ``beautifulsoup4`` when installed and falls back to Glaze's
own dependency-free HTML reducer.  Summarisation goes through the configured
LLM, so it costs a model call and says so.
"""

from __future__ import annotations

import html
import re
import webbrowser
from collections.abc import Sequence
from typing import Any
from urllib.parse import quote_plus, urlparse

from pydantic import Field

from glaze.core.errors import ToolExecutionError
from glaze.core.http import HttpClient
from glaze.core.optional import have
from glaze.core.types import Permission, RiskLevel
from glaze.core.utils.asyncio_utils import to_thread
from glaze.core.utils.text import html_to_text, truncate
from glaze.llm.base import ChatMessage
from glaze.skills.base import Skill, SkillManifest
from glaze.skills.context import SkillContext
from glaze.tools.base import Tool, ToolArgs, ToolContext

SEARCH_URL = "https://html.duckduckgo.com/html/"
BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/125.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

_RESULT_PATTERN = re.compile(
    r'<a[^>]+class="result__a"[^>]+href="(?P<url>[^"]+)"[^>]*>(?P<title>.*?)</a>'
    r'(?:.*?<a[^>]+class="result__snippet"[^>]*>(?P<snippet>.*?)</a>)?',
    re.DOTALL,
)


def _clean(fragment: str | None) -> str:
    if not fragment:
        return ""
    return html.unescape(re.sub(r"<[^>]+>", "", fragment)).strip()


class WebSearchTool(Tool):
    name = "search"
    description = (
        "Search the web and return titles, URLs and snippets. "
        "Use this for anything time-sensitive or outside your knowledge."
    )
    permissions = frozenset({Permission.NETWORK})
    risk = RiskLevel.SAFE
    examples = ("search for the python 3.13 release notes",)

    class Args(ToolArgs):
        query: str
        max_results: int = Field(default=6, ge=1, le=20)

    args_model = Args

    def __init__(self, http: Any) -> None:
        super().__init__()
        self._http = http

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        response = await self._http.post(
            SEARCH_URL,
            data=f"q={quote_plus(args.query)}",
            headers={**BROWSER_HEADERS, "Content-Type": "application/x-www-form-urlencoded"},
            timeout=20,
        )
        if not response.ok:
            raise ToolExecutionError(f"search failed with HTTP {response.status}")

        results: list[dict[str, str]] = []
        for match in _RESULT_PATTERN.finditer(response.text):
            url = html.unescape(match.group("url"))
            # DuckDuckGo wraps results in a redirect; unwrap to the real target.
            if "uddg=" in url:
                from urllib.parse import parse_qs, unquote

                wrapped = parse_qs(urlparse(url).query).get("uddg")
                if wrapped:
                    url = unquote(wrapped[0])
            results.append(
                {
                    "title": _clean(match.group("title")),
                    "url": url,
                    "snippet": _clean(match.group("snippet"))[:300],
                }
            )
            if len(results) >= args.max_results:
                break

        if not results:
            return {
                "query": args.query,
                "results": [],
                "summary": "No results (the search endpoint may have changed its markup).",
            }
        lines = [f"{i}. {r['title']} — {r['url']}\n   {r['snippet']}" for i, r in enumerate(results, 1)]
        return {"query": args.query, "count": len(results), "results": results, "summary": "\n".join(lines)}


class FetchPageTool(Tool):
    name = "fetch"
    description = "Fetch a URL and return its readable text content."
    permissions = frozenset({Permission.NETWORK})
    risk = RiskLevel.SAFE

    class Args(ToolArgs):
        url: str
        max_chars: int = Field(default=12000, ge=500, le=200000)

    args_model = Args

    def __init__(self, http: Any) -> None:
        super().__init__()
        self._http = http

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        url = _normalise_url(args.url)
        response = await self._http.get(url, headers=BROWSER_HEADERS, timeout=30)
        if not response.ok:
            raise ToolExecutionError(f"fetching {url} failed with HTTP {response.status}")

        content_type = response.headers.get("content-type", "")
        if "html" not in content_type and "text" not in content_type and "json" not in content_type:
            return {
                "url": url,
                "content_type": content_type,
                "summary": f"{url} is {content_type}, not a readable page "
                f"({len(response.content)} bytes). Use browser.download to save it.",
            }

        text, title = await to_thread(_extract_readable, response.text)
        return {
            "url": url,
            "title": title,
            "content": truncate(text, args.max_chars),
            "length": len(text),
            "truncated": len(text) > args.max_chars,
        }


class SummarisePageTool(Tool):
    name = "summarise"
    description = (
        "Fetch a page and summarise it with the language model. "
        "Costs one model call — prefer browser.fetch when you need the raw text."
    )
    permissions = frozenset({Permission.NETWORK})
    risk = RiskLevel.SAFE
    examples = ("summarise this article for me",)

    class Args(ToolArgs):
        url: str
        focus: str | None = Field(
            default=None, description="What to pay attention to, e.g. 'the pricing section'."
        )

    args_model = Args

    def __init__(self, http: Any) -> None:
        super().__init__()
        self._http = http

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        if ctx.llm is None:
            raise ToolExecutionError("no language model is configured for summarisation")
        url = _normalise_url(args.url)
        response = await self._http.get(url, headers=BROWSER_HEADERS, timeout=30)
        response.raise_for_status()
        text, title = await to_thread(_extract_readable, response.text)
        if not text.strip():
            raise ToolExecutionError(f"no readable text found at {url}")

        instruction = (
            "Summarise the following web page in 5-8 bullet points. "
            "Be specific: keep names, numbers and dates."
        )
        if args.focus:
            instruction += f" Focus on: {args.focus}."
        completion = await ctx.llm.complete(
            [
                ChatMessage.system(instruction),
                ChatMessage.user(f"URL: {url}\nTitle: {title}\n\n{truncate(text, 24000)}"),
            ],
            role="summarizer",
            temperature=0.2,
        )
        return {"url": url, "title": title, "summary": completion.text}


class OpenUrlTool(Tool):
    name = "open"
    description = "Open a URL in the user's default web browser."
    permissions = frozenset({Permission.APP_CONTROL})
    risk = RiskLevel.MEDIUM
    parallel_safe = False

    class Args(ToolArgs):
        url: str

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        url = _normalise_url(args.url)
        opened = await to_thread(webbrowser.open, url)
        if not opened:
            raise ToolExecutionError(f"could not open a browser for {url}")
        return f"Opened {url} in the default browser."


class DownloadTool(Tool):
    name = "download"
    description = "Download a file from a URL to disk."
    permissions = frozenset({Permission.NETWORK, Permission.FILESYSTEM_WRITE})
    risk = RiskLevel.MEDIUM

    class Args(ToolArgs):
        url: str
        destination: str = Field(description="Where to save the file.")

    args_model = Args

    def __init__(self, http: Any) -> None:
        super().__init__()
        self._http = http

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        url = _normalise_url(args.url)
        target = ctx.resolve_path(args.destination)
        if target.is_dir():
            name = urlparse(url).path.rsplit("/", 1)[-1] or "download"
            target = target / name
        size = await self._http.download(url, str(target), headers=BROWSER_HEADERS, timeout=120)
        from glaze.core.utils.timing import humanize_bytes

        return {
            "url": url,
            "path": str(target),
            "bytes": size,
            "summary": f"Downloaded {humanize_bytes(size)} to {target}.",
        }


def _normalise_url(url: str) -> str:
    candidate = url.strip()
    if not candidate:
        raise ToolExecutionError("empty URL")
    if not candidate.startswith(("http://", "https://")):
        candidate = "https://" + candidate
    parsed = urlparse(candidate)
    if not parsed.netloc:
        raise ToolExecutionError(f"{url!r} is not a valid URL")
    return candidate


def _extract_readable(markup: str) -> tuple[str, str]:
    """Return ``(text, title)``, preferring BeautifulSoup when available."""
    title_match = re.search(r"<title[^>]*>(.*?)</title>", markup, re.DOTALL | re.IGNORECASE)
    title = _clean(title_match.group(1)) if title_match else ""

    if have("bs4"):
        from bs4 import BeautifulSoup  # noqa: PLC0415

        soup = BeautifulSoup(markup, "html.parser")
        for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "aside"]):
            tag.decompose()
        if soup.title and soup.title.string:
            title = soup.title.string.strip()
        main = soup.find("main") or soup.find("article") or soup.body or soup
        text = main.get_text("\n", strip=True)
        return re.sub(r"\n{3,}", "\n\n", text), title

    return html_to_text(markup), title


class BrowserSkill(Skill):
    """Read the web."""

    def __init__(self) -> None:
        super().__init__()
        self._http: Any = None
        self._owns_http = False

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="browser",
            description="Search the web, read and summarise pages, download files, open URLs.",
            version="1.0.0",
            permissions=frozenset(
                {Permission.NETWORK, Permission.FILESYSTEM_WRITE, Permission.APP_CONTROL}
            ),
            examples=(
                "search for today's football results",
                "summarise this article",
                "download that PDF to my desktop",
            ),
            tags=("network",),
            builtin=True,
        )

    async def setup(self, ctx: SkillContext) -> None:
        await super().setup(ctx)
        self._http = ctx.http or HttpClient(timeout=30)
        self._owns_http = ctx.http is None

    def build_tools(self) -> Sequence[Tool]:
        return [
            WebSearchTool(self._http),
            FetchPageTool(self._http),
            SummarisePageTool(self._http),
            DownloadTool(self._http),
            OpenUrlTool(),
        ]

    async def teardown(self) -> None:
        if self._owns_http and self._http is not None:
            await self._http.aclose()


SKILL = BrowserSkill()

__all__ = ["SKILL", "BrowserSkill"]
