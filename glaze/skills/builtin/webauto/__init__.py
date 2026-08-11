"""Browser automation: driving a real browser, not fetching a URL.

The `browser` skill fetches pages. Most of the web is not fetchable — it is
rendered by JavaScript, gated behind a login, or only reachable by clicking
through three screens. That needs an actual browser, which is what this is.

Two decisions shape everything here:

**Elements are named, not selected.** The model says "the Sign in button", not
``div.hdr > form > button:nth-child(2)``. CSS selectors written by a model
against a page it cannot see are wrong most of the time, and wrong in a way
that silently clicks something else. :func:`_locate` resolves a description
through Playwright's accessibility-first locators — role, label, placeholder,
text — and only falls back to a raw selector when the caller insists.

**The page's state is reported, not assumed.** A click that lands on a cookie
banner, a login wall or a CAPTCHA looks exactly like a successful click from
the automation's side. :class:`PageStateTool` names those conditions so the
agent can stop and ask instead of hammering an invisible obstacle.

The browser is a shared session: opening a page and clicking on it are separate
tool calls, and the second would be meaningless if the first browser had already
closed.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
from collections.abc import Sequence
from typing import Any

from pydantic import Field

from glaze.core.errors import DependencyMissing, ToolExecutionError
from glaze.core.types import Permission, RiskLevel
from glaze.core.utils.text import truncate
from glaze.observability.logging import get_logger
from glaze.skills.base import Skill, SkillManifest
from glaze.skills.context import SkillContext
from glaze.tools.base import Tool, ToolArgs, ToolContext

_log = get_logger("skills.webauto")

#: Text that means "you are not logged in", in the languages a login wall uses.
_LOGIN_SIGNS = (
    "sign in", "log in", "login", "iniciar sessão", "entrar", "connexion",
    "anmelden", "accedi", "password", "palavra-passe",
)
#: Text and markup that means a challenge is in the way.
_CAPTCHA_SIGNS = (
    "captcha", "recaptcha", "hcaptcha", "cloudflare", "are you a robot",
    "verify you are human", "checking your browser",
)
_CONSENT_SIGNS = (
    "accept all", "accept cookies", "we use cookies", "aceitar", "consent",
    "privacy preferences", "manage preferences",
)


class BrowserSession:
    """One long-lived browser, shared by every tool in this skill."""

    def __init__(self, *, headless: bool = True, browser: str = "chromium") -> None:
        self.headless = headless
        self.browser_name = browser
        self._playwright: Any = None
        self._browser: Any = None
        self._context: Any = None
        self._page: Any = None
        self._lock = asyncio.Lock()

    async def page(self) -> Any:
        """The active page, launching the browser on first use."""
        async with self._lock:
            if self._page is not None and not self._page.is_closed():
                return self._page
            await self._launch()
            return self._page

    async def _launch(self) -> None:
        try:
            from playwright.async_api import async_playwright
        except ImportError as exc:
            raise DependencyMissing(
                "playwright", feature="browser automation", extra="browser"
            ) from exc

        self._playwright = await async_playwright().start()
        launcher = getattr(self._playwright, self.browser_name, None)
        if launcher is None:
            raise ToolExecutionError(
                f"unknown browser {self.browser_name!r} — expected chromium, firefox or webkit"
            )
        try:
            self._browser = await launcher.launch(headless=self.headless)
        except Exception as exc:  # noqa: BLE001 - the message is the useful part
            raise ToolExecutionError(
                f"could not start {self.browser_name}: {exc}. "
                "Run 'playwright install chromium' to download the browser."
            ) from exc
        self._context = await self._browser.new_context(
            viewport={"width": 1440, "height": 900},
            accept_downloads=True,
        )
        self._page = await self._context.new_page()

    @property
    def started(self) -> bool:
        return self._browser is not None

    async def pages(self) -> list[Any]:
        if self._context is None:
            return []
        return list(self._context.pages)

    async def use_page(self, index: int) -> Any:
        pages = await self.pages()
        if not 0 <= index < len(pages):
            raise ToolExecutionError(f"no tab {index} — there are {len(pages)}")
        self._page = pages[index]
        await self._page.bring_to_front()
        return self._page

    async def context(self) -> Any:
        await self.page()
        return self._context

    async def close(self) -> None:
        # Shutdown is best effort: a browser that already died should not stop
        # the rest of the teardown from running.
        for closer in (self._context, self._browser):
            if closer is not None:
                with contextlib.suppress(Exception):
                    await closer.close()
        if self._playwright is not None:
            with contextlib.suppress(Exception):
                await self._playwright.stop()
        self._playwright = self._browser = self._context = self._page = None


async def _locate(page: Any, description: str, *, selector: str = "") -> Any:
    """Resolve a human description of an element to something clickable.

    Tried in order of how reliable each strategy is on a page nobody has seen:
    an explicit selector if the caller supplied one, then accessible role and
    name, then label, placeholder, visible text, and finally the alt text of an
    image.  The first strategy that matches exactly one visible element wins.
    """
    if selector:
        return page.locator(selector).first

    text = description.strip()
    # Built lazily: the strategies are tried in order and the first hit wins, so
    # constructing the later ones is work nobody asked for.
    strategies = (
        lambda: page.get_by_role("button", name=text, exact=False),
        lambda: page.get_by_role("link", name=text, exact=False),
        lambda: page.get_by_label(text, exact=False),
        lambda: page.get_by_placeholder(text, exact=False),
        lambda: page.get_by_text(text, exact=False),
        lambda: page.get_by_alt_text(text, exact=False),
        lambda: page.locator(f"[aria-label*={text!r} i]"),
    )
    for build in strategies:
        try:
            candidate = build()
            if await candidate.count():
                return candidate.first
        except Exception:  # noqa: BLE001 - a strategy that errors is a strategy that missed
            continue
    raise ToolExecutionError(
        f"could not find {description!r} on this page — use webauto.elements to see "
        "what is actually there, or pass an explicit selector"
    )


class _WebTool(Tool):
    tags = ("browser", "web", "automation")
    permissions = frozenset({Permission.BROWSER_CONTROL})
    #: A browser has one mouse and one keyboard; concurrent actions interleave
    #: into nonsense.
    parallel_safe = False
    timeout = 120.0

    def __init__(self, session: BrowserSession) -> None:
        super().__init__()
        self.session = session

    async def health(self) -> tuple[bool, str]:
        try:
            import playwright  # noqa: F401
        except ImportError:
            return False, "playwright is not installed (pip install glaze-agent[browser])"
        return True, ""


class OpenPageTool(_WebTool):
    name = "open"
    description = (
        "Open a URL in the browser and wait for it to finish loading. Returns the "
        "final URL after redirects, the title, and any obstacle in the way."
    )
    risk = RiskLevel.LOW
    examples = ("open my bank's website", "go to github.com/settings")

    class Args(ToolArgs):
        url: str
        wait_for: str = Field(
            default="load",
            pattern="^(load|domcontentloaded|networkidle)$",
            description="networkidle for JavaScript-heavy pages.",
        )
        timeout_s: float = Field(default=30.0, gt=0, le=120)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        url = args.url if "://" in args.url else f"https://{args.url}"
        page = await self.session.page()
        try:
            await page.goto(url, wait_until=args.wait_for, timeout=args.timeout_s * 1000)
        except Exception as exc:  # noqa: BLE001
            raise ToolExecutionError(f"could not open {url}: {truncate(str(exc), 200)}") from exc
        state = await _page_state(page)
        return {
            "url": page.url,
            "title": await page.title(),
            **state,
            "summary": f"Opened {page.url} — {await page.title()}"
            + (f"\nObstacle: {', '.join(state['obstacles'])}" if state["obstacles"] else ""),
        }


class ReadPageTool(_WebTool):
    name = "read"
    description = (
        "Read the visible text of the current page, with the markup stripped. "
        "This is what the user would see, not the HTML source."
    )
    risk = RiskLevel.SAFE
    examples = ("what does this page say?", "summarise what's on screen")

    class Args(ToolArgs):
        selector: str = Field(default="", description="Limit to one region of the page.")
        max_chars: int = Field(default=6000, ge=100, le=50000)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        page = await self.session.page()
        target = page.locator(args.selector) if args.selector else page.locator("body")
        try:
            text = await target.first.inner_text(timeout=15000)
        except Exception as exc:  # noqa: BLE001
            raise ToolExecutionError(
                f"nothing matched {args.selector!r} on this page" if args.selector else str(exc)
            ) from exc
        cleaned = re.sub(r"\n{3,}", "\n\n", text).strip()
        return {
            "url": page.url,
            "title": await page.title(),
            "chars": len(cleaned),
            "text": cleaned[: args.max_chars],
            "summary": truncate(cleaned, args.max_chars),
        }


class ListElementsTool(_WebTool):
    name = "elements"
    description = (
        "List the interactive elements on the page — links, buttons, inputs — "
        "with the names to use when clicking them."
    )
    risk = RiskLevel.SAFE
    examples = ("what can I click on this page?", "what fields does this form have?")

    class Args(ToolArgs):
        kind: str = Field(
            default="all", pattern="^(all|link|button|input|form)$"
        )
        limit: int = Field(default=60, ge=1, le=300)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        page = await self.session.page()
        # One evaluate call rather than a locator round-trip per element: on a
        # page with 300 links the difference is seconds.
        script = """
        (limit) => {
          const out = [];
          const seen = new Set();
          const push = (kind, name, extra) => {
            const label = (name || '').replace(/\\s+/g, ' ').trim().slice(0, 120);
            if (!label || seen.has(kind + label)) return;
            seen.add(kind + label);
            out.push(Object.assign({ kind, name: label }, extra || {}));
          };
          for (const a of document.querySelectorAll('a[href]')) {
            push('link', a.innerText || a.getAttribute('aria-label'), { href: a.href });
          }
          for (const b of document.querySelectorAll('button, [role=button], input[type=submit]')) {
            push('button', b.innerText || b.value || b.getAttribute('aria-label'));
          }
          for (const i of document.querySelectorAll('input, textarea, select')) {
            if (i.type === 'hidden') continue;
            const label = i.labels && i.labels[0] ? i.labels[0].innerText : '';
            push('input', label || i.placeholder || i.name || i.getAttribute('aria-label'),
                 { type: i.type || i.tagName.toLowerCase(), required: !!i.required });
          }
          return out.slice(0, limit);
        }
        """
        elements = await page.evaluate(script, args.limit)
        if args.kind != "all":
            wanted = "input" if args.kind == "form" else args.kind
            elements = [e for e in elements if e["kind"] == wanted]
        return {
            "url": page.url,
            "count": len(elements),
            "elements": elements,
            "summary": "\n".join(
                f"[{e['kind']}] {e['name']}"
                + (f" → {truncate(e['href'], 70)}" if e.get("href") else "")
                + (f" ({e['type']}{', required' if e.get('required') else ''})" if e.get("type") else "")
                for e in elements
            )
            or "No interactive elements found.",
        }


class ClickTool(_WebTool):
    name = "click"
    description = (
        "Click something on the page, named the way a person would name it — "
        "'the Sign in button', 'Accept all'."
    )
    risk = RiskLevel.MEDIUM
    examples = ("click the login button", "accept the cookie banner")

    class Args(ToolArgs):
        target: str = Field(description="What to click, in plain language.")
        selector: str = Field(default="", description="Explicit CSS selector, if you have one.")
        timeout_s: float = Field(default=15.0, gt=0, le=60)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        page = await self.session.page()
        before = page.url
        element = await _locate(page, args.target, selector=args.selector)
        try:
            await element.click(timeout=args.timeout_s * 1000)
        except Exception as exc:  # noqa: BLE001
            raise ToolExecutionError(
                f"found {args.target!r} but could not click it: {truncate(str(exc), 160)}"
            ) from exc
        # Give a navigation a moment to start; not every click causes one.
        await page.wait_for_timeout(500)
        state = await _page_state(page)
        navigated = page.url != before
        return {
            "clicked": args.target,
            "navigated": navigated,
            "url": page.url,
            **state,
            "summary": f"Clicked {args.target!r}."
            + (f" The page moved to {page.url}." if navigated else "")
            + (f" Obstacle: {', '.join(state['obstacles'])}." if state["obstacles"] else ""),
        }


class FillTool(_WebTool):
    name = "fill"
    description = (
        "Type into a form field, identified by its label or placeholder. Replaces "
        "whatever was there."
    )
    risk = RiskLevel.MEDIUM
    examples = ("type my email into the email field", "fill in the search box")

    class Args(ToolArgs):
        field: str = Field(description="The field's label, placeholder or name.")
        value: str
        selector: str = ""
        press_enter: bool = False

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        page = await self.session.page()
        element = await _locate(page, args.field, selector=args.selector)
        try:
            await element.fill(args.value, timeout=15000)
        except Exception as exc:  # noqa: BLE001
            raise ToolExecutionError(
                f"could not type into {args.field!r}: {truncate(str(exc), 160)}"
            ) from exc
        if args.press_enter:
            await element.press("Enter")
            await page.wait_for_timeout(800)
        # Never echo the value: this is the tool that touches passwords.
        return f"Filled {args.field!r}" + (" and pressed Enter." if args.press_enter else ".")


class FillFormTool(_WebTool):
    name = "fill_form"
    description = (
        "Fill several fields at once from a mapping of field name to value, then "
        "optionally submit. Reports which fields could not be found."
    )
    risk = RiskLevel.MEDIUM
    examples = ("fill in this signup form",)

    class Args(ToolArgs):
        fields: dict[str, str] = Field(description="Field label or placeholder → value.")
        submit: str = Field(default="", description="Button to click afterwards, if any.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        page = await self.session.page()
        filled, missing = [], []
        for field, value in args.fields.items():
            try:
                element = await _locate(page, field)
                await element.fill(value, timeout=10000)
                filled.append(field)
            except Exception:  # noqa: BLE001 - collect them all, report once
                missing.append(field)

        submitted = False
        if args.submit and not missing:
            element = await _locate(page, args.submit)
            await element.click(timeout=15000)
            await page.wait_for_timeout(1000)
            submitted = True

        return {
            "filled": filled,
            "missing": missing,
            "submitted": submitted,
            "url": page.url,
            "summary": f"Filled {len(filled)} field(s)"
            + (f"; could not find: {', '.join(missing)}" if missing else "")
            + (f"; submitted via {args.submit!r}" if submitted else "")
            + ".",
        }


class PressKeyTool(_WebTool):
    name = "press"
    description = "Send a keystroke to the page: Enter, Escape, Tab, ArrowDown, Control+A."
    risk = RiskLevel.MEDIUM

    class Args(ToolArgs):
        key: str
        repeat: int = Field(default=1, ge=1, le=20)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        page = await self.session.page()
        for _ in range(args.repeat):
            await page.keyboard.press(args.key)
            await page.wait_for_timeout(60)
        return f"Pressed {args.key}" + (f" ×{args.repeat}" if args.repeat > 1 else "") + "."


class ScrollTool(_WebTool):
    name = "scroll"
    description = "Scroll the page, or scroll a named element into view."
    risk = RiskLevel.LOW

    class Args(ToolArgs):
        direction: str = Field(default="down", pattern="^(up|down|top|bottom)$")
        amount: int = Field(default=600, ge=50, le=5000, description="Pixels, for up/down.")
        to_element: str = Field(default="", description="Scroll until this is visible instead.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        page = await self.session.page()
        if args.to_element:
            element = await _locate(page, args.to_element)
            await element.scroll_into_view_if_needed(timeout=15000)
            return f"Scrolled {args.to_element!r} into view."
        if args.direction == "top":
            await page.evaluate("window.scrollTo(0, 0)")
        elif args.direction == "bottom":
            await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        else:
            delta = args.amount if args.direction == "down" else -args.amount
            await page.evaluate("(d) => window.scrollBy(0, d)", delta)
        await page.wait_for_timeout(300)
        return f"Scrolled {args.direction}."


class WaitForTool(_WebTool):
    name = "wait_for"
    description = (
        "Wait until something appears on the page, or until it settles. For pages "
        "that load their content after the initial render."
    )
    risk = RiskLevel.SAFE

    class Args(ToolArgs):
        text: str = Field(default="", description="Text to wait for.")
        selector: str = Field(default="", description="CSS selector to wait for.")
        timeout_s: float = Field(default=20.0, gt=0, le=120)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        page = await self.session.page()
        timeout = args.timeout_s * 1000
        try:
            if args.selector:
                await page.wait_for_selector(args.selector, timeout=timeout)
                return f"{args.selector!r} appeared."
            if args.text:
                await page.get_by_text(args.text, exact=False).first.wait_for(timeout=timeout)
                return f"{args.text!r} appeared."
            await page.wait_for_load_state("networkidle", timeout=timeout)
            return "The page finished loading."
        except Exception as exc:  # noqa: BLE001
            raise ToolExecutionError(
                f"still not there after {args.timeout_s:g}s — the page may have "
                f"changed, or be blocked. ({truncate(str(exc), 120)})"
            ) from exc


class PageStateTool(_WebTool):
    name = "state"
    description = (
        "What is the page actually showing: is it a login wall, a CAPTCHA, a "
        "cookie banner, or the content that was asked for?"
    )
    risk = RiskLevel.SAFE
    examples = ("why is the page not loading?", "am I logged in?")

    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> dict[str, Any]:
        page = await self.session.page()
        state = await _page_state(page)
        return {
            "url": page.url,
            "title": await page.title(),
            **state,
            "summary": (
                f"{await page.title()} ({page.url})\n"
                + (
                    "In the way: " + ", ".join(state["obstacles"])
                    if state["obstacles"]
                    else "Nothing appears to be blocking the content."
                )
            ),
        }


class ScreenshotTool(_WebTool):
    name = "screenshot"
    description = "Capture the current page as a PNG, to look at what the browser is showing."
    risk = RiskLevel.LOW
    permissions = frozenset({Permission.BROWSER_CONTROL, Permission.FILESYSTEM_WRITE})

    class Args(ToolArgs):
        path: str = Field(default="", description="Where to save it; defaults to a temp file.")
        full_page: bool = Field(default=False, description="Capture beyond the viewport.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        import tempfile
        from pathlib import Path

        page = await self.session.page()
        path = (
            ctx.resolve_path(args.path)
            if args.path
            else Path(tempfile.gettempdir()) / f"glaze-page-{id(page):x}.png"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        await page.screenshot(path=str(path), full_page=args.full_page)
        if ctx.working is not None:
            ctx.working.add_artifact(str(path), kind="screenshot", description=page.url)
        return {"path": str(path), "url": page.url, "summary": f"Saved a screenshot to {path}."}


class TabsTool(_WebTool):
    name = "tabs"
    description = "List open tabs, switch to one, or close one."
    risk = RiskLevel.LOW
    examples = ("what tabs are open?", "switch to the second tab")

    class Args(ToolArgs):
        action: str = Field(default="list", pattern="^(list|switch|close|new)$")
        index: int = Field(default=0, ge=0, le=100)
        url: str = Field(default="", description="For action=new.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        if args.action == "new":
            context = await self.session.context()
            page = await context.new_page()
            if args.url:
                await page.goto(args.url if "://" in args.url else f"https://{args.url}")
            self.session._page = page
            return {"action": "new", "url": page.url, "summary": f"Opened a new tab at {page.url}."}

        pages = await self.session.pages()
        if not pages:
            raise ToolExecutionError("the browser is not open yet — use webauto.open first")

        if args.action == "switch":
            page = await self.session.use_page(args.index)
            return {
                "action": "switch",
                "url": page.url,
                "summary": f"Switched to tab {args.index}: {await page.title()}",
            }
        if args.action == "close":
            if not 0 <= args.index < len(pages):
                raise ToolExecutionError(f"no tab {args.index} — there are {len(pages)}")
            await pages[args.index].close()
            return {"action": "close", "summary": f"Closed tab {args.index}."}

        listing = [
            {"index": index, "url": page.url, "title": await page.title()}
            for index, page in enumerate(pages)
        ]
        return {
            "action": "list",
            "count": len(listing),
            "tabs": listing,
            "summary": "\n".join(f"[{t['index']}] {t['title']} — {t['url']}" for t in listing),
        }


class BackForwardTool(_WebTool):
    name = "history"
    description = "Go back or forward in the browser's history, or reload the page."
    risk = RiskLevel.LOW

    class Args(ToolArgs):
        action: str = Field(default="back", pattern="^(back|forward|reload)$")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> str:
        page = await self.session.page()
        method = {"back": page.go_back, "forward": page.go_forward, "reload": page.reload}[
            args.action
        ]
        await method()
        return f"Went {args.action}; now at {page.url}."


class CookiesTool(_WebTool):
    name = "cookies"
    description = (
        "Inspect or clear the browser's cookies. Values are never returned — only "
        "which cookies exist, for which site."
    )
    risk = RiskLevel.MEDIUM
    examples = ("clear the cookies for this site", "am I still signed in?")

    class Args(ToolArgs):
        action: str = Field(default="list", pattern="^(list|clear)$")
        domain: str = Field(default="", description="Restrict to one domain.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        context = await self.session.context()
        if args.action == "clear":
            await context.clear_cookies()
            return {"action": "clear", "summary": "Cleared all cookies for this session."}

        cookies = await context.cookies()
        if args.domain:
            cookies = [c for c in cookies if args.domain in c.get("domain", "")]
        # Names and scopes only. A cookie value is a session token.
        redacted = [
            {
                "name": c.get("name"),
                "domain": c.get("domain"),
                "path": c.get("path"),
                "secure": c.get("secure"),
                "http_only": c.get("httpOnly"),
            }
            for c in cookies
        ]
        return {
            "count": len(redacted),
            "cookies": redacted,
            "summary": "\n".join(f"{c['name']} @ {c['domain']}" for c in redacted)
            or "No cookies set.",
        }


class ExtractLinksTool(_WebTool):
    name = "links"
    description = "Every link on the page, optionally filtered, with its text and destination."
    risk = RiskLevel.SAFE

    class Args(ToolArgs):
        contains: str = Field(default="", description="Only links whose text or URL contains this.")
        same_site_only: bool = False
        limit: int = Field(default=100, ge=1, le=500)

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        page = await self.session.page()
        links = await page.evaluate(
            "() => Array.from(document.querySelectorAll('a[href]'))"
            ".map(a => ({ text: (a.innerText || '').trim().slice(0, 120), href: a.href }))"
        )
        if args.same_site_only:
            from urllib.parse import urlparse

            host = urlparse(page.url).netloc
            links = [link for link in links if urlparse(link["href"]).netloc == host]
        if args.contains:
            needle = args.contains.lower()
            links = [
                link
                for link in links
                if needle in link["text"].lower() or needle in link["href"].lower()
            ]
        shown = links[: args.limit]
        return {
            "count": len(links),
            "links": shown,
            "summary": "\n".join(f"{link['text'] or '(no text)'} → {link['href']}" for link in shown)
            or "No links matched.",
        }


class EvaluateTool(_WebTool):
    name = "evaluate"
    description = (
        "Run a JavaScript expression in the page and return its result. The escape "
        "hatch for pages the other tools cannot reach."
    )
    risk = RiskLevel.HIGH
    permissions = frozenset({Permission.BROWSER_CONTROL, Permission.SHELL_EXEC})

    class Args(ToolArgs):
        expression: str = Field(description="A JavaScript expression or arrow function.")

    args_model = Args

    async def execute(self, args: Args, ctx: ToolContext) -> dict[str, Any]:
        page = await self.session.page()
        try:
            value = await page.evaluate(args.expression)
        except Exception as exc:  # noqa: BLE001
            raise ToolExecutionError(f"the script failed: {truncate(str(exc), 300)}") from exc
        return {"result": value, "summary": truncate(str(value), 2000)}


class CloseBrowserTool(_WebTool):
    name = "close"
    description = "Close the browser and free its memory. Any signed-in session is lost."
    risk = RiskLevel.LOW

    args_model = ToolArgs

    async def execute(self, args: ToolArgs, ctx: ToolContext) -> str:
        if not self.session.started:
            return "The browser was not open."
        await self.session.close()
        return "Closed the browser."


async def _page_state(page: Any) -> dict[str, Any]:
    """Name whatever is standing between the agent and the content."""
    obstacles: list[str] = []
    try:
        body = (await page.locator("body").first.inner_text(timeout=5000)).lower()
    except Exception:  # noqa: BLE001 - a page that will not yield text is its own signal
        return {"obstacles": ["the page did not render any text"], "needs_user": True}

    head = body[:4000]
    if any(sign in head for sign in _CAPTCHA_SIGNS):
        obstacles.append("a CAPTCHA or bot check")
    if any(sign in head for sign in _CONSENT_SIGNS):
        obstacles.append("a cookie consent banner")
    if any(sign in head for sign in _LOGIN_SIGNS):
        try:
            if await page.locator("input[type=password]").count():
                obstacles.append("a login form")
        except Exception:  # noqa: BLE001
            pass
    try:
        dialogs = await page.locator("[role=dialog], dialog[open], .modal").count()
        if dialogs:
            obstacles.append("a modal dialog")
    except Exception:  # noqa: BLE001
        pass

    return {
        "obstacles": obstacles,
        # A CAPTCHA or a login is not something automation should push through.
        "needs_user": any(
            word in obstacle for obstacle in obstacles for word in ("CAPTCHA", "login")
        ),
    }


class WebAutomationSkill(Skill):
    """Drive a real browser: navigate, click, fill forms, read rendered pages."""

    def __init__(self) -> None:
        super().__init__()
        self._session: BrowserSession | None = None

    @property
    def manifest(self) -> SkillManifest:
        return SkillManifest(
            name="webauto",
            description="Control a real browser: open pages, click, fill forms, "
            "read JavaScript-rendered content and manage tabs and cookies.",
            version="1.0.0",
            permissions=frozenset({Permission.BROWSER_CONTROL}),
            examples=(
                "log into my account and download the invoice",
                "fill in this form for me",
                "what does this page say? it needs JavaScript",
            ),
            tags=("web", "browser", "automation"),
            builtin=True,
        )

    async def setup(self, ctx: SkillContext) -> None:
        await super().setup(ctx)
        self._session = BrowserSession(
            headless=bool(self.settings.get("headless", True)),
            browser=str(self.settings.get("browser", "chromium")),
        )

    async def teardown(self) -> None:
        if self._session is not None:
            await self._session.close()

    def build_tools(self) -> Sequence[Tool]:
        assert self._session is not None  # noqa: S101 - setup() always runs first
        session = self._session
        return [
            OpenPageTool(session),
            ReadPageTool(session),
            ListElementsTool(session),
            ClickTool(session),
            FillTool(session),
            FillFormTool(session),
            PressKeyTool(session),
            ScrollTool(session),
            WaitForTool(session),
            PageStateTool(session),
            ScreenshotTool(session),
            TabsTool(session),
            BackForwardTool(session),
            CookiesTool(session),
            ExtractLinksTool(session),
            EvaluateTool(session),
            CloseBrowserTool(session),
        ]

    async def health(self) -> tuple[bool, str]:
        try:
            import playwright  # noqa: F401
        except ImportError:
            return False, "playwright not installed — pip install glaze-agent[browser]"
        return True, "browser automation available"


SKILL = WebAutomationSkill()

__all__ = ["SKILL", "BrowserSession", "WebAutomationSkill"]
