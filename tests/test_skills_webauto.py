"""Browser automation, without a browser.

Playwright is optional and slow to install, so the tests here drive the skill's
own logic — element resolution, page-state detection, cookie redaction, tab
handling — against a fake page that behaves like Playwright's API. What is under
test is the part that would be wrong: which locator strategy wins, whether a
CAPTCHA is noticed, and whether a cookie value can leak.
"""

from __future__ import annotations

import pytest

from glaze.core.errors import ToolExecutionError
from glaze.core.types import Permission
from glaze.skills.builtin.webauto import SKILL, BrowserSession, _locate, _page_state
from glaze.skills.context import SkillContext
from glaze.tools.base import ToolContext


class FakeLocator:
    """Mimics the slice of Playwright's Locator that this skill uses."""

    def __init__(self, count: int = 0, text: str = "", *, explodes: bool = False):
        self._count = count
        self._text = text
        self._explodes = explodes
        self.clicked = False
        self.filled: str | None = None

    async def count(self):
        if self._explodes:
            raise RuntimeError("strategy unsupported on this page")
        return self._count

    @property
    def first(self):
        return self

    async def inner_text(self, timeout=None):
        return self._text

    async def click(self, timeout=None):
        self.clicked = True

    async def fill(self, value, timeout=None):
        self.filled = value

    async def press(self, key):
        return None

    async def scroll_into_view_if_needed(self, timeout=None):
        return None

    async def wait_for(self, timeout=None):
        return None


class FakePage:
    """A page whose body text and element inventory the test controls."""

    def __init__(self, body="", *, password_fields=0, dialogs=0, url="https://example.com"):
        self.url = url
        self._body = body
        self._password_fields = password_fields
        self._dialogs = dialogs
        self.strategy_calls: list[str] = []
        self.matches: dict[str, int] = {}

    def is_closed(self):
        return False

    async def title(self):
        return "Example"

    def locator(self, selector):
        if selector == "body":
            return FakeLocator(1, self._body)
        if "password" in selector:
            return FakeLocator(self._password_fields)
        if "dialog" in selector or "modal" in selector:
            return FakeLocator(self._dialogs)
        return FakeLocator(self.matches.get(selector, 0))

    def _record(self, name):
        self.strategy_calls.append(name)
        return FakeLocator(self.matches.get(name, 0))

    def get_by_role(self, role, name=None, exact=None):
        return self._record(f"role:{role}")

    def get_by_label(self, text, exact=None):
        return self._record("label")

    def get_by_placeholder(self, text, exact=None):
        return self._record("placeholder")

    def get_by_text(self, text, exact=None):
        return self._record("text")

    def get_by_alt_text(self, text, exact=None):
        return self._record("alt")

    async def wait_for_timeout(self, ms):
        return None

    async def evaluate(self, script, *args):
        return []

    async def keyboard_press(self, key):
        return None


async def tools(**settings):
    await SKILL.setup(SkillContext(settings=settings))
    return {tool.name: tool for tool in SKILL.build_tools()}


# --------------------------------------------------------------------------- #
# Element resolution
# --------------------------------------------------------------------------- #
class TestLocate:
    async def test_an_explicit_selector_short_circuits_everything(self):
        page = FakePage()
        await _locate(page, "ignored", selector="#submit")
        assert page.strategy_calls == []

    async def test_button_role_is_tried_first(self):
        page = FakePage()
        page.matches["role:button"] = 1
        await _locate(page, "Sign in")
        assert page.strategy_calls == ["role:button"]

    async def test_falls_through_to_placeholder(self):
        page = FakePage()
        page.matches["placeholder"] = 1
        await _locate(page, "Search")
        assert page.strategy_calls == ["role:button", "role:link", "label", "placeholder"]

    async def test_a_strategy_that_raises_is_treated_as_a_miss(self):
        page = FakePage()

        def _explode(*args, **kwargs):
            page.strategy_calls.append("role:button")
            return FakeLocator(explodes=True)

        page.get_by_role = _explode
        page.matches["label"] = 1
        assert await _locate(page, "Email") is not None

    async def test_nothing_found_suggests_the_next_step(self):
        with pytest.raises(ToolExecutionError, match=r"webauto\.elements"):
            await _locate(FakePage(), "a button that is not there")


# --------------------------------------------------------------------------- #
# Page state
# --------------------------------------------------------------------------- #
class TestPageState:
    async def test_a_clean_page_has_no_obstacles(self):
        state = await _page_state(FakePage("Welcome to the documentation."))
        assert state["obstacles"] == []
        assert not state["needs_user"]

    async def test_a_captcha_is_named_and_needs_the_user(self):
        state = await _page_state(FakePage("Please verify you are human"))
        assert "CAPTCHA" in state["obstacles"][0]
        assert state["needs_user"]

    async def test_a_cookie_banner_is_noticed_but_is_not_blocking(self):
        state = await _page_state(FakePage("We use cookies. Accept all?"))
        assert any("cookie" in obstacle for obstacle in state["obstacles"])
        assert not state["needs_user"]

    async def test_a_login_form_needs_a_password_field_to_count(self):
        without = await _page_state(FakePage("Sign in to read more"))
        with_field = await _page_state(FakePage("Sign in to read more", password_fields=1))
        # The words alone appear in every site footer; the field is the evidence.
        assert without["obstacles"] == []
        assert "login form" in with_field["obstacles"][0]

    async def test_a_modal_is_reported(self):
        state = await _page_state(FakePage("content", dialogs=1))
        assert "modal dialog" in state["obstacles"][0]

    async def test_a_page_that_renders_nothing_says_so(self):
        class _Mute(FakePage):
            def locator(self, selector):
                raise RuntimeError("detached")

        state = await _page_state(_Mute())
        assert state["needs_user"]
        assert "did not render" in state["obstacles"][0]


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #
class TestWebTools:
    async def test_click_reports_navigation(self):
        page = FakePage("done")
        page.matches["role:button"] = 1
        registry = await tools()
        tool = registry["click"]
        tool.session._page = page

        async def _page():
            return page

        tool.session.page = _page
        result = await tool.execute(tool.Args(target="Continue"), ToolContext())
        assert result["clicked"] == "Continue"
        assert not result["navigated"]

    async def test_fill_never_echoes_the_value(self):
        page = FakePage()
        page.matches["label"] = 1
        registry = await tools()
        tool = registry["fill"]

        async def _page():
            return page

        tool.session.page = _page
        message = await tool.execute(
            tool.Args(field="Password", value="hunter2-secret"), ToolContext()
        )
        assert "hunter2-secret" not in message
        assert "Password" in message

    async def test_fill_form_collects_every_missing_field(self):
        page = FakePage()
        registry = await tools()
        tool = registry["fill_form"]

        async def _page():
            return page

        tool.session.page = _page
        result = await tool.execute(
            tool.Args(fields={"Email": "a@b.c", "Phone": "123"}), ToolContext()
        )
        assert sorted(result["missing"]) == ["Email", "Phone"]
        assert not result["submitted"]

    async def test_cookies_are_listed_without_their_values(self):
        registry = await tools()
        tool = registry["cookies"]

        class _Context:
            async def cookies(self):
                return [
                    {
                        "name": "session",
                        "value": "super-secret-token",
                        "domain": "example.com",
                        "path": "/",
                        "secure": True,
                        "httpOnly": True,
                    }
                ]

        async def _context():
            return _Context()

        tool.session.context = _context
        result = await tool.execute(tool.Args(action="list"), ToolContext())
        assert "super-secret-token" not in str(result)
        assert result["cookies"][0]["name"] == "session"

    async def test_tabs_require_an_open_browser(self):
        registry = await tools()
        tool = registry["tabs"]

        async def _pages():
            return []

        tool.session.pages = _pages
        with pytest.raises(ToolExecutionError, match=r"webauto\.open"):
            await tool.execute(tool.Args(action="list"), ToolContext())

    async def test_closing_an_unopened_browser_is_not_an_error(self):
        registry = await tools()
        tool = registry["close"]
        tool.session._browser = None
        assert "not open" in await tool.execute(tool.args_model(), ToolContext())

    async def test_switching_to_a_missing_tab_says_how_many_exist(self):
        session = BrowserSession()

        async def _pages():
            return ["one"]

        session.pages = _pages
        with pytest.raises(ToolExecutionError, match="there are 1"):
            await session.use_page(5)

    async def test_an_unknown_browser_engine_is_rejected(self):
        pytest.importorskip("playwright")
        session = BrowserSession(browser="netscape")
        with pytest.raises(ToolExecutionError, match="unknown browser"):
            await session.page()


# --------------------------------------------------------------------------- #
# Contract
# --------------------------------------------------------------------------- #
class TestWebAutoContract:
    async def test_every_tool_is_serial(self):
        """One mouse, one keyboard: concurrent browser actions interleave."""
        for tool in (await tools()).values():
            assert not tool.parallel_safe, tool.name

    async def test_every_tool_needs_browser_control(self):
        for tool in (await tools()).values():
            assert Permission.BROWSER_CONTROL in tool.permissions, tool.name

    async def test_running_javascript_is_high_risk(self):
        registry = await tools()
        assert registry["evaluate"].risk.name == "HIGH"

    async def test_schemas_are_model_ready(self):
        for tool in (await tools()).values():
            schema = tool.schema()
            assert schema.parameters["type"] == "object"
            assert "$defs" not in schema.parameters
            assert len(tool.description) > 20

    async def test_health_explains_a_missing_playwright(self):
        ok, detail = await SKILL.health()
        if not ok:
            assert "playwright" in detail
        else:
            assert "browser automation" in detail
