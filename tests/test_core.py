"""Core primitives: events, DI container, retry, text utilities, HTTP."""

from __future__ import annotations

import asyncio

import pytest

from glaze.core.container import Container, inject
from glaze.core.errors import ConfigError, GlazeError
from glaze.core.events import Event, EventBus
from glaze.core.http import FakeHttpClient, HttpResponse
from glaze.core.utils.asyncio_utils import CancellationToken, gather_limited
from glaze.core.utils.retry import RetryPolicy, retry_async
from glaze.core.utils.text import approx_token_count, extract_json, html_to_text, truncate_middle


class TestEventBus:
    async def test_publish_reaches_matching_subscribers(self, events: EventBus) -> None:
        seen: list[str] = []
        events.subscribe("tool.*", lambda e: seen.append(e.name))
        events.subscribe("agent.*", lambda e: seen.append("agent"))

        await events.emit("tool.started", tool="echo")
        await events.emit("memory.stored")

        assert seen == ["tool.started"]

    async def test_wildcard_and_exact_patterns(self, events: EventBus) -> None:
        received: list[Event] = []
        events.subscribe("*", received.append)
        await events.emit("a.b.c")
        assert [e.name for e in received] == ["a.b.c"]

    async def test_async_handlers_are_awaited(self, events: EventBus) -> None:
        done = asyncio.Event()

        async def handler(event: Event) -> None:
            await asyncio.sleep(0)
            done.set()

        events.subscribe("x", handler)
        await events.emit("x")
        assert done.is_set()

    async def test_failing_subscriber_is_isolated(self, events: EventBus) -> None:
        """One bad handler must not stop delivery to the others."""
        delivered: list[str] = []

        def bad(event: Event) -> None:
            raise ValueError("boom")

        events.subscribe("t", bad)
        events.subscribe("t", lambda e: delivered.append(e.name))
        events.subscribe("bus.handler_error", lambda e: delivered.append("reported"))

        await events.emit("t")
        assert "t" in delivered
        assert "reported" in delivered

    async def test_once_subscription_detaches(self, events: EventBus) -> None:
        hits: list[str] = []
        events.subscribe("ping", lambda e: hits.append("x"), once=True)
        await events.emit("ping")
        await events.emit("ping")
        assert len(hits) == 1

    async def test_cancel_removes_subscription(self, events: EventBus) -> None:
        hits: list[str] = []
        sub = events.subscribe("ping", lambda e: hits.append("x"))
        await events.emit("ping")
        sub.cancel()
        await events.emit("ping")
        assert len(hits) == 1

    async def test_wait_for_returns_matching_event(self, events: EventBus) -> None:
        async def later() -> None:
            await asyncio.sleep(0.01)
            await events.emit("ready", value=7)

        asyncio.create_task(later())
        event = await events.wait_for("ready", timeout=1)
        assert event is not None and event.get("value") == 7

    async def test_wait_for_times_out(self, events: EventBus) -> None:
        assert await events.wait_for("never", timeout=0.02) is None

    async def test_history_is_bounded(self) -> None:
        bus = EventBus(history_size=3)
        for index in range(6):
            await bus.emit("tick", n=index)
        assert [e.get("n") for e in bus.history()] == [3, 4, 5]

    async def test_stream_yields_events(self, events: EventBus) -> None:
        received: list[str] = []

        async def consume() -> None:
            async for event in events.stream("job.*"):
                received.append(event.name)
                if len(received) == 2:
                    return

        task = asyncio.create_task(consume())
        await asyncio.sleep(0)
        await events.emit("job.a")
        await events.emit("job.b")
        await asyncio.wait_for(task, 1)
        assert received == ["job.a", "job.b"]


class TestContainer:
    def test_register_and_resolve_instance(self) -> None:
        container = Container()
        container.register_instance("clock", 42)
        assert container.resolve("clock") == 42

    def test_singleton_factory_called_once(self) -> None:
        calls = []
        container = Container()
        container.register("thing", lambda: calls.append(1) or object())
        first, second = container.resolve("thing"), container.resolve("thing")
        assert first is second
        assert len(calls) == 1

    def test_transient_factory_called_each_time(self) -> None:
        container = Container()
        container.register("thing", object, singleton=False)
        assert container.resolve("thing") is not container.resolve("thing")

    def test_factory_receives_container(self) -> None:
        container = Container()
        container.register_instance("dep", "value")
        container.register("thing", lambda container: container.resolve("dep"))
        assert container.resolve("thing") == "value"

    def test_missing_registration_raises_config_error(self) -> None:
        with pytest.raises(ConfigError, match="no registration"):
            Container().resolve("absent")

    def test_child_inherits_from_parent(self) -> None:
        parent = Container()
        parent.register_instance("shared", 1)
        child = parent.child()
        child.register_instance("own", 2)
        assert child.resolve("shared") == 1
        assert child.resolve("own") == 2
        assert not parent.has("own")

    def test_build_auto_wires_annotated_arguments(self) -> None:
        class Dependency:
            pass

        class Service:
            def __init__(self, dependency: Dependency, flag: bool = False) -> None:
                self.dependency = dependency
                self.flag = flag

        container = Container()
        dependency = Dependency()
        container.register_instance(Dependency, dependency)
        service = container.build(Service)
        assert service.dependency is dependency
        assert service.flag is False

    def test_inject_prefers_explicit_arguments(self) -> None:
        class Dependency:
            pass

        container = Container()
        container.register_instance(Dependency, Dependency())

        def handler(dependency: Dependency) -> Dependency:
            return dependency

        wrapped = inject(container, handler)
        explicit = Dependency()
        assert wrapped(explicit) is explicit
        assert wrapped() is container.resolve(Dependency)


class TestRetry:
    async def test_returns_on_first_success(self) -> None:
        calls = []

        async def operation() -> str:
            calls.append(1)
            return "ok"

        assert await retry_async(operation, RetryPolicy(attempts=3)) == "ok"
        assert len(calls) == 1

    async def test_retries_retryable_errors(self) -> None:
        attempts = []

        async def operation() -> str:
            attempts.append(1)
            if len(attempts) < 3:
                raise ConnectionError("flaky")
            return "recovered"

        policy = RetryPolicy(attempts=5, base_delay=0.001, jitter=0)
        assert await retry_async(operation, policy) == "recovered"
        assert len(attempts) == 3

    async def test_does_not_retry_non_retryable(self) -> None:
        attempts = []

        async def operation() -> str:
            attempts.append(1)
            raise ValueError("permanent")

        with pytest.raises(ValueError):
            await retry_async(operation, RetryPolicy(attempts=4, base_delay=0.001))
        assert len(attempts) == 1

    async def test_respects_retryable_flag_on_glaze_errors(self) -> None:
        attempts = []

        async def operation() -> str:
            attempts.append(1)
            raise GlazeError("transient", retryable=True)

        with pytest.raises(GlazeError):
            await retry_async(operation, RetryPolicy(attempts=3, base_delay=0.001, jitter=0))
        assert len(attempts) == 3

    def test_backoff_grows_and_is_capped(self) -> None:
        policy = RetryPolicy(base_delay=1, factor=2, max_delay=5, jitter=0)
        assert policy.delay_for(1) == 1
        assert policy.delay_for(2) == 2
        assert policy.delay_for(10) == 5


class TestAsyncUtils:
    async def test_gather_limited_caps_concurrency(self) -> None:
        active = 0
        peak = 0

        async def task() -> None:
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.01)
            active -= 1

        await gather_limited([task() for _ in range(10)], limit=3)
        assert peak <= 3

    async def test_cancellation_token_guard_aborts(self) -> None:
        token = CancellationToken()

        async def long_running() -> str:
            await asyncio.sleep(5)
            return "done"

        async def cancel_soon() -> None:
            await asyncio.sleep(0.01)
            token.cancel("stop")

        asyncio.create_task(cancel_soon())
        with pytest.raises(asyncio.CancelledError):
            await token.guard(long_running())
        assert token.cancelled and token.reason == "stop"


class TestText:
    def test_token_estimate_scales_with_length(self) -> None:
        assert approx_token_count("") == 0
        short = approx_token_count("hello world")
        long = approx_token_count("hello world " * 50)
        assert 0 < short < long

    @pytest.mark.parametrize(
        "raw",
        [
            '{"a": 1}',
            'here you go:\n```json\n{"a": 1}\n```',
            'prose before {"a": 1} and after',
            '```\n{"a": 1}\n```',
        ],
    )
    def test_extract_json_handles_model_output_shapes(self, raw: str) -> None:
        assert extract_json(raw) == {"a": 1}

    def test_extract_json_handles_nested_braces_in_strings(self) -> None:
        assert extract_json('{"text": "a } brace"}') == {"text": "a } brace"}

    def test_extract_json_returns_none_when_absent(self) -> None:
        assert extract_json("no json at all") is None

    def test_truncate_middle_keeps_both_ends(self) -> None:
        result = truncate_middle("a" * 100 + "MIDDLE" + "b" * 100, 60)
        assert result.startswith("aaa")
        assert result.endswith("bbb")
        assert "omitted" in result

    def test_html_to_text_strips_markup_and_scripts(self) -> None:
        html = "<html><script>evil()</script><p>Hello</p><p>World</p></html>"
        text = html_to_text(html)
        assert "evil" not in text
        assert "Hello" in text and "World" in text


class TestFakeHttpClient:
    async def test_routes_by_method_and_fragment(self, http: FakeHttpClient) -> None:
        http.route("GET example.com/data", {"value": 1})
        response = await http.get("https://example.com/data?x=1")
        assert response.json() == {"value": 1}

    async def test_unmatched_route_returns_404(self, http: FakeHttpClient) -> None:
        assert (await http.get("https://nowhere")).status == 404

    async def test_records_calls(self, http: FakeHttpClient) -> None:
        http.route("POST api", {"ok": True})
        await http.post("https://api/x", json={"a": 1})
        assert http.calls[0]["method"] == "POST"
        assert http.calls[0]["json"] == {"a": 1}

    def test_response_raise_for_status(self) -> None:
        from glaze.core.http import HttpError

        with pytest.raises(HttpError):
            HttpResponse(status=500, url="u").raise_for_status()
