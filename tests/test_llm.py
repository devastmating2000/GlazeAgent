"""LLM layer: message encoding, provider adapters, routing and failover."""

from __future__ import annotations

import json

import pytest

from glaze.config.schema import LLMConfig, ProviderConfig
from glaze.core.errors import AuthenticationError, LLMError, ProviderNotFound
from glaze.core.http import FakeHttpClient, HttpResponse
from glaze.llm.base import (
    ChatMessage,
    ChunkType,
    CompletionRequest,
    FinishReason,
    FunctionSchema,
    ImagePart,
    ToolCall,
    finalize_tool_calls,
    merge_tool_call_deltas,
)
from glaze.llm.providers.anthropic import AnthropicProvider
from glaze.llm.providers.ollama import OllamaProvider
from glaze.llm.providers.openai_compatible import OpenAICompatibleProvider
from glaze.llm.providers.scripted import ScriptedProvider
from glaze.llm.registry import available_providers, create_provider, get_provider_class
from glaze.llm.router import LLMRouter

WEATHER_TOOL = FunctionSchema(
    name="weather.current",
    description="Current weather for a location.",
    parameters={"type": "object", "properties": {"city": {"type": "string"}}, "required": []},
)


class TestMessages:
    def test_tool_call_parses_json_string_arguments(self) -> None:
        call = ToolCall.from_json_arguments("t", '{"a": 1}')
        assert call.arguments == {"a": 1}

    def test_tool_call_keeps_unparsable_arguments(self) -> None:
        """Malformed arguments must survive so the executor can explain why."""
        call = ToolCall.from_json_arguments("t", "{not json")
        assert call.arguments == {"__raw__": "{not json"}

    def test_token_estimate_counts_content_and_calls(self) -> None:
        plain = ChatMessage.user("hello")
        with_call = ChatMessage.assistant("", tool_calls=[ToolCall("t", {"x": "y" * 100})])
        assert with_call.token_estimate > plain.token_estimate

    def test_streaming_tool_call_deltas_are_reassembled(self) -> None:
        accumulator: dict[int, dict] = {}
        merge_tool_call_deltas(accumulator, 0, id="c1", name="weath")
        merge_tool_call_deltas(accumulator, 0, name="er", arguments='{"ci')
        merge_tool_call_deltas(accumulator, 0, arguments='ty": "Lisbon"}')
        calls = finalize_tool_calls(accumulator)
        assert len(calls) == 1
        assert calls[0].name == "weather"
        assert calls[0].arguments == {"city": "Lisbon"}

    def test_function_schema_conversions(self) -> None:
        openai = WEATHER_TOOL.to_openai()
        assert openai["function"]["name"] == "weather.current"
        assert WEATHER_TOOL.to_anthropic()["input_schema"]["type"] == "object"
        assert WEATHER_TOOL.to_gemini()["name"] == "weather.current"

    def test_gemini_schema_strips_unsupported_keywords(self) -> None:
        schema = FunctionSchema(
            name="t",
            description="d",
            parameters={
                "type": "object",
                "additionalProperties": False,
                "title": "Args",
                "properties": {"a": {"type": "string", "default": "x"}},
            },
        )
        cleaned = schema.to_gemini()["parameters"]
        assert "additionalProperties" not in cleaned
        assert "title" not in cleaned
        assert "default" not in cleaned["properties"]["a"]


class TestRegistry:
    def test_builtin_providers_are_registered(self) -> None:
        names = available_providers()
        for expected in ("openai", "anthropic", "gemini", "ollama", "openrouter", "scripted"):
            assert expected in names

    def test_unknown_provider_type_raises(self) -> None:
        with pytest.raises(ProviderNotFound):
            get_provider_class("telepathy")

    def test_create_provider_passes_config(self) -> None:
        provider = create_provider(
            "mine", ProviderConfig(type="openai", model="gpt-4o-mini", api_key="k", temperature=0.7)
        )
        assert provider.model == "gpt-4o-mini"
        assert provider.temperature == 0.7


class TestOpenAIAdapter:
    def _provider(self, http: FakeHttpClient) -> OpenAICompatibleProvider:
        return OpenAICompatibleProvider(
            "test", "gpt-4o-mini", api_key="sk-test", base_url="https://api.test/v1",
            http_client=http,
        )

    async def test_parses_text_completion(self, http: FakeHttpClient) -> None:
        http.route(
            "POST /chat/completions",
            {
                "model": "gpt-4o-mini",
                "choices": [{"message": {"content": "hello there"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 3},
            },
        )
        completion = await self._provider(http).complete(
            CompletionRequest(messages=[ChatMessage.user("hi")])
        )
        assert completion.text == "hello there"
        assert completion.usage.prompt_tokens == 10
        assert completion.finish_reason is FinishReason.STOP

    async def test_parses_tool_calls(self, http: FakeHttpClient) -> None:
        http.route(
            "POST /chat/completions",
            {
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "function": {
                                        "name": "weather.current",
                                        "arguments": '{"city": "Porto"}',
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            },
        )
        completion = await self._provider(http).complete(
            CompletionRequest(messages=[ChatMessage.user("weather?")], tools=[WEATHER_TOOL])
        )
        assert completion.finish_reason is FinishReason.TOOL_CALLS
        assert completion.tool_calls[0].arguments == {"city": "Porto"}

    async def test_401_becomes_authentication_error(self, http: FakeHttpClient) -> None:
        http.route("POST /chat/completions", HttpResponse(status=401, content=b"bad key"))
        with pytest.raises(AuthenticationError):
            await self._provider(http).complete(
                CompletionRequest(messages=[ChatMessage.user("x")])
            )

    async def test_500_is_retryable(self, http: FakeHttpClient) -> None:
        http.route("POST /chat/completions", HttpResponse(status=503, content=b"down"))
        with pytest.raises(LLMError) as info:
            await self._provider(http).complete(
                CompletionRequest(messages=[ChatMessage.user("x")])
            )
        assert info.value.retryable

    def test_encodes_images_as_data_urls(self, http: FakeHttpClient) -> None:
        provider = self._provider(http)
        encoded = provider._encode_message(  # noqa: SLF001 - encoding is the unit under test
            ChatMessage.user("look", images=[ImagePart(data=b"\x89PNG")])
        )
        assert encoded["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")

    def test_encodes_tool_results(self, http: FakeHttpClient) -> None:
        encoded = self._provider(http)._encode_message(  # noqa: SLF001
            ChatMessage.tool("result", tool_call_id="c1", name="t")
        )
        assert encoded == {"role": "tool", "content": "result", "tool_call_id": "c1"}

    async def test_streaming_assembles_completion(self, http: FakeHttpClient) -> None:
        http.stream_payloads = [
            'data: {"choices":[{"delta":{"content":"Hel"}}]}',
            'data: {"choices":[{"delta":{"content":"lo"}}]}',
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":4,"completion_tokens":2}}',
            "data: [DONE]",
        ]
        chunks = []
        async for chunk in self._provider(http).stream(
            CompletionRequest(messages=[ChatMessage.user("hi")])
        ):
            chunks.append(chunk)
        text = "".join(c.text for c in chunks if c.type is ChunkType.TEXT)
        assert text == "Hello"
        final = chunks[-1]
        assert final.type is ChunkType.DONE
        assert final.completion.text == "Hello"
        assert final.completion.usage.completion_tokens == 2


class TestAnthropicAdapter:
    def _provider(self, http: FakeHttpClient) -> AnthropicProvider:
        return AnthropicProvider("a", "claude-sonnet-4-5", api_key="sk-ant-x", http_client=http)

    def test_system_prompt_is_hoisted(self, http: FakeHttpClient) -> None:
        provider = self._provider(http)
        payload = provider._payload(  # noqa: SLF001
            CompletionRequest(
                messages=[ChatMessage.system("be brief"), ChatMessage.user("hi")]
            ),
            stream=False,
        )
        assert payload["system"] == "be brief"
        assert [m["role"] for m in payload["messages"]] == ["user"]

    def test_consecutive_tool_results_are_merged(self, http: FakeHttpClient) -> None:
        """Anthropic expects one user turn holding all parallel tool results."""
        provider = self._provider(http)
        encoded = provider._encode_messages(  # noqa: SLF001
            [
                ChatMessage.user("go"),
                ChatMessage.assistant("", tool_calls=[ToolCall("a", {}, "c1"), ToolCall("b", {}, "c2")]),
                ChatMessage.tool("r1", tool_call_id="c1"),
                ChatMessage.tool("r2", tool_call_id="c2"),
            ]
        )
        assert [m["role"] for m in encoded] == ["user", "assistant", "user"]
        assert len(encoded[-1]["content"]) == 2

    async def test_parses_tool_use_blocks(self, http: FakeHttpClient) -> None:
        http.route(
            "POST /messages",
            {
                "model": "claude-sonnet-4-5",
                "content": [
                    {"type": "text", "text": "checking"},
                    {"type": "tool_use", "id": "tu1", "name": "weather.current", "input": {"city": "Lisbon"}},
                ],
                "stop_reason": "tool_use",
                "usage": {"input_tokens": 20, "output_tokens": 5},
            },
        )
        completion = await self._provider(http).complete(
            CompletionRequest(messages=[ChatMessage.user("weather?")])
        )
        assert completion.text == "checking"
        assert completion.tool_calls[0].arguments == {"city": "Lisbon"}
        assert completion.usage.prompt_tokens == 20


class TestOllamaAdapter:
    def test_tool_capability_inferred_from_model(self) -> None:
        assert OllamaProvider("o", "llama3.1").capabilities.tools
        assert not OllamaProvider("o", "tinyllama").capabilities.tools
        assert OllamaProvider("o", "llava").capabilities.vision

    def test_capability_override_wins(self) -> None:
        provider = OllamaProvider("o", "tinyllama", supports_tools=True)
        assert provider.capabilities.tools

    async def test_connection_failure_is_actionable(self, http: FakeHttpClient) -> None:
        from glaze.core.http import HttpError

        async def _boom(*_args: object, **_kwargs: object) -> None:
            # status=None models a transport failure (connection refused),
            # which is what a stopped Ollama looks like.
            raise HttpError("refused", url="http://localhost:11434")

        http.request = _boom  # type: ignore[assignment]
        provider = OllamaProvider("o", "llama3.1", http_client=http)
        with pytest.raises(Exception, match="ollama serve"):
            await provider.complete(CompletionRequest(messages=[ChatMessage.user("x")]))


class TestScriptedProvider:
    async def test_returns_queued_text(self) -> None:
        provider = ScriptedProvider(script=["first", "second"])
        assert (await provider.complete(CompletionRequest(messages=[]))).text == "first"
        assert (await provider.complete(CompletionRequest(messages=[]))).text == "second"

    async def test_returns_queued_tool_call(self) -> None:
        provider = ScriptedProvider().push_tool_call("weather.current", city="Porto")
        completion = await provider.complete(CompletionRequest(messages=[]))
        assert completion.tool_calls[0].name == "weather.current"
        assert completion.finish_reason is FinishReason.TOOL_CALLS

    async def test_heuristic_picks_tool_by_name(self) -> None:
        provider = ScriptedProvider()
        completion = await provider.complete(
            CompletionRequest(
                messages=[ChatMessage.user("what's the weather?")], tools=[WEATHER_TOOL]
            )
        )
        assert completion.tool_calls[0].name == "weather.current"

    async def test_heuristic_summarises_tool_result_when_answering(self) -> None:
        """With no tools offered the agent is asking for the final answer."""
        provider = ScriptedProvider()
        completion = await provider.complete(
            CompletionRequest(
                messages=[
                    ChatMessage.user("weather?"),
                    ChatMessage.assistant("", tool_calls=[ToolCall("weather.current", {}, "c1")]),
                    ChatMessage.tool(json.dumps({"summary": "Lisbon: sunny, 24°C"}), tool_call_id="c1"),
                    ChatMessage.user("Give the user your final answer now."),
                ]
            )
        )
        assert "Lisbon: sunny" in completion.text

    async def test_json_mode_returns_a_valid_plan(self) -> None:
        provider = ScriptedProvider()
        completion = await provider.complete(
            CompletionRequest(messages=[ChatMessage.user("do a thing")], json_mode=True)
        )
        payload = json.loads(completion.text)
        assert isinstance(payload["steps"], list) and payload["steps"]

    async def test_streaming_emits_text_then_done(self) -> None:
        provider = ScriptedProvider(script=["one two three"])
        chunks = [c async for c in provider.stream(CompletionRequest(messages=[]))]
        assert "".join(c.text for c in chunks if c.type is ChunkType.TEXT) == "one two three"
        assert chunks[-1].type is ChunkType.DONE

    async def test_records_requests_for_assertions(self) -> None:
        provider = ScriptedProvider(script=["x"])
        await provider.complete(CompletionRequest(messages=[ChatMessage.user("probe")]))
        assert provider.requests[0].messages[0].content == "probe"


class TestRouter:
    def _config(self, **providers: ProviderConfig) -> LLMConfig:
        return LLMConfig(default=next(iter(providers)), providers=providers)

    async def test_completes_via_default_provider(self, events) -> None:
        router = LLMRouter(self._config(scripted=ProviderConfig(type="scripted")), events=events)
        provider = ScriptedProvider(script=["hello"])
        router._providers["scripted"] = provider  # noqa: SLF001
        assert (await router.complete([ChatMessage.user("hi")])).text == "hello"

    async def test_role_routing_selects_provider(self) -> None:
        config = LLMConfig(
            default="fast",
            roles={"planner": "smart"},
            providers={
                "fast": ProviderConfig(type="scripted"),
                "smart": ProviderConfig(type="scripted"),
            },
        )
        router = LLMRouter(config)
        router._providers["fast"] = ScriptedProvider(script=["fast answer"])  # noqa: SLF001
        router._providers["smart"] = ScriptedProvider(script=["smart answer"])  # noqa: SLF001
        assert (await router.complete([ChatMessage.user("x")], role="planner")).text == "smart answer"
        assert (await router.complete([ChatMessage.user("x")])).text == "fast answer"

    async def test_fails_over_to_the_next_provider(self) -> None:
        config = LLMConfig(
            default="broken",
            fallbacks=["backup"],
            providers={
                "broken": ProviderConfig(type="scripted"),
                "backup": ProviderConfig(type="scripted"),
            },
        )
        router = LLMRouter(config)

        class Broken(ScriptedProvider):
            async def complete(self, request):  # type: ignore[override]
                raise AuthenticationError("bad key")

        router._providers["broken"] = Broken()  # noqa: SLF001
        router._providers["backup"] = ScriptedProvider(script=["rescued"])  # noqa: SLF001
        assert (await router.complete([ChatMessage.user("x")])).text == "rescued"

    async def test_raises_when_every_provider_fails(self) -> None:
        config = LLMConfig(default="broken", providers={"broken": ProviderConfig(type="scripted")})
        router = LLMRouter(config)

        class Broken(ScriptedProvider):
            async def complete(self, request):  # type: ignore[override]
                raise AuthenticationError("nope")

        router._providers["broken"] = Broken()  # noqa: SLF001
        with pytest.raises(LLMError, match="all providers failed"):
            await router.complete([ChatMessage.user("x")])

    async def test_json_tool_protocol_for_providers_without_tools(self) -> None:
        """A backend without function calling is driven through JSON instead."""
        config = LLMConfig(default="basic", providers={"basic": ProviderConfig(type="scripted")})
        router = LLMRouter(config)

        class NoTools(ScriptedProvider):
            @property
            def capabilities(self):  # type: ignore[override]
                caps = super().capabilities
                caps.tools = False
                return caps

        provider = NoTools(script=['{"tool": "weather.current", "arguments": {"city": "Faro"}}'])
        router._providers["basic"] = provider  # noqa: SLF001

        completion = await router.complete([ChatMessage.user("weather?")], tools=[WEATHER_TOOL])
        assert completion.tool_calls[0].name == "weather.current"
        assert completion.tool_calls[0].arguments == {"city": "Faro"}
        # The catalogue must have been injected into the system prompt.
        assert "weather.current" in provider.requests[0].messages[0].content

    async def test_complete_json_reasks_on_bad_output(self) -> None:
        config = LLMConfig(default="s", providers={"s": ProviderConfig(type="scripted")})
        router = LLMRouter(config)
        provider = ScriptedProvider(script=["not json at all", '{"ok": true}'], heuristics=False)
        router._providers["s"] = provider  # noqa: SLF001
        assert await router.complete_json([ChatMessage.user("x")], retries=1) == {"ok": True}

    async def test_complete_json_returns_none_when_hopeless(self) -> None:
        config = LLMConfig(default="s", providers={"s": ProviderConfig(type="scripted")})
        router = LLMRouter(config)
        router._providers["s"] = ScriptedProvider(  # noqa: SLF001
            script=["nope", "still nope"], heuristics=False
        )
        assert await router.complete_json([ChatMessage.user("x")], retries=1) is None

    async def test_stream_falls_back_when_first_chunk_fails(self) -> None:
        config = LLMConfig(default="s", providers={"s": ProviderConfig(type="scripted")})
        router = LLMRouter(config)

        class FlakyStream(ScriptedProvider):
            async def stream(self, request):  # type: ignore[override]
                raise RuntimeError("stream unsupported")
                yield  # pragma: no cover

        provider = FlakyStream(script=["recovered text"], heuristics=False)
        router._providers["s"] = provider  # noqa: SLF001
        chunks = [c async for c in router.stream([ChatMessage.user("x")])]
        assert chunks[-1].completion.text == "recovered text"


class TestToolCallsWrittenAsText:
    """A model with native tool calling that does not use it.

    Small local models do this constantly: offered a tool schema, they print the
    call as a fenced JSON block instead. Before this was handled, the agent
    showed the user the JSON and did nothing — which is what
    `qwen2.5-coder:14b` did when asked to open Spotify.
    """

    def _router(self) -> LLMRouter:
        config = LLMConfig(default="local", providers={"local": ProviderConfig(type="scripted")})
        return LLMRouter(config)

    #: Exactly what the model produced, fence and all.
    FENCED = (
        '```json\n'
        '{\n  "name": "apps.open",\n  "arguments": {\n    "name": "spotify"\n  }\n}\n'
        '```'
    )

    async def test_a_fenced_call_is_executed_not_printed(self) -> None:
        router = self._router()
        router._providers["local"] = ScriptedProvider(script=[self.FENCED])  # noqa: SLF001

        completion = await router.complete(
            [ChatMessage.user("Open me spotify")], tools=[WEATHER_TOOL]
        )
        assert completion.tool_calls[0].name == "apps.open"
        assert completion.tool_calls[0].arguments == {"name": "spotify"}
        # And the user is not shown the JSON that became an action.
        assert completion.text == ""

    async def test_an_unknown_tool_name_is_still_recovered(self) -> None:
        """`tasks.run` does not exist, and that is the executor's news to break.

        Recovering the call turns a hallucinated name into an observation the
        loop can correct on the next turn. Leaving it as text turns it into
        JSON in the user's terminal.
        """
        router = self._router()
        router._providers["local"] = ScriptedProvider(  # noqa: SLF001
            script=['{"name": "tasks.run", "arguments": {"command": "start spotify"}}']
        )
        completion = await router.complete([ChatMessage.user("x")], tools=[WEATHER_TOOL])
        assert completion.tool_calls[0].name == "tasks.run"

    async def test_a_list_of_calls_is_recovered(self) -> None:
        router = self._router()
        router._providers["local"] = ScriptedProvider(  # noqa: SLF001
            script=['[{"name": "a.one", "arguments": {}}, {"name": "a.two", "arguments": {"x": 1}}]']
        )
        completion = await router.complete([ChatMessage.user("x")], tools=[WEATHER_TOOL])
        assert [call.name for call in completion.tool_calls] == ["a.one", "a.two"]

    async def test_the_openai_wire_shape_is_recovered(self) -> None:
        """Models copy the format they were trained on."""
        router = self._router()
        router._providers["local"] = ScriptedProvider(  # noqa: SLF001
            script=['{"function": {"name": "apps.open", "arguments": "{\\"name\\": \\"spotify\\"}"}}']
        )
        completion = await router.complete([ChatMessage.user("x")], tools=[WEATHER_TOOL])
        assert completion.tool_calls[0].name == "apps.open"
        assert completion.tool_calls[0].arguments == {"name": "spotify"}

    async def test_a_json_answer_is_left_alone(self) -> None:
        """Asking for JSON must still get JSON back, not a bogus tool call."""
        router = self._router()
        router._providers["local"] = ScriptedProvider(  # noqa: SLF001
            script=['{"city": "Faro", "temperature": 21}']
        )
        completion = await router.complete([ChatMessage.user("as json")], tools=[WEATHER_TOOL])
        assert completion.tool_calls == []
        assert "Faro" in completion.text

    async def test_nothing_is_converted_when_no_tools_were_offered(self) -> None:
        router = self._router()
        router._providers["local"] = ScriptedProvider(  # noqa: SLF001
            script=['{"name": "apps.open", "arguments": {}}']
        )
        completion = await router.complete([ChatMessage.user("x")])
        assert completion.tool_calls == []
        assert completion.text.startswith("{")

    async def test_streaming_never_shows_the_json_to_the_user(self) -> None:
        """The bug as the user saw it: the object typing itself out."""
        router = self._router()
        router._providers["local"] = ScriptedProvider(script=[self.FENCED])  # noqa: SLF001

        text, completion = [], None
        async for chunk in router.stream([ChatMessage.user("x")], tools=[WEATHER_TOOL]):
            if chunk.type is ChunkType.TEXT:
                text.append(chunk.text)
            elif chunk.type is ChunkType.DONE:
                completion = chunk.completion

        assert "".join(text) == ""
        assert completion is not None
        assert completion.tool_calls[0].name == "apps.open"

    async def test_streaming_prose_is_not_held_back(self) -> None:
        """Ordinary answers must stream exactly as before, with no delay."""
        router = self._router()
        router._providers["local"] = ScriptedProvider(  # noqa: SLF001
            script=["Spotify is already open on your second monitor."]
        )
        text = [
            chunk.text
            async for chunk in router.stream([ChatMessage.user("x")], tools=[WEATHER_TOOL])
            if chunk.type is ChunkType.TEXT
        ]
        assert "".join(text) == "Spotify is already open on your second monitor."

    async def test_streamed_json_that_is_not_a_call_still_reaches_the_user(self) -> None:
        """Held text is released when it turns out to be an answer."""
        router = self._router()
        router._providers["local"] = ScriptedProvider(  # noqa: SLF001
            script=['{"city": "Faro", "temperature": 21}']
        )
        text = [
            chunk.text
            async for chunk in router.stream([ChatMessage.user("x")], tools=[WEATHER_TOOL])
            if chunk.type is ChunkType.TEXT
        ]
        assert "Faro" in "".join(text)
