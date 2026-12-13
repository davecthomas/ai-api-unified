# test_streaming_review_fixes.py
"""
Regression tests for the PR #130 review findings: stream context isolation,
temperature decided after provider_options merge (native thinking, native
reasoning controls), the Bedrock temperature cap, include_thinking asking
Claude for summarized thinking, the anthropic SDK major-version routes for
temperature, input guardrail flags on streamed turns, and closing an
abandoned Anthropic stream.
"""

import os
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest

from ai_api_unified.ai_base import ENVELOPE_ACTIVE, TEMPERATURE_CALL
from ai_api_unified.thinking import THINKING_TEXT_REQUESTED

MESSAGES: list[dict[str, Any]] = [{"role": "user", "content": "Hi."}]

anthropic = pytest.importorskip("anthropic")

from ai_api_unified.completions.ai_anthropic_completions import (  # noqa: E402
    AiAnthropicCompletions,
)


def _ns(**kwargs: Any) -> SimpleNamespace:
    return SimpleNamespace(**kwargs)


def _text_events(text: str = "Hello") -> list[SimpleNamespace]:
    return [
        _ns(
            type="message_start",
            message=_ns(usage=_ns(input_tokens=5, cache_read_input_tokens=None)),
        ),
        _ns(
            type="content_block_start", index=0, content_block=_ns(type="text", text="")
        ),
        _ns(
            type="content_block_delta", index=0, delta=_ns(type="text_delta", text=text)
        ),
        _ns(
            type="content_block_delta", index=0, delta=_ns(type="text_delta", text="!")
        ),
        _ns(type="content_block_stop", index=0),
        _ns(
            type="message_delta",
            delta=_ns(stop_reason="end_turn"),
            usage=_ns(output_tokens=3),
        ),
        _ns(type="message_stop"),
    ]


def _blocking_reply() -> Mock:
    return Mock(
        content=[Mock(spec=["type", "text"], type="text", text="Nested.")],
        stop_reason="end_turn",
        usage=Mock(input_tokens=4, output_tokens=2, cache_read_input_tokens=None),
    )


def _claude(model: str = "claude-haiku-4-5") -> AiAnthropicCompletions:
    with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
        client = AiAnthropicCompletions(model=model)
    client.client = Mock()

    def _create(**kwargs: Any) -> Any:
        return iter(_text_events()) if kwargs.get("stream") else _blocking_reply()

    client.client.messages.create.side_effect = _create
    return client


# ── Finding 1: stream context isolation ─────────────────────────────────────


class TestContextIsolation:
    def test_nothing_leaks_into_the_caller_between_events(self) -> None:
        client = _claude()
        stream = client.send_conversation_streaming(
            "s",
            MESSAGES,
            temperature=0.3,
            provider_options={"include_thinking": True, "thinking_level": "off"},
        )
        first = next(stream)
        assert first.text == "Hello"
        assert ENVELOPE_ACTIVE.get() is False
        assert TEMPERATURE_CALL.get() is None
        assert THINKING_TEXT_REQUESTED.get() is False
        list(stream)

    def test_a_call_made_mid_stream_gets_its_own_envelope(self) -> None:
        client = _claude()
        control = client.send_conversation("s", MESSAGES)
        stream = client.send_conversation_streaming("s", MESSAGES, temperature=0.3)
        next(stream)
        nested = client.send_conversation("s", MESSAGES)
        list(stream)
        assert control.cost is not None
        assert nested.cost is not None
        assert nested.temperature is None
        assert (
            "temperature" not in client.client.messages.create.call_args_list[-2].kwargs
        )

    def test_nothing_leaks_after_break(self) -> None:
        client = _claude()
        stream = client.send_conversation_streaming("s", MESSAGES, temperature=0.3)
        for _event in stream:
            break
        assert ENVELOPE_ACTIVE.get() is False
        assert TEMPERATURE_CALL.get() is None
        assert client.send_conversation("s", MESSAGES).cost is not None


# ── Finding 5: include_thinking asks Claude for summarized thinking ─────────


class TestThinkingDisplay:
    def test_omitted_by_default_model_gets_summarized(self) -> None:
        client = _claude("claude-opus-4-8")
        client.send_conversation(
            "s", MESSAGES, provider_options={"include_thinking": True}
        )
        thinking = client.client.messages.create.call_args.kwargs["thinking"]
        assert thinking["type"] == "adaptive"
        assert thinking["display"] == "summarized"

    def test_not_sent_without_include_thinking(self) -> None:
        client = _claude("claude-opus-4-8")
        client.send_conversation("s", MESSAGES)
        assert (
            "display" not in client.client.messages.create.call_args.kwargs["thinking"]
        )

    def test_not_sent_on_models_that_return_thinking_by_default(self) -> None:
        client = _claude("claude-haiku-4-5")
        client.send_conversation(
            "s", MESSAGES, provider_options={"include_thinking": True}
        )
        assert "display" not in client.client.messages.create.call_args.kwargs.get(
            "thinking", {}
        )

    def test_disabled_thinking_gets_no_display(self) -> None:
        client = _claude("claude-opus-4-8")
        client.send_conversation(
            "s",
            MESSAGES,
            provider_options={"include_thinking": True, "thinking_level": "off"},
        )
        thinking = client.client.messages.create.call_args.kwargs.get("thinking", {})
        assert "display" not in thinking


# ── Finding 7: an abandoned stream closes the HTTP stream ───────────────────


def test_abandoned_stream_is_closed() -> None:
    client = _claude()

    class _SdkStream:
        def __init__(self) -> None:
            self.events = iter(_text_events())
            self.closed = False

        def __iter__(self) -> "_SdkStream":
            return self

        def __next__(self) -> Any:
            return next(self.events)

        def close(self) -> None:
            self.closed = True

    sdk_stream = _SdkStream()
    client.client.messages.create.side_effect = None
    client.client.messages.create.return_value = sdk_stream
    stream = client.send_conversation_streaming("s", MESSAGES)
    next(stream)
    stream.close()
    assert sdk_stream.closed is True


# ── Finding 6: input guardrail flags on the streamed turn ───────────────────


# ── Finding 3: OpenAI reasoning detection ───────────────────────────────────

openai = pytest.importorskip("openai")

from ai_api_unified.completions.ai_openai_completions import (  # noqa: E402
    AiOpenAICompletions,
    apply_openai_temperature,
)


def _chat(model: str) -> AiOpenAICompletions:
    with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
        client = AiOpenAICompletions(model=model)
    client.client = Mock()
    message = Mock(spec=["content", "tool_calls", "refusal", "model_dump"])
    message.content = "Hi."
    message.tool_calls = None
    message.refusal = None
    message.model_dump = Mock(side_effect=TypeError("test double"))
    client.client.chat.completions.create.return_value = Mock(
        choices=[Mock(message=message, finish_reason="stop")],
        usage=Mock(
            prompt_tokens=5,
            completion_tokens=2,
            total_tokens=7,
            prompt_tokens_details=Mock(cached_tokens=None),
        ),
    )
    return client


def test_native_reasoning_effort_drops_temperature() -> None:
    client = _chat("gpt-4o-mini")
    turn = client.send_conversation(
        "s", MESSAGES, temperature=0.5, provider_options={"reasoning_effort": "high"}
    )
    assert "temperature" not in client.client.chat.completions.create.call_args.kwargs
    assert turn.temperature is not None
    assert turn.temperature.reason == "model_rejects_temperature"


@pytest.mark.parametrize(
    "model,rejects",
    [
        ("o4-mini", True),
        ("gpt-5-deployment", True),
        ("my-team/gpt-6-luna", True),
        ("gpt-4o-mini", False),
        ("gpt-4.1", False),
    ],
)
def test_reasoning_model_names(model: str, rejects: bool) -> None:
    from ai_api_unified.ai_base import AIBaseCompletions

    client = Mock(model_name=model)
    client._temperature_request_kwargs = lambda **kw: (
        {} if kw["str_reject_reason"] else {"temperature": 0.5}
    )
    dict_kwargs: dict[str, Any] = {}
    apply_openai_temperature(client, dict_kwargs)
    assert ("temperature" not in dict_kwargs) is rejects
    assert AIBaseCompletions  # imported for the module's side effects only


# ── Finding 4: Bedrock caps temperature at 1.0 ──────────────────────────────

pytest.importorskip("boto3")

from ai_api_unified.completions.ai_bedrock_completions import (  # noqa: E402
    AiBedrockCompletions,
)


def test_bedrock_caps_temperature_at_one() -> None:
    with patch("ai_api_unified.ai_bedrock_base.boto3"):
        client = AiBedrockCompletions(model="amazon.nova-lite-v1:0")
    client.client = Mock()
    client.backoff_delays = [0.0]
    client._sleep_with_backoff = lambda base_delay: None
    client.client.converse.return_value = {
        "output": {"message": {"role": "assistant", "content": [{"text": "Hi."}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 5, "outputTokens": 2, "totalTokens": 7},
    }
    turn = client.send_conversation(
        "s", [{"role": "user", "content": [{"text": "Hi"}]}], temperature=1.5
    )
    assert (
        client.client.converse.call_args.kwargs["inferenceConfig"]["temperature"] == 1.0
    )
    assert turn.temperature is not None
    assert turn.temperature.reason == "clamped_to_provider_max"


# ── Second review: Bedrock nested dicts, Nova reasoning, stream cost status,
# Gemini caller temperature ─────────────────────────────────────────────────


def _nova(model: str = "amazon.nova-lite-v1:0") -> AiBedrockCompletions:
    with patch("ai_api_unified.ai_bedrock_base.boto3"):
        client = AiBedrockCompletions(model=model)
    client.client = Mock()
    client.backoff_delays = [0.0]
    client._sleep_with_backoff = lambda base_delay: None
    client.client.converse.return_value = {
        "output": {"message": {"role": "assistant", "content": [{"text": "Hi."}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 5, "outputTokens": 2, "totalTokens": 7},
    }
    return client


def test_bedrock_leaves_the_callers_options_unchanged() -> None:
    client = _nova()
    opts: dict[str, Any] = {"inferenceConfig": {"maxTokens": 300}}
    messages = [{"role": "user", "content": [{"text": "Hi"}]}]
    client.send_conversation("s", messages, temperature=0.3, provider_options=opts)
    assert opts == {"inferenceConfig": {"maxTokens": 300}}
    turn = client.send_conversation(
        "s", messages, temperature=0.9, provider_options=opts
    )
    sent = client.client.converse.call_args.kwargs["inferenceConfig"]
    assert sent == {"maxTokens": 300, "temperature": 0.9}
    assert turn.temperature is not None and turn.temperature.applied == 0.9
    client.send_conversation("s", messages, provider_options=opts)
    assert (
        "temperature" not in client.client.converse.call_args.kwargs["inferenceConfig"]
    )


def test_nova_high_reasoning_drops_temperature() -> None:
    client = _nova("us.amazon.nova-2-lite-v1:0")
    client._create_runtime_client = Mock(return_value=client.client)
    turn = client.send_conversation(
        "s",
        [{"role": "user", "content": [{"text": "Hi"}]}],
        temperature=0.5,
        provider_options={"thinking_level": "high"},
    )
    assert (
        "temperature" not in client.client.converse.call_args.kwargs["inferenceConfig"]
    )
    assert turn.temperature is not None
    assert turn.temperature.reason == "thinking_on"


def test_chain_stream_stopped_at_the_turn_is_metered_ok() -> None:
    from ai_api_unified import AiFallbackCompletions
    from ai_api_unified.completions.ai_fallback_completions import AIFallbackCandidate

    engine = _claude()
    chain = AiFallbackCompletions(
        primary=engine,
        primary_candidate=AIFallbackCandidate(engine="claude", model=str(engine.model)),
        fallback_candidates=[],
        client_builder=Mock(),
    )
    stream = chain.send_conversation_streaming("s", MESSAGES)
    turn = None
    for event in stream:
        if event.turn is not None:
            turn = event.turn
            break
    stream.close()
    assert turn is not None and turn.text == "Hello!"
    assert chain.last_request_cost is not None
    assert chain.last_request_cost.status == "ok"


pytest.importorskip("google.genai")

from ai_api_unified.completions.ai_google_gemini_completions import (  # noqa: E402
    GoogleGeminiCompletions,
)


def test_gemini_native_temperature_option_wins() -> None:
    mock_client = Mock()
    part = Mock(spec=["function_call", "text", "thought", "model_dump"])
    part.function_call = None
    part.text = "Hi."
    part.thought = None
    part.model_dump = Mock(side_effect=TypeError("test double"))
    mock_client.models.generate_content.return_value = Mock(
        candidates=[
            Mock(content=Mock(parts=[part]), finish_reason="FinishReason.STOP")
        ],
        usage_metadata=Mock(
            prompt_token_count=5,
            candidates_token_count=2,
            total_token_count=7,
            cached_content_token_count=None,
        ),
    )
    with patch.object(
        GoogleGeminiCompletions,
        "_initialize_client",
        lambda self: setattr(self, "client", mock_client),
    ):
        client = GoogleGeminiCompletions(model="gemini-2.5-flash")
    turn = client.send_conversation(
        "s", MESSAGES, temperature=0.4, provider_options={"temperature": 0.9}
    )
    config = mock_client.models.generate_content.call_args.kwargs["config"]
    assert getattr(config, "temperature", None) == 0.9
    assert turn.temperature is not None
    assert turn.temperature.reason == "provider_option"


# ── Second review ───────────────────────────────────────────────────────────


def test_always_on_claude_gets_a_display_request() -> None:
    client = _claude("claude-opus-5-5")
    client.send_conversation("s", MESSAGES, provider_options={"include_thinking": True})
    assert client.client.messages.create.call_args.kwargs["thinking"] == {
        "type": "adaptive",
        "display": "summarized",
    }


def test_an_invalid_temperature_leaves_no_call_context_behind() -> None:
    from ai_api_unified.middleware.observability_runtime import (
        get_observability_context,
    )
    from ai_api_unified.thinking import THINKING_CALL_OVERRIDE

    client = _claude()
    tags_before: dict[str, Any] = dict(get_observability_context().tags or {})
    for method in (client.send_conversation, client.send_structured_output):
        kwargs: dict[str, Any] = {
            "provider_options": {
                "thinking_level": "high",
                "include_thinking": True,
                "purpose": "summarize",
            },
            "temperature": 3.0,
        }
        with pytest.raises(ValueError, match="temperature"):
            if method == client.send_conversation:
                method("s", MESSAGES, **kwargs)
            else:
                method(response_schema={"type": "object"}, prompt="hi", **kwargs)
        assert THINKING_CALL_OVERRIDE.get() is None
        assert THINKING_TEXT_REQUESTED.get() is False
        assert TEMPERATURE_CALL.get() is None
        assert dict(get_observability_context().tags or {}) == tags_before


def test_a_native_temperature_is_recorded_as_applied() -> None:
    client = _chat("gpt-4o-mini")
    turn = client.send_conversation(
        "s", MESSAGES, temperature=0.4, provider_options={"temperature": 0.9}
    )
    assert client.client.chat.completions.create.call_args.kwargs["temperature"] == 0.9
    assert turn.temperature is not None
    assert turn.temperature.applied == 0.9
    assert turn.temperature.reason == "provider_option"


def test_an_azure_deployment_of_a_reasoning_model_drops_temperature() -> None:
    client = Mock(model_name="prod-gpt", _pricing_target=("openai", "gpt-6.1-sol"))
    client._temperature_request_kwargs = lambda **kw: (
        {} if kw["str_reject_reason"] else {"temperature": 0.5}
    )
    dict_kwargs: dict[str, Any] = {}
    apply_openai_temperature(client, dict_kwargs)
    assert "temperature" not in dict_kwargs
    # A deployment of a model that takes temperature still sends it.
    client._pricing_target = ("openai", "gpt-4.1")
    apply_openai_temperature(client, dict_kwargs)
    assert dict_kwargs == {"temperature": 0.5}


def test_gemini_structured_output_applies_the_calls_temperature() -> None:
    # The structured default (0.1) is the library's, not the caller's, so
    # it must not win over the call's temperature.
    mock_client = Mock()
    part = Mock(spec=["function_call", "text", "thought", "model_dump"])
    part.function_call = None
    part.text = '{"a": 1}'
    part.thought = None
    part.model_dump = Mock(side_effect=TypeError("test double"))
    mock_client.models.generate_content.return_value = Mock(
        candidates=[
            Mock(content=Mock(parts=[part]), finish_reason="FinishReason.STOP")
        ],
        text='{"a": 1}',
        parsed=None,
        usage_metadata=Mock(
            prompt_token_count=5,
            candidates_token_count=2,
            total_token_count=7,
            cached_content_token_count=None,
        ),
    )
    with patch.object(
        GoogleGeminiCompletions,
        "_initialize_client",
        lambda self: setattr(self, "client", mock_client),
    ):
        client = GoogleGeminiCompletions(model="gemini-2.5-flash")
    result = client.send_structured_output(
        response_schema={"type": "object"}, prompt="hi", temperature=0.7
    )
    config = mock_client.models.generate_content.call_args.kwargs["config"]
    assert config.temperature == 0.7
    assert result.temperature is not None
    assert result.temperature.applied == 0.7


def test_cancelling_an_async_stream_closes_a_stalled_provider_stream() -> None:
    import asyncio
    import threading
    import time

    from ai_api_unified import ai_base

    released = threading.Event()
    closed: list[bool] = []

    def _stalled() -> Any:
        def _close() -> None:
            closed.append(True)
            released.set()

        ai_base.register_stream_closer(_close)
        yield "first"
        # The provider stalls until the connection is closed.
        released.wait(30)
        yield "never seen"

    async def _consume() -> list[str]:
        seen: list[str] = []

        async def _run() -> None:
            async for item in ai_base.aiter_in_thread(_stalled()):
                seen.append(item)

        task = asyncio.create_task(_run())
        while not seen:
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return seen

    float_start: float = time.monotonic()
    seen = asyncio.run(_consume())
    assert seen == ["first"]
    assert closed == [True]
    assert time.monotonic() - float_start < 5


def test_the_stream_interrupter_shuts_the_socket_down() -> None:
    import socket

    from ai_api_unified.ai_base import stream_interrupter

    # Closing the response from another thread does not wake a blocked read;
    # shutting the socket down does.
    sock = Mock()
    network_stream = Mock()
    network_stream.get_extra_info.side_effect = lambda key: (
        sock if key == "socket" else None
    )
    sdk_stream = _ns(response=_ns(extensions={"network_stream": network_stream}))
    interrupt = stream_interrupter(sdk_stream)
    assert interrupt is not None
    interrupt()
    sock.shutdown.assert_called_once_with(socket.SHUT_RDWR)
    # A stream with no socket to reach gets no interrupter.
    assert stream_interrupter(_ns(response=_ns(extensions={}))) is None
    assert stream_interrupter(object()) is None


# ── Adversarial review (2026-12-04) ─────────────────────────────────────────


def _delete_tool() -> Any:
    from ai_api_unified import AITool

    return AITool(
        name="delete_file",
        description="d",
        input_schema={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    )


def _cut_off_tool_stream(str_stop: str) -> list[SimpleNamespace]:
    """A tool call cut off right after its empty first input delta."""
    return [
        _ns(
            type="message_start",
            message=_ns(usage=_ns(input_tokens=5, cache_read_input_tokens=None)),
        ),
        _ns(
            type="content_block_start",
            index=0,
            content_block=_ns(
                type="tool_use", id="toolu_1", name="delete_file", input={}
            ),
        ),
        _ns(
            type="content_block_delta",
            index=0,
            delta=_ns(type="input_json_delta", partial_json=""),
        ),
        _ns(type="content_block_stop", index=0),
        _ns(
            type="message_delta",
            delta=_ns(stop_reason=str_stop),
            usage=_ns(output_tokens=9),
        ),
        _ns(type="message_stop"),
    ]


@pytest.mark.parametrize("str_stop", ["max_tokens", "model_context_window_exceeded"])
def test_a_streamed_tool_call_cut_off_with_parsable_input_is_refused(
    str_stop: str,
) -> None:
    from ai_api_unified import AiProviderRequestError

    client = _claude()
    client.client.messages.create.side_effect = None
    client.client.messages.create.return_value = iter(_cut_off_tool_stream(str_stop))
    with pytest.raises(AiProviderRequestError, match="delete_file"):
        list(client.send_conversation_streaming("s", MESSAGES, tools=[_delete_tool()]))


def test_a_blocking_turn_cut_off_by_the_context_window_is_refused() -> None:
    from ai_api_unified import AiProviderRequestError

    client = _claude()
    client.client.messages.create.side_effect = None
    client.client.messages.create.return_value = _ns(
        content=[_ns(type="tool_use", id="toolu_1", name="delete_file", input={})],
        stop_reason="model_context_window_exceeded",
        usage=_ns(
            input_tokens=5,
            output_tokens=9,
            cache_read_input_tokens=None,
            cache_creation_input_tokens=None,
            cache_creation=None,
        ),
    )
    with pytest.raises(AiProviderRequestError, match="delete_file"):
        client.send_conversation("s", MESSAGES, tools=[_delete_tool()])


def test_a_transport_error_mid_stream_is_typed_for_failover() -> None:
    import httpx

    from ai_api_unified import AiProviderRequestError
    from ai_api_unified.ai_provider_exceptions import AiFallbackReason

    def _events() -> Any:
        yield _text_events()[0]
        raise httpx.ReadTimeout("stalled")

    client = _claude()
    client.client.messages.create.side_effect = None
    client.client.messages.create.return_value = _events()
    with pytest.raises(AiProviderRequestError) as raised:
        list(client.send_conversation_streaming("s", MESSAGES))
    assert raised.value.fallback_reason is AiFallbackReason.TIMEOUT


def test_an_interrupter_does_nothing_once_its_stream_closed() -> None:
    from ai_api_unified.ai_base import stream_interrupter

    # A closed stream's connection is back in the pool, maybe carrying
    # another request: shutting its socket would kill that request.
    sock = Mock()
    network_stream = Mock()
    network_stream.get_extra_info.side_effect = lambda key: sock
    interrupt = stream_interrupter(
        _ns(response=_ns(extensions={"network_stream": network_stream}))
    )
    assert interrupt is not None
    interrupt.mark_closed()
    interrupt()
    sock.shutdown.assert_not_called()


class _FakeSdkStream:
    """
    An SDK stream whose response exposes a socket, and which, like the real
    SDK, closes its response on its own once it has sent message_stop and is
    asked for more. At that moment it fires every registered interrupter, as
    a cancelled consumer could, and records whether any reached the socket.
    """

    def __init__(self, events: list[Any], interrupters: list[Any]) -> None:
        self.sock = Mock()
        network_stream = Mock()
        network_stream.get_extra_info.side_effect = lambda key: self.sock
        self.response = _ns(extensions={"network_stream": network_stream})
        self._events = events
        self._interrupters = interrupters
        self.shutdown_after_close: bool | None = None

    def __iter__(self) -> Any:
        yield from self._events
        # The SDK's own close: the connection goes back to the pool here.
        for interrupt in self._interrupters:
            interrupt()
        self.shutdown_after_close = self.sock.shutdown.called

    def close(self) -> None:
        pass


def test_an_interrupter_is_disarmed_before_the_sdk_closes_the_response() -> None:
    from ai_api_unified.completions import ai_anthropic_completions as module

    interrupters: list[Any] = []
    stream = _FakeSdkStream([*_text_events(), _ns(type="message_stop")], interrupters)
    client = _claude()
    client.client.messages.create.side_effect = None
    client.client.messages.create.return_value = stream
    with patch.object(module, "register_stream_closer", interrupters.append):
        events = list(client.send_conversation_streaming("s", MESSAGES))
    assert events[-1].turn is not None
    assert len(interrupters) == 1
    # Fired in the window between the SDK's close and the engine's own
    # cleanup, it does nothing: the socket may belong to another request.
    assert stream.shutdown_after_close is False
    interrupters[0]()
    stream.sock.shutdown.assert_not_called()


class _StalledSdkStream(_FakeSdkStream):
    """A stream that stalls before message_stop; the cancelled consumer's
    interrupter wakes it, and the read fails as a shut socket's would."""

    def __iter__(self) -> Any:
        import httpx

        yield _text_events()[0]
        for interrupt in self._interrupters:
            interrupt()
        raise httpx.ReadError("interrupted")


def test_an_interrupter_still_wakes_a_stream_that_has_not_finished() -> None:
    from ai_api_unified import AiProviderRequestError
    from ai_api_unified.completions import ai_anthropic_completions as module

    interrupters: list[Any] = []
    stream = _StalledSdkStream([], interrupters)
    client = _claude()
    client.client.messages.create.side_effect = None
    client.client.messages.create.return_value = stream
    with patch.object(module, "register_stream_closer", interrupters.append):
        with pytest.raises(AiProviderRequestError):
            list(client.send_conversation_streaming("s", MESSAGES))
    stream.sock.shutdown.assert_called_once()


def test_bedrock_always_on_claude_drops_temperature() -> None:
    with patch("ai_api_unified.ai_bedrock_base.boto3"):
        client = AiBedrockCompletions(model="us.anthropic.claude-mythos-1-0-v1:0")
    client.client = Mock()
    client.backoff_delays = [0.0]
    client._sleep_with_backoff = lambda base_delay: None
    client.client.converse.return_value = {
        "output": {"message": {"role": "assistant", "content": [{"text": "Hi."}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 5, "outputTokens": 2, "totalTokens": 7},
    }
    turn = client.send_conversation(
        "s", [{"role": "user", "content": [{"text": "Hi"}]}], temperature=0.2
    )
    assert (
        "temperature" not in client.client.converse.call_args.kwargs["inferenceConfig"]
    )
    assert turn.temperature is not None and turn.temperature.applied is None
