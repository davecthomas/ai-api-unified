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

from ai_api_unified.completions import (
    ai_anthropic_completions as anthropic_module,
)  # noqa: E402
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
    ]


def _blocking_reply() -> Mock:
    return Mock(
        content=[Mock(spec=["type", "text"], type="text", text="Nested.")],
        stop_reason="end_turn",
        usage=Mock(input_tokens=4, output_tokens=2, cache_read_input_tokens=None),
    )


def _claude(model: str = "claude-sonnet-4-5") -> AiAnthropicCompletions:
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


# ── Finding 2: native thinking in provider_options ──────────────────────────


def test_native_thinking_option_drops_temperature() -> None:
    client = _claude()
    turn = client.send_conversation(
        "s",
        MESSAGES,
        temperature=0.4,
        provider_options={"thinking": {"type": "enabled", "budget_tokens": 2048}},
    )
    kwargs = client.client.messages.create.call_args.kwargs
    assert "temperature" not in kwargs
    assert turn.temperature is not None
    assert turn.temperature.reason == "thinking_on"


def test_native_temperature_option_wins() -> None:
    client = _claude()
    turn = client.send_conversation(
        "s",
        MESSAGES,
        temperature=0.4,
        provider_options={"thinking_level": "off", "temperature": 0.9},
    )
    assert client.client.messages.create.call_args.kwargs["temperature"] == 0.9
    assert turn.temperature is not None
    assert turn.temperature.reason == "provider_option"


# ── anthropic SDK major-version routes ──────────────────────────────────────


def test_sdk_1x_sends_temperature_in_extra_body() -> None:
    client = _claude()
    with patch.object(anthropic_module, "_anthropic_sdk_major", lambda: 1):
        turn = client.send_conversation(
            "s", MESSAGES, temperature=0.4, provider_options={"thinking_level": "off"}
        )
    kwargs = client.client.messages.create.call_args.kwargs
    assert "temperature" not in kwargs
    assert kwargs["extra_body"]["temperature"] == 0.4
    assert turn.temperature is not None and turn.temperature.applied == 0.4


def test_sdk_2x_drops_temperature() -> None:
    client = _claude()
    with patch.object(anthropic_module, "_anthropic_sdk_major", lambda: 2):
        turn = client.send_conversation(
            "s", MESSAGES, temperature=0.4, provider_options={"thinking_level": "off"}
        )
    kwargs = client.client.messages.create.call_args.kwargs
    assert "temperature" not in kwargs and "extra_body" not in kwargs
    assert turn.temperature is not None
    assert turn.temperature.reason == "api_version_rejects_temperature"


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
        client = _claude("claude-sonnet-4-5")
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


def test_streamed_turn_carries_input_flags() -> None:
    from ai_api_unified import AIConversationStreamEvent, AIFinishReason, AITurnResult
    from ai_api_unified.middleware.response_cache import _flag_streamed_turn

    events = [
        AIConversationStreamEvent(text="a"),
        AIConversationStreamEvent(
            turn=AITurnResult(text="a", finish_reason=AIFinishReason.COMPLETE)
        ),
    ]
    out = list(_flag_streamed_turn(iter(events), ["prompt_injection"], ["call_1"]))
    assert out[0].text == "a"
    assert out[1].turn is not None
    assert out[1].turn.guardrail_flags == ["prompt_injection"]
    assert out[1].turn.guardrail_flagged_tool_calls == ["call_1"]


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
