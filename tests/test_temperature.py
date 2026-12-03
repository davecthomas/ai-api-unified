# test_temperature.py
"""
Mocked tests for the provider-neutral `temperature` argument on
send_conversation, send_structured_output, and send_conversation_streaming:
validation, each engine's request field, the models and modes that drop it,
the Anthropic clamp, the result's AITemperatureResolution, and forwarding
through a fallback chain.
"""

import os
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest

from ai_api_unified import AIFinishReason, AITurnResult

MESSAGES: list[dict[str, Any]] = [{"role": "user", "content": "Name a color."}]
SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"color": {"type": "string"}},
    "required": ["color"],
}

anthropic = pytest.importorskip("anthropic")

from ai_api_unified.completions.ai_anthropic_completions import (  # noqa: E402
    AiAnthropicCompletions,
)


def _claude(model: str) -> AiAnthropicCompletions:
    with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
        client = AiAnthropicCompletions(model=model)
    client.client = Mock()
    client.client.messages.create.return_value = Mock(
        content=[Mock(spec=["type", "text"], type="text", text="Blue.")],
        stop_reason="end_turn",
        usage=Mock(input_tokens=5, output_tokens=2, cache_read_input_tokens=None),
    )
    return client


def _sent(client: Any) -> dict[str, Any]:
    return client.client.messages.create.call_args.kwargs


class TestValidation:
    @pytest.mark.parametrize("value", [-0.1, 2.5, True, "0.5"])
    def test_out_of_range_or_wrong_type_raises(self, value: Any) -> None:
        with pytest.raises(ValueError, match="temperature"):
            _claude("claude-sonnet-4-5").send_conversation(
                "s", MESSAGES, temperature=value
            )

    def test_streaming_validates_before_the_stream_opens(self) -> None:
        with pytest.raises(ValueError, match="temperature"):
            _claude("claude-sonnet-4-5").send_conversation_streaming(
                "s", MESSAGES, temperature=3
            )

    def test_unset_temperature_sends_nothing_and_records_nothing(self) -> None:
        client = _claude("claude-sonnet-4-5")
        turn = client.send_conversation(
            "s", MESSAGES, provider_options={"thinking_level": "off"}
        )
        assert "temperature" not in _sent(client)
        assert turn.temperature is None


API_VERSION_REASON = "api_version_rejects_temperature"


class TestAnthropic:
    """anthropic SDK 2.x sends API version 2026-10-21, which rejects sampling
    fields on every model, so claude records a temperature and never sends it."""

    @staticmethod
    def _assert_not_sent(client: Any) -> None:
        sent = _sent(client)
        assert "temperature" not in sent
        assert "temperature" not in (sent.get("extra_body") or {})

    def test_never_sent_with_thinking_off(self, caplog) -> None:
        client = _claude("claude-sonnet-4-5")
        turn = client.send_conversation(
            "s", MESSAGES, temperature=0.4, provider_options={"thinking_level": "off"}
        )
        self._assert_not_sent(client)
        assert turn.temperature is not None
        assert (
            turn.temperature.requested,
            turn.temperature.applied,
            turn.temperature.reason,
        ) == (0.4, None, API_VERSION_REASON)
        assert "TEMPERATURE" in caplog.text

    def test_never_sent_while_thinking(self) -> None:
        client = _claude("claude-opus-4-8")
        turn = client.send_conversation("s", MESSAGES, temperature=0.4)
        self._assert_not_sent(client)
        assert turn.temperature is not None
        assert turn.temperature.reason == API_VERSION_REASON

    def test_caller_extra_body_temperature_wins(self) -> None:
        client = _claude("claude-sonnet-4-5")
        turn = client.send_conversation(
            "s",
            MESSAGES,
            temperature=0.4,
            provider_options={
                "thinking_level": "off",
                "extra_body": {"temperature": 0.9},
            },
        )
        assert _sent(client)["extra_body"] == {"temperature": 0.9}
        assert turn.temperature is not None
        assert turn.temperature.reason == "provider_option"

    def test_structured_output_records_temperature(self) -> None:
        client = _claude("claude-sonnet-4-5")
        client.client.messages.create.return_value = Mock(
            content=[
                Mock(spec=["type", "text"], type="text", text='{"color": "blue"}')
            ],
            stop_reason="end_turn",
            usage=Mock(input_tokens=5, output_tokens=2, cache_read_input_tokens=None),
        )
        result = client.send_structured_output(
            "Name a color.",
            response_schema=SCHEMA,
            temperature=0.2,
            provider_options={"thinking_level": "off"},
        )
        self._assert_not_sent(client)
        assert result.temperature is not None
        assert result.temperature.reason == API_VERSION_REASON

    def test_streamed_turn_records_temperature(self) -> None:
        client = _claude("claude-opus-4-8")
        # The smallest complete stream: only the terminal event.
        client.client.messages.create.return_value = iter(
            [SimpleNamespace(type="message_stop")]
        )
        events = list(
            client.send_conversation_streaming("s", MESSAGES, temperature=0.3)
        )
        turn = events[-1].turn
        assert turn is not None and turn.temperature is not None
        assert turn.temperature.reason == API_VERSION_REASON
        self._assert_not_sent(client)


# ── OpenAI chat and Responses ───────────────────────────────────────────────

openai = pytest.importorskip("openai")

from ai_api_unified.completions.ai_openai_completions import (  # noqa: E402
    AiOpenAICompletions,
)
from ai_api_unified.completions.ai_openai_responses_completions import (  # noqa: E402
    AiOpenAIResponsesCompletions,
)


def _chat(model: str) -> AiOpenAICompletions:
    with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
        client = AiOpenAICompletions(model=model)
    client.client = Mock()
    message = Mock(spec=["content", "tool_calls", "refusal", "model_dump"])
    message.content = "Blue."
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


def _responses(model: str) -> AiOpenAIResponsesCompletions:
    with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
        client = AiOpenAIResponsesCompletions(model=model)
    client.client = Mock()
    client.client.responses.create.return_value = Mock(
        output=[],
        output_text="Blue.",
        status="completed",
        usage=Mock(
            input_tokens=5,
            output_tokens=2,
            total_tokens=7,
            input_tokens_details=Mock(cached_tokens=None),
        ),
    )
    return client


class TestOpenAI:
    def test_chat_applies_on_a_non_reasoning_model(self) -> None:
        client = _chat("gpt-4o-mini")
        turn = client.send_conversation("s", MESSAGES, temperature=1.7)
        assert (
            client.client.chat.completions.create.call_args.kwargs["temperature"] == 1.7
        )
        assert turn.temperature is not None and turn.temperature.applied == 1.7

    def test_chat_drops_on_a_reasoning_model(self) -> None:
        client = _chat("gpt-5.6-luna")
        turn = client.send_conversation("s", MESSAGES, temperature=0.5)
        assert (
            "temperature" not in client.client.chat.completions.create.call_args.kwargs
        )
        assert turn.temperature is not None
        assert turn.temperature.reason == "model_rejects_temperature"

    def test_responses_applies_on_a_non_reasoning_model(self) -> None:
        client = _responses("gpt-4o-mini")
        client.send_conversation("s", MESSAGES, temperature=0.6)
        assert client.client.responses.create.call_args.kwargs["temperature"] == 0.6

    def test_responses_drops_on_a_reasoning_model(self) -> None:
        client = _responses("gpt-5.6-luna")
        turn = client.send_conversation("s", MESSAGES, temperature=0.6)
        assert "temperature" not in client.client.responses.create.call_args.kwargs
        assert turn.temperature is not None and turn.temperature.applied is None


# ── Gemini and Bedrock ──────────────────────────────────────────────────────

pytest.importorskip("google.genai")

from ai_api_unified.completions.ai_google_gemini_completions import (  # noqa: E402
    GoogleGeminiCompletions,
)


class TestGemini:
    def test_config_carries_temperature(self) -> None:
        mock_client = Mock()
        part = Mock(spec=["function_call", "text", "thought", "model_dump"])
        part.function_call = None
        part.text = "Blue."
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
        turn = client.send_conversation("s", MESSAGES, temperature=0.4)
        config = mock_client.models.generate_content.call_args.kwargs["config"]
        assert getattr(config, "temperature", None) == 0.4
        assert turn.temperature is not None and turn.temperature.applied == 0.4


pytest.importorskip("boto3")

from ai_api_unified.completions.ai_bedrock_completions import (  # noqa: E402
    AiBedrockCompletions,
)


def _converse_reply() -> dict[str, Any]:
    return {
        "output": {"message": {"role": "assistant", "content": [{"text": "Blue."}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 5, "outputTokens": 2, "totalTokens": 7},
    }


def _bedrock(model: str) -> AiBedrockCompletions:
    with patch("ai_api_unified.ai_bedrock_base.boto3"):
        client = AiBedrockCompletions(model=model)
    client.client = Mock()
    client.backoff_delays = [0.0]
    client._sleep_with_backoff = lambda base_delay: None
    client.client.converse.return_value = _converse_reply()
    return client


class TestBedrock:
    def test_inference_config_carries_temperature(self) -> None:
        client = _bedrock("amazon.nova-lite-v1:0")
        turn = client.send_conversation(
            "s", [{"role": "user", "content": [{"text": "Color?"}]}], temperature=0.5
        )
        assert (
            client.client.converse.call_args.kwargs["inferenceConfig"]["temperature"]
            == 0.5
        )
        assert turn.temperature is not None and turn.temperature.applied == 0.5


# ── Forwarding through a fallback chain ─────────────────────────────────────

from ai_api_unified import (  # noqa: E402
    AIBaseCompletions,
    AICompletionsCapabilitiesBase,
    AiFallbackCompletions,
)
from ai_api_unified.completions.ai_fallback_completions import (  # noqa: E402
    AIFallbackCandidate,
)


class _NoControlEngine(AIBaseCompletions):
    """An engine whose request builder has no temperature field."""

    @property
    def capabilities(self) -> AICompletionsCapabilitiesBase:
        return AICompletionsCapabilitiesBase(
            context_window_length=1000, supports_tool_use=True, supports_async=True
        )

    @property
    def list_model_names(self) -> list[str]:
        return [str(self.model)]

    @property
    def max_context_tokens(self) -> int:
        return 1000

    def send_prompt(self, prompt: str, **kwargs: Any) -> str:
        return "ok"

    def strict_schema_prompt(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def _send_conversation_provider(self, **kwargs: Any) -> AITurnResult:
        return AITurnResult(text="ok", finish_reason=AIFinishReason.COMPLETE)


def test_fallback_chain_forwards_temperature() -> None:
    engine = _NoControlEngine(model="m")
    chain = AiFallbackCompletions(
        primary=engine,
        primary_candidate=AIFallbackCandidate(engine="fake", model="m"),
        fallback_candidates=[],
        client_builder=Mock(),
    )
    turn = chain.send_conversation("s", MESSAGES, temperature=0.7)
    assert turn.temperature is not None
    assert (turn.temperature.requested, turn.temperature.reason) == (
        0.7,
        "no_temperature_control",
    )


def test_async_conversation_records_temperature() -> None:
    import asyncio
    from unittest.mock import AsyncMock

    client = _claude("claude-sonnet-4-5")
    client._async_client = Mock()
    client._async_client.messages.create = AsyncMock(
        return_value=client.client.messages.create.return_value
    )
    with patch.object(
        type(client), "_async_client_for_call", lambda self, **kw: client._async_client
    ):
        turn = asyncio.run(
            client.asend_conversation(
                "s",
                MESSAGES,
                temperature=0.3,
                provider_options={"thinking_level": "off"},
            )
        )
    assert "temperature" not in client._async_client.messages.create.call_args.kwargs
    assert turn.temperature is not None
    assert (turn.temperature.requested, turn.temperature.reason) == (
        0.3,
        API_VERSION_REASON,
    )
