# ruff: noqa: E402

# test_anthropic_completions.py
"""
Tests for the native Anthropic API completions engine (`claude`).

Covers factory resolution, capabilities, text send_prompt, structured output,
streaming, token counting, image content assembly, pricing registry entries,
and model lifecycle enforcement, all against a mocked SDK client.
"""

import asyncio
import os
from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest

pytest.importorskip("anthropic")

from ai_api_unified.ai_base import (
    AIStructuredPrompt,
    SupportedDataType,
)
from ai_api_unified.ai_factory import AIFactory
from ai_api_unified.ai_provider_exceptions import AiProviderConfigurationError
from ai_api_unified.completions.ai_anthropic_completions import (
    AiAnthropicCompletions,
    AICompletionsCapabilitiesAnthropic,
)
from ai_api_unified.completions.ai_openai_completions import (
    AICompletionsPromptParamsOpenAI,
)
from ai_api_unified.pricing.pricing_registry import (
    PROVIDER_ANTHROPIC,
    get_model_pricing,
)


def _build_client(model: str = "claude-opus-4-8") -> AiAnthropicCompletions:
    with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
        client = AiAnthropicCompletions(model=model)
    client.client = Mock()
    return client


def _usage(
    *,
    input_tokens: int | None = 10,
    output_tokens: int | None = 5,
    cache_read_input_tokens: int | None = None,
) -> Mock:
    # A real Anthropic usage object always carries cache_read_input_tokens; set
    # it explicitly so a bare Mock does not auto-vivify a truthy child attribute.
    return Mock(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_input_tokens=cache_read_input_tokens,
    )


def _text_response(
    text: str,
    *,
    stop_reason: str = "end_turn",
    input_tokens: int = 10,
    output_tokens: int = 5,
    cache_read_input_tokens: int | None = None,
) -> Mock:
    return Mock(
        content=[
            Mock(type="thinking", thinking=""),
            Mock(type="text", text=text),
        ],
        stop_reason=stop_reason,
        usage=_usage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_input_tokens=cache_read_input_tokens,
        ),
    )


def test_factory_resolves_claude_engine() -> None:
    with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
        client = AIFactory.get_ai_completions_client(
            completions_engine="claude", model_name="claude-opus-4-8"
        )
    assert isinstance(client, AiAnthropicCompletions)


def test_missing_api_key_raises() -> None:
    with patch.dict(os.environ, {"ANTHROPIC_API_KEY": ""}):
        with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
            AiAnthropicCompletions(model="claude-opus-4-8")


class TestCapabilities:
    def test_opus_capabilities(self) -> None:
        capabilities = AICompletionsCapabilitiesAnthropic.for_model("claude-opus-4-8")
        assert capabilities.context_window_length == 1_000_000
        assert capabilities.reasoning is True
        assert capabilities.supports_streaming is True
        assert capabilities.supports_token_counting is True
        assert capabilities.supported_data_types == [
            SupportedDataType.TEXT,
            SupportedDataType.IMAGE,
        ]
        assert capabilities.pricing is not None
        assert capabilities.pricing.token_rates.input_per_1m == Decimal("5.00")

    def test_haiku_context_window(self) -> None:
        capabilities = AICompletionsCapabilitiesAnthropic.for_model("claude-haiku-4-5")
        assert capabilities.context_window_length == 200_000

    def test_model_name_is_normalized_at_construction(self) -> None:
        client = _build_client(model="  Claude-Opus-4-8  ")
        assert client.completions_model == "claude-opus-4-8"
        assert client.max_context_tokens == 1_000_000

    def test_unknown_model_gets_conservative_default(self) -> None:
        capabilities = AICompletionsCapabilitiesAnthropic.for_model("claude-unknown")
        assert (
            capabilities.context_window_length
            == AICompletionsCapabilitiesAnthropic.DEFAULT_CONTEXT_WINDOW_LENGTH
        )
        assert capabilities.pricing is None


class TestSendPrompt:
    def test_send_prompt_uses_messages_create(self) -> None:
        client = _build_client()
        client.client.messages.create.return_value = _text_response("Hello there")

        result: str = client.send_prompt("Greet me")

        assert result == "Hello there"
        create_kwargs = client.client.messages.create.call_args.kwargs
        assert create_kwargs["model"] == "claude-opus-4-8"
        assert (
            create_kwargs["max_tokens"] == AiAnthropicCompletions.SEND_PROMPT_MAX_TOKENS
        )
        assert create_kwargs["system"]
        assert create_kwargs["messages"] == [{"role": "user", "content": "Greet me"}]

    def test_send_prompt_joins_only_text_blocks(self) -> None:
        client = _build_client()
        client.client.messages.create.return_value = Mock(
            content=[
                Mock(type="thinking", thinking="internal"),
                Mock(type="text", text="Part one. "),
                Mock(type="text", text="Part two."),
            ],
            stop_reason="end_turn",
            usage=_usage(input_tokens=1, output_tokens=2),
        )

        assert client.send_prompt("Go") == "Part one. Part two."

    def test_send_prompt_raises_on_refusal(self) -> None:
        client = _build_client()
        client.client.messages.create.return_value = Mock(
            content=[],
            stop_reason="refusal",
            usage=_usage(input_tokens=5, output_tokens=0),
        )

        with pytest.raises(RuntimeError, match="refusal"):
            client.send_prompt("Do something declined")

    def test_send_prompt_rejects_oversized_image(self) -> None:
        client = _build_client()
        params = AICompletionsPromptParamsOpenAI(
            included_types=[SupportedDataType.IMAGE],
            included_data=[
                b"x" * (AiAnthropicCompletions.MAX_IMAGE_BYTES_ANTHROPIC + 1)
            ],
            included_mime_types=["image/png"],
        )

        with pytest.raises(ValueError, match="per-image"):
            client.send_prompt("Describe", other_params=params)
        client.client.messages.create.assert_not_called()

    def test_send_prompt_builds_image_content(self) -> None:
        client = _build_client()
        client.client.messages.create.return_value = _text_response("A red square")
        params = AICompletionsPromptParamsOpenAI(
            included_types=[SupportedDataType.IMAGE],
            included_data=[b"fake-image-bytes"],
            included_mime_types=["image/png"],
        )

        client.send_prompt("Describe this image", other_params=params)

        content = client.client.messages.create.call_args.kwargs["messages"][0][
            "content"
        ]
        assert content[0]["type"] == "image"
        assert content[0]["source"]["type"] == "base64"
        assert content[0]["source"]["media_type"] == "image/png"
        assert content[1] == {"type": "text", "text": "Describe this image"}


class TestStreaming:
    def test_streaming_yields_text_deltas(self) -> None:
        client = _build_client()
        client.client.messages.create.return_value = iter(
            [
                Mock(
                    type="message_start",
                    message=Mock(
                        usage=Mock(input_tokens=7, cache_read_input_tokens=None)
                    ),
                ),
                Mock(
                    type="content_block_delta",
                    delta=Mock(type="text_delta", text="Hel"),
                ),
                Mock(
                    type="content_block_delta",
                    delta=Mock(type="text_delta", text="lo"),
                ),
                Mock(
                    type="message_delta",
                    delta=Mock(stop_reason="end_turn"),
                    usage=Mock(output_tokens=2),
                ),
            ]
        )

        list_chunks: list[str] = list(client.send_prompt_streaming("Greet me"))

        assert list_chunks == ["Hel", "lo"]
        create_kwargs = client.client.messages.create.call_args.kwargs
        assert create_kwargs["stream"] is True
        assert (
            create_kwargs["max_tokens"] == AiAnthropicCompletions.STREAMING_MAX_TOKENS
        )


class _Person(AIStructuredPrompt):
    name: str | None = None
    age: int | None = None

    @staticmethod
    def get_prompt(input_text: str = "") -> str:
        return f"Extract name and age from: {input_text}"


class TestStrictSchemaPrompt:
    def test_strict_schema_prompt_parses_json_output(self) -> None:
        client = _build_client()
        client.client.messages.create.return_value = _text_response(
            '{"name": "Alice", "age": 30}'
        )

        result: Any = client.strict_schema_prompt("Extract", _Person)

        assert result.name == "Alice"
        assert result.age == 30
        create_kwargs = client.client.messages.create.call_args.kwargs
        dict_format = create_kwargs["output_config"]["format"]
        assert dict_format["type"] == "json_schema"
        assert dict_format["schema"]["additionalProperties"] is False

    def test_strict_schema_prompt_raises_on_invalid_json(self) -> None:
        client = _build_client()
        client.client.messages.create.return_value = _text_response("not json")

        with pytest.raises(ValueError, match="Invalid JSON response"):
            client.strict_schema_prompt("Extract", _Person)

    def test_schema_walker_ignores_field_named_properties(self) -> None:
        class _Cfg(AIStructuredPrompt):
            properties: dict[str, str] | None = None

            @staticmethod
            def get_prompt(input_text: str = "") -> str:
                return input_text

        dict_schema = AiAnthropicCompletions._build_output_config_schema(_Cfg)

        assert dict_schema["additionalProperties"] is False
        # The name->schema mapping must not gain a phantom property.
        assert "additionalProperties" not in dict_schema["properties"]


class _RedactingStubMiddleware:
    """Minimal PII middleware stub that redacts all input."""

    bool_enabled = True

    def process_input(self, text: str) -> str:
        return "[REDACTED]"

    def process_output(self, text: str) -> str:
        return text


class TestCountTokens:
    def test_count_tokens_uses_provider_endpoint(self) -> None:
        client = _build_client()
        client.client.messages.count_tokens.return_value = Mock(input_tokens=42)

        assert client.count_tokens("How many tokens?") == 42
        count_kwargs = client.client.messages.count_tokens.call_args.kwargs
        assert count_kwargs["model"] == "claude-opus-4-8"
        assert count_kwargs["messages"][0]["role"] == "user"

    def test_count_tokens_redacts_prompt_before_provider(self) -> None:
        # The base template redacts input before the provider hook, so the
        # counted request matches what send_prompt would submit and no
        # unredacted PII leaves the trust boundary.
        client = _build_client()
        client.pii_middleware = _RedactingStubMiddleware()
        client.client.messages.count_tokens.return_value = Mock(input_tokens=3)

        client.count_tokens("My SSN is 123-45-6789")

        count_kwargs = client.client.messages.count_tokens.call_args.kwargs
        assert count_kwargs["messages"][0]["content"] == "[REDACTED]"


class TestObservabilityIdentity:
    def test_vendor_and_engine_resolution(self) -> None:
        # provider_vendor must match the pricing-registry provider label so
        # finops cost enrichment can price claude-engine calls.
        client = _build_client()
        assert client._resolve_observability_provider_vendor() == PROVIDER_ANTHROPIC
        assert client._resolve_observability_provider_engine() == "claude"


class TestPricingAndLifecycle:
    def test_compute_completion_cost(self) -> None:
        client = _build_client()
        # 1M in * 5.00/1M + 1M out * 25.00/1M = 30.00
        assert client.compute_completion_cost(
            input_tokens=1_000_000, output_tokens=1_000_000
        ) == Decimal("30.00")

    def test_registry_prices_current_models(self) -> None:
        pricing = get_model_pricing(PROVIDER_ANTHROPIC, "claude-opus-4-8")
        assert pricing is not None
        assert pricing.token_rates.input_per_1m == Decimal("5.00")
        assert pricing.token_rates.output_per_1m == Decimal("25.00")
        assert pricing.token_rates.cached_input_per_1m == Decimal("0.50")

        haiku = get_model_pricing(PROVIDER_ANTHROPIC, "claude-haiku-4-5")
        assert haiku is not None
        assert haiku.token_rates.input_per_1m == Decimal("1.00")

    def test_retired_model_retains_pricing(self) -> None:
        # Retirement stops new calls but not cost enrichment: an entry priced
        # while it was active keeps its rates so usage recorded before the
        # withdrawal date can still be priced.
        pricing = get_model_pricing(PROVIDER_ANTHROPIC, "claude-opus-4-1")
        assert pricing is not None
        assert pricing.token_rates.input_per_1m == Decimal("15.00")

    def test_retired_model_fails_fast(self) -> None:
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
            with pytest.raises(AiProviderConfigurationError, match="retired"):
                AiAnthropicCompletions(model="claude-3-opus-20240229")

    def test_retired_opus_4_1_fails_fast_naming_replacement(self) -> None:
        # claude-opus-4-1 was withdrawn 2026-08-05: construction must raise
        # rather than warn, and the message reads as history, not a schedule.
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
            with pytest.raises(AiProviderConfigurationError) as excinfo:
                AiAnthropicCompletions(model="claude-opus-4-1")
        message = str(excinfo.value)
        assert "retired" in message
        assert "withdrawn on 2026-08-05" in message
        assert "claude-opus-5" in message


class TestLongOutputStreams:
    """A response budget above NONSTREAMING_MAX_TOKENS_THRESHOLD streams: the SDK refuses a
    request without streaming whose output could take longer than 10 minutes. A gateway that
    sent 64,000 tokens failed every Claude call this way."""

    def test_a_budget_at_the_threshold_calls_create(self) -> None:
        client = _build_client()
        client.client.messages.create.return_value = "done"
        dict_kwargs: dict[str, Any] = {
            "max_tokens": client.NONSTREAMING_MAX_TOKENS_THRESHOLD
        }
        assert client._create_message(client.client, dict_kwargs) == "done"
        client.client.messages.stream.assert_not_called()

    def test_a_budget_over_the_threshold_streams_and_returns_the_final_message(
        self,
    ) -> None:
        client = _build_client()
        final: Mock = _text_response("long")
        stream = MagicMock()
        stream.__enter__.return_value.get_final_message.return_value = final
        client.client.messages.stream.return_value = stream
        assert (
            client._create_message(client.client, {"max_tokens": 64_000, "model": "m"})
            is final
        )
        client.client.messages.create.assert_not_called()
        client.client.messages.stream.assert_called_once_with(
            max_tokens=64_000, model="m"
        )

    def test_the_async_form_streams_over_the_threshold(self) -> None:
        client = _build_client()
        final: Mock = _text_response("long")
        manager = MagicMock()
        manager.__aenter__ = AsyncMock(
            return_value=Mock(get_final_message=AsyncMock(return_value=final))
        )
        manager.__aexit__ = AsyncMock(return_value=False)
        call_client = Mock()
        call_client.messages.stream.return_value = manager
        call_client.messages.create = AsyncMock()
        result = asyncio.run(
            client._acreate_message(call_client, {"max_tokens": 64_000})
        )
        assert result is final
        call_client.messages.create.assert_not_called()

    def test_send_prompt_with_a_long_budget_streams(self) -> None:
        client = _build_client()
        stream = MagicMock()
        stream.__enter__.return_value.get_final_message.return_value = _text_response(
            "Hello there"
        )
        client.client.messages.stream.return_value = stream
        assert (
            client.send_prompt("Greet me", max_response_tokens=64_000) == "Hello there"
        )
        client.client.messages.create.assert_not_called()
        assert client.client.messages.stream.call_args.kwargs["max_tokens"] == 64_000
