# ruff: noqa: E402

# test_bedrock_open_weight_models.py
"""
Tests for the DeepSeek, Qwen, GLM, and Amazon Ergo models served on Amazon
Bedrock.

Covers the catalog and pricing entries, the per-family capability flags
(tool use, structured output, text-only input, no CountTokens, reasoning),
text extraction that skips reasoning blocks, the region hint on an invalid
model id, and the `bedrock` completions alias. All against a mocked
bedrock-runtime client.
"""

from datetime import date
from decimal import Decimal
from typing import Any
from unittest.mock import Mock, patch

import pytest

pytest.importorskip("boto3")

from botocore.exceptions import ClientError

from ai_api_unified.ai_base import AIStructuredPrompt, AITool, SupportedDataType
from ai_api_unified.ai_factory import AIFactory
from ai_api_unified.ai_provider_exceptions import (
    AiProviderCapabilityUnsupportedError,
    AiProviderRequestError,
)
from ai_api_unified.completions.ai_bedrock_completions import AiBedrockCompletions
from ai_api_unified.pricing.pricing_registry import PROVIDER_BEDROCK, get_model_pricing

WEATHER_TOOL = AITool(
    name="get_weather",
    description="Get current weather for a city.",
    input_schema={
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
)

LIST_TOOL_CAPABLE_MODELS: list[str] = [
    "deepseek.v3.2",
    "qwen.qwen3-next-80b-a3b",
    "qwen.qwen3-235b-a22b-2507-v1:0",
    "qwen.qwen3-coder-next",
    "qwen.qwen3-32b-v1:0",
    "zai.glm-5",
    "zai.glm-4.7",
    "zai.glm-4.7-flash",
    "us.amazon.ergo-1.0",
    "global.amazon.ergo-1.0",
]
LIST_ALL_MODELS: list[str] = [*LIST_TOOL_CAPABLE_MODELS, "us.deepseek.r1-v1:0"]


def _build_client(model: str) -> AiBedrockCompletions:
    with patch("ai_api_unified.ai_bedrock_base.boto3"):
        client = AiBedrockCompletions(model=model)
    client.client = Mock()
    # Structured output waits longer, on a client of its own.
    client._create_runtime_client = Mock(return_value=client.client)
    client.backoff_delays = [0.0]
    client._sleep_with_backoff = lambda base_delay: None
    return client


def _converse_response(content: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "output": {"message": {"role": "assistant", "content": content}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 9, "outputTokens": 4, "totalTokens": 13},
    }


class TestCatalogAndPricing:
    @pytest.mark.parametrize("str_model", LIST_ALL_MODELS)
    def test_model_is_listed_with_context_window(self, str_model: str) -> None:
        client = _build_client(str_model)
        assert str_model in client.list_model_names
        assert client.max_context_tokens > 0

    @pytest.mark.parametrize("str_model", LIST_ALL_MODELS)
    def test_model_is_priced(self, str_model: str) -> None:
        pricing = get_model_pricing(PROVIDER_BEDROCK, str_model)
        assert pricing is not None
        assert pricing.token_rates.input_per_1m > 0
        assert pricing.token_rates.output_per_1m is not None

    def test_deepseek_v3_2_rates(self) -> None:
        pricing = get_model_pricing(PROVIDER_BEDROCK, "deepseek.v3.2")
        assert pricing is not None
        assert pricing.token_rates.input_per_1m == Decimal("0.62")
        assert pricing.token_rates.output_per_1m == Decimal("1.85")


class TestCapabilities:
    @pytest.mark.parametrize("str_model", LIST_TOOL_CAPABLE_MODELS)
    def test_tool_use_and_structured_output(self, str_model: str) -> None:
        capabilities = _build_client(str_model).capabilities
        assert capabilities.supports_tool_use is True
        assert capabilities.supports_structured_output is True

    @pytest.mark.parametrize("str_model", LIST_ALL_MODELS)
    def test_text_only_and_no_token_counting(self, str_model: str) -> None:
        capabilities = _build_client(str_model).capabilities
        assert capabilities.supported_data_types == [SupportedDataType.TEXT]
        assert capabilities.supports_token_counting is False
        assert capabilities.supports_streaming is True

    def test_deepseek_r1_has_no_tools_but_reasons(self) -> None:
        capabilities = _build_client("us.deepseek.r1-v1:0").capabilities
        assert capabilities.supports_tool_use is False
        assert capabilities.supports_structured_output is False
        assert capabilities.reasoning is True

    def test_nova_capabilities_unchanged(self) -> None:
        capabilities = _build_client("amazon.nova-lite-v1:0").capabilities
        assert capabilities.supports_token_counting is True
        assert SupportedDataType.IMAGE in capabilities.supported_data_types
        assert capabilities.reasoning is False

    def test_count_tokens_is_refused_before_the_request(self) -> None:
        client = _build_client("deepseek.v3.2")
        with pytest.raises(AiProviderCapabilityUnsupportedError):
            client.count_tokens("hello")
        client.client.count_tokens.assert_not_called()

    def test_tools_on_r1_are_refused_before_the_request(self) -> None:
        client = _build_client("us.deepseek.r1-v1:0")
        messages = [{"role": "user", "content": [{"text": "Weather?"}]}]
        with pytest.raises(AiProviderCapabilityUnsupportedError):
            client.send_conversation("sys", messages, tools=[WEATHER_TOOL])
        client.client.converse.assert_not_called()


class TestResponseHandling:
    def test_send_prompt_skips_a_leading_reasoning_block(self) -> None:
        client = _build_client("us.deepseek.r1-v1:0")
        client.client.converse.return_value = _converse_response(
            [
                {"reasoningContent": {"reasoningText": {"text": "thinking..."}}},
                {"text": "ok"},
            ]
        )
        assert client.send_prompt("Reply with ok") == "ok"

    def test_send_prompt_joins_split_text_blocks(self) -> None:
        client = _build_client("zai.glm-5")
        client.client.converse.return_value = _converse_response(
            [{"text": "hel"}, {"text": "lo"}]
        )
        assert client.send_prompt("Say hello") == "hello"

    def test_tool_call_turn_on_deepseek(self) -> None:
        client = _build_client("deepseek.v3.2")
        client.client.converse.return_value = {
            **_converse_response(
                [
                    {"text": "Checking."},
                    {
                        "toolUse": {
                            "toolUseId": "t1",
                            "name": "get_weather",
                            "input": {"city": "Paris"},
                        }
                    },
                ]
            ),
            "stopReason": "tool_use",
        }
        messages = [{"role": "user", "content": [{"text": "Weather in Paris?"}]}]
        turn = client.send_conversation("sys", messages, tools=[WEATHER_TOOL])
        assert turn.tool_calls[0].name == "get_weather"
        assert turn.tool_calls[0].input == {"city": "Paris"}


class TestRegionHint:
    def test_invalid_model_id_names_the_region(self) -> None:
        client = _build_client("qwen.qwen3-235b-a22b-2507-v1:0")
        client.client.converse.side_effect = ClientError(
            {
                "Error": {
                    "Code": "ValidationException",
                    "Message": "The provided model identifier is invalid.",
                },
                "ResponseMetadata": {"HTTPStatusCode": 400},
            },
            "Converse",
        )
        messages = [{"role": "user", "content": [{"text": "hi"}]}]
        with pytest.raises(AiProviderRequestError, match="AWS_REGION"):
            client.send_conversation("sys", messages)

    def test_other_errors_carry_no_hint(self) -> None:
        client = _build_client("zai.glm-5")
        client.client.converse.side_effect = ClientError(
            {
                "Error": {"Code": "AccessDeniedException", "Message": "denied"},
                "ResponseMetadata": {"HTTPStatusCode": 403},
            },
            "Converse",
        )
        messages = [{"role": "user", "content": [{"text": "hi"}]}]
        with pytest.raises(AiProviderRequestError) as exception_info:
            client.send_conversation("sys", messages)
        assert "AWS_REGION" not in str(exception_info.value)


class TestBedrockAlias:
    def test_bedrock_engine_resolves_to_the_bedrock_client(self) -> None:
        with patch("ai_api_unified.ai_bedrock_base.boto3"):
            client = AIFactory.get_ai_completions_client(
                model_name="zai.glm-5", completions_engine="bedrock"
            )
        assert isinstance(client, AiBedrockCompletions)
        assert client.completions_model == "zai.glm-5"


class TestRequestsPassBotocoreValidation:
    """
    Mocked tests replace the client wholesale, so botocore never checks the
    request shape. These use a real bedrock-runtime client with a Stubber,
    which runs botocore's own parameter validation before returning the
    canned response. That is what caught the structured-output schema being
    sent as a dict instead of the JSON string Converse requires.
    """

    @staticmethod
    def _stubbed_client(model: str) -> tuple[AiBedrockCompletions, Any]:
        import boto3
        from botocore.stub import Stubber

        runtime = boto3.client(
            "bedrock-runtime",
            region_name="us-east-1",
            aws_access_key_id="testing",
            aws_secret_access_key="testing",
        )
        stubber = Stubber(runtime)
        client = AiBedrockCompletions(model=model, bedrock_client=runtime)
        client.backoff_delays = [0.0]
        client._sleep_with_backoff = lambda base_delay: None
        return client, stubber

    def test_structured_output_request_is_valid(self) -> None:
        import json

        client, stubber = self._stubbed_client("zai.glm-5")
        stubber.add_response(
            "converse",
            {
                "output": {
                    "message": {
                        "role": "assistant",
                        "content": [{"text": json.dumps({"city": "Paris"})}],
                    }
                },
                "stopReason": "end_turn",
                "usage": {"inputTokens": 5, "outputTokens": 3, "totalTokens": 8},
                "metrics": {"latencyMs": 10},
            },
        )
        schema = {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": False,
        }
        with stubber:
            result = client.send_structured_output("Capital?", response_schema=schema)
        assert result.data == {"city": "Paris"}

    def test_tool_conversation_request_is_valid(self) -> None:
        client, stubber = self._stubbed_client("deepseek.v3.2")
        stubber.add_response(
            "converse",
            {
                "output": {
                    "message": {"role": "assistant", "content": [{"text": "ok"}]}
                },
                "stopReason": "end_turn",
                "usage": {"inputTokens": 5, "outputTokens": 1, "totalTokens": 6},
                "metrics": {"latencyMs": 10},
            },
        )
        messages = [{"role": "user", "content": [{"text": "hi"}]}]
        with stubber:
            turn = client.send_conversation("sys", messages, tools=[WEATHER_TOOL])
        assert turn.text == "ok"


class _Capital(AIStructuredPrompt):
    city: str | None = None

    @staticmethod
    def get_prompt(input_text: str = "") -> str:
        return input_text


class TestStrictSchemaPrompt:
    def test_open_weight_models_use_native_structured_output(self) -> None:
        client = _build_client("zai.glm-5")
        client.client.converse.return_value = _converse_response(
            [{"text": '{"city": "Paris"}'}]
        )
        result = client.strict_schema_prompt("Capital of France?", _Capital)
        assert result.city == "Paris"
        kwargs = client.client.converse.call_args.kwargs
        assert "outputConfig" in kwargs
        # The legacy path's prefill and stop sequence are rejected by these models.
        assert "stopSequences" not in kwargs.get("inferenceConfig", {})
        assert kwargs["messages"][-1]["role"] == "user"

    def test_r1_uses_a_plain_request_and_extracts_the_json(self) -> None:
        client = _build_client("us.deepseek.r1-v1:0")
        client.client.converse.return_value = _converse_response(
            [
                {"text": 'Here it is:\n```json\n{"city": "Paris"}\n```'},
                {"reasoningContent": {"reasoningText": {"text": "thinking"}}},
            ]
        )
        result = client.strict_schema_prompt("Capital of France?", _Capital)
        assert result.city == "Paris"
        kwargs = client.client.converse.call_args.kwargs
        assert kwargs["messages"][-1]["role"] == "user"
        assert "stopSequences" not in kwargs["inferenceConfig"]
        assert "outputConfig" not in kwargs


class TestAmazonErgo:
    @pytest.mark.parametrize(
        ("str_model", "str_input", "str_cached", "str_write", "str_output"),
        [
            ("us.amazon.ergo-1.0", "1.10", "0.033", "1.375", "3.30"),
            ("global.amazon.ergo-1.0", "1.00", "0.03", "1.25", "3.00"),
        ],
    )
    def test_rates_per_inference_profile(
        self,
        str_model: str,
        str_input: str,
        str_cached: str,
        str_write: str,
        str_output: str,
    ) -> None:
        pricing = get_model_pricing(PROVIDER_BEDROCK, str_model)
        assert pricing is not None
        assert pricing.token_rates.input_per_1m == Decimal(str_input)
        assert pricing.token_rates.cached_input_per_1m == Decimal(str_cached)
        assert pricing.token_rates.cache_write_5m_per_1m == Decimal(str_write)
        assert pricing.token_rates.output_per_1m == Decimal(str_output)

    def test_capabilities(self) -> None:
        client = _build_client("global.amazon.ergo-1.0")
        capabilities = client.capabilities
        assert client.max_context_tokens == 1_000_000
        assert capabilities.reasoning is True
        assert capabilities.accepts_conversation_images is False
        assert capabilities.implicit_prompt_caching is True
        assert capabilities.supports_prompt_cache_hint is True
        assert capabilities.supports_prompt_cache_1h_ttl is False
        assert capabilities.knowledge_cutoff_date == date(2026, 5, 1)
        # Always reasons, with no thinking control on Converse.
        assert capabilities.thinking is None

    def test_other_models_have_no_knowledge_cutoff(self) -> None:
        capabilities = _build_client("zai.glm-5").capabilities
        assert capabilities.knowledge_cutoff_date is None

    @pytest.mark.parametrize(
        "str_model", ["us.amazon.ergo-1.0", "us.anthropic.claude-opus-5-5"]
    )
    def test_send_prompt_sends_no_sampling_parameters(self, str_model: str) -> None:
        client = _build_client(str_model)
        client.client.converse.return_value = _converse_response([{"text": "ok"}])
        client.send_prompt("Reply with ok")
        dict_inference = client.client.converse.call_args.kwargs["inferenceConfig"]
        assert "temperature" not in dict_inference
        assert "topP" not in dict_inference

    def test_streaming_sends_no_sampling_parameters(self) -> None:
        client = _build_client("us.amazon.ergo-1.0")
        client.client.converse_stream.return_value = {
            "stream": [
                {"contentBlockDelta": {"delta": {"text": "ok"}}},
                {"messageStop": {"stopReason": "end_turn"}},
            ]
        }
        assert "".join(client.send_prompt_streaming("Reply with ok")) == "ok"
        dict_kwargs = client.client.converse_stream.call_args.kwargs
        assert "temperature" not in dict_kwargs["inferenceConfig"]
        assert "topP" not in dict_kwargs["inferenceConfig"]
        assert dict_kwargs["inferenceConfig"]["maxTokens"] == 8192

    def test_other_models_keep_the_default_sampling_parameters(self) -> None:
        client = _build_client("zai.glm-5")
        client.client.converse.return_value = _converse_response([{"text": "ok"}])
        client.send_prompt("Reply with ok")
        dict_inference = client.client.converse.call_args.kwargs["inferenceConfig"]
        assert dict_inference["temperature"] == 0.2
        assert dict_inference["topP"] == 0.85

    def test_send_prompt_without_a_cap_sends_the_model_floor(self) -> None:
        client = _build_client("us.amazon.ergo-1.0")
        client.client.converse.return_value = _converse_response([{"text": "ok"}])
        assert client.send_prompt("Reply with ok") == "ok"
        kwargs = client.client.converse.call_args.kwargs
        assert kwargs["inferenceConfig"]["maxTokens"] == 8192

    def test_send_prompt_keeps_a_caller_cap(self) -> None:
        client = _build_client("us.amazon.ergo-1.0")
        client.client.converse.return_value = _converse_response([{"text": "ok"}])
        client.send_prompt("Reply with ok", max_response_tokens=300)
        kwargs = client.client.converse.call_args.kwargs
        assert kwargs["inferenceConfig"]["maxTokens"] == 300

    def test_send_conversation_without_a_cap_sends_the_model_floor(self) -> None:
        client = _build_client("us.amazon.ergo-1.0")
        client.client.converse.return_value = _converse_response([{"text": "ok"}])
        messages = [{"role": "user", "content": [{"text": "Hi"}]}]
        client.send_conversation("sys", messages)
        kwargs = client.client.converse.call_args.kwargs
        assert kwargs["inferenceConfig"]["maxTokens"] == 8192

    def test_other_models_keep_the_engine_default(self) -> None:
        client = _build_client("zai.glm-5")
        client.client.converse.return_value = _converse_response([{"text": "ok"}])
        client.send_prompt("Reply with ok")
        kwargs = client.client.converse.call_args.kwargs
        assert kwargs["inferenceConfig"]["maxTokens"] == 256
