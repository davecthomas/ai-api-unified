# ruff: noqa: E402

# test_bedrock_claude_structured_output.py
"""
Tests for structured output on the Claude 5 models on Amazon Bedrock.

send_structured_output reaches Converse outputConfig on every Claude model the
library lists, the classifier runs on it, and strict_schema_prompt keeps its
plain request on Claude 5, which takes images, the call's thinking level, and
schemas past AWS's structured output limits. All against a mocked runtime.
"""

import json
from typing import Any
from unittest.mock import Mock, patch

import pytest

pytest.importorskip("boto3")

from pydantic import create_model

from ai_api_unified import (
    AIClassificationChoice,
    AICompletionsPromptParamsBase,
    AIModelCapability,
    AIThinkingLevel,
    SupportedDataType,
    get_model_catalog,
    media_part,
)
from ai_api_unified.ai_base import AIStructuredPrompt
from ai_api_unified.ai_provider_exceptions import AiProviderCapabilityUnsupportedError
from ai_api_unified.classification.ai_structured_output_classifier import (
    AiStructuredOutputClassifier,
)
from ai_api_unified.completions.ai_bedrock_completions import AiBedrockCompletions

LIST_CLAUDE_MODELS: list[str] = [
    "us.anthropic.claude-fable-5-2",
    "us.anthropic.claude-fable-5-1",
    "us.anthropic.claude-opus-5-6",
    "us.anthropic.claude-sonnet-5-6",
    "us.anthropic.claude-opus-5-5",
    "us.anthropic.claude-sonnet-5-5",
    "us.anthropic.claude-haiku-5-5",
    "us.anthropic.claude-opus-5",
    "us.anthropic.claude-sonnet-5",
]
PNG: bytes = b"\x89PNG\r\n\x1a\nfake-png"
SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "city": {"type": "string"},
        "population": {"type": "integer", "minimum": 1},
    },
    "required": ["city", "population"],
}


class _Prompt(AIStructuredPrompt):
    @staticmethod
    def get_prompt(input_text: str = "") -> str:
        return input_text


class _Capital(_Prompt):
    city: str | None = None


def _build_client(
    str_model: str, str_reply: str = '{"city": "Paris"}'
) -> AiBedrockCompletions:
    with patch("ai_api_unified.ai_bedrock_base.boto3"):
        client = AiBedrockCompletions(model=str_model)
    client.client = Mock()
    # Structured output waits longer, on a client of its own.
    client._create_runtime_client = Mock(return_value=client.client)
    client.backoff_delays = [0.0]
    client._sleep_with_backoff = lambda base_delay: None
    client.client.converse.return_value = {
        "output": {"message": {"role": "assistant", "content": [{"text": str_reply}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 9, "outputTokens": 4, "totalTokens": 13},
    }
    return client


def _request(client: AiBedrockCompletions) -> dict[str, Any]:
    return client.client.converse.call_args.kwargs


def _sent_schema(kwargs: dict[str, Any]) -> dict[str, Any]:
    text_format: dict[str, Any] = kwargs["outputConfig"]["textFormat"]
    assert text_format["type"] == "json_schema"
    return json.loads(text_format["structure"]["jsonSchema"]["schema"])


def test_the_list_covers_every_bedrock_claude_model() -> None:
    client = _build_client(LIST_CLAUDE_MODELS[0])
    assert LIST_CLAUDE_MODELS == [
        str_model for str_model in client.list_model_names if "claude" in str_model
    ]


class TestSendStructuredOutput:
    @pytest.mark.parametrize("str_model", LIST_CLAUDE_MODELS)
    def test_sends_the_schema_in_the_form_claude_accepts(self, str_model: str) -> None:
        client = _build_client(str_model, '{"city": "Paris", "population": 2100000}')
        assert client.capabilities.supports_structured_output is True
        result = client.send_structured_output("Capital?", response_schema=SCHEMA)
        assert result.data == {"city": "Paris", "population": 2100000}
        kwargs = _request(client)
        schema = _sent_schema(kwargs)
        assert schema["additionalProperties"] is False
        # Claude rejects number bounds, so this one moves to the description.
        assert "minimum" not in schema["properties"]["population"]
        assert "1" in schema["properties"]["population"]["description"]
        assert kwargs["messages"][-1]["role"] == "user"
        assert set(kwargs["inferenceConfig"]) == {"maxTokens"}

    @pytest.mark.parametrize("str_model", LIST_CLAUDE_MODELS)
    def test_the_request_passes_botocore_validation(self, str_model: str) -> None:
        import boto3
        from botocore.stub import Stubber

        runtime = boto3.client(
            "bedrock-runtime",
            region_name="us-east-1",
            aws_access_key_id="testing",
            aws_secret_access_key="testing",
        )
        stubber = Stubber(runtime)
        stubber.add_response(
            "converse",
            {
                "output": {
                    "message": {
                        "role": "assistant",
                        "content": [{"text": '{"city": "Paris"}'}],
                    }
                },
                "stopReason": "end_turn",
                "usage": {"inputTokens": 5, "outputTokens": 3, "totalTokens": 8},
                "metrics": {"latencyMs": 10},
            },
        )
        client = AiBedrockCompletions(model=str_model, bedrock_client=runtime)
        client.backoff_delays = [0.0]
        with stubber:
            result = client.send_structured_output("Capital?", response_model=_Capital)
        assert result.data is not None and result.data["city"] == "Paris"

    def test_sends_an_image_beside_the_schema(self) -> None:
        client = _build_client("us.anthropic.claude-opus-5-6")
        client.send_structured_output(
            response_model=_Capital,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Which city?"},
                        media_part(PNG, "image/png"),
                    ],
                }
            ],
        )
        kwargs = _request(client)
        assert "outputConfig" in kwargs
        assert [list(block) for block in kwargs["messages"][0]["content"]] == [
            ["text"],
            ["image"],
        ]

    @pytest.mark.parametrize("str_model", ["amazon.nova-lite-v1:0", "deepseek.r1-v1:0"])
    def test_models_without_it_are_still_refused(self, str_model: str) -> None:
        client = _build_client(str_model)
        with pytest.raises(AiProviderCapabilityUnsupportedError):
            client.send_structured_output("Capital?", response_schema=SCHEMA)
        client.client.converse.assert_not_called()


class TestWaitForANewSchema:
    """AWS can take about 90 seconds to prepare a schema it has not seen."""

    @pytest.mark.parametrize("str_model", ["us.anthropic.claude-opus-5-6", "zai.glm-5"])
    def test_waits_longer_than_the_sdk_default(self, str_model: str) -> None:
        client = _build_client(str_model)
        for _ in range(2):
            client.send_structured_output("Capital?", response_model=_Capital)
        # One client, kept for later calls.
        client._create_runtime_client.assert_called_once()
        config = client._create_runtime_client.call_args.kwargs["config"]
        assert config.read_timeout == 150

    def test_the_callers_timeout_wins(self) -> None:
        client = _build_client("us.anthropic.claude-opus-5-6")
        client.send_structured_output(
            "Capital?", response_model=_Capital, request_timeout_seconds=5
        )
        client._create_runtime_client.assert_called_once()
        config = client._create_runtime_client.call_args.kwargs["config"]
        assert config.read_timeout == 5

    def test_the_callers_client_wins(self) -> None:
        client = _build_client("us.anthropic.claude-opus-5-6")
        client._bool_injected_client = True
        client.send_structured_output("Capital?", response_model=_Capital)
        client._create_runtime_client.assert_not_called()
        client.client.converse.assert_called_once()

    def test_a_plain_request_keeps_the_engines_client(self) -> None:
        client = _build_client("us.anthropic.claude-opus-5-6")
        client.strict_schema_prompt("Capital?", _Capital)
        client._create_runtime_client.assert_not_called()


class TestClassification:
    @pytest.mark.parametrize("str_model", LIST_CLAUDE_MODELS)
    def test_a_claude_model_classifies(self, str_model: str) -> None:
        client = _build_client(str_model, '{"answer": "hard"}')
        classifier = AiStructuredOutputClassifier(completions_client=client)
        result = classifier.classify_choice(
            "Prove P != NP",
            [
                AIClassificationChoice(value="easy", description="Easy"),
                AIClassificationChoice(value="hard", description="Hard"),
            ],
        )
        assert result.choice == "hard"
        schema = _sent_schema(_request(client))
        assert schema["properties"]["answer"]["enum"] == ["easy", "hard"]

    def test_the_catalog_lists_the_use(self) -> None:
        dict_engines: dict[str, set[str]] = {
            model.model: {
                str_engine
                for use in model.uses
                if use.capability is AIModelCapability.CLASSIFICATION
                for str_engine in use.engines
            }
            for model in get_model_catalog().models
            if model.provider == "bedrock"
        }
        for str_model in LIST_CLAUDE_MODELS:
            assert {"bedrock", "anthropic"} <= dict_engines[str_model], str_model


class TestStrictSchemaPromptKeepsThePlainRequest:
    @pytest.mark.parametrize("str_model", LIST_CLAUDE_MODELS)
    def test_no_native_schema_is_sent(self, str_model: str) -> None:
        client = _build_client(str_model, 'The answer: {"city": "Paris"}')
        assert client.strict_schema_prompt("Capital?", _Capital).city == "Paris"
        kwargs = _request(client)
        assert "outputConfig" not in kwargs
        assert kwargs["messages"][-1]["role"] == "user"
        assert kwargs["inferenceConfig"] == {"maxTokens": 2048}

    @pytest.mark.parametrize("str_model", LIST_CLAUDE_MODELS)
    def test_an_image_is_sent(self, str_model: str) -> None:
        client = _build_client(str_model)
        client.strict_schema_prompt(
            "Which city?",
            _Capital,
            other_params=AICompletionsPromptParamsBase(
                included_types=[SupportedDataType.IMAGE],
                included_data=[PNG],
                included_mime_types=["image/png"],
            ),
        )
        list_blocks: list[dict[str, Any]] = _request(client)["messages"][0]["content"]
        assert [list(block) for block in list_blocks] == [["text"], ["image"]]

    @pytest.mark.parametrize("str_model", LIST_CLAUDE_MODELS)
    def test_the_calls_thinking_level_is_sent(self, str_model: str) -> None:
        client = _build_client(str_model)
        client.strict_schema_prompt(
            "Capital?",
            _Capital,
            other_params=AICompletionsPromptParamsBase(thinking=AIThinkingLevel.HIGH),
        )
        dict_fields: dict[str, Any] = _request(client)["additionalModelRequestFields"]
        assert dict_fields["output_config"] == {"effort": "high"}

    def test_a_schema_past_the_aws_limit_is_accepted(self) -> None:
        # AWS allows 12 optional fields in native structured output.
        model_many: type[AIStructuredPrompt] = create_model(
            "_Many",
            __base__=_Prompt,
            **{f"field_{i}": (str | None, None) for i in range(20)},
        )
        client = _build_client("us.anthropic.claude-opus-5", '{"field_3": "x"}')
        assert client.strict_schema_prompt("Fill it.", model_many).field_3 == "x"
        assert "outputConfig" not in _request(client)
