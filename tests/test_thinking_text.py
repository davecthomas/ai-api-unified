# test_thinking_text.py
"""
Mocked tests for AITurnResult.thinking_text on the openai, openai-responses,
google-gemini, and bedrock engines, and for the reserved
provider_options["include_thinking"] request that turns on Gemini thought
summaries and OpenAI Responses reasoning summaries.

(claude coverage lives in test_conversation_streaming.py.)
"""

import os
from typing import Any
from unittest.mock import Mock, patch

import pytest

from ai_api_unified.thinking import THINKING_TEXT_REQUESTED

MESSAGES: list[dict[str, Any]] = [{"role": "user", "content": "Why is the sky blue?"}]

openai = pytest.importorskip("openai")

from ai_api_unified.completions.ai_openai_completions import (  # noqa: E402
    AiOpenAICompletions,
)
from ai_api_unified.completions.ai_openai_responses_completions import (  # noqa: E402
    AiOpenAIResponsesCompletions,
)


# ── OpenAI Chat Completions (and OpenAI-compatible servers) ─────────────────


def _chat_client() -> AiOpenAICompletions:
    with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
        client = AiOpenAICompletions(model="gpt-4o-mini")
    client.client = Mock()
    return client


def _chat_response(**message_fields: Any) -> Mock:
    message = Mock(
        spec=["content", "tool_calls", "refusal", "model_dump", *message_fields]
    )
    message.content = "Rayleigh scattering."
    message.tool_calls = None
    message.refusal = None
    message.model_dump = Mock(side_effect=TypeError("test double"))
    for name, value in message_fields.items():
        setattr(message, name, value)
    return Mock(
        choices=[Mock(message=message, finish_reason="stop")],
        usage=Mock(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            prompt_tokens_details=Mock(cached_tokens=None),
        ),
    )


class TestOpenAIChat:
    def test_reasoning_content_fills_thinking_text(self) -> None:
        client = _chat_client()
        client.client.chat.completions.create.return_value = _chat_response(
            reasoning_content="Short wavelengths scatter more."
        )
        turn = client.send_conversation("s", MESSAGES)
        assert turn.text == "Rayleigh scattering."
        assert turn.thinking_text == "Short wavelengths scatter more."

    def test_reasoning_field_fills_thinking_text(self) -> None:
        client = _chat_client()
        client.client.chat.completions.create.return_value = _chat_response(
            reasoning="Blue light scatters."
        )
        assert (
            client.send_conversation("s", MESSAGES).thinking_text
            == "Blue light scatters."
        )

    def test_no_reasoning_leaves_none(self) -> None:
        client = _chat_client()
        client.client.chat.completions.create.return_value = _chat_response()
        assert client.send_conversation("s", MESSAGES).thinking_text is None

    def test_include_thinking_key_never_reaches_the_request(self) -> None:
        client = _chat_client()
        client.client.chat.completions.create.return_value = _chat_response()
        client.send_conversation(
            "s", MESSAGES, provider_options={"include_thinking": True}
        )
        kwargs = client.client.chat.completions.create.call_args.kwargs
        assert "include_thinking" not in kwargs


# ── OpenAI Responses ────────────────────────────────────────────────────────


def _responses_client(model: str) -> AiOpenAIResponsesCompletions:
    with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
        client = AiOpenAIResponsesCompletions(model=model)
    client.client = Mock()
    return client


def _reasoning_item(*summaries: str) -> Mock:
    item = Mock(spec=["type", "summary", "content", "model_dump"])
    item.type = "reasoning"
    item.summary = [
        Mock(spec=["type", "text"], type="summary_text", text=t) for t in summaries
    ]
    item.content = None
    item.model_dump = Mock(return_value={"type": "reasoning", "summary": []})
    return item


def _responses_result(items: list) -> Mock:
    return Mock(
        output=items,
        output_text="Rayleigh scattering.",
        status="completed",
        usage=Mock(
            input_tokens=20,
            output_tokens=8,
            total_tokens=28,
            input_tokens_details=Mock(cached_tokens=None),
            output_tokens_details=Mock(reasoning_tokens=4),
        ),
    )


class TestResponses:
    def test_reasoning_summary_fills_thinking_text(self) -> None:
        client = _responses_client("gpt-5.6-luna")
        client.client.responses.create.return_value = _responses_result(
            [_reasoning_item("First idea.", "Second idea.")]
        )
        turn = client.send_conversation("s", MESSAGES)
        assert turn.thinking_text == "First idea.\n\nSecond idea."
        assert turn.text == "Rayleigh scattering."

    def test_summary_requested_only_when_asked(self) -> None:
        client = _responses_client("gpt-5.6-luna")
        client.client.responses.create.return_value = _responses_result([])
        client.send_conversation("s", MESSAGES)
        assert (
            "summary"
            not in client.client.responses.create.call_args.kwargs["reasoning"]
        )
        client.send_conversation(
            "s", MESSAGES, provider_options={"include_thinking": True}
        )
        kwargs = client.client.responses.create.call_args.kwargs
        assert kwargs["reasoning"]["summary"] == "auto"
        assert "include_thinking" not in kwargs

    def test_request_flag_is_reset_after_the_call(self) -> None:
        client = _responses_client("gpt-5.6-luna")
        client.client.responses.create.return_value = _responses_result([])
        client.send_conversation(
            "s", MESSAGES, provider_options={"include_thinking": True}
        )
        assert THINKING_TEXT_REQUESTED.get() is False


# ── Google Gemini ───────────────────────────────────────────────────────────

pytest.importorskip("google.genai")

from ai_api_unified.completions.ai_google_gemini_completions import (  # noqa: E402
    GoogleGeminiCompletions,
)


def _gemini_client(mock_client: Mock) -> GoogleGeminiCompletions:
    with patch.object(
        GoogleGeminiCompletions,
        "_initialize_client",
        lambda self: setattr(self, "client", mock_client),
    ):
        return GoogleGeminiCompletions(model="gemini-2.5-flash")


def _gemini_part(text: str, thought: bool | None = None) -> Mock:
    part = Mock(spec=["function_call", "text", "thought", "model_dump"])
    part.function_call = None
    part.text = text
    part.thought = thought
    part.model_dump = Mock(side_effect=TypeError("test double"))
    return part


def _gemini_response(parts: list) -> Mock:
    return Mock(
        candidates=[Mock(content=Mock(parts=parts), finish_reason="FinishReason.STOP")],
        usage_metadata=Mock(
            prompt_token_count=30,
            candidates_token_count=12,
            total_token_count=42,
            cached_content_token_count=None,
        ),
    )


class TestGemini:
    def test_thought_parts_fill_thinking_text_not_answer(self) -> None:
        mock_client = Mock()
        mock_client.models.generate_content.return_value = _gemini_response(
            [
                _gemini_part("Consider scattering.", thought=True),
                _gemini_part("Rayleigh."),
            ]
        )
        turn = _gemini_client(mock_client).send_conversation("s", MESSAGES)
        assert turn.text == "Rayleigh."
        assert turn.thinking_text == "Consider scattering."

    def test_include_thoughts_sent_only_when_asked(self) -> None:
        mock_client = Mock()
        mock_client.models.generate_content.return_value = _gemini_response(
            [_gemini_part("Rayleigh.")]
        )
        client = _gemini_client(mock_client)
        client.send_conversation("s", MESSAGES)
        config = mock_client.models.generate_content.call_args.kwargs["config"]
        assert "include_thoughts" not in str(config)
        client.send_conversation(
            "s", MESSAGES, provider_options={"include_thinking": True}
        )
        config = mock_client.models.generate_content.call_args.kwargs["config"]
        assert "include_thoughts" in str(config)


# ── Bedrock Converse ────────────────────────────────────────────────────────

pytest.importorskip("boto3")

from ai_api_unified.completions.ai_bedrock_completions import (  # noqa: E402
    AiBedrockCompletions,
)


def _bedrock_client() -> AiBedrockCompletions:
    with patch("ai_api_unified.ai_bedrock_base.boto3"):
        client = AiBedrockCompletions(model="amazon.nova-lite-v1:0")
    client.client = Mock()
    client.backoff_delays = [0.0]
    client._sleep_with_backoff = lambda base_delay: None
    return client


class TestBedrock:
    def test_reasoning_content_fills_thinking_text(self) -> None:
        client = _bedrock_client()
        client.client.converse.return_value = {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "reasoningContent": {
                                "reasoningText": {
                                    "text": "Think about light.",
                                    "signature": "s",
                                }
                            }
                        },
                        {"text": "Rayleigh scattering."},
                    ],
                }
            },
            "stopReason": "end_turn",
            "usage": {"inputTokens": 15, "outputTokens": 6, "totalTokens": 21},
        }
        turn = client.send_conversation(
            "s", [{"role": "user", "content": [{"text": "Why?"}]}]
        )
        assert turn.text == "Rayleigh scattering."
        assert turn.thinking_text == "Think about light."


# ── Second review: include_thinking where the caller or model owns thinking ─


class TestIncludeThinkingSecondReview:
    def test_responses_adds_a_summary_to_the_callers_own_reasoning(self) -> None:
        client = _responses_client("gpt-5.6-luna")
        client.client.responses.create.return_value = _responses_result([])
        dict_reasoning: dict[str, Any] = {"effort": "high"}
        client.send_conversation(
            "s",
            MESSAGES,
            provider_options={"include_thinking": True, "reasoning": dict_reasoning},
        )
        sent = client.client.responses.create.call_args.kwargs["reasoning"]
        assert sent == {"effort": "high", "summary": "auto"}
        # The caller's own dict is left as it was.
        assert dict_reasoning == {"effort": "high"}

    def test_responses_keeps_an_explicit_summary_and_reasoning_off(self) -> None:
        client = _responses_client("gpt-5.6-luna")
        client.client.responses.create.return_value = _responses_result([])
        for dict_reasoning in (
            {"effort": "high", "summary": "concise"},
            {"effort": "none"},
        ):
            client.send_conversation(
                "s",
                MESSAGES,
                provider_options={
                    "include_thinking": True,
                    "reasoning": dict_reasoning,
                },
            )
            sent = client.client.responses.create.call_args.kwargs["reasoning"]
            assert sent == dict_reasoning

    def test_gemini_adds_include_thoughts_to_the_callers_thinking_config(
        self,
    ) -> None:
        mock_client = Mock()
        mock_client.models.generate_content.return_value = _gemini_response(
            [_gemini_part("Rayleigh.")]
        )
        client = _gemini_client(mock_client)
        dict_config: dict[str, Any] = {"thinking_budget": 1024}
        client.send_conversation(
            "s",
            MESSAGES,
            provider_options={"include_thinking": True, "thinking_config": dict_config},
        )
        config = mock_client.models.generate_content.call_args.kwargs["config"]
        assert config.thinking_config.include_thoughts is True
        assert config.thinking_config.thinking_budget == 1024
        assert dict_config == {"thinking_budget": 1024}

    def test_gemini_leaves_a_zero_budget_alone(self) -> None:
        mock_client = Mock()
        mock_client.models.generate_content.return_value = _gemini_response(
            [_gemini_part("Rayleigh.")]
        )
        client = _gemini_client(mock_client)
        client.send_conversation(
            "s",
            MESSAGES,
            provider_options={
                "include_thinking": True,
                "thinking_config": {"thinking_budget": 0},
            },
        )
        config = mock_client.models.generate_content.call_args.kwargs["config"]
        assert not config.thinking_config.include_thoughts

    def test_bedrock_always_on_claude_gets_a_display_request(self) -> None:
        with patch("ai_api_unified.ai_bedrock_base.boto3"):
            client = AiBedrockCompletions(model="us.anthropic.claude-fable-5-2-v1:0")
        client.client = Mock()
        client.backoff_delays = [0.0]
        client._sleep_with_backoff = lambda base_delay: None
        client.client.converse.return_value = {
            "output": {"message": {"role": "assistant", "content": [{"text": "Hi."}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 5, "outputTokens": 2, "totalTokens": 7},
        }
        client.send_conversation(
            "s",
            [{"role": "user", "content": [{"text": "Hi"}]}],
            provider_options={"include_thinking": True},
        )
        fields = client.client.converse.call_args.kwargs["additionalModelRequestFields"]
        assert fields["thinking"] == {"type": "adaptive", "display": "summarized"}
