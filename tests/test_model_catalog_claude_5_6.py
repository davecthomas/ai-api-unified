# ruff: noqa: E402

# test_model_catalog_claude_5_6.py
"""
Tests for Claude Opus 5.6 and Sonnet 5.6: their catalog entries and prices,
always-on thinking, the forced tool_choice guard, and the
schema_enforcement_failed stop reason they added.
"""

import os
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest

from ai_api_unified import AIStructuredPrompt, AITool
from ai_api_unified.ai_completions_exceptions import StructuredOutputValidationError
from ai_api_unified.ai_provider_exceptions import AiFallbackReason
from ai_api_unified.pricing.pricing_registry import get_model_pricing
from ai_api_unified.thinking import (
    AIThinkingLevel,
    claude_thinking_capabilities,
    claude_thinking_request_fields,
)

pytest.importorskip("anthropic")
pytest.importorskip("boto3")

from anthropic.types import ServerToolUseBlock, ToolUseBlock, WebSearchToolResultBlock

from ai_api_unified.completions.ai_anthropic_completions import AiAnthropicCompletions
from ai_api_unified.completions.ai_bedrock_completions import AiBedrockCompletions

LIST_NATIVE: list[str] = ["claude-opus-5-6", "claude-sonnet-5-6"]
LIST_BEDROCK: list[str] = [f"us.anthropic.{str_model}" for str_model in LIST_NATIVE]
STRICT_TOOL: AITool = AITool(
    name="save_note",
    description="Saves a note.",
    input_schema={"type": "object", "properties": {}},
    strict=True,
)
MESSAGES: list[dict[str, Any]] = [{"role": "user", "content": "save"}]
SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"title": {"type": "string"}},
    "required": ["title"],
    "additionalProperties": False,
}


class Note(AIStructuredPrompt):
    title: str

    @staticmethod
    def get_prompt() -> str:
        return "Write a note."


def _client(str_model: str = "claude-opus-5-6") -> AiAnthropicCompletions:
    with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
        client: AiAnthropicCompletions = AiAnthropicCompletions(model=str_model)
    client.client = Mock()
    client.client.with_options.return_value = client.client
    return client


def _bedrock_client(str_model: str) -> AiBedrockCompletions:
    with patch("ai_api_unified.ai_bedrock_base.boto3"):
        client: AiBedrockCompletions = AiBedrockCompletions(model=str_model)
    client.client = Mock()
    return client


def _usage() -> SimpleNamespace:
    return SimpleNamespace(
        input_tokens=40,
        output_tokens=12,
        cache_read_input_tokens=None,
        cache_creation_input_tokens=None,
    )


def _schema_failed(*blocks: Any) -> SimpleNamespace:
    return SimpleNamespace(
        content=list(blocks), stop_reason="schema_enforcement_failed", usage=_usage()
    )


TOOL_BLOCK: SimpleNamespace = SimpleNamespace(
    type="tool_use", id="toolu_1", name="save_note", input={"title": "po"}
)
# Valid JSON that lacks the schema's field: parsing alone would accept it.
TEXT_BLOCK: SimpleNamespace = SimpleNamespace(type="text", text="{}")


# A web search that ran, then a tool call whose input is not even an object.
SEARCH_THEN_BAD_INPUT: tuple[Any, ...] = (
    ServerToolUseBlock.model_construct(
        type="server_tool_use", id="srv_1", name="web_search", input={}
    ),
    WebSearchToolResultBlock.model_construct(
        type="web_search_tool_result", tool_use_id="srv_1", content=[]
    ),
    ToolUseBlock.model_construct(
        type="tool_use", id="toolu_1", name="save_note", input="po"
    ),
)


def _assert_billed_once(
    client: AiAnthropicCompletions, dict_uses: dict[str, int] | None = None
) -> None:
    """One failed call, with its tokens and the fee of each search it ran."""
    report: Any = client.last_request_cost
    assert report is not None
    assert len(report.calls) == 1
    call: Any = report.calls[0]
    assert (call.input_tokens, call.output_tokens) == (40, 12)
    assert (call.outcome, call.fallback_reason) == ("error", "invalid_output")
    assert call.builtin_tool_uses == (dict_uses or {})
    # 40 input and 12 output tokens at $4 and $20 per 1M, $0.01 a search.
    assert call.usd_cost == Decimal("0.0004") + Decimal("0.01") * len(dict_uses or {})


class TestCatalog:
    @pytest.mark.parametrize(
        ("str_provider", "str_model", "list_rates"),
        [
            ("anthropic", LIST_NATIVE[0], ["4.00", "20.00", "0.20", "5.00", "8.00"]),
            ("anthropic", LIST_NATIVE[1], ["2.00", "10.00", "0.10", "2.50", "4.00"]),
            ("bedrock", LIST_BEDROCK[0], ["4.40", "22.00", "0.22", "5.50", "8.80"]),
            ("bedrock", LIST_BEDROCK[1], ["2.20", "11.00", "0.11", "2.75", "4.40"]),
        ],
    )
    def test_rates(
        self, str_provider: str, str_model: str, list_rates: list[str]
    ) -> None:
        pricing: Any = get_model_pricing(str_provider, str_model)
        assert pricing is not None
        rates: Any = pricing.token_rates
        assert [
            rates.input_per_1m,
            rates.output_per_1m,
            rates.cached_input_per_1m,
            rates.cache_write_5m_per_1m,
            rates.cache_write_1h_per_1m,
        ] == [Decimal(str_rate) for str_rate in list_rates]

    @pytest.mark.parametrize("str_model", LIST_NATIVE)
    def test_native_models_listed_beside_5_5(self, str_model: str) -> None:
        client: AiAnthropicCompletions = _client(str_model)
        assert {str_model, "claude-opus-5-5", "claude-sonnet-5-5"} <= set(
            client.list_model_names
        )
        assert client.max_context_tokens == 1_000_000

    @pytest.mark.parametrize("str_model", LIST_BEDROCK)
    def test_bedrock_models_listed(self, str_model: str) -> None:
        client: AiBedrockCompletions = _bedrock_client(str_model)
        assert str_model in client.list_model_names
        assert client.max_context_tokens == 1_000_000


class TestRequestRules:
    @pytest.mark.parametrize("str_model", LIST_NATIVE + LIST_BEDROCK)
    def test_thinking_cannot_be_turned_off(self, str_model: str) -> None:
        # disabled and between_tools are both a 400 on these models.
        capabilities: Any = claude_thinking_capabilities(str_model)
        assert capabilities is not None
        assert AIThinkingLevel.OFF not in capabilities.levels
        assert claude_thinking_request_fields(
            str_model, AIThinkingLevel.LOW, max_tokens=16_000
        ) == ({"output_config": {"effort": "low"}}, None)

    @pytest.mark.parametrize("str_model", LIST_NATIVE)
    def test_native_forced_tool_choice_fails_before_the_request(
        self, str_model: str
    ) -> None:
        client: AiAnthropicCompletions = _client(str_model)
        with pytest.raises(ValueError, match="forced tool_choice"):
            client.send_conversation(
                "sys", MESSAGES, tools=[STRICT_TOOL], tool_choice="save_note"
            )
        client.client.messages.create.assert_not_called()

    @pytest.mark.parametrize("str_model", LIST_BEDROCK)
    def test_bedrock_forced_tool_choice_fails_before_the_request(
        self, str_model: str
    ) -> None:
        client: AiBedrockCompletions = _bedrock_client(str_model)
        with pytest.raises(ValueError, match="forced tool_choice"):
            client.send_conversation(
                "sys",
                [{"role": "user", "content": [{"text": "save"}]}],
                tools=[STRICT_TOOL],
                tool_choice="save_note",
            )
        client.client.converse.assert_not_called()


class TestSchemaEnforcementFailed:
    """The output never matched the schema: nothing is handed over to run or
    parse, and the call is still billed, once."""

    def test_blocking_turn(self) -> None:
        client: AiAnthropicCompletions = _client()
        client.client.messages.create.return_value = _schema_failed(TOOL_BLOCK)
        with pytest.raises(StructuredOutputValidationError, match="schema") as raised:
            client.send_conversation("sys", MESSAGES, tools=[STRICT_TOOL])
        assert raised.value.fallback_reason is AiFallbackReason.INVALID_OUTPUT
        _assert_billed_once(client)

    @pytest.mark.asyncio
    async def test_async_turn(self) -> None:
        client: AiAnthropicCompletions = _client()
        with (
            patch.object(
                client,
                "_acreate_message",
                AsyncMock(return_value=_schema_failed(TOOL_BLOCK)),
            ),
            patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}),
        ):
            with pytest.raises(StructuredOutputValidationError, match="schema"):
                await client.asend_conversation("sys", MESSAGES, tools=[STRICT_TOOL])
        _assert_billed_once(client)

    def test_streamed_turn(self) -> None:
        ns: type[SimpleNamespace] = SimpleNamespace
        search, result, _ = SEARCH_THEN_BAD_INPUT
        client: AiAnthropicCompletions = _client()
        client.client.messages.create.return_value = iter(
            [
                ns(type="message_start", message=ns(usage=_usage())),
                ns(type="content_block_start", index=0, content_block=search),
                ns(type="content_block_stop", index=0),
                ns(type="content_block_start", index=1, content_block=result),
                ns(type="content_block_stop", index=1),
                ns(
                    type="content_block_delta",
                    index=2,
                    delta=ns(type="text_delta", text="Saving"),
                ),
                ns(type="content_block_start", index=3, content_block=TOOL_BLOCK),
                ns(
                    type="content_block_delta",
                    index=3,
                    delta=ns(type="input_json_delta", partial_json='"po"'),
                ),
                ns(type="content_block_stop", index=3),
                ns(
                    type="message_delta",
                    delta=ns(stop_reason="schema_enforcement_failed"),
                    usage=ns(output_tokens=12),
                ),
                ns(type="message_stop"),
            ]
        )
        list_events: list[Any] = []
        with pytest.raises(StructuredOutputValidationError, match="schema"):
            # Loop over the stream, keeping what the caller had already seen.
            for event in client.send_conversation_streaming(
                "sys", MESSAGES, tools=[STRICT_TOOL]
            ):
                list_events.append(event)
        # The text had gone out; no finished turn follows it.
        assert [(e.text, e.turn) for e in list_events] == [("Saving", None)]
        _assert_billed_once(client, {"web_search": 1})

    def test_blocking_turn_bills_the_search_it_ran(self) -> None:
        client: AiAnthropicCompletions = _client()
        client.client.messages.create.return_value = _schema_failed(
            *SEARCH_THEN_BAD_INPUT
        )
        with pytest.raises(StructuredOutputValidationError, match="schema"):
            client.send_conversation("sys", MESSAGES, tools=[STRICT_TOOL])
        _assert_billed_once(client, {"web_search": 1})

    @pytest.mark.asyncio
    async def test_async_turn_bills_the_search_it_ran(self) -> None:
        client: AiAnthropicCompletions = _client()
        with (
            patch.object(
                client,
                "_acreate_message",
                AsyncMock(return_value=_schema_failed(*SEARCH_THEN_BAD_INPUT)),
            ),
            patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}),
        ):
            with pytest.raises(StructuredOutputValidationError, match="schema"):
                await client.asend_conversation("sys", MESSAGES, tools=[STRICT_TOOL])
        _assert_billed_once(client, {"web_search": 1})

    def test_structured_output(self) -> None:
        client: AiAnthropicCompletions = _client()
        client.client.messages.create.return_value = _schema_failed(TEXT_BLOCK)
        with pytest.raises(StructuredOutputValidationError, match="schema"):
            client.send_structured_output("go", response_schema=SCHEMA)
        _assert_billed_once(client)

    def test_strict_schema_prompt(self) -> None:
        client: AiAnthropicCompletions = _client()
        client.client.messages.create.return_value = _schema_failed(TEXT_BLOCK)
        with pytest.raises(StructuredOutputValidationError, match="schema"):
            client.strict_schema_prompt("go", Note)
        _assert_billed_once(client)
