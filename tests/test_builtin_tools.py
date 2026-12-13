# test_builtin_tools.py
"""
Mocked tests for built-in tools (web search, web fetch): the neutral type and
its fees, each engine's request and result mapping, Claude's paused-turn
resume, the one-shot prompt path, the response cache skip, the cost line
item, and fallback candidate skipping.
"""

import json
import os
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest
from pydantic import ValidationError

from ai_api_unified import (
    AIBuiltinTool,
    AIBuiltinToolKind,
    AISource,
    AIBuiltinToolPolicy,
)
from ai_api_unified.ai_base import (
    AICompletionsPromptParamsBase,
    AIConversationStreamEvent,
    AIFinishReason,
    AIStructuredPrompt,
    AITool,
    AITurnResult,
)
from ai_api_unified.ai_provider_exceptions import (
    AiProviderCapabilityUnsupportedError,
    AiProviderRefusalError,
    AiProviderTurnPausedError,
)
from ai_api_unified.middleware.request_cost import (
    RESUMED_TURN_ID,
    AIRequestCostLineItem,
    RequestCostScope,
    resumed_turn_scope,
)
from ai_api_unified.builtin_tools import (
    AIBuiltinToolReport,
    builtin_tool_cost,
    normalize_builtin_tools,
    uses_from_metadata,
    uses_metadata,
)
from ai_api_unified.completions.ai_anthropic_tools import AIToolAdapterAnthropic
from ai_api_unified.completions.ai_openai_responses_tools import (
    AIToolAdapterOpenAIResponses,
)
from ai_api_unified.completions.ai_fallback_completions import (
    _builtin_tool_capabilities,
    _has_capability,
)
from ai_api_unified.middleware.response_cache import _has_builtin_tools

MESSAGES: list[dict[str, Any]] = [{"role": "user", "content": "What is new?"}]


def _weather_tool() -> AITool:
    return AITool(
        name="get_weather",
        description="Returns the weather for a city.",
        input_schema={"type": "object", "properties": {"city": {"type": "string"}}},
    )


# ── The neutral type ────────────────────────────────────────────────────────


class TestNormalize:
    def test_accepts_names_kinds_tools_and_mappings(self) -> None:
        tools = normalize_builtin_tools(
            ["web_search", {"kind": "web_fetch", "max_uses": 2}]
        )
        assert [tool.kind for tool in tools] == [
            AIBuiltinToolKind.WEB_SEARCH,
            AIBuiltinToolKind.WEB_FETCH,
        ]
        assert tools[1].max_uses == 2
        assert normalize_builtin_tools([AIBuiltinToolKind.WEB_SEARCH]) == (
            AIBuiltinTool(kind=AIBuiltinToolKind.WEB_SEARCH),
        )
        assert normalize_builtin_tools(None) == ()

    def test_an_unknown_kind_is_refused(self) -> None:
        with pytest.raises(ValueError, match="time_travel"):
            normalize_builtin_tools(["time_travel"])

    def test_a_provider_tool_with_no_kind_goes_by_its_provider_name(self) -> None:
        native = AIBuiltinTool.native_tool("computer_20251124", display_width_px=1024)
        assert native.native and native.kind == "computer_20251124"
        assert native.options == {"display_width_px": 1024}
        assert normalize_builtin_tools([native, native]) == (native, native)

    def test_typed_options_set_under_options_are_lifted(self) -> None:
        tool = AIBuiltinTool(
            kind="web_search",
            options={"max_uses": 3, "allowed_domains": ["Example.com"], "x": 1},
        )
        assert tool.max_uses == 3
        assert tool.allowed_domains == ("example.com",)
        assert tool.options == {"x": 1}

    def test_every_named_kind_is_accepted(self) -> None:
        assert [
            tool.kind for tool in normalize_builtin_tools(list(AIBuiltinToolKind))
        ] == [kind.value for kind in AIBuiltinToolKind]

    def test_only_mcp_may_repeat(self) -> None:
        dict_server = {"server_label": "a", "server_url": "https://a.example/mcp"}
        tuple_tools = normalize_builtin_tools(
            [
                {"kind": "mcp", "options": dict_server},
                {"kind": "mcp", "options": dict_server},
            ]
        )
        assert len(tuple_tools) == 2

    def test_a_repeated_kind_is_refused(self) -> None:
        with pytest.raises(ValueError, match="web_search"):
            normalize_builtin_tools(["web_search", {"kind": "web_search"}])

    def test_domains_are_cleaned_and_a_scheme_is_refused(self) -> None:
        tool = AIBuiltinTool(kind="web_search", allowed_domains=[" PyPI.org "])
        assert tool.allowed_domains == ("pypi.org",)
        assert tool.has_domain_filter
        with pytest.raises(ValidationError):
            AIBuiltinTool(kind="web_search", allowed_domains=["https://pypi.org"])

    def test_both_filters_together_are_refused(self) -> None:
        with pytest.raises(ValidationError):
            AIBuiltinTool(
                kind="web_search",
                allowed_domains=["a.com"],
                blocked_domains=["b.com"],
            )

    def test_prompt_params_normalize_the_list(self) -> None:
        params = AICompletionsPromptParamsBase(builtin_tools=["web_search"])
        assert params.builtin_tools == (
            AIBuiltinTool(kind=AIBuiltinToolKind.WEB_SEARCH),
        )
        assert AICompletionsPromptParamsBase().builtin_tools is None


class TestFees:
    def test_claude_and_openai_search_cost_a_cent_each(self) -> None:
        assert builtin_tool_cost("anthropic", "claude-opus-4-8", {"web_search": 3}) == (
            Decimal("0.03"),
            (),
        )
        assert builtin_tool_cost("openai", "gpt-6-luna", {"web_search": 1})[0] == (
            Decimal("0.01")
        )

    def test_web_fetch_has_no_fee(self) -> None:
        assert builtin_tool_cost("anthropic", "claude-opus-4-8", {"web_fetch": 4}) == (
            Decimal("0"),
            (),
        )

    def test_gemini_rate_depends_on_the_model_generation(self) -> None:
        assert builtin_tool_cost("google", "gemini-3.8-flash", {"web_search": 2})[
            0
        ] == Decimal("0.028")
        assert builtin_tool_cost("google", "gemini-2.5-flash", {"web_search": 1})[
            0
        ] == Decimal("0.035")

    def test_a_provider_with_no_rate_on_record_is_unpriced(self) -> None:
        assert builtin_tool_cost(
            "bedrock", "us.amazon.nova-2-lite-v1:0", {"code_execution": 1}
        ) == (None, ("code_execution",))

    def test_nova_web_grounding_costs_three_cents(self) -> None:
        assert builtin_tool_cost(
            "bedrock", "us.amazon.nova-2-lite-v1:0", {"web_search": 1}
        ) == (Decimal("0.03"), ())

    def test_use_counts_round_trip_through_summary_metadata(self) -> None:
        dict_metadata = {"tool_call_count": 0, **uses_metadata({"web_search": 2})}
        assert uses_from_metadata(dict_metadata) == {"web_search": 2}
        assert uses_from_metadata({"tool_call_count": 1}) == {}


def test_a_report_lists_each_source_once() -> None:
    report = AIBuiltinToolReport()
    report.add_source("https://a.example/x", "A")
    report.add_source("https://a.example/x", "A again")
    report.add_source(None)
    report.add_use(AIBuiltinToolKind.WEB_SEARCH, 2)
    assert report.sources == [AISource(url="https://a.example/x", title="A")]
    assert report.uses == {"web_search": 2}


# ── Claude ──────────────────────────────────────────────────────────────────

anthropic = pytest.importorskip("anthropic")

from ai_api_unified.completions.ai_anthropic_completions import (  # noqa: E402
    AiAnthropicCompletions,
)


def _claude_client() -> AiAnthropicCompletions:
    with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
        client = AiAnthropicCompletions(model="claude-opus-4-8")
    client.client = Mock()
    return client


def _block(**fields: Any) -> Mock:
    block = Mock(spec=["type", "model_dump", *fields])
    for name, value in fields.items():
        setattr(block, name, value)
    block.model_dump = Mock(return_value=dict(fields))
    return block


def _claude_response(blocks: list[Mock], stop_reason: str = "end_turn") -> Mock:
    return Mock(
        content=blocks,
        stop_reason=stop_reason,
        usage=Mock(
            input_tokens=100,
            output_tokens=20,
            cache_read_input_tokens=None,
            cache_creation_input_tokens=None,
            cache_creation=None,
        ),
    )


def _search_blocks(text: str = "Version 2.34.2.") -> list[Mock]:
    return [
        _block(type="server_tool_use", id="srvtoolu_1", name="web_search", input={}),
        _block(
            type="web_search_tool_result",
            tool_use_id="srvtoolu_1",
            content=[
                {
                    "type": "web_search_result",
                    "url": "https://pypi.org/project/requests/",
                    "title": "requests",
                }
            ],
        ),
        _block(
            type="text",
            text=text,
            citations=[
                {
                    "type": "web_search_result_location",
                    "url": "https://pypi.org/project/requests/",
                    "title": "requests",
                    "cited_text": "2.34.2",
                }
            ],
        ),
    ]


class TestClaude:
    def test_a_model_on_anthropics_api_has_its_catalog(self) -> None:
        assert set(_claude_client().capabilities.builtin_tools) == {
            AIBuiltinToolKind.WEB_SEARCH,
            AIBuiltinToolKind.WEB_FETCH,
            AIBuiltinToolKind.CODE_EXECUTION,
            AIBuiltinToolKind.TOOL_SEARCH,
            AIBuiltinToolKind.MCP,
            AIBuiltinToolKind.ADVISOR,
            AIBuiltinToolKind.SHELL,
            AIBuiltinToolKind.TEXT_EDITOR,
            AIBuiltinToolKind.MEMORY,
        }

    def test_another_host_has_none(self) -> None:
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
            with patch.object(
                AiAnthropicCompletions, "_targets_anthropic_api", return_value=False
            ):
                client = AiAnthropicCompletions(model="claude-opus-4-8")
        assert client.capabilities.builtin_tools == ()

    def test_the_request_carries_the_server_tools_beside_the_callers(self) -> None:
        client = _claude_client()
        client.client.messages.create.return_value = _claude_response(_search_blocks())
        client.send_conversation(
            "s",
            MESSAGES,
            tools=[_weather_tool()],
            builtin_tools=[
                {"kind": "web_search", "max_uses": 3, "allowed_domains": ["pypi.org"]},
                "web_fetch",
            ],
        )
        list_tools = client.client.messages.create.call_args.kwargs["tools"]
        assert list_tools[0]["name"] == "get_weather"
        assert list_tools[1] == {
            "type": "web_search_20250305",
            "name": "web_search",
            "max_uses": 3,
            "allowed_domains": ["pypi.org"],
        }
        assert list_tools[2] == {"type": "web_fetch_20250910", "name": "web_fetch"}

    def test_the_turn_reports_uses_and_sources(self) -> None:
        client = _claude_client()
        client.client.messages.create.return_value = _claude_response(_search_blocks())
        turn = client.send_conversation("s", MESSAGES, builtin_tools=["web_search"])
        assert turn.text == "Version 2.34.2."
        assert turn.finish_reason == AIFinishReason.COMPLETE
        assert turn.tool_calls == []
        assert turn.builtin_tool_uses == {"web_search": 1}
        assert turn.sources == [
            AISource(url="https://pypi.org/project/requests/", title="requests")
        ]
        assert [block["type"] for block in turn.raw_content] == [
            "server_tool_use",
            "web_search_tool_result",
            "text",
        ]

    def test_a_search_that_errored_is_not_a_use(self) -> None:
        client = _claude_client()
        client.client.messages.create.return_value = _claude_response(
            [
                _block(
                    type="web_search_tool_result",
                    tool_use_id="srvtoolu_1",
                    content={
                        "type": "web_search_tool_result_error",
                        "error_code": "max_uses_exceeded",
                    },
                ),
                _block(type="text", text="I could not search.", citations=None),
            ]
        )
        turn = client.send_conversation("s", MESSAGES, builtin_tools=["web_search"])
        assert turn.builtin_tool_uses == {}
        assert turn.sources == []

    def test_a_fetched_page_is_a_use_and_a_source(self) -> None:
        client = _claude_client()
        client.client.messages.create.return_value = _claude_response(
            [
                _block(
                    type="web_fetch_tool_result",
                    tool_use_id="srvtoolu_2",
                    content={
                        "type": "web_fetch_result",
                        "url": "https://example.com/doc",
                        "content": {"type": "document", "title": "Doc"},
                    },
                ),
                _block(type="text", text="It says hello.", citations=None),
            ]
        )
        turn = client.send_conversation("s", MESSAGES, builtin_tools=["web_fetch"])
        assert turn.builtin_tool_uses == {"web_fetch": 1}
        assert turn.sources == [AISource(url="https://example.com/doc", title="Doc")]

    def test_a_paused_turn_is_resumed_and_merged(self) -> None:
        client = _claude_client()
        list_first = _search_blocks("Searching more.")[:2]
        client.client.messages.create.side_effect = [
            _claude_response(list_first, stop_reason="pause_turn"),
            _claude_response(_search_blocks()),
        ]
        turn = client.send_conversation("s", MESSAGES, builtin_tools=["web_search"])
        assert client.client.messages.create.call_count == 2
        list_resumed = client.client.messages.create.call_args.kwargs["messages"]
        assert list_resumed[-1]["role"] == "assistant"
        assert [block["type"] for block in list_resumed[-1]["content"]] == [
            "server_tool_use",
            "web_search_tool_result",
        ]
        assert turn.finish_reason == AIFinishReason.COMPLETE
        assert turn.text == "Version 2.34.2."
        assert turn.builtin_tool_uses == {"web_search": 2}
        assert len(turn.raw_content) == 5
        assert turn.usage.input_tokens == 200
        assert turn.usage.output_tokens == 40

    def test_a_turn_that_stays_paused_reports_paused(self) -> None:
        client = _claude_client()
        client.client.messages.create.return_value = _claude_response(
            _search_blocks()[:2], stop_reason="pause_turn"
        )
        turn = client.send_conversation("s", MESSAGES, builtin_tools=["web_search"])
        assert turn.finish_reason == AIFinishReason.PAUSED
        assert (
            client.client.messages.create.call_count
            == AiAnthropicCompletions.INT_MAX_PAUSE_RESUMES + 1
        )

    def test_a_streamed_turn_keeps_its_citations(self) -> None:
        def _ns(**kwargs: Any) -> SimpleNamespace:
            return SimpleNamespace(**kwargs)

        list_events = [
            _ns(
                type="message_start",
                message=_ns(
                    usage=_ns(
                        input_tokens=50, cache_read_input_tokens=None, output_tokens=1
                    )
                ),
            ),
            _ns(
                type="content_block_start",
                index=0,
                content_block=_block(
                    type="web_search_tool_result",
                    tool_use_id="srvtoolu_1",
                    content=[{"type": "web_search_result", "url": "https://a.example"}],
                ),
            ),
            _ns(type="content_block_stop", index=0),
            _ns(
                type="content_block_start",
                index=1,
                content_block=_ns(type="text", text=""),
            ),
            _ns(
                type="content_block_delta",
                index=1,
                delta=_ns(
                    type="citations_delta",
                    citation={"url": "https://a.example", "title": "A"},
                ),
            ),
            _ns(
                type="content_block_delta",
                index=1,
                delta=_ns(type="text_delta", text="Answer."),
            ),
            _ns(type="content_block_stop", index=1),
            _ns(
                type="message_delta",
                delta=_ns(stop_reason="end_turn"),
                usage=_ns(output_tokens=9),
            ),
            _ns(type="message_stop"),
        ]
        client = _claude_client()
        client.client.messages.create.return_value = iter(list_events)
        events = list(
            client.send_conversation_streaming(
                "s", MESSAGES, builtin_tools=["web_search"]
            )
        )
        turn = events[-1].turn
        assert turn is not None
        assert turn.text == "Answer."
        assert turn.builtin_tool_uses == {"web_search": 1}
        assert turn.sources == [AISource(url="https://a.example", title="A")]
        assert turn.raw_content[1]["citations"] == [
            {"url": "https://a.example", "title": "A"}
        ]

    def test_a_one_shot_prompt_reports_uses_and_sources(self) -> None:
        client = _claude_client()
        client.client.messages.create.return_value = _claude_response(_search_blocks())
        result = client.send_prompt_with_result(
            "What is new?",
            other_params=AICompletionsPromptParamsBase(builtin_tools=["web_search"]),
        )
        assert result.text == "Version 2.34.2."
        assert result.builtin_tool_uses == {"web_search": 1}
        assert [source.url for source in result.sources] == [
            "https://pypi.org/project/requests/"
        ]
        kwargs = client.client.messages.create.call_args.kwargs
        assert kwargs["tools"] == [
            {"type": "web_search_20250305", "name": "web_search"}
        ]
        assert kwargs["messages"][-1]["role"] == "user"

    def test_the_search_fee_is_added_to_the_request_cost(self) -> None:
        client = _claude_client()
        client.client.messages.create.return_value = _claude_response(_search_blocks())
        turn = client.send_conversation("s", MESSAGES, builtin_tools=["web_search"])
        assert turn.cost is not None
        item = turn.cost.calls[0]
        assert item.builtin_tool_uses == {"web_search": 1}
        assert item.builtin_tool_usd == Decimal("0.01")
        assert item.usd_cost is not None and item.usd_cost > Decimal("0.01")
        assert turn.cost.total_usd == item.usd_cost

    def test_a_structured_call_refuses_builtin_tools(self) -> None:
        class _Answer(AIStructuredPrompt):
            answer: str = ""

            @staticmethod
            def get_prompt(**kwargs: Any) -> str:
                return "x"

        client = _claude_client()
        with pytest.raises(AiProviderCapabilityUnsupportedError, match="structured"):
            client.strict_schema_prompt(
                "What is new?",
                _Answer,
                other_params=AICompletionsPromptParamsBase(
                    builtin_tools=["web_search"]
                ),
            )
        client.client.messages.create.assert_not_called()


# ── OpenAI ──────────────────────────────────────────────────────────────────

openai = pytest.importorskip("openai")

from ai_api_unified.completions.ai_openai_completions import (  # noqa: E402
    AiOpenAICompletions,
)
from ai_api_unified.completions.ai_openai_responses_completions import (  # noqa: E402
    AiOpenAIResponsesCompletions,
)


def _responses_client() -> AiOpenAIResponsesCompletions:
    with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
        client = AiOpenAIResponsesCompletions(model="gpt-6-luna")
    client.client = Mock()
    return client


def _responses_result(items: list[Any]) -> Mock:
    return Mock(
        output=items,
        output_text="Version 2.34.2.",
        status="completed",
        usage=Mock(
            input_tokens=20,
            output_tokens=8,
            total_tokens=28,
            input_tokens_details=Mock(cached_tokens=None),
            output_tokens_details=Mock(reasoning_tokens=0),
        ),
    )


def _search_call(str_action: str, str_status: str = "completed") -> Mock:
    item = Mock(spec=["type", "status", "action", "model_dump"])
    item.type = "web_search_call"
    item.status = str_status
    item.action = Mock(spec=["type"], type=str_action)
    item.model_dump = Mock(
        return_value={
            "type": "web_search_call",
            "status": str_status,
            "action": {"type": str_action},
        }
    )
    return item


def _cited_message() -> Mock:
    annotation = Mock(spec=["type", "url", "title"])
    annotation.type = "url_citation"
    annotation.url = "https://pypi.org/project/requests/"
    annotation.title = "requests"
    part = Mock(spec=["type", "text", "annotations"])
    part.type = "output_text"
    part.text = "Version 2.34.2."
    part.annotations = [annotation]
    item = Mock(spec=["type", "content", "model_dump"])
    item.type = "message"
    item.content = [part]
    item.model_dump = Mock(return_value={"type": "message", "role": "assistant"})
    return item


class TestOpenAIResponses:
    def test_openais_own_host_has_its_catalog(self) -> None:
        assert set(_responses_client().capabilities.builtin_tools) == {
            AIBuiltinToolKind.WEB_SEARCH,
            AIBuiltinToolKind.FILE_SEARCH,
            AIBuiltinToolKind.CODE_EXECUTION,
            AIBuiltinToolKind.MCP,
            AIBuiltinToolKind.IMAGE_GENERATION,
            AIBuiltinToolKind.TOOL_SEARCH,
            AIBuiltinToolKind.SHELL,
            AIBuiltinToolKind.APPLY_PATCH,
        }

    def test_another_host_has_none(self) -> None:
        client = _responses_client()
        client.base_url = "https://gateway.example.com/v1"
        assert client.capabilities.builtin_tools == ()
        with pytest.raises(AiProviderCapabilityUnsupportedError, match="web_search"):
            client.send_conversation("s", MESSAGES, builtin_tools=["web_search"])

    def test_the_request_carries_the_tool_its_filter_and_its_limit(self) -> None:
        client = _responses_client()
        client.client.responses.create.return_value = _responses_result(
            [_cited_message()]
        )
        client.send_conversation(
            "s",
            MESSAGES,
            builtin_tools=[
                {"kind": "web_search", "max_uses": 2, "blocked_domains": ["x.com"]}
            ],
        )
        kwargs = client.client.responses.create.call_args.kwargs
        assert kwargs["tools"] == [
            {"type": "web_search", "filters": {"blocked_domains": ["x.com"]}}
        ]
        assert kwargs["max_tool_calls"] == 2

    def test_each_search_is_a_use_and_page_reads_are_not(self) -> None:
        client = _responses_client()
        client.client.responses.create.return_value = _responses_result(
            [
                _search_call("search"),
                _search_call("open_page"),
                _search_call("search"),
                _search_call("search", str_status="failed"),
                _cited_message(),
            ]
        )
        turn = client.send_conversation("s", MESSAGES, builtin_tools=["web_search"])
        assert turn.builtin_tool_uses == {"web_search": 2}
        assert turn.sources == [
            AISource(url="https://pypi.org/project/requests/", title="requests")
        ]
        assert turn.tool_calls == []
        assert turn.finish_reason == AIFinishReason.COMPLETE

    def test_a_one_shot_prompt_runs_as_a_conversation_turn(self) -> None:
        client = _responses_client()
        client.client.responses.create.return_value = _responses_result(
            [_search_call("search"), _cited_message()]
        )
        str_text = client.send_prompt(
            "What is new?",
            other_params=AICompletionsPromptParamsBase(builtin_tools=["web_search"]),
        )
        assert str_text == "Version 2.34.2."
        kwargs = client.client.responses.create.call_args.kwargs
        assert kwargs["tools"] == [{"type": "web_search"}]

    def test_web_fetch_is_refused_with_what_the_model_has(self) -> None:
        client = _responses_client()
        with pytest.raises(
            AiProviderCapabilityUnsupportedError, match="has: web_search"
        ):
            client.send_conversation("s", MESSAGES, builtin_tools=["web_fetch"])
        client.client.responses.create.assert_not_called()


def test_the_chat_completions_engine_has_no_builtin_tools() -> None:
    with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
        client = AiOpenAICompletions(model="gpt-6-luna")
    client.client = Mock()
    assert client.capabilities.builtin_tools == ()
    with pytest.raises(AiProviderCapabilityUnsupportedError, match="none"):
        client.send_conversation("s", MESSAGES, builtin_tools=["web_search"])
    with pytest.raises(AiProviderCapabilityUnsupportedError, match="none"):
        client.send_prompt(
            "What is new?",
            other_params=AICompletionsPromptParamsBase(builtin_tools=["web_search"]),
        )
    client.client.chat.completions.create.assert_not_called()


# ── Gemini ──────────────────────────────────────────────────────────────────

pytest.importorskip("google.genai")

from ai_api_unified.completions.ai_google_gemini_capabilities import (  # noqa: E402
    AICompletionsCapabilitiesGoogle,
)
from ai_api_unified.completions.ai_google_gemini_completions import (  # noqa: E402
    GoogleGeminiCompletions,
)


def _gemini_client(mock_client: Mock, model: str) -> GoogleGeminiCompletions:
    with patch.object(
        GoogleGeminiCompletions,
        "_initialize_client",
        lambda self: setattr(self, "client", mock_client),
    ):
        return GoogleGeminiCompletions(model=model)


def _gemini_response(
    *, list_queries: list[str], list_urls: list[str], list_fetched: list[str]
) -> Mock:
    part = Mock(spec=["function_call", "text", "thought", "model_dump"])
    part.function_call = None
    part.text = "Version 2.34.2."
    part.thought = None
    part.model_dump = Mock(side_effect=TypeError("test double"))
    candidate = Mock(
        spec=["content", "finish_reason", "grounding_metadata", "url_context_metadata"]
    )
    candidate.content = Mock(parts=[part])
    candidate.finish_reason = "FinishReason.STOP"
    candidate.grounding_metadata = SimpleNamespace(
        web_search_queries=list_queries,
        grounding_chunks=[
            SimpleNamespace(web=SimpleNamespace(uri=url, title="pypi.org"))
            for url in list_urls
        ],
    )
    candidate.url_context_metadata = SimpleNamespace(
        url_metadata=[
            SimpleNamespace(
                retrieved_url=url,
                url_retrieval_status="UrlRetrievalStatus.URL_RETRIEVAL_STATUS_SUCCESS",
            )
            for url in list_fetched
        ]
    )
    return Mock(
        candidates=[candidate],
        usage_metadata=Mock(
            prompt_token_count=30,
            candidates_token_count=12,
            total_token_count=42,
            cached_content_token_count=None,
        ),
    )


class TestGemini:
    def test_kinds_by_model_generation(self) -> None:
        assert set(
            _gemini_client(Mock(), "gemini-3.8-flash").capabilities.builtin_tools
        ) == {
            AIBuiltinToolKind.WEB_SEARCH,
            AIBuiltinToolKind.WEB_FETCH,
            AIBuiltinToolKind.CODE_EXECUTION,
            AIBuiltinToolKind.MAPS,
            AIBuiltinToolKind.FILE_SEARCH,
        }
        assert AICompletionsCapabilitiesGoogle.for_model(
            "gemini-2.0-flash"
        ).builtin_tools == (AIBuiltinToolKind.WEB_SEARCH,)
        assert (
            AICompletionsCapabilitiesGoogle.for_model("gemini-1.5-flash").builtin_tools
            == ()
        )

    def test_the_config_carries_googles_own_tools(self) -> None:
        mock_client = Mock()
        mock_client.models.generate_content.return_value = _gemini_response(
            list_queries=["requests version"],
            list_urls=["https://redirect.example/1"],
            list_fetched=[],
        )
        client = _gemini_client(mock_client, "gemini-3.8-flash")
        client.send_conversation(
            "s", MESSAGES, builtin_tools=["web_search", "web_fetch"]
        )
        config = mock_client.models.generate_content.call_args.kwargs["config"]
        assert config.tools[0].google_search is not None
        assert config.tools[1].url_context is not None

    def test_each_query_is_a_use_on_gemini_3(self) -> None:
        mock_client = Mock()
        mock_client.models.generate_content.return_value = _gemini_response(
            list_queries=["a", "b"],
            list_urls=["https://redirect.example/1", "https://redirect.example/2"],
            list_fetched=[],
        )
        turn = _gemini_client(mock_client, "gemini-3.8-flash").send_conversation(
            "s", MESSAGES, builtin_tools=["web_search"]
        )
        assert turn.builtin_tool_uses == {"web_search": 2}
        assert [source.url for source in turn.sources] == [
            "https://redirect.example/1",
            "https://redirect.example/2",
        ]

    def test_a_grounded_answer_is_one_use_on_gemini_2(self) -> None:
        mock_client = Mock()
        mock_client.models.generate_content.return_value = _gemini_response(
            list_queries=["a", "b", "c"],
            list_urls=["https://redirect.example/1"],
            list_fetched=[],
        )
        turn = _gemini_client(mock_client, "gemini-2.5-flash").send_conversation(
            "s", MESSAGES, builtin_tools=["web_search"]
        )
        assert turn.builtin_tool_uses == {"web_search": 1}

    def test_a_fetched_page_is_not_counted_as_a_search(self) -> None:
        mock_client = Mock()
        mock_client.models.generate_content.return_value = _gemini_response(
            list_queries=[],
            list_urls=["https://pypi.org/project/requests/"],
            list_fetched=["https://pypi.org/project/requests/"],
        )
        turn = _gemini_client(mock_client, "gemini-3.8-flash").send_conversation(
            "s", MESSAGES, builtin_tools=["web_fetch"]
        )
        assert turn.builtin_tool_uses == {"web_fetch": 1}
        assert [source.url for source in turn.sources] == [
            "https://pypi.org/project/requests/"
        ]

    @pytest.mark.parametrize(
        ("builtin_tools", "tools", "str_match"),
        [
            ([{"kind": "web_search", "max_uses": 2}], None, "max_uses"),
            (
                [{"kind": "web_search", "allowed_domains": ["a.com"]}],
                None,
                "allowed_domains",
            ),
            (["web_search"], [_weather_tool()], "caller's own tools"),
        ],
    )
    def test_options_gemini_lacks_are_refused(
        self, builtin_tools: list[Any], tools: list[AITool] | None, str_match: str
    ) -> None:
        mock_client = Mock()
        client = _gemini_client(mock_client, "gemini-3.8-flash")
        with pytest.raises(AiProviderCapabilityUnsupportedError, match=str_match):
            client.send_conversation(
                "s", MESSAGES, tools=tools, builtin_tools=builtin_tools
            )
        mock_client.models.generate_content.assert_not_called()


def test_a_prompt_with_builtin_tools_refuses_an_engine_only_parameter() -> None:
    from ai_api_unified.completions.ai_google_gemini_capabilities import (
        AICompletionsPromptParamsGoogle,
    )

    mock_client = Mock()
    client = _gemini_client(mock_client, "gemini-3.8-flash")
    with pytest.raises(AiProviderCapabilityUnsupportedError, match="top_p"):
        client.send_prompt(
            "What is new?",
            other_params=AICompletionsPromptParamsGoogle(
                builtin_tools=["web_search"], top_p=0.5
            ),
        )
    mock_client.models.generate_content.assert_not_called()
    # Without the engine-only field, the same parameter class is accepted.
    mock_client.models.generate_content.return_value = _gemini_response(
        list_queries=["a"], list_urls=[], list_fetched=[]
    )
    assert (
        client.send_prompt(
            "What is new?",
            other_params=AICompletionsPromptParamsGoogle(builtin_tools=["web_search"]),
        )
        == "Version 2.34.2."
    )


# ── Bedrock ─────────────────────────────────────────────────────────────────

pytest.importorskip("boto3")

from ai_api_unified.completions.ai_bedrock_completions import (  # noqa: E402
    AiBedrockCompletions,
)


def _bedrock_client(model: str) -> AiBedrockCompletions:
    with patch("ai_api_unified.ai_bedrock_base.boto3"):
        client = AiBedrockCompletions(model=model)
    client.client = Mock()
    client.backoff_delays = [0.0]
    client._sleep_with_backoff = lambda base_delay: None
    return client


BEDROCK_MESSAGES: list[dict[str, Any]] = [
    {"role": "user", "content": [{"text": "What is new?"}]}
]


class TestBedrock:
    def test_the_catalog_depends_on_the_model_family(self) -> None:
        assert set(
            _bedrock_client("us.amazon.nova-2-lite-v1:0").capabilities.builtin_tools
        ) == {AIBuiltinToolKind.WEB_SEARCH, AIBuiltinToolKind.CODE_EXECUTION}
        assert _bedrock_client("amazon.nova-lite-v1:0").capabilities.builtin_tools == ()
        # AWS runs none of Claude's tools; Claude can still ask the caller to.
        assert set(
            _bedrock_client(
                "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
            ).capabilities.builtin_tools
        ) == {
            AIBuiltinToolKind.SHELL,
            AIBuiltinToolKind.TEXT_EDITOR,
            AIBuiltinToolKind.MEMORY,
        }

    def test_a_search_aws_ran_is_a_use_and_not_a_tool_call(self) -> None:
        client = _bedrock_client("us.amazon.nova-2-lite-v1:0")
        client.client.converse.return_value = {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "toolUse": {
                                "toolUseId": "tooluse_1",
                                "name": "nova_grounding",
                                "input": {"query": "requests version"},
                                "type": "server_tool_use",
                            }
                        },
                        {
                            "toolResult": {
                                "toolUseId": "tooluse_1",
                                "content": [{"text": "[HIDDEN]"}],
                                "status": "success",
                                "type": "nova_grounding_result",
                            }
                        },
                        {"text": "Version 2.34.2"},
                        {
                            "citationsContent": {
                                "citations": [
                                    {
                                        "location": {
                                            "web": {
                                                "url": "https://pypi.org/project/requests/",
                                                "domain": "pypi.org",
                                            }
                                        }
                                    }
                                ]
                            }
                        },
                        {"text": "."},
                    ],
                }
            },
            "stopReason": "end_turn",
            "usage": {"inputTokens": 140, "outputTokens": 90, "totalTokens": 230},
        }
        turn = client.send_conversation(
            "s", BEDROCK_MESSAGES, builtin_tools=["web_search"]
        )
        assert client.client.converse.call_args.kwargs["toolConfig"] == {
            "tools": [{"systemTool": {"name": "nova_grounding"}}]
        }
        assert turn.text == "Version 2.34.2."
        assert turn.tool_calls == []
        assert turn.finish_reason == AIFinishReason.COMPLETE
        assert turn.builtin_tool_uses == {"web_search": 1}
        assert turn.sources == [
            AISource(url="https://pypi.org/project/requests/", title=None)
        ]
        assert turn.cost is not None
        assert turn.cost.calls[0].builtin_tool_uses == {"web_search": 1}
        assert turn.cost.calls[0].builtin_tool_usd == Decimal("0.03")

    def test_options_the_system_tool_lacks_are_refused(self) -> None:
        client = _bedrock_client("us.amazon.nova-2-lite-v1:0")
        with pytest.raises(AiProviderCapabilityUnsupportedError, match="max_uses"):
            client.send_conversation(
                "s",
                BEDROCK_MESSAGES,
                builtin_tools=[{"kind": "web_search", "max_uses": 1}],
            )
        client.client.converse.assert_not_called()


# ── Options each model's built-in tools accept ──────────────────────────────

TUPLE_TYPED_OPTION_NAMES: tuple[str, ...] = (
    "max_uses",
    "allowed_domains",
    "blocked_domains",
)


def _option_names(client: Any, str_kind: str) -> set[str]:
    return {
        option.name
        for option in client.capabilities.builtin_tool_specs[str_kind].options
    }


def test_capabilities_list_the_options_each_tool_accepts() -> None:
    claude = _claude_client()
    assert set(TUPLE_TYPED_OPTION_NAMES) <= _option_names(claude, "web_search")
    assert claude.capabilities.builtin_tool_specs["web_search"].with_own_tools
    responses = _responses_client()
    assert set(TUPLE_TYPED_OPTION_NAMES) <= _option_names(responses, "web_search")
    gemini = _gemini_client(Mock(), "gemini-3.8-flash")
    assert not set(TUPLE_TYPED_OPTION_NAMES) & _option_names(gemini, "web_search")
    assert not gemini.capabilities.builtin_tool_specs["web_search"].with_own_tools
    nova = _bedrock_client("us.amazon.nova-2-lite-v1:0")
    assert not set(TUPLE_TYPED_OPTION_NAMES) & _option_names(nova, "web_search")
    assert nova.capabilities.builtin_tool_specs["web_search"].with_own_tools
    assert (
        _bedrock_client("amazon.nova-lite-v1:0").capabilities.builtin_tool_specs == {}
    )


def test_a_host_without_builtin_tools_lists_no_specs() -> None:
    client = _responses_client()
    client.base_url = "https://gateway.example.com/v1"
    assert client.capabilities.builtin_tool_specs == {}
    assert client.capabilities.builtin_tools == ()
    assert not client.capabilities.supports_native_builtin_tools


def test_nova_runs_web_search_beside_the_callers_tools() -> None:
    client = _bedrock_client("us.amazon.nova-2-lite-v1:0")
    client.client.converse.return_value = {
        "output": {"message": {"role": "assistant", "content": [{"text": "Hi."}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 5, "outputTokens": 2, "totalTokens": 7},
    }
    client.send_conversation(
        "s", BEDROCK_MESSAGES, tools=[_weather_tool()], builtin_tools=["web_search"]
    )
    list_tools = client.client.converse.call_args.kwargs["toolConfig"]["tools"]
    assert [next(iter(tool)) for tool in list_tools] == ["toolSpec", "systemTool"]


# ── Cache and fallback ──────────────────────────────────────────────────────


def test_a_call_that_offers_builtin_tools_is_never_cached() -> None:
    assert _has_builtin_tools({"builtin_tools": ["web_search"]})
    assert _has_builtin_tools(
        {"other_params": AICompletionsPromptParamsBase(builtin_tools=["web_search"])}
    )
    assert not _has_builtin_tools({"builtin_tools": None, "other_params": None})
    assert not _has_builtin_tools({"other_params": AICompletionsPromptParamsBase()})


def test_a_fallback_candidate_needs_every_requested_kind() -> None:
    tuple_needed = _builtin_tool_capabilities(["web_search", "web_fetch"])
    assert tuple_needed == ("builtin_tool:web_search,builtin_tool:web_fetch",)
    assert _builtin_tool_capabilities(None) == ()
    search_only = SimpleNamespace(
        capabilities=SimpleNamespace(
            builtin_tools=(AIBuiltinToolKind.WEB_SEARCH,), supports_tool_use=True
        )
    )
    assert _has_capability(search_only, _builtin_tool_capabilities(["web_search"])[0])
    assert not _has_capability(search_only, tuple_needed[0])
    assert _has_capability(search_only, "builtin_tool:web_search")
    assert not _has_capability(search_only, "builtin_tool:web_fetch")
    assert _has_capability(search_only, "supports_tool_use")
    assert not _has_capability(search_only, "supports_async")


def test_a_fallback_candidate_needs_the_options_the_call_sets() -> None:
    # Gemini has web search, with no use limit and not beside own tools.
    gemini = _gemini_client(Mock(), "gemini-3.8-flash")
    claude = _claude_client()
    plain = _builtin_tool_capabilities(["web_search"])[0]
    limited = _builtin_tool_capabilities([{"kind": "web_search", "max_uses": 2}])[0]
    with_own = _builtin_tool_capabilities(["web_search"], True)[0]
    assert _has_capability(gemini, plain)
    assert not _has_capability(gemini, limited)
    assert not _has_capability(gemini, with_own)
    assert _has_capability(claude, limited)
    assert _has_capability(claude, with_own)


# ── One-shot prompts: what is not an answer ─────────────────────────────────


@pytest.mark.parametrize(
    ("finish_reason", "class_error"),
    [
        (AIFinishReason.REFUSAL, AiProviderRefusalError),
        (AIFinishReason.PAUSED, AiProviderTurnPausedError),
    ],
)
def test_a_prompt_that_has_no_answer_raises(
    finish_reason: AIFinishReason, class_error: type[RuntimeError]
) -> None:
    client = _claude_client()
    turn = AITurnResult(text="Partial.", finish_reason=finish_reason)
    params = AICompletionsPromptParamsBase(builtin_tools=["web_search"])
    with patch.object(client, "_send_conversation_provider", return_value=turn):
        with pytest.raises(class_error):
            client.send_prompt("Hi", other_params=params)
    list_events = [
        AIConversationStreamEvent(text="Partial."),
        AIConversationStreamEvent(turn=turn),
    ]
    with patch.object(
        client, "_send_conversation_streaming_provider", return_value=iter(list_events)
    ):
        list_pieces: list[str] = []
        with pytest.raises(class_error):
            for str_piece in client.send_prompt_streaming("Hi", other_params=params):
                list_pieces.append(str_piece)
    # The text reached the caller before the error did.
    assert list_pieces == ["Partial."]
    assert issubclass(class_error, RuntimeError)


def test_a_prompt_refuses_a_tool_the_caller_runs() -> None:
    client = _claude_client()
    with pytest.raises(AiProviderCapabilityUnsupportedError, match="send_conversation"):
        client.send_prompt(
            "Hi", other_params=AICompletionsPromptParamsBase(builtin_tools=["shell"])
        )
    client.client.messages.create.assert_not_called()


# ── Request cost ────────────────────────────────────────────────────────────


def _cost_item(**fields: Any) -> AIRequestCostLineItem:
    return AIRequestCostLineItem(
        call_id="c",
        provider="anthropic",
        provider_engine="claude",
        model="claude-haiku-5-5",
        operation="send_conversation",
        **{"input_tokens": 10, "output_tokens": 5, **fields},
    )


def test_a_tool_with_no_price_on_record_makes_the_call_unpriced() -> None:
    assert not _cost_item(usd_cost=Decimal("0.01")).unpriced
    assert _cost_item(usd_cost=None).unpriced
    assert _cost_item(
        usd_cost=Decimal("0.01"), builtin_tool_unpriced=("code_execution",)
    ).unpriced


def test_the_calls_of_one_resumed_turn_are_served_together() -> None:
    scope = RequestCostScope("send_conversation")
    scope._items = [
        _cost_item(usd_cost=Decimal("0.5")),
        _cost_item(
            usd_cost=Decimal("0.02"),
            turn_id="t",
            builtin_tool_uses={"web_search": 1},
            builtin_tool_usd=Decimal("0.01"),
        ),
        _cost_item(usd_cost=Decimal("0.03"), turn_id="t"),
    ]
    scope.mark_served()
    report = scope.build_report("ok")
    assert [item.served for item in report.calls] == [False, True, True]
    assert report.total_usd == Decimal("0.55")
    # Only the earlier, separate attempt was wasted.
    assert report.wasted_usd == Decimal("0.5")
    assert report.builtin_tool_uses == {"web_search": 1}
    assert report.builtin_tool_usd == Decimal("0.01")
    scope.discard_last_served()
    assert not any(item.served for item in scope.build_report("ok").calls)


def test_a_turn_group_is_shared_when_nested_and_gone_afterwards() -> None:
    with resumed_turn_scope() as str_outer, resumed_turn_scope() as str_inner:
        assert str_inner == str_outer == RESUMED_TURN_ID.get()
    assert RESUMED_TURN_ID.get() is None


def test_a_stream_the_caller_abandons_keeps_its_cost_scope() -> None:
    client = _claude_client()
    list_order: list[str] = []

    def _provider() -> Any:
        try:
            yield "one"
            yield "two"
        finally:
            list_order.append("provider call closed")

    class _Scope(RequestCostScope):
        def build_report(self, *args: Any, **kwargs: Any) -> Any:
            list_order.append("report built")
            return super().build_report(*args, **kwargs)

    with patch("ai_api_unified.middleware.request_cost.RequestCostScope", _Scope):
        stream = client._stream_with_request_cost_scope("send_prompt", _provider)
        assert next(stream) == "one"
        stream.close()
    # The provider call ends, and records its cost, before the report.
    assert list_order[0] == "provider call closed"
    assert "report built" in list_order


# ── An empty allow list is not "everything" ─────────────────────────────────


def test_an_empty_allow_list_is_refused() -> None:
    with pytest.raises(ValueError, match="allowed_domains is empty"):
        AIBuiltinTool(kind="web_search", allowed_domains=[])
    with pytest.raises(ValueError, match="allowed_domains is empty"):
        AIBuiltinTool(kind="web_search", options={"allowed_domains": []})
    dict_server: dict[str, Any] = {
        "server_label": "s",
        "server_url": "https://s.example/mcp",
    }
    with pytest.raises(ValueError, match="allowed_tools is empty"):
        AIBuiltinTool(kind="mcp", options={**dict_server, "allowed_tools": []})
    # Nothing blocked is what an empty block list says, so it is fine.
    assert AIBuiltinTool(kind="web_search", blocked_domains=[]).blocked_domains is None
    assert AIBuiltinTool(kind="mcp", options=dict_server).kind == "mcp"


# ── Claude's sandbox across an unfinished turn ──────────────────────────────


@pytest.mark.parametrize(
    ("finish_reason", "bool_reused"),
    [
        (AIFinishReason.PAUSED, True),
        (AIFinishReason.TOOL_USE, True),
        (AIFinishReason.COMPLETE, False),
    ],
)
def test_an_unfinished_turn_goes_back_to_its_sandbox(
    finish_reason: AIFinishReason, bool_reused: bool
) -> None:
    client = _claude_client()
    turn = AITurnResult(
        finish_reason=finish_reason,
        raw_content=[{"type": "text", "text": "Working."}],
        container_id="container_1",
    )
    messages = client.extend_messages_with_turn(list(MESSAGES), turn)
    # The history is plain JSON, so a caller may store it between calls.
    messages = json.loads(json.dumps(messages))
    client.client.messages.create.return_value = _claude_response(
        [_block(type="text", text="Done.")]
    )
    client.send_conversation("s", messages, builtin_tools=["code_execution"])
    kwargs = client.client.messages.create.call_args.kwargs
    assert kwargs.get("container") == ("container_1" if bool_reused else None)
    assert kwargs["messages"][-1] == {
        "role": "assistant",
        "content": [{"type": "text", "text": "Working."}],
    }
    # The caller's own history is left as it was.
    assert ("container_id" in messages[-1]) is bool_reused


def test_a_turn_reports_the_sandbox_it_used() -> None:
    client = _claude_client()
    response = _claude_response([_block(type="text", text="Done.")])
    response.container = SimpleNamespace(id="container_9")
    client.client.messages.create.return_value = response
    turn = client.send_conversation("s", MESSAGES, builtin_tools=["code_execution"])
    assert turn.container_id == "container_9"


@pytest.mark.parametrize(
    ("builtin_tools", "bool_named"),
    [
        (["code_execution"], True),
        ([AIBuiltinTool.native_tool("code_execution_20250825")], True),
        (
            [AIBuiltinTool(kind="web_search", options={"type": "web_search_20260318"})],
            True,
        ),
        (["web_search", "web_fetch"], False),
        (None, False),
    ],
)
def test_a_request_names_a_sandbox_only_when_a_tool_runs_code(
    builtin_tools: Any, bool_named: bool
) -> None:
    # The API rejects a sandbox id on any other request (live, 2026-12-13).
    client = _claude_client()
    client.client.messages.create.return_value = _claude_response(
        [_block(type="text", text="Done.")]
    )
    messages = [
        *MESSAGES,
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "Working."}],
            "container_id": "container_1",
        },
    ]
    client.send_conversation("s", messages, builtin_tools=builtin_tools)
    kwargs = client.client.messages.create.call_args.kwargs
    assert ("container" in kwargs) is bool_named
    assert "container_id" not in kwargs["messages"][-1]


# ── A request never widens what was checked ─────────────────────────────────


@pytest.mark.parametrize(
    "class_adapter", [AIToolAdapterAnthropic, AIToolAdapterOpenAIResponses]
)
def test_a_native_tool_is_sent_as_the_type_the_policy_read(class_adapter: Any) -> None:
    tool = AIBuiltinTool.native_tool("computer", name="computer")
    # The options stay a plain dict, so a later change must not count.
    tool.options["type"] = "web_search"
    (sent,) = class_adapter.builtin_request((tool,), "m").tools
    assert sent["type"] == "computer"


@pytest.mark.parametrize(
    "dict_override",
    [{"default_config": {"enabled": True}}, {"configs": {"write": {"enabled": True}}}],
)
def test_an_mcp_allow_list_cannot_be_undone(dict_override: dict[str, Any]) -> None:
    dict_server: dict[str, Any] = {
        "server_label": "s",
        "server_url": "https://s.example/mcp",
    }
    client = _claude_client()
    with pytest.raises(ValueError, match="not both"):
        client.send_conversation(
            "s",
            MESSAGES,
            builtin_tools=[
                AIBuiltinTool(
                    kind="mcp",
                    options={**dict_server, "allowed_tools": ["read"], **dict_override},
                )
            ],
        )
    client.client.messages.create.assert_not_called()
    # Without the list, the caller's own configuration goes through.
    request = AIToolAdapterAnthropic.builtin_request(
        (AIBuiltinTool(kind="mcp", options={**dict_server, **dict_override}),), "m"
    )
    assert dict_override.items() <= request.tools[0].items()


def test_a_candidate_that_would_refuse_the_request_is_not_eligible() -> None:
    claude = _claude_client()
    openai_only = AIBuiltinTool(
        kind="web_search", options={"type": "web_search_preview"}
    )
    assert not claude.serves_builtin_tools([openai_only], own_tools=False)
    version = AIBuiltinTool(kind="web_search", options={"type": "web_search_20260318"})
    assert claude.serves_builtin_tools([version], own_tools=False)


def test_a_native_name_for_a_caller_run_tool_is_recognized() -> None:
    client = _claude_client()
    client.client.messages.create.return_value = _claude_response(
        [_block(type="tool_use", id="t1", name="bash", input={"command": "ls"})],
        "tool_use",
    )
    turn = client.send_conversation(
        "s",
        MESSAGES,
        builtin_tools=[AIBuiltinTool.native_tool("bash_20250124", name="bash")],
    )
    assert turn.tool_calls[0].builtin_tool == "shell"


def test_a_prompt_can_pick_the_only_version_the_lists_allow() -> None:
    client = _claude_client()
    client.set_builtin_tool_policy(
        AIBuiltinToolPolicy(
            allow=["claude:web_search_20260318", "claude:bash_20241022"]
        )
    )
    client.client.messages.create.return_value = _claude_response(
        [_block(type="text", text="Found it.")], "end_turn"
    )
    search = AIBuiltinTool(kind="web_search", options={"type": "web_search_20260318"})
    str_text = client.send_prompt(
        "Hi", other_params=AICompletionsPromptParamsBase(builtin_tools=[search])
    )
    assert str_text == "Found it."
    (sent,) = client.client.messages.create.call_args.kwargs["tools"]
    assert sent["type"] == "web_search_20260318"
    # A tool the caller answers is refused by its own error, not a KeyError.
    shell = AIBuiltinTool(kind="shell", options={"type": "bash_20241022"})
    with pytest.raises(AiProviderCapabilityUnsupportedError, match="one-shot"):
        client.send_prompt(
            "Hi", other_params=AICompletionsPromptParamsBase(builtin_tools=[shell])
        )
    assert not client.serves_builtin_tools([shell], own_tools=False, one_shot=True)
