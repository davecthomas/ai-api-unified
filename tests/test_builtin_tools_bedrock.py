# test_builtin_tools_bedrock.py
"""
Mocked tests for built-in tools on Bedrock Converse: Nova 2's system tools
(web grounding and the code interpreter), Anthropic's caller-run tools on
Claude models, and the models.json policy. Response blocks have the structure
the live API returned on 2026-12-13.
"""

from decimal import Decimal
from typing import Any
from unittest.mock import Mock, patch

import pytest

from ai_api_unified import (
    AIBuiltinTool,
    AiBuiltinToolDeniedError,
    AIBuiltinToolKind,
    AIBuiltinToolPolicy,
    AIBuiltinToolRunsOn,
    AISource,
)
from ai_api_unified.ai_base import (
    AICompletionsPromptParamsBase,
    AIFinishReason,
    AITool,
    AITurnResult,
)
from ai_api_unified.ai_provider_exceptions import AiProviderCapabilityUnsupportedError

pytest.importorskip("boto3")

from ai_api_unified.completions.ai_bedrock_completions import (  # noqa: E402
    AiBedrockCompletions,
)
from ai_api_unified.completions.ai_bedrock_tools import (  # noqa: E402
    AIToolAdapterBedrock,
)

NOVA: str = "us.amazon.nova-2-lite-v1:0"
NOVA_GLOBAL: str = "global.amazon.nova-2-lite-v1:0"
HAIKU: str = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
SONNET: str = "us.anthropic.claude-sonnet-4-6"
SET_CLAUDE_KINDS: set[str] = {"shell", "text_editor", "memory"}
WEATHER: AITool = AITool(
    name="get_weather",
    description="Returns the weather.",
    input_schema={"type": "object", "properties": {"city": {"type": "string"}}},
)


def _client(model: str, **policy: Any) -> AiBedrockCompletions:
    with patch("ai_api_unified.ai_bedrock_base.boto3"):
        client = AiBedrockCompletions(model=model)
    client.client = Mock()
    client.backoff_delays = [0.0]
    client._sleep_with_backoff = lambda base_delay: None
    client.set_builtin_tool_policy(AIBuiltinToolPolicy(**policy))
    return client


def _messages() -> list[dict[str, Any]]:
    return [{"role": "user", "content": "Hi."}]


def _respond(
    client: AiBedrockCompletions,
    *blocks: dict[str, Any],
    stop_reason: str = "end_turn",
) -> None:
    client.client.converse.return_value = {
        "output": {"message": {"role": "assistant", "content": list(blocks)}},
        "stopReason": stop_reason,
        "usage": {"inputTokens": 100, "outputTokens": 20, "totalTokens": 120},
    }


def _sent(client: AiBedrockCompletions) -> dict[str, Any]:
    return client.client.converse.call_args.kwargs


def _server_use(name: str, **tool_input: Any) -> dict[str, Any]:
    return {
        "toolUse": {
            "toolUseId": "tooluse_1",
            "name": name,
            "input": tool_input,
            "type": "server_tool_use",
        }
    }


def _server_result(
    name: str, content: list[dict[str, Any]], status: str = "success"
) -> dict[str, Any]:
    return {
        "toolResult": {
            "toolUseId": "tooluse_1",
            "content": content,
            "status": status,
            "type": f"{name}_result",
        }
    }


def _code_result(
    stdout: str = "", stderr: str = "", exit_code: int = 0
) -> dict[str, Any]:
    return {
        "stdOut": stdout,
        "stdErr": stderr,
        "exitCode": exit_code,
        "isError": exit_code != 0,
    }


def _caller_use(name: str, **tool_input: Any) -> dict[str, Any]:
    return {
        "toolUse": {
            "toolUseId": "tooluse_1",
            "name": name,
            "input": tool_input,
            "type": "tool_use",
        }
    }


class TestCatalog:
    @pytest.mark.parametrize(
        ("model", "kinds"),
        [
            (NOVA, {"web_search", "code_execution"}),
            (NOVA_GLOBAL, {"code_execution"}),
            ("us.amazon.nova-pro-v1:0", set()),
            ("amazon.nova-lite-v1:0", set()),
            (HAIKU, SET_CLAUDE_KINDS),
            (SONNET, SET_CLAUDE_KINDS),
            ("us.anthropic.claude-opus-4-5-20251101-v1:0", SET_CLAUDE_KINDS),
            ("us.anthropic.claude-3-5-haiku-20241022-v1:0", set()),
            ("us.deepseek.r1-v1:0", set()),
        ],
    )
    def test_each_model_lists_the_tools_it_takes(
        self, model: str, kinds: set[str]
    ) -> None:
        capabilities = _client(model).capabilities
        assert set(capabilities.builtin_tool_specs) == kinds
        assert {kind.value for kind in capabilities.builtin_tools} == kinds

    def test_who_runs_each_tool(self) -> None:
        for spec in _client(NOVA).capabilities.builtin_tool_specs.values():
            assert spec.runs_on == AIBuiltinToolRunsOn.PROVIDER
            assert spec.with_own_tools
        for spec in _client(HAIKU).capabilities.builtin_tool_specs.values():
            assert spec.runs_on == AIBuiltinToolRunsOn.CALLER

    @pytest.mark.parametrize(
        ("name", "kind"),
        [
            ("nova_grounding", "web_search"),
            ("NOVA_GROUNDING ", "web_search"),
            ("nova_code_interpreter", "code_execution"),
            ("bash_20250124", "shell"),
            ("text_editor_20250728", "text_editor"),
            ("memory_20250818", "memory"),
            ("get_weather", None),
        ],
    )
    def test_the_kind_behind_a_provider_name(self, name: str, kind: str | None) -> None:
        assert AIToolAdapterBedrock.builtin_kind_of_type(name) == kind


class TestNovaSystemTools:
    @pytest.mark.parametrize(
        ("kind", "name"),
        [
            ("web_search", "nova_grounding"),
            ("code_execution", "nova_code_interpreter"),
        ],
    )
    def test_request_alone_and_beside_the_callers_tool(
        self, kind: str, name: str
    ) -> None:
        client = _client(NOVA)
        _respond(client, {"text": "Hi."})
        client.send_conversation("s", _messages(), builtin_tools=[kind])
        assert _sent(client)["toolConfig"] == {
            "tools": [{"systemTool": {"name": name}}]
        }
        client.send_conversation(
            "s", _messages(), tools=[WEATHER], builtin_tools=[kind]
        )
        list_tools = _sent(client)["toolConfig"]["tools"]
        assert {"systemTool": {"name": name}} in list_tools
        assert [t["toolSpec"]["name"] for t in list_tools if "toolSpec" in t] == [
            "get_weather"
        ]

    def test_a_search_reports_its_use_sources_and_fee(self) -> None:
        client = _client(NOVA)
        dict_web = {"url": "https://example.com/a", "domain": "example.com"}
        _respond(
            client,
            _server_use("nova_grounding", query="python release"),
            _server_result("nova_grounding", [{"text": "[HIDDEN]"}]),
            {"text": "It is 3.15.2"},
            {"citationsContent": {"citations": [{"location": {"web": dict_web}}]}},
            {"text": "."},
        )
        turn: AITurnResult = client.send_conversation(
            "s", _messages(), builtin_tools=["web_search"]
        )
        assert turn.text == "It is 3.15.2."
        assert turn.finish_reason == AIFinishReason.COMPLETE
        assert turn.tool_calls == []
        assert turn.builtin_tool_uses == {"web_search": 1}
        assert turn.sources == [AISource(url="https://example.com/a", title=None)]
        call = turn.builtin_tool_calls[0]
        assert (call.kind, call.ok, call.input) == (
            "web_search",
            True,
            {"query": "python release"},
        )
        assert turn.cost is not None
        assert turn.cost.calls[0].builtin_tool_usd == Decimal("0.03")

    @pytest.mark.parametrize("bool_text", [False, True])
    def test_a_code_run_reports_its_program_and_output(self, bool_text: bool) -> None:
        client = _client(NOVA)
        dict_run: dict[str, Any] = _code_result(stdout="5117")
        content: dict[str, Any] = {"json": dict_run}
        if bool_text:
            content = {
                "text": '{"stdOut": "5117", "stdErr": "", "exitCode": 0, '
                '"isError": false}'
            }
        _respond(
            client,
            _server_use("nova_code_interpreter", snippet="print(5117)"),
            _server_result("nova_code_interpreter", [content]),
            {"text": "5117"},
        )
        turn = client.send_conversation(
            "s", _messages(), builtin_tools=["code_execution"]
        )
        assert turn.builtin_tool_uses == {"code_execution": 1}
        assert turn.tool_calls == []
        call = turn.builtin_tool_calls[0]
        assert call.ok
        assert call.output == "5117"
        assert call.input == {"snippet": "print(5117)"}

    def test_a_program_that_raised_is_not_ok(self) -> None:
        # AWS reports the tool call as a success and the failure inside it.
        client = _client(NOVA)
        dict_run = _code_result(stderr="ZeroDivisionError", exit_code=1)
        _respond(
            client,
            _server_use("nova_code_interpreter", snippet="1/0"),
            _server_result("nova_code_interpreter", [{"json": dict_run}]),
            {"text": "It raised."},
        )
        turn = client.send_conversation(
            "s", _messages(), builtin_tools=["code_execution"]
        )
        call = turn.builtin_tool_calls[0]
        assert not call.ok
        assert call.output == "ZeroDivisionError"
        assert turn.builtin_tool_uses == {}

    def test_a_failed_search_is_not_a_use(self) -> None:
        client = _client(NOVA)
        _respond(
            client,
            _server_use("nova_grounding", query="x"),
            _server_result("nova_grounding", [{"text": "failed"}], status="error"),
            {"text": "I could not search."},
        )
        turn = client.send_conversation("s", _messages(), builtin_tools=["web_search"])
        assert not turn.builtin_tool_calls[0].ok
        assert turn.builtin_tool_uses == {}

    def test_the_callers_tool_call_still_surfaces(self) -> None:
        client = _client(NOVA)
        _respond(
            client,
            _server_use("nova_grounding", query="x"),
            _server_result("nova_grounding", [{"text": "[HIDDEN]"}]),
            {
                "toolUse": {
                    "toolUseId": "tooluse_2",
                    "name": "get_weather",
                    "input": {"city": "Paris"},
                }
            },
            stop_reason="tool_use",
        )
        turn = client.send_conversation(
            "s", _messages(), tools=[WEATHER], builtin_tools=["web_search"]
        )
        assert turn.finish_reason == AIFinishReason.TOOL_USE
        assert [(call.name, call.builtin_tool) for call in turn.tool_calls] == [
            ("get_weather", None)
        ]
        assert turn.builtin_tool_uses == {"web_search": 1}

    def test_a_turn_replays_with_its_system_tool_blocks(self) -> None:
        client = _client(NOVA)
        _respond(
            client,
            _server_use("nova_grounding", query="x"),
            _server_result("nova_grounding", [{"text": "[HIDDEN]"}]),
            {"text": "Done."},
        )
        messages = _messages()
        turn = client.send_conversation("s", messages, builtin_tools=["web_search"])
        client.extend_messages_with_turn(messages, turn)
        messages.append({"role": "user", "content": "Thanks."})
        client.send_conversation("s", messages, builtin_tools=["web_search"])
        list_replayed = _sent(client)["messages"][1]["content"]
        assert list_replayed[0]["toolUse"]["type"] == "server_tool_use"
        assert list_replayed[1]["toolResult"]["type"] == "nova_grounding_result"

    def test_a_prompt_and_a_stream_answer_with_the_tool(self) -> None:
        client = _client(NOVA)
        _respond(
            client,
            _server_use("nova_grounding", query="x"),
            _server_result("nova_grounding", [{"text": "[HIDDEN]"}]),
            {"text": "Done."},
        )
        params = AICompletionsPromptParamsBase(builtin_tools=["web_search"])
        result = client.send_prompt_with_result("Search.", other_params=params)
        assert result.text == "Done."
        assert result.builtin_tool_uses == {"web_search": 1}

        def _events() -> dict[str, Any]:
            return {
                "stream": iter(
                    [
                        {
                            "contentBlockStart": {
                                "contentBlockIndex": 0,
                                "start": {
                                    "toolUse": {
                                        "toolUseId": "tooluse_1",
                                        "name": "nova_grounding",
                                        "type": "server_tool_use",
                                    }
                                },
                            }
                        },
                        {
                            "contentBlockStart": {
                                "contentBlockIndex": 1,
                                "start": {
                                    "toolResult": {
                                        "toolUseId": "tooluse_1",
                                        "type": "nova_grounding_result",
                                        "status": "success",
                                    }
                                },
                            }
                        },
                        {
                            "contentBlockDelta": {
                                "contentBlockIndex": 2,
                                "delta": {"text": "Do"},
                            }
                        },
                        {
                            "contentBlockDelta": {
                                "contentBlockIndex": 2,
                                "delta": {"text": "ne."},
                            }
                        },
                        {"messageStop": {"stopReason": "end_turn"}},
                    ]
                )
            }

        client.client.converse_stream.side_effect = lambda **_: _events()
        assert list(client.send_prompt_streaming("Search.", other_params=params)) == [
            "Do",
            "ne.",
        ]
        events = list(
            client.send_conversation_streaming(
                "s", _messages(), builtin_tools=["web_search"]
            )
        )
        assert events[-1].turn is not None
        assert events[-1].turn.builtin_tool_uses == {"web_search": 1}

    def test_no_caller_cap_leaves_room_to_reason_around_the_tool(self) -> None:
        client = _client(NOVA)
        _respond(client, {"text": "Hi."})
        client.send_conversation("s", _messages(), builtin_tools=["web_search"])
        assert _sent(client)["inferenceConfig"]["maxTokens"] == 4096
        client.send_conversation(
            "s", _messages(), builtin_tools=["web_search"], max_response_tokens=300
        )
        assert _sent(client)["inferenceConfig"]["maxTokens"] == 300
        client.send_conversation("s", _messages())
        assert _sent(client)["inferenceConfig"]["maxTokens"] == 1024

    def test_a_native_system_tool_goes_by_name(self) -> None:
        client = _client(NOVA)
        _respond(client, {"text": "Hi."})
        tool = AIBuiltinTool.native_tool("nova_future_tool")
        client.send_conversation("s", _messages(), builtin_tools=[tool])
        assert _sent(client)["toolConfig"] == {
            "tools": [{"systemTool": {"name": "nova_future_tool"}}]
        }

    def test_options_converse_has_no_field_for_are_refused(self) -> None:
        client = _client(NOVA)
        with pytest.raises(AiProviderCapabilityUnsupportedError, match="max_uses"):
            client.send_conversation(
                "s", _messages(), builtin_tools=[{"kind": "web_search", "max_uses": 1}]
            )
        tool = AIBuiltinTool.native_tool("nova_grounding", region="us")
        with pytest.raises(ValueError, match="region"):
            client.send_conversation("s", _messages(), builtin_tools=[tool])
        client.client.converse.assert_not_called()


class TestClaudeCallerRunTools:
    @pytest.mark.parametrize(
        ("kind", "provider_type", "name"),
        [
            ("shell", "bash_20250124", "bash"),
            ("text_editor", "text_editor_20250728", "str_replace_based_edit_tool"),
            ("memory", "memory_20250818", "memory"),
        ],
    )
    def test_the_call_and_its_answer(
        self, kind: str, provider_type: str, name: str
    ) -> None:
        client = _client(HAIKU)
        _respond(client, _caller_use(name, command="view"), stop_reason="tool_use")
        messages = _messages()
        turn = client.send_conversation("s", messages, builtin_tools=[kind])
        dict_sent = _sent(client)
        assert dict_sent["additionalModelRequestFields"]["tools"] == [
            {"type": provider_type, "name": name}
        ]
        assert "anthropic_beta" not in dict_sent["additionalModelRequestFields"]
        assert "toolConfig" not in dict_sent
        assert turn.finish_reason == AIFinishReason.TOOL_USE
        assert [(call.name, call.builtin_tool) for call in turn.tool_calls] == [
            (name, kind)
        ]
        # The caller ran it, so the provider has no use to report.
        assert turn.builtin_tool_uses == {}

        client.extend_messages_with_turn(messages, turn)
        messages.append(
            client.build_tool_result_message(
                tool_call_id=turn.tool_calls[0].id, result={"content": "ok"}
            )
        )
        _respond(client, {"text": "Done."})
        answer = client.send_conversation("s", messages, builtin_tools=[kind])
        assert answer.text == "Done."
        dict_sent = _sent(client)
        # Converse refuses a toolResult unless toolConfig lists some tool.
        assert [t["toolSpec"]["name"] for t in dict_sent["toolConfig"]["tools"]] == [
            "unused_placeholder"
        ]
        assert dict_sent["additionalModelRequestFields"]["tools"][0]["name"] == name
        assert dict_sent["messages"][-1]["content"][0]["toolResult"]["content"] == [
            {"json": {"content": "ok"}}
        ]

    def test_the_callers_own_tool_stands_in_for_the_placeholder(self) -> None:
        client = _client(HAIKU)
        _respond(client, _caller_use("bash", command="ls"), stop_reason="tool_use")
        messages = _messages()
        turn = client.send_conversation(
            "s", messages, tools=[WEATHER], builtin_tools=["shell"]
        )
        client.extend_messages_with_turn(messages, turn)
        messages.append(
            client.build_tool_result_message(
                tool_call_id=turn.tool_calls[0].id, result={"stdout": ""}
            )
        )
        client.send_conversation(
            "s", messages, tools=[WEATHER], builtin_tools=["shell"]
        )
        list_tools = _sent(client)["toolConfig"]["tools"]
        assert [t["toolSpec"]["name"] for t in list_tools if "toolSpec" in t] == [
            "get_weather"
        ]

    def test_a_callers_tool_with_the_same_name_is_not_marked(self) -> None:
        client = _client(HAIKU)
        _respond(client, _caller_use("memory", key="a"), stop_reason="tool_use")
        own = AITool(name="memory", description="Mine.", input_schema={})
        turn = client.send_conversation("s", _messages(), tools=[own])
        assert turn.tool_calls[0].builtin_tool is None

    def test_a_tool_offered_by_its_native_name_is_marked(self) -> None:
        client = _client(HAIKU)
        _respond(client, _caller_use("bash", command="ls"), stop_reason="tool_use")
        native = AIBuiltinTool.native_tool("bash_20250124", name="bash")
        turn = client.send_conversation("s", _messages(), builtin_tools=[native])
        assert turn.tool_calls[0].builtin_tool == "shell"

    def test_thinking_and_provider_options_keep_the_tools(self) -> None:
        client = _client(HAIKU)
        _respond(client, {"text": "Hi."})
        dict_options: dict[str, Any] = {
            "thinking_level": "low",
            "additionalModelRequestFields": {
                "anthropic_beta": ["context-management-2025-06-27"],
                "top_k": 5,
                "tools": [{"type": "computer_20250124", "name": "computer"}],
            },
        }
        tool = AIBuiltinTool.native_tool(
            "bash_20250124", name="bash", betas=["some-beta"]
        )
        client.send_conversation(
            "s", _messages(), builtin_tools=[tool], provider_options=dict_options
        )
        dict_fields = _sent(client)["additionalModelRequestFields"]
        # A tool slipped in through provider_options would skip the policy.
        assert dict_fields["tools"] == [{"type": "bash_20250124", "name": "bash"}]
        assert dict_fields["anthropic_beta"] == [
            "context-management-2025-06-27",
            "some-beta",
        ]
        assert dict_fields["top_k"] == 5
        # The caller's own dict is left as it was.
        assert dict_options["additionalModelRequestFields"]["anthropic_beta"] == [
            "context-management-2025-06-27"
        ]

        client.send_conversation(
            "s",
            _messages(),
            builtin_tools=["shell"],
            max_response_tokens=3000,
            provider_options={"thinking_level": "low"},
        )
        dict_fields = _sent(client)["additionalModelRequestFields"]
        assert dict_fields["thinking"]["type"] == "enabled"
        assert dict_fields["tools"] == [{"type": "bash_20250124", "name": "bash"}]

    def test_a_prompt_cannot_answer_a_caller_run_tool(self) -> None:
        client = _client(HAIKU)
        params = AICompletionsPromptParamsBase(builtin_tools=["shell"])
        with pytest.raises(AiProviderCapabilityUnsupportedError, match="shell"):
            client.send_prompt("List the files.", other_params=params)
        client.client.converse.assert_not_called()

    def test_anthropics_server_tools_are_not_offered(self) -> None:
        client = _client(HAIKU)
        with pytest.raises(AiProviderCapabilityUnsupportedError, match="web_search"):
            client.send_conversation("s", _messages(), builtin_tools=["web_search"])
        client.client.converse.assert_not_called()


class TestPolicy:
    @pytest.mark.parametrize(
        ("model", "deny", "kind", "left"),
        [
            (NOVA, "web_search", "web_search", {"code_execution"}),
            (NOVA, "bedrock:code_*", "code_execution", {"web_search"}),
            (HAIKU, "shell", "shell", {"text_editor", "memory"}),
            (HAIKU, "bedrock", "memory", set()),
        ],
    )
    def test_a_denied_kind_is_not_listed_and_not_sent(
        self, model: str, deny: str, kind: str, left: set[str]
    ) -> None:
        client = _client(model, deny=[deny])
        assert set(client.capabilities.builtin_tool_specs) == left
        assert AIBuiltinToolKind(kind) not in client.capabilities.builtin_tools
        with pytest.raises(AiBuiltinToolDeniedError) as caught:
            client.send_conversation("s", _messages(), builtin_tools=[kind])
        assert (caught.value.engine, caught.value.kind) == ("bedrock", kind)
        client.client.converse.assert_not_called()

    def test_an_allow_list_leaves_out_the_rest(self) -> None:
        client = _client(NOVA, allow=["bedrock:web_search"])
        assert set(client.capabilities.builtin_tool_specs) == {"web_search"}
        with pytest.raises(AiBuiltinToolDeniedError):
            client.send_conversation("s", _messages(), builtin_tools=["code_execution"])

    @pytest.mark.parametrize(
        ("model", "deny", "tool"),
        [
            (NOVA, "web_search", AIBuiltinTool.native_tool("nova_grounding")),
            (NOVA, "web_search", AIBuiltinTool.native_tool("Nova_Grounding")),
            (
                NOVA,
                "code_execution",
                AIBuiltinTool.native_tool("nova_code_interpreter"),
            ),
            (HAIKU, "shell", AIBuiltinTool.native_tool("bash_20250124", name="bash")),
        ],
    )
    def test_a_denied_kind_cannot_be_offered_by_its_provider_name(
        self, model: str, deny: str, tool: AIBuiltinTool
    ) -> None:
        client = _client(model, deny=[deny])
        with pytest.raises(AiBuiltinToolDeniedError):
            client.send_conversation("s", _messages(), builtin_tools=[tool])
        client.client.converse.assert_not_called()
