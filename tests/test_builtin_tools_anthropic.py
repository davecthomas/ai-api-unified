# test_builtin_tools_anthropic.py
"""
Mocked tests for Claude's built-in tools on Anthropic's API: each kind's
request definition, what a turn reports, caller-run calls, the models.json
policy, and a paused turn resumed as one answer. Response blocks have the
structure the live API returned on 2026-12-13.
"""

import asyncio
import json
import os
from collections.abc import Iterator
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest

from ai_api_unified import (
    AIBuiltinTool,
    AiBuiltinToolDeniedError,
    AIBuiltinToolKind,
    AIBuiltinToolPolicy,
    AIBuiltinToolRunsOn,
    AiProviderRefusalError,
    AISource,
)
from ai_api_unified.ai_base import (
    AICompletionsPromptParamsBase,
    AIFinishReason,
    AIStructuredPrompt,
    AITool,
    AITurnResult,
)
from ai_api_unified.ai_provider_exceptions import AiProviderRequestError
from ai_api_unified.builtin_tools import normalize_builtin_tools

pytest.importorskip("anthropic")

from ai_api_unified.completions.ai_anthropic_completions import (  # noqa: E402
    AiAnthropicCompletions,
)
from ai_api_unified.completions.ai_anthropic_tools import (  # noqa: E402
    BETA_ADVISOR,
    BETA_MCP,
    AIToolAdapterAnthropic,
)

MESSAGES: list[dict[str, Any]] = [{"role": "user", "content": "Hi."}]
DICT_MCP: dict[str, Any] = {
    "server_label": "docs",
    "server_url": "https://mcp.example.com/mcp",
}


def _client() -> AiAnthropicCompletions:
    with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
        client = AiAnthropicCompletions(model="claude-opus-4-8")
    client.client = Mock()
    client.set_builtin_tool_policy(AIBuiltinToolPolicy())
    return client


def _block(**fields: Any) -> Mock:
    block = Mock(spec=["type", "model_dump", *fields])
    for name, value in fields.items():
        setattr(block, name, value)
    block.model_dump = Mock(return_value=dict(fields))
    return block


def _response(
    blocks: list[dict[str, Any]],
    stop_reason: str = "end_turn",
    container: str | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        content=[_block(**fields) for fields in blocks],
        stop_reason=stop_reason,
        usage=SimpleNamespace(
            input_tokens=100,
            output_tokens=20,
            cache_read_input_tokens=None,
            cache_creation_input_tokens=None,
            cache_creation=None,
        ),
        container=SimpleNamespace(id=container) if container else None,
    )


def _text(text: str = "Done.") -> dict[str, Any]:
    return {"type": "text", "text": text, "citations": None}


def _use(str_id: str, str_name: str, **dict_input: Any) -> dict[str, Any]:
    return {
        "type": "server_tool_use",
        "id": str_id,
        "name": str_name,
        "input": dict_input,
    }


def _search_result(str_id: str) -> dict[str, Any]:
    return {
        "type": "web_search_tool_result",
        "tool_use_id": str_id,
        "content": [{"type": "web_search_result", "url": "https://a.example"}],
    }


def _bash_result(str_id: str, **fields: Any) -> dict[str, Any]:
    return {
        "type": "bash_code_execution_tool_result",
        "tool_use_id": str_id,
        "content": {
            "type": "bash_code_execution_result",
            "stdout": "",
            "stderr": "",
            "return_code": 0,
            "content": [],
            **fields,
        },
    }


def _turn(
    blocks: list[dict[str, Any]], builtin_tools: list[Any], **kwargs: Any
) -> AITurnResult:
    client = _client()
    client.client.messages.create.return_value = _response(blocks, **kwargs)
    return client.send_conversation("s", MESSAGES, builtin_tools=builtin_tools)


def _request(builtin_tools: list[Any], **kwargs: Any) -> dict[str, Any]:
    client = _client()
    client.client.messages.create.return_value = _response([_text()])
    client.send_conversation("s", MESSAGES, builtin_tools=builtin_tools, **kwargs)
    return client.client.messages.create.call_args.kwargs


# ── Request ─────────────────────────────────────────────────────────────────


class TestRequest:
    @pytest.mark.parametrize(
        ("tool", "expected"),
        [
            (
                {"kind": "web_search", "max_uses": 2, "blocked_domains": ["a.com"]},
                {
                    "type": "web_search_20250305",
                    "name": "web_search",
                    "max_uses": 2,
                    "blocked_domains": ["a.com"],
                },
            ),
            (
                {"kind": "web_fetch", "options": {"max_content_tokens": 2000}},
                {
                    "type": "web_fetch_20250910",
                    "name": "web_fetch",
                    "max_content_tokens": 2000,
                },
            ),
            (
                {"kind": "code_execution"},
                {"type": "code_execution_20260120", "name": "code_execution"},
            ),
            (
                {"kind": "tool_search"},
                {
                    "type": "tool_search_tool_bm25_20251119",
                    "name": "tool_search_tool_bm25",
                },
            ),
            (
                {"kind": "tool_search", "options": {"variant": "regex"}},
                {
                    "type": "tool_search_tool_regex_20251119",
                    "name": "tool_search_tool_regex",
                },
            ),
            (
                {
                    "kind": "advisor",
                    "max_uses": 1,
                    "options": {"model": "claude-opus-5-5", "max_tokens": 2048},
                },
                {
                    "type": "advisor_20260301",
                    "name": "advisor",
                    "max_uses": 1,
                    "model": "claude-opus-5-5",
                    "max_tokens": 2048,
                },
            ),
            (
                {"kind": "mcp", "options": DICT_MCP},
                {"type": "mcp_toolset", "mcp_server_name": "docs"},
            ),
            ({"kind": "shell"}, {"type": "bash_20250124", "name": "bash"}),
            (
                {"kind": "text_editor", "options": {"max_characters": 5000}},
                {
                    "type": "text_editor_20250728",
                    "name": "str_replace_based_edit_tool",
                    "max_characters": 5000,
                },
            ),
            ({"kind": "memory"}, {"type": "memory_20250818", "name": "memory"}),
            (
                {"kind": "web_search", "options": {"type": "web_search_20260318"}},
                {"type": "web_search_20260318", "name": "web_search"},
            ),
        ],
    )
    def test_each_kind_maps_to_its_messages_tool(
        self, tool: dict[str, Any], expected: dict[str, Any]
    ) -> None:
        assert _request([tool])["tools"] == [expected]

    def test_the_type_option_cannot_pick_another_tool(self) -> None:
        tool = {"kind": "web_search", "options": {"type": "code_execution_20260120"}}
        with pytest.raises(ValueError, match="code_execution_20260120"):
            _request([tool])

    def test_an_unknown_tool_search_variant_is_refused(self) -> None:
        with pytest.raises(ValueError, match="variant"):
            _request([{"kind": "tool_search", "options": {"variant": "fuzzy"}}])

    def test_the_advisor_needs_a_model(self) -> None:
        with pytest.raises(RuntimeError, match="needs model"):
            _request(["advisor"])

    def test_mcp_servers_join_the_callers_extra_body(self) -> None:
        tool = {
            "kind": "mcp",
            "options": {
                **DICT_MCP,
                "authorization": "token-for-test",
                "allowed_tools": ["search"],
            },
        }
        kwargs = _request([tool], provider_options={"extra_body": {"x_field": 1}})
        assert kwargs["extra_body"] == {
            "x_field": 1,
            "mcp_servers": [
                {
                    "type": "url",
                    "url": "https://mcp.example.com/mcp",
                    "name": "docs",
                    "authorization_token": "token-for-test",
                }
            ],
        }
        assert kwargs["tools"][0] == {
            "type": "mcp_toolset",
            "mcp_server_name": "docs",
            "default_config": {"enabled": False},
            "configs": {"search": {"enabled": True}},
        }
        assert kwargs["extra_headers"] == {"anthropic-beta": BETA_MCP}

    def test_two_mcp_servers_share_one_request(self) -> None:
        list_tools = [
            {"kind": "mcp", "options": DICT_MCP},
            {"kind": "mcp", "options": {**DICT_MCP, "server_label": "wiki"}},
        ]
        kwargs = _request(list_tools)
        assert [s["name"] for s in kwargs["extra_body"]["mcp_servers"]] == [
            "docs",
            "wiki",
        ]
        assert kwargs["extra_headers"] == {"anthropic-beta": BETA_MCP}

    @pytest.mark.parametrize("str_header", ["anthropic-beta", "Anthropic-Beta"])
    def test_betas_join_the_callers_own(self, str_header: str) -> None:
        kwargs = _request(
            [{"kind": "advisor", "options": {"model": "claude-opus-5-5"}}],
            provider_options={
                "extra_headers": {str_header: f"mine-1, {BETA_ADVISOR}", "x-trace": "t"}
            },
        )
        assert kwargs["extra_headers"] == {
            "x-trace": "t",
            "anthropic-beta": f"mine-1,{BETA_ADVISOR}",
        }

    def test_no_beta_header_is_sent_for_tools_that_need_none(self) -> None:
        assert "extra_headers" not in _request(["web_search", "code_execution"])

    def test_a_native_tool_goes_as_given_with_its_betas(self) -> None:
        native = AIBuiltinTool.native_tool(
            "computer_20251124",
            name="computer",
            display_width_px=1024,
            betas=["computer-use-2025-11-24"],
        )
        kwargs = _request([native])
        assert kwargs["tools"] == [
            {"type": "computer_20251124", "name": "computer", "display_width_px": 1024}
        ]
        assert kwargs["extra_headers"] == {"anthropic-beta": "computer-use-2025-11-24"}

    def test_a_callers_tool_can_wait_for_tool_search(self) -> None:
        def _own(name: str, **kwargs: Any) -> AITool:
            return AITool(
                name=name, description="d", input_schema={"type": "object"}, **kwargs
            )

        list_tools = _request(
            ["tool_search"], tools=[_own("rare", defer_loading=True), _own("common")]
        )["tools"]
        assert list_tools[0]["defer_loading"] is True
        assert "defer_loading" not in list_tools[1]


@pytest.mark.parametrize(
    ("str_type", "str_kind"),
    [
        ("web_search_20260318", "web_search"),
        ("web_fetch_20250910", "web_fetch"),
        ("code_execution_20250825", "code_execution"),
        ("bash_20250124", "shell"),
        ("text_editor_20250124", "text_editor"),
        ("tool_search_tool_regex_20251119", "tool_search"),
        ("mcp_toolset", "mcp"),
        ("computer_20251124", None),
    ],
)
def test_a_messages_type_names_the_kind_it_is_a_version_of(
    str_type: str, str_kind: str | None
) -> None:
    assert AIToolAdapterAnthropic.builtin_kind_of_type(str_type) == str_kind


def test_the_catalog_says_who_runs_each_tool() -> None:
    dict_specs = _client().capabilities.builtin_tool_specs
    assert {
        kind
        for kind, spec in dict_specs.items()
        if spec.runs_on == AIBuiltinToolRunsOn.CALLER
    } == {"shell", "text_editor", "memory"}
    assert {kind for kind, spec in dict_specs.items() if spec.beta} == {
        "advisor",
        "mcp",
    }
    # Every version the request builder sends is a version of its own kind.
    for str_kind, (str_type, _) in AIToolAdapterAnthropic.DICT_TOOL_TYPES.items():
        assert dict_specs[str_kind].provider_type == str_type
        assert AIToolAdapterAnthropic.builtin_kind_of_type(str_type) == str_kind


# ── Report ──────────────────────────────────────────────────────────────────


class TestReport:
    def test_code_execution_reports_output_and_files(self) -> None:
        turn = _turn(
            [
                _use("s1", "bash_code_execution", command="python3 a.py"),
                _bash_result(
                    "s1",
                    stdout="5117\n",
                    stderr="note",
                    content=[
                        {"type": "bash_code_execution_output", "file_id": "file_1"}
                    ],
                ),
                _use("s2", "text_editor_code_execution", command="view", path="/a"),
                {
                    "type": "text_editor_code_execution_tool_result",
                    "tool_use_id": "s2",
                    "content": {
                        "type": "text_editor_code_execution_view_result",
                        "content": "line 1",
                    },
                },
                _text("5117"),
            ],
            ["code_execution"],
        )
        assert turn.builtin_tool_uses == {"code_execution": 2}
        run, view = turn.builtin_tool_calls
        assert run.ok and run.input == {"command": "python3 a.py"}
        assert run.output == "5117\n\nnote"
        assert [file.file_id for file in run.files] == ["file_1"]
        assert view.output == "line 1"
        # Billed by container time, so the call has a part with no price.
        assert turn.cost is not None and turn.cost.unpriced_calls == 1

    @pytest.mark.parametrize(
        "content",
        [
            {"return_code": 1, "stderr": "Traceback"},
            {
                "type": "bash_code_execution_tool_result_error",
                "error_code": "unavailable",
            },
        ],
    )
    def test_a_failed_run_is_listed_and_not_a_use(
        self, content: dict[str, Any]
    ) -> None:
        dict_result = _bash_result("s1", **content)
        if "error_code" in content:
            dict_result["content"] = content
        turn = _turn(
            [_use("s1", "bash_code_execution"), dict_result, _text()],
            ["code_execution"],
        )
        assert turn.builtin_tool_uses == {}
        assert [call.ok for call in turn.builtin_tool_calls] == [False]
        assert turn.builtin_tool_calls[0].output in ("Traceback", "unavailable")

    def test_code_a_web_search_version_runs_is_not_a_code_execution_use(self) -> None:
        list_blocks = [
            _use("c1", "code_execution", code="await web_search(...)"),
            _use("s1", "web_search", query="q"),
            _search_result("s1"),
            {
                "type": "code_execution_tool_result",
                "tool_use_id": "c1",
                "content": {
                    "type": "code_execution_result",
                    "stdout": "",
                    "stderr": "",
                    "return_code": 0,
                    "content": [],
                },
            },
            _text(),
        ]
        dict_search = {"kind": "web_search", "options": {"type": "web_search_20260318"}}
        turn = _turn(list_blocks, [dict_search])
        assert turn.builtin_tool_uses == {"web_search": 1}
        assert [call.kind for call in turn.builtin_tool_calls] == [
            "code_execution",
            "web_search",
        ]
        assert turn.cost is not None and turn.cost.unpriced_calls == 0
        # Asked for, it counts.
        turn = _turn(list_blocks, [dict_search, "code_execution"])
        assert turn.builtin_tool_uses == {"web_search": 1, "code_execution": 1}

    def test_tool_search_names_the_tools_it_loaded(self) -> None:
        turn = _turn(
            [
                _use("s1", "tool_search_tool_bm25", query="weather"),
                {
                    "type": "tool_search_tool_result",
                    "tool_use_id": "s1",
                    "content": {
                        "type": "tool_search_tool_search_result",
                        "tool_references": [
                            {"type": "tool_reference", "tool_name": "get_weather"}
                        ],
                    },
                },
                {"type": "tool_use", "id": "t1", "name": "get_weather", "input": {}},
            ],
            ["tool_search"],
            stop_reason="tool_use",
        )
        assert turn.builtin_tool_uses == {"tool_search": 1}
        assert turn.builtin_tool_calls[0].output == "get_weather"
        assert turn.tool_calls[0].builtin_tool is None

    @pytest.mark.parametrize(
        ("content", "bool_ok", "output"),
        [
            ({"type": "advisor_result", "text": "Yes."}, True, "Yes."),
            (
                {"type": "advisor_redacted_result", "encrypted_content": "x"},
                True,
                None,
            ),
            (
                {
                    "type": "advisor_tool_result_error",
                    "error_code": "max_uses_exceeded",
                },
                False,
                "max_uses_exceeded",
            ),
        ],
    )
    def test_the_advisor_reports_what_it_may(
        self, content: dict[str, Any], bool_ok: bool, output: str | None
    ) -> None:
        turn = _turn(
            [
                _use("s1", "advisor"),
                {
                    "type": "advisor_tool_result",
                    "tool_use_id": "s1",
                    "content": content,
                },
                _text(),
            ],
            [{"kind": "advisor", "options": {"model": "claude-opus-5-5"}}],
        )
        call = turn.builtin_tool_calls[0]
        assert (call.kind, call.ok, call.output) == ("advisor", bool_ok, output)
        assert turn.builtin_tool_uses == ({"advisor": 1} if bool_ok else {})

    @pytest.mark.parametrize("bool_error", [False, True])
    def test_an_mcp_call_names_its_server_and_tool(self, bool_error: bool) -> None:
        turn = _turn(
            [
                {
                    "type": "mcp_tool_use",
                    "id": "m1",
                    "name": "search",
                    "server_name": "docs",
                    "input": {"q": "x"},
                },
                {
                    "type": "mcp_tool_result",
                    "tool_use_id": "m1",
                    "is_error": bool_error,
                    "content": [{"type": "text", "text": "found"}],
                },
                _text(),
            ],
            [{"kind": "mcp", "options": DICT_MCP}],
        )
        call = turn.builtin_tool_calls[0]
        assert call.input == {
            "server_label": "docs",
            "name": "search",
            "arguments": {"q": "x"},
        }
        assert call.output == "found"
        assert call.ok is not bool_error
        assert turn.builtin_tool_uses == ({} if bool_error else {"mcp": 1})

    def test_a_fetched_page_is_a_source_after_the_cited_ones(self) -> None:
        turn = _turn(
            [
                _use("s1", "web_fetch", url="https://b.example"),
                {
                    "type": "web_fetch_tool_result",
                    "tool_use_id": "s1",
                    "content": {
                        "type": "web_fetch_result",
                        "url": "https://b.example",
                        "content": {"type": "document", "title": "B"},
                    },
                },
                {
                    "type": "text",
                    "text": "A.",
                    "citations": [{"url": "https://a.example", "title": "A"}],
                },
            ],
            ["web_fetch"],
        )
        assert turn.sources == [
            AISource(url="https://a.example", title="A"),
            AISource(url="https://b.example", title="B"),
        ]


class TestCallerRunTools:
    @pytest.mark.parametrize(
        ("str_kind", "str_name"),
        [
            ("shell", "bash"),
            ("text_editor", "str_replace_based_edit_tool"),
            ("memory", "memory"),
        ],
    )
    def test_a_call_is_marked_and_answered_like_any_tool_call(
        self, str_kind: str, str_name: str
    ) -> None:
        list_blocks = [
            {
                "type": "tool_use",
                "id": "t1",
                "name": str_name,
                "input": {"command": "x"},
            }
        ]
        turn = _turn(list_blocks, [str_kind], stop_reason="tool_use")
        assert turn.finish_reason == AIFinishReason.TOOL_USE
        call = turn.tool_calls[0]
        assert (call.name, call.builtin_tool) == (str_name, str_kind)
        assert turn.builtin_tool_uses == {} and turn.builtin_tool_calls == []
        message = _client().build_tool_result_message(
            tool_call_id=call.id, result={"stdout": "ok"}
        )
        assert message["content"][0]["type"] == "tool_result"
        assert message["content"][0]["tool_use_id"] == "t1"

    def test_the_callers_own_tool_of_the_same_name_is_not_marked(self) -> None:
        client = _client()
        client.client.messages.create.return_value = _response(
            [{"type": "tool_use", "id": "t1", "name": "bash", "input": {}}],
            stop_reason="tool_use",
        )
        own = AITool(name="bash", description="Mine.", input_schema={"type": "object"})
        turn = client.send_conversation(
            "s", MESSAGES, tools=[own], builtin_tools=["web_search"]
        )
        assert turn.tool_calls[0].builtin_tool is None


# ── Policy ──────────────────────────────────────────────────────────────────


class TestPolicy:
    def test_a_policy_set_after_construction_applies(self) -> None:
        client = _client()
        assert AIBuiltinToolKind.WEB_SEARCH in client.capabilities.builtin_tools
        client.set_builtin_tool_policy(AIBuiltinToolPolicy(deny=["web_search"]))
        assert AIBuiltinToolKind.WEB_SEARCH not in client.capabilities.builtin_tools
        assert "web_search" not in client.capabilities.builtin_tool_specs
        assert "web_fetch" in client.capabilities.builtin_tool_specs
        with pytest.raises(AiBuiltinToolDeniedError) as caught:
            client.send_conversation("s", MESSAGES, builtin_tools=["web_search"])
        assert (caught.value.engine, caught.value.kind) == ("claude", "web_search")
        client.client.messages.create.assert_not_called()

    def test_an_allow_list_leaves_only_what_it_names(self) -> None:
        client = _client()
        client.set_builtin_tool_policy(
            AIBuiltinToolPolicy(allow=["claude:web_*", "bedrock:*"])
        )
        assert set(client.capabilities.builtin_tool_specs) == {
            "web_search",
            "web_fetch",
        }

    def test_another_host_has_no_builtin_tools_whatever_the_policy(self) -> None:
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
            with patch.object(
                AiAnthropicCompletions, "_targets_anthropic_api", return_value=False
            ):
                client = AiAnthropicCompletions(model="claude-opus-4-8")
        client.set_builtin_tool_policy(AIBuiltinToolPolicy())
        assert client.capabilities.builtin_tool_specs == {}
        assert not client.capabilities.supports_native_builtin_tools
        assert not client.capabilities.supports_prompt_cache_hint


# ── A paused turn, resumed ──────────────────────────────────────────────────

LIST_FIRST: list[dict[str, Any]] = [
    _use("s1", "web_search", query="a"),
    _search_result("s1"),
    _use("s2", "web_search", query="b"),
]
LIST_SECOND: list[dict[str, Any]] = [_search_result("s2"), _text("Answer.")]


def _events(
    blocks: list[dict[str, Any]],
    stop_reason: str = "end_turn",
    container: str | None = None,
) -> list[SimpleNamespace]:
    """A response as stream events; input grows as tool results are read."""
    ns = SimpleNamespace
    list_events: list[SimpleNamespace] = [
        ns(type="message_start", message=ns(usage=ns(input_tokens=10, output_tokens=1)))
    ]
    for index, fields in enumerate(blocks):
        bool_text = fields["type"] == "text"
        start = {**fields, "text": ""} if bool_text else fields
        list_events.append(
            ns(type="content_block_start", index=index, content_block=_block(**start))
        )
        if bool_text:
            list_events.append(
                ns(
                    type="content_block_delta",
                    index=index,
                    delta=ns(type="text_delta", text=fields["text"]),
                )
            )
        list_events.append(ns(type="content_block_stop", index=index))
    list_events.append(
        ns(
            type="message_delta",
            delta=ns(
                stop_reason=stop_reason,
                container=ns(id=container) if container else None,
            ),
            usage=ns(input_tokens=100, output_tokens=20),
        )
    )
    list_events.append(ns(type="message_stop"))
    return list_events


def _run(client: AiAnthropicCompletions, str_path: str, parts: list[Any]) -> Any:
    """Sends one turn on a path; each part is (blocks, kwargs) or an error."""
    list_tools = ["web_search", "code_execution"]
    if str_path == "streaming":
        client.client.messages.create.side_effect = [
            part if isinstance(part, Exception) else iter(_events(part[0], **part[1]))
            for part in parts
        ]
        list_events = list(
            client.send_conversation_streaming("s", MESSAGES, builtin_tools=list_tools)
        )
        return list_events[-1].turn
    list_responses = [
        part if isinstance(part, Exception) else _response(part[0], **part[1])
        for part in parts
    ]
    if str_path == "async":
        client._acreate_message = AsyncMock(side_effect=list_responses)
        return asyncio.run(
            client.asend_conversation("s", MESSAGES, builtin_tools=list_tools)
        )
    client.client.messages.create.side_effect = list_responses
    return client.send_conversation("s", MESSAGES, builtin_tools=list_tools)


def _resumed_request(client: AiAnthropicCompletions, str_path: str) -> dict[str, Any]:
    """The last request sent."""
    if str_path == "async":
        return client._acreate_message.call_args.args[1]
    return client.client.messages.create.call_args.kwargs


TUPLE_PATHS: tuple[str, ...] = ("blocking", "async", "streaming")


@pytest.mark.parametrize("str_path", TUPLE_PATHS)
class TestResumedTurn:
    def test_the_calls_are_one_served_answer(self, str_path: str) -> None:
        client = _client()
        turn = _run(
            client,
            str_path,
            [(LIST_FIRST, {"stop_reason": "pause_turn"}), (LIST_SECOND, {})],
        )
        assert turn.text == "Answer."
        assert turn.finish_reason == AIFinishReason.COMPLETE
        assert turn.builtin_tool_uses == {"web_search": 2}
        assert (turn.usage.input_tokens, turn.usage.output_tokens) == (200, 40)
        report = client.last_request_cost
        assert report is not None and len(report.calls) == 2
        assert all(item.served for item in report.calls)
        assert report.calls[0].turn_id is not None
        assert report.calls[0].turn_id == report.calls[1].turn_id
        assert report.wasted_usd == Decimal("0")
        assert report.builtin_tool_uses == {"web_search": 2}
        assert report.builtin_tool_usd == Decimal("0.02")
        assert report.total_usd == sum(item.usd_cost for item in report.calls)
        assert turn.cost is not None and turn.cost.total_usd == report.total_usd

    def test_a_call_split_by_the_pause_is_listed_once(self, str_path: str) -> None:
        turn = _run(
            _client(),
            str_path,
            [(LIST_FIRST, {"stop_reason": "pause_turn"}), (LIST_SECOND, {})],
        )
        assert [(call.id, call.ok, call.input) for call in turn.builtin_tool_calls] == [
            ("s1", True, {"query": "a"}),
            ("s2", True, {"query": "b"}),
        ]

    def test_the_resume_keeps_the_sandbox(self, str_path: str) -> None:
        client = _client()
        list_code = [_use("c1", "bash_code_execution"), _bash_result("c1")]
        _run(
            client,
            str_path,
            [
                (list_code, {"stop_reason": "pause_turn", "container": "container_1"}),
                ([_text()], {}),
            ],
        )
        dict_request = _resumed_request(client, str_path)
        assert dict_request["container"] == "container_1"
        assert dict_request["messages"][-1]["role"] == "assistant"
        # A turn that ran no code names no sandbox.
        client = _client()
        _run(
            client,
            str_path,
            [(LIST_FIRST, {"stop_reason": "pause_turn"}), (LIST_SECOND, {})],
        )
        assert "container" not in _resumed_request(client, str_path)

    def test_an_error_on_the_resume_keeps_the_first_calls_cost(
        self, str_path: str
    ) -> None:
        client = _client()
        with pytest.raises(Exception, match="boom"):
            _run(
                client,
                str_path,
                [
                    (LIST_FIRST, {"stop_reason": "pause_turn"}),
                    AiProviderRequestError("boom", provider_engine="claude"),
                ],
            )
        report = client.last_request_cost
        assert report is not None and report.status == "error"
        assert [item.outcome for item in report.calls] == ["ok", "error"]
        assert report.calls[0].usd_cost is not None
        assert report.total_usd == report.calls[0].usd_cost
        assert report.builtin_tool_uses == {"web_search": 1}

    def test_a_turn_never_paused_is_one_call(self, str_path: str) -> None:
        client = _client()
        _run(client, str_path, [([_text()], {})])
        report = client.last_request_cost
        assert report is not None and len(report.calls) == 1
        assert report.calls[0].served


class TestStreaming:
    def test_a_stream_dropped_during_the_resume_closes_and_is_recorded(self) -> None:
        client = _client()
        list_closed: list[int] = []

        class _Stream:
            def __init__(self, int_index: int, list_events: list[Any]) -> None:
                self.int_index = int_index
                self.iterator = iter(list_events)

            def __iter__(self) -> Iterator[Any]:
                return self.iterator

            def close(self) -> None:
                list_closed.append(self.int_index)

        client.client.messages.create.side_effect = [
            _Stream(0, _events(LIST_FIRST, stop_reason="pause_turn")),
            _Stream(1, _events(LIST_SECOND)),
        ]
        stream = client.send_conversation_streaming(
            "s", MESSAGES, builtin_tools=["web_search"]
        )
        assert next(stream).text == "Answer."
        stream.close()
        assert list_closed == [0, 1]
        # The call the caller dropped mid-stream is not in the report:
        # _stream_with_request_cost_scope (ai_base.py) ends the scope before
        # it closes the provider's stream, on every engine.
        report = client.last_request_cost
        assert report is not None and report.status == "error"
        assert report.calls[0].outcome == "ok"
        assert report.calls[0].builtin_tool_uses == {"web_search": 1}
        # The next call starts a turn of its own.
        client.client.messages.create.side_effect = None
        client.client.messages.create.return_value = _response([_text()])
        str_old_turn = report.calls[0].turn_id
        client.send_conversation("s", MESSAGES)
        assert client.last_request_cost is not None
        assert client.last_request_cost.calls[0].turn_id != str_old_turn

    def test_usage_is_the_final_count_not_the_opening_one(self) -> None:
        # message_start says 10; the search results raise it to 100.
        turn = _run(
            _client(),
            "streaming",
            [([_use("s1", "web_search"), _search_result("s1"), _text()], {})],
        )
        assert turn.usage.input_tokens == 100
        assert turn.usage.output_tokens == 20

    def test_a_provider_run_tool_cut_off_mid_input_is_not_an_error(self) -> None:
        ns = SimpleNamespace
        list_events = _events([_use("s1", "web_search")], stop_reason="max_tokens")
        list_events.insert(
            2,
            ns(
                type="content_block_delta",
                index=0,
                delta=ns(type="input_json_delta", partial_json='{"query": "lat'),
            ),
        )
        client = _client()
        client.client.messages.create.return_value = iter(list_events)
        turn = list(
            client.send_conversation_streaming(
                "s", MESSAGES, builtin_tools=["web_search"]
            )
        )[-1].turn
        assert turn is not None and turn.finish_reason == AIFinishReason.LENGTH
        assert turn.tool_calls == []


# ── A later turn's history ──────────────────────────────────────────────────

LIST_MCP_BLOCKS: list[dict[str, Any]] = [
    {
        "type": "mcp_tool_use",
        "id": "m1",
        "name": "search",
        "server_name": "docs",
        "input": {},
    },
    {
        "type": "mcp_tool_result",
        "tool_use_id": "m1",
        "is_error": False,
        "content": [{"type": "text", "text": "found"}],
    },
]
LIST_ADVISOR_BLOCKS: list[dict[str, Any]] = [
    _use("a1", "advisor"),
    {
        "type": "advisor_tool_result",
        "tool_use_id": "a1",
        "content": {"type": "advisor_result", "text": "Yes."},
    },
]


class TestHistory:
    @pytest.mark.parametrize("blocks", [LIST_MCP_BLOCKS, LIST_ADVISOR_BLOCKS])
    @pytest.mark.parametrize("bool_stream", [False, True])
    def test_a_turn_replays_only_the_fields_the_api_sent(
        self, blocks: list[dict[str, Any]], bool_stream: bool
    ) -> None:
        # The SDK parses these as text blocks and adds empty text fields,
        # which the API answers with a 400 when they are sent back.
        from anthropic.types import TextBlock

        list_parsed = [TextBlock.construct(**fields) for fields in blocks]
        assert "citations" in list_parsed[-1].model_dump()
        client = _client()
        if bool_stream:
            list_events = _events(blocks)
            for event, block in zip(
                [e for e in list_events if e.type == "content_block_start"],
                list_parsed,
                strict=True,
            ):
                event.content_block = block
            client.client.messages.create.return_value = iter(list_events)
            turn = list(client.send_conversation_streaming("s", MESSAGES))[-1].turn
        else:
            response = _response([])
            response.content = list_parsed
            client.client.messages.create.return_value = response
            turn = client.send_conversation("s", MESSAGES)
        assert turn is not None and turn.raw_content == blocks

    @pytest.mark.parametrize(
        ("blocks", "str_beta"),
        [
            (LIST_MCP_BLOCKS, BETA_MCP),
            (LIST_ADVISOR_BLOCKS, BETA_ADVISOR),
            (LIST_ADVISOR_BLOCKS[:1], BETA_ADVISOR),
            (LIST_FIRST, None),
        ],
    )
    def test_the_history_brings_its_beta_flag_without_the_tool(
        self, blocks: list[dict[str, Any]], str_beta: str | None
    ) -> None:
        client = _client()
        client.client.messages.create.return_value = _response([_text()])
        list_messages = [
            *MESSAGES,
            {"role": "assistant", "content": blocks},
            {"role": "user", "content": "Thanks."},
        ]
        client.send_conversation("s", list_messages)
        kwargs = client.client.messages.create.call_args.kwargs
        assert "tools" not in kwargs
        if str_beta is None:
            assert "extra_headers" not in kwargs
        else:
            assert kwargs["extra_headers"] == {"anthropic-beta": str_beta}


# ── Refusals ────────────────────────────────────────────────────────────────


class _Answer(AIStructuredPrompt):
    answer: str = ""

    @staticmethod
    def get_prompt(**kwargs: Any) -> str:
        return "x"


@pytest.mark.parametrize("str_path", ["prompt", "structured", "async", "builtin"])
def test_a_refusal_is_typed_and_still_a_runtime_error(str_path: str) -> None:
    client = _client()
    refused = _response([], stop_reason="refusal")
    client.client.messages.create.return_value = refused
    client._acreate_message = AsyncMock(return_value=refused)
    with pytest.raises(AiProviderRefusalError) as caught:
        if str_path == "prompt":
            client.send_prompt("x")
        elif str_path == "structured":
            client.strict_schema_prompt("x", _Answer)
        elif str_path == "async":
            asyncio.run(client.asend_prompt("x"))
        else:
            from ai_api_unified.ai_base import AICompletionsPromptParamsBase

            client.send_prompt(
                "x",
                other_params=AICompletionsPromptParamsBase(
                    builtin_tools=["web_search"]
                ),
            )
    assert isinstance(caught.value, RuntimeError)


def test_an_unchecked_tool_list_maps_the_same_way() -> None:
    request = AIToolAdapterAnthropic.builtin_request(
        normalize_builtin_tools(["web_search", "shell"]), "claude-opus-4-8"
    )
    assert [tool["name"] for tool in request.tools] == ["web_search", "bash"]
    assert request.betas == [] and request.request_fields == {}


# ── Output redaction ────────────────────────────────────────────────────────

_NAME: str = "Olivia Carter"


class _OutputPii:
    """Redacts _NAME from output only, as PII redaction set to output_only."""

    bool_enabled: bool = True
    str_direction: str = "output_only"

    def process_input(self, str_text: str) -> str:
        return str_text

    def process_output(self, str_text: str) -> str:
        return str_text.replace(_NAME, "<PERSON>")


def _blocks_naming_a_person() -> list[dict[str, Any]]:
    """A Claude turn whose code run, fetched page, and citation hold _NAME."""
    return [
        _use("s1", "bash_code_execution", command=f"echo {_NAME}"),
        _bash_result("s1", stdout=f"{_NAME}\n"),
        _use("s2", "web_fetch", url="https://b.example/people"),
        {
            "type": "web_fetch_tool_result",
            "tool_use_id": "s2",
            "content": {
                "type": "web_fetch_result",
                "url": "https://b.example/people",
                "content": {"type": "document", "title": f"{_NAME} profile"},
            },
        },
        {
            "type": "text",
            "text": f"{_NAME} is listed.",
            "citations": [{"url": "https://a.example", "title": _NAME}],
        },
    ]


def _builtin_json(sources: list[AISource], calls: list[Any]) -> str:
    return json.dumps(
        {
            "sources": [each.model_dump(mode="json") for each in sources],
            "calls": [each.model_dump(mode="json") for each in calls],
        }
    )


class TestOutputRedaction:
    TOOLS: list[str] = ["code_execution", "web_fetch"]

    def _client(self) -> AiAnthropicCompletions:
        client = _client()
        client.pii_middleware = _OutputPii()
        client.client.messages.create.return_value = _response(
            _blocks_naming_a_person()
        )
        return client

    def test_conversation_turn_redacts_builtin_results(self) -> None:
        turn = self._client().send_conversation("s", MESSAGES, builtin_tools=self.TOOLS)
        assert turn.text == "<PERSON> is listed."
        assert turn.sources and turn.builtin_tool_calls
        assert _NAME not in _builtin_json(turn.sources, turn.builtin_tool_calls)
        assert "<PERSON>" in _builtin_json(turn.sources, turn.builtin_tool_calls)
        assert turn.builtin_tool_uses == {"code_execution": 1, "web_fetch": 1}

    def test_prompt_result_redacts_builtin_results(self) -> None:
        result = self._client().send_prompt_with_result(
            "Hi.", other_params=AICompletionsPromptParamsBase(builtin_tools=self.TOOLS)
        )
        assert result.text == "<PERSON> is listed."
        assert result.sources and result.builtin_tool_calls
        assert _NAME not in _builtin_json(result.sources, result.builtin_tool_calls)
