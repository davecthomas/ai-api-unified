# test_builtin_tools_openai.py
"""
Mocked tests for OpenAI's built-in tools on the Responses API: the request
definition of each kind, what a turn reports, the tools the caller runs and
how their results are sent back, and the models.json policy on this engine.
The response items copy what the live API returned on 2026-12-13.
"""

import copy
import base64
import os
from typing import Any
from unittest.mock import Mock, patch

import pytest

from ai_api_unified import (
    AIBuiltinTool,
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
from ai_api_unified.ai_provider_exceptions import (
    AiBuiltinToolDeniedError,
    AiProviderCapabilityUnsupportedError,
)

pytest.importorskip("openai")

from ai_api_unified.completions.ai_openai_responses_completions import (  # noqa: E402
    AiOpenAIResponsesCompletions,
)
from ai_api_unified.completions.ai_openai_responses_tools import (  # noqa: E402
    AIToolAdapterOpenAIResponses as Adapter,
)

MESSAGES: list[dict[str, Any]] = [{"role": "user", "content": "Go."}]
BYTES_PNG: bytes = b"\x89PNG-bytes"
STR_PNG: str = base64.b64encode(BYTES_PNG).decode()
DICT_MCP: dict[str, Any] = {
    "server_label": "wiki",
    "server_url": "https://wiki.example/mcp",
}


class _Item:
    """One output item, read by attribute and replayed with model_dump."""

    def __init__(self, **fields: Any) -> None:
        self._fields = fields
        self.__dict__.update(fields)

    def model_dump(self, **_: Any) -> dict[str, Any]:
        return {key: value for key, value in self._fields.items() if value is not None}


def _message(text: str = "Done.", annotations: list[dict[str, Any]] | None = None):
    return _Item(
        type="message",
        role="assistant",
        content=[
            _Item(type="output_text", text=text, annotations=list(annotations or []))
        ],
    )


def _client(
    model: str = "gpt-6-luna", policy: AIBuiltinToolPolicy | None = None
) -> AiOpenAIResponsesCompletions:
    with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
        client = AiOpenAIResponsesCompletions(model=model)
    client.client = Mock()
    client._builtin_tool_policy_loaded = policy or AIBuiltinToolPolicy()
    return client


def _turn(
    items: list[Any],
    builtin_tools: list[Any],
    client: AiOpenAIResponsesCompletions | None = None,
    **kwargs: Any,
) -> tuple[AITurnResult, dict[str, Any]]:
    """Runs one turn over the items; returns it with the request sent."""
    client = client or _client()
    client.client.responses.create.return_value = Mock(
        output=items,
        output_text="Done.",
        status="completed",
        usage=Mock(
            input_tokens=20,
            output_tokens=8,
            total_tokens=28,
            input_tokens_details=Mock(cached_tokens=None),
            output_tokens_details=Mock(reasoning_tokens=0),
        ),
    )
    turn = client.send_conversation(
        "s", list(MESSAGES), builtin_tools=builtin_tools, **kwargs
    )
    return turn, client.client.responses.create.call_args.kwargs


def _own_tool(**fields: Any) -> AITool:
    return AITool(
        name="get_weather",
        description="Returns the weather.",
        input_schema={"type": "object", "properties": {"city": {"type": "string"}}},
        **fields,
    )


# ── The request ─────────────────────────────────────────────────────────────


class TestRequest:
    @pytest.mark.parametrize(
        ("tool", "expected"),
        [
            ("web_search", {"type": "web_search"}),
            (
                {
                    "kind": "web_search",
                    "allowed_domains": ["a.com"],
                    "options": {"search_context_size": "low"},
                },
                {
                    "type": "web_search",
                    "filters": {"allowed_domains": ["a.com"]},
                    "search_context_size": "low",
                },
            ),
            (
                {"kind": "file_search", "options": {"vector_store_ids": ["vs_1"]}},
                {"type": "file_search", "vector_store_ids": ["vs_1"]},
            ),
            (
                "code_execution",
                {"type": "code_interpreter", "container": {"type": "auto"}},
            ),
            (
                {"kind": "code_execution", "options": {"container": "cntr_1"}},
                {"type": "code_interpreter", "container": "cntr_1"},
            ),
            (
                {"kind": "image_generation", "options": {"size": "1024x1024"}},
                {"type": "image_generation", "size": "1024x1024"},
            ),
            (
                {"kind": "mcp", "options": DICT_MCP},
                {"type": "mcp", "require_approval": "never", **DICT_MCP},
            ),
            (
                {"kind": "mcp", "options": {**DICT_MCP, "require_approval": "always"}},
                {"type": "mcp", "require_approval": "always", **DICT_MCP},
            ),
            ("tool_search", {"type": "tool_search"}),
            ("shell", {"type": "shell", "environment": {"type": "local"}}),
            (
                {
                    "kind": "shell",
                    "options": {"environment": {"type": "container_auto"}},
                },
                {"type": "shell", "environment": {"type": "container_auto"}},
            ),
            ("apply_patch", {"type": "apply_patch"}),
            (
                AIBuiltinTool.native_tool("computer", display_width=800),
                {"type": "computer", "display_width": 800},
            ),
        ],
    )
    def test_each_tool_maps_to_its_definition(
        self, tool: Any, expected: dict[str, Any]
    ) -> None:
        _, kwargs = _turn([_message()], [tool])
        assert kwargs["tools"] == [expected]
        assert "max_tool_calls" not in kwargs

    def test_the_lowest_limit_is_sent_for_every_tool(self) -> None:
        _, kwargs = _turn(
            [_message()],
            [
                {"kind": "web_search", "max_uses": 5},
                {
                    "kind": "file_search",
                    "max_uses": 2,
                    "options": {"vector_store_ids": ["vs_1"]},
                },
            ],
        )
        assert kwargs["max_tool_calls"] == 2

    def test_code_execution_asks_for_its_outputs(self) -> None:
        _, kwargs = _turn([_message()], ["code_execution"])
        assert kwargs["include"] == ["code_interpreter_call.outputs"]
        _, kwargs = _turn([_message()], ["web_search"])
        assert "include" not in kwargs

    def test_a_callers_include_is_kept(self) -> None:
        _, kwargs = _turn(
            [_message()],
            ["code_execution"],
            provider_options={"include": ["reasoning.encrypted_content"]},
        )
        assert kwargs["include"] == [
            "code_interpreter_call.outputs",
            "reasoning.encrypted_content",
        ]

    def test_a_deferred_tool_is_marked_beside_tool_search(self) -> None:
        _, kwargs = _turn(
            [_message()], ["tool_search"], tools=[_own_tool(defer_loading=True)]
        )
        assert kwargs["tools"][0]["name"] == "get_weather"
        assert kwargs["tools"][0]["defer_loading"] is True
        assert kwargs["tools"][1] == {"type": "tool_search"}

    @pytest.mark.parametrize(
        ("tool", "str_missing"),
        [
            ("file_search", "vector_store_ids"),
            ("mcp", "server_label"),
            ({"kind": "mcp", "options": {"server_label": "a"}}, "server_url"),
        ],
    )
    def test_a_missing_required_option_is_refused_before_the_call(
        self, tool: Any, str_missing: str
    ) -> None:
        client = _client()
        with pytest.raises(AiProviderCapabilityUnsupportedError, match=str_missing):
            client.send_conversation("s", MESSAGES, builtin_tools=[tool])
        client.client.responses.create.assert_not_called()


# ── The catalog and the policy ──────────────────────────────────────────────


class TestCatalog:
    @pytest.mark.parametrize(
        ("str_model", "set_gated"),
        [
            ("gpt-4.1-mini", set()),
            ("gpt-5", set()),
            ("gpt-5.1", {"apply_patch"}),
            ("gpt-5.2", {"apply_patch", "shell", "image_generation"}),
            (
                "gpt-5.4-mini",
                {"apply_patch", "shell", "image_generation", "tool_search"},
            ),
            ("gpt-5.4-nano", {"apply_patch", "shell", "tool_search"}),
            ("gpt-6-luna", {"apply_patch", "shell", "image_generation", "tool_search"}),
        ],
    )
    def test_later_tools_start_at_a_model_version(
        self, str_model: str, set_gated: set[str]
    ) -> None:
        assert set(Adapter.specs(str_model)) == {
            "web_search",
            "file_search",
            "code_execution",
            "mcp",
            *set_gated,
        }

    def test_the_caller_runs_the_shell_and_the_patch(self) -> None:
        dict_specs = Adapter.specs("gpt-6-luna")
        assert {
            str_kind
            for str_kind, spec in dict_specs.items()
            if spec.runs_on == AIBuiltinToolRunsOn.CALLER
        } == {"shell", "apply_patch"}

    def test_a_denied_tool_is_unlisted_and_refused(self) -> None:
        client = _client(policy=AIBuiltinToolPolicy(deny=["openai:code_execution"]))
        assert "code_execution" not in client.capabilities.builtin_tool_specs
        assert "web_search" in client.capabilities.builtin_tool_specs
        with pytest.raises(AiBuiltinToolDeniedError) as error:
            client.send_conversation(
                "s", MESSAGES, builtin_tools=["web_search", "code_execution"]
            )
        assert error.value.engine == "openai-responses"
        assert error.value.kind == "code_execution"
        client.client.responses.create.assert_not_called()

    def test_an_allow_list_also_covers_native_tools(self) -> None:
        client = _client(policy=AIBuiltinToolPolicy(allow=["web_search"]))
        assert list(client.capabilities.builtin_tool_specs) == ["web_search"]
        with pytest.raises(AiBuiltinToolDeniedError, match="computer"):
            client.send_conversation(
                "s", MESSAGES, builtin_tools=[AIBuiltinTool.native_tool("computer")]
            )

    def test_a_prompt_refuses_a_tool_the_caller_runs(self) -> None:
        from ai_api_unified.ai_base import AICompletionsPromptParamsBase

        client = _client()
        with pytest.raises(
            AiProviderCapabilityUnsupportedError, match="send_conversation"
        ):
            client.send_prompt(
                "Go.",
                other_params=AICompletionsPromptParamsBase(builtin_tools=["shell"]),
            )


# ── What a turn reports ─────────────────────────────────────────────────────


def _code_call(**fields: Any) -> _Item:
    return _Item(
        **{
            "type": "code_interpreter_call",
            "id": "ci_1",
            "status": "completed",
            "code": "print('done')",
            "container_id": "cntr_1",
            "outputs": [{"type": "logs", "logs": "done\n"}],
            **fields,
        }
    )


class TestReport:
    def test_code_output_and_a_written_file(self) -> None:
        dict_citation = {
            "type": "container_file_citation",
            "file_id": "cfile_1",
            "container_id": "cntr_1",
            "filename": "squares.csv",
        }
        turn, _ = _turn(
            [_code_call(), _message(annotations=[dict_citation, dict_citation])],
            ["code_execution"],
        )
        assert turn.builtin_tool_uses == {"code_execution": 1}
        (call,) = turn.builtin_tool_calls
        assert call.ok and call.output == "done\n"
        assert call.input == {"code": "print('done')", "container_id": "cntr_1"}
        (file,) = call.files
        assert (file.file_id, file.container_id, file.name, file.mime_type) == (
            "cfile_1",
            "cntr_1",
            "squares.csv",
            "text/csv",
        )

    def test_a_plot_comes_back_once_as_bytes(self) -> None:
        turn, _ = _turn(
            [
                _code_call(
                    outputs=[
                        {"type": "image", "url": f"data:image/png;base64,{STR_PNG}"}
                    ]
                ),
                _message(
                    annotations=[
                        {
                            "type": "container_file_citation",
                            "file_id": "cfile_2",
                            "container_id": "cntr_1",
                            "filename": "cfile_2.png",
                        }
                    ]
                ),
            ],
            ["code_execution"],
        )
        (file,) = turn.builtin_tool_calls[0].files
        assert (file.mime_type, file.data) == ("image/png", BYTES_PNG)
        assert file.file_id is None

    def test_a_file_is_listed_on_the_call_that_made_it(self) -> None:
        turn, _ = _turn(
            [
                _code_call(),
                _code_call(id="ci_2", container_id="cntr_2"),
                _message(
                    annotations=[
                        {
                            "type": "container_file_citation",
                            "file_id": "cfile_1",
                            "container_id": "cntr_1",
                            "filename": "a.txt",
                        }
                    ]
                ),
            ],
            ["code_execution"],
        )
        assert [len(call.files) for call in turn.builtin_tool_calls] == [1, 0]

    def test_a_code_run_that_failed_is_not_a_use(self) -> None:
        turn, _ = _turn(
            [_code_call(status="failed", outputs=None), _message()], ["code_execution"]
        )
        assert turn.builtin_tool_uses == {}
        assert not turn.builtin_tool_calls[0].ok

    def test_file_search_lists_the_files_the_answer_cites(self) -> None:
        turn, _ = _turn(
            [
                _Item(
                    type="file_search_call",
                    id="fs_1",
                    status="completed",
                    queries=["probe phrase"],
                ),
                _message(
                    annotations=[
                        {
                            "type": "file_citation",
                            "file_id": "file_1",
                            "filename": "notes.txt",
                        }
                    ]
                ),
            ],
            [{"kind": "file_search", "options": {"vector_store_ids": ["vs_1"]}}],
        )
        assert turn.builtin_tool_uses == {"file_search": 1}
        (call,) = turn.builtin_tool_calls
        assert call.input == {"queries": ["probe phrase"]}
        assert [(file.file_id, file.name) for file in call.files] == [
            ("file_1", "notes.txt")
        ]

    def test_an_image_comes_back_as_bytes(self) -> None:
        turn, _ = _turn(
            [
                _Item(
                    type="image_generation_call",
                    id="ig_1",
                    status="completed",
                    result=STR_PNG,
                    output_format="webp",
                    revised_prompt="A red circle.",
                )
            ],
            ["image_generation"],
        )
        (call,) = turn.builtin_tool_calls
        assert call.ok and call.input == {"revised_prompt": "A red circle."}
        assert call.files[0].data == BYTES_PNG
        assert call.files[0].mime_type == "image/webp"

    @pytest.mark.parametrize("result", [None, "", "not base64!"])
    def test_an_image_that_did_not_come_back_is_not_a_use(self, result: Any) -> None:
        turn, _ = _turn(
            [_Item(type="image_generation_call", id="ig_1", result=result)],
            ["image_generation"],
        )
        assert turn.builtin_tool_uses == {}
        assert not turn.builtin_tool_calls[0].ok

    def test_an_mcp_call_and_one_that_failed(self) -> None:
        dict_call = {
            "type": "mcp_call",
            "server_label": "wiki",
            "name": "read",
            "arguments": '{"repo": "a/b"}',
        }
        turn, _ = _turn(
            [
                _Item(type="mcp_list_tools", id="mcpl_1", server_label="wiki"),
                _Item(id="mcp_1", output="Pages.", error=None, **dict_call),
                _Item(id="mcp_2", output=None, error="Not found.", **dict_call),
                _message(),
            ],
            [{"kind": "mcp", "options": DICT_MCP}],
        )
        assert turn.builtin_tool_uses == {"mcp": 1}
        call_ok, call_failed = turn.builtin_tool_calls
        assert call_ok.ok and call_ok.output == "Pages."
        assert call_ok.input == {
            "server_label": "wiki",
            "name": "read",
            "arguments": {"repo": "a/b"},
        }
        assert not call_failed.ok and call_failed.output == "Not found."

    def test_a_hosted_tool_search_names_what_it_loaded(self) -> None:
        turn, _ = _turn(
            [
                _Item(
                    type="tool_search_call",
                    id="ts_1",
                    call_id=None,
                    status="completed",
                    arguments={"paths": ["weather"]},
                ),
                _Item(
                    type="tool_search_output",
                    call_id=None,
                    tools=[{"type": "function", "name": "get_weather"}],
                ),
                _Item(
                    type="function_call",
                    call_id="call_1",
                    name="get_weather",
                    arguments='{"city": "Paris"}',
                ),
            ],
            ["tool_search"],
            tools=[_own_tool(defer_loading=True)],
        )
        assert turn.builtin_tool_calls[0].output == "get_weather"
        (tool_call,) = turn.tool_calls
        assert tool_call.id == "call_1" and tool_call.builtin_tool is None

    def test_a_hosted_shell_call_is_a_use_and_not_a_tool_call(self) -> None:
        turn, _ = _turn(
            [
                _Item(
                    type="shell_call",
                    id="sh_1",
                    call_id="call_1",
                    status="completed",
                    action={"commands": ["echo hello", "ls /none"]},
                    environment={
                        "type": "container_reference",
                        "container_id": "cntr_1",
                    },
                ),
                _Item(
                    type="shell_call_output",
                    call_id="call_1",
                    output=[
                        {
                            "stdout": "hello\n",
                            "stderr": "",
                            "outcome": {"type": "exit", "exit_code": 0},
                        },
                        {
                            "stdout": "",
                            "stderr": "No such file\n",
                            "outcome": {"type": "exit", "exit_code": 2},
                        },
                        {"stdout": "", "stderr": "", "outcome": {"type": "timeout"}},
                    ],
                ),
                _message(),
            ],
            [{"kind": "shell", "options": {"environment": {"type": "container_auto"}}}],
        )
        assert turn.tool_calls == []
        assert turn.finish_reason == AIFinishReason.COMPLETE
        (call,) = turn.builtin_tool_calls
        assert turn.builtin_tool_uses == {"shell": 1}
        assert call.input["container_id"] == "cntr_1"
        assert call.output == "hello\n\nNo such file\n\n[exit code 2]\n[timed out]"

    def test_sources_are_the_cited_pages(self) -> None:
        dict_citation = {
            "type": "url_citation",
            "url": "https://www.python.org/downloads/",
            "title": "Downloads",
        }
        turn, _ = _turn(
            [
                _Item(
                    type="web_search_call",
                    id="ws_1",
                    status="completed",
                    action={"type": "search", "query": "cpython release"},
                ),
                _message(annotations=[dict_citation, dict_citation]),
            ],
            ["web_search"],
        )
        assert turn.sources == [
            AISource(url="https://www.python.org/downloads/", title="Downloads")
        ]
        assert turn.builtin_tool_calls[0].input == {"query": "cpython release"}


# ── Tools the caller runs ───────────────────────────────────────────────────


class TestCallerRun:
    def _answer(self, item: _Item, tool: Any, **kwargs: Any) -> tuple[Any, Any]:
        """The tool call a typed item becomes, and the item that answers it."""
        client = _client()
        turn, _ = _turn([item], [tool], client)
        assert turn.finish_reason == AIFinishReason.TOOL_USE
        assert turn.builtin_tool_uses == {}
        (call,) = turn.tool_calls
        return call, client.build_tool_result_message(tool_call_id=call.id, **kwargs)

    def test_the_shell(self) -> None:
        item = _Item(
            type="shell_call",
            call_id="call_1",
            status="completed",
            action={"commands": ["echo hi"], "timeout_ms": 1000},
        )
        call, answer = self._answer(
            item, "shell", result={"stdout": "hi\n", "stderr": "", "exit_code": 0}
        )
        assert (call.name, call.builtin_tool) == ("shell", "shell")
        assert call.input == {"commands": ["echo hi"], "timeout_ms": 1000}
        assert answer == {
            "type": "shell_call_output",
            "call_id": "call_1",
            "output": [
                {
                    "stdout": "hi\n",
                    "stderr": "",
                    "outcome": {"type": "exit", "exit_code": 0},
                }
            ],
        }

    @pytest.mark.parametrize(
        ("result", "is_error", "expected"),
        [
            (
                {"timeout": True, "stdout": "a"},
                False,
                {"stdout": "a", "stderr": "", "outcome": {"type": "timeout"}},
            ),
            (
                {"message": "denied"},
                True,
                {
                    "stdout": "",
                    "stderr": '{"message": "denied"}',
                    "outcome": {"type": "exit", "exit_code": 1},
                },
            ),
        ],
    )
    def test_a_shell_result_that_is_not_a_clean_exit(
        self, result: dict[str, Any], is_error: bool, expected: dict[str, Any]
    ) -> None:
        answer = Adapter.tool_result_message(
            tool_call_id="shell_call:call_1", result=result, is_error=is_error
        )
        assert answer is not None and answer["output"] == [expected]

    def test_apply_patch(self) -> None:
        dict_operation = {"type": "create_file", "path": "a.txt", "diff": "+hi\n"}
        item = _Item(
            type="apply_patch_call",
            call_id="call_1",
            status="completed",
            operation=dict_operation,
        )
        call, answer = self._answer(
            item, "apply_patch", result={"output": "No such path"}, is_error=True
        )
        assert call.builtin_tool == "apply_patch" and call.input == dict_operation
        assert answer == {
            "type": "apply_patch_call_output",
            "call_id": "call_1",
            "status": "failed",
            "output": "No such path",
        }

    @pytest.mark.parametrize(
        ("result", "is_error", "bool_approved"),
        [
            ({"approve": True}, False, True),
            ({"approve": False, "reason": "no"}, False, False),
            # Anything but an explicit true is a refusal.
            ({}, False, False),
            ({"approve": "false"}, False, False),
            ({"approve": True}, True, False),
        ],
    )
    def test_an_mcp_call_runs_only_on_an_explicit_approval(
        self, result: dict[str, Any], is_error: bool, bool_approved: bool
    ) -> None:
        item = _Item(
            type="mcp_approval_request",
            id="mcpr_1",
            server_label="wiki",
            name="read",
            arguments='{"repo": "a/b"}',
        )
        call, answer = self._answer(
            item,
            {"kind": "mcp", "options": {**DICT_MCP, "require_approval": "always"}},
            result=result,
            is_error=is_error,
        )
        assert (call.name, call.builtin_tool) == ("mcp_approval_request", "mcp")
        assert call.input["arguments"] == {"repo": "a/b"}
        assert answer["type"] == "mcp_approval_response"
        assert answer["approval_request_id"] == "mcpr_1"
        assert answer["approve"] is bool_approved
        assert answer.get("reason") == result.get("reason")

    def test_a_tool_search_the_caller_runs(self) -> None:
        item = _Item(
            type="tool_search_call",
            call_id="call_1",
            execution="client",
            arguments='{"goal": "weather"}',
        )
        list_found = [{"type": "function", "name": "get_weather"}]
        call, answer = self._answer(
            item,
            {"kind": "tool_search", "options": {"execution": "client"}},
            result={"tools": list_found},
        )
        assert call.input == {"goal": "weather"}
        assert answer["type"] == "tool_search_output"
        assert answer["execution"] == "client" and answer["tools"] == list_found

    def test_the_native_computer_tool(self) -> None:
        item = _Item(
            type="computer_call",
            id="cu_1",
            call_id="call_1",
            status="completed",
            actions=[{"type": "screenshot"}],
        )
        dict_output = {"output": {"type": "computer_screenshot", "image_url": "data:"}}
        call, answer = self._answer(
            item, AIBuiltinTool.native_tool("computer"), result=dict_output
        )
        assert (call.name, call.builtin_tool) == ("computer_call", None)
        assert call.input == {"actions": [{"type": "screenshot"}]}
        assert answer == {
            "type": "computer_call_output",
            "call_id": "call_1",
            **dict_output,
        }

    def test_an_ordinary_function_result_is_unchanged(self) -> None:
        answer = _client().build_tool_result_message(
            tool_call_id="call_1", result={"temp": 20}
        )
        assert answer["type"] == "function_call_output"
        assert answer["call_id"] == "call_1"


# ── One-shot prompts: who has to answer ─────────────────────────────────────


class TestPrompt:
    def _send(self, tool: Any, items: list[Any] | None = None) -> str:
        client = _client()
        client.client.responses.create.return_value = Mock(
            output=items or [_message()],
            output_text="Done.",
            status="completed",
            usage=None,
        )
        return client.send_prompt(
            "Go.", other_params=AICompletionsPromptParamsBase(builtin_tools=[tool])
        )

    @pytest.mark.parametrize(
        "tool",
        [
            {
                "kind": "shell",
                "options": {"environment": {"type": "container_auto"}},
            },
            {"kind": "mcp", "options": DICT_MCP},
            {"kind": "mcp", "options": {**DICT_MCP, "require_approval": "never"}},
        ],
    )
    def test_a_tool_openai_runs_is_accepted(self, tool: dict[str, Any]) -> None:
        assert self._send(tool) == "Done."

    @pytest.mark.parametrize(
        "tool",
        [
            "shell",
            {"kind": "shell", "options": {"environment": {"type": "local"}}},
            "apply_patch",
            {"kind": "mcp", "options": {**DICT_MCP, "require_approval": "always"}},
        ],
    )
    def test_a_tool_the_caller_must_answer_is_refused(self, tool: Any) -> None:
        with pytest.raises(
            AiProviderCapabilityUnsupportedError, match="send_conversation"
        ):
            self._send(tool)

    def test_a_native_tool_that_asks_the_caller_raises(self) -> None:
        # Nothing says up front who runs a tool with no kind, so the turn does.
        item = _Item(
            type="computer_call",
            id="cu_1",
            call_id="call_1",
            status="completed",
            actions=[{"type": "screenshot"}],
        )
        with pytest.raises(
            AiProviderCapabilityUnsupportedError, match="asked the caller to run"
        ):
            self._send(AIBuiltinTool.native_tool("computer"), [item])


class TestNothingWidensACall:
    @pytest.mark.parametrize(
        ("dict_options", "int_sent"),
        [
            ({"max_tool_calls": 9}, 2),
            ({"max_tool_calls": 1}, 1),
            ({"max_tool_calls": None}, 2),
            ({"extra_body": {"max_tool_calls": 9, "x": 1}}, 2),
            ({"max_tool_calls": 9, "extra_body": {"max_tool_calls": 1}}, 1),
        ],
    )
    def test_provider_options_never_raise_max_uses(
        self, dict_options: dict[str, Any], int_sent: int
    ) -> None:
        dict_before = copy.deepcopy(dict_options)
        _, dict_sent = _turn(
            [],
            [AIBuiltinTool(kind="web_search", max_uses=2)],
            provider_options=dict_options,
        )
        assert dict_sent["max_tool_calls"] == int_sent
        # The SDK merges extra_body over the request.
        assert "max_tool_calls" not in (dict_sent.get("extra_body") or {})
        if "extra_body" in dict_options:
            assert dict_sent["extra_body"].get("x") == (
                dict_options["extra_body"].get("x")
            )
        assert dict_options == dict_before

    def test_the_callers_limit_stands_when_no_tool_sets_one(self) -> None:
        _, dict_sent = _turn([], ["web_search"], provider_options={"max_tool_calls": 9})
        assert dict_sent["max_tool_calls"] == 9

    def test_a_computer_result_keeps_its_type_and_call(self) -> None:
        message = Adapter.tool_result_message(
            tool_call_id="computer_call:call_1",
            result={
                "type": "message",
                "call_id": "call_2",
                "output": {"type": "computer_screenshot", "image_url": "data:AAAA"},
            },
            is_error=False,
        )
        assert message == {
            "type": "computer_call_output",
            "call_id": "call_1",
            "output": {"type": "computer_screenshot", "image_url": "data:AAAA"},
        }
