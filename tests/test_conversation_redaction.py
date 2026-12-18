# test_conversation_redaction.py
"""
Mocked tests for PII redaction in conversations: redact_caller_messages
across each engine's message shapes, and the base class applying it on
send_conversation, asend_conversation, send_structured_output with
messages, and the streamed-conversation refusal under output redaction.
"""

from __future__ import annotations

import base64
import copy
import json
import os
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest

anthropic = pytest.importorskip("anthropic")

from ai_api_unified.ai_base import (  # noqa: E402
    BUILTIN_TOOL_REPORT_SINK,
    AITurnResult,
)
from ai_api_unified.ai_provider_exceptions import (  # noqa: E402
    AiProviderConfigurationError,
)
from ai_api_unified.builtin_tools import (  # noqa: E402
    AIBuiltinToolCall,
    AIBuiltinToolFile,
    AISource,
)
from ai_api_unified.completions.ai_anthropic_completions import (  # noqa: E402
    AiAnthropicCompletions,
)
from ai_api_unified.conversation_media import media_part  # noqa: E402
from ai_api_unified.conversation_redaction import (  # noqa: E402
    is_caller_message,
    redact_caller_messages,
)

SECRET: str = "Alice Smith"
MASK: str = "<PERSON>"


def _redact(str_text: str) -> str:
    return str_text.replace(SECRET, MASK)


class _FakePii:
    """Stands in for AiApiPiiMiddleware: masks SECRET in each direction it covers."""

    def __init__(self, str_direction: str) -> None:
        self.bool_enabled: bool = True
        self.str_direction: str = str_direction

    def process_input(self, str_text: str) -> str:
        if self.str_direction in ("input_only", "input_output"):
            return _redact(str_text)
        return str_text

    def process_output(self, str_text: str) -> str:
        if self.str_direction in ("output_only", "input_output"):
            return _redact(str_text)
        return str_text


def _holds_secret(value: Any) -> bool:
    return SECRET in json.dumps(value)


# ── redact_caller_messages, per engine shape ────────────────────────────────


class TestCallerMessages:
    def test_claude_user_text_and_tool_result_are_redacted(self):
        list_messages = [
            {"role": "user", "content": f"I am {SECRET}."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Call me {SECRET}."},
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": json.dumps({"owner": SECRET}),
                        "is_error": False,
                    },
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_2",
                        "content": [{"type": "text", "text": SECRET}],
                    },
                ],
            },
        ]
        list_out = redact_caller_messages(list_messages, _redact)
        assert not _holds_secret(list_out)
        assert list_out[1]["content"][1]["tool_use_id"] == "toolu_1"
        assert list_out[1]["content"][1]["is_error"] is False

    def test_model_turns_pass_through_unchanged(self):
        dict_claude_turn = {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": SECRET, "signature": "sig"},
                {"type": "text", "text": f"Hello {SECRET}."},
            ],
        }
        dict_gemini_turn = {
            "role": "model",
            "parts": [{"text": SECRET, "thoughtSignature": "c2ln"}],
        }
        dict_responses_call = {
            "type": "function_call",
            "call_id": "c1",
            "name": "lookup",
            "arguments": json.dumps({"q": SECRET}),
        }
        list_messages = [dict_claude_turn, dict_gemini_turn, dict_responses_call]
        list_out = redact_caller_messages(list_messages, _redact)
        assert list_out[0] is dict_claude_turn
        assert list_out[1] is dict_gemini_turn
        assert list_out[2] is dict_responses_call

    def test_openai_tool_message_is_redacted(self):
        list_out = redact_caller_messages(
            [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": "c1", "function": {"name": "f"}}],
                },
                {"role": "tool", "tool_call_id": "c1", "content": SECRET},
            ],
            _redact,
        )
        assert list_out[1] == {"role": "tool", "tool_call_id": "c1", "content": MASK}

    def test_responses_function_call_output_is_redacted(self):
        list_out = redact_caller_messages(
            [
                {
                    "type": "function_call_output",
                    "call_id": "c1",
                    "output": json.dumps({"name": SECRET}),
                }
            ],
            _redact,
        )
        assert list_out[0]["call_id"] == "c1"
        assert json.loads(list_out[0]["output"]) == {"name": MASK}

    def test_gemini_function_response_payload_is_redacted_in_full(self):
        """A payload key named `name` is the caller's data, not structure."""
        list_out = redact_caller_messages(
            [
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "name": "lookup",
                                "response": {"name": SECRET, "rows": [SECRET, 3]},
                            }
                        }
                    ],
                }
            ],
            _redact,
        )
        dict_response = list_out[0]["parts"][0]["functionResponse"]
        assert dict_response["name"] == "lookup"
        assert dict_response["response"] == {"name": MASK, "rows": [MASK, 3]}

    def test_bedrock_tool_result_is_redacted(self):
        list_out = redact_caller_messages(
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "toolResult": {
                                "toolUseId": "t1",
                                "content": [
                                    {"json": {"name": SECRET}},
                                    {"text": SECRET},
                                ],
                                "status": "success",
                            }
                        }
                    ],
                }
            ],
            _redact,
        )
        dict_result = list_out[0]["content"][0]["toolResult"]
        assert dict_result["toolUseId"] == "t1"
        assert dict_result["status"] == "success"
        assert dict_result["content"] == [{"json": {"name": MASK}}, {"text": MASK}]

    def test_every_responses_result_item_is_redacted(self):
        dict_screenshot = {
            "type": "computer_screenshot",
            "image_url": f"data:image/png;base64,{SECRET}",
        }
        list_out = redact_caller_messages(
            [
                {
                    "type": "shell_call_output",
                    "call_id": "s1",
                    "output": [
                        {
                            "stdout": f"user={SECRET}",
                            "stderr": "",
                            "outcome": {"type": "exit", "exit_code": 0},
                        }
                    ],
                },
                {"type": "apply_patch_call_output", "call_id": "p1", "output": SECRET},
                {
                    "type": "computer_call_output",
                    "call_id": "c1",
                    "output": dict_screenshot,
                },
                {
                    "type": "mcp_approval_response",
                    "approval_request_id": "mcpr_1",
                    "approve": True,
                    "reason": f"{SECRET} approved it",
                },
                {
                    "type": "tool_search_output",
                    "call_id": "t1",
                    "tools": [{"name": "lookup", "description": f"For {SECRET}"}],
                },
            ],
            _redact,
        )
        assert list_out[0]["output"][0]["stdout"] == f"user={MASK}"
        assert list_out[0]["output"][0]["outcome"] == {"type": "exit", "exit_code": 0}
        assert list_out[1]["output"] == MASK
        assert list_out[2]["output"] == dict_screenshot
        assert list_out[3]["approval_request_id"] == "mcpr_1"
        assert list_out[3]["reason"] == f"{MASK} approved it"
        assert list_out[4]["tools"] == [
            {"name": "lookup", "description": f"For {MASK}"}
        ]

    def test_payload_keys_are_redacted_and_kept_distinct(self):
        str_other: str = "Bob Jones"

        def _redact_both(str_text: str) -> str:
            return _redact(str_text).replace(str_other, MASK)

        list_out = redact_caller_messages(
            [
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "name": "lookup",
                                "response": {
                                    SECRET: {"contact": SECRET},
                                    str_other: 2,
                                    f"{MASK}#2": 3,
                                },
                            }
                        }
                    ],
                }
            ],
            _redact_both,
        )
        dict_response = list_out[0]["parts"][0]["functionResponse"]["response"]
        assert not _holds_secret(dict_response)
        assert dict_response == {
            MASK: {"contact": MASK},
            f"{MASK}#2": 2,
            # The caller's own "<PERSON>#2" was taken, so it is numbered too.
            f"{MASK}#2#2": 3,
        }

    def test_text_files_are_redacted_in_every_shape(self):
        str_b64: str = base64.b64encode(f"owner: {SECRET}".encode()).decode()
        str_pdf: str = base64.b64encode(b"%PDF-1.7 " + SECRET.encode()).decode()
        list_out = redact_caller_messages(
            [
                {
                    "role": "user",
                    "content": [
                        media_part(
                            str_b64, mime_type="text/plain", filename=f"{SECRET}.txt"
                        ),
                        {
                            "type": "document",
                            "source": {
                                "type": "text",
                                "media_type": "text/plain",
                                "data": SECRET,
                            },
                            "title": SECRET,
                        },
                        {
                            "type": "input_file",
                            "filename": f"{SECRET}.csv",
                            "file_data": f"data:text/csv;base64,{str_b64}",
                        },
                        {
                            "type": "file",
                            "file": {
                                "filename": "notes.md",
                                "file_data": f"data:text/markdown;base64,{str_b64}",
                            },
                        },
                        {
                            "document": {
                                "format": "txt",
                                "name": "notes",
                                "source": {"bytes": f"owner: {SECRET}".encode()},
                            }
                        },
                    ],
                }
            ],
            _redact,
        )
        list_parts = list_out[0]["content"]
        assert base64.b64decode(list_parts[0]["data"]).decode() == f"owner: {MASK}"
        assert list_parts[0]["filename"] == f"{MASK}.txt"
        assert list_parts[1]["source"]["data"] == MASK
        assert list_parts[1]["title"] == MASK
        assert list_parts[2]["filename"] == f"{MASK}.csv"
        assert (
            SECRET
            not in base64.b64decode(
                list_parts[2]["file_data"].split(",", 1)[1]
            ).decode()
        )
        assert (
            SECRET
            not in base64.b64decode(
                list_parts[3]["file"]["file_data"].split(",", 1)[1]
            ).decode()
        )
        assert list_parts[4]["document"]["source"]["bytes"] == f"owner: {MASK}".encode()
        assert list_parts[4]["document"]["name"] == "notes"
        # A PDF is binary and passes as given.
        dict_pdf = {
            "type": "input_file",
            "filename": "a.pdf",
            "file_data": f"data:application/pdf;base64,{str_pdf}",
        }
        assert redact_caller_messages(
            [{"role": "user", "content": [dict_pdf]}], _redact
        )[0]["content"] == [dict_pdf]

    def test_unreadable_text_file_is_left_for_the_engine_to_refuse(self):
        dict_part = {"type": "media", "mime_type": "text/plain", "data": "@@not-b64@@"}
        list_out = redact_caller_messages(
            [{"role": "user", "content": [dict_part]}], _redact
        )
        assert list_out[0]["content"] == [dict_part]

    def test_media_payloads_pass_through(self):
        dict_neutral = {"type": "media", "mime_type": "image/png", "data": SECRET}
        dict_claude_image = {
            "type": "image",
            "source": {"type": "base64", "media_type": "image/png", "data": SECRET},
        }
        list_out = redact_caller_messages(
            [{"role": "user", "content": [dict_neutral, dict_claude_image]}],
            _redact,
        )
        assert list_out[0]["content"] == [dict_neutral, dict_claude_image]

    def test_media_text_fields_are_redacted_and_bytes_kept(self):
        dict_claude_pdf = {
            "type": "document",
            "source": {
                "type": "base64",
                "media_type": "application/pdf",
                "data": SECRET,
            },
            "title": f"{SECRET} resume.pdf",
            "context": f"Uploaded by {SECRET}",
        }
        dict_neutral_pdf = {
            "type": "media",
            "mime_type": "application/pdf",
            "data": SECRET,
            "filename": f"{SECRET}.pdf",
        }
        dict_openai_pdf = {
            "type": "input_file",
            "file_data": "data:application/pdf;base64,QUJD",
            "filename": f"{SECRET}.pdf",
        }
        list_out = redact_caller_messages(
            [
                {
                    "role": "user",
                    "content": [dict_claude_pdf, dict_neutral_pdf, dict_openai_pdf],
                }
            ],
            _redact,
        )
        claude_pdf, neutral_pdf, openai_pdf = list_out[0]["content"]
        assert claude_pdf["title"] == f"{MASK} resume.pdf"
        assert claude_pdf["context"] == f"Uploaded by {MASK}"
        assert claude_pdf["source"] == dict_claude_pdf["source"]
        assert neutral_pdf["filename"] == f"{MASK}.pdf"
        assert neutral_pdf["data"] == SECRET
        assert openai_pdf["filename"] == f"{MASK}.pdf"
        assert openai_pdf["file_data"] == dict_openai_pdf["file_data"]

    def test_chat_pdf_file_name_is_redacted(self):
        dict_file = {
            "type": "file",
            "file": {
                "file_data": "data:application/pdf;base64,QUJD",
                "filename": f"{SECRET}.pdf",
            },
        }
        list_out = redact_caller_messages(
            [{"role": "user", "content": [dict_file]}], _redact
        )
        dict_out = list_out[0]["content"][0]["file"]
        assert dict_out["filename"] == f"{MASK}.pdf"
        assert dict_out["file_data"] == dict_file["file"]["file_data"]

    def test_bedrock_pdf_name_is_redacted_into_allowed_characters(self):
        dict_document = {
            "document": {
                "format": "pdf",
                "name": f"{SECRET} resume",
                "source": {"bytes": SECRET.encode("utf-8")},
            }
        }
        list_out = redact_caller_messages(
            [{"role": "user", "content": [dict_document]}], _redact
        )
        dict_out = list_out[0]["content"][0]["document"]
        assert dict_out["name"] == "[PERSON] resume"
        assert dict_out["source"] == dict_document["document"]["source"]

    @pytest.mark.parametrize("str_role", ["system", "developer"])
    def test_system_and_developer_messages_are_redacted(self, str_role):
        list_out = redact_caller_messages(
            [{"role": str_role, "content": f"You help {SECRET}."}], _redact
        )
        assert list_out[0]["content"] == f"You help {MASK}."

    def test_speaker_name_is_redacted_into_allowed_characters(self):
        list_out = redact_caller_messages(
            [{"role": "user", "name": SECRET, "content": "hi"}], _redact
        )
        assert list_out[0]["name"] == "PERSON"

    def test_tool_message_name_stays(self):
        list_out = redact_caller_messages(
            [{"role": "tool", "name": SECRET, "tool_call_id": "c1", "content": "x"}],
            _redact,
        )
        assert list_out[0]["name"] == SECRET

    def test_unknown_fields_are_redacted(self):
        list_out = redact_caller_messages(
            [{"role": "user", "content": [{"type": "new_kind", "body": SECRET}]}],
            _redact,
        )
        assert list_out[0]["content"][0] == {"type": "new_kind", "body": MASK}

    def test_caller_list_is_not_changed(self):
        list_messages = [
            {"role": "user", "content": [{"type": "text", "text": SECRET}]},
        ]
        list_before = copy.deepcopy(list_messages)
        redact_caller_messages(list_messages, _redact)
        assert list_messages == list_before

    def test_is_caller_message(self):
        assert is_caller_message({"role": "user", "content": "x"})
        assert is_caller_message({"role": "tool", "content": "x"})
        assert is_caller_message({"type": "function_call_output", "output": "x"})
        assert is_caller_message({"role": "system", "content": "x"})
        assert is_caller_message({"role": "developer", "content": "x"})
        assert not is_caller_message({"role": "assistant", "content": "x"})
        assert not is_caller_message({"role": "model", "parts": []})
        assert not is_caller_message({"type": "reasoning", "summary": []})
        assert not is_caller_message("text")


# ── The base class, through the Claude engine ───────────────────────────────


def _build_client(str_direction: str | None) -> AiAnthropicCompletions:
    with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
        client = AiAnthropicCompletions(model="claude-opus-4-8")
    client.client = Mock()
    client.client.with_options.return_value = client.client
    if str_direction is not None:
        client.pii_middleware = _FakePii(str_direction)
    return client


def _text_block(text: str) -> Mock:
    return Mock(spec=["type", "text"], type="text", text=text)


def _response(text: str) -> Mock:
    return Mock(
        content=[_text_block(text)],
        stop_reason="end_turn",
        usage=Mock(input_tokens=10, output_tokens=5, cache_read_input_tokens=None),
    )


def _history() -> list[dict[str, Any]]:
    return [
        {"role": "user", "content": f"My name is {SECRET}."},
        {"role": "assistant", "content": [{"type": "text", "text": "Noted."}]},
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_1",
                    "content": json.dumps({"owner": SECRET}),
                }
            ],
        },
    ]


class TestConversationRedaction:
    @pytest.mark.parametrize(
        ("str_direction", "bool_input", "bool_output"),
        [
            ("input_only", True, False),
            ("output_only", False, True),
            ("input_output", True, True),
        ],
    )
    def test_send_conversation_redacts_each_covered_direction(
        self, str_direction, bool_input, bool_output
    ):
        client = _build_client(str_direction)
        client.client.messages.create.return_value = _response(f"Hi {SECRET}.")
        list_history = _history()
        turn = client.send_conversation("sys", list_history)
        list_sent = client.client.messages.create.call_args.kwargs["messages"]
        assert _holds_secret(list_sent) is not bool_input
        assert (SECRET in (turn.text or "")) is not bool_output
        # The model's own turn goes back as it wrote it.
        assert turn.raw_content == [{"type": "text", "text": f"Hi {SECRET}."}]
        # The caller's history is left as given.
        assert list_history == _history()

    @pytest.mark.parametrize(
        ("str_direction", "bool_redacted"),
        [("input_only", True), ("output_only", False)],
    )
    def test_system_prompt_is_redacted_with_input(self, str_direction, bool_redacted):
        client = _build_client(str_direction)
        client.client.messages.create.return_value = _response("ok")
        client.send_conversation(f"The user is {SECRET}.", _history())
        system_sent = client.client.messages.create.call_args.kwargs["system"]
        assert _holds_secret(system_sent) is not bool_redacted

    def test_structured_output_system_prompt_is_redacted(self):
        client = _build_client("input_only")
        client.client.messages.create.return_value = _response(json.dumps({"ok": 1}))
        client.send_structured_output(
            "Summarize.",
            response_schema={
                "type": "object",
                "properties": {"ok": {"type": "integer"}},
                "required": ["ok"],
            },
            system_prompt=f"The user is {SECRET}.",
        )
        system_sent = client.client.messages.create.call_args.kwargs.get("system")
        assert not _holds_secret(system_sent)

    def test_text_files_reach_the_provider_redacted(self):
        """
        A neutral text file becomes text when the engine normalizes the
        history, before redaction; a Claude text document stays a document
        and is redacted as one.
        """
        client = _build_client("input_only")
        client.client.messages.create.return_value = _response("ok")
        str_b64: str = base64.b64encode(f"owner: {SECRET}".encode()).decode()
        client.send_conversation(
            "sys",
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Read these."},
                        media_part(
                            str_b64, mime_type="text/plain", filename=f"{SECRET}.txt"
                        ),
                    ],
                },
                {"role": "assistant", "content": [{"type": "text", "text": "Ok."}]},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "document",
                            "source": {
                                "type": "text",
                                "media_type": "text/plain",
                                "data": f"owner: {SECRET}",
                            },
                            "title": f"{SECRET} notes",
                        }
                    ],
                },
            ],
        )
        list_sent = client.client.messages.create.call_args.kwargs["messages"]
        assert json.dumps(list_sent).count("owner: ") == 2
        assert not _holds_secret(list_sent)

    def test_redaction_off_sends_history_as_given(self):
        client = _build_client(None)
        client.client.messages.create.return_value = _response(f"Hi {SECRET}.")
        turn = client.send_conversation("sys", _history())
        list_sent = client.client.messages.create.call_args.kwargs["messages"]
        assert _holds_secret(list_sent)
        assert turn.text == f"Hi {SECRET}."

    @pytest.mark.asyncio
    async def test_asend_conversation_redacts(self):
        client = _build_client("input_output")
        async_client = Mock()
        async_client.messages.create = AsyncMock(return_value=_response(SECRET))
        async_client.with_options.return_value = async_client
        client._async_client = async_client
        turn = await client.asend_conversation("sys", _history())
        list_sent = async_client.messages.create.call_args.kwargs["messages"]
        assert not _holds_secret(list_sent)
        assert turn.text == MASK

    def test_structured_output_with_messages_redacts(self):
        client = _build_client("input_only")
        client.client.messages.create.return_value = _response(json.dumps({"ok": 1}))
        result = client.send_structured_output(
            response_schema={
                "type": "object",
                "properties": {"ok": {"type": "integer"}},
                "required": ["ok"],
            },
            messages=[{"role": "user", "content": f"Summarize {SECRET}."}],
        )
        assert result.data == {"ok": 1}
        list_sent = client.client.messages.create.call_args.kwargs["messages"]
        assert not _holds_secret(list_sent)

    @pytest.mark.parametrize("str_direction", ["output_only", "input_output"])
    def test_stream_is_refused_under_output_redaction(self, str_direction):
        client = _build_client(str_direction)
        with pytest.raises(AiProviderConfigurationError, match="input_only"):
            client.send_conversation_streaming("sys", _history())

    def test_stream_opens_under_input_redaction(self):
        client = _build_client("input_only")
        # The call returns a lazy iterator; opening it is enough here.
        assert client.send_conversation_streaming("sys", _history()) is not None


# ── Built-in tool results under output redaction ────────────────────────────


def _builtin_turn() -> AITurnResult:
    """A turn whose provider-run tools returned SECRET in every text field."""
    return AITurnResult(
        text=f"I found {SECRET}.",
        finish_reason="complete",
        builtin_tool_uses={"web_search": 1, "code_execution": 1},
        sources=[
            AISource(
                url=f"https://example.com/people?q={SECRET}", title=f"{SECRET} profile"
            )
        ],
        builtin_tool_calls=[
            AIBuiltinToolCall(
                id="srv_1",
                kind="web_search",
                input={"query": f"who is {SECRET}", "filters": [SECRET, 3]},
                output=f"Result: {SECRET} lives here.",
            ),
            AIBuiltinToolCall(
                id="srv_2",
                kind="code_execution",
                input={"code": f"print('{SECRET}')"},
                output=SECRET,
                files=[
                    AIBuiltinToolFile(
                        mime_type="text/csv",
                        data=f"name\n{SECRET}\n".encode("utf-8"),
                        name=f"{SECRET}.csv",
                    ),
                    AIBuiltinToolFile(
                        mime_type="image/png",
                        data=b"\x89PNG" + SECRET.encode("utf-8"),
                        name="chart.png",
                    ),
                ],
            ),
        ],
    )


def _builtin_fields(value: Any) -> str:
    """The built-in tool fields of a turn or prompt result, as JSON text."""
    return json.dumps(
        {
            "sources": [each.model_dump(mode="json") for each in value.sources],
            "calls": [
                each.model_dump(mode="json") for each in value.builtin_tool_calls
            ],
        }
    )


class TestBuiltinToolResults:
    def test_models_redact_every_text_field(self):
        turn = _builtin_turn()
        source = turn.sources[0].redacted(_redact)
        assert source.url == f"https://example.com/people?q={MASK}"
        assert source.title == f"{MASK} profile"
        search, code = (each.redacted(_redact) for each in turn.builtin_tool_calls)
        assert search.input == {"query": f"who is {MASK}", "filters": [MASK, 3]}
        assert search.output == f"Result: {MASK} lives here."
        assert (search.id, search.kind, search.ok) == ("srv_1", "web_search", True)
        assert code.input == {"code": f"print('{MASK}')"}
        csv_file, png_file = code.files
        assert csv_file.name == f"{MASK}.csv"
        assert csv_file.data == f"name\n{MASK}\n".encode("utf-8")
        # A binary file keeps its bytes, as media does under input redaction.
        assert png_file.data == turn.builtin_tool_calls[1].files[1].data

    def test_input_keys_are_redacted_and_collisions_kept(self):
        call = AIBuiltinToolCall(
            kind="mcp",
            input={"contacts": {SECRET: "owner", MASK: "already masked"}},
        )
        assert call.redacted(_redact).input == {
            "contacts": {MASK: "owner", f"{MASK}#2": "already masked"}
        }

    @pytest.mark.parametrize(
        ("str_direction", "bool_redacted"),
        [("output_only", True), ("input_output", True), ("input_only", False)],
    )
    def test_conversation_turn_redacts_builtin_results(
        self, str_direction, bool_redacted
    ):
        client = _build_client(str_direction)
        turn = client._redacted_turn(_builtin_turn())
        assert (SECRET in _builtin_fields(turn)) is not bool_redacted
        assert turn.builtin_tool_uses == {"web_search": 1, "code_execution": 1}

    def test_prompt_result_report_is_redacted(self):
        client = _build_client("output_only")
        list_sink: list[Any] = []
        token = BUILTIN_TOOL_REPORT_SINK.set(list_sink)
        try:
            str_text = client._builtin_prompt_text(_builtin_turn())
        finally:
            BUILTIN_TOOL_REPORT_SINK.reset(token)
        assert str_text == f"I found {MASK}."
        report = list_sink[0]
        assert SECRET not in json.dumps(
            {
                "sources": [each.model_dump(mode="json") for each in report.sources],
                "calls": [each.model_dump(mode="json") for each in report.calls],
            }
        )
        assert report.uses == {"web_search": 1, "code_execution": 1}

    def test_prompt_result_report_is_unchanged_without_output_redaction(self):
        client = _build_client("input_only")
        list_sink: list[Any] = []
        token = BUILTIN_TOOL_REPORT_SINK.set(list_sink)
        try:
            client._builtin_prompt_text(_builtin_turn())
        finally:
            BUILTIN_TOOL_REPORT_SINK.reset(token)
        assert list_sink[0].sources == _builtin_turn().sources
        assert list_sink[0].calls == _builtin_turn().builtin_tool_calls
