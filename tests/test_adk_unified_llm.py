# test_adk_unified_llm.py
"""
Mocked tests for ai_api_unified.adk.UnifiedLlm, the Google ADK model class.

The end-to-end tests run a real ADK Runner over a real Claude engine whose
async Anthropic client is a Mock, and keep the session in ADK's SQLite
store. A second Runner with a new UnifiedLlm and a new engine continues the
conversation, the way a request reaching another server would. The other
tests drive UnifiedLlm with a scripted completions client.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import threading
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest

pytest.importorskip("google.adk")
anthropic = pytest.importorskip("anthropic")

from google.adk.agents import LlmAgent  # noqa: E402
from google.adk.models.llm_request import LlmRequest  # noqa: E402
from google.adk.models.registry import LLMRegistry  # noqa: E402
from google.adk.runners import Runner  # noqa: E402
from google.adk.sessions.sqlite_session_service import (  # noqa: E402
    SqliteSessionService,
)
from google.genai import types  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from ai_api_unified.adk import UnifiedLlm  # noqa: E402
from ai_api_unified.adk import unified_llm as unified_llm_module  # noqa: E402
from ai_api_unified.adk.adk_request import (  # noqa: E402
    REPLAY_SIGNATURE_PREFIX,
    adk_call_ids,
    call_input,
    provider_call_ids,
)
from ai_api_unified.ai_base import (  # noqa: E402
    AI_TOOL_CHOICE_ANY,
    AIBaseCompletions,
    AIConversationStreamEvent,
    AIFinishReason,
    AIStructuredOutputResult,
    AITokenUsage,
    AIToolCall,
    AITurnResult,
)
from ai_api_unified.ai_provider_exceptions import (  # noqa: E402
    AiFallbackReason,
    AiProviderRequestError,
)
from ai_api_unified.completions.ai_anthropic_completions import (  # noqa: E402
    AiAnthropicCompletions,
)
from ai_api_unified.completions.ai_fallback_completions import (  # noqa: E402
    DEFAULT_FALLBACK_REASONS,
    AIFallbackCandidate,
)
from ai_api_unified.conversation_replay import (  # noqa: E402
    AIConversationReplayError,
    decode_turn_messages,
    encode_turn_messages,
    turn_replay_token,
)

APP_NAME: str = "adk_test"
USER_ID: str = "user-1"


# ── Claude engine with a mocked transport ──────────────────────────────────


def _claude(responses: list[Any]) -> AiAnthropicCompletions:
    """A real Claude engine whose async client returns the given responses."""
    with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
        client = AiAnthropicCompletions(model="claude-opus-4-8")
    async_client = Mock()
    async_client.messages.create = AsyncMock(side_effect=responses)
    async_client.with_options.return_value = async_client
    client._async_client = async_client
    client.client = Mock()
    return client


def _usage(input_tokens: int = 10, output_tokens: int = 5) -> Mock:
    return Mock(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_input_tokens=None,
    )


def _text_block(text: str) -> Mock:
    return Mock(spec=["type", "text"], type="text", text=text)


def _thinking_block(thinking: str, signature: str) -> Mock:
    return Mock(
        spec=["type", "thinking", "signature"],
        type="thinking",
        thinking=thinking,
        signature=signature,
    )


def _tool_use_block(block_id: str, name: str, tool_input: dict[str, Any]) -> Mock:
    block = Mock(spec=["type", "id", "name", "input"], type="tool_use", id=block_id)
    block.name = name
    block.input = tool_input
    return block


def _response(blocks: list[Any], stop_reason: str = "end_turn") -> Mock:
    return Mock(content=blocks, stop_reason=stop_reason, usage=_usage())


def get_weather(city: str) -> dict[str, Any]:
    """Get the current weather for a city."""
    return {"city": city, "temp_f": 65}


async def _run_turn(runner: Runner, session_id: str, text: str) -> list[Any]:
    """Sends one user message through ADK and returns the events."""
    list_events: list[Any] = []
    async for event in runner.run_async(
        user_id=USER_ID,
        session_id=session_id,
        new_message=types.Content(role="user", parts=[types.Part(text=text)]),
    ):
        list_events.append(event)
    return list_events


def _runner(db_path: str, client: AIBaseCompletions) -> Runner:
    """A Runner on its own UnifiedLlm and its own session store object."""
    agent = LlmAgent(
        name="weather_helper",
        model=UnifiedLlm(client=client),
        instruction="You report the weather.",
        tools=[get_weather],
    )
    return Runner(
        app_name=APP_NAME,
        agent=agent,
        session_service=SqliteSessionService(db_path=db_path),
    )


class TestAdkRunnerEndToEnd:
    def test_tool_conversation_continues_on_a_new_instance(self, tmp_path):
        """The ADR's failing case: a tool call, then a message to a new model."""
        db_path: str = str(tmp_path / "sessions.db")
        first_claude = _claude(
            [
                _response(
                    [
                        _thinking_block("Need the weather tool.", "sig-abc"),
                        _text_block("Checking."),
                        _tool_use_block("toolu_1", "get_weather", {"city": "SF"}),
                    ],
                    stop_reason="tool_use",
                ),
                _response([_text_block("It is 65F in SF.")]),
            ]
        )
        second_claude = _claude([_response([_text_block("Tomorrow looks similar.")])])

        async def _scenario() -> list[Any]:
            first_runner: Runner = _runner(db_path, first_claude)
            session = await first_runner.session_service.create_session(
                app_name=APP_NAME, user_id=USER_ID
            )
            first_events = await _run_turn(
                first_runner, session.id, "What's the weather in SF?"
            )
            second_runner: Runner = _runner(db_path, second_claude)
            second_events = await _run_turn(second_runner, session.id, "And tomorrow?")
            return [first_events, second_events]

        first_events, second_events = asyncio.run(_scenario())

        assert first_events[-1].content.parts[-1].text == "It is 65F in SF."
        assert second_events[-1].content.parts[-1].text == "Tomorrow looks similar."

        # The tool result went back as a Claude tool_result on the same engine.
        second_call = first_claude._async_client.messages.create.call_args_list[1]
        list_first_messages: list[dict[str, Any]] = second_call.kwargs["messages"]
        assert list_first_messages[-1]["content"][0]["type"] == "tool_result"
        assert list_first_messages[-1]["content"][0]["tool_use_id"] == "toolu_1"

        # The new engine got the whole turn back from the stored session:
        # the thinking block with its signature, the tool call, its result.
        third_call = second_claude._async_client.messages.create.call_args_list[0]
        list_messages: list[dict[str, Any]] = third_call.kwargs["messages"]
        assert list_messages[0] == {
            "role": "user",
            "content": "What's the weather in SF?",
        }
        list_turn_blocks: list[dict[str, Any]] = list_messages[1]["content"]
        assert list_turn_blocks[0]["type"] == "thinking"
        assert list_turn_blocks[0]["signature"] == "sig-abc"
        assert list_turn_blocks[2]["type"] == "tool_use"
        assert list_turn_blocks[2]["id"] == "toolu_1"
        dict_result_block: dict[str, Any] = list_messages[2]["content"][0]
        assert dict_result_block["type"] == "tool_result"
        assert dict_result_block["tool_use_id"] == "toolu_1"
        assert json.loads(dict_result_block["content"]) == {
            "city": "SF",
            "temp_f": 65,
        }
        assert list_messages[-1]["content"] == "And tomorrow?"
        assert third_call.kwargs["system"].startswith("You report the weather.")


# ── Scripted completions client ────────────────────────────────────────────


class _ScriptedCompletions(AIBaseCompletions):
    """Returns scripted turns and records each call's arguments."""

    def __init__(
        self,
        turns: list[AITurnResult] | None = None,
        stream_events: list[AIConversationStreamEvent] | None = None,
        structured: AIStructuredOutputResult | None = None,
        error: Exception | None = None,
        model: str = "scripted-model",
        tag: str | None = None,
        family: str | None = None,
    ) -> None:
        super().__init__(model=model)
        # Marks the messages this engine shapes, for tests that check which
        # engine shaped them.
        self.dict_tag: dict[str, str] = {"engine": tag} if tag else {}
        # Read by engine_family_of; "gemini" also shapes messages as parts.
        self.str_family: str | None = family
        if family is not None:
            self.FALLBACK_ENGINE_FAMILY = family
        self.list_turns: list[AITurnResult] = list(turns or [])
        self.list_stream_events: list[AIConversationStreamEvent] = list(
            stream_events or []
        )
        self.structured: AIStructuredOutputResult | None = structured
        self.error: Exception | None = error
        self.list_calls: list[dict[str, Any]] = []

    @property
    def list_model_names(self) -> list[str]:
        return [str(self.model)]

    @property
    def max_context_tokens(self) -> int:
        return 100_000

    def send_prompt(self, prompt: str, **kwargs: Any) -> str:
        return ""

    def strict_schema_prompt(self, prompt, response_model, *args, **kwargs):
        raise NotImplementedError

    async def asend_conversation(self, system_prompt, messages, **kwargs):
        self.list_calls.append(
            {"system_prompt": system_prompt, "messages": messages, **kwargs}
        )
        if self.error is not None:
            raise self.error
        return self.list_turns.pop(0)

    async def asend_conversation_streaming(self, system_prompt, messages, **kwargs):
        self.list_calls.append(
            {"system_prompt": system_prompt, "messages": messages, **kwargs}
        )
        for event in self.list_stream_events:
            yield event

    async def asend_structured_output(self, prompt=None, **kwargs):
        self.list_calls.append(kwargs)
        return self.structured

    def extend_messages_with_turn(self, messages, turn):
        if self.str_family == "gemini":
            messages.append(
                {"role": "model", "parts": turn.raw_content, **self.dict_tag}
            )
            return messages
        messages.append(
            {"role": "assistant", "content": turn.raw_content, **self.dict_tag}
        )
        return messages

    def build_tool_result_message(self, *, tool_call_id, result, is_error=False):
        if self.str_family == "gemini":
            return {
                **self.dict_tag,
                "role": "user",
                "parts": [
                    {"functionResponse": {"name": tool_call_id, "response": result}}
                ],
            }
        return {
            **self.dict_tag,
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": tool_call_id,
                    "content": json.dumps(result),
                    "is_error": is_error,
                }
            ],
        }


def _turn(**kwargs: Any) -> AITurnResult:
    dict_fields: dict[str, Any] = {
        "finish_reason": AIFinishReason.COMPLETE,
        "raw_content": [{"type": "text", "text": kwargs.get("text") or ""}],
        "provider_engine": "claude",
        "model_name": "claude-opus-4-8",
    }
    dict_fields.update(kwargs)
    return AITurnResult(**dict_fields)


def _request(contents: list[types.Content], **config: Any) -> LlmRequest:
    return LlmRequest(
        model="ai-api-unified",
        contents=contents,
        config=types.GenerateContentConfig(**config),
    )


def _user(text: str) -> types.Content:
    return types.Content(role="user", parts=[types.Part(text=text)])


async def _collect(llm: UnifiedLlm, request: LlmRequest, stream: bool = False):
    return [
        response
        async for response in llm.generate_content_async(request, stream=stream)
    ]


class TestResponses:
    def test_turn_maps_text_tool_calls_usage_and_metadata(self):
        turn: AITurnResult = _turn(
            text="Checking.",
            thinking_text="I should call the tool.",
            tool_calls=[AIToolCall(id="toolu_9", name="lookup", input={"q": "x"})],
            finish_reason=AIFinishReason.TOOL_USE,
            usage=AITokenUsage(
                input_tokens=100,
                output_tokens=40,
                reasoning_tokens=15,
                cached_input_tokens=20,
                total_tokens=140,
            ),
            route_tier="hard",
        )
        client = _ScriptedCompletions(turns=[turn])
        list_responses = asyncio.run(
            _collect(UnifiedLlm(client=client), _request([_user("hi")]))
        )

        assert len(list_responses) == 1
        response = list_responses[0]
        list_parts = response.content.parts
        assert list_parts[0].thought is True
        assert list_parts[0].text == "I should call the tool."
        assert list_parts[1].text == "Checking."
        assert list_parts[2].function_call.id == "toolu_9"
        assert list_parts[2].function_call.args == {"q": "x"}
        # The replay token rides on the first part ADK always keeps.
        assert list_parts[0].thought_signature is None
        assert list_parts[1].thought_signature.startswith(REPLAY_SIGNATURE_PREFIX)
        assert response.finish_reason == types.FinishReason.STOP
        assert response.usage_metadata.prompt_token_count == 100
        assert response.usage_metadata.candidates_token_count == 25
        assert response.usage_metadata.thoughts_token_count == 15
        assert response.usage_metadata.cached_content_token_count == 20
        assert response.usage_metadata.total_token_count == 140
        assert response.model_version == "claude-opus-4-8"
        assert response.custom_metadata["ai_api_unified"] == {
            "provider_engine": "claude",
            "model_name": "claude-opus-4-8",
            "route_tier": "hard",
        }

    def test_streaming_yields_pieces_then_the_whole_turn(self):
        client = _ScriptedCompletions(
            stream_events=[
                AIConversationStreamEvent(thinking="Hmm."),
                AIConversationStreamEvent(text="Hello"),
                AIConversationStreamEvent(text=" there."),
                AIConversationStreamEvent(turn=_turn(text="Hello there.")),
            ]
        )
        list_responses = asyncio.run(
            _collect(UnifiedLlm(client=client), _request([_user("hi")]), stream=True)
        )

        assert [response.partial for response in list_responses] == [
            True,
            True,
            True,
            False,
        ]
        assert list_responses[0].content.parts[0].thought is True
        assert list_responses[1].content.parts[0].text == "Hello"
        assert list_responses[3].content.parts[0].text == "Hello there."

    @pytest.mark.parametrize(
        ("str_direction", "bool_streams"),
        [("input_output", False), ("output_only", False), ("input_only", True)],
    )
    def test_output_redaction_answers_in_one_response(
        self, str_direction, bool_streams
    ):
        """A stream cannot be redacted, so output redaction turns it off."""
        client = _ScriptedCompletions(
            turns=[_turn(text="Whole answer.")],
            stream_events=[AIConversationStreamEvent(turn=_turn(text="Streamed."))],
        )
        client.pii_middleware = Mock(bool_enabled=True, str_direction=str_direction)
        list_responses = asyncio.run(
            _collect(UnifiedLlm(client=client), _request([_user("hi")]), stream=True)
        )
        str_expected: str = "Streamed." if bool_streams else "Whole answer."
        assert list_responses[-1].content.parts[0].text == str_expected
        assert len(client.list_calls) == 1

    def test_pinned_model_answers_in_one_response_when_streaming(self):
        """The library refuses a model pin on a streamed turn."""
        client = _ScriptedCompletions(
            turns=[_turn(text="Pinned answer.")], model="claude-haiku-4-5"
        )
        llm = UnifiedLlm(client=client, model="ai-api-unified/claude:claude-haiku-4-5")
        list_responses = asyncio.run(
            _collect(llm, _request([_user("hi")]), stream=True)
        )

        assert [response.partial for response in list_responses] == [False]
        assert list_responses[0].content.parts[0].text == "Pinned answer."
        assert client.list_calls[0]["provider_options"] == {
            "model": "claude:claude-haiku-4-5"
        }

    def test_output_schema_without_tools_uses_structured_output(self):
        class Answer(BaseModel):
            city: str
            temp_f: int

        result = AIStructuredOutputResult(
            data={"city": "SF", "temp_f": 65},
            finish_reason=AIFinishReason.COMPLETE,
            raw_text='{"city":"SF","temp_f":65}',
        )
        client = _ScriptedCompletions(structured=result)
        request: LlmRequest = _request(
            [_user("weather?")], response_schema=Answer, temperature=0.2
        )
        list_responses = asyncio.run(_collect(UnifiedLlm(client=client), request))

        dict_call: dict[str, Any] = client.list_calls[0]
        assert dict_call["response_schema"]["properties"]["temp_f"]["type"] == (
            "integer"
        )
        assert dict_call["messages"] == [{"role": "user", "content": "weather?"}]
        assert dict_call["temperature"] == 0.2
        assert json.loads(list_responses[0].content.parts[0].text) == {
            "city": "SF",
            "temp_f": 65,
        }

    def test_provider_errors_reach_adk_unchanged(self):
        error = AiProviderRequestError(
            "every model failed",
            provider_engine="claude",
            fallback_reason=AiFallbackReason.UNAVAILABLE,
        )
        client = _ScriptedCompletions(error=error)
        with pytest.raises(AiProviderRequestError) as info:
            asyncio.run(_collect(UnifiedLlm(client=client), _request([_user("hi")])))
        assert info.value.fallback_reason is AiFallbackReason.UNAVAILABLE


class TestRequests:
    def test_settings_map_to_call_arguments(self):
        client = _ScriptedCompletions(
            turns=[_turn(text="ok")], model="claude-sonnet-4-5"
        )
        request: LlmRequest = _request(
            [_user("hi")],
            system_instruction="Be brief.",
            temperature=0.3,
            max_output_tokens=512,
            http_options=types.HttpOptions(timeout=30_000),
            thinking_config=types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.HIGH, include_thoughts=True
            ),
            tools=[
                types.Tool(
                    function_declarations=[
                        types.FunctionDeclaration(
                            name="lookup",
                            description="Look a thing up.",
                            parameters=types.Schema(
                                type=types.Type.OBJECT,
                                properties={"q": types.Schema(type=types.Type.STRING)},
                                required=["q"],
                            ),
                        ),
                        types.FunctionDeclaration(
                            name="save",
                            parameters_json_schema={
                                "type": "object",
                                "properties": {"note": {"type": "string"}},
                            },
                        ),
                    ]
                ),
                types.Tool(google_search=types.GoogleSearch()),
            ],
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(
                    mode=types.FunctionCallingConfigMode.ANY
                )
            ),
        )
        llm = UnifiedLlm(
            client=client,
            model="ai-api-unified/claude:claude-sonnet-4-5",
            provider_options={"retry_policy": "none"},
        )
        asyncio.run(_collect(llm, request))

        dict_call: dict[str, Any] = client.list_calls[0]
        assert dict_call["system_prompt"] == "Be brief."
        assert dict_call["temperature"] == 0.3
        assert dict_call["max_response_tokens"] == 512
        assert dict_call["request_timeout_seconds"] == 30.0
        assert dict_call["provider_options"] == {
            "retry_policy": "none",
            "thinking_level": "high",
            "include_thinking": True,
            "model": "claude:claude-sonnet-4-5",
        }
        assert [tool.name for tool in dict_call["tools"]] == ["lookup", "save"]
        assert dict_call["tools"][0].input_schema == {
            "type": "object",
            "properties": {"q": {"type": "string"}},
            "required": ["q"],
        }
        assert dict_call["tools"][1].input_schema["properties"] == {
            "note": {"type": "string"}
        }
        assert dict_call["tool_choice"] == AI_TOOL_CHOICE_ANY
        assert [tool.kind for tool in dict_call["builtin_tools"]] == ["web_search"]

    def test_history_from_before_the_switch_becomes_text(self):
        """A turn another model class wrote has no token; it is sent as text."""
        contents: list[types.Content] = [
            _user("Weather in SF?"),
            types.Content(
                role="model",
                parts=[
                    types.Part(
                        function_call=types.FunctionCall(
                            id="call_old", name="get_weather", args={"city": "SF"}
                        )
                    )
                ],
            ),
            types.Content(
                role="user",
                parts=[
                    types.Part(
                        function_response=types.FunctionResponse(
                            id="call_old",
                            name="get_weather",
                            response={"temp_f": 65},
                        )
                    )
                ],
            ),
            types.Content(role="model", parts=[types.Part(text="It is 65F.")]),
            _user("And tomorrow?"),
        ]
        client = _ScriptedCompletions()
        list_messages = call_input(client, contents, None).messages

        assert list_messages == [
            {"role": "user", "content": "Weather in SF?"},
            {
                "role": "assistant",
                "content": '[Called tool get_weather with arguments {"city": "SF"}]',
            },
            {"role": "user", "content": '[Tool get_weather returned {"temp_f": 65}]'},
            {"role": "assistant", "content": "It is 65F."},
            {"role": "user", "content": "And tomorrow?"},
        ]

    def test_tool_error_is_sent_as_a_failed_result(self):
        token: str = encode_turn_messages(
            [{"role": "assistant", "content": [{"type": "tool_use", "id": "t1"}]}]
        )
        contents: list[types.Content] = [
            _user("go"),
            types.Content(
                role="model",
                parts=[
                    types.Part(
                        function_call=types.FunctionCall(id="t1", name="x", args={}),
                        thought_signature=REPLAY_SIGNATURE_PREFIX + token.encode(),
                    )
                ],
            ),
            types.Content(
                role="user",
                parts=[
                    types.Part(
                        function_response=types.FunctionResponse(
                            id="t1", name="x", response={"error": "boom"}
                        )
                    )
                ],
            ),
        ]
        list_messages = call_input(_ScriptedCompletions(), contents, None).messages

        assert list_messages[1] == {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t1"}],
        }
        assert list_messages[2]["content"][0]["is_error"] is True

    def test_parallel_tool_results_merge_into_one_message(self):
        token: str = encode_turn_messages([{"role": "assistant", "content": []}])
        contents: list[types.Content] = [
            _user("go"),
            types.Content(
                role="model",
                parts=[
                    types.Part(
                        function_call=types.FunctionCall(id="a", name="x", args={}),
                        thought_signature=REPLAY_SIGNATURE_PREFIX + token.encode(),
                    ),
                    types.Part(
                        function_call=types.FunctionCall(id="b", name="x", args={})
                    ),
                ],
            ),
            types.Content(
                role="user",
                parts=[
                    types.Part(
                        function_response=types.FunctionResponse(
                            id=str_id, name="x", response={"ok": True}
                        )
                    )
                    for str_id in ("a", "b")
                ],
            ),
        ]
        list_messages = call_input(_ScriptedCompletions(), contents, None).messages

        assert len(list_messages) == 3
        assert [block["tool_use_id"] for block in list_messages[2]["content"]] == [
            "a",
            "b",
        ]

    def test_file_by_uri_is_refused(self):
        contents: list[types.Content] = [
            types.Content(
                role="user",
                parts=[
                    types.Part(
                        file_data=types.FileData(
                            file_uri="gs://bucket/a.pdf", mime_type="application/pdf"
                        )
                    )
                ],
            )
        ]
        with pytest.raises(ValueError, match="by URI"):
            call_input(_ScriptedCompletions(), contents, None)

    def test_unknown_tool_kind_is_refused(self):
        config = types.GenerateContentConfig(
            tools=[types.Tool(retrieval=types.Retrieval())]
        )
        with pytest.raises(ValueError, match="retrieval"):
            call_input(_ScriptedCompletions(), [_user("hi")], config)


def _function_tools(*names: str) -> types.Tool:
    return types.Tool(
        function_declarations=[types.FunctionDeclaration(name=name) for name in names]
    )


def _calling(mode: str, *names: str) -> types.ToolConfig:
    return types.ToolConfig(
        function_calling_config=types.FunctionCallingConfig(
            mode=types.FunctionCallingConfigMode[mode],
            allowed_function_names=list(names) or None,
        )
    )


class TestToolLimits:
    def test_mode_none_sends_no_function_tools(self):
        config = types.GenerateContentConfig(
            tools=[_function_tools("a", "b")], tool_config=_calling("NONE")
        )
        call = call_input(_ScriptedCompletions(), [_user("hi")], config)
        assert call.tools == []
        assert call.tool_choice is None

    @pytest.mark.parametrize(
        ("list_allowed", "list_sent", "str_choice"),
        [
            (["b", "c"], ["b", "c"], AI_TOOL_CHOICE_ANY),
            (["c"], ["c"], "c"),
            ([], ["a", "b", "c"], AI_TOOL_CHOICE_ANY),
        ],
    )
    def test_mode_any_sends_only_allowed_tools(
        self, list_allowed, list_sent, str_choice
    ):
        config = types.GenerateContentConfig(
            tools=[_function_tools("a", "b", "c")],
            tool_config=_calling("ANY", *list_allowed),
        )
        call = call_input(_ScriptedCompletions(), [_user("hi")], config)
        assert [tool.name for tool in call.tools] == list_sent
        assert call.tool_choice == str_choice

    def test_mode_auto_sends_only_allowed_tools(self):
        config = types.GenerateContentConfig(
            tools=[_function_tools("a", "b")], tool_config=_calling("AUTO", "b")
        )
        call = call_input(_ScriptedCompletions(), [_user("hi")], config)
        assert [tool.name for tool in call.tools] == ["b"]
        assert call.tool_choice is None


class TestBuiltinToolOptions:
    def test_search_and_maps_options_are_passed_on(self):
        config = types.GenerateContentConfig(
            tools=[
                types.Tool(
                    google_search=types.GoogleSearch(
                        time_range_filter=types.Interval(
                            start_time="2026-01-01T00:00:00Z",
                            end_time="2026-06-01T00:00:00Z",
                        ),
                        exclude_domains=["example.com"],
                    )
                ),
                types.Tool(google_maps=types.GoogleMaps(enable_widget=True)),
            ]
        )
        call = call_input(_ScriptedCompletions(), [_user("hi")], config)
        dict_by_kind = {tool.kind: tool.options for tool in call.builtin_tools}
        assert dict_by_kind["web_search"] == {
            "exclude_domains": ["example.com"],
            "time_range_filter": {
                "start_time": "2026-01-01T00:00:00Z",
                "end_time": "2026-06-01T00:00:00Z",
            },
        }
        assert dict_by_kind["maps"] == {"enable_widget": True}

    def test_unsupported_option_is_refused(self):
        config = types.GenerateContentConfig(
            tools=[
                types.Tool(
                    google_search_retrieval=types.GoogleSearchRetrieval(
                        dynamic_retrieval_config=types.DynamicRetrievalConfig(
                            dynamic_threshold=0.5
                        )
                    )
                )
            ]
        )
        with pytest.raises(ValueError, match="dynamic_retrieval_config"):
            call_input(_ScriptedCompletions(), [_user("hi")], config)

    def test_same_tool_twice_is_sent_once(self):
        config = types.GenerateContentConfig(
            tools=[
                types.Tool(google_search=types.GoogleSearch()),
                types.Tool(google_search_retrieval=types.GoogleSearchRetrieval()),
            ]
        )
        call = call_input(_ScriptedCompletions(), [_user("hi")], config)
        assert [tool.kind for tool in call.builtin_tools] == ["web_search"]

    def test_output_schema_with_only_builtin_tools_is_refused(self):
        client = _ScriptedCompletions()
        request: LlmRequest = _request(
            [_user("hi")],
            tools=[types.Tool(google_search=types.GoogleSearch())],
            response_json_schema={"type": "object", "properties": {}},
        )
        with pytest.raises(ValueError, match="built-in tools"):
            asyncio.run(_collect(UnifiedLlm(client=client), request))
        assert client.list_calls == []


class TestThinkingSettings:
    @pytest.mark.parametrize(
        ("int_budget", "str_level"),
        [
            (0, "off"),
            (512, "low"),
            (1024, "low"),
            (4096, "medium"),
            (16_384, "high"),
            (30_000, "max"),
        ],
    )
    def test_budget_becomes_a_level(self, int_budget, str_level):
        config = types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_budget=int_budget)
        )
        call = call_input(_ScriptedCompletions(), [_user("hi")], config)
        assert call.provider_options == {"thinking_level": str_level}

    def test_dynamic_budget_keeps_the_client_level(self):
        config = types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_budget=-1)
        )
        call = call_input(_ScriptedCompletions(), [_user("hi")], config)
        assert call.provider_options == {}

    def test_include_thoughts_false_overrides_the_model_option(self):
        client = _ScriptedCompletions(turns=[_turn(text="ok")])
        request: LlmRequest = _request(
            [_user("hi")],
            thinking_config=types.ThinkingConfig(include_thoughts=False),
        )
        llm = UnifiedLlm(client=client, provider_options={"include_thinking": True})
        asyncio.run(_collect(llm, request))
        assert client.list_calls[0]["provider_options"] == {"include_thinking": False}


def _tool_turn_contents(
    llm: UnifiedLlm, list_ids_kept: list[str] | None = None
) -> list[types.Content]:
    """Runs one tool turn, then returns the history with its results."""
    content_model: types.Content = asyncio.run(
        _collect(llm, _request([_user("Weather?")]))
    )[-1].content
    if list_ids_kept is not None:
        # ADK drops calls a stopped turn never answered.
        content_model.parts = [
            part
            for part in content_model.parts
            if part.function_call is None or part.function_call.id in list_ids_kept
        ]
    list_ids: list[str] = [
        part.function_call.id for part in content_model.parts if part.function_call
    ]
    content_results = types.Content(
        role="user",
        parts=[
            types.Part(
                function_response=types.FunctionResponse(
                    id=str_id, name="get_weather", response={"temp_c": 3}
                )
            )
            for str_id in list_ids
        ],
    )
    return [_user("Weather?"), content_model, content_results]


class TestReplayGuards:
    def test_trimmed_turn_is_sent_as_text(self):
        """A turn ADK removed calls from is not replayed with those calls."""
        turn: AITurnResult = _turn(
            text="Checking both.",
            tool_calls=[
                AIToolCall(id="toolu_a", name="get_weather", input={"city": "Oslo"}),
                AIToolCall(id="toolu_b", name="get_weather", input={"city": "Lima"}),
            ],
            finish_reason=AIFinishReason.TOOL_USE,
        )
        client = _ScriptedCompletions(turns=[turn, _turn(text="Done.")])
        llm = UnifiedLlm(client=client)
        contents = _tool_turn_contents(llm, list_ids_kept=["toolu_a"])
        asyncio.run(_collect(llm, _request(contents)))
        list_messages = client.list_calls[1]["messages"]
        assert list_messages[1]["role"] == "assistant"
        assert "toolu_b" not in json.dumps(list_messages)
        assert "[Tool get_weather returned" in list_messages[2]["content"]

    def test_untrimmed_turn_is_replayed(self):
        turn: AITurnResult = _turn(
            tool_calls=[AIToolCall(id="toolu_a", name="get_weather", input={})],
            finish_reason=AIFinishReason.TOOL_USE,
        )
        client = _ScriptedCompletions(turns=[turn, _turn(text="Done.")])
        llm = UnifiedLlm(client=client)
        asyncio.run(_collect(llm, _request(_tool_turn_contents(llm))))
        list_messages = client.list_calls[1]["messages"]
        assert list_messages[2]["content"][0]["tool_use_id"] == "toolu_a"

    def test_reused_id_without_a_token_does_not_match_an_earlier_turn(self):
        """Gemini reuses an id across turns; a tokenless turn stays text."""
        turn: AITurnResult = _turn(
            tool_calls=[AIToolCall(id="get_weather", name="get_weather", input={})],
            finish_reason=AIFinishReason.TOOL_USE,
        )
        client = _ScriptedCompletions(turns=[turn, _turn(text="Done.")])
        llm = UnifiedLlm(client=client)
        contents = _tool_turn_contents(llm)
        contents += [
            _user("And now?"),
            types.Content(
                role="model",
                parts=[
                    types.Part(
                        function_call=types.FunctionCall(
                            id="get_weather", name="get_weather", args={}
                        )
                    )
                ],
            ),
            types.Content(
                role="user",
                parts=[
                    types.Part(
                        function_response=types.FunctionResponse(
                            id="get_weather", name="get_weather", response={"t": 9}
                        )
                    )
                ],
            ),
        ]
        asyncio.run(_collect(llm, _request(contents)))
        list_messages = client.list_calls[1]["messages"]
        assert list_messages[-1] == {
            "role": "user",
            "content": '[Tool get_weather returned {"t": 9}]',
        }


class TestPinnedSingleClient:
    """A Gemini client pinned to Claude, whose pin falls back to Gemini."""

    @pytest.mark.parametrize(
        ("str_engine", "str_model", "list_raw", "str_tag"),
        [
            (
                "claude",
                "claude-x",
                [{"type": "tool_use", "id": "toolu_a", "name": "get_weather"}],
                "pinned",
            ),
            (
                "google-gemini",
                "scripted-model",
                [{"functionCall": {"name": "get_weather", "args": {}}}],
                "primary",
            ),
        ],
        ids=["pinned_model_served", "fallback_served"],
    )
    def test_history_takes_the_shapes_of_the_engine_that_served(
        self, str_engine, str_model, list_raw, str_tag
    ):
        pinned = _ScriptedCompletions(
            model="claude-x", tag="pinned", family="anthropic"
        )
        primary = _ScriptedCompletions(
            turns=[
                _turn(
                    tool_calls=[AIToolCall(id="toolu_a", name="get_weather", input={})],
                    finish_reason=AIFinishReason.TOOL_USE,
                    provider_engine=str_engine,
                    model_name=str_model,
                    raw_content=list_raw,
                ),
                _turn(text="Done."),
            ],
            tag="primary",
            family="gemini",
        )
        primary._configure_model_pins(
            candidate=AIFallbackCandidate(
                engine="google-gemini", model="scripted-model"
            ),
            client_builder=lambda candidate: pinned,
            fallback_on=DEFAULT_FALLBACK_REASONS,
            cooldown=False,
        )
        llm = UnifiedLlm(client=primary, model="ai-api-unified/claude:claude-x")
        asyncio.run(_collect(llm, _request(_tool_turn_contents(llm))))
        list_messages = primary.list_calls[1]["messages"]
        assert list_messages[1]["engine"] == str_tag
        assert list_messages[2]["engine"] == str_tag


class TestToolCallIds:
    @pytest.mark.parametrize(
        ("list_provider", "list_adk"),
        [
            (["toolu_1", "toolu_2"], ["toolu_1", "toolu_2"]),
            (["get_weather", "get_weather"], ["get_weather#1", "get_weather#2"]),
            (["a", "b", "a"], ["a#1", "b", "a#2"]),
            ([], []),
        ],
    )
    def test_ids_are_unique_and_map_back(self, list_provider, list_adk):
        assert adk_call_ids(list_provider) == list_adk
        dict_back: dict[str, str] = provider_call_ids(list_adk)
        assert [dict_back[str_id] for str_id in list_adk] == list_provider

    def test_lone_numbered_id_is_its_own_provider_id(self):
        assert provider_call_ids(["call#1", "other"]) == {
            "call#1": "call#1",
            "other": "other",
        }

    def test_parallel_calls_to_one_gemini_function_round_trip(self):
        """Gemini's id is the function name; two calls must stay apart."""
        turn: AITurnResult = _turn(
            tool_calls=[
                AIToolCall(id="get_weather", name="get_weather", input={"city": c})
                for c in ("Oslo", "Lima")
            ],
            finish_reason=AIFinishReason.TOOL_USE,
        )
        client = _ScriptedCompletions(turns=[turn, _turn(text="Done.")])
        llm = UnifiedLlm(client=client)
        list_first = asyncio.run(_collect(llm, _request([_user("Weather?")])))
        content_model: types.Content = list_first[-1].content
        list_ids: list[str] = [
            part.function_call.id for part in content_model.parts if part.function_call
        ]
        assert list_ids == ["get_weather#1", "get_weather#2"]

        content_results = types.Content(
            role="user",
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id=str_id, name="get_weather", response={"temp_c": n}
                    )
                )
                for str_id, n in zip(list_ids, (3, 21), strict=True)
            ],
        )
        asyncio.run(
            _collect(
                llm,
                _request([_user("Weather?"), content_model, content_results]),
            )
        )
        list_results = client.list_calls[1]["messages"][-1]["content"]
        assert [block["tool_use_id"] for block in list_results] == [
            "get_weather",
            "get_weather",
        ]
        assert [json.loads(block["content"]) for block in list_results] == [
            {"temp_c": 3},
            {"temp_c": 21},
        ]


class TestRegistry:
    def test_model_strings_build_the_class(self):
        assert LLMRegistry.resolve("ai-api-unified") is UnifiedLlm
        agent = LlmAgent(name="pinned", model="ai-api-unified/claude:claude-sonnet-4-5")
        llm = agent.canonical_model
        assert isinstance(llm, UnifiedLlm)
        assert llm.model == "ai-api-unified/claude:claude-sonnet-4-5"


class TestReplayToken:
    def test_bytes_survive_the_round_trip(self):
        """Bedrock's encrypted reasoning is bytes, and must come back as is."""
        list_messages = [
            {
                "role": "assistant",
                "content": [
                    {"reasoningContent": {"redactedContent": b"\x00\xffabcd"}},
                    {"text": "Done."},
                ],
            }
        ]
        str_token: str | None = encode_turn_messages(list_messages)
        assert str_token is not None and str_token.startswith("v3.")
        assert decode_turn_messages(str_token) == list_messages

    def test_round_trip(self):
        list_messages = [{"role": "assistant", "content": [{"type": "text"}]}]
        str_token: str | None = encode_turn_messages(list_messages)
        assert str_token is not None and str_token.startswith("v2.")
        assert decode_turn_messages(str_token) == list_messages

    def test_look_alike_objects_survive_beside_bytes(self):
        """Message objects shaped like the v3 tags come back unchanged."""
        list_messages = [
            {
                "role": "assistant",
                "content": [
                    {"reasoningContent": {"redactedContent": b"abcd"}},
                    {"toolUse": {"input": {"__bytes__": "YWJjZA=="}}},
                    {"toolUse": {"input": {"__literal__": {"__bytes__": "x"}}}},
                ],
            }
        ]
        assert decode_turn_messages(encode_turn_messages(list_messages)) == (
            list_messages
        )

    def test_v2_reads_look_alike_objects_as_plain_json(self):
        """A v2 token, as ai-api-unified-http writes it, is never untagged."""
        list_messages = [{"role": "user", "content": {"__bytes__": "not base64!"}}]
        str_token: str = "v2." + base64.urlsafe_b64encode(
            json.dumps({"messages": list_messages}).encode("utf-8")
        ).decode("ascii")
        assert decode_turn_messages(str_token) == list_messages

    def test_unencodable_turn_has_no_token(self, caplog):
        client = _ScriptedCompletions()
        turn: AITurnResult = _turn(raw_content=[{"type": "text", "value": object()}])
        with caplog.at_level("WARNING"):
            assert turn_replay_token(client, turn) is None
        assert "No replay token" in caplog.text

    def test_empty_turn_has_no_token(self):
        assert encode_turn_messages([]) is None

    @pytest.mark.parametrize("token", ["v9.abc", "nodot", "v2.!!!", "v2.e30="])
    def test_bad_tokens_raise(self, token):
        with pytest.raises(AIConversationReplayError):
            decode_turn_messages(token)

    def test_unreadable_token_falls_back_to_text(self):
        contents: list[types.Content] = [
            _user("hi"),
            types.Content(
                role="model",
                parts=[
                    types.Part(
                        text="Hello.",
                        thought_signature=REPLAY_SIGNATURE_PREFIX + b"v2.!!!",
                    )
                ],
            ),
            _user("again"),
        ]
        list_messages = call_input(_ScriptedCompletions(), contents, None).messages
        assert list_messages[1] == {"role": "assistant", "content": "Hello."}


class TestClientBuild:
    """UnifiedLlm builds its client off the event loop and shares it per loop."""

    @pytest.fixture(autouse=True)
    def _fresh_shared_clients(self):
        unified_llm_module._clear_shared_clients()
        yield
        unified_llm_module._clear_shared_clients()

    @staticmethod
    def _factory(list_threads: list[int] | None = None) -> Mock:
        """A get_ai_completions_client stand-in that records its thread."""

        def _build(**kwargs: Any) -> AIBaseCompletions:
            if list_threads is not None:
                list_threads.append(threading.get_ident())
            return _ScriptedCompletions([_turn(text="hi")] * 10)

        return Mock(side_effect=_build)

    def test_build_runs_on_a_worker_thread(self):
        list_threads: list[int] = []
        factory = self._factory(list_threads)

        async def _scenario() -> int:
            await _collect(UnifiedLlm(), _request([_user("hi")]))
            return threading.get_ident()

        with patch.object(
            unified_llm_module.AIFactory, "get_ai_completions_client", factory
        ):
            int_loop_thread = asyncio.run(_scenario())
        assert list_threads and list_threads[0] != int_loop_thread

    def test_instances_on_one_loop_share_one_build(self):
        factory = self._factory()

        async def _scenario() -> None:
            for _ in range(3):
                await _collect(UnifiedLlm(), _request([_user("hi")]))

        with patch.object(
            unified_llm_module.AIFactory, "get_ai_completions_client", factory
        ):
            asyncio.run(_scenario())
        assert factory.call_count == 1

    def test_concurrent_first_calls_build_once(self):
        factory = self._factory()

        async def _scenario() -> None:
            llm = UnifiedLlm()
            await asyncio.gather(
                *(
                    _collect(each, _request([_user("hi")]))
                    for each in [llm, llm, UnifiedLlm()]
                )
            )

        with patch.object(
            unified_llm_module.AIFactory, "get_ai_completions_client", factory
        ):
            asyncio.run(_scenario())
        assert factory.call_count == 1

    def test_different_options_build_separately(self):
        factory = self._factory()

        async def _scenario() -> None:
            await _collect(UnifiedLlm(), _request([_user("hi")]))
            await _collect(
                UnifiedLlm(factory_options={"completions_engine": "anthropic"}),
                _request([_user("hi")]),
            )

        with patch.object(
            unified_llm_module.AIFactory, "get_ai_completions_client", factory
        ):
            asyncio.run(_scenario())
        assert factory.call_count == 2

    def test_options_that_are_not_json_are_not_shared(self):
        factory = self._factory()
        object_option = object()

        async def _scenario() -> None:
            for _ in range(2):
                await _collect(
                    UnifiedLlm(factory_options={"config": object_option}),
                    _request([_user("hi")]),
                )

        with patch.object(
            unified_llm_module.AIFactory, "get_ai_completions_client", factory
        ):
            asyncio.run(_scenario())
        assert factory.call_count == 2

    def test_each_loop_builds_its_own_and_closed_loops_are_dropped(self):
        factory = self._factory()

        async def _scenario() -> None:
            await _collect(UnifiedLlm(), _request([_user("hi")]))

        with patch.object(
            unified_llm_module.AIFactory, "get_ai_completions_client", factory
        ):
            asyncio.run(_scenario())
            asyncio.run(_scenario())
        assert factory.call_count == 2
        # The second build dropped the first loop, which asyncio.run closed.
        assert len(unified_llm_module._dict_shared_clients) == 1

    def test_a_changed_models_config_rebuilds(self):
        factory = self._factory()
        list_configs: list[object] = [object(), object()]
        int_calls = [0]

        def _config(self_settings: Any) -> object:
            # The first two lookups see the first file, then it changes.
            config = list_configs[0 if int_calls[0] < 2 else 1]
            int_calls[0] += 1
            return config

        async def _scenario() -> None:
            for _ in range(3):
                await _collect(UnifiedLlm(), _request([_user("hi")]))

        with (
            patch.object(
                unified_llm_module.AIFactory, "get_ai_completions_client", factory
            ),
            patch.object(unified_llm_module.EnvSettings, "get_models_config", _config),
        ):
            asyncio.run(_scenario())
        assert factory.call_count == 2
        # The stale client went when its replacement was built.
        assert len(next(iter(unified_llm_module._dict_shared_clients.values()))) == 1

    def test_a_supplied_client_builds_nothing(self):
        factory = self._factory()
        client = _ScriptedCompletions([_turn(text="hi")])
        with patch.object(
            unified_llm_module.AIFactory, "get_ai_completions_client", factory
        ):
            asyncio.run(_collect(UnifiedLlm(client=client), _request([_user("hi")])))
        assert factory.call_count == 0

    def test_pinned_shaping_runs_on_a_worker_thread(self):
        list_threads: list[int] = []
        client = _ScriptedCompletions([_turn(text="hi")])

        def _shape(
            client_in: AIBaseCompletions, str_pin: str | None
        ) -> AIBaseCompletions:
            list_threads.append(threading.get_ident())
            return client_in

        async def _scenario() -> int:
            llm = UnifiedLlm(
                client=client, model="ai-api-unified/claude:claude-haiku-4-5"
            )
            await _collect(llm, _request([_user("hi")]))
            return threading.get_ident()

        with patch.object(UnifiedLlm, "_shape_client", staticmethod(_shape)):
            int_loop_thread = asyncio.run(_scenario())
        assert list_threads and list_threads[0] != int_loop_thread
