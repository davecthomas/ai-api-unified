# test_conversation_streaming_engines.py
"""
Mocked tests for the native conversation streams of openai (Chat
Completions), openai-responses, google-gemini, and bedrock.

Every engine runs the same checks: pieces arrive one by one, the streamed
turn equals the blocking turn for the same content, and a stream that ends
early or cuts a tool call off is refused. The classes after them cover what
only one provider does.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest

from ai_api_unified import (
    AiFallbackReason,
    AIFinishReason,
    AiProviderRequestError,
    AITool,
    AITurnResult,
)
from ai_api_unified.completions import ai_conversation_stream
from ai_api_unified import request_cost_scope

openai = pytest.importorskip("openai")
pytest.importorskip("boto3")
pytest.importorskip("google.genai")

import httpx  # noqa: E402
from botocore.exceptions import ClientError, EventStreamError  # noqa: E402
from google.genai import types as genai_types  # noqa: E402
from google.genai.errors import ServerError  # noqa: E402
from openai.types.chat import ChatCompletion, ChatCompletionChunk  # noqa: E402
from openai.types.responses import Response  # noqa: E402
from urllib3.exceptions import ProtocolError, ReadTimeoutError  # noqa: E402

from ai_api_unified.completions.ai_bedrock_completions import (  # noqa: E402
    AiBedrockCompletions,
)
from ai_api_unified.completions.ai_google_gemini_completions import (  # noqa: E402
    GoogleGeminiCompletions,
)
from ai_api_unified.completions.ai_google_gemini_streams import (  # noqa: E402
    GeminiStreamCancelled,
    GeminiStreamInterrupter,
    install_stream_hooks,
    read_with_interrupter,
)
from ai_api_unified.completions.ai_openai_completions import (  # noqa: E402
    AiOpenAICompletions,
)
from ai_api_unified.completions.ai_openai_responses_completions import (  # noqa: E402
    AiOpenAIResponsesCompletions,
)

MESSAGES: list[dict[str, Any]] = [{"role": "user", "content": "Weather in Paris?"}]
TOOL: AITool = AITool(
    name="get_weather",
    description="Current weather for a city.",
    input_schema={"type": "object", "properties": {"city": {"type": "string"}}},
)
# What the turn builders set per call, so no two turns share it.
SET_PER_CALL_FIELDS: set[str] = {"cost", "request_id", "elapsed_ms", "timing"}


class _SdkStream:
    """A provider stream: yields its events, raises any exception among them."""

    def __init__(self, list_events: list[Any]) -> None:
        self._iterator: Iterator[Any] = iter(list_events)
        self.int_closed: int = 0

    def __iter__(self) -> "_SdkStream":
        return self

    def __next__(self) -> Any:
        event: Any = next(self._iterator)
        if isinstance(event, Exception):
            raise event
        return event

    def close(self) -> None:
        self.int_closed += 1


# ── Provider payloads ───────────────────────────────────────────────────────


def _chunk(
    delta: dict[str, Any] | None = None,
    finish: str | None = None,
    usage: dict[str, int] | None = None,
    index: int = 0,
) -> Any:
    return ChatCompletionChunk.model_validate(
        {
            "id": "c",
            "created": 1,
            "model": "m",
            "object": "chat.completion.chunk",
            "choices": (
                []
                if delta is None
                else [{"index": index, "delta": delta, "finish_reason": finish}]
            ),
            "usage": usage,
        }
    )


def _call_piece(index: int | None, **fields: Any) -> dict[str, Any]:
    dict_function: dict[str, Any] = {
        key: fields.pop(key) for key in ("name", "arguments") if key in fields
    }
    return {"index": index, **fields, "function": dict_function}


CHAT_USAGE: dict[str, int] = {
    "prompt_tokens": 20,
    "completion_tokens": 42,
    "total_tokens": 62,
}


def _chat_events(
    str_arguments_end: str = '"Paris"}', finish: str = "tool_calls"
) -> list[Any]:
    return [
        _chunk({"role": "assistant", "content": "", "reasoning_content": "Let me"}),
        _chunk({"reasoning_content": " check."}),
        _chunk({"content": "It is "}),
        _chunk({"content": "sunny."}),
        _chunk(
            {
                "tool_calls": [
                    _call_piece(
                        0, id="t1", type="function", name="get_weather", arguments=""
                    )
                ]
            }
        ),
        _chunk({"tool_calls": [_call_piece(0, arguments='{"city": ')]}),
        _chunk({"tool_calls": [_call_piece(0, arguments=str_arguments_end)]}),
        _chunk({}, finish),
        _chunk(usage=CHAT_USAGE),
    ]


def _chat_response() -> Any:
    return ChatCompletion.model_validate(
        {
            "id": "c",
            "created": 1,
            "model": "m",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "It is sunny.",
                        "reasoning_content": "Let me check.",
                        "tool_calls": [
                            {
                                "id": "t1",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"city": "Paris"}',
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": CHAT_USAGE,
        }
    )


def _response(
    str_arguments: str = '{"city": "Paris"}',
    status: str = "completed",
    error: dict[str, str] | None = None,
) -> Any:
    return Response.model_validate(
        {
            "id": "r",
            "created_at": 1,
            "model": "m",
            "object": "response",
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "status": status,
            "error": error,
            "incomplete_details": (
                {"reason": "max_output_tokens"} if status == "incomplete" else None
            ),
            "output": [
                {
                    "id": "rs",
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "Let me check."}],
                },
                {
                    "id": "msg",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "It is sunny.",
                            "annotations": [],
                        }
                    ],
                },
                {
                    "id": "fc",
                    "type": "function_call",
                    "call_id": "t1",
                    "name": "get_weather",
                    "arguments": str_arguments,
                },
            ],
            "usage": {
                "input_tokens": 20,
                "output_tokens": 42,
                "total_tokens": 62,
                "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0},
            },
        }
    )


def _event(str_type: str, **fields: Any) -> SimpleNamespace:
    return SimpleNamespace(type=str_type, **fields)


def _responses_events(final: Any = None) -> list[Any]:
    final = final or _event("response.completed", response=_response())
    str_summary: str = "response.reasoning_summary_text.delta"
    return [
        _event("response.created"),
        _event(str_summary, delta="Let me", item_id="rs", summary_index=0),
        _event(str_summary, delta=" check.", item_id="rs", summary_index=0),
        _event("response.output_text.delta", delta="It is "),
        _event("response.output_text.delta", delta="sunny."),
        _event("response.function_call_arguments.delta", delta='{"city"'),
        final,
    ]


def _gemini(*parts: dict[str, Any], finish: str | None = None, **candidate: Any) -> Any:
    return genai_types.GenerateContentResponse.model_validate(
        {
            "candidates": [
                {
                    "content": {"role": "model", "parts": list(parts)},
                    "finish_reason": finish,
                    **candidate,
                }
            ],
            "usage_metadata": {
                "prompt_token_count": 20,
                "candidates_token_count": 42,
                "total_token_count": 62,
            },
        }
    )


GEMINI_CALL: dict[str, Any] = {
    "function_call": {"id": "t1", "name": "get_weather", "args": {"city": "Paris"}},
    "thought_signature": b"sig",
}


def _gemini_events(finish: str = "STOP") -> list[Any]:
    return [
        _gemini({"text": "Let me", "thought": True}),
        _gemini({"text": " check.", "thought": True}),
        _gemini({"text": "It is "}),
        _gemini({"text": "sunny."}),
        _gemini(GEMINI_CALL),
        # The last chunk often carries an empty text part.
        _gemini(*([] if finish == "MAX_TOKENS" else [{"text": ""}]), finish=finish),
    ]


def _gemini_response() -> Any:
    return _gemini(
        {"text": "Let me check.", "thought": True},
        {"text": "It is sunny."},
        GEMINI_CALL,
        finish="STOP",
    )


def _delta(index: int, **delta: Any) -> dict[str, Any]:
    return {"contentBlockDelta": {"contentBlockIndex": index, "delta": delta}}


def _start(index: int, **start: Any) -> dict[str, Any]:
    return {"contentBlockStart": {"contentBlockIndex": index, "start": start}}


def _stop(index: int) -> dict[str, Any]:
    return {"contentBlockStop": {"contentBlockIndex": index}}


BEDROCK_USAGE: dict[str, int] = {
    "inputTokens": 20,
    "outputTokens": 42,
    "totalTokens": 62,
}


def _bedrock_events(
    str_input_end: str = '"Paris"}', stop: str = "tool_use"
) -> list[Any]:
    return [
        {"messageStart": {"role": "assistant"}},
        _delta(0, reasoningContent={"text": "Let me"}),
        _delta(0, reasoningContent={"text": " check."}),
        _delta(0, reasoningContent={"signature": "sig"}),
        _stop(0),
        _delta(1, text="It is "),
        _delta(1, text="sunny."),
        _stop(1),
        _start(2, toolUse={"toolUseId": "t1", "name": "get_weather"}),
        _delta(2, toolUse={"input": '{"city": '}),
        _delta(2, toolUse={"input": str_input_end}),
        _stop(2),
        {"messageStop": {"stopReason": stop}},
        {"metadata": {"usage": BEDROCK_USAGE}},
    ]


def _converse(*blocks: dict[str, Any], stop: str = "end_turn") -> dict[str, Any]:
    return {
        "output": {"message": {"role": "assistant", "content": list(blocks)}},
        "stopReason": stop,
        "usage": BEDROCK_USAGE,
    }


def _bedrock_response() -> dict[str, Any]:
    return _converse(
        {
            "reasoningContent": {
                "reasoningText": {"text": "Let me check.", "signature": "sig"}
            }
        },
        {"text": "It is sunny."},
        {
            "toolUse": {
                "toolUseId": "t1",
                "name": "get_weather",
                "input": {"city": "Paris"},
            }
        },
        stop="tool_use",
    )


# ── Engines ─────────────────────────────────────────────────────────────────


def _openai_client(cls: type, model: str = "gpt-5.4-mini") -> Any:
    with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
        client: Any = cls(model=model)
    client.client = Mock()
    client.client.with_options.return_value = client.client
    return client


def _gemini_client() -> Any:
    with patch.object(
        GoogleGeminiCompletions,
        "_initialize_client",
        lambda self: setattr(self, "client", Mock()),
    ):
        client: Any = GoogleGeminiCompletions(model="gemini-3.6-flash")
    client.initial_delay = 0.0
    client.max_jitter = 0.0
    return client


def _bedrock_client() -> Any:
    with patch("ai_api_unified.ai_bedrock_base.boto3"):
        client: Any = AiBedrockCompletions(model="us.amazon.nova-2-lite-v1:0")
    client.client = Mock()
    client.backoff_delays = [0.0]
    client._sleep_with_backoff = lambda base_delay: None
    return client


def _openai_error() -> Exception:
    request: httpx.Request = httpx.Request("POST", "https://provider.test")
    return openai.RateLimitError(
        "slow down",
        response=httpx.Response(429, request=request),
        body={"code": "rate_limit_exceeded"},
    )


@dataclass
class _Engine:
    """What the shared checks need to know about one engine."""

    make: Callable[[], Any]
    # The provider's streaming and blocking calls, on the mocked client.
    stream_call: Callable[[Any], Mock]
    blocking_call: Callable[[Any], Mock]
    events: Callable[[], list[Any]]
    response: Callable[[], Any]
    # The turn was cut off while writing the tool call.
    cut_off: Callable[[], list[Any]]
    # How many of `events` arrive before the provider ends the turn.
    int_before_end: int
    open_error: Callable[[], Exception]
    open_reason: AiFallbackReason

    def prepare(self, list_events: list[Any]) -> tuple[Any, _SdkStream]:
        """A client whose next streamed turn sends these events."""
        client: Any = self.make()
        sdk_stream: _SdkStream = _SdkStream(list_events)
        self.stream_call(client).return_value = (
            {"stream": sdk_stream}
            if isinstance(client, AiBedrockCompletions)
            else sdk_stream
        )
        return client, sdk_stream


ENGINES: dict[str, _Engine] = {
    "openai": _Engine(
        make=lambda: _openai_client(AiOpenAICompletions),
        stream_call=lambda client: client.client.chat.completions.create,
        blocking_call=lambda client: client.client.chat.completions.create,
        events=_chat_events,
        response=_chat_response,
        cut_off=lambda: _chat_events("", "length"),
        int_before_end=7,
        open_error=_openai_error,
        open_reason=AiFallbackReason.RATE_LIMITED,
    ),
    "openai-responses": _Engine(
        make=lambda: _openai_client(AiOpenAIResponsesCompletions),
        stream_call=lambda client: client.client.responses.create,
        blocking_call=lambda client: client.client.responses.create,
        events=_responses_events,
        response=_response,
        cut_off=lambda: _responses_events(
            _event("response.incomplete", response=_response('{"city": ', "incomplete"))
        ),
        int_before_end=6,
        open_error=_openai_error,
        open_reason=AiFallbackReason.RATE_LIMITED,
    ),
    "google-gemini": _Engine(
        make=_gemini_client,
        stream_call=lambda client: client.client.models.generate_content_stream,
        blocking_call=lambda client: client.client.models.generate_content,
        events=_gemini_events,
        response=_gemini_response,
        cut_off=lambda: _gemini_events("MAX_TOKENS"),
        int_before_end=5,
        open_error=lambda: ServerError(503, {"error": {"message": "busy"}}),
        open_reason=AiFallbackReason.UNAVAILABLE,
    ),
    "bedrock": _Engine(
        make=_bedrock_client,
        stream_call=lambda client: client.client.converse_stream,
        blocking_call=lambda client: client.client.converse,
        events=_bedrock_events,
        response=_bedrock_response,
        cut_off=lambda: _bedrock_events("", "max_tokens"),
        int_before_end=12,
        open_error=lambda: ClientError(
            {
                "Error": {"Code": "ValidationException", "Message": "bad"},
                "ResponseMetadata": {"HTTPStatusCode": 400},
            },
            "ConverseStream",
        ),
        open_reason=None,  # type: ignore[arg-type]
    ),
}


@pytest.fixture(params=list(ENGINES))
def engine(request: pytest.FixtureRequest) -> _Engine:
    return ENGINES[request.param]


def _stream(client: Any, **kwargs: Any) -> Iterator[Any]:
    return client.send_conversation_streaming("s", MESSAGES, tools=[TOOL], **kwargs)


def _turn(client: Any, **kwargs: Any) -> AITurnResult:
    turn: AITurnResult | None = list(_stream(client, **kwargs))[-1].turn
    assert turn is not None
    return turn


def _refused(client: Any) -> tuple[AiProviderRequestError, list[Any]]:
    """The error a stream ends with, and the events that came before it."""
    list_events: list[Any] = []
    with pytest.raises(AiProviderRequestError) as raised:
        for event in _stream(client):
            list_events.append(event)
    assert all(event.turn is None for event in list_events)
    return raised.value, list_events


class TestEveryEngine:
    def test_pieces_arrive_as_written_and_the_turn_last(self, engine: _Engine) -> None:
        client, sdk_stream = engine.prepare(engine.events())
        events = list(_stream(client))
        assert [(e.thinking, e.text) for e in events[:-1]] == [
            ("Let me", None),
            (" check.", None),
            (None, "It is "),
            (None, "sunny."),
        ]
        turn = events[-1].turn
        assert turn.text == "It is sunny."
        assert turn.thinking_text == "Let me check."
        assert turn.finish_reason == AIFinishReason.TOOL_USE
        # The call's id is checked against the blocking turn below; Gemini's
        # engine uses the tool's name.
        assert [(c.name, c.input) for c in turn.tool_calls] == [
            ("get_weather", {"city": "Paris"})
        ]
        assert (turn.usage.input_tokens, turn.usage.output_tokens) == (20, 42)
        assert sdk_stream.int_closed == 1

    def test_the_turn_equals_the_blocking_one(self, engine: _Engine) -> None:
        client, _ = engine.prepare(engine.events())
        streamed = _turn(client)
        blocking_client = engine.make()
        engine.blocking_call(blocking_client).return_value = engine.response()
        blocking = blocking_client.send_conversation("s", MESSAGES, tools=[TOOL])
        assert streamed.model_dump(exclude=SET_PER_CALL_FIELDS) == blocking.model_dump(
            exclude=SET_PER_CALL_FIELDS
        )
        # Both replay the same history.
        list_streamed: list[Any] = list(MESSAGES)
        list_blocking: list[Any] = list(MESSAGES)
        client.extend_messages_with_turn(list_streamed, streamed)
        blocking_client.extend_messages_with_turn(list_blocking, blocking)
        assert list_streamed == list_blocking

    def test_both_calls_send_the_same_request(self, engine: _Engine) -> None:
        client, _ = engine.prepare(engine.events())
        _turn(client)
        dict_streamed = dict(engine.stream_call(client).call_args.kwargs)
        dict_streamed.pop("stream", None)
        dict_streamed.pop("stream_options", None)
        blocking_client = engine.make()
        engine.blocking_call(blocking_client).return_value = engine.response()
        blocking_client.send_conversation("s", MESSAGES, tools=[TOOL])
        assert dict_streamed == engine.blocking_call(blocking_client).call_args.kwargs

    def test_the_async_twin_streams_too(self, engine: _Engine) -> None:
        client, _ = engine.prepare(engine.events())

        async def _collect() -> list[Any]:
            return [
                event
                async for event in client.asend_conversation_streaming(
                    "s", MESSAGES, tools=[TOOL]
                )
            ]

        events = asyncio.run(_collect())
        assert [e.text for e in events if e.text] == ["It is ", "sunny."]
        assert events[-1].turn.tool_calls[0].input == {"city": "Paris"}

    def test_an_early_end_is_refused(self, engine: _Engine) -> None:
        client, sdk_stream = engine.prepare(engine.events()[: engine.int_before_end])
        error, events = _refused(client)
        assert "the turn is incomplete" in str(error)
        assert error.fallback_reason is None
        assert [e.text for e in events if e.text] == ["It is ", "sunny."]
        assert sdk_stream.int_closed == 1

    def test_a_cut_off_tool_call_is_refused_and_still_billed(
        self, engine: _Engine
    ) -> None:
        client, _ = engine.prepare(engine.cut_off())
        with request_cost_scope("unit") as scope:
            error, _ = _refused(client)
        assert "get_weather (t1)" in str(error)
        assert "max_response_tokens" in str(error)
        assert error.fallback_reason is None
        assert [(c.input_tokens, c.output_tokens) for c in scope.report.calls] == [
            (20, 42)
        ]

    def test_a_refused_turn_reports_a_failed_billed_request(
        self, engine: _Engine
    ) -> None:
        # With no cost scope of the caller's own.
        client, _ = engine.prepare(engine.cut_off())
        error, _ = _refused(client)
        assert client.last_request_cost.status == "error"
        assert client.last_request_cost.billed_calls == 1
        assert error.cost is client.last_request_cost

    def test_an_error_opening_the_stream_is_typed(self, engine: _Engine) -> None:
        client = engine.make()
        engine.stream_call(client).side_effect = engine.open_error()
        error, events = _refused(client)
        assert error.fallback_reason == engine.open_reason
        assert error.status_code in (400, 429, 503)
        assert events == []

    def test_stopping_early_closes_the_stream(self, engine: _Engine) -> None:
        client, sdk_stream = engine.prepare(engine.events())
        stream = _stream(client)
        next(stream)
        stream.close()  # type: ignore[attr-defined]
        assert sdk_stream.int_closed == 1

    def test_the_interrupter_is_disarmed_when_the_turn_ends(
        self, engine: _Engine
    ) -> None:
        # Once the provider ends the turn, the SDK may hand the connection to
        # another request, which a late cancel must not cut.
        client, _ = engine.prepare(engine.events())
        list_seen: list[Any] = []
        real = ai_conversation_stream.OpenTurnStream

        def _opened(**fields: Any) -> Any:
            fields["interrupter"] = Mock()
            list_seen.append(fields["interrupter"])
            return real(**fields)

        module: str = type(client).__module__
        if isinstance(client, AiOpenAIResponsesCompletions):
            module = AiOpenAICompletions.__module__
        with patch(f"{module}.OpenTurnStream", _opened):
            stream = _stream(client)
            # Loop up to the last text piece.
            for event in stream:
                if event.text == "sunny.":
                    break
            list_seen[0].mark_closed.assert_not_called()
            list(stream)
        list_seen[0].mark_closed.assert_called()


# ── Chat Completions ────────────────────────────────────────────────────────


def _chat(list_events: list[Any]) -> Any:
    return ENGINES["openai"].prepare(list_events)[0]


class TestChat:
    def test_usage_is_asked_for_and_the_callers_options_are_kept(self) -> None:
        client = _chat(_chat_events())
        _turn(
            client,
            provider_options={"stream_options": {"include_obfuscation": False}},
        )
        kwargs = client.client.chat.completions.create.call_args.kwargs
        assert kwargs["stream"] is True
        assert kwargs["stream_options"] == {
            "include_obfuscation": False,
            "include_usage": True,
        }

    def test_parallel_calls_are_joined_by_index(self) -> None:
        client = _chat(
            [
                _chunk({"tool_calls": [_call_piece(0, id="a", name="x")]}),
                _chunk({"tool_calls": [_call_piece(1, id="b", name="y")]}),
                _chunk({"tool_calls": [_call_piece(1, arguments='{"n": 2}')]}),
                _chunk({"tool_calls": [_call_piece(0, arguments='{"n": 1}')]}),
                _chunk({}, "tool_calls"),
            ]
        )
        assert [(c.id, c.name, c.input) for c in _turn(client).tool_calls] == [
            ("a", "x", {"n": 1}),
            ("b", "y", {"n": 2}),
        ]

    def test_parallel_calls_that_share_index_zero_stay_apart(self) -> None:
        client = _chat(
            [
                _chunk(
                    {"tool_calls": [_call_piece(0, id=i, name=n, arguments=a)]},
                )
                for i, n, a in (("a", "x", '{"n": 1}'), ("b", "y", '{"n": 2}'))
            ]
            + [_chunk({}, "tool_calls")]
        )
        assert [c.input for c in _turn(client).tool_calls] == [{"n": 1}, {"n": 2}]

    def test_a_call_with_no_arguments_is_whole(self) -> None:
        client = _chat(
            [
                _chunk({"tool_calls": [_call_piece(0, id="a", name="now")]}),
                _chunk({}, "tool_calls"),
            ]
        )
        assert [c.input for c in _turn(client).tool_calls] == [{}]

    def test_malformed_arguments_are_refused(self) -> None:
        error, _ = _refused(_chat(_chat_events('"Paris"]')))
        assert "'tool_calls'" in str(error)
        assert "max_response_tokens" not in str(error)

    def test_an_empty_finish_reason_does_not_end_the_turn(self) -> None:
        # Some servers send "" on every chunk before the last.
        chunk = _chunk({"content": "Half"})
        chunk.choices[0].finish_reason = ""
        error, events = _refused(_chat([chunk]))
        assert "the turn is incomplete" in str(error)
        assert [e.text for e in events] == ["Half"]

    def test_a_new_id_on_every_piece_keeps_the_first(self) -> None:
        client = _chat(
            [
                _chunk(
                    {"tool_calls": [_call_piece(0, id="a", name="x", arguments='{"n"')]}
                ),
                _chunk({"tool_calls": [_call_piece(0, id="b", arguments=": 1}")]}),
                _chunk({}, "tool_calls"),
            ]
        )
        assert [(c.id, c.input) for c in _turn(client).tool_calls] == [("a", {"n": 1})]

    def test_a_call_the_filter_stopped_before_its_arguments_is_refused(self) -> None:
        def _events(str_arguments: str) -> list[Any]:
            piece = _call_piece(0, id="a", name="wipe", arguments=str_arguments)
            return [_chunk({"tool_calls": [piece]}), _chunk({}, "content_filter")]

        error, _ = _refused(_chat(_events("")))
        assert "wipe (a)" in str(error) and "content_filter" in str(error)
        assert "max_response_tokens" not in str(error)
        # A call written to the end stands.
        assert _turn(_chat(_events('{"n": 1}'))).tool_calls[0].input == {"n": 1}

    @pytest.mark.parametrize("str_arguments", ['{"n": 1}', ""])
    def test_a_call_followed_by_cut_off_text_is_kept(self, str_arguments: str) -> None:
        # The limit cut the text short, so the call before it is whole.
        piece = _call_piece(0, id="a", name="x", arguments=str_arguments)
        client = _chat(
            [
                _chunk({"tool_calls": [piece]}),
                _chunk({"content": "Then I will"}),
                _chunk({}, "length"),
            ]
        )
        turn = _turn(client)
        assert [c.id for c in turn.tool_calls] == ["a"]
        assert turn.text == "Then I will"

    def test_stream_options_can_be_left_out(self) -> None:
        client = _chat(_chat_events())
        _turn(client, provider_options={"stream_options": None})
        kwargs = client.client.chat.completions.create.call_args.kwargs
        assert "stream_options" not in kwargs

    def test_reasoning_sent_in_both_fields_is_yielded_once(self) -> None:
        client = _chat(
            [
                _chunk({"reasoning": "Hm", "reasoning_content": "Hm"}),
                _chunk({"content": "Yes."}),
                _chunk({}, "stop"),
            ]
        )
        events = list(_stream(client))
        assert [e.thinking for e in events if e.thinking] == ["Hm"]

    def test_a_tool_calls_extra_fields_are_replayed(self) -> None:
        # Gemini's compatible endpoint keeps its thought signature there.
        dict_extra: dict[str, Any] = {"google": {"thought_signature": "sig"}}
        client = _chat(
            [
                _chunk(
                    {
                        "tool_calls": [
                            _call_piece(
                                0,
                                id="a",
                                name="x",
                                arguments="{}",
                                extra_content=dict_extra,
                            )
                        ]
                    }
                ),
                _chunk({}, "tool_calls"),
            ]
        )
        turn = _turn(client)
        messages = list(MESSAGES)
        client.extend_messages_with_turn(messages, turn)
        assert messages[-1]["tool_calls"][0]["extra_content"] == dict_extra

    def test_only_the_first_choice_is_the_turn(self) -> None:
        client = _chat(
            [
                _chunk({"content": "Yes."}),
                _chunk({"content": "No."}, index=1),
                _chunk({}, "stop"),
            ]
        )
        assert _turn(client).text == "Yes."

    @pytest.mark.parametrize(
        ("error", "reason"),
        [
            (httpx.ReadTimeout("slow"), AiFallbackReason.TIMEOUT),
            (
                openai.APIError(
                    "overloaded",
                    request=httpx.Request("POST", "https://provider.test"),
                    body={"code": None, "type": "server_error"},
                ),
                AiFallbackReason.UNAVAILABLE,
            ),
            (
                openai.APIError(
                    "slow down",
                    request=httpx.Request("POST", "https://provider.test"),
                    body={"code": "429"},
                ),
                AiFallbackReason.RATE_LIMITED,
            ),
            (
                # A vendor's own number, not an HTTP status.
                openai.APIError(
                    "busy",
                    request=httpx.Request("POST", "https://provider.test"),
                    body={"code": "1302"},
                ),
                None,
            ),
        ],
    )
    def test_a_failure_partway_is_typed(
        self, error: Exception, reason: AiFallbackReason | None
    ) -> None:
        raised, events = _refused(_chat([*_chat_events()[:3], error]))
        assert raised.fallback_reason == reason
        assert raised.status_code in (None, 429)
        assert [e.text for e in events if e.text] == ["It is "]


# ── Responses API ───────────────────────────────────────────────────────────


class TestResponses:
    def _client(self, list_events: list[Any]) -> Any:
        return ENGINES["openai-responses"].prepare(list_events)[0]

    def test_a_failed_run_is_typed_and_billed(self) -> None:
        failed = _response(
            status="failed", error={"code": "server_error", "message": "broke"}
        )
        client = self._client(
            _responses_events(_event("response.failed", response=failed))
        )
        error, _ = _refused(client)
        assert error.fallback_reason == AiFallbackReason.UNAVAILABLE
        assert "broke" in str(error)
        assert error.usage is not None and error.usage.output_tokens == 42

    def test_an_error_event_is_typed(self) -> None:
        client = self._client(
            [_event("error", code="rate_limit_exceeded", message="slow down")]
        )
        error, _ = _refused(client)
        assert error.fallback_reason == AiFallbackReason.RATE_LIMITED

    def test_an_incomplete_run_without_a_tool_call_is_a_turn(self) -> None:
        response = _response(status="incomplete")
        response.output = response.output[:2]
        client = self._client(
            _responses_events(_event("response.incomplete", response=response))
        )
        turn = _turn(client)
        assert turn.finish_reason == AIFinishReason.LENGTH
        assert turn.text == "It is sunny."

    def test_a_call_a_filter_stopped_is_refused_without_the_length_hint(self) -> None:
        response = _response("", "incomplete")
        response.incomplete_details.reason = "content_filter"
        client = self._client(
            _responses_events(_event("response.incomplete", response=response))
        )
        error, _ = _refused(client)
        assert "content_filter" in str(error)
        assert "max_response_tokens" not in str(error)

    def test_summaries_join_to_the_turns_thinking(self) -> None:
        response = _response()
        response.output[0].summary.append(
            response.output[0].summary[0].model_copy(update={"text": "Then this."})
        )
        str_type: str = "response.reasoning_summary_text.delta"
        client = self._client(
            [
                _event(str_type, delta="Let me check.", item_id="rs", summary_index=0),
                _event(str_type, delta="Then ", item_id="rs", summary_index=1),
                _event(str_type, delta="this.", item_id="rs", summary_index=1),
                _event("response.completed", response=response),
            ]
        )
        events = list(_stream(client))
        assert (
            "".join(e.thinking for e in events if e.thinking)
            == events[-1].turn.thinking_text
        )


# ── Gemini ──────────────────────────────────────────────────────────────────


def _hooked_client(transport: httpx.MockTransport) -> tuple[Any, Any]:
    """A genai-shaped client around a real httpx client, hooks installed."""
    http_client: httpx.Client = httpx.Client(transport=transport)
    client: Any = SimpleNamespace(
        _api_client=SimpleNamespace(_httpx_client=http_client)
    )
    install_stream_hooks(client)
    return client, http_client


class TestGemini:
    def _client(self, list_events: list[Any]) -> Any:
        return ENGINES["google-gemini"].prepare(list_events)[0]

    def test_a_signed_part_is_not_merged(self) -> None:
        client = self._client(
            [
                _gemini({"text": "One "}),
                _gemini({"text": "two ", "thought_signature": b"a"}),
                _gemini({"text": "three"}),
                _gemini({"text": " four"}),
                _gemini({"text": "", "thought_signature": b"b"}, finish="STOP"),
            ]
        )
        turn = _turn(client)
        assert turn.text == "One two three four"
        messages = list(MESSAGES)
        client.extend_messages_with_turn(messages, turn)
        assert len(messages[-1]["parts"]) == 4

    def test_a_part_with_no_data_is_dropped(self) -> None:
        # Gemini refuses one when the turn is replayed.
        client = self._client(
            [_gemini({"text": "Hi."}), _gemini({}, {"thought": True}, finish="STOP")]
        )
        assert _turn(client).raw_content == [{"text": "Hi."}]

    def test_grounding_from_every_chunk_counts_once(self) -> None:
        def _grounding(*urls: str) -> dict[str, Any]:
            return {
                "grounding_metadata": {
                    "web_search_queries": ["tides"],
                    "grounding_chunks": [
                        {"web": {"uri": url, "title": url}} for url in urls
                    ],
                }
            }

        client = self._client(
            [
                _gemini({"text": "High "}, **_grounding("https://a.test")),
                _gemini(
                    {"text": "tide."}, **_grounding("https://a.test", "https://b.test")
                ),
                _gemini(finish="STOP", **_grounding("https://c.test")),
            ]
        )
        # Gemini takes no caller tools beside web_search, so none are sent.
        turn = list(
            client.send_conversation_streaming(
                "s", MESSAGES, builtin_tools=["web_search"]
            )
        )[-1].turn
        assert [source.url for source in turn.sources] == [
            "https://a.test",
            "https://b.test",
            "https://c.test",
        ]
        assert turn.builtin_tool_uses == {"web_search": 1}

    def test_a_blocked_prompt_is_a_turn_as_in_the_blocking_call(self) -> None:
        blocked = genai_types.GenerateContentResponse.model_validate(
            {"prompt_feedback": {"block_reason": "SAFETY"}}
        )
        streamed = _turn(self._client([blocked]))
        client = _gemini_client()
        client.client.models.generate_content.return_value = blocked
        blocking = client.send_conversation("s", MESSAGES, tools=[TOOL])
        assert streamed.finish_reason == blocking.finish_reason
        assert not streamed.text

    def test_opening_is_retried_and_a_started_stream_is_not(self) -> None:
        client = _gemini_client()
        call = client.client.models.generate_content_stream
        error = ServerError(503, {"error": {"message": "busy"}})
        # google-genai sends the request at the first read, so that is where
        # a refused request raises.
        call.side_effect = [_SdkStream([error]), _SdkStream(_gemini_events())]
        assert _turn(client).text == "It is sunny."
        assert call.call_count == 2
        call.side_effect = [_SdkStream([*_gemini_events()[:3], error])]
        _refused(client)
        assert call.call_count == 3

    def test_a_failure_partway_is_billed_for_the_tokens_reported(self) -> None:
        client = self._client([_gemini({"text": "Hi."}), httpx.ReadTimeout("slow")])
        error, _ = _refused(client)
        assert error.fallback_reason == AiFallbackReason.TIMEOUT
        assert (error.usage.input_tokens, error.usage.output_tokens) == (20, 42)
        (call,) = client.last_request_cost.calls
        assert (call.outcome, call.input_tokens) == ("error", 20)

    def test_a_call_sent_in_fragments_is_refused(self) -> None:
        # Vertex AI sends fragments only for an option in tool_config, which
        # the library owns: a caller's copy never reaches the request.
        dict_calling: dict[str, Any] = {"stream_function_call_arguments": True}
        client = self._client(
            [
                _gemini({"function_call": {"name": "wipe", "will_continue": True}}),
                _gemini({"function_call": {}}, finish="STOP"),
            ]
        )
        with pytest.raises(AiProviderRequestError, match="wipe"):
            _turn(
                client,
                provider_options={
                    "tool_config": {"function_calling_config": dict_calling}
                },
            )
        call = client.client.models.generate_content_stream.call_args
        assert call.kwargs["config"].tool_config is None

    def test_an_interrupt_waits_for_a_response_being_attached(self) -> None:
        interrupter = GeminiStreamInterrupter()
        socket = Mock()
        response = SimpleNamespace(
            is_closed=False,
            extensions={
                "network_stream": SimpleNamespace(get_extra_info=lambda _: socket)
            },
        )
        # Whichever comes first, the stream is never left open and unread.
        interrupter.attach(response)
        interrupter()
        socket.shutdown.assert_called_once()
        left_first = GeminiStreamInterrupter()
        left_first()
        with pytest.raises(GeminiStreamCancelled):
            left_first.attach(response)
        # Attaching takes the lock an interrupt holds.
        waiting = GeminiStreamInterrupter()
        thread = threading.Thread(target=waiting.attach, args=(response,))
        with waiting._lock:
            thread.start()
            thread.join(0.05)
            assert waiting.response is None
        thread.join(5)
        assert waiting.response is response

    def test_the_hooks_see_the_streams_response_only(self) -> None:
        client, http_client = _hooked_client(
            httpx.MockTransport(lambda _: httpx.Response(200, text="ok"))
        )
        install_stream_hooks(client)
        assert len(http_client.event_hooks["response"]) == 1
        interrupter = GeminiStreamInterrupter()

        def _read() -> Iterator[Any]:
            yield http_client.get("https://provider.test/stream")

        stream = read_with_interrupter(_read(), interrupter)
        response = next(stream)
        assert interrupter.response is response
        http_client.get("https://provider.test/other")
        assert interrupter.response is response

    def test_a_left_stream_sends_no_more_requests(self) -> None:
        list_paths: list[str] = []

        def _serve(request: httpx.Request) -> httpx.Response:
            list_paths.append(request.url.path)
            return httpx.Response(200, text="ok")

        _, http_client = _hooked_client(httpx.MockTransport(_serve))
        interrupter = GeminiStreamInterrupter()

        def _reconnect() -> Iterator[Any]:
            yield http_client.get("https://provider.test/first")
            yield http_client.get("https://provider.test/second")

        stream = read_with_interrupter(_reconnect(), interrupter)
        next(stream)
        interrupter()
        with pytest.raises(GeminiStreamCancelled):
            next(stream)
        assert list_paths == ["/first"]

    def test_a_response_that_arrives_after_the_caller_left_is_closed(self) -> None:
        interrupter = GeminiStreamInterrupter()
        list_responses: list[httpx.Response] = []

        def _serve(_: httpx.Request) -> httpx.Response:
            # The caller leaves while Gemini is still thinking.
            interrupter()
            list_responses.append(httpx.Response(200, text="late"))
            return list_responses[0]

        _, http_client = _hooked_client(httpx.MockTransport(_serve))

        def _read() -> Iterator[Any]:
            yield http_client.get("https://provider.test/stream")

        with pytest.raises(GeminiStreamCancelled):
            next(read_with_interrupter(_read(), interrupter))
        assert list_responses[0].is_closed
        assert interrupter.response is None


# ── Bedrock ─────────────────────────────────────────────────────────────────


class TestBedrock:
    def _client(self, list_events: list[Any]) -> Any:
        return ENGINES["bedrock"].prepare(list_events)[0]

    def test_a_tool_aws_ran_is_rebuilt_with_its_result(self) -> None:
        client = self._client(
            [
                _start(
                    0,
                    toolUse={
                        "toolUseId": "s1",
                        "name": "nova_code_interpreter",
                        "type": "server_tool_use",
                    },
                ),
                _delta(0, toolUse={"input": '{"snippet": "1+1"}'}),
                _stop(0),
                _start(
                    1,
                    toolResult={
                        "toolUseId": "s1",
                        "type": "nova_code_interpreter_result",
                        "status": "success",
                    },
                ),
                _delta(1, toolResult=[{"text": "std"}]),
                _delta(1, toolResult=[{"text": "out"}, {"json": {"exitCode": 0}}]),
                _stop(1),
                _delta(2, text="Two."),
                {"messageStop": {"stopReason": "end_turn"}},
                {"metadata": {"usage": BEDROCK_USAGE}},
            ]
        )
        turn = _turn(client, builtin_tools=["code_execution"])
        assert turn.builtin_tool_uses == {"code_execution": 1}
        assert turn.tool_calls == []
        assert turn.raw_content[0]["toolUse"]["input"] == {"snippet": "1+1"}
        assert turn.raw_content[1]["toolResult"] == {
            "toolUseId": "s1",
            "type": "nova_code_interpreter_result",
            "status": "success",
            "content": [{"text": "stdout"}, {"json": {"exitCode": 0}}],
        }

    def test_text_with_its_citations_reads_the_same_streamed_and_blocking(
        self,
    ) -> None:
        dict_citation: dict[str, Any] = {
            "location": {"web": {"url": "https://a.test", "domain": "a.test"}}
        }
        client = self._client(
            [
                _delta(0, text="High "),
                _delta(0, text="tide."),
                _delta(0, citation=dict_citation),
                _delta(1, citation=dict_citation),
                {"messageStop": {"stopReason": "end_turn"}},
                {"metadata": {"usage": BEDROCK_USAGE}},
            ]
        )
        streamed = _turn(client, builtin_tools=["web_search"])
        blocking_client = _bedrock_client()
        blocking_client.client.converse.return_value = _converse(
            {
                "citationsContent": {
                    "content": [{"text": "High tide."}],
                    "citations": [dict_citation],
                }
            },
            {"citationsContent": {"citations": [dict_citation]}},
        )
        blocking = blocking_client.send_conversation(
            "s", MESSAGES, builtin_tools=["web_search"]
        )
        assert streamed.text == blocking.text == "High tide."
        assert streamed.raw_content == blocking.raw_content
        assert [source.url for source in streamed.sources] == ["https://a.test"]

    def test_empty_and_encrypted_blocks(self) -> None:
        client = self._client(
            [
                _delta(0, text=""),
                _delta(1, reasoningContent={"redactedContent": b"ab"}),
                _delta(1, reasoningContent={"redactedContent": b"cd"}),
                _delta(2, text="Hi."),
                {"messageStop": {"stopReason": "end_turn"}},
            ]
        )
        assert _turn(client).raw_content == [
            {"reasoningContent": {"redactedContent": b"abcd"}},
            {"text": "Hi."},
        ]

    @pytest.mark.parametrize(
        "stop", ["guardrail_intervened", "content_filtered", "malformed_tool_use"]
    )
    def test_a_call_stopped_before_its_arguments_is_refused(self, stop: str) -> None:
        list_events: list[Any] = [
            _start(0, toolUse={"toolUseId": "a", "name": "wipe"}),
            _stop(0),
            {"messageStop": {"stopReason": stop}},
        ]
        error, _ = _refused(self._client(list_events))
        assert "wipe (a)" in str(error) and stop in str(error)
        # The same call in a turn that ended normally takes no arguments.
        list_events[-1] = {"messageStop": {"stopReason": "tool_use"}}
        assert _turn(self._client(list_events)).tool_calls[0].input == {}

    @pytest.mark.parametrize(
        ("error", "reason", "status"),
        [
            (
                EventStreamError(
                    {"Error": {"Code": "throttlingException", "Message": "slow"}},
                    "ConverseStream",
                ),
                AiFallbackReason.RATE_LIMITED,
                429,
            ),
            (
                EventStreamError(
                    {"Error": {"Code": "modelStreamErrorException", "Message": "x"}},
                    "ConverseStream",
                ),
                AiFallbackReason.UNAVAILABLE,
                424,
            ),
            (
                ReadTimeoutError(Mock(), "https://provider.test", "slow"),
                AiFallbackReason.TIMEOUT,
                None,
            ),
            (ProtocolError("dropped"), AiFallbackReason.UNAVAILABLE, None),
        ],
    )
    def test_a_failure_partway_is_typed(
        self, error: Exception, reason: AiFallbackReason, status: int | None
    ) -> None:
        raised, events = _refused(self._client([*_bedrock_events()[:6], error]))
        assert raised.fallback_reason == reason
        assert raised.status_code == status
        assert [e.text for e in events if e.text] == ["It is "]

    @pytest.mark.parametrize("str_system", ["", "  \n"])
    def test_a_blank_system_prompt_sends_no_text_block(self, str_system: str) -> None:
        # Converse refuses an empty text block.
        client = self._client(_bedrock_events())
        list(client.send_conversation_streaming(str_system, MESSAGES))
        assert client.client.converse_stream.call_args.kwargs["system"] == []
        client.client.converse.return_value = _bedrock_response()
        client.send_conversation(str_system, MESSAGES)
        assert client.client.converse.call_args.kwargs["system"] == []

    def test_a_cancelled_caller_wakes_a_stalled_stream(self) -> None:
        released: threading.Event = threading.Event()

        class _Stalled(_SdkStream):
            _raw_stream = SimpleNamespace(shutdown=released.set)

            def __next__(self) -> Any:
                try:
                    return super().__next__()
                except StopIteration:
                    # Blocked until the interrupter shuts the socket down.
                    assert released.wait(10)
                    raise ProtocolError("shut down") from None

        client = _bedrock_client()
        client.client.converse_stream.return_value = {
            "stream": _Stalled(_bedrock_events()[:6])
        }

        async def _run() -> None:
            event_text: asyncio.Event = asyncio.Event()

            async def _read() -> None:
                async for event in client.asend_conversation_streaming("s", MESSAGES):
                    if event.text:
                        event_text.set()

            task = asyncio.create_task(_read())
            await asyncio.wait_for(event_text.wait(), 5)
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

        asyncio.run(_run())
        assert released.is_set()
