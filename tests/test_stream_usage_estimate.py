# test_stream_usage_estimate.py
"""
Mocked tests for the cost of a stream whose caller stops reading early: the
tokens the provider had not reported are estimated from the text sent and
received, and the call, the cost event, and the request report say so.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import threading
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from ai_api_unified import AiProviderRequestError, AITool, request_cost_scope
from ai_api_unified.ai_base import (
    STREAM_CLOSERS,
    StreamInterrupter,
    stream_caller_left,
)
from ai_api_unified.middleware.observability_runtime import (
    TOKEN_COUNT_SOURCE_ESTIMATED,
    TOKEN_COUNT_SOURCE_PROVIDER,
    AiApiCallResultSummaryModel,
)
from ai_api_unified.middleware.request_cost import (
    AIRequestCostLineItem,
    AIRequestCostReport,
)
from ai_api_unified.middleware.stream_usage_estimate import (
    StreamCharCounts,
    estimate_missing_usage,
    request_char_count,
    text_char_count,
)

pytest.importorskip("openai")
pytest.importorskip("boto3")
pytest.importorskip("google.genai")
pytest.importorskip("anthropic")

from urllib3.exceptions import ProtocolError  # noqa: E402

from ai_api_unified.completions.ai_bedrock_completions import (  # noqa: E402
    AiBedrockCompletions,
)
from tests.test_conversation_streaming import (  # noqa: E402
    _anthropic_client,
    _tool_turn_events,
)
from tests.test_conversation_streaming_engines import (  # noqa: E402
    ENGINES,
    MESSAGES,
    TOOL,
    _bedrock_client,
    _bedrock_events,
    _chat_events,
    _delta,
    _Engine,
    _event,
    _SdkStream,
)

# The request of every conversation below: the system prompt "s", one message,
# and one tool.
INT_REQUEST_TOKENS: int = math.ceil(
    (
        len("s")
        + len("Weather in Paris?")
        + len(TOOL.name)
        + len(TOOL.description)
        + len(json.dumps(TOOL.input_schema))
    )
    / 4
)
# "Let me", " check.", and "It is ": what each engine's stream holds up to its
# first text piece.
INT_RECEIVED_TOKENS: int = math.ceil(len("Let me check.It is ") / 4)
# The engines that report no tokens before their stream's last event.
TUPLE_SILENT_ENGINES: tuple[str, ...] = ("openai", "openai-responses", "bedrock")


def _read_to_first_text(stream: Iterator[Any]) -> None:
    """Reads a conversation stream up to its first text piece, then leaves."""
    for event in stream:
        if event.text:
            break
    stream.close()  # type: ignore[attr-defined]


def _abandoned_report(client: Any) -> AIRequestCostReport:
    with request_cost_scope("unit") as scope:
        _read_to_first_text(
            client.send_conversation_streaming("s", MESSAGES, tools=[TOOL])
        )
    assert scope.report is not None
    return scope.report


# ── Counting characters ─────────────────────────────────────────────────────


class TestCharCounts:
    @pytest.mark.parametrize(
        ("value", "int_chars"),
        [
            ("four", 4),
            ({"role": "user", "content": "four"}, 4),
            ({"content": [{"type": "text", "text": "four"}, {"text": "five5"}]}, 9),
            # A replayed tool call counts its arguments, not its id.
            ({"type": "tool_use", "id": "t1", "input": {"city": "Paris", "n": 12}}, 7),
            # Sealed reasoning and signatures are the provider's own.
            ({"type": "reasoning", "encrypted_content": "x" * 900, "summary": []}, 0),
            ({"reasoningText": {"text": "four", "signature": "x" * 900}}, 4),
            # Pictures and documents are left out, in every engine's shape.
            ({"type": "input_image", "image_url": "data:" + "x" * 900}, 0),
            ({"type": "image", "source": {"data": "x" * 900}}, 0),
            ({"type": "image_generation_call", "id": "i", "result": "x" * 900}, 0),
            ({"image": {"source": {"bytes": b"x" * 900}}}, 0),
            ({"inline_data": {"data": b"x" * 900, "mime_type": "image/png"}}, 0),
            (None, 0),
            (True, 0),
        ],
    )
    def test_only_text_the_model_reads_counts(self, value: Any, int_chars: int) -> None:
        assert text_char_count(value) == int_chars

    def test_a_request_counts_its_system_prompt_history_and_tools(self) -> None:
        tool = AITool(name="ab", description="cde", input_schema={"type": "object"})
        assert request_char_count("fg", [{"content": "hij"}], [tool]) == (
            2 + 3 + 2 + 3 + len('{"type": "object"}')
        )
        assert request_char_count(None, [], []) == 0


class TestEstimateMissingUsage:
    COUNTS: StreamCharCounts = StreamCharCounts(int_request=401, int_received=10)

    def test_counts_the_provider_reported_are_kept(self) -> None:
        summary = AiApiCallResultSummaryModel(
            provider_elapsed_ms=1.0,
            provider_prompt_tokens=7,
            provider_completion_tokens=0,
        )
        assert estimate_missing_usage(summary, self.COUNTS) is summary
        assert summary.tokens_estimated is False

    def test_only_the_missing_side_is_estimated(self) -> None:
        estimated = estimate_missing_usage(
            AiApiCallResultSummaryModel(
                provider_elapsed_ms=1.0,
                input_token_count=7,
                input_token_count_source=TOKEN_COUNT_SOURCE_PROVIDER,
                provider_prompt_tokens=7,
            ),
            self.COUNTS,
        )
        assert estimated.input_token_count_source == TOKEN_COUNT_SOURCE_PROVIDER
        assert estimated.output_token_count_source == TOKEN_COUNT_SOURCE_ESTIMATED
        assert (estimated.provider_prompt_tokens, estimated.output_token_count) == (
            7,
            3,
        )
        assert estimated.provider_total_tokens == 10
        assert estimated.tokens_estimated is True

    def test_both_sides_round_up(self) -> None:
        estimated = estimate_missing_usage(
            AiApiCallResultSummaryModel(provider_elapsed_ms=1.0), self.COUNTS
        )
        assert estimated.provider_prompt_tokens == 101
        assert estimated.provider_completion_tokens == 3


# ── Conversation streams ────────────────────────────────────────────────────


class TestAbandonedConversation:
    @pytest.mark.parametrize("str_engine", TUPLE_SILENT_ENGINES)
    def test_the_call_is_recorded_with_an_estimated_cost(self, str_engine: str) -> None:
        engine: _Engine = ENGINES[str_engine]
        client, _ = engine.prepare(engine.events())
        report = _abandoned_report(client)
        item: AIRequestCostLineItem = report.calls[0]
        assert (item.input_tokens, item.output_tokens) == (
            INT_REQUEST_TOKENS,
            INT_RECEIVED_TOKENS,
        )
        assert item.estimated is True
        assert item.usd_cost is not None and item.usd_cost > 0
        assert (report.billed_calls, report.estimated_calls) == (1, 1)
        assert report.total_usd == item.usd_cost
        dict_event: dict[str, Any] = report.to_event_fields()
        assert dict_event["estimated_calls"] == 1
        assert dict_event["calls"][0]["estimated"] is True

    @pytest.mark.parametrize("str_engine", TUPLE_SILENT_ENGINES)
    def test_tool_call_input_counts_as_received(self, str_engine: str) -> None:
        # A tool call's input is never sent as a piece, so a caller that
        # leaves while it is written gets no event for it.
        engine: _Engine = ENGINES[str_engine]
        str_input: str = '{"city": "' + "x" * 400 + '"}'
        list_events: list[Any] = {
            "openai": lambda: _chat_events("x" * 400 + '"}')[:7],
            "openai-responses": lambda: [
                _event("response.function_call_arguments.delta", delta=str_input)
            ],
            "bedrock": lambda: [_delta(0, toolUse={"input": str_input})],
        }[str_engine]()
        list_events.append(
            {
                "openai": lambda: _chat_events()[2],
                "openai-responses": lambda: _event(
                    "response.output_text.delta", delta="It is "
                ),
                "bedrock": lambda: _delta(1, text="It is "),
            }[str_engine]()
        )
        client, _ = engine.prepare(list_events)
        with request_cost_scope("unit") as scope:
            stream = client.send_conversation_streaming("s", MESSAGES)
            # Loop to the last piece, which follows the tool call.
            for _ in range(
                sum(1 for _ in _text_pieces(str_engine, list_events)),
            ):
                next(stream)
            stream.close()
        assert scope.report is not None
        int_output: int | None = scope.report.calls[0].output_tokens
        assert int_output is not None and int_output >= 100

    def test_a_provider_that_counts_as_it_goes_is_not_estimated(self) -> None:
        engine: _Engine = ENGINES["google-gemini"]
        client, _ = engine.prepare(engine.events())
        item = _abandoned_report(client).calls[0]
        assert (item.input_tokens, item.output_tokens) == (20, 42)
        assert item.estimated is False
        assert "estimated" not in item.to_event_fields()

    def test_claude_reports_the_input_and_the_output_is_estimated(self) -> None:
        client = _anthropic_client()
        client.client.messages.create.return_value = _SdkStream(_tool_turn_events())
        item = _abandoned_report(client).calls[0]
        assert item.input_tokens == 20
        assert item.output_tokens is not None and item.output_tokens > 1
        assert item.estimated is True

    @pytest.mark.parametrize("str_engine", list(ENGINES))
    def test_a_finished_stream_is_not_estimated(self, str_engine: str) -> None:
        engine: _Engine = ENGINES[str_engine]
        client, _ = engine.prepare(engine.events())
        with request_cost_scope("unit") as scope:
            list(client.send_conversation_streaming("s", MESSAGES, tools=[TOOL]))
        assert scope.report is not None
        assert scope.report.calls[0].estimated is False
        assert scope.report.estimated_calls == 0

    @pytest.mark.parametrize("str_engine", TUPLE_SILENT_ENGINES)
    def test_a_stream_the_provider_broke_is_not_estimated(
        self, str_engine: str
    ) -> None:
        # What a failed run is billed for is the provider's to say.
        engine: _Engine = ENGINES[str_engine]
        client, _ = engine.prepare(engine.events()[: engine.int_before_end])
        with request_cost_scope("unit") as scope:
            with pytest.raises(AiProviderRequestError):
                list(client.send_conversation_streaming("s", MESSAGES, tools=[TOOL]))
        assert scope.report is not None
        item = scope.report.calls[0]
        assert (item.outcome, item.input_tokens, item.estimated) == (
            "error",
            None,
            False,
        )


def _text_pieces(str_engine: str, list_events: list[Any]) -> Iterator[Any]:
    """The events above that reach the caller as a piece."""
    for event in list_events:
        if str_engine == "openai":
            dict_delta: dict[str, Any] = event.choices[0].delta.model_dump()
            if dict_delta.get("content") or dict_delta.get("reasoning_content"):
                yield event
        elif str_engine == "openai-responses":
            if event.type == "response.output_text.delta":
                yield event
        elif "text" in event["contentBlockDelta"]["delta"]:
            yield event


# ── A cancelled async caller ────────────────────────────────────────────────


class TestCancelledCaller:
    def test_an_interrupted_read_is_metered_as_abandoned(self) -> None:
        # The cancelled caller shuts the socket down, so the read fails with
        # a transport error that is not the provider's.
        released: threading.Event = threading.Event()

        class _Stalled(_SdkStream):
            _raw_stream = SimpleNamespace(shutdown=released.set)

            def __next__(self) -> Any:
                try:
                    return super().__next__()
                except StopIteration:
                    assert released.wait(10)
                    raise ProtocolError("shut down") from None

        client: AiBedrockCompletions = _bedrock_client()
        client.client.converse_stream.return_value = {
            "stream": _Stalled(_bedrock_events()[:6])
        }

        async def _run() -> None:
            got_text: asyncio.Event = asyncio.Event()

            async def _read() -> None:
                async for event in client.asend_conversation_streaming(
                    "s", MESSAGES, tools=[TOOL]
                ):
                    if event.text:
                        got_text.set()

            task = asyncio.create_task(_read())
            await asyncio.wait_for(got_text.wait(), 5)
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

        asyncio.run(_run())
        report = client.last_request_cost
        assert report is not None
        item = report.calls[0]
        assert (item.input_tokens, item.output_tokens) == (
            INT_REQUEST_TOKENS,
            INT_RECEIVED_TOKENS,
        )
        assert (item.outcome, item.estimated) == ("ok", True)

    @pytest.mark.parametrize("bool_closed", [False, True])
    def test_the_caller_left_only_when_an_open_stream_was_interrupted(
        self, bool_closed: bool
    ) -> None:
        interrupter = StreamInterrupter(Mock(return_value=None))
        token = STREAM_CLOSERS.set([interrupter])
        try:
            assert stream_caller_left() is False
            if bool_closed:
                interrupter.mark_closed()
            interrupter()
            assert stream_caller_left() is not bool_closed
        finally:
            STREAM_CLOSERS.reset(token)
        assert stream_caller_left() is False


# ── Prompt streams ──────────────────────────────────────────────────────────


class TestAbandonedPrompt:
    @pytest.mark.parametrize("str_engine", TUPLE_SILENT_ENGINES)
    def test_a_prompt_stream_is_estimated_too(self, str_engine: str) -> None:
        engine: _Engine = ENGINES[str_engine]
        client, _ = engine.prepare(engine.events())
        str_prompt: str = "x" * 4000
        with request_cost_scope("unit") as scope:
            stream = client.send_prompt_streaming(str_prompt)
            assert next(stream) == "It is "
            stream.close()
        assert scope.report is not None
        item = scope.report.calls[0]
        # The prompt's 1,000 tokens and the engine's short system prompt.
        assert item.input_tokens is not None and 1000 <= item.input_tokens < 1100
        assert item.output_tokens == 2
        assert item.estimated is True
        assert item.usd_cost is not None and item.usd_cost > 0

    def test_claude_prompt_stream_keeps_the_reported_input(self) -> None:
        client = _anthropic_client()
        client.client.messages.create.return_value = iter(_tool_turn_events())
        with request_cost_scope("unit") as scope:
            stream = client.send_prompt_streaming("hello")
            next(stream)
            stream.close()
        assert scope.report is not None
        item = scope.report.calls[0]
        assert item.input_tokens == 20
        assert item.output_tokens is not None and item.output_tokens >= 1
        assert item.estimated is True


# ── The cost event ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("bool_abandoned", [True, False])
def test_the_cost_event_is_marked_only_when_estimated(
    bool_abandoned: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ai_api_unified.middleware.observability import (
        LoggerBackedObservabilityMiddleware,
    )
    from ai_api_unified.middleware.middleware_config import ObservabilitySettingsModel

    list_events: list[tuple[str, dict[str, Any]]] = []
    middleware = LoggerBackedObservabilityMiddleware(
        ObservabilitySettingsModel(emit_cost=True)
    )

    def _log(_logger: Any, _level: int, name: str, fields: dict[str, Any]) -> None:
        list_events.append((name, fields))

    monkeypatch.setattr(middleware, "_log_event", _log)
    engine: _Engine = ENGINES["openai"]
    client, _ = engine.prepare(engine.events())
    monkeypatch.setattr(client, "_get_observability_middleware", lambda: middleware)
    stream = client.send_conversation_streaming("s", MESSAGES, tools=[TOOL])
    if bool_abandoned:
        _read_to_first_text(stream)
    else:
        list(stream)
    dict_cost: dict[str, Any] = next(
        fields for name, fields in list_events if name == "ai_api_call_cost"
    )
    assert dict_cost.get("estimated") is (True if bool_abandoned else None)
