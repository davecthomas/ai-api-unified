# tests/test_provider_reported_model.py
"""
What the provider says answered a call: the exact model and the provider's own
answer id reach the call's line item in the request record, the per-call
events, and the span. Each is None when the provider reported none, and is
never filled from the model that was asked for.

The last class guards the request record against text: no field may hold a
prompt, an answer, or an exception message.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest

from ai_api_unified import AIRequestCostReport, request_cost_scope
from ai_api_unified.ai_base import (
    AiApiObservedCompletionsResultModel,
    keep_provider_reported,
    provider_reported_kwargs,
)
from ai_api_unified.middleware.middleware_config import ObservabilitySettingsModel
from ai_api_unified.middleware.observability import (
    COST_LOGGER_NAME,
    OBSERVABILITY_METADATA_COLLISION_PREFIX,
    LoggerBackedObservabilityMiddleware,
    NoOpObservabilityMiddleware,
)
from ai_api_unified.middleware.observability_runtime import (
    AiApiCallResultSummaryModel,
    execute_observed_call,
    execute_observed_streaming_call,
)
from ai_api_unified.middleware.request_cost import (
    OBSERVABILITY_EVENT_REQUEST_COST,
    AIRequestCostLineItem,
    build_line_item,
)
from ai_api_unified.middleware.structured_logging import build_structured_extra
from tests.test_request_cost import _context

openai = pytest.importorskip("openai")
pytest.importorskip("boto3")
pytest.importorskip("google.genai")
pytest.importorskip("anthropic")

from openai.types.chat import ChatCompletion  # noqa: E402

from ai_api_unified.completions.ai_openai_completions import (  # noqa: E402
    AiOpenAICompletions,
)
from tests.test_anthropic_completions import (  # noqa: E402
    _build_client as _claude_client,
    _text_response as _claude_response,
)
from tests.test_conversation_streaming import (  # noqa: E402
    _tool_turn_events as _claude_events,
)
from tests.test_conversation_streaming_engines import (  # noqa: E402
    CHAT_USAGE,
    ENGINES,
    MESSAGES,
    TOOL,
    _chunk,
    _gemini,
    _openai_client,
    _openai_error,
    _SdkStream,
)

MODEL: str = "provider-model-2026-01-15"
ANSWER_ID: str = "answer-123"
MODEL_FIELD: str = "provider_reported_model"
ID_FIELD: str = "provider_response_id"


def _summary(
    str_model: str | None = MODEL, str_id: str | None = ANSWER_ID
) -> AiApiCallResultSummaryModel:
    return AiApiCallResultSummaryModel(
        provider_elapsed_ms=1.0,
        provider_prompt_tokens=1000,
        provider_completion_tokens=500,
        provider_reported_model=str_model,
        provider_response_id=str_id,
    )


class _CaptureHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture
def cost_capture() -> Iterator[_CaptureHandler]:
    handler = _CaptureHandler()
    logger = logging.getLogger(COST_LOGGER_NAME)
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    yield handler
    logger.removeHandler(handler)


# ── Reading the two values from a response ──────────────────────────────────


class TestReadingAResponse:
    def test_an_object_and_a_dict_read_the_same(self) -> None:
        expected = {MODEL_FIELD: MODEL, ID_FIELD: ANSWER_ID}
        assert provider_reported_kwargs(SimpleNamespace(model=MODEL, id=ANSWER_ID)) == (
            expected
        )
        assert provider_reported_kwargs({"model": MODEL, "id": ANSWER_ID}) == expected

    def test_other_field_names(self) -> None:
        assert provider_reported_kwargs(
            SimpleNamespace(model_version=MODEL, response_id=ANSWER_ID),
            str_model_field="model_version",
            str_id_field="response_id",
        ) == {MODEL_FIELD: MODEL, ID_FIELD: ANSWER_ID}

    @pytest.mark.parametrize(
        "response",
        [
            None,
            SimpleNamespace(),
            SimpleNamespace(model="", id=""),
            SimpleNamespace(model=None, id=None),
            # A test double invents attributes; they are not strings.
            Mock(),
            {},
        ],
    )
    def test_nothing_reported_is_none(self, response: Any) -> None:
        assert provider_reported_kwargs(response) == {MODEL_FIELD: None, ID_FIELD: None}

    def test_a_field_the_provider_does_not_have_is_skipped(self) -> None:
        response = SimpleNamespace(model=MODEL, id=ANSWER_ID)
        assert provider_reported_kwargs(response, str_id_field=None) == {
            MODEL_FIELD: MODEL,
            ID_FIELD: None,
        }
        assert provider_reported_kwargs(response, str_model_field=None) == {
            MODEL_FIELD: None,
            ID_FIELD: ANSWER_ID,
        }


# ── The request record and the per-call events ──────────────────────────────


class TestRecordAndEvents:
    def test_the_line_item_carries_both_beside_the_model_asked_for(self) -> None:
        item = build_line_item(
            call_context=_context(model="gpt-5.4"),
            call_result_summary=_summary(),
            float_elapsed_ms=1.0,
        )
        assert item.model == "gpt-5.4"
        assert item.provider_reported_model == MODEL
        assert item.provider_response_id == ANSWER_ID
        fields = item.to_event_fields()
        assert fields["model"] == "gpt-5.4"
        assert fields[MODEL_FIELD] == MODEL and fields[ID_FIELD] == ANSWER_ID

    def test_unknown_is_none_and_never_the_model_asked_for(self) -> None:
        item = build_line_item(
            call_context=_context(model="gpt-5.4"),
            call_result_summary=_summary(None, None),
            float_elapsed_ms=1.0,
        )
        assert item.model == "gpt-5.4"
        assert item.provider_reported_model is None
        assert item.provider_response_id is None
        # The keys stay, so a reader sees an explicit "unknown".
        fields = item.to_event_fields()
        assert MODEL_FIELD in fields and fields[MODEL_FIELD] is None
        assert ID_FIELD in fields and fields[ID_FIELD] is None

    def test_a_failed_call_reports_neither(self) -> None:
        item = build_line_item(
            call_context=_context(),
            call_result_summary=None,
            float_elapsed_ms=1.0,
            exception=RuntimeError("boom"),
        )
        assert item.outcome == "error"
        assert item.provider_reported_model is None
        assert item.provider_response_id is None

    def test_the_completions_summary_passes_both_through(self) -> None:
        client = _openai_client(AiOpenAICompletions)
        for bool_streaming in (False, True):
            observed = AiApiObservedCompletionsResultModel(
                return_value="x",
                raw_output_text="x",
                provider_reported_model=MODEL,
                provider_response_id=ANSWER_ID,
            )
            summary = (
                client._build_streaming_completions_observability_result_summary(
                    observed_result=observed,
                    provider_elapsed_ms=1.0,
                    int_chunk_count=1,
                    bool_stream_completed=True,
                )
                if bool_streaming
                else client._build_completions_observability_result_summary(
                    observed_result=observed, provider_elapsed_ms=1.0
                )
            )
            assert summary.provider_reported_model == MODEL
            assert summary.provider_response_id == ANSWER_ID

    def test_the_request_event_and_the_per_call_cost_event(
        self, cost_capture: _CaptureHandler
    ) -> None:
        mw = LoggerBackedObservabilityMiddleware(
            ObservabilitySettingsModel(emit_cost=True)
        )
        with patch(
            "ai_api_unified.middleware.observability.get_observability_middleware",
            return_value=mw,
        ):
            with request_cost_scope("unit"):
                execute_observed_call(
                    observability_middleware=mw,
                    callable_build_call_context=lambda: _context(),
                    callable_execute=lambda: "ok",
                    callable_build_result_summary=lambda result, ms: _summary(),
                )
        events = {r.args[0]: r.args[1] for r in cost_capture.records}
        per_call = events["ai_api_call_cost"]
        assert per_call["model"] == "gpt-5.4"
        assert per_call[MODEL_FIELD] == MODEL and per_call[ID_FIELD] == ANSWER_ID
        (call,) = events[OBSERVABILITY_EVENT_REQUEST_COST]["calls"]
        assert call["model"] == "gpt-5.4"
        assert call[MODEL_FIELD] == MODEL and call[ID_FIELD] == ANSWER_ID

    def test_the_output_event_has_both_and_null_when_unknown(self) -> None:
        mw = LoggerBackedObservabilityMiddleware(ObservabilitySettingsModel())
        reported: dict[str, object] = {}
        mw._merge_result_summary_fields(
            dict_event_fields=reported, call_result_summary=_summary()
        )
        assert reported[MODEL_FIELD] == MODEL and reported[ID_FIELD] == ANSWER_ID
        unknown: dict[str, object] = {}
        mw._merge_result_summary_fields(
            dict_event_fields=unknown, call_result_summary=_summary(None, None)
        )
        assert unknown[MODEL_FIELD] is None and unknown[ID_FIELD] is None

    def test_caller_metadata_never_fills_an_unknown_value(self) -> None:
        mw = LoggerBackedObservabilityMiddleware(ObservabilitySettingsModel())
        fields: dict[str, object] = {}
        mw._merge_result_summary_fields(
            dict_event_fields=fields,
            call_result_summary=AiApiCallResultSummaryModel(
                provider_elapsed_ms=1.0,
                dict_metadata={MODEL_FIELD: "caller-set", ID_FIELD: "caller-id"},
            ),
        )
        assert fields[MODEL_FIELD] is None and fields[ID_FIELD] is None
        # The caller's values are kept under the collision prefix.
        assert fields[f"{OBSERVABILITY_METADATA_COLLISION_PREFIX}{MODEL_FIELD}"] == (
            "caller-set"
        )
        assert fields[f"{OBSERVABILITY_METADATA_COLLISION_PREFIX}{ID_FIELD}"] == (
            "caller-id"
        )

    def test_structured_log_records_export_both_by_default(self) -> None:
        extra = build_structured_extra(
            "ai_api_call_cost", {MODEL_FIELD: MODEL, ID_FIELD: ANSWER_ID}, ()
        )
        assert extra[f"ai_api_unified.{MODEL_FIELD}"] == MODEL
        assert extra[f"ai_api_unified.{ID_FIELD}"] == ANSWER_ID


# ── The span ────────────────────────────────────────────────────────────────


class TestSpan:
    def _attributes(self, summary: AiApiCallResultSummaryModel) -> dict[str, Any]:
        pytest.importorskip("opentelemetry.sdk")
        from tests.test_otel_instrumentation import _Telemetry

        telemetry = _Telemetry()
        execute_observed_call(
            observability_middleware=telemetry.middleware(),
            callable_build_call_context=lambda: _context(),
            callable_execute=lambda: "ok",
            callable_build_result_summary=lambda result, ms: summary,
        )
        (span,) = telemetry.finished()
        return dict(span.attributes)

    def test_response_model_and_id_follow_the_genai_conventions(self) -> None:
        attributes = self._attributes(_summary())
        assert attributes["gen_ai.request.model"] == "gpt-5.4"
        assert attributes["gen_ai.response.model"] == MODEL
        assert attributes["gen_ai.response.id"] == ANSWER_ID

    def test_nothing_reported_sets_neither_attribute(self) -> None:
        attributes = self._attributes(_summary(None, None))
        assert "gen_ai.response.model" not in attributes
        assert "gen_ai.response.id" not in attributes

    def test_a_stream_that_breaks_after_reporting_sets_neither(self) -> None:
        pytest.importorskip("opentelemetry.sdk")
        from tests.test_otel_instrumentation import _Telemetry

        def _broken_stream() -> Iterator[str]:
            yield "Hi"
            raise ConnectionError("the provider hung up")

        telemetry = _Telemetry()
        with pytest.raises(ConnectionError):
            list(
                execute_observed_streaming_call(
                    observability_middleware=telemetry.middleware(),
                    callable_build_call_context=lambda: _context(),
                    callable_open_stream=_broken_stream,
                    # What had arrived before the failure named the answer.
                    callable_build_result_summary=lambda ms: _summary(),
                )
            )
        (span,) = telemetry.finished()
        attributes = dict(span.attributes)
        assert attributes["error.type"] == "ConnectionError"
        assert "gen_ai.response.model" not in attributes
        assert "gen_ai.response.id" not in attributes
        # The usage that arrived is still there.
        assert attributes["gen_ai.usage.output_tokens"] == 500


# ── Each engine, blocking and streamed ──────────────────────────────────────

BEDROCK_METADATA: dict[str, Any] = {"ResponseMetadata": {"RequestId": ANSWER_ID}}
# What each engine's shared fixtures report: (model, answer id).
OPENAI_FIXTURE: dict[str, tuple[str, str]] = {
    "openai": ("m", "c"),
    "openai-responses": ("m", "r"),
}


def _with_gemini_identity(response: Any) -> Any:
    return response.model_copy(
        update={"model_version": MODEL, "response_id": ANSWER_ID}
    )


def _blocking_response(str_engine: str) -> Any:
    response: Any = ENGINES[str_engine].response()
    if str_engine == "google-gemini":
        return _with_gemini_identity(response)
    if str_engine == "bedrock":
        return {**response, **BEDROCK_METADATA}
    return response


def _expected(str_engine: str) -> tuple[str | None, str | None]:
    if str_engine == "bedrock":
        # Converse names no model in its response.
        return None, ANSWER_ID
    return OPENAI_FIXTURE.get(str_engine, (MODEL, ANSWER_ID))


def _only_call(report: AIRequestCostReport | None) -> AIRequestCostLineItem:
    assert report is not None
    (call,) = report.calls
    return call


@pytest.mark.parametrize("str_engine", list(ENGINES))
class TestEveryStreamingEngine:
    def test_a_blocking_turn(self, str_engine: str) -> None:
        engine = ENGINES[str_engine]
        client: Any = engine.make()
        engine.blocking_call(client).return_value = _blocking_response(str_engine)
        with request_cost_scope("unit") as scope:
            client.send_conversation("s", MESSAGES, tools=[TOOL])
        call = _only_call(scope.report)
        assert (call.provider_reported_model, call.provider_response_id) == (
            _expected(str_engine)
        )
        assert call.model == client.model_name

    def test_a_streamed_turn(self, str_engine: str) -> None:
        engine = ENGINES[str_engine]
        client: Any = engine.make()
        list_events: list[Any] = engine.events()
        if str_engine == "google-gemini":
            list_events = [_with_gemini_identity(event) for event in list_events]
        sdk_stream = _SdkStream(list_events)
        engine.stream_call(client).return_value = (
            {"stream": sdk_stream, **BEDROCK_METADATA}
            if str_engine == "bedrock"
            else sdk_stream
        )
        with request_cost_scope("unit") as scope:
            list(client.send_conversation_streaming("s", MESSAGES, tools=[TOOL]))
        call = _only_call(scope.report)
        assert (call.provider_reported_model, call.provider_response_id) == (
            _expected(str_engine)
        )

    def test_a_response_that_names_neither(self, str_engine: str) -> None:
        engine = ENGINES[str_engine]
        client: Any = engine.make()
        response: Any = engine.response()
        if str_engine in OPENAI_FIXTURE:
            response = response.model_copy(update={"model": "", "id": ""})
        engine.blocking_call(client).return_value = response
        with request_cost_scope("unit") as scope:
            client.send_conversation("s", MESSAGES, tools=[TOOL])
        call = _only_call(scope.report)
        assert call.provider_reported_model is None
        assert call.provider_response_id is None
        # The model asked for is still there, and was not copied over.
        assert call.model == client.model_name


class TestOpenAITextStream:
    def test_the_chunks_name_the_answer(self) -> None:
        client = _openai_client(AiOpenAICompletions)
        client.client.chat.completions.create.return_value = iter(
            [_chunk({"content": "Hi"}), _chunk({}, "stop"), _chunk(usage=CHAT_USAGE)]
        )
        with request_cost_scope("unit") as scope:
            assert "".join(client.send_prompt_streaming("hello")) == "Hi"
        call = _only_call(scope.report)
        assert (call.provider_reported_model, call.provider_response_id) == ("m", "c")

    def test_a_last_chunk_that_names_neither_keeps_what_came_before(self) -> None:
        client = _openai_client(AiOpenAICompletions)
        client.client.chat.completions.create.return_value = iter(
            [
                _chunk({"content": "Hi"}),
                _chunk({}, "stop"),
                _chunk(usage=CHAT_USAGE).model_copy(update={"id": "", "model": ""}),
            ]
        )
        with request_cost_scope("unit") as scope:
            assert "".join(client.send_prompt_streaming("hello")) == "Hi"
        call = _only_call(scope.report)
        assert (call.provider_reported_model, call.provider_response_id) == ("m", "c")

    def test_each_field_keeps_its_own_last_value(self) -> None:
        assert keep_provider_reported(None, {}) == {MODEL_FIELD: None, ID_FIELD: None}
        dict_kept = keep_provider_reported(
            None, {MODEL_FIELD: MODEL, ID_FIELD: "first"}
        )
        dict_kept = keep_provider_reported(
            dict_kept, {MODEL_FIELD: None, ID_FIELD: "second"}
        )
        assert dict_kept == {MODEL_FIELD: MODEL, ID_FIELD: "second"}

    def test_a_continued_answer_names_its_last_request(self) -> None:
        client = _openai_client(AiOpenAICompletions)

        def _completion(str_id: str, str_finish: str) -> ChatCompletion:
            return ChatCompletion.model_validate(
                {
                    "id": str_id,
                    "created": 1,
                    "model": MODEL,
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": str_finish,
                            "message": {"role": "assistant", "content": "Hi"},
                        }
                    ],
                    "usage": CHAT_USAGE,
                }
            )

        client.client.chat.completions.create.side_effect = [
            _completion("first", "length"),
            _completion("second", "stop"),
        ]
        with request_cost_scope("unit") as scope:
            assert client.send_prompt("hello") == "HiHi"
        call = _only_call(scope.report)
        assert call.provider_response_id == "second"
        assert call.provider_reported_model == MODEL


class TestOtherTextStreams:
    def test_gemini_keeps_what_an_earlier_chunk_named(self) -> None:
        engine = ENGINES["google-gemini"]
        client: Any = engine.make()
        engine.stream_call(client).return_value = iter(
            [
                _with_gemini_identity(_gemini({"text": "It is "})),
                # The last chunk has usage and a finish reason, and names neither.
                _gemini({"text": "sunny."}, finish="STOP"),
            ]
        )
        with request_cost_scope("unit") as scope:
            assert "".join(client.send_prompt_streaming("Weather?")) == "It is sunny."
        call = _only_call(scope.report)
        assert call.provider_reported_model == MODEL
        assert call.provider_response_id == ANSWER_ID

    def test_a_responses_stream_cut_off_at_the_limit_still_names_the_answer(
        self,
    ) -> None:
        engine = ENGINES["openai-responses"]
        client: Any = engine.make()
        list_events: list[Any] = [
            (
                SimpleNamespace(type="response.incomplete", response=event.response)
                if getattr(event, "type", "") == "response.completed"
                else event
            )
            for event in engine.events()
        ]
        assert any(event.type == "response.incomplete" for event in list_events)
        engine.stream_call(client).return_value = iter(list_events)
        with request_cost_scope("unit") as scope:
            list(client.send_prompt_streaming("hello"))
        call = _only_call(scope.report)
        assert (call.provider_reported_model, call.provider_response_id) == (
            OPENAI_FIXTURE["openai-responses"]
        )


class TestClaude:
    def _response(self, text: str = "Hello") -> Mock:
        response: Mock = _claude_response(text)
        response.id = ANSWER_ID
        response.model = MODEL
        return response

    def test_a_text_prompt(self) -> None:
        client = _claude_client()
        client.client.messages.create.return_value = self._response()
        with request_cost_scope("unit") as scope:
            client.send_prompt("Greet me")
        call = _only_call(scope.report)
        assert call.provider_reported_model == MODEL
        assert call.provider_response_id == ANSWER_ID
        assert call.model == "claude-opus-4-8"

    def test_a_conversation_turn(self) -> None:
        client = _claude_client()
        client.client.messages.create.return_value = self._response()
        with request_cost_scope("unit") as scope:
            client.send_conversation("s", MESSAGES)
        call = _only_call(scope.report)
        assert call.provider_reported_model == MODEL
        assert call.provider_response_id == ANSWER_ID

    def test_structured_output(self) -> None:
        client = _claude_client()
        client.client.messages.create.return_value = self._response('{"city": "Paris"}')
        with request_cost_scope("unit") as scope:
            client.send_structured_output(
                response_schema={
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                    "additionalProperties": False,
                },
                prompt="Where?",
            )
        call = _only_call(scope.report)
        assert call.provider_reported_model == MODEL
        assert call.provider_response_id == ANSWER_ID

    def test_a_streamed_turn_reads_the_opening_message(self) -> None:
        client = _claude_client()
        list_events: list[Any] = _claude_events()
        list_events[0].message.id = ANSWER_ID
        list_events[0].message.model = MODEL
        client.client.messages.create.return_value = iter(list_events)
        with request_cost_scope("unit") as scope:
            list(client.send_conversation_streaming("s", MESSAGES, tools=[TOOL]))
        call = _only_call(scope.report)
        assert call.provider_reported_model == MODEL
        assert call.provider_response_id == ANSWER_ID

    def test_a_response_that_names_neither(self) -> None:
        client = _claude_client()
        # A bare test double: its id and model are not strings.
        client.client.messages.create.return_value = _claude_response("Hello")
        with request_cost_scope("unit") as scope:
            client.send_prompt("Greet me")
        call = _only_call(scope.report)
        assert call.provider_reported_model is None
        assert call.provider_response_id is None
        assert call.model == "claude-opus-4-8"


# ── The record holds no text ────────────────────────────────────────────────

# Every field of the request record, reviewed to hold no prompt text, answer
# text, or exception message text: identifiers, counts, money, times, and
# fixed labels only. `tags` holds the caller's own correlation values.
REVIEWED_LINE_ITEM_FIELDS: frozenset[str] = frozenset(
    {
        "builtin_tool_unpriced",
        "builtin_tool_usd",
        "builtin_tool_uses",
        "cache_write_12h_tokens",
        "cache_write_1h_tokens",
        "cache_write_30m_tokens",
        "cache_write_5m_tokens",
        "cached_input_tokens",
        "call_id",
        "elapsed_ms",
        "error_type",
        "estimated",
        "fallback_reason",
        "input_tokens",
        "model",
        "operation",
        "outcome",
        "output_tokens",
        "pricing_effective_date",
        "pricing_source",
        "provider",
        "provider_engine",
        "provider_reported_model",
        "provider_response_id",
        "reasoning_tokens",
        "role",
        "route_method",
        "route_tier",
        "served",
        "turn_id",
        "usd_cost",
    }
)
REVIEWED_REPORT_FIELDS: frozenset[str] = frozenset(
    {
        "billed_calls",
        "cache_hit",
        "caller_id",
        "calls",
        "classifier_usd",
        "elapsed_ms",
        "estimated_calls",
        "failed_calls",
        "operation",
        "request_id",
        "served_by_engine",
        "served_by_method",
        "served_by_model",
        "served_by_tier",
        "session_id",
        "started_at_utc",
        "status",
        "tags",
        "total_usd",
        "unpriced_calls",
        "usd_saved",
        "wasted_usd",
        "workflow_id",
    }
)
REVIEW_MESSAGE: str = (
    "The request record gained or lost a field. A new field must hold no "
    "prompt text, answer text, or exception message text (and no digest of "
    "any of them). Once checked, add it to the reviewed set in this test."
)
MARKER: str = "zq-marker-7f3a"


def _marked_chat_response() -> Any:
    return ChatCompletion.model_validate(
        {
            "id": "c",
            "created": 1,
            "model": "m",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": f"answer {MARKER}"},
                }
            ],
            "usage": CHAT_USAGE,
        }
    )


class TestTheRecordHoldsNoText:
    def test_every_field_was_reviewed(self) -> None:
        assert (
            set(AIRequestCostLineItem.model_fields) == REVIEWED_LINE_ITEM_FIELDS
        ), REVIEW_MESSAGE
        assert (
            set(AIRequestCostReport.model_fields) == REVIEWED_REPORT_FIELDS
        ), REVIEW_MESSAGE

    def test_the_event_adds_no_field_of_its_own(self) -> None:
        with request_cost_scope("unit") as scope:
            execute_observed_call(
                observability_middleware=NoOpObservabilityMiddleware(),
                callable_build_call_context=lambda: _context(),
                callable_execute=lambda: "ok",
                callable_build_result_summary=lambda result, ms: _summary(),
            )
        report = scope.report
        assert report is not None
        dict_event: dict[str, Any] = report.to_event_fields()
        (call,) = dict_event["calls"]
        assert set(call) <= REVIEWED_LINE_ITEM_FIELDS, REVIEW_MESSAGE
        # The event's own keys are derived from reviewed fields.
        derived: set[str] = {
            "calls_count",
            "currency",
            "event_time_utc",
            "purpose",
            "served_by",
            "service",
            "tenant",
        }
        top_level: set[str] = {key for key in dict_event if not key.startswith("tag_")}
        assert top_level <= (REVIEWED_REPORT_FIELDS | derived), REVIEW_MESSAGE

    def test_prompt_answer_and_error_text_stay_out(
        self, cost_capture: _CaptureHandler
    ) -> None:
        mw = LoggerBackedObservabilityMiddleware(
            ObservabilitySettingsModel(emit_cost=True)
        )
        client = _openai_client(AiOpenAICompletions)
        client._observability_middleware = mw
        list_messages: list[dict[str, Any]] = [
            {"role": "user", "content": f"prompt {MARKER}"}
        ]
        error: Exception = _openai_error()
        error.message = f"provider said {MARKER}"  # type: ignore[attr-defined]
        error.args = (f"provider said {MARKER}",)
        list_reports: list[AIRequestCostReport] = []
        with patch(
            "ai_api_unified.middleware.observability.get_observability_middleware",
            return_value=mw,
        ):
            client.client.chat.completions.create.return_value = _marked_chat_response()
            with request_cost_scope("unit") as scope_ok:
                turn = client.send_conversation(f"system {MARKER}", list_messages)
            assert MARKER in (turn.text or "")
            list_reports.append(scope_ok.report)
            client.client.chat.completions.create.side_effect = error
            with pytest.raises(Exception) as raised:
                with request_cost_scope("unit") as scope_failed:
                    client.send_conversation(f"system {MARKER}", list_messages)
            assert MARKER in str(raised.value) or MARKER in str(raised.value.__cause__)
            list_reports.append(scope_failed.report)
        assert [report.status for report in list_reports] == ["ok", "error"]
        assert list_reports[1].calls[0].error_type
        # Loop over both requests: the record object and its event payload.
        for report in list_reports:
            assert MARKER not in report.model_dump_json()
            assert MARKER not in json.dumps(report.to_event_fields())
        # Every event the cost topic received, per call and per request.
        assert {r.args[0] for r in cost_capture.records} >= {
            "ai_api_call_cost",
            OBSERVABILITY_EVENT_REQUEST_COST,
        }
        for record in cost_capture.records:
            assert MARKER not in json.dumps(record.args[1], default=str)
