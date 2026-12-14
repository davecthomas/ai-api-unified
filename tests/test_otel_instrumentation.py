# test_otel_instrumentation.py
"""
OpenTelemetry spans and metrics on provider calls, checked with the SDK's
in-memory exporters: GenAI attribute names, parent and child spans, errors and
cancellation, streaming, and the off and not-installed cases.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("opentelemetry.sdk")

from opentelemetry import trace  # noqa: E402
from opentelemetry.sdk.metrics import MeterProvider  # noqa: E402
from opentelemetry.sdk.metrics.export import InMemoryMetricReader  # noqa: E402
from opentelemetry.sdk.trace import TracerProvider  # noqa: E402
from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (  # noqa: E402
    InMemorySpanExporter,
)
from opentelemetry.trace import SpanKind, StatusCode  # noqa: E402

from ai_api_unified.middleware import otel_instrumentation  # noqa: E402
from ai_api_unified.middleware.middleware_config import (  # noqa: E402
    ObservabilitySettingsModel,
)
from ai_api_unified.middleware.observability import (  # noqa: E402
    LoggerBackedObservabilityMiddleware,
)
from ai_api_unified.middleware.observability_runtime import (  # noqa: E402
    AiApiCallContextModel,
    AiApiCallResultSummaryModel,
    execute_observed_async_call,
    execute_observed_call,
    execute_observed_streaming_call,
)
from ai_api_unified.middleware.otel_instrumentation import (  # noqa: E402
    SCHEMA_URL,
    OtelInstrumentation,
)

SECRET: str = "secret prompt text"


class _Telemetry:
    def __init__(self) -> None:
        self.spans = InMemorySpanExporter()
        self.tracer_provider = TracerProvider()
        self.tracer_provider.add_span_processor(SimpleSpanProcessor(self.spans))
        self.reader = InMemoryMetricReader()
        self.meter_provider = MeterProvider(metric_readers=[self.reader])
        self.instrumentation = OtelInstrumentation(
            self.tracer_provider, self.meter_provider
        )

    def middleware(self, **settings: Any) -> LoggerBackedObservabilityMiddleware:
        middleware = LoggerBackedObservabilityMiddleware(
            ObservabilitySettingsModel(**{"opentelemetry": True, **settings})
        )
        middleware.otel_instrumentation = self.instrumentation
        return middleware

    def finished(self) -> list[Any]:
        return list(self.spans.get_finished_spans())

    def metrics(self) -> dict[str, list[Any]]:
        dict_points: dict[str, list[Any]] = {}
        data = self.reader.get_metrics_data()
        for resource_metrics in data.resource_metrics if data else []:
            for scope_metrics in resource_metrics.scope_metrics:
                for metric in scope_metrics.metrics:
                    dict_points.setdefault(metric.name, []).extend(
                        metric.data.data_points
                    )
        return dict_points


@pytest.fixture
def telemetry() -> _Telemetry:
    return _Telemetry()


def _context(
    capability: str = "completions",
    provider_vendor: str = "openai",
    operation: str = "send_prompt",
    **metadata: Any,
) -> AiApiCallContextModel:
    return AiApiCallContextModel(
        call_id="call-1",
        event_time_utc=datetime.now(timezone.utc),
        capability=capability,
        operation=operation,
        provider_vendor=provider_vendor,
        provider_engine=provider_vendor,
        model_name="gpt-5.4",
        model_version=None,
        direction="input",
        originating_caller_id="caller-1",
        dict_metadata={"max_response_tokens": 256, **metadata},
    )


def _summary(*_: Any) -> AiApiCallResultSummaryModel:
    return AiApiCallResultSummaryModel(
        provider_elapsed_ms=5.0,
        provider_prompt_tokens=1000,
        provider_completion_tokens=200,
        provider_cached_input_tokens=400,
        provider_cache_write_5m_tokens=50,
        provider_reasoning_tokens=30,
        finish_reason="stop",
    )


def _call(middleware: Any, callable_execute: Any, **context: Any) -> Any:
    return execute_observed_call(
        observability_middleware=middleware,
        callable_build_call_context=lambda: _context(**context),
        callable_execute=callable_execute,
        callable_build_result_summary=_summary,
    )


class TestInferenceSpan:
    def test_attributes_follow_the_genai_conventions(
        self, telemetry: _Telemetry
    ) -> None:
        assert _call(telemetry.middleware(), lambda: "answer") == "answer"
        (span,) = telemetry.finished()
        assert span.name == "chat gpt-5.4"
        assert span.kind == SpanKind.CLIENT
        assert span.instrumentation_scope.schema_url == SCHEMA_URL
        assert span.status.status_code == StatusCode.UNSET
        attributes = dict(span.attributes)
        assert attributes["gen_ai.operation.name"] == "chat"
        assert attributes["gen_ai.provider.name"] == "openai"
        assert attributes["gen_ai.request.model"] == "gpt-5.4"
        assert attributes["gen_ai.request.max_tokens"] == 256
        # Input includes cache reads (already in the prompt count) and writes.
        assert attributes["gen_ai.usage.input_tokens"] == 1050
        assert attributes["gen_ai.usage.cache_read.input_tokens"] == 400
        assert attributes["gen_ai.usage.cache_write.input_tokens"] == 50
        assert attributes["gen_ai.usage.output_tokens"] == 200
        assert attributes["gen_ai.usage.reasoning.output_tokens"] == 30
        assert attributes["gen_ai.response.finish_reasons"] == ("stop",)
        assert "gen_ai.request.stream" not in attributes
        assert "gen_ai.conversation.id" not in attributes
        assert "caller-1" not in repr(attributes)

    def test_openai_cache_writes_are_already_in_the_input(
        self, telemetry: _Telemetry
    ) -> None:
        execute_observed_call(
            observability_middleware=telemetry.middleware(),
            callable_build_call_context=lambda: _context(),
            callable_execute=lambda: "answer",
            callable_build_result_summary=lambda *_: AiApiCallResultSummaryModel(
                provider_elapsed_ms=5.0,
                provider_prompt_tokens=1000,
                provider_cache_write_30m_tokens=300,
                provider_cache_write_12h_tokens=200,
            ),
        )
        (span,) = telemetry.finished()
        assert span.attributes["gen_ai.usage.input_tokens"] == 1000
        assert span.attributes["gen_ai.usage.cache_write.input_tokens"] == 500

    def test_metrics_carry_duration_and_tokens(self, telemetry: _Telemetry) -> None:
        _call(telemetry.middleware(), lambda: "answer")
        dict_points = telemetry.metrics()
        (duration,) = dict_points["gen_ai.client.inference.duration"]
        assert duration.count == 1
        assert dict(duration.attributes) == {
            "gen_ai.operation.name": "chat",
            "gen_ai.provider.name": "openai",
            "gen_ai.request.model": "gpt-5.4",
        }
        (usage_input,) = dict_points["gen_ai.client.inference.usage.input_tokens"]
        assert usage_input.value == 1050
        assert usage_input.attributes["gen_ai.token.modality"] == "unknown"
        (per_call_output,) = dict_points[
            "gen_ai.client.inference.operation.output_tokens"
        ]
        assert per_call_output.sum == 200
        assert "gen_ai.client.inference.time_to_first_chunk" not in dict_points

    def test_the_span_nests_between_the_caller_and_the_provider_sdk(
        self, telemetry: _Telemetry
    ) -> None:
        tracer = telemetry.tracer_provider.get_tracer("test")

        def _provider_sdk_call() -> str:
            with tracer.start_as_current_span("provider sdk http"):
                return "answer"

        with tracer.start_as_current_span("application request"):
            _call(telemetry.middleware(), _provider_sdk_call)
        by_name = {span.name: span for span in telemetry.finished()}
        ours = by_name["chat gpt-5.4"]
        assert ours.parent.span_id == by_name["application request"].context.span_id
        assert by_name["provider sdk http"].parent.span_id == ours.context.span_id

    @pytest.mark.parametrize(
        "provider_vendor,str_expected",
        [("bedrock", "aws.bedrock"), ("google", "gcp.gen_ai"), ("voyage", "voyage")],
    )
    def test_provider_names(
        self, telemetry: _Telemetry, provider_vendor: str, str_expected: str
    ) -> None:
        _call(telemetry.middleware(), lambda: "x", provider_vendor=provider_vendor)
        (span,) = telemetry.finished()
        assert span.attributes["gen_ai.provider.name"] == str_expected

    def test_conversation_id_needs_the_allowlist(self, telemetry: _Telemetry) -> None:
        _call(telemetry.middleware(), lambda: "x", session_id="session-1")
        _call(
            telemetry.middleware(structured_field_allowlist=["session_id"]),
            lambda: "x",
            session_id="session-1",
        )
        first, second = telemetry.finished()
        assert "gen_ai.conversation.id" not in first.attributes
        assert second.attributes["gen_ai.conversation.id"] == "session-1"

    @pytest.mark.parametrize(
        ("list_allowlist", "dict_expected"),
        [
            ([], {}),
            (["tag_feature"], {"ai_api_unified.tag.feature": "summaries"}),
            (
                ["tag_*"],
                {
                    "ai_api_unified.tag.feature": "summaries",
                    "ai_api_unified.tag.ab_bucket": "b",
                },
            ),
        ],
    )
    def test_caller_tags_label_spans_only_when_allowed(
        self,
        telemetry: _Telemetry,
        list_allowlist: list[str],
        dict_expected: dict[str, str],
    ) -> None:
        execute_observed_call(
            observability_middleware=telemetry.middleware(
                structured_field_allowlist=list_allowlist
            ),
            callable_build_call_context=lambda: dataclasses.replace(
                _context(), dict_tags={"feature": "summaries", "ab_bucket": "b"}
            ),
            callable_execute=lambda: "x",
            callable_build_result_summary=_summary,
        )
        (span,) = telemetry.finished()
        assert {
            key: value
            for key, value in span.attributes.items()
            if key.startswith("ai_api_unified.tag.")
        } == dict_expected
        # Tags never label metrics: each value would start a new series.
        for list_points in telemetry.metrics().values():
            for point in list_points:
                assert not any(
                    str(key).startswith("ai_api_unified.tag.")
                    for key in point.attributes
                )


class TestOtherOperations:
    def test_embeddings_use_the_embeddings_metric(self, telemetry: _Telemetry) -> None:
        _call(telemetry.middleware(), lambda: [0.1], capability="embeddings")
        (span,) = telemetry.finished()
        assert span.name == "embeddings gpt-5.4"
        dict_points = telemetry.metrics()
        assert "gen_ai.client.embeddings.duration" in dict_points
        (tokens,) = dict_points["gen_ai.client.embeddings.operation.input_tokens"]
        assert tokens.sum == 1050
        assert "gen_ai.client.inference.duration" not in dict_points

    def test_images_are_generate_content(self, telemetry: _Telemetry) -> None:
        _call(telemetry.middleware(), lambda: b"png", capability="images")
        (span,) = telemetry.finished()
        assert span.attributes["gen_ai.operation.name"] == "generate_content"
        assert "gen_ai.client.inference.duration" in telemetry.metrics()

    def test_classification_uses_the_generic_metric(
        self, telemetry: _Telemetry
    ) -> None:
        _call(telemetry.middleware(), lambda: "label", capability="classification")
        dict_points = telemetry.metrics()
        (duration,) = dict_points["gen_ai.client.operation.duration"]
        assert duration.attributes["gen_ai.operation.name"] == "classification"
        assert "gen_ai.client.inference.usage.input_tokens" not in dict_points


class TestFailures:
    def test_an_error_sets_status_type_and_event_without_the_message(
        self, telemetry: _Telemetry, caplog: pytest.LogCaptureFixture
    ) -> None:
        def _fail() -> str:
            raise TimeoutError(SECRET)

        caplog.set_level(logging.WARNING, logger="ai_api_unified.otel")
        with pytest.raises(TimeoutError, match=SECRET):
            _call(telemetry.middleware(), _fail)
        (span,) = telemetry.finished()
        assert span.status.status_code == StatusCode.ERROR
        assert span.status.description == "TimeoutError"
        assert span.attributes["error.type"] == "TimeoutError"
        assert span.events == ()
        (duration,) = telemetry.metrics()["gen_ai.client.inference.duration"]
        assert duration.attributes["error.type"] == "TimeoutError"
        (event,) = [r for r in caplog.records if r.name == "ai_api_unified.otel"]
        assert event.getMessage() == "gen_ai.client.inference.exception"
        assert getattr(event, "otel.event.name") == "gen_ai.client.inference.exception"
        assert getattr(event, "exception.type") == "TimeoutError"
        assert event.exc_info is None
        assert SECRET not in repr(vars(event)) + repr(dict(span.attributes))

    def test_cancellation_ends_the_span(self, telemetry: _Telemetry) -> None:
        async def _cancelled() -> str:
            raise asyncio.CancelledError()

        async def _run() -> None:
            await execute_observed_async_call(
                observability_middleware=telemetry.middleware(),
                callable_build_call_context=_context,
                callable_execute=_cancelled,
                callable_build_result_summary=_summary,
            )

        with pytest.raises(asyncio.CancelledError):
            asyncio.run(_run())
        (span,) = telemetry.finished()
        assert span.attributes["error.type"] == "CancelledError"

    def test_async_success(self, telemetry: _Telemetry) -> None:
        async def _answer() -> str:
            return "answer"

        assert (
            asyncio.run(
                execute_observed_async_call(
                    observability_middleware=telemetry.middleware(),
                    callable_build_call_context=_context,
                    callable_execute=_answer,
                    callable_build_result_summary=_summary,
                )
            )
            == "answer"
        )
        (span,) = telemetry.finished()
        assert span.attributes["gen_ai.usage.output_tokens"] == 200

    def test_a_broken_tracer_never_reaches_the_call(
        self, telemetry: _Telemetry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _broken(*_: Any, **__: Any) -> Any:
            raise RuntimeError("exporter misconfigured")

        monkeypatch.setattr(telemetry.instrumentation, "start", _broken)
        assert _call(telemetry.middleware(), lambda: "answer") == "answer"
        assert telemetry.finished() == []


class TestStreaming:
    def _stream(self, telemetry: _Telemetry, list_spans_seen: list[Any]) -> Any:
        def _open() -> Any:
            yield ""
            yield "a"
            yield "b"

        return execute_observed_streaming_call(
            observability_middleware=telemetry.middleware(),
            callable_build_call_context=_context,
            callable_open_stream=_open,
            callable_build_result_summary=lambda _ms: _summary(),
        )

    def test_stream_span_and_first_chunk(self, telemetry: _Telemetry) -> None:
        list_current: list[Any] = []
        list_chunks: list[str] = []
        for str_chunk in self._stream(telemetry, list_current):
            list_chunks.append(str_chunk)
            # The caller's code between chunks runs outside the call's span.
            list_current.append(trace.get_current_span())
        assert list_chunks == ["", "a", "b"]
        (span,) = telemetry.finished()
        assert all(current is not span for current in list_current)
        assert all(not current.get_span_context().is_valid for current in list_current)
        assert span.attributes["gen_ai.request.stream"] is True
        assert span.attributes["gen_ai.response.time_to_first_chunk"] >= 0
        assert "gen_ai.client.inference.time_to_first_chunk" in telemetry.metrics()

    def test_an_abandoned_stream_is_interrupted(self, telemetry: _Telemetry) -> None:
        stream = self._stream(telemetry, [])
        next(stream)
        next(stream)
        stream.close()
        (span,) = telemetry.finished()
        assert span.attributes["gen_ai.response.finish_reasons"] == ("interrupted",)
        assert span.status.status_code == StatusCode.UNSET


class TestReviewFixes:
    def test_duration_buckets_follow_v0_1_0(self, telemetry: _Telemetry) -> None:
        _call(telemetry.middleware(), lambda: "x")
        (duration,) = telemetry.metrics()["gen_ai.client.inference.duration"]
        assert tuple(duration.explicit_bounds) == (
            0.01,
            0.02,
            0.04,
            0.08,
            0.16,
            0.32,
            0.64,
            1.28,
            2.56,
            5.12,
            10.24,
            20.48,
            40.96,
            81.92,
        )

    def test_a_failed_call_records_zero_per_call_tokens(
        self, telemetry: _Telemetry
    ) -> None:
        def _fail() -> str:
            raise TimeoutError("slow")

        with pytest.raises(TimeoutError):
            _call(telemetry.middleware(), _fail)
        dict_points = telemetry.metrics()
        for str_name in (
            "gen_ai.client.inference.operation.input_tokens",
            "gen_ai.client.inference.operation.output_tokens",
        ):
            (point,) = dict_points[str_name]
            assert (point.count, point.sum) == (1, 0)
        # The counters record only positive usage.
        assert "gen_ai.client.inference.usage.input_tokens" not in dict_points

    @pytest.mark.parametrize(
        "capability,operation,str_expected",
        [
            ("completions", "count_tokens", "count_tokens"),
            ("videos", "download_video_result", "fetch_response"),
        ],
    )
    def test_non_inference_operations_report_no_usage(
        self,
        telemetry: _Telemetry,
        capability: str,
        operation: str,
        str_expected: str,
    ) -> None:
        _call(
            telemetry.middleware(),
            lambda: 1000,
            capability=capability,
            operation=operation,
        )
        (span,) = telemetry.finished()
        assert span.attributes["gen_ai.operation.name"] == str_expected
        assert not any(key.startswith("gen_ai.usage.") for key in span.attributes)
        dict_points = telemetry.metrics()
        assert "gen_ai.client.operation.duration" in dict_points
        assert "gen_ai.client.inference.duration" not in dict_points
        assert not any("usage" in str_name for str_name in dict_points)

    def test_activation_failure_still_runs_the_call_once(
        self, telemetry: _Telemetry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _broken(*_: Any) -> Any:
            raise RuntimeError("context broken")

        monkeypatch.setattr(
            telemetry.instrumentation,
            "context",
            SimpleNamespace(attach=_broken, detach=_broken),
        )
        list_runs: list[int] = []

        def _answer() -> str:
            list_runs.append(1)
            return "answer"

        def _fail() -> str:
            list_runs.append(1)
            raise ValueError("provider error")

        assert _call(telemetry.middleware(), _answer) == "answer"
        with pytest.raises(ValueError, match="provider error"):
            _call(telemetry.middleware(), _fail)
        assert list_runs == [1, 1]
        assert len(telemetry.finished()) == 2

    def test_a_failed_stream_keeps_usage_already_received(
        self, telemetry: _Telemetry
    ) -> None:
        def _open() -> Any:
            yield "a"
            raise ConnectionError("dropped")

        stream = execute_observed_streaming_call(
            observability_middleware=telemetry.middleware(),
            callable_build_call_context=_context,
            callable_open_stream=_open,
            callable_build_result_summary=lambda _ms: _summary(),
        )
        with pytest.raises(ConnectionError):
            list(stream)
        (span,) = telemetry.finished()
        assert span.attributes["error.type"] == "ConnectionError"
        assert span.attributes["gen_ai.usage.input_tokens"] == 1050


class TestOffAndMissing:
    def test_off_by_default(self, telemetry: _Telemetry) -> None:
        middleware = LoggerBackedObservabilityMiddleware(ObservabilitySettingsModel())
        middleware.otel_instrumentation = telemetry.instrumentation
        assert _call(middleware, lambda: "answer") == "answer"
        assert telemetry.finished() == []

    def test_missing_api_logs_once_and_records_nothing(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        def _missing(*_: Any, **__: Any) -> Any:
            raise ImportError("No module named 'opentelemetry'")

        monkeypatch.setattr(otel_instrumentation, "OtelInstrumentation", _missing)
        monkeypatch.setattr(otel_instrumentation, "_INSTRUMENTATION", None)
        monkeypatch.setattr(otel_instrumentation, "_BOOL_UNAVAILABLE", False)
        middleware = LoggerBackedObservabilityMiddleware(
            ObservabilitySettingsModel(opentelemetry=True)
        )
        assert _call(middleware, lambda: "one") == "one"
        assert _call(middleware, lambda: "two") == "two"
        assert (
            sum(
                "ai-api-unified[otel]" in record.getMessage()
                for record in caplog.records
            )
            == 1
        )


class _IdentityPii:
    def process_input(self, text: str) -> str:
        return text

    def process_output(self, text: str) -> str:
        return text


def test_an_openai_engine_call_is_one_span_across_continuations(
    telemetry: _Telemetry,
) -> None:
    pytest.importorskip("openai")
    from ai_api_unified.completions.ai_openai_completions import AiOpenAICompletions

    list_provider_calls: list[str] = []
    list_responses: list[Any] = [
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason=str_finish,
                    message=SimpleNamespace(content=str_text, function_call=None),
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=int_prompt,
                completion_tokens=int_completion,
                total_tokens=int_prompt + int_completion,
            ),
        )
        for str_text, str_finish, int_prompt, int_completion in (
            ("Hello", "length", 10, 3),
            (" world", "stop", 1, 2),
        )
    ]

    def _create(**_: Any) -> Any:
        list_provider_calls.append(trace.get_current_span().get_span_context().span_id)
        return list_responses.pop(0)

    client: AiOpenAICompletions = object.__new__(AiOpenAICompletions)
    client.client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_create))
    )
    client.completions_model = "gpt-5.4"
    client.model = "gpt-5.4"
    client.user = "caller-1"
    client._observability_middleware = telemetry.middleware()
    client.pii_middleware = _IdentityPii()

    assert client.send_prompt(SECRET) == "Hello world"
    (span,) = telemetry.finished()
    assert span.name == "chat gpt-5.4"
    # Both provider requests ran with the call's span current.
    assert list_provider_calls == [span.context.span_id] * 2
    assert span.attributes["gen_ai.usage.input_tokens"] == 11
    assert span.attributes["gen_ai.usage.output_tokens"] == 5
    assert span.attributes["gen_ai.response.finish_reasons"] == ("stop",)
    assert SECRET not in repr(dict(span.attributes))
