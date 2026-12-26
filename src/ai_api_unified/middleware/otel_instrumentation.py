"""
OpenTelemetry spans and metrics for provider calls, using the GenAI semantic
conventions (semantic-conventions-genai v0.1.0, Development status).

Only the OpenTelemetry API is used, from the `otel` extra. The application
installs the SDK and sets the tracer and meter providers. Without the API
installed, nothing is recorded.

What is recorded, and what is not:

- One CLIENT span per provider call, covering its retries. Completions use
  `chat`; images, videos, and text to speech use `generate_content`;
  embeddings use `embeddings`; classification uses the custom
  `classification`. Provider token counting (`count_tokens`) and fetching a
  finished video (`fetch_response`) are not inference: they use the generic
  duration metric and report no token usage.
- Usage, finish reason, streaming time to first chunk, and `error.type`.
- Duration and token metrics. Token counters use the modality `unknown`,
  because providers do not report the split.
- An exception event, logged through standard logging with
  `otel.event.name`, carrying the exception type only.
- No prompt, response, or exception message. `gen_ai.conversation.id` is set
  only when `session_id` is in `structured_field_allowlist`.
- Caller tags as `ai_api_unified.tag.<name>` span attributes, each only when
  its `tag_<name>` field, or `tag_*`, is in `structured_field_allowlist`.
  Tags never label metrics.
"""

from __future__ import annotations

import contextlib
import logging
import time
from collections.abc import Collection, Iterator, Mapping
from typing import TYPE_CHECKING, Any

from .structured_logging import (
    OTEL_EVENT_NAME_FIELD,
    TAG_FIELD_PREFIX,
    is_field_allowed,
)

if TYPE_CHECKING:
    from .observability_runtime import (
        AiApiCallContextModel,
        AiApiCallResultSummaryModel,
    )

_LOGGER: logging.Logger = logging.getLogger(__name__)
# Exception events go through standard logging so an application's log
# exporter correlates them with the active span.
EVENT_LOGGER: logging.Logger = logging.getLogger("ai_api_unified.otel")

INSTRUMENTATION_NAME: str = "ai_api_unified"
SCHEMA_URL: str = "https://opentelemetry.io/schemas/semconv-genai-dev/0.1.0-dev"

OPERATION_CHAT: str = "chat"
OPERATION_EMBEDDINGS: str = "embeddings"
OPERATION_GENERATE_CONTENT: str = "generate_content"
OPERATION_CLASSIFICATION: str = "classification"
DICT_OPERATION_BY_CAPABILITY: dict[str, str] = {
    "completions": OPERATION_CHAT,
    "embeddings": OPERATION_EMBEDDINGS,
    "embedding": OPERATION_EMBEDDINGS,
    "images": OPERATION_GENERATE_CONTENT,
    "videos": OPERATION_GENERATE_CONTENT,
    "tts": OPERATION_GENERATE_CONTENT,
    "voice": OPERATION_GENERATE_CONTENT,
    "speech_to_text": OPERATION_GENERATE_CONTENT,
    "classification": OPERATION_CLASSIFICATION,
    # A live spoken conversation is a chat, one span per session.
    "speech_to_speech": OPERATION_CHAT,
}
FROZENSET_INFERENCE_OPERATIONS: frozenset[str] = frozenset(
    {OPERATION_CHAT, OPERATION_GENERATE_CONTENT}
)
# Well-known gen_ai.provider.name values. Google calls use gcp.gen_ai, the
# value for an unknown Google backend, because one engine serves both the
# Gemini API and Vertex AI. Other vendors keep the library's label.
DICT_PROVIDER_NAME_BY_VENDOR: dict[str, str] = {
    "openai": "openai",
    "anthropic": "anthropic",
    "bedrock": "aws.bedrock",
    "google": "gcp.gen_ai",
    "azure_openai": "azure.ai.openai",
}

# Operations that are not inference: provider token counting, and fetching a
# finished video. They use the generic duration metric and report no usage.
OPERATION_COUNT_TOKENS: str = "count_tokens"
OPERATION_FETCH_RESPONSE: str = "fetch_response"
DICT_OPERATION_BY_LIBRARY_OPERATION: dict[str, str] = {
    "count_tokens": OPERATION_COUNT_TOKENS,
    "download_video_result": OPERATION_FETCH_RESPONSE,
}
FROZENSET_NO_USAGE_OPERATIONS: frozenset[str] = frozenset(
    {OPERATION_COUNT_TOKENS, OPERATION_FETCH_RESPONSE}
)

# Bucket boundaries from semantic-conventions-genai v0.1.0: 0.01 s doubling
# to 81.92 s for every duration metric.
DURATION_BUCKETS: tuple[float, ...] = tuple(
    round(0.01 * 2**exponent, 2) for exponent in range(14)
)
TOKEN_BUCKETS: tuple[int, ...] = tuple(4**exponent for exponent in range(14))
TOKEN_MODALITY_UNKNOWN: str = "unknown"
SESSION_ID_FIELD: str = "session_id"
# A caller tag `<name>` labels a span as `ai_api_unified.tag.<name>`.
SPAN_TAG_ATTRIBUTE_PREFIX: str = "ai_api_unified.tag."
FINISH_REASON_INTERRUPTED: str = "interrupted"


def _positive(value: int | None) -> int | None:
    """Returns the count when it is above zero, else None."""
    # Normal return: metrics and attributes record only positive counts.
    return value if value is not None and value > 0 else None


class OtelCallSpan:
    """
    The span and timing for one provider call. Every method fails open: an
    error here is logged and never reaches the call.
    """

    def __init__(
        self,
        instrumentation: OtelInstrumentation,
        span: Any,
        dict_metric_attributes: dict[str, Any],
        str_operation: str,
        bool_streaming: bool,
    ) -> None:
        self._instrumentation: OtelInstrumentation = instrumentation
        self._span: Any = span
        self._dict_metric_attributes: dict[str, Any] = dict_metric_attributes
        self._str_operation: str = str_operation
        self._bool_streaming: bool = bool_streaming
        self._float_started: float = time.perf_counter()
        self._float_first_chunk_s: float | None = None
        self._bool_ended: bool = False

    @contextlib.contextmanager
    def activate(self) -> Iterator[None]:
        """
        Makes the span current for the code inside, so provider SDK spans
        and logs nest under it. Used only around code that does not yield.

        Fails open: when attaching or detaching the span fails, the code
        inside still runs once and its result or exception is unchanged.
        """
        token: Any = None
        try:
            token = self._instrumentation.context.attach(
                self._instrumentation.trace.set_span_in_context(self._span)
            )
        except Exception as error:
            _LOGGER.warning(
                "otel_span_activate_failed error_type=%s", type(error).__name__
            )
        try:
            yield
        finally:
            if token is not None:
                try:
                    self._instrumentation.context.detach(token)
                except Exception as error:
                    _LOGGER.warning(
                        "otel_span_deactivate_failed error_type=%s",
                        type(error).__name__,
                    )

    def note_chunk(self, str_chunk: str) -> None:
        """Records the time to the first non-empty streamed chunk."""
        if self._float_first_chunk_s is not None or not str_chunk:
            # Early return: already recorded, or not a chunk with output.
            return None
        self._float_first_chunk_s = time.perf_counter() - self._float_started
        # Normal return after recording the first chunk time.
        return None

    def end_ok(
        self,
        summary: AiApiCallResultSummaryModel | None,
        *,
        bool_interrupted: bool = False,
    ) -> None:
        """Ends a call that returned, or a stream the caller closed early."""
        self._end(summary, None, bool_interrupted=bool_interrupted)
        # Normal return after ending the span.
        return None

    def end_error(
        self,
        exception: BaseException,
        summary: AiApiCallResultSummaryModel | None = None,
    ) -> None:
        """Ends a failed call; `summary` holds any usage the provider billed."""
        self._end(summary, exception, bool_interrupted=False)
        # Normal return after ending the span.
        return None

    def _end(
        self,
        summary: AiApiCallResultSummaryModel | None,
        exception: BaseException | None,
        *,
        bool_interrupted: bool,
    ) -> None:
        if self._bool_ended:
            # Early return: each span ends once.
            return None
        self._bool_ended = True
        try:
            self._instrumentation.finish(
                self, summary, exception, bool_interrupted=bool_interrupted
            )
        except Exception as error:
            _LOGGER.warning("otel_span_end_failed error_type=%s", type(error).__name__)
            try:
                self._span.end()
            except Exception:
                # The span is lost; the call still succeeds or raises as before.
                pass
        # Normal return after ending the span.
        return None


class OtelInstrumentation:
    """
    Creates spans and records metrics through the OpenTelemetry API.

    Args:
        tracer_provider: Provider to use instead of the global one, for tests.
        meter_provider: Provider to use instead of the global one, for tests.
    """

    def __init__(self, tracer_provider: Any = None, meter_provider: Any = None) -> None:
        from opentelemetry import context, metrics, trace

        from ai_api_unified.__version__ import __version__

        self.context: Any = context
        self.trace: Any = trace
        self._status: Any = trace.Status
        self._status_error: Any = trace.StatusCode.ERROR
        self._kind_client: Any = trace.SpanKind.CLIENT
        self._tracer: Any = trace.get_tracer(
            INSTRUMENTATION_NAME,
            __version__,
            tracer_provider=tracer_provider,
            schema_url=SCHEMA_URL,
        )
        meter: Any = metrics.get_meter(
            INSTRUMENTATION_NAME,
            __version__,
            meter_provider=meter_provider,
            schema_url=SCHEMA_URL,
        )

        def _histogram(str_name: str, str_unit: str, str_description: str, buckets):
            try:
                # Normal return with the spec's bucket boundaries.
                return meter.create_histogram(
                    str_name,
                    unit=str_unit,
                    description=str_description,
                    explicit_bucket_boundaries_advisory=list(buckets),
                )
            except TypeError:
                # Early return: an API release before bucket advice.
                return meter.create_histogram(
                    str_name, unit=str_unit, description=str_description
                )

        def _counter(str_name: str, str_description: str):
            # Normal return with a token counter.
            return meter.create_counter(
                str_name, unit="{token}", description=str_description
            )

        self._inference_duration = _histogram(
            "gen_ai.client.inference.duration",
            "s",
            "GenAI client inference operation duration.",
            DURATION_BUCKETS,
        )
        self._time_to_first_chunk = _histogram(
            "gen_ai.client.inference.time_to_first_chunk",
            "s",
            "Time to the first chunk of a streaming response.",
            DURATION_BUCKETS,
        )
        self._embeddings_duration = _histogram(
            "gen_ai.client.embeddings.duration",
            "s",
            "GenAI client embeddings operation duration.",
            DURATION_BUCKETS,
        )
        self._operation_duration = _histogram(
            "gen_ai.client.operation.duration",
            "s",
            "GenAI operation duration.",
            DURATION_BUCKETS,
        )
        self._operation_input_tokens = _histogram(
            "gen_ai.client.inference.operation.input_tokens",
            "{token}",
            "Input tokens per inference operation.",
            TOKEN_BUCKETS,
        )
        self._operation_output_tokens = _histogram(
            "gen_ai.client.inference.operation.output_tokens",
            "{token}",
            "Output tokens per inference operation.",
            TOKEN_BUCKETS,
        )
        self._embeddings_input_tokens = _histogram(
            "gen_ai.client.embeddings.operation.input_tokens",
            "{token}",
            "Input tokens per embeddings operation.",
            TOKEN_BUCKETS,
        )
        self._usage_input = _counter(
            "gen_ai.client.inference.usage.input_tokens",
            "Input tokens used, including cached tokens.",
        )
        self._usage_output = _counter(
            "gen_ai.client.inference.usage.output_tokens",
            "Output tokens used, including reasoning tokens.",
        )
        self._usage_cache_read = _counter(
            "gen_ai.client.inference.usage.cache_read.input_tokens",
            "Input tokens served from a provider cache.",
        )
        self._usage_cache_write = _counter(
            "gen_ai.client.inference.usage.cache_write.input_tokens",
            "Input tokens written to a provider cache.",
        )
        self._usage_reasoning = _counter(
            "gen_ai.client.inference.usage.reasoning.output_tokens",
            "Output tokens used for reasoning.",
        )

    def start(
        self,
        call_context: AiApiCallContextModel,
        *,
        bool_streaming: bool,
        allowlist: Collection[str],
    ) -> OtelCallSpan:
        """
        Starts the span for one call as a child of the current span.

        Args:
            call_context: Provider-boundary call metadata.
            bool_streaming: True for a streaming call.
            allowlist: `structured_field_allowlist` from settings.

        Returns:
            The call's span handle.
        """
        str_operation: str = DICT_OPERATION_BY_LIBRARY_OPERATION.get(
            call_context.operation
        ) or DICT_OPERATION_BY_CAPABILITY.get(
            call_context.capability, call_context.capability
        )
        str_provider: str = DICT_PROVIDER_NAME_BY_VENDOR.get(
            call_context.provider_vendor, call_context.provider_vendor
        )
        dict_metric_attributes: dict[str, Any] = {
            "gen_ai.operation.name": str_operation,
            "gen_ai.provider.name": str_provider,
        }
        if call_context.model_name:
            dict_metric_attributes["gen_ai.request.model"] = call_context.model_name
        dict_span_attributes: dict[str, Any] = {
            **dict_metric_attributes,
            "ai_api_unified.call_id": call_context.call_id,
            "ai_api_unified.capability": call_context.capability,
            "ai_api_unified.operation": call_context.operation,
            "ai_api_unified.provider_engine": call_context.provider_engine,
        }
        if bool_streaming:
            dict_span_attributes["gen_ai.request.stream"] = True
        metadata: Mapping[str, Any] = call_context.dict_metadata
        max_tokens: Any = metadata.get("max_response_tokens")
        if isinstance(max_tokens, int) and not isinstance(max_tokens, bool):
            dict_span_attributes["gen_ai.request.max_tokens"] = max_tokens
        session_id: Any = metadata.get(SESSION_ID_FIELD)
        if session_id and SESSION_ID_FIELD in allowlist:
            dict_span_attributes["gen_ai.conversation.id"] = str(session_id)
        # Loop over the caller tags so each allowed one labels the span. Tags
        # go on spans only: on metrics, every distinct value would start a
        # new time series.
        for str_tag_name, str_tag_value in call_context.dict_tags.items():
            if is_field_allowed(f"{TAG_FIELD_PREFIX}{str_tag_name}", allowlist):
                dict_span_attributes[f"{SPAN_TAG_ATTRIBUTE_PREFIX}{str_tag_name}"] = (
                    str_tag_value
                )
        str_name: str = (
            f"{str_operation} {call_context.model_name}"
            if call_context.model_name
            else str_operation
        )
        span: Any = self._tracer.start_span(
            str_name, kind=self._kind_client, attributes=dict_span_attributes
        )
        # Normal return with the started span's handle.
        return OtelCallSpan(
            self, span, dict_metric_attributes, str_operation, bool_streaming
        )

    def finish(
        self,
        call_span: OtelCallSpan,
        summary: AiApiCallResultSummaryModel | None,
        exception: BaseException | None,
        *,
        bool_interrupted: bool,
    ) -> None:
        """Sets the outcome on the span, records metrics, and ends the span."""
        float_duration_s: float = time.perf_counter() - call_span._float_started
        span: Any = call_span._span
        dict_attributes: dict[str, Any] = dict(call_span._dict_metric_attributes)
        str_operation: str = call_span._str_operation

        if exception is not None:
            str_error_type: str = type(exception).__qualname__
            dict_attributes["error.type"] = str_error_type
            span.set_attribute("error.type", str_error_type)
            span.set_status(self._status(self._status_error, str_error_type))
            with call_span.activate():
                self._log_exception_event(str_operation, dict_attributes)

        int_input: int | None = None
        int_output: int | None = None
        int_cache_read: int | None = None
        int_cache_write: int | None = None
        int_reasoning: int | None = None
        if summary is not None and str_operation not in FROZENSET_NO_USAGE_OPERATIONS:
            # Spec input counts include cache reads and cache writes. The
            # provider prompt count already includes reads and OpenAI's
            # writes (30 minutes, 12 hours); the other writes are apart.
            int_writes_apart: int = (summary.provider_cache_write_5m_tokens or 0) + (
                summary.provider_cache_write_1h_tokens or 0
            )
            int_cache_write = _positive(
                int_writes_apart
                + (summary.provider_cache_write_30m_tokens or 0)
                + (summary.provider_cache_write_12h_tokens or 0)
            )
            if summary.provider_prompt_tokens is not None:
                int_input = _positive(summary.provider_prompt_tokens + int_writes_apart)
            int_output = _positive(summary.provider_completion_tokens)
            int_cache_read = _positive(summary.provider_cached_input_tokens)
            int_reasoning = _positive(summary.provider_reasoning_tokens)
            # Loop over the usage attributes so only reported counts are set.
            for str_key, value in (
                ("gen_ai.usage.input_tokens", int_input),
                ("gen_ai.usage.output_tokens", int_output),
                ("gen_ai.usage.cache_read.input_tokens", int_cache_read),
                ("gen_ai.usage.cache_write.input_tokens", int_cache_write),
                ("gen_ai.usage.reasoning.output_tokens", int_reasoning),
            ):
                if value is not None:
                    span.set_attribute(str_key, value)
        if summary is not None:
            if summary.finish_reason and not bool_interrupted:
                span.set_attribute(
                    "gen_ai.response.finish_reasons", [summary.finish_reason]
                )
            # Only what the provider reported, so an absent attribute means
            # unknown, not "the same as gen_ai.request.model". A failed call
            # names neither, as in the request record, even when a stream
            # reported them before it broke.
            if exception is None and summary.provider_reported_model:
                span.set_attribute(
                    "gen_ai.response.model", summary.provider_reported_model
                )
            if exception is None and summary.provider_response_id:
                span.set_attribute("gen_ai.response.id", summary.provider_response_id)
        if bool_interrupted:
            span.set_attribute(
                "gen_ai.response.finish_reasons", [FINISH_REASON_INTERRUPTED]
            )
        if call_span._float_first_chunk_s is not None:
            span.set_attribute(
                "gen_ai.response.time_to_first_chunk", call_span._float_first_chunk_s
            )

        if str_operation in FROZENSET_INFERENCE_OPERATIONS:
            self._inference_duration.record(float_duration_s, dict_attributes)
            if call_span._float_first_chunk_s is not None:
                self._time_to_first_chunk.record(
                    call_span._float_first_chunk_s, call_span._dict_metric_attributes
                )
            # Per-call histograms record every operation, failed ones too,
            # with 0 when no usage came back (v0.1.0).
            self._operation_input_tokens.record(int_input or 0, dict_attributes)
            self._operation_output_tokens.record(int_output or 0, dict_attributes)
            dict_token_attributes: dict[str, Any] = {
                **dict_attributes,
                "gen_ai.token.modality": TOKEN_MODALITY_UNKNOWN,
            }
            # Loop over the usage counters so only reported counts are added.
            for counter, value in (
                (self._usage_input, int_input),
                (self._usage_output, int_output),
                (self._usage_cache_read, int_cache_read),
                (self._usage_cache_write, int_cache_write),
                (self._usage_reasoning, int_reasoning),
            ):
                if value is not None:
                    counter.add(value, dict_token_attributes)
        elif str_operation == OPERATION_EMBEDDINGS:
            self._embeddings_duration.record(float_duration_s, dict_attributes)
            self._embeddings_input_tokens.record(int_input or 0, dict_attributes)
        else:
            self._operation_duration.record(float_duration_s, dict_attributes)
        span.end()
        # Normal return after ending the span.
        return None

    @staticmethod
    def _log_exception_event(
        str_operation: str, dict_attributes: Mapping[str, Any]
    ) -> None:
        """Logs the spec's exception event with the exception type only."""
        if str_operation in FROZENSET_INFERENCE_OPERATIONS:
            str_event: str = "gen_ai.client.inference.exception"
        elif str_operation == OPERATION_EMBEDDINGS:
            str_event = "gen_ai.client.embeddings.exception"
        else:
            str_event = "gen_ai.client.operation.exception"
        EVENT_LOGGER.warning(
            str_event,
            extra={
                **dict_attributes,
                OTEL_EVENT_NAME_FIELD: str_event,
                "exception.type": dict_attributes["error.type"],
            },
        )
        # Normal return after logging the event.
        return None


_INSTRUMENTATION: OtelInstrumentation | None = None
_BOOL_UNAVAILABLE: bool = False


def get_otel_instrumentation() -> OtelInstrumentation | None:
    """
    Returns the process-wide instrumentation over the global providers.

    Returns:
        The instrumentation, or None when the OpenTelemetry API is not
        installed. That case is logged once.
    """
    global _INSTRUMENTATION, _BOOL_UNAVAILABLE
    if _INSTRUMENTATION is None and not _BOOL_UNAVAILABLE:
        try:
            _INSTRUMENTATION = OtelInstrumentation()
        except ImportError:
            _BOOL_UNAVAILABLE = True
            _LOGGER.warning(
                "opentelemetry is on in the observability settings, but the "
                "OpenTelemetry API is not installed. Install "
                "ai-api-unified[otel]. No spans or metrics are recorded."
            )
    # Normal return with the shared instrumentation, or None.
    return _INSTRUMENTATION
