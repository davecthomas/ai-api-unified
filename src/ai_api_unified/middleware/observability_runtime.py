"""
Shared observability runtime objects, request context helpers, and wrapper utilities.
"""

from __future__ import annotations

import contextlib
import logging
import time
from types import MappingProxyType
from contextvars import ContextVar, Token
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from decimal import Decimal
from typing import TYPE_CHECKING, TypeVar

from collections.abc import Awaitable, Callable, Iterator, Mapping

from ai_api_unified.middleware.otel_instrumentation import OtelCallSpan
from ai_api_unified.middleware.request_cost import (
    current_request_cost_scope,
    record_call_line_item,
    summary_from_exception_usage,
)

if TYPE_CHECKING:
    from ai_api_unified.middleware.observability import (
        AiApiObservabilityMiddleware,
    )

_LOGGER: logging.Logger = logging.getLogger(__name__)

OBSERVABILITY_DIRECTION_INPUT: str = "input"
OBSERVABILITY_DIRECTION_OUTPUT: str = "output"
OBSERVABILITY_DIRECTION_ERROR: str = "error"
ORIGINATING_CALLER_ID_SOURCE_APPLICATION_CONTEXT: str = "application_context"
ORIGINATING_CALLER_ID_SOURCE_LEGACY_SETTING: str = "legacy_setting"
ORIGINATING_CALLER_ID_SOURCE_NONE: str = "none"
TOKEN_COUNT_SOURCE_PROVIDER: str = "provider"
TOKEN_COUNT_SOURCE_ESTIMATED: str = "estimated"
TOKEN_COUNT_SOURCE_NONE: str = "none"
OBSERVABILITY_CONTEXT_HOOK_FAILURE_LOG_MESSAGE: str = (
    "observability_hook_failed stage=%s error_type=%s"
)

ObservabilityMetadataValue = str | int | float | bool | None | tuple[str, ...]
ProviderCallReturnType = TypeVar("ProviderCallReturnType")
# What a stream yields: text, a conversation event, or audio.
StreamChunkType = TypeVar("StreamChunkType")


@dataclass(frozen=True)
class ObservabilityContextModel:
    """
    Request-scoped caller correlation data supplied explicitly by application code.

    Attributes:
        caller_id: Optional stable, non-sensitive caller identifier for correlation.
        session_id: Optional session identifier supplied by application code.
        workflow_id: Optional workflow identifier supplied by application code.
        tags: Arbitrary string tags supplied by application code (for example
            run_id, node_id, or a workflow name) that are emitted on every
            observability event, including cost-topic events.
    """

    caller_id: str | None = None
    session_id: str | None = None
    workflow_id: str | None = None
    tags: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """
        Freezes caller-supplied tags so the context object remains effectively immutable.
        """
        frozen_tags: Mapping[str, str] = MappingProxyType(dict(self.tags))
        object.__setattr__(self, "tags", frozen_tags)
        # Normal return after replacing tags with an immutable mapping copy.
        return None


DEFAULT_OBSERVABILITY_CONTEXT: ObservabilityContextModel = ObservabilityContextModel()
OBSERVABILITY_CONTEXT: ContextVar[ObservabilityContextModel] = ContextVar(
    "ai_api_unified_observability_context",
    default=DEFAULT_OBSERVABILITY_CONTEXT,
)


@dataclass(frozen=True)
class AiApiCallContextModel:
    """
    Immutable provider-call metadata used by observability lifecycle middleware.

    Attributes:
        call_id: Stable identifier shared across input, output, and error events for one public call.
        event_time_utc: UTC timestamp for the specific event being emitted.
        capability: Capability name such as `completions`, `embeddings`, `images`, or `tts`.
        operation: Public operation name such as `send_prompt` or `generate_embeddings`.
        provider_vendor: Best-effort provider vendor name.
        provider_engine: Best-effort provider engine name used by the concrete client.
        model_name: Best-effort model identifier used for the provider call.
        model_version: Best-effort model version identifier for the provider call.
        direction: Lifecycle event direction label (`input`, `output`, or `error`).
        originating_caller_id: Optional explicit caller identifier supplied by application code.
        originating_caller_id_source: Source label describing how the caller id was resolved.
        dict_metadata: Additional scalar metadata fields safe to emit in logs.
    """

    call_id: str
    event_time_utc: datetime
    capability: str
    operation: str
    provider_vendor: str
    provider_engine: str
    model_name: str | None
    model_version: str | None
    direction: str
    originating_caller_id: str | None = None
    originating_caller_id_source: str = ORIGINATING_CALLER_ID_SOURCE_NONE
    dict_metadata: Mapping[str, ObservabilityMetadataValue] = field(
        default_factory=dict
    )
    dict_tags: Mapping[str, str] = field(default_factory=dict)
    # Provider-organization identity for billing attribution: resolved by the
    # engine (for anthropic: the Admin API when ANTHROPIC_ADMIN_KEY is set,
    # else the response-header org id) and emitted on cost-topic events.
    provider_org_id: str | None = None
    provider_org_name: str | None = None

    def __post_init__(self) -> None:
        """
        Freezes caller-supplied metadata so the call-context object remains effectively immutable.

        Args:
            None

        Returns:
            None after metadata has been copied and wrapped in an immutable mapping.
        """
        frozen_metadata: Mapping[str, ObservabilityMetadataValue] = MappingProxyType(
            dict(self.dict_metadata)
        )
        object.__setattr__(self, "dict_metadata", frozen_metadata)
        frozen_tags: Mapping[str, str] = MappingProxyType(dict(self.dict_tags))
        object.__setattr__(self, "dict_tags", frozen_tags)
        # Normal return after replacing metadata with an immutable mapping copy.
        return None

    def with_direction(self, direction: str) -> "AiApiCallContextModel":
        """
        Returns a copy of the call context for a different lifecycle direction.

        Args:
            direction: Lifecycle direction label for the derived event context.

        Returns:
            New AiApiCallContextModel with a fresh UTC event time and the requested direction.
        """
        # Normal return with a derived immutable call-context instance for one event direction.
        return replace(
            self,
            direction=direction,
            event_time_utc=datetime.now(timezone.utc),
        )


@dataclass(frozen=True)
class AiApiProviderRequestUsage:
    """
    The tokens of one provider request, when a call made several.

    Attributes:
        provider_prompt_tokens: Prompt tokens, cached and written ones included.
        provider_completion_tokens: Output tokens.
        provider_cached_input_tokens: Prompt tokens read from a cache.
        provider_cache_write_30m_tokens: Prompt tokens OpenAI wrote to a
            30-minute cache.
        provider_cache_write_5m_tokens: Tokens Anthropic wrote to a 5-minute
            cache, counted apart from the prompt tokens.
        provider_cache_write_1h_tokens: Tokens Anthropic wrote to a 1-hour
            cache, counted apart from the prompt tokens.
        provider_reported_model: The model the provider says answered this
            request, when it can differ from the call's (a batch another
            client submitted). The request is priced as that model.
    """

    provider_prompt_tokens: int | None = None
    provider_completion_tokens: int | None = None
    provider_cached_input_tokens: int | None = None
    provider_cache_write_30m_tokens: int | None = None
    provider_cache_write_5m_tokens: int | None = None
    provider_cache_write_1h_tokens: int | None = None
    provider_reported_model: str | None = None


@dataclass(frozen=True)
class AiApiCallResultSummaryModel:
    """
    Lightweight output metadata summary emitted by observability lifecycle middleware.

    Attributes:
        provider_elapsed_ms: Wall-clock provider-call duration in milliseconds.
        input_token_count: Optional input token count when cheaply available.
        input_token_count_source: Source label for the input token count.
        output_token_count: Optional output token count when cheaply available.
        output_token_count_source: Source label for the output token count.
        provider_prompt_tokens: Optional provider-reported prompt/input token count
            (includes any cached-input tokens as a subset).
        provider_completion_tokens: Optional provider-reported completion/output token count.
        provider_cached_input_tokens: Optional provider-reported cached-input token
            count (cache reads billed at the cached rate), a subset of
            provider_prompt_tokens. None when the provider does not report it.
        provider_cache_write_5m_tokens: Optional provider-reported count of tokens
            written to a 5-minute-TTL prompt cache. Billed at a premium over base
            input and reported separately by the provider, so this is NOT a subset
            of provider_prompt_tokens. None when the provider does not report it.
        provider_cache_write_1h_tokens: Optional provider-reported count of tokens
            written to a 1-hour-TTL prompt cache, billed at a higher premium than
            the 5-minute tier. Also not a subset of provider_prompt_tokens.
        provider_cache_write_30m_tokens: Optional count of tokens OpenAI wrote to
            a 30-minute-TTL prompt cache, billed at a premium over base input
            from GPT-5.6 on. A subset of provider_prompt_tokens.
        provider_cache_write_12h_tokens: Optional count of tokens OpenAI wrote to
            a 12-hour-TTL prompt cache, at a higher premium. Also a subset of
            provider_prompt_tokens.
        provider_total_tokens: Optional provider-reported total token count. This
            is the provider's own total (prompt + completion) and excludes
            cache-write tokens, which the provider counts separately. Cost
            includes those writes, so usd_cost / provider_total_tokens is not a
            valid effective rate on a cache-priming call; add the cache-write
            fields to the denominator when computing one.
        finish_reason: Optional provider finish reason.
        dict_metadata: Additional scalar metadata fields safe to emit in logs.
        provider_reported_usd_cost: Dollar cost a remote service reported for
            the call, for an engine that prices nothing itself (a harness run
            reports what its model turns cost). When set, the cost event and
            the request line item use it in place of registry pricing.
        provider_reported_cost_source: Who reported that cost; it becomes the
            pricing_source on the cost event and the line item.
        provider_request_usages: Each request's own tokens, when the call made
            more than one and the counts above are their sum. Each is priced
            alone, since a long prompt raises the rate of its own request only.
        provider_reported_model: The exact model identifier the provider
            wrote in its answer (a dated snapshot or a version string). None
            when the provider reported none: never the model asked for, so a
            reader can tell "unknown" from "the same".
        provider_response_id: The provider's own identifier for the answer
            (on Bedrock, the AWS request id). None when the provider gave none.
    """

    provider_elapsed_ms: float
    input_token_count: int | None = None
    input_token_count_source: str = TOKEN_COUNT_SOURCE_NONE
    output_token_count: int | None = None
    output_token_count_source: str = TOKEN_COUNT_SOURCE_NONE
    provider_prompt_tokens: int | None = None
    provider_completion_tokens: int | None = None
    provider_cached_input_tokens: int | None = None
    provider_total_tokens: int | None = None
    finish_reason: str | None = None
    dict_metadata: Mapping[str, ObservabilityMetadataValue] = field(
        default_factory=dict
    )
    # Appended after the pre-2.24 fields so positional construction by external
    # middleware or test doubles keeps its original argument mapping.
    provider_cache_write_5m_tokens: int | None = None
    provider_cache_write_1h_tokens: int | None = None
    # Thinking tokens, a subset of provider_completion_tokens, when the
    # provider reports them separately (Gemini, OpenAI).
    provider_reasoning_tokens: int | None = None
    provider_reported_usd_cost: Decimal | None = None
    provider_reported_cost_source: str | None = None
    provider_cache_write_30m_tokens: int | None = None
    provider_cache_write_12h_tokens: int | None = None
    provider_request_usages: tuple[AiApiProviderRequestUsage, ...] = ()
    provider_reported_model: str | None = None
    provider_response_id: str | None = None
    # The share of the model's list price the provider charges for this
    # call: 0.5 for an Anthropic message batch. None means list price.
    price_multiplier: Decimal | None = None
    # True when the provider does not charge for this call by itself: a
    # submit whose cost the provider reports with a later call. An answer
    # with no usage is otherwise counted as charged for at an unknown cost.
    # None leaves it to the operation (a video download is uncharged); an
    # engine sets False on a download that is where the charge is reported.
    uncharged: bool | None = None
    # Audio tokens, a subset of provider_prompt_tokens, when the provider
    # reports them separately (Gemini). Some models price them apart.
    provider_audio_input_tokens: int | None = None
    # The cached share of them, a subset of provider_cached_input_tokens.
    provider_cached_audio_input_tokens: int | None = None

    def __post_init__(self) -> None:
        """
        Freezes caller-supplied metadata so the result-summary object remains effectively immutable.

        Args:
            None

        Returns:
            None after metadata has been copied and wrapped in an immutable mapping.
        """
        frozen_metadata: Mapping[str, ObservabilityMetadataValue] = MappingProxyType(
            dict(self.dict_metadata)
        )
        object.__setattr__(self, "dict_metadata", frozen_metadata)
        # Normal return after replacing metadata with an immutable mapping copy.
        return None

    @property
    def tokens_estimated(self) -> bool:
        """
        True when the library counted either side itself, so a cost computed
        from the counts is an estimate.
        """
        # Normal return with whether either source label says so.
        return TOKEN_COUNT_SOURCE_ESTIMATED in (
            self.input_token_count_source,
            self.output_token_count_source,
        )


def _normalize_observability_identifier(value: str | None) -> str | None:
    """
    Trims and validates one optional observability identifier value.

    Args:
        value: Raw optional identifier value supplied by application or legacy config.

    Returns:
        Trimmed identifier string, or None when the value is missing or blank after trimming.
    """
    if value is None:
        # Early return because no identifier value was provided.
        return None
    normalized_value: str = value.strip()
    if normalized_value == "":
        # Early return because blank identifiers are not meaningful for correlation.
        return None
    # Normal return with the trimmed identifier value.
    return normalized_value


def _normalize_observability_tags(
    tags: Mapping[str, str] | None,
) -> dict[str, str]:
    """
    Trims and validates caller-supplied observability tags.

    Args:
        tags: Optional mapping of arbitrary string tag names to string values.

    Returns:
        Dictionary containing only tags whose trimmed key and value are non-blank.
    """
    if not tags:
        # Early return because no tags were provided.
        return {}
    dict_normalized_tags: dict[str, str] = {}
    # Loop over supplied tags so blank keys or values never reach emitted events.
    for str_key, str_value in tags.items():
        normalized_key: str | None = _normalize_observability_identifier(str_key)
        normalized_value: str | None = _normalize_observability_identifier(str_value)
        if normalized_key is None or normalized_value is None:
            continue
        dict_normalized_tags[normalized_key] = normalized_value
    # Normal return with the normalized tag mapping.
    return dict_normalized_tags


def set_observability_context(
    *,
    caller_id: str | None = None,
    session_id: str | None = None,
    workflow_id: str | None = None,
    tags: Mapping[str, str] | None = None,
) -> Token[ObservabilityContextModel]:
    """
    Stores request-scoped observability correlation identifiers using `contextvars`.

    Args:
        caller_id: Optional stable, non-sensitive caller identifier for log correlation.
        session_id: Optional session identifier for request correlation.
        workflow_id: Optional workflow identifier for request correlation.
        tags: Optional arbitrary string tags (for example run_id, node_id, or a
            workflow name) emitted on every observability event, including
            cost-topic events, as `tag_<name>` fields.

    Returns:
        ContextVar token that can be passed to `reset_observability_context`.
    """
    observability_context: ObservabilityContextModel = ObservabilityContextModel(
        caller_id=_normalize_observability_identifier(caller_id),
        session_id=_normalize_observability_identifier(session_id),
        workflow_id=_normalize_observability_identifier(workflow_id),
        tags=_normalize_observability_tags(tags),
    )
    context_token: Token[ObservabilityContextModel] = OBSERVABILITY_CONTEXT.set(
        observability_context
    )
    # Normal return with the token required to restore prior request-scoped context.
    return context_token


def push_observability_tags(
    dict_tags: Mapping[str, str],
) -> Token[ObservabilityContextModel]:
    """
    Adds tags to the current observability context, keeping its ids and
    other tags, and returns the token that restores the previous context.

    Args:
        dict_tags: Tags to add; a key already present is replaced.

    Returns:
        ContextVar token for `reset_observability_context`.
    """
    current: ObservabilityContextModel = OBSERVABILITY_CONTEXT.get()
    # Normal return with the token for the merged context.
    return set_observability_context(
        caller_id=current.caller_id,
        session_id=current.session_id,
        workflow_id=current.workflow_id,
        tags={**dict(current.tags), **dict(dict_tags)},
    )


def get_observability_context() -> ObservabilityContextModel:
    """
    Returns the current request-scoped observability correlation context.

    Args:
        None

    Returns:
        ObservabilityContextModel describing the active request-scoped caller, session,
        and workflow identifiers, or the shared empty default context when unset.
    """
    observability_context: ObservabilityContextModel = OBSERVABILITY_CONTEXT.get()
    # Normal return with the active request-scoped observability context.
    return observability_context


def reset_observability_context(
    context_token: Token[ObservabilityContextModel],
) -> None:
    """
    Restores the previous request-scoped observability context using a saved token.

    Args:
        context_token: Token returned by `set_observability_context`.

    Returns:
        None after the prior request-scoped observability context has been restored.
    """
    OBSERVABILITY_CONTEXT.reset(context_token)
    # Normal return after request-scoped observability context restoration.
    return None


def resolve_originating_caller(
    legacy_caller_id: str | None = None,
) -> tuple[str | None, str]:
    """
    Resolves the effective originating caller identifier using request-scoped context first.

    Args:
        legacy_caller_id: Optional explicit legacy caller hint supplied by configuration.

    Returns:
        Tuple containing the resolved caller identifier and its source label.
    """
    observability_context: ObservabilityContextModel = get_observability_context()
    normalized_caller_id: str | None = _normalize_observability_identifier(
        observability_context.caller_id
    )
    if normalized_caller_id is not None:
        # Normal return with the explicit request-scoped caller identifier.
        return normalized_caller_id, ORIGINATING_CALLER_ID_SOURCE_APPLICATION_CONTEXT
    normalized_legacy_caller_id: str | None = _normalize_observability_identifier(
        legacy_caller_id
    )
    if normalized_legacy_caller_id is not None:
        # Normal return with the explicit legacy caller identifier.
        return normalized_legacy_caller_id, ORIGINATING_CALLER_ID_SOURCE_LEGACY_SETTING
    # Normal return because no caller identifier was explicitly supplied.
    return None, ORIGINATING_CALLER_ID_SOURCE_NONE


def execute_observed_call(
    *,
    observability_middleware: AiApiObservabilityMiddleware,
    callable_build_call_context: Callable[[], AiApiCallContextModel],
    callable_execute: Callable[[], ProviderCallReturnType],
    callable_build_result_summary: Callable[
        [ProviderCallReturnType, float], AiApiCallResultSummaryModel
    ],
) -> ProviderCallReturnType:
    """
    Wraps one provider call with shared observability lifecycle emission.

    Args:
        observability_middleware: Effective observability middleware implementation for the call.
        callable_build_call_context: Zero-argument callable that builds the shared call context
            only when observability is enabled.
        callable_execute: Zero-argument callable that performs the provider call.
        callable_build_result_summary: Callable that summarizes provider output using the
            provider return value and elapsed milliseconds.

    Returns:
        Original provider return value from `callable_execute`.

    Raises:
        Propagates the original provider exception unchanged when `callable_execute` fails.
    """
    # The request ledger records every call under an open scope even when the
    # logger middleware is off, so the per-request report stays programmatic.
    bool_observe: bool = observability_middleware.bool_enabled
    if not bool_observe and current_request_cost_scope() is None:
        provider_result_without_observability: ProviderCallReturnType = (
            callable_execute()
        )
        # Normal return because observability is disabled and the provider result is unchanged.
        return provider_result_without_observability

    try:
        call_context: AiApiCallContextModel = callable_build_call_context()
    except Exception as exception:
        _LOGGER.warning(
            OBSERVABILITY_CONTEXT_HOOK_FAILURE_LOG_MESSAGE,
            "build_call_context",
            exception.__class__.__name__,
        )
        provider_result_without_call_context: ProviderCallReturnType = (
            callable_execute()
        )
        # Normal return because call-context construction failed and observability must fail open.
        return provider_result_without_call_context
    if bool_observe:
        _safe_emit_observability_hook(
            stage="before_call",
            callable_emit=lambda: observability_middleware.before_call(
                call_context=call_context.with_direction(OBSERVABILITY_DIRECTION_INPUT)
            ),
        )

    otel_span: OtelCallSpan | None = _start_otel_span(
        observability_middleware, call_context, bool_observe=bool_observe
    )
    float_started_at: float = time.perf_counter()
    try:
        with _otel_active(otel_span):
            provider_result: ProviderCallReturnType = callable_execute()
    except Exception as exception:
        caught_exception: Exception = exception
        provider_elapsed_ms: float = (time.perf_counter() - float_started_at) * 1000.0
        record_call_line_item(
            call_context=call_context,
            call_result_summary=None,
            float_elapsed_ms=provider_elapsed_ms,
            exception=caught_exception,
        )
        if bool_observe:
            _safe_emit_observability_hook(
                stage="on_error",
                callable_emit=lambda: observability_middleware.on_error(
                    call_context=call_context.with_direction(
                        OBSERVABILITY_DIRECTION_ERROR
                    ),
                    exception=caught_exception,
                    float_elapsed_ms=provider_elapsed_ms,
                ),
            )
            _emit_billed_error(
                observability_middleware=observability_middleware,
                call_context=call_context,
                exception=caught_exception,
                float_elapsed_ms=provider_elapsed_ms,
            )
        _end_otel_error(otel_span, caught_exception, provider_elapsed_ms)
        # Early return via re-raise because provider exception behavior must remain unchanged.
        raise
    except BaseException as base_exception:
        # Cancellation and interrupts skip the hooks above but end the span.
        _end_otel_error(
            otel_span,
            base_exception,
            (time.perf_counter() - float_started_at) * 1000.0,
        )
        raise

    provider_elapsed_ms = (time.perf_counter() - float_started_at) * 1000.0
    try:
        call_result_summary: AiApiCallResultSummaryModel = (
            callable_build_result_summary(
                provider_result,
                provider_elapsed_ms,
            )
        )
    except Exception as exception:
        _LOGGER.warning(
            OBSERVABILITY_CONTEXT_HOOK_FAILURE_LOG_MESSAGE,
            "build_result_summary",
            exception.__class__.__name__,
        )
        if otel_span is not None:
            otel_span.end_ok(None)
        # Normal return because result-summary construction failed and observability must fail open.
        return provider_result
    if otel_span is not None:
        otel_span.end_ok(call_result_summary)
    record_call_line_item(
        call_context=call_context,
        call_result_summary=call_result_summary,
        float_elapsed_ms=provider_elapsed_ms,
    )
    if bool_observe:
        _safe_emit_observability_hook(
            stage="after_call",
            callable_emit=lambda: observability_middleware.after_call(
                call_context=call_context.with_direction(
                    OBSERVABILITY_DIRECTION_OUTPUT
                ),
                call_result_summary=call_result_summary,
            ),
        )
    # Normal return with the original provider result after observability emission.
    return provider_result


async def execute_observed_async_call(
    *,
    observability_middleware: AiApiObservabilityMiddleware,
    callable_build_call_context: Callable[[], AiApiCallContextModel],
    callable_execute: Callable[[], Awaitable[ProviderCallReturnType]],
    callable_build_result_summary: Callable[
        [ProviderCallReturnType, float], AiApiCallResultSummaryModel
    ],
    callable_aprepare_call_context: Callable[[], Awaitable[None]] | None = None,
) -> ProviderCallReturnType:
    """
    Wraps one awaitable provider call with shared observability lifecycle emission.

    Mirrors execute_observed_call for coroutine-shaped provider calls. Hook
    emission itself stays synchronous (logging-backed), so only the provider
    call is awaited.

    Args:
        observability_middleware: Effective observability middleware implementation for the call.
        callable_build_call_context: Zero-argument callable that builds the shared call context
            only when observability is enabled.
        callable_aprepare_call_context: Optional coroutine function awaited just
            before the call context is built, and only when it is. It does the
            blocking work the build needs, such as a network lookup, off the
            event loop; a failure is ignored, since the build fails open.
        callable_execute: Zero-argument callable returning the awaitable provider call.
        callable_build_result_summary: Callable that summarizes provider output using the
            provider return value and elapsed milliseconds.

    Returns:
        Original provider return value from awaiting `callable_execute`.

    Raises:
        Propagates the original provider exception unchanged when the awaited call fails.
    """
    bool_observe: bool = observability_middleware.bool_enabled
    if not bool_observe and current_request_cost_scope() is None:
        # Normal return because observability is disabled and the provider result is unchanged.
        return await callable_execute()

    if callable_aprepare_call_context is not None:
        try:
            await callable_aprepare_call_context()
        except Exception as exception:
            _LOGGER.debug(
                "call-context preparation failed: %s", exception.__class__.__name__
            )
    try:
        call_context: AiApiCallContextModel = callable_build_call_context()
    except Exception as exception:
        _LOGGER.warning(
            OBSERVABILITY_CONTEXT_HOOK_FAILURE_LOG_MESSAGE,
            "build_call_context",
            exception.__class__.__name__,
        )
        # Normal return because call-context construction failed and observability must fail open.
        return await callable_execute()
    if bool_observe:
        _safe_emit_observability_hook(
            stage="before_call",
            callable_emit=lambda: observability_middleware.before_call(
                call_context=call_context.with_direction(OBSERVABILITY_DIRECTION_INPUT)
            ),
        )

    otel_span: OtelCallSpan | None = _start_otel_span(
        observability_middleware, call_context, bool_observe=bool_observe
    )
    float_started_at: float = time.perf_counter()
    try:
        with _otel_active(otel_span):
            provider_result: ProviderCallReturnType = await callable_execute()
    except Exception as exception:
        caught_exception: Exception = exception
        provider_elapsed_ms: float = (time.perf_counter() - float_started_at) * 1000.0
        record_call_line_item(
            call_context=call_context,
            call_result_summary=None,
            float_elapsed_ms=provider_elapsed_ms,
            exception=caught_exception,
        )
        if bool_observe:
            _safe_emit_observability_hook(
                stage="on_error",
                callable_emit=lambda: observability_middleware.on_error(
                    call_context=call_context.with_direction(
                        OBSERVABILITY_DIRECTION_ERROR
                    ),
                    exception=caught_exception,
                    float_elapsed_ms=provider_elapsed_ms,
                ),
            )
            _emit_billed_error(
                observability_middleware=observability_middleware,
                call_context=call_context,
                exception=caught_exception,
                float_elapsed_ms=provider_elapsed_ms,
            )
        _end_otel_error(otel_span, caught_exception, provider_elapsed_ms)
        # Early return via re-raise because provider exception behavior must remain unchanged.
        raise
    except BaseException as base_exception:
        # Cancellation and interrupts skip the hooks above but end the span.
        _end_otel_error(
            otel_span,
            base_exception,
            (time.perf_counter() - float_started_at) * 1000.0,
        )
        raise

    provider_elapsed_ms = (time.perf_counter() - float_started_at) * 1000.0
    try:
        call_result_summary: AiApiCallResultSummaryModel = (
            callable_build_result_summary(
                provider_result,
                provider_elapsed_ms,
            )
        )
    except Exception as exception:
        _LOGGER.warning(
            OBSERVABILITY_CONTEXT_HOOK_FAILURE_LOG_MESSAGE,
            "build_result_summary",
            exception.__class__.__name__,
        )
        if otel_span is not None:
            otel_span.end_ok(None)
        # Normal return because result-summary construction failed and observability must fail open.
        return provider_result
    if otel_span is not None:
        otel_span.end_ok(call_result_summary)
    record_call_line_item(
        call_context=call_context,
        call_result_summary=call_result_summary,
        float_elapsed_ms=provider_elapsed_ms,
    )
    if bool_observe:
        _safe_emit_observability_hook(
            stage="after_call",
            callable_emit=lambda: observability_middleware.after_call(
                call_context=call_context.with_direction(
                    OBSERVABILITY_DIRECTION_OUTPUT
                ),
                call_result_summary=call_result_summary,
            ),
        )
    # Normal return with the original provider result after observability emission.
    return provider_result


def execute_observed_streaming_call(
    *,
    observability_middleware: AiApiObservabilityMiddleware,
    callable_build_call_context: Callable[[], AiApiCallContextModel],
    callable_open_stream: Callable[[], Iterator[StreamChunkType]],
    callable_build_result_summary: Callable[[float], AiApiCallResultSummaryModel],
    callable_estimate_usage: (
        Callable[[AiApiCallResultSummaryModel], AiApiCallResultSummaryModel] | None
    ) = None,
) -> Iterator[StreamChunkType]:
    """
    Wraps one streaming provider call with shared observability lifecycle emission.

    Mirrors execute_observed_call for generator-shaped provider calls: the
    input event fires before the stream opens, elapsed time spans the full
    stream consumption, and the output event fires when the stream is
    exhausted or abandoned by the caller.

    Args:
        observability_middleware: Effective observability middleware implementation for the call.
        callable_build_call_context: Zero-argument callable that builds the shared call context
            only when observability is enabled.
        callable_open_stream: Zero-argument callable that opens the provider stream and
            returns an iterator of caller-facing chunks.
        callable_build_result_summary: Callable that summarizes accumulated provider output
            using elapsed milliseconds; caller-owned accumulators supply the output state.
        callable_estimate_usage: Fills the token counts the provider had not
            reported yet, when the caller stops reading early. Never used for
            a stream that finished or failed.

    Yields:
        Caller-facing stream chunks unchanged from `callable_open_stream`.

    Raises:
        Propagates the original provider exception unchanged when the stream fails.
    """
    bool_observe: bool = observability_middleware.bool_enabled
    if not bool_observe and current_request_cost_scope() is None:
        # Early yield-through because observability is disabled and the stream is unchanged.
        yield from callable_open_stream()
        return

    try:
        call_context: AiApiCallContextModel = callable_build_call_context()
    except Exception as exception:
        _LOGGER.warning(
            OBSERVABILITY_CONTEXT_HOOK_FAILURE_LOG_MESSAGE,
            "build_call_context",
            exception.__class__.__name__,
        )
        # Early yield-through because call-context construction failed and observability fails open.
        yield from callable_open_stream()
        return

    if bool_observe:
        _safe_emit_observability_hook(
            stage="before_call",
            callable_emit=lambda: observability_middleware.before_call(
                call_context=call_context.with_direction(OBSERVABILITY_DIRECTION_INPUT)
            ),
        )

    otel_span: OtelCallSpan | None = _start_otel_span(
        observability_middleware,
        call_context,
        bool_observe=bool_observe,
        bool_streaming=True,
    )
    float_started_at: float = time.perf_counter()
    bool_output_event_emitted: bool = False

    def _emit_output_event(bool_interrupted: bool = False) -> None:
        """Emits the after-call summary exactly once per stream lifecycle."""
        nonlocal bool_output_event_emitted
        if bool_output_event_emitted:
            # Early return because the output event already fired for this stream.
            return None
        bool_output_event_emitted = True
        provider_elapsed_ms: float = (time.perf_counter() - float_started_at) * 1000.0
        try:
            call_result_summary: AiApiCallResultSummaryModel = (
                callable_build_result_summary(provider_elapsed_ms)
            )
            if bool_interrupted and callable_estimate_usage is not None:
                call_result_summary = callable_estimate_usage(call_result_summary)
        except Exception as exception:
            _LOGGER.warning(
                OBSERVABILITY_CONTEXT_HOOK_FAILURE_LOG_MESSAGE,
                "build_result_summary",
                exception.__class__.__name__,
            )
            if otel_span is not None:
                otel_span.end_ok(None, bool_interrupted=bool_interrupted)
            # Early return because result-summary construction failed and observability fails open.
            return None
        if otel_span is not None:
            otel_span.end_ok(call_result_summary, bool_interrupted=bool_interrupted)
        record_call_line_item(
            call_context=call_context,
            call_result_summary=call_result_summary,
            float_elapsed_ms=provider_elapsed_ms,
        )
        if not bool_observe:
            # Early return: the ledger has the call; no logger hooks to fire.
            return None
        _safe_emit_observability_hook(
            stage="after_call",
            callable_emit=lambda: observability_middleware.after_call(
                call_context=call_context.with_direction(
                    OBSERVABILITY_DIRECTION_OUTPUT
                ),
                call_result_summary=call_result_summary,
            ),
        )
        # Normal return after emitting the streaming output event.
        return None

    try:
        # The span is current only while the provider is called, never across
        # a yield, so the caller's code between chunks is not its child.
        with _otel_active(otel_span):
            iterator_chunks: Iterator[StreamChunkType] = iter(callable_open_stream())
        # Loop through provider chunks so callers stream output while observability accrues.
        while True:
            with _otel_active(otel_span):
                try:
                    chunk: StreamChunkType = next(iterator_chunks)
                except StopIteration:
                    break
            if otel_span is not None:
                otel_span.note_chunk(chunk)
            yield chunk
    except GeneratorExit:
        # The caller abandoned the stream; summarize what was consumed so far.
        _emit_output_event(bool_interrupted=True)
        raise
    except Exception as exception:
        caught_exception: Exception = exception
        bool_output_event_emitted = True
        provider_elapsed_ms = (time.perf_counter() - float_started_at) * 1000.0
        record_call_line_item(
            call_context=call_context,
            call_result_summary=None,
            float_elapsed_ms=provider_elapsed_ms,
            exception=caught_exception,
        )
        if bool_observe:
            _safe_emit_observability_hook(
                stage="on_error",
                callable_emit=lambda: observability_middleware.on_error(
                    call_context=call_context.with_direction(
                        OBSERVABILITY_DIRECTION_ERROR
                    ),
                    exception=caught_exception,
                    float_elapsed_ms=provider_elapsed_ms,
                ),
            )
            _emit_billed_error(
                observability_middleware=observability_middleware,
                call_context=call_context,
                exception=caught_exception,
                float_elapsed_ms=provider_elapsed_ms,
            )
        _end_otel_error(
            otel_span,
            caught_exception,
            provider_elapsed_ms,
            callable_build_result_summary,
        )
        # Early return via re-raise because provider exception behavior must remain unchanged.
        raise
    except BaseException as base_exception:
        # Cancellation and interrupts skip the hooks above but end the span.
        _end_otel_error(
            otel_span,
            base_exception,
            (time.perf_counter() - float_started_at) * 1000.0,
            callable_build_result_summary,
        )
        raise

    _emit_output_event()
    # Normal return after the stream is exhausted and the output event has fired.
    return


def _emit_billed_error(
    *,
    observability_middleware: AiApiObservabilityMiddleware,
    call_context: AiApiCallContextModel,
    exception: Exception,
    float_elapsed_ms: float,
) -> None:
    """
    Fires `on_billed_error` when a failed call's exception carries provider
    usage, so a billed answer the library could not use is still costed.

    Args:
        observability_middleware: Effective observability middleware for the call.
        call_context: Immutable provider-boundary call metadata.
        exception: The failure; billed when it carries a `usage` attribute.
        float_elapsed_ms: Elapsed provider time before the failure.

    Returns:
        None after the hook fires or the failure proves unbilled.
    """
    call_result_summary: AiApiCallResultSummaryModel | None = (
        summary_from_exception_usage(exception, float_elapsed_ms)
    )
    if call_result_summary is None:
        # Early return: a transport failure carries nothing billable.
        return None
    _safe_emit_observability_hook(
        stage="on_billed_error",
        callable_emit=lambda: observability_middleware.on_billed_error(
            call_context=call_context.with_direction(OBSERVABILITY_DIRECTION_ERROR),
            call_result_summary=call_result_summary,
            exception=exception,
        ),
    )
    # Normal return after the billed-error hook.
    return None


def _start_otel_span(
    observability_middleware: AiApiObservabilityMiddleware,
    call_context: AiApiCallContextModel,
    *,
    bool_observe: bool,
    bool_streaming: bool = False,
) -> OtelCallSpan | None:
    """
    Starts the call's OpenTelemetry span when the middleware records them.

    Args:
        observability_middleware: Effective observability middleware.
        call_context: Provider-boundary call metadata.
        bool_observe: Whether observability is on for this call.
        bool_streaming: True for a streaming call.

    Returns:
        The span handle, or None when spans are off or starting one failed.
    """
    callable_start: Callable[..., OtelCallSpan | None] | None = getattr(
        observability_middleware, "start_otel_span", None
    )
    if not bool_observe or callable_start is None:
        # Early return: no observability, or a middleware without spans.
        return None
    try:
        otel_span: object = callable_start(call_context, bool_streaming=bool_streaming)
        # Normal return with the handle; anything else, such as a test
        # double's return value, counts as no span.
        return otel_span if isinstance(otel_span, OtelCallSpan) else None
    except Exception as exception:
        _LOGGER.warning(
            OBSERVABILITY_CONTEXT_HOOK_FAILURE_LOG_MESSAGE,
            "start_otel_span",
            exception.__class__.__name__,
        )
        # Early return: a span failure never reaches the call.
        return None


def _otel_active(
    otel_span: OtelCallSpan | None,
) -> contextlib.AbstractContextManager[None]:
    """Makes the span current, or does nothing when there is no span."""
    # Normal return with the span's context or an empty one.
    return otel_span.activate() if otel_span is not None else contextlib.nullcontext()


def _end_otel_error(
    otel_span: OtelCallSpan | None,
    exception: BaseException,
    float_elapsed_ms: float,
    callable_partial_summary: (
        Callable[[float], AiApiCallResultSummaryModel] | None
    ) = None,
) -> None:
    """
    Ends the span of a failed call, with any usage the provider billed.

    Args:
        otel_span: The call's span handle, or None.
        exception: The failure, including cancellation.
        float_elapsed_ms: Elapsed provider time before the failure.
        callable_partial_summary: For a stream, builds the summary of what
            arrived before the failure. Used only when the exception carries
            no usage, so the two are never added together.

    Returns:
        None after the span ends.
    """
    if otel_span is None:
        # Early return: no span for this call.
        return None
    summary: AiApiCallResultSummaryModel | None = None
    if isinstance(exception, Exception):
        try:
            summary = summary_from_exception_usage(exception, float_elapsed_ms)
        except Exception:
            summary = None
    if summary is None and callable_partial_summary is not None:
        try:
            summary = callable_partial_summary(float_elapsed_ms)
        except Exception:
            summary = None
    otel_span.end_error(exception, summary)
    # Normal return after ending the span.
    return None


def _safe_emit_observability_hook(
    *,
    stage: str,
    callable_emit: Callable[[], None],
) -> None:
    """
    Executes one observability hook while preserving fail-open provider behavior.

    Args:
        stage: Lifecycle stage label used for local warning logs on hook failures.
        callable_emit: Zero-argument callable that emits one observability hook.

    Returns:
        None after the hook completes or a local warning is recorded.
    """
    try:
        callable_emit()
    except Exception as exception:
        _LOGGER.warning(
            OBSERVABILITY_CONTEXT_HOOK_FAILURE_LOG_MESSAGE,
            stage,
            exception.__class__.__name__,
        )
    # Normal return because observability hook failures must not escape into provider code.
    return None
