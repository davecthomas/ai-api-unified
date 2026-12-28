"""
Per-request cost: one total across classification, failed attempts, fallbacks,
and escalations.

A request is the outermost public call: a router or fallback wrapper around
its attempt loop, a plain engine around its one provider call, or a caller's
own `request_cost_scope()` composing several library calls into one logical
unit. The scope lives in a contextvar; every provider call that runs under it
(through `execute_observed_call` and its async and streaming twins) adds one
line item, whether or not the logger-backed observability middleware is
enabled, so the report is always available programmatically. When the
outermost scope closes, one `ai_api_request_cost` event goes to the cost topic
if `emit_cost` is on. Per-call `ai_api_call_cost` events are unchanged and
gain a `tag_request_id` field for correlation.

A public call that returns its own result envelope (`send_prompt_with_result`)
opens a `capture_request_calls()` ledger as well. It sees the same line items
as the request it runs in, but only the ones this call made, so the envelope
stays right when the call joins a caller's larger request or runs alongside
other calls on the same client.
"""

from __future__ import annotations

import logging
import re
import threading
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import replace
from datetime import date, datetime, timezone
from decimal import Decimal
from typing import TYPE_CHECKING, Any, NamedTuple

from pydantic import BaseModel, ConfigDict, Field

from ai_api_unified.ai_provider_error_mapping import map_provider_exception
from ai_api_unified.builtin_tools import (
    builtin_tool_cost,
    uses_from_metadata,
    uses_metadata,
)
from ai_api_unified.pricing.model_pricing import AIModelPricing
from ai_api_unified.pricing.pricing_registry import get_model_pricing

if TYPE_CHECKING:
    from ai_api_unified.ai_provider_exceptions import AiProviderRequestError
    from ai_api_unified.middleware.observability_runtime import (
        AiApiCallContextModel,
        AiApiCallResultSummaryModel,
    )
    from ai_api_unified.thinking import AIThinkingResolution

_LOGGER: logging.Logger = logging.getLogger(__name__)

OBSERVABILITY_EVENT_REQUEST_COST: str = "ai_api_request_cost"
TAG_REQUEST_ID: str = "request_id"
# Set on a failure by note_billed_answers.
BILLED_ANSWERS_ATTRIBUTE: str = "billed_answers"
# Set on a failure by note_answer_details.
ANSWER_DETAILS_ATTRIBUTE: str = "answer_details"
# AITokenUsage's name for each count, and the per-request record's.
DICT_REQUEST_USAGE_FIELDS: Mapping[str, str] = {
    "input_tokens": "provider_prompt_tokens",
    "output_tokens": "provider_completion_tokens",
    "cached_input_tokens": "provider_cached_input_tokens",
    "cache_write_5m_tokens": "provider_cache_write_5m_tokens",
    "cache_write_1h_tokens": "provider_cache_write_1h_tokens",
    "cache_write_30m_tokens": "provider_cache_write_30m_tokens",
}
# Standard attribution tags. `service` comes from models.json (`service`),
# `purpose` from the per-call provider_options["purpose"] hint, and `tenant`
# from the application's own observability context
# (set_observability_context(tags={"tenant": ...})).
TAG_SERVICE: str = "service"
TAG_TENANT: str = "tenant"
TAG_PURPOSE: str = "purpose"
TAG_ROUTER_ROLE: str = "router_role"
TAG_VALUE_CLASSIFIER_ROLE: str = "classifier"
TAG_ROUTE_TIER: str = "route_tier"
TAG_ROUTE_METHOD: str = "route_method"

LINE_ITEM_ROLE_CLASSIFIER: str = "classifier"
LINE_ITEM_ROLE_ATTEMPT: str = "attempt"
LINE_ITEM_OUTCOME_OK: str = "ok"
LINE_ITEM_OUTCOME_ERROR: str = "error"
REQUEST_STATUS_OK: str = "ok"
REQUEST_STATUS_ERROR: str = "error"
# Operations that are free whatever they report. A token count reports the
# tokens it measured, which nobody bills: Anthropic ("Token counting is free
# to use") and AWS ("Using the CountTokens API doesn't incur charges").
FROZENSET_FREE_OPERATIONS: frozenset[str] = frozenset({"count_tokens"})
# Operations no provider charges for by themselves, unless the answer reports
# usage or the engine's summary says otherwise: downloading a finished video.
# An answer to any other operation was charged for, whether or not the
# provider reported usage with it.
FROZENSET_UNCHARGED_OPERATIONS: frozenset[str] = FROZENSET_FREE_OPERATIONS | {
    "download_video_result"
}
# Call metadata naming the batch a results fetch read, for its line item.
BATCH_ID_METADATA_KEY: str = "batch_id"
# The date a provider adds to a model's name for a snapshot of it.
PATTERN_SNAPSHOT_DATE: re.Pattern[str] = re.compile(r"-20\d{6}$")
# Call metadata naming the cataloged provider and model a call is priced as,
# for an engine whose model name is not cataloged (an Azure deployment).
PRICING_PROVIDER_METADATA_KEY: str = "pricing_provider"
PRICING_MODEL_METADATA_KEY: str = "pricing_model"

DECIMAL_ZERO: Decimal = Decimal("0")

# The id shared by the provider calls that make up one answer: a turn the
# provider paused and the engine resumed. Unset for an ordinary call.
RESUMED_TURN_ID: ContextVar[str | None] = ContextVar(
    "ai_api_unified_resumed_turn_id", default=None
)


@contextmanager
def resumed_turn_scope() -> Iterator[str]:
    """
    Groups the provider calls made inside it into one answer: each line
    item carries the same `turn_id`, and marking the answer served marks
    them all. An engine opens it around a turn it may have to resume.

    Yields:
        The turn id; the enclosing one when a group is already open.
    """
    str_current: str | None = RESUMED_TURN_ID.get()
    if str_current is not None:
        # Early yield: already inside a group.
        yield str_current
        return
    str_turn_id: str = uuid.uuid4().hex
    token: Token[str | None] = RESUMED_TURN_ID.set(str_turn_id)
    try:
        yield str_turn_id
    finally:
        try:
            RESUMED_TURN_ID.reset(token)
        except ValueError:
            # A stream closed from another context; the copy dies with it.
            pass


class AIRequestCostLineItem(BaseModel):
    """
    One provider call inside a request, priced the way its per-call event is.

    Attributes:
        call_id: The per-call event id, so a line item joins its
            `ai_api_call_cost` and `ai_api_call_error` events.
        provider: Provider vendor (`anthropic`, `openai`, ...).
        provider_engine: Engine name the client used (`claude`, `bedrock`, ...).
        model: Model the call went to, when known.
        provider_reported_model: The exact model identifier the provider wrote
            in its answer (a dated snapshot or a version string). None when
            the provider reported none or the call failed: never a copy of
            `model`, so a reader can tell "unknown" from "the same".
        provider_response_id: The provider's own identifier for the answer
            (on Bedrock, the AWS request id). None when the provider gave none.
        operation: Public operation name (`send_prompt`, ...).
        role: `classifier` when the call ran under the router's classifier
            tag, else `attempt`.
        route_tier: Router tier label from the call's tags, if routed.
        route_method: How the router chose the tier, if routed.
        input_tokens: Provider-reported prompt tokens (cached subset included).
        output_tokens: Provider-reported completion tokens.
        cached_input_tokens: Cache-read subset of `input_tokens`.
        cache_write_5m_tokens: Tokens written to a 5-minute cache.
        cache_write_1h_tokens: Tokens written to a 1-hour cache.
        cache_write_30m_tokens: Tokens OpenAI wrote to a 30-minute cache, a
            subset of `input_tokens`.
        cache_write_12h_tokens: Tokens OpenAI wrote to a 12-hour cache, a
            subset of `input_tokens`.
        reasoning_tokens: Thinking tokens, a subset of `output_tokens`, when
            the provider reports them separately.
        usd_cost: Cost from registry pricing, or the cost a remote service
            reported for the call (see reported_call_cost); None when the
            call failed unbilled, the model is unpriced, or the provider
            reported no usage.
        pricing_source: URL of the rates `usd_cost` was computed from, or
            the service that reported it.
        pricing_effective_date: Date those rates took effect; None for a
            reported cost.
        estimated: True when the library counted some of the tokens itself:
            the caller stopped a stream before the provider reported them,
            or a classifier returned none. `usd_cost` is then an estimate.
        outcome: `ok` or `error`.
        error_type: Exception class name when the call failed.
        fallback_reason: The failure's `AiFallbackReason` value, if any.
        served: True for the call whose answer the request returned. A turn
            the provider paused and the engine resumed is one answer made
            of several calls, and each of them is served.
        elapsed_ms: Wall-clock provider time for this call.
        turn_id: Shared by the calls that make up one turn, on an engine
            whose provider can pause a turn (Claude); None elsewhere.
    """

    model_config = ConfigDict(frozen=True)

    call_id: str
    provider: str
    provider_engine: str
    model: str | None = None
    operation: str
    role: str = LINE_ITEM_ROLE_ATTEMPT
    route_tier: str | None = None
    route_method: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_input_tokens: int | None = None
    cache_write_5m_tokens: int | None = None
    cache_write_1h_tokens: int | None = None
    cache_write_30m_tokens: int | None = None
    cache_write_12h_tokens: int | None = None
    reasoning_tokens: int | None = None
    usd_cost: Decimal | None = None
    pricing_source: str | None = None
    pricing_effective_date: date | None = None
    estimated: bool = False
    outcome: str = LINE_ITEM_OUTCOME_OK
    error_type: str | None = None
    fallback_reason: str | None = None
    served: bool = False
    elapsed_ms: float = 0.0
    turn_id: str | None = None
    # How many times each built-in tool (web search, ...) ran on this call,
    # by kind name, and the provider's fee for those uses. The fee is part
    # of usd_cost; None when nothing ran or no used kind has a price on
    # record. See builtin_tools.py.
    builtin_tool_uses: dict[str, int] = Field(default_factory=dict)
    builtin_tool_usd: Decimal | None = None
    # The used kinds with no per-use price on record (a code sandbox billed
    # by time, an image billed by size): usd_cost leaves their cost out.
    builtin_tool_unpriced: tuple[str, ...] = ()
    provider_reported_model: str | None = None
    provider_response_id: str | None = None
    # True when the provider does not charge for this call by itself: a
    # token count, a download, or a submit whose cost the provider reports
    # with a later call. An answer with no usage is then not billed.
    uncharged: bool = False
    # The batch a results fetch read, so two fetches of one batch can be told
    # from two batches even inside a larger request. None on other calls.
    batch_id: str | None = None
    # On a call made of several requests (a batch, or long audio that failed
    # partway), how many of them the provider billed that usd_cost leaves out:
    # no usage reported, or a model with no price on record.
    unpriced_requests: int = 0

    @property
    def unpriced(self) -> bool:
        """
        True when the call was billed and usd_cost leaves some of it out:
        the model has no token pricing, the provider reported no usage (for
        the call or for one of its requests), or a built-in tool it ran has
        no price on record.
        """
        # Normal return: a billed call with a part that could not be priced.
        return self.billed and (
            self.usd_cost is None
            or bool(self.builtin_tool_unpriced)
            or self.unpriced_requests > 0
        )

    @property
    def billed(self) -> bool:
        """
        True when the provider answered or reported usage, priced or not,
        or a remote service reported a cost. An answer with no usage (an
        image, speech, a video job, a model that reports none) was still
        charged for, so it is billed and, with no cost, unpriced. A failed
        call whose exception carried usage (a billed answer the library
        could not use) is billed too, and so is one that had answers to some
        of its requests before it failed. A 529 or a connection error is not.
        An answer the provider does not charge for by itself (`uncharged`)
        is billed only when it reported usage. A token count is never billed.
        """
        if self.operation in FROZENSET_FREE_OPERATIONS:
            # Early return: the tokens it reports are a measurement.
            return False
        if self.outcome == LINE_ITEM_OUTCOME_OK and not self.uncharged:
            # Early return: the provider answered, so someone charged.
            return True
        if self.unpriced_requests:
            # Early return: requests answered before the call failed.
            return True
        # Normal return: any usage or reported cost means someone charged.
        return self.usd_cost is not None or any(
            value is not None
            for value in (
                self.input_tokens,
                self.output_tokens,
                self.cache_write_5m_tokens,
                self.cache_write_1h_tokens,
                self.cache_write_30m_tokens,
                self.cache_write_12h_tokens,
            )
        )

    def to_event_fields(self) -> dict[str, Any]:
        """Compact form for the `calls` list on the request-cost event."""
        dict_fields: dict[str, Any] = {
            "call_id": self.call_id,
            "role": self.role,
            "provider_engine": self.provider_engine,
            "model": self.model,
            # Always present, None when the provider reported none, so a
            # reader can tell "unknown" from "the same as model".
            "provider_reported_model": self.provider_reported_model,
            "provider_response_id": self.provider_response_id,
            "route_tier": self.route_tier,
            "outcome": self.outcome,
            "error_type": self.error_type,
            "fallback_reason": self.fallback_reason,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "usd_cost": str(self.usd_cost) if self.usd_cost is not None else None,
            "pricing_source": self.pricing_source,
            "pricing_effective_date": (
                self.pricing_effective_date.isoformat()
                if self.pricing_effective_date is not None
                else None
            ),
            "served": self.served,
        }
        if self.estimated:
            # Only on a call whose tokens the library estimated, as on the
            # cost event.
            dict_fields["estimated"] = True
        if self.builtin_tool_uses:
            # Only on a call that ran a built-in tool, as on the cost event.
            dict_fields["builtin_tool_uses"] = dict(self.builtin_tool_uses)
            dict_fields["builtin_tool_usd"] = (
                str(self.builtin_tool_usd)
                if self.builtin_tool_usd is not None
                else None
            )
            dict_fields["builtin_tool_unpriced"] = list(self.builtin_tool_unpriced)
        if self.turn_id is not None:
            dict_fields["turn_id"] = self.turn_id
        if self.batch_id is not None:
            # Only on a batch results fetch.
            dict_fields["batch_id"] = self.batch_id
        if self.unpriced_requests:
            # Only where usd_cost leaves some of the call's requests out.
            dict_fields["unpriced_requests"] = self.unpriced_requests
        # Normal return with the fields a log consumer needs.
        return dict_fields


class AIRequestCostReport(BaseModel):
    """
    What one request cost, across every call it made.

    Attributes:
        request_id: Correlation id; the router's `route_id` when routed.
        operation: Public operation the request started with.
        status: `ok` when the request returned a result, else `error`.
        started_at_utc: When the scope opened.
        elapsed_ms: Wall-clock time from open to close.
        caller_id: From the observability context when the scope opened.
        session_id: From the observability context when the scope opened.
        workflow_id: From the observability context when the scope opened.
        tags: Caller tags on the observability context when the scope opened.
        served_by_engine: Engine of the call whose answer was returned.
        served_by_model: Model of the call whose answer was returned.
        served_by_tier: Router tier of the served call, if routed.
        served_by_method: Router method of the served call, if routed.
        total_usd: Sum of every priced line item, classifier included.
        classifier_usd: Sum of priced classifier calls.
        wasted_usd: Priced attempts that answered but were not served.
        billed_calls: Calls the provider charged for, priced or not: every
            answer (but one to an operation no provider charges for), and a
            failed call that reported usage.
        failed_calls: Calls that raised.
        unpriced_calls: Billed calls with no cost on record: the model has
            no token pricing (images, speech, video), the provider reported
            no usage, or the call ran a built-in tool with no price. When
            this is above zero, `total_usd` understates the request by
            their cost, and a `total_usd` of 0 does not mean free.
        estimated_calls: Billed calls whose tokens the library estimated, so
            `total_usd` is approximate by their cost.
        calls: Every line item, in call order.
        cache_hit: True when the response cache answered and no provider
            was called; the totals are then zero.
        usd_saved: On a hit, what the original call cost; None when it was
            unpriced.
    """

    model_config = ConfigDict(frozen=True)

    request_id: str
    operation: str
    status: str
    started_at_utc: datetime
    elapsed_ms: float
    caller_id: str | None = None
    session_id: str | None = None
    workflow_id: str | None = None
    tags: dict[str, str] = Field(default_factory=dict)
    served_by_engine: str | None = None
    served_by_model: str | None = None
    served_by_tier: str | None = None
    served_by_method: str | None = None
    total_usd: Decimal = DECIMAL_ZERO
    classifier_usd: Decimal = DECIMAL_ZERO
    wasted_usd: Decimal = DECIMAL_ZERO
    billed_calls: int = 0
    failed_calls: int = 0
    unpriced_calls: int = 0
    estimated_calls: int = 0
    calls: list[AIRequestCostLineItem] = Field(default_factory=list)
    cache_hit: bool = False
    usd_saved: Decimal | None = None

    @property
    def service(self) -> str | None:
        """The service that made the request (models.json `service`)."""
        # Normal return with the tag, if set.
        return self.tags.get(TAG_SERVICE)

    @property
    def tenant(self) -> str | None:
        """The tenant the application tagged the request with."""
        # Normal return with the tag, if set.
        return self.tags.get(TAG_TENANT)

    @property
    def purpose(self) -> str | None:
        """The caller's purpose hint for the request."""
        # Normal return with the tag, if set.
        return self.tags.get(TAG_PURPOSE)

    @property
    def served_by(self) -> str | None:
        """`engine:model` of the served call, or None when nothing was served."""
        if self.served_by_engine is None:
            # Early return: nothing served.
            return None
        # Normal return with the engine:model label.
        return f"{self.served_by_engine}:{self.served_by_model}"

    @property
    def builtin_tool_uses(self) -> dict[str, int]:
        """
        How many times each built-in tool ran across the request's calls,
        by kind name. A resumed turn's uses are spread over its calls, so
        this is the count to read, not one line item's.
        """
        dict_uses: dict[str, int] = {}
        # Loop over the calls, adding each one's counts.
        for item in self.calls:
            for str_kind, int_count in item.builtin_tool_uses.items():
                dict_uses[str_kind] = dict_uses.get(str_kind, 0) + int_count
        # Normal return with the totals.
        return dict_uses

    @property
    def builtin_tool_usd(self) -> Decimal | None:
        """
        The providers' fees for those uses, already inside `total_usd`;
        None when nothing ran or no used kind has a price on record.
        """
        list_fees: list[Decimal] = [
            item.builtin_tool_usd
            for item in self.calls
            if item.builtin_tool_usd is not None
        ]
        # Normal return with the summed fee, or None.
        return sum(list_fees, DECIMAL_ZERO) if list_fees else None

    def to_event_fields(self) -> dict[str, Any]:
        """Fields for the `ai_api_request_cost` event; money as strings."""
        dict_fields: dict[str, Any] = {
            "request_id": self.request_id,
            "operation": self.operation,
            "status": self.status,
            "event_time_utc": datetime.now(timezone.utc).isoformat(),
            "started_at_utc": self.started_at_utc.isoformat(),
            "elapsed_ms": self.elapsed_ms,
            "caller_id": self.caller_id,
            "session_id": self.session_id,
            "workflow_id": self.workflow_id,
            "service": self.service,
            "tenant": self.tenant,
            "purpose": self.purpose,
            "served_by": self.served_by,
            "served_by_tier": self.served_by_tier,
            "served_by_method": self.served_by_method,
            "total_usd": str(self.total_usd),
            "classifier_usd": str(self.classifier_usd),
            "wasted_usd": str(self.wasted_usd),
            "currency": "USD",
            "calls_count": len(self.calls),
            "billed_calls": self.billed_calls,
            "failed_calls": self.failed_calls,
            "unpriced_calls": self.unpriced_calls,
            "estimated_calls": self.estimated_calls,
            "calls": [item.to_event_fields() for item in self.calls],
            "cache_hit": self.cache_hit,
            "usd_saved": str(self.usd_saved) if self.usd_saved is not None else None,
        }
        # Loop over caller tags so request events correlate like per-call ones.
        for str_key, str_value in self.tags.items():
            dict_fields[f"tag_{str_key}"] = str_value
        # Normal return with the event payload.
        return dict_fields


def resolve_call_pricing(call_context: AiApiCallContextModel) -> AIModelPricing | None:
    """
    Looks up token pricing for one call's provider and model.

    Args:
        call_context: Provider-boundary call metadata.

    Returns:
        The registry pricing with token rates, or None when the model is
        unknown or has no token pricing on record.
    """
    if call_context.model_name is None:
        # Early return because a model is required to resolve pricing.
        return None
    # An engine whose model name is not cataloged, such as an Azure OpenAI
    # deployment, names the cataloged model it is priced as on the call.
    metadata: Mapping[str, Any] = call_context.dict_metadata
    str_provider: str = str(
        metadata.get(PRICING_PROVIDER_METADATA_KEY) or call_context.provider_vendor
    )
    str_model: str = str(
        metadata.get(PRICING_MODEL_METADATA_KEY) or call_context.model_name
    )
    pricing: AIModelPricing | None = get_model_pricing(str_provider, str_model)
    if pricing is None or pricing.token_rates is None:
        # Early return because this model has no token pricing on record.
        return None
    # Normal return with the priced entry.
    return pricing


def compute_call_cost(
    pricing: AIModelPricing,
    call_result_summary: AiApiCallResultSummaryModel,
) -> Decimal | None:
    """
    Prices one call from its provider-reported usage; the per-call cost event
    and the request line item share this math.

    Cached input tokens are a subset of `provider_prompt_tokens` billed at the
    cached rate; the remainder bills at the full input rate. Anthropic and
    Bedrock report cache writes apart from the prompt count, so those are
    added. OpenAI's 30-minute and 12-hour writes are part of the prompt count,
    so they leave the remainder and bill at their own rates.

    A summary's `price_multiplier` (0.5 for an Anthropic message batch)
    scales the whole result once.

    Args:
        pricing: Registry pricing for the call's model, with token rates.
        call_result_summary: Provider-result usage for the call.

    Returns:
        USD cost, or None when the provider reported no usage at all.
    """
    usd_list: Decimal | None = _list_price_call_cost(pricing, call_result_summary)
    multiplier: Decimal | None = call_result_summary.price_multiplier
    if usd_list is None or multiplier is None:
        # Early return at list price, or with no usage to cost.
        return usd_list
    # Normal return with the provider's discount (or surcharge) applied.
    return usd_list * multiplier


def _list_price_call_cost(
    pricing: AIModelPricing,
    call_result_summary: AiApiCallResultSummaryModel,
) -> Decimal | None:
    """The call's cost at the model's list rates; see compute_call_cost."""
    if call_result_summary.provider_request_usages:
        # Early return with the sum of the requests, each at its own rate.
        list_costs: list[Decimal | None] = [
            _list_price_call_cost(
                pricing,
                replace(
                    call_result_summary,
                    provider_prompt_tokens=usage.provider_prompt_tokens,
                    provider_completion_tokens=usage.provider_completion_tokens,
                    provider_cached_input_tokens=usage.provider_cached_input_tokens,
                    provider_cache_write_30m_tokens=(
                        usage.provider_cache_write_30m_tokens
                    ),
                    # Anthropic's writes are per request too: the call's
                    # own totals must not be priced again in each request.
                    provider_cache_write_5m_tokens=(
                        usage.provider_cache_write_5m_tokens
                    ),
                    provider_cache_write_1h_tokens=(
                        usage.provider_cache_write_1h_tokens
                    ),
                    provider_request_usages=(),
                ),
            )
            for usage in call_result_summary.provider_request_usages
        ]
        list_known: list[Decimal] = [cost for cost in list_costs if cost is not None]
        return sum(list_known, Decimal("0")) if list_known else None
    int_input_tokens: int | None = call_result_summary.provider_prompt_tokens
    int_output_tokens: int | None = call_result_summary.provider_completion_tokens
    int_cache_write_5m_tokens: int | None = (
        call_result_summary.provider_cache_write_5m_tokens
    )
    int_cache_write_1h_tokens: int | None = (
        call_result_summary.provider_cache_write_1h_tokens
    )
    if (
        int_input_tokens is None
        and int_output_tokens is None
        and int_cache_write_5m_tokens is None
        and int_cache_write_1h_tokens is None
        and call_result_summary.provider_cache_write_30m_tokens is None
        and call_result_summary.provider_cache_write_12h_tokens is None
    ):
        # Early return because there is no usage to cost.
        return None
    int_cached: int = call_result_summary.provider_cached_input_tokens or 0
    int_write_30m: int = call_result_summary.provider_cache_write_30m_tokens or 0
    int_write_12h: int = call_result_summary.provider_cache_write_12h_tokens or 0
    int_cached_audio: int = call_result_summary.provider_cached_audio_input_tokens or 0
    int_non_cached_input: int = max(
        (int_input_tokens or 0) - int_cached - int_write_30m - int_write_12h, 0
    )
    # Normal return with the priced call.
    return pricing.compute_token_cost(
        input_tokens=int_non_cached_input,
        output_tokens=int_output_tokens or 0,
        cached_input_tokens=int_cached,
        cache_write_5m_tokens=int_cache_write_5m_tokens or 0,
        cache_write_1h_tokens=int_cache_write_1h_tokens or 0,
        cache_write_30m_tokens=int_write_30m,
        cache_write_12h_tokens=int_write_12h,
        reasoning_tokens=call_result_summary.provider_reasoning_tokens or 0,
        audio_input_tokens=max(
            (call_result_summary.provider_audio_input_tokens or 0) - int_cached_audio,
            0,
        ),
        cached_audio_input_tokens=int_cached_audio,
    )


class CallPrice(NamedTuple):
    """
    What one call cost at registry prices, and which prices were used.

    Attributes:
        usd_cost: The cost, or None when no part of the call could be priced.
        list_pricing: The distinct registry entries the cost came from: one,
            unless the call's requests ran on several models.
        unpriced_requests: How many of the call's requests usd_cost leaves
            out. 0 on a call that is one request.
    """

    usd_cost: Decimal | None
    list_pricing: list[AIModelPricing]
    unpriced_requests: int = 0

    def shared(self, str_field: str) -> Any:
        """The field's value when every price used agrees on it, else None."""
        list_values: list[Any] = [
            getattr(pricing, str_field) for pricing in self.list_pricing
        ]
        # Normal return with the one value, or None when there are several.
        return (
            list_values[0]
            if list_values and all(value == list_values[0] for value in list_values)
            else None
        )


def _pricing_for_reported_model(
    call_context: AiApiCallContextModel, str_model: str
) -> AIModelPricing | None:
    """
    Pricing for the model a provider says answered. A dated snapshot
    (`claude-haiku-4-5-20251001`) is priced as the model it is a snapshot of.
    None when neither name is on record: the request is then unpriced, not
    priced as the model the client happens to be set to.
    """
    # Loop over the exact name, then the name without its snapshot date.
    for str_name in dict.fromkeys(
        (str_model, PATTERN_SNAPSHOT_DATE.sub("", str_model))
    ):
        pricing: AIModelPricing | None = resolve_call_pricing(
            replace(
                call_context,
                model_name=str_name,
                # The call's own pricing name is for the client's model.
                dict_metadata={
                    str_key: value
                    for str_key, value in call_context.dict_metadata.items()
                    if str_key != PRICING_MODEL_METADATA_KEY
                },
            )
        )
        if pricing is not None:
            # Early return with the priced entry.
            return pricing
    # Normal return: the model has no price on record.
    return None


def price_call(
    call_context: AiApiCallContextModel,
    call_result_summary: AiApiCallResultSummaryModel,
) -> CallPrice:
    """
    Prices one call at registry rates. The per-call cost event and the
    request line item both use it, so the two never disagree.

    A call made of several requests is the sum of them, each at the rates of
    the model the provider says answered it, or of the call's model when the
    provider named none.

    Args:
        call_context: Provider-boundary call metadata.
        call_result_summary: Provider-result usage for the call.

    Returns:
        The cost, the prices it came from, and how many requests it omits.
    """
    if call_context.operation in FROZENSET_FREE_OPERATIONS:
        # Early return: the tokens reported are a measurement, not usage.
        return CallPrice(None, [])
    pricing_call: AIModelPricing | None = resolve_call_pricing(call_context)
    if not call_result_summary.provider_request_usages:
        # Early return with the price of a call that is one request.
        return CallPrice(
            (
                compute_call_cost(pricing_call, call_result_summary)
                if pricing_call is not None
                else None
            ),
            [pricing_call] if pricing_call is not None else [],
        )
    list_costs: list[Decimal] = []
    list_pricing: list[AIModelPricing] = []
    int_unpriced: int = 0
    # Looked up once per model: a batch can hold 100,000 requests.
    dict_pricing: dict[str | None, AIModelPricing | None] = {None: pricing_call}
    # Loop over the requests so each is priced alone, as its own model.
    for usage in call_result_summary.provider_request_usages:
        str_model: str | None = usage.provider_reported_model
        if str_model is not None and str_model not in dict_pricing:
            dict_pricing[str_model] = _pricing_for_reported_model(
                call_context, str_model
            )
        pricing: AIModelPricing | None = dict_pricing[str_model]
        usd_request: Decimal | None = (
            compute_call_cost(
                pricing, replace(call_result_summary, provider_request_usages=(usage,))
            )
            if pricing is not None
            else None
        )
        if pricing is None or usd_request is None:
            int_unpriced += 1
            continue
        list_costs.append(usd_request)
        if pricing not in list_pricing:
            list_pricing.append(pricing)
    # Normal return with the priced requests' sum.
    return CallPrice(
        sum(list_costs, Decimal("0")) if list_costs else None,
        list_pricing,
        int_unpriced,
    )


def reported_call_cost(
    call_result_summary: AiApiCallResultSummaryModel,
) -> tuple[Decimal, str | None] | None:
    """
    The cost a remote service reported for one call, with its source.

    An engine that calls no model itself, such as a harness run whose model
    turns go through another service, reports that service's dollars. The
    per-call cost event and the request line item both use them in place of
    registry pricing, so the two never disagree.

    Args:
        call_result_summary: The call's usage summary.

    Returns:
        (usd, source), or None when the call has no reported cost.
    """
    usd_reported: Decimal | None = call_result_summary.provider_reported_usd_cost
    if usd_reported is None:
        # Early return: registry pricing applies.
        return None
    # Normal return with the reported dollars and who reported them.
    return usd_reported, call_result_summary.provider_reported_cost_source


def build_line_item(
    *,
    call_context: AiApiCallContextModel,
    call_result_summary: AiApiCallResultSummaryModel | None,
    float_elapsed_ms: float,
    exception: BaseException | None = None,
) -> AIRequestCostLineItem:
    """
    Builds the request line item for one provider call.

    Args:
        call_context: Provider-boundary call metadata (tags carry the router
            role, tier, and method).
        call_result_summary: Usage summary when the call answered; None when
            it raised.
        float_elapsed_ms: Wall-clock provider time.
        exception: What the call raised, if it failed.

    Returns:
        The line item, priced when the call answered on a priced model.
    """
    dict_tags: Mapping[str, str] = call_context.dict_tags
    str_role: str = (
        LINE_ITEM_ROLE_CLASSIFIER
        if dict_tags.get(TAG_ROUTER_ROLE) == TAG_VALUE_CLASSIFIER_ROLE
        else LINE_ITEM_ROLE_ATTEMPT
    )
    str_outcome: str = LINE_ITEM_OUTCOME_OK
    str_error_type: str | None = None
    str_fallback_reason: str | None = None
    if exception is not None:
        reason: Any = getattr(exception, "fallback_reason", None)
        if reason is None:
            # An engine that raises its SDK's own error, or wraps it, still
            # gets the reason on the record.
            typed: AiProviderRequestError | None = map_provider_exception(
                exception, provider_engine=call_context.provider_engine
            )
            reason = typed.fallback_reason if typed is not None else None
        str_outcome = LINE_ITEM_OUTCOME_ERROR
        str_error_type = type(exception).__name__
        str_fallback_reason = getattr(reason, "value", reason)
        if call_result_summary is None:
            # A billed failure (an answer the library could not use) carries
            # the provider's usage on the exception; a 529 carries none.
            call_result_summary = summary_from_exception_usage(
                exception, float_elapsed_ms
            )
    if call_result_summary is None:
        # Early return with a failed attempt: a call, but nothing billed.
        return AIRequestCostLineItem(
            call_id=call_context.call_id,
            provider=call_context.provider_vendor,
            provider_engine=call_context.provider_engine,
            model=call_context.model_name,
            operation=call_context.operation,
            role=str_role,
            route_tier=dict_tags.get(TAG_ROUTE_TIER),
            route_method=dict_tags.get(TAG_ROUTE_METHOD),
            outcome=str_outcome,
            error_type=str_error_type,
            fallback_reason=str_fallback_reason,
            elapsed_ms=float_elapsed_ms,
            turn_id=RESUMED_TURN_ID.get(),
            batch_id=call_context.dict_metadata.get(BATCH_ID_METADATA_KEY),
        )
    usd_cost: Decimal | None
    str_pricing_source: str | None = None
    pricing_effective_date: date | None = None
    int_unpriced_requests: int = 0
    reported: tuple[Decimal, str | None] | None = reported_call_cost(
        call_result_summary
    )
    if reported is not None:
        usd_cost, str_pricing_source = reported
    else:
        price: CallPrice = price_call(call_context, call_result_summary)
        usd_cost = price.usd_cost
        str_pricing_source = price.shared("source")
        pricing_effective_date = price.shared("effective_date")
        int_unpriced_requests = price.unpriced_requests
    dict_builtin_uses, usd_builtin, tuple_builtin_unpriced = builtin_tool_pricing(
        call_context, call_result_summary
    )
    if reported is not None:
        # A remote service's reported cost already covers its tools.
        tuple_builtin_unpriced = ()
    elif usd_cost is not None and usd_builtin is not None:
        usd_cost += usd_builtin
    # Normal return with the priced (or unpriced) billed call.
    return AIRequestCostLineItem(
        call_id=call_context.call_id,
        provider=call_context.provider_vendor,
        provider_engine=call_context.provider_engine,
        model=call_context.model_name,
        operation=call_context.operation,
        role=str_role,
        route_tier=dict_tags.get(TAG_ROUTE_TIER),
        route_method=dict_tags.get(TAG_ROUTE_METHOD),
        input_tokens=call_result_summary.provider_prompt_tokens,
        output_tokens=call_result_summary.provider_completion_tokens,
        cached_input_tokens=call_result_summary.provider_cached_input_tokens,
        cache_write_5m_tokens=call_result_summary.provider_cache_write_5m_tokens,
        cache_write_1h_tokens=call_result_summary.provider_cache_write_1h_tokens,
        cache_write_30m_tokens=call_result_summary.provider_cache_write_30m_tokens,
        cache_write_12h_tokens=call_result_summary.provider_cache_write_12h_tokens,
        reasoning_tokens=call_result_summary.provider_reasoning_tokens,
        usd_cost=usd_cost,
        pricing_source=str_pricing_source,
        pricing_effective_date=pricing_effective_date,
        estimated=reported is None and call_result_summary.tokens_estimated,
        outcome=str_outcome,
        error_type=str_error_type,
        fallback_reason=str_fallback_reason,
        elapsed_ms=float_elapsed_ms,
        turn_id=RESUMED_TURN_ID.get(),
        builtin_tool_uses=dict_builtin_uses,
        builtin_tool_usd=usd_builtin,
        builtin_tool_unpriced=tuple_builtin_unpriced,
        provider_reported_model=call_result_summary.provider_reported_model,
        provider_response_id=call_result_summary.provider_response_id,
        uncharged=(
            call_result_summary.uncharged
            if call_result_summary.uncharged is not None
            else call_context.operation in FROZENSET_UNCHARGED_OPERATIONS
        ),
        batch_id=call_context.dict_metadata.get(BATCH_ID_METADATA_KEY),
        unpriced_requests=int_unpriced_requests,
    )


def builtin_tool_pricing(
    call_context: AiApiCallContextModel,
    call_result_summary: AiApiCallResultSummaryModel,
) -> tuple[dict[str, int], Decimal | None, tuple[str, ...]]:
    """
    What one call's built-in tools ran, cost, and could not be priced.

    The per-call cost event and the request line item both read it, so the
    two never disagree.

    Args:
        call_context: Provider-boundary call metadata.
        call_result_summary: The call's usage summary; its metadata carries
            the use counts the engine reported.

    Returns:
        (uses by kind name, the provider's fee for them, the used kinds
        with no price on record). The fee is None when nothing ran or no
        used kind has a price on record.
    """
    dict_uses: dict[str, int] = uses_from_metadata(call_result_summary.dict_metadata)
    if not dict_uses:
        # Early return: the call ran no built-in tool.
        return {}, None, ()
    metadata: Mapping[str, Any] = call_context.dict_metadata
    str_provider: str = str(
        metadata.get(PRICING_PROVIDER_METADATA_KEY) or call_context.provider_vendor
    )
    str_model: str | None = (
        metadata.get(PRICING_MODEL_METADATA_KEY) or call_context.model_name
    )
    usd_fee, tuple_unpriced = builtin_tool_cost(str_provider, str_model, dict_uses)
    # Normal return with the counts, their fee, and what has no price.
    return dict_uses, usd_fee, tuple_unpriced


def note_billed_answers(exception: BaseException, list_usages: Sequence[Any]) -> None:
    """
    Records on a failure the answers the provider had billed before it, so
    the failed call is costed: an answer the library could not use, each one
    a retry replaced, or the audio transcribed so far.

    Args:
        exception: The failure the caller will see. Its `usage` becomes the
            last answer's, unless it already carries one.
        list_usages: One AITokenUsage-shaped object per answer, or None for
            an answer whose usage the provider did not report.
    """
    if not list_usages:
        # Early return: nothing was answered, so nothing was billed.
        return None
    try:
        setattr(exception, BILLED_ANSWERS_ATTRIBUTE, tuple(list_usages))
        if list_usages[-1] is not None and getattr(exception, "usage", None) is None:
            setattr(exception, "usage", list_usages[-1])
    except (AttributeError, TypeError):
        # An exception type with slots takes no attribute; the caller's
        # error matters more than its billing note.
        _LOGGER.debug("billed_answers_not_noted")
    # Normal return after noting the answers.
    return None


def note_answer_details(exception: BaseException, dict_details: dict[str, Any]) -> None:
    """
    Records on a failure what else is known about its billed answer.

    Args:
        exception: The failure the caller will see.
        dict_details: AiApiCallResultSummaryModel fields by name, such as
            `provider_response_id`. They reach the call's record only when
            the failure was billed.
    """
    try:
        setattr(exception, ANSWER_DETAILS_ATTRIBUTE, dict(dict_details))
    except (AttributeError, TypeError):
        # As in note_billed_answers.
        _LOGGER.debug("answer_details_not_noted")
    # Normal return after noting the details.
    return None


def billed_answers_kwargs(list_usages: Sequence[Any]) -> dict[str, Any]:
    """
    The tokens of a call the provider answered several times: their sum, and
    each answer's own so it is priced alone. An answer with no usage keeps
    its place with no counts, so it is unpriced rather than free.

    Args:
        list_usages: One AITokenUsage-shaped object, or None, per answer.

    Returns:
        Keyword arguments for a result summary or an observed result.
    """
    from ai_api_unified.middleware.observability_runtime import (
        AiApiProviderRequestUsage,
    )

    def _total(str_field: str) -> int | None:
        list_values: list[int] = [
            value
            for usage in list_usages
            if (value := getattr(usage, str_field, None)) is not None
        ]
        # Normal return with the sum, or None when no answer reported it.
        return sum(list_values) if list_values else None

    # Normal return with the totals and each answer's own counts.
    return {
        **{
            str_provider_field: _total(str_field)
            for str_field, str_provider_field in DICT_REQUEST_USAGE_FIELDS.items()
        },
        "provider_total_tokens": _total("total_tokens"),
        "provider_request_usages": tuple(
            AiApiProviderRequestUsage(
                **{
                    str_provider_field: getattr(usage, str_field, None)
                    for str_field, str_provider_field in DICT_REQUEST_USAGE_FIELDS.items()
                }
            )
            for usage in list_usages
        ),
    }


def summary_from_exception_usage(
    exception: BaseException,
    float_elapsed_ms: float,
) -> AiApiCallResultSummaryModel | None:
    """
    Builds a usage summary from the `usage` an exception carries, when a
    billed answer was discarded (invalid structured output, a truncated
    structured answer), and from the cost a remote service reported for a
    failed call (a failed harness run).

    Args:
        exception: The failure; its `usage` attribute, when present, is an
            AITokenUsage-shaped object (input_tokens, output_tokens, ...),
            its `builtin_tool_uses` counts the built-in tools that ran, and
            its `reported_usd_cost` and `reported_cost_source`, when
            present, are the reported cost and who reported it. Its
            `billed_answers`, from note_billed_answers, holds the usage of
            each answer the provider billed before the failure, and
            note_answer_details adds other fields of the summary.
        float_elapsed_ms: Wall-clock provider time for the call.

    Returns:
        The summary, or None when the exception carries no usage with
        tokens, no reported cost, and no billed answer.
    """
    summary: AiApiCallResultSummaryModel | None = _billed_failure_summary(
        exception, float_elapsed_ms
    )
    dict_details: dict[str, Any] = getattr(exception, ANSWER_DETAILS_ATTRIBUTE, {})
    # Normal return with the summary, and the details noted with it.
    return replace(summary, **dict_details) if summary and dict_details else summary


def _billed_failure_summary(
    exception: BaseException,
    float_elapsed_ms: float,
) -> AiApiCallResultSummaryModel | None:
    """The summary from the usage and cost alone; see the caller."""
    from ai_api_unified.middleware.observability_runtime import (
        AiApiCallResultSummaryModel,
    )

    usage: Any = getattr(exception, "usage", None)
    usd_reported: Decimal | None = getattr(exception, "reported_usd_cost", None)
    str_reported_source: str | None = getattr(exception, "reported_cost_source", None)
    tuple_answers: tuple[Any, ...] = getattr(exception, BILLED_ANSWERS_ATTRIBUTE, ())
    if len(tuple_answers) > 1 or (
        tuple_answers
        and all(
            getattr(tuple_answers[0], str_field, None) is None
            for str_field in DICT_REQUEST_USAGE_FIELDS
        )
    ):
        # Early return: several answers, or one with no usage reported, which
        # was billed at a cost nobody knows.
        return AiApiCallResultSummaryModel(
            provider_elapsed_ms=float_elapsed_ms,
            **billed_answers_kwargs(tuple_answers),
        )
    if usage is None and usd_reported is None:
        # Early return: a transport failure carries nothing billable.
        return None
    tuple_counts: tuple[int | None, ...] = tuple(
        getattr(usage, str_field, None)
        for str_field in (
            "input_tokens",
            "output_tokens",
            "cached_input_tokens",
            "total_tokens",
            "cache_write_5m_tokens",
            "cache_write_1h_tokens",
            "cache_write_30m_tokens",
            "cache_write_12h_tokens",
        )
    )
    if all(value is None for value in tuple_counts) and usd_reported is None:
        # Early return: usage present but empty, so nothing was billed.
        return None
    # Normal return with the discarded answer's usage.
    return AiApiCallResultSummaryModel(
        provider_elapsed_ms=float_elapsed_ms,
        provider_prompt_tokens=tuple_counts[0],
        provider_completion_tokens=tuple_counts[1],
        provider_cached_input_tokens=tuple_counts[2],
        provider_total_tokens=tuple_counts[3],
        provider_cache_write_5m_tokens=tuple_counts[4],
        provider_cache_write_1h_tokens=tuple_counts[5],
        provider_cache_write_30m_tokens=tuple_counts[6],
        provider_cache_write_12h_tokens=tuple_counts[7],
        # Shares of the counts above, which some models price apart.
        provider_reasoning_tokens=getattr(usage, "reasoning_tokens", None),
        provider_audio_input_tokens=getattr(usage, "audio_input_tokens", None),
        provider_cached_audio_input_tokens=getattr(
            usage, "cached_audio_input_tokens", None
        ),
        provider_reported_usd_cost=usd_reported,
        provider_reported_cost_source=str_reported_source,
        dict_metadata=uses_metadata(
            getattr(exception, "builtin_tool_uses", None) or {}
        ),
    )


class RequestCostScope:
    """
    The mutable accumulator behind one request; `request_cost_scope()` yields it.

    Attributes:
        request_id: Correlation id pushed as the `request_id` tag.
        operation: Public operation the request started with.
        bool_owner: True on the scope itself, the outermost one that closes
            and emits. A nested `request_cost_scope()` call receives a
            JoinedRequestCostScope view with this False, so only the owner
            stores the report.
        report: The finished report once the owner's scope has closed.
    """

    def __init__(
        self,
        operation: str,
        request_id: str | None = None,
        *,
        default_request_id: str | None = None,
    ) -> None:
        from ai_api_unified.middleware.observability_runtime import (
            get_observability_context,
        )

        context = get_observability_context()
        # An id passed here wins, then the one the service set for its
        # caller's request, then the opener's default (a router's route id),
        # then a new one. Read here, when the request opens, so a stream made
        # before the caller's id was set still uses it.
        self.request_id: str = (
            request_id
            or CALLER_REQUEST_ID.get()
            or default_request_id
            or uuid.uuid4().hex
        )
        self.operation: str = operation
        self.bool_owner: bool = True
        self.report: AIRequestCostReport | None = None
        self._caller_id: str | None = context.caller_id
        self._session_id: str | None = context.session_id
        self._workflow_id: str | None = context.workflow_id
        self._tags: dict[str, str] = dict(context.tags)
        self._started_at: datetime = datetime.now(timezone.utc)
        self._perf_started: float = time.perf_counter()
        self._items: list[AIRequestCostLineItem] = []

    @property
    def items(self) -> list[AIRequestCostLineItem]:
        """Line items recorded so far, in call order."""
        # Normal return with a copy so callers cannot reorder the ledger.
        return list(self._items)

    def record(self, item: AIRequestCostLineItem) -> None:
        """Appends one provider call to the request."""
        self._items.append(item)
        # Normal return after recording.
        return None

    def mark_served(self) -> None:
        """
        Marks the most recent successful attempt as the one the request
        returned, with the earlier calls of the same resumed turn. Classifier
        calls are never served.
        """
        # Loop backward for the last answer that could have been returned.
        for int_index in range(len(self._items) - 1, -1, -1):
            item: AIRequestCostLineItem = self._items[int_index]
            if (
                item.outcome == LINE_ITEM_OUTCOME_OK
                and item.role != LINE_ITEM_ROLE_CLASSIFIER
            ):
                self._set_served(int_index, True)
                # Early return after marking the served answer.
                return None
        # Normal return: no successful attempt to mark.
        return None

    def discard_last_served(self) -> None:
        """
        Clears the served mark on the most recent served answer: it was
        marked when the provider call returned, and the library then
        rejected it (a failed response-model validation), so it is wasted.
        """
        # Loop backward for the item most recently marked served.
        for int_index in range(len(self._items) - 1, -1, -1):
            if self._items[int_index].served:
                self._set_served(int_index, False)
                # Early return after clearing the mark.
                return None
        # Normal return: nothing was marked.
        return None

    def _set_served(self, int_index: int, bool_served: bool) -> None:
        """
        Sets the served mark on one item and on the other successful calls
        of its resumed turn, which are parts of the same answer.
        """
        str_turn_id: str | None = self._items[int_index].turn_id
        # Loop over the items for the one named and its turn's other calls.
        for int_other, item in enumerate(self._items):
            bool_same_answer: bool = int_other == int_index or (
                str_turn_id is not None
                and item.turn_id == str_turn_id
                and item.outcome == LINE_ITEM_OUTCOME_OK
                and item.role != LINE_ITEM_ROLE_CLASSIFIER
            )
            if bool_same_answer and item.served != bool_served:
                self._items[int_other] = item.model_copy(update={"served": bool_served})
        # Normal return after setting the marks.
        return None

    def classifier_cost(self) -> Decimal | None:
        """Sum of priced classifier calls so far, or None when none ran."""
        list_costs: list[Decimal] = [
            item.usd_cost
            for item in self._items
            if item.role == LINE_ITEM_ROLE_CLASSIFIER and item.usd_cost is not None
        ]
        if not list_costs:
            # Early return: no priced classifier call.
            return None
        # Normal return with the classifier spend.
        return sum(list_costs, DECIMAL_ZERO)

    def build_report(self, status: str) -> AIRequestCostReport:
        """Totals the line items into the request report."""
        served: AIRequestCostLineItem | None = next(
            (item for item in reversed(self._items) if item.served), None
        )
        total_usd: Decimal = sum(
            (item.usd_cost for item in self._items if item.usd_cost is not None),
            DECIMAL_ZERO,
        )
        classifier_usd: Decimal = self.classifier_cost() or DECIMAL_ZERO
        wasted_usd: Decimal = sum(
            (
                item.usd_cost
                for item in self._items
                if item.usd_cost is not None
                and not item.served
                and item.role != LINE_ITEM_ROLE_CLASSIFIER
            ),
            DECIMAL_ZERO,
        )
        # Normal return with the totals.
        return AIRequestCostReport(
            request_id=self.request_id,
            operation=self.operation,
            status=status,
            started_at_utc=self._started_at,
            elapsed_ms=(time.perf_counter() - self._perf_started) * 1000.0,
            caller_id=self._caller_id,
            session_id=self._session_id,
            workflow_id=self._workflow_id,
            tags=dict(self._tags),
            served_by_engine=served.provider_engine if served else None,
            served_by_model=served.model if served else None,
            served_by_tier=served.route_tier if served else None,
            served_by_method=served.route_method if served else None,
            total_usd=total_usd,
            classifier_usd=classifier_usd,
            wasted_usd=wasted_usd,
            billed_calls=sum(1 for item in self._items if item.billed),
            failed_calls=sum(
                1 for item in self._items if item.outcome == LINE_ITEM_OUTCOME_ERROR
            ),
            unpriced_calls=sum(1 for item in self._items if item.unpriced),
            estimated_calls=sum(1 for item in self._items if item.estimated),
            calls=list(self._items),
        )


class JoinedRequestCostScope:
    """
    What a nested `request_cost_scope()` call receives: a view of the outer
    scope that records into it and reads from it, with `bool_owner` False so
    the joiner knows it neither closes the request nor stores the report.
    """

    def __init__(self, outer: RequestCostScope) -> None:
        self._outer: RequestCostScope = outer
        self.bool_owner: bool = False

    def __getattr__(self, str_name: str) -> Any:
        # Normal return: everything but ownership comes from the outer scope.
        return getattr(self._outer, str_name)


REQUEST_COST_SCOPE: ContextVar[RequestCostScope | None] = ContextVar(
    "ai_api_unified_request_cost_scope", default=None
)

# The request id a service set for its caller's request (`set_request_id`).
# A request scope opened with no id of its own uses it.
CALLER_REQUEST_ID: ContextVar[str | None] = ContextVar(
    "ai_api_unified_caller_request_id", default=None
)

# Lists that collect the reports of request scopes as they close. A list,
# not a value: a call run on a worker thread or task works in a copy of the
# context, and only a shared object carries its report back.
CLOSED_REQUEST_REPORTS: ContextVar[tuple[list[AIRequestCostReport], ...]] = ContextVar(
    "ai_api_unified_closed_request_reports", default=()
)


# The lists of the `collect_request_cost_reports` blocks open in this
# context. Kept apart from the lists above: a response cache hit goes to
# these and must not become the cost of a later exception.
class _ReportCollector:
    """
    The list of one `collect_request_cost_reports` block, closed when the
    block ends. A task or a copied context started inside the block keeps a
    reference to it, so the collector itself refuses reports once closed.
    """

    def __init__(self) -> None:
        self.list_reports: list[AIRequestCostReport] = []
        self._bool_open: bool = True
        self._lock: threading.Lock = threading.Lock()

    def add(self, report: AIRequestCostReport) -> None:
        """Appends the report while the block is open."""
        with self._lock:
            if self._bool_open:
                self.list_reports.append(report)
        # Normal return, with or without the report kept.
        return None

    def close(self) -> None:
        """Stops collecting; the list is complete from here on."""
        with self._lock:
            self._bool_open = False
        # Normal return after closing.
        return None


REQUEST_REPORT_COLLECTORS: ContextVar[tuple[_ReportCollector, ...]] = ContextVar(
    "ai_api_unified_request_report_collectors", default=()
)


@contextmanager
def cost_on_late_errors() -> Iterator[None]:
    """
    Attaches the cost of the request scopes that closed inside the block to
    an exception raised after them, when the exception carries none.

    An engine opens its request scope around the provider call. A check that
    runs once the call returned (a tool call cut off at the token limit, an
    output guardrail block) raises outside that scope, so the exception had
    no `cost` although the provider billed the call. A caller that charges
    failures (a spend limit) reads `exception.cost`.
    """
    list_reports: list[AIRequestCostReport] = []
    token: Token[tuple[list[AIRequestCostReport], ...]] = CLOSED_REQUEST_REPORTS.set(
        (*CLOSED_REQUEST_REPORTS.get(), list_reports)
    )
    try:
        yield
    except BaseException as exception:
        if list_reports and getattr(exception, "cost", None) is None:
            _attach_request_cost(
                exception,
                (
                    list_reports[-1]
                    if len(list_reports) == 1
                    else _merged_reports(list_reports)
                ),
            )
        raise
    finally:
        CLOSED_REQUEST_REPORTS.reset(token)


def _merged_reports(list_reports: list[AIRequestCostReport]) -> AIRequestCostReport:
    """The last report, with every report's line items and total."""
    last: AIRequestCostReport = list_reports[-1]
    return last.model_copy(
        update={
            "calls": [item for report in list_reports for item in report.calls],
            "total_usd": sum(
                (report.total_usd for report in list_reports), DECIMAL_ZERO
            ),
        }
    )


class RequestCallCapture(RequestCostScope):
    """
    The ledger of one public call, kept beside the request it runs in.

    It records the same line items as the request scope, but only the ones
    made while this call ran, and it never emits. On its first line item it
    takes the request's id and tags, so its report correlates with the
    request's `ai_api_request_cost` event even when the call joined a
    caller's larger request.

    Attributes:
        thinking: The thinking resolution of the latest non-classifier
            provider call; after a call returns, that is the served one.
        served_engine: Engine token of the chain candidate that served the
            call, when a fallback chain served it.
        served_model: That candidate's model.
        route_tier: Router tier that served the call, when a router did.
        route_method: How the router chose it.
        route_confidence: The classifier's confidence in its pick, when it
            ran and reported one.
    """

    def __init__(self, operation: str) -> None:
        super().__init__(operation)
        self.thinking: AIThinkingResolution | None = None
        self.served_engine: str | None = None
        self.served_model: str | None = None
        self.route_tier: str | None = None
        self.route_method: str | None = None
        self.route_confidence: float | None = None
        self._bool_adopted: bool = False

    def adopt(self, scope: RequestCostScope) -> None:
        """
        Takes the request's id and tags, once, keeping the tags this call
        opened with: a call tagged inside a larger request (with
        `observability_tags`) reports its own tags, while the request's
        shared report keeps only the request's.
        """
        if self._bool_adopted:
            # Early return: already correlated with its request.
            return None
        self._bool_adopted = True
        self.request_id = scope.request_id
        dict_call_tags: dict[str, str] = {
            str_key: str_value
            for str_key, str_value in self._tags.items()
            if str_key != TAG_REQUEST_ID
        }
        self._tags = {**dict(scope._tags), **dict_call_tags}
        # Normal return after adopting the request's identity.
        return None


REQUEST_CALL_CAPTURES: ContextVar[tuple[RequestCallCapture, ...]] = ContextVar(
    "ai_api_unified_request_call_captures", default=()
)


def note_call_tags(dict_tags: Mapping[str, str]) -> None:
    """
    Records tags the current public call sets after its capture opened,
    such as its per-call purpose hint, so the call's own report carries the
    value its events carry rather than the one the context held before.

    Args:
        dict_tags: The tags the call set.
    """
    tuple_captures: tuple[RequestCallCapture, ...] = REQUEST_CALL_CAPTURES.get()
    if not tuple_captures:
        # Early return: no public call is capturing.
        return None
    # The innermost capture belongs to the call that set the tags.
    tuple_captures[-1]._tags.update(dict_tags)
    # Normal return after updating the call's tags.
    return None


@contextmanager
def capture_request_calls(operation: str) -> Iterator[RequestCallCapture]:
    """
    Collects the line items of the provider calls made inside the block.

    Args:
        operation: Public operation name for the capture's report.

    Yields:
        The capture; call `build_report()` on it after the block's call
        returns.
    """
    capture: RequestCallCapture = RequestCallCapture(operation)
    token: Token[tuple[RequestCallCapture, ...]] = REQUEST_CALL_CAPTURES.set(
        (*REQUEST_CALL_CAPTURES.get(), capture)
    )
    try:
        yield capture
    finally:
        try:
            REQUEST_CALL_CAPTURES.reset(token)
        except ValueError:
            # Closed from another context; drop this capture directly.
            REQUEST_CALL_CAPTURES.set(
                tuple(c for c in REQUEST_CALL_CAPTURES.get() if c is not capture)
            )


def _capturing_non_classifier() -> tuple[RequestCallCapture, ...]:
    """Active captures, or none when the current call is the router's classifier."""
    tuple_captures: tuple[RequestCallCapture, ...] = REQUEST_CALL_CAPTURES.get()
    if not tuple_captures:
        # Early return: nothing is capturing.
        return ()
    from ai_api_unified.middleware.observability_runtime import (
        get_observability_context,
    )

    if (
        get_observability_context().tags.get(TAG_ROUTER_ROLE)
        == TAG_VALUE_CLASSIFIER_ROLE
    ):
        # Early return: the classifier's settings are not the answer's.
        return ()
    # Normal return with the captures to update.
    return tuple_captures


def note_call_thinking(resolution: AIThinkingResolution | None) -> None:
    """Records the thinking resolution of the provider call about to run."""
    # Loop over the active captures to record the level.
    for capture in _capturing_non_classifier():
        capture.thinking = resolution
    # Normal return after recording.
    return None


def note_served_route(
    *,
    engine: str | None = None,
    model: str | None = None,
    route_tier: str | None = None,
    route_method: str | None = None,
    route_confidence: float | None = None,
) -> None:
    """
    Records what a wrapper knows about the client that served a call: a
    fallback chain names the candidate's engine token and model, a router
    names the tier, how it was chosen, and the classifier's confidence.
    Fields left None are kept.
    """
    # Loop over the active captures to record the route.
    for capture in _capturing_non_classifier():
        if engine is not None:
            capture.served_engine = engine
        if model is not None:
            capture.served_model = model
        if route_tier is not None:
            capture.route_tier = route_tier
        if route_method is not None:
            capture.route_method = route_method
        if route_confidence is not None:
            capture.route_confidence = route_confidence
    # Normal return after recording.
    return None


def current_request_cost_scope() -> RequestCostScope | None:
    """The active request scope, or None outside any request."""
    # Normal return with the contextvar value.
    return REQUEST_COST_SCOPE.get()


def set_request_id(request_id: str | None) -> Token[str | None]:
    """
    Sets the request id that request records opened in this context use.

    A service sets it once per incoming request, to its caller's own id.
    Every request the library then opens in this context (a prompt, a routed
    call, a guardrail check, an embeddings call) writes that id as its
    `request_id`, and each provider call has it as `tag_request_id`. The
    records are otherwise the ones the library writes without it: same
    operation, same tags, same line items.

    The id wins over the one a router would use (its route id, which stays
    on the router's events as the `route_id` tag). An id passed to
    `request_cost_scope(request_id=...)` wins over this one.

    Two library calls made in one context write two records with the same
    id. Open `request_cost_scope()` around them to get one record for both.

    Args:
        request_id: The id to use, stored as given after trimming. None or a
            blank string clears it, and the library generates ids again.

    Returns:
        Token for `reset_request_id`.
    """
    str_trimmed: str = (request_id or "").strip()
    # Normal return with the token that restores the previous id.
    return CALLER_REQUEST_ID.set(str_trimmed or None)


def reset_request_id(token: Token[str | None]) -> None:
    """Restores the request id that was set before `set_request_id`."""
    CALLER_REQUEST_ID.reset(token)
    # Normal return after restoring the previous id.
    return None


def current_request_id() -> str | None:
    """The id `set_request_id` set in this context, or None."""
    # Normal return with the contextvar value.
    return CALLER_REQUEST_ID.get()


@contextmanager
def collect_request_cost_reports() -> Iterator[list[AIRequestCostReport]]:
    """
    Collects the report of every request that closes inside the block.

    Use it to read a call's record without owning its request scope, so the
    record stays the one the library writes (opening `request_cost_scope`
    around the call would make the library's own scope join yours, and its
    operation and default tags would be lost):

        with collect_request_cost_reports() as list_reports:
            vectors = embeddings_client.generate_embeddings(text)
        report = list_reports[-1]

    Reports arrive in the order their requests closed, failed requests and
    response cache hits included. A request that closes on a worker thread
    or task started inside the block is collected too, while the block is
    open; one that closes after the block ended is not.
    `client.last_request_cost` holds the same report, but belongs to
    whichever request on that client ended last.

    Yields:
        The list the reports are appended to. Read it after the calls
        return; it is complete when the block ends.
    """
    collector: _ReportCollector = _ReportCollector()
    token: Token[tuple[_ReportCollector, ...]] = REQUEST_REPORT_COLLECTORS.set(
        (*REQUEST_REPORT_COLLECTORS.get(), collector)
    )
    try:
        yield collector.list_reports
    finally:
        # Closed before the reset: a task or copied context started inside
        # the block still holds this collector and must add nothing more.
        collector.close()
        REQUEST_REPORT_COLLECTORS.reset(token)


def note_request_report(report: AIRequestCostReport) -> None:
    """
    Hands a finished request's report to every `collect_request_cost_reports`
    block open in this context. A closing request scope calls it, and so
    does a response cache hit, which opens no scope.
    """
    for collector in REQUEST_REPORT_COLLECTORS.get():
        collector.add(report)
    # Normal return after handing the report on.
    return None


def record_call_line_item(
    *,
    call_context: AiApiCallContextModel,
    call_result_summary: AiApiCallResultSummaryModel | None,
    float_elapsed_ms: float,
    exception: BaseException | None = None,
) -> None:
    """
    Adds one provider call to the active request scope, if any. Fails open:
    a pricing or bookkeeping error is logged and never reaches provider code.
    """
    scope: RequestCostScope | None = REQUEST_COST_SCOPE.get()
    if scope is None:
        # Early return: no request is open.
        return None
    try:
        item: AIRequestCostLineItem = build_line_item(
            call_context=call_context,
            call_result_summary=call_result_summary,
            float_elapsed_ms=float_elapsed_ms,
            exception=exception,
        )
        scope.record(item)
        # Loop over the calls capturing their own ledger.
        for capture in REQUEST_CALL_CAPTURES.get():
            capture.adopt(scope)
            capture.record(item)
    except Exception as record_exception:
        _LOGGER.warning(
            "request_cost_line_item_failed error_type=%s",
            record_exception.__class__.__name__,
        )
    # Normal return after recording (or logging the failure).
    return None


def _attach_request_cost(exception: BaseException, report: AIRequestCostReport) -> None:
    """
    Sets `exception.cost` to the report of the request it ended, so a caller
    that shares one client across tasks still gets this request's spend.
    """
    try:
        setattr(exception, "cost", report)
    except (AttributeError, TypeError):
        # An exception type with slots or a read-only attribute keeps its
        # own value; the report still went to the cost event.
        pass
    # Normal return after attaching (or skipping).
    return None


def _emit_request_cost(report: AIRequestCostReport) -> None:
    """Hands the finished report to the configured observability middleware."""
    from ai_api_unified.middleware.observability import get_observability_middleware

    try:
        get_observability_middleware().emit_request_cost(report)
    except Exception as exception:
        _LOGGER.warning(
            "request_cost_emit_failed error_type=%s",
            exception.__class__.__name__,
        )
    # Normal return: emission is best effort.
    return None


@contextmanager
def request_cost_scope(
    operation: str,
    *,
    request_id: str | None = None,
    default_request_id: str | None = None,
    dict_default_tags: Mapping[str, str] | None = None,
) -> Iterator[RequestCostScope | JoinedRequestCostScope]:
    """
    Opens (or joins) the request that provider calls are charged to.

    The outermost call owns the scope: on exit it totals the line items into
    `scope.report`, emits `ai_api_request_cost` when cost events are on, and
    restores the observability context. A nested call joins the outer scope
    and receives a view of it with `bool_owner` False. Use it directly to
    roll several library calls into one logical request, such as a workflow
    step:

        with request_cost_scope("summarize-contract") as scope:
            client.send_structured_output(...)
            client.send_prompt(...)
        print(scope.report.total_usd)

    Args:
        operation: Label for the request, such as the public method name or
            a workflow step.
        request_id: Correlation id; it wins over every other source. When
            omitted, the request uses the id set with `set_request_id`, then
            `default_request_id`, then a generated one.
        default_request_id: The id to use when none was passed and
            `set_request_id` set none. A router passes its `route_id`.
        dict_default_tags: Tags the request carries unless the caller's own
            observability tags set the same key (a client passes its
            config_id and config_version). Ignored when joining.

    Yields:
        The active scope, or a joined view of it. `scope.bool_owner` tells
        the caller whether it opened the scope; `scope.report` is set when
        the owner's block ends. When the owner's block raises, the exception
        also carries the report as `exception.cost`.
    """
    from ai_api_unified.middleware.observability_runtime import (
        get_observability_context,
        reset_observability_context,
        set_observability_context,
    )

    existing: RequestCostScope | None = REQUEST_COST_SCOPE.get()
    if existing is not None:
        # Early yield: join the outer request; its owner closes it.
        yield JoinedRequestCostScope(existing)
        return
    scope: RequestCostScope = RequestCostScope(
        operation, request_id=request_id, default_request_id=default_request_id
    )
    if dict_default_tags:
        scope._tags = {**dict(dict_default_tags), **scope._tags}
    token_scope: Token[RequestCostScope | None] = REQUEST_COST_SCOPE.set(scope)
    context = get_observability_context()
    token_context = set_observability_context(
        caller_id=context.caller_id,
        session_id=context.session_id,
        workflow_id=context.workflow_id,
        tags={
            **dict(dict_default_tags or {}),
            **dict(context.tags),
            TAG_REQUEST_ID: scope.request_id,
        },
    )
    str_status: str = REQUEST_STATUS_ERROR
    raised: BaseException | None = None
    try:
        yield scope
        str_status = REQUEST_STATUS_OK
    except BaseException as exception:
        raised = exception
        raise
    finally:
        try:
            reset_observability_context(token_context)
            REQUEST_COST_SCOPE.reset(token_scope)
        except ValueError:
            # A generator closed from another context cannot reset its
            # tokens; clear the scope directly so it does not leak.
            REQUEST_COST_SCOPE.set(None)
        try:
            scope.report = scope.build_report(str_status)
        except Exception as exception:
            _LOGGER.warning(
                "request_cost_report_failed error_type=%s",
                exception.__class__.__name__,
            )
        if scope.report is not None:
            _emit_request_cost(scope.report)
            if raised is not None:
                _attach_request_cost(raised, scope.report)
            # A public call that raises after this scope closed (an engine's
            # own refusal, an output guardrail block) attaches these reports.
            for list_reports in CLOSED_REQUEST_REPORTS.get():
                list_reports.append(scope.report)
            note_request_report(scope.report)
