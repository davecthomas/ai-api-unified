# tests/test_request_cost.py
"""
Per-request cost: the request scope records one line item per provider call
(classifier, failed attempts, fallbacks, escalations), totals them into an
AIRequestCostReport, exposes it as `client.last_request_cost`, and emits one
`ai_api_request_cost` event on the cost topic when `emit_cost` is on.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import threading
import time
from collections.abc import Iterator
from dataclasses import replace
from decimal import Decimal
from typing import Any
from unittest.mock import Mock, patch

import pytest

from ai_api_unified import (
    AIProviderOrgInfoBase,
    AIRequestCostReport,
    AiFallbackReason as R,
    AiProviderRequestError,
    collect_request_cost_reports,
    request_cost_scope,
    reset_request_id,
    set_request_id,
)
from ai_api_unified.completions.ai_fallback_completions import (
    DEFAULT_FALLBACK_REASONS,
    AIFallbackCandidate,
    AiFallbackCompletions,
)
from ai_api_unified.middleware.middleware_config import ObservabilitySettingsModel
from ai_api_unified.middleware.observability import (
    COST_LOGGER_NAME,
    LoggerBackedObservabilityMiddleware,
    NoOpObservabilityMiddleware,
)
from ai_api_unified.middleware.observability_runtime import (
    AiApiCallContextModel,
    AiApiCallResultSummaryModel,
    AiApiProviderRequestUsage,
    execute_observed_call,
    get_observability_context,
    set_observability_context,
    reset_observability_context,
)
from ai_api_unified.middleware.request_cost import (
    OBSERVABILITY_EVENT_REQUEST_COST,
    AIRequestCostLineItem,
    RequestCostScope,
    build_line_item,
    current_request_cost_scope,
)
from tests.test_model_router import (
    _FakeClassifier,
    _FakeEngine,
    _router,
    _tier,
)

# gpt-5.4: 1000 in * 2.50/1M + 500 out * 15.00/1M = 0.0100
GPT_COST: Decimal = Decimal("0.0100")
# claude-opus-5: 1000 in * 5.00/1M + 500 out * 25.00/1M = 0.0175
OPUS_COST: Decimal = Decimal("0.0175")
# The fake classifier reports 12 input tokens on gpt-5.4: 12 * 2.50/1M
CLASSIFIER_COST: Decimal = Decimal("0.00003")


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
    int_level_before: int = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    yield handler
    logger.removeHandler(handler)
    logger.setLevel(int_level_before)


def _err(reason: R | None, status: int | None = 503) -> AiProviderRequestError:
    return AiProviderRequestError(
        f"fail:{reason}", status_code=status, fallback_reason=reason
    )


def _summary(result: Any, ms: float) -> AiApiCallResultSummaryModel:
    return AiApiCallResultSummaryModel(
        provider_elapsed_ms=ms,
        provider_prompt_tokens=1000,
        provider_completion_tokens=500,
    )


class _PricedEngine(_FakeEngine):
    """
    A fake engine whose calls run through the observed-call path with a
    priced identity, so each call becomes a line item with a USD cost.
    """

    def __init__(
        self,
        name: str,
        *,
        vendor: str = "openai",
        engine: str = "openai",
        model: str = "gpt-5.4",
        fail: Exception | None = None,
    ) -> None:
        super().__init__(name, fail=fail, engine=engine)
        self.vendor = vendor
        self.engine_label = engine
        self.priced_model = model
        self._observability_middleware = NoOpObservabilityMiddleware()

    def _resolve_observability_provider_vendor(self) -> str:
        return self.vendor

    def _resolve_observability_provider_engine(self) -> str:
        return self.engine_label

    def _resolve_observability_model_name(self) -> str | None:
        return self.priced_model

    def _observed(self, op: str, result: Any) -> Any:
        def _execute() -> Any:
            self._hit(op)
            return result

        return self._execute_provider_call_with_observability(
            capability="completions",
            operation=op,
            dict_input_metadata=None,
            callable_execute=_execute,
            callable_build_result_summary=_summary,
        )

    def send_prompt(self, prompt: str, **kwargs: Any) -> str:
        return self._observed("send_prompt", f"{self.model}:ok")

    async def asend_prompt(self, prompt: str, **kwargs: Any) -> str:
        async def _execute() -> str:
            self._hit("asend_prompt")
            return f"{self.model}:ok"

        return await self._execute_provider_acall_with_observability(
            capability="completions",
            operation="asend_prompt",
            dict_input_metadata=None,
            callable_execute=_execute,
            callable_build_result_summary=_summary,
        )

    def send_prompt_streaming(
        self, prompt: str, *, other_params: Any = None
    ) -> Iterator[str]:
        def _open() -> Iterator[str]:
            self._hit("send_prompt_streaming")
            yield f"{self.model}-1"
            yield f"{self.model}-2"

        return self._execute_streaming_provider_call_with_observability(
            operation="send_prompt_streaming",
            dict_input_metadata=None,
            callable_open_stream=_open,
            callable_build_result_summary=lambda ms: _summary(None, ms),
        )


class _PricedClassifier(_FakeClassifier):
    """The router test classifier, priced as an OpenAI gpt-5.4 call."""

    def __init__(self, choice: str | None = "hard") -> None:
        super().__init__(choice)
        self._observability_middleware = NoOpObservabilityMiddleware()

    def _resolve_observability_provider_vendor(self) -> str:
        return "openai"

    def _resolve_observability_provider_engine(self) -> str:
        return "openai"

    def _resolve_observability_model_name(self) -> str | None:
        return "gpt-5.4"


def _chain(*engines: _PricedEngine) -> AiFallbackCompletions:
    """A fallback chain over priced engines, each on its own account."""
    dict_by_label: dict[str, _PricedEngine] = {
        f"fake:{engine.model}": engine for engine in engines[1:]
    }
    return AiFallbackCompletions(
        primary=engines[0],
        primary_candidate=AIFallbackCandidate(
            engine="fake", model=str(engines[0].model), base_url="https://p.test"
        ),
        fallback_candidates=[
            AIFallbackCandidate(
                engine="fake",
                model=str(engine.model),
                base_url=f"https://{engine.model}.test",
            )
            for engine in engines[1:]
        ],
        client_builder=lambda candidate: dict_by_label[candidate.label],
        fallback_on=DEFAULT_FALLBACK_REASONS,
    )


def _context(model: str = "gpt-5.4", tags: dict[str, str] | None = None):
    from datetime import datetime, timezone

    return AiApiCallContextModel(
        call_id="call-1",
        event_time_utc=datetime.now(timezone.utc),
        capability="completions",
        operation="send_prompt",
        provider_vendor="openai",
        provider_engine="openai",
        model_name=model,
        model_version=None,
        direction="input",
        dict_tags=tags or {},
    )


# ── Line items from the observed-call path ──────────────────────────────────


class TestLineItems:
    def test_observed_call_records_ok_and_error_items_without_logger_middleware(
        self,
    ) -> None:
        with request_cost_scope("unit") as scope:
            execute_observed_call(
                observability_middleware=NoOpObservabilityMiddleware(),
                callable_build_call_context=lambda: _context(),
                callable_execute=lambda: "ok",
                callable_build_result_summary=_summary,
            )
            with pytest.raises(AiProviderRequestError):
                execute_observed_call(
                    observability_middleware=NoOpObservabilityMiddleware(),
                    callable_build_call_context=lambda: _context(),
                    callable_execute=lambda: (_ for _ in ()).throw(
                        _err(R.UNAVAILABLE, 529)
                    ),
                    callable_build_result_summary=_summary,
                )
        report: AIRequestCostReport = scope.report
        ok, failed = report.calls
        assert ok.outcome == "ok" and ok.usd_cost == GPT_COST and ok.billed
        assert failed.outcome == "error" and failed.usd_cost is None
        assert failed.error_type == "AiProviderRequestError"
        assert failed.fallback_reason == "unavailable" and not failed.billed
        assert report.billed_calls == 1 and report.failed_calls == 1
        assert report.total_usd == GPT_COST

    def test_nothing_is_recorded_outside_a_scope(self) -> None:
        assert current_request_cost_scope() is None
        execute_observed_call(
            observability_middleware=NoOpObservabilityMiddleware(),
            callable_build_call_context=lambda: _context(),
            callable_execute=lambda: "ok",
            callable_build_result_summary=_summary,
        )
        assert current_request_cost_scope() is None

    def test_line_item_cost_matches_the_per_call_cost_event(
        self, cost_capture: _CaptureHandler
    ) -> None:
        mw = LoggerBackedObservabilityMiddleware(
            ObservabilitySettingsModel(emit_cost=True)
        )
        ctx = _context(model="claude-opus-5")
        ctx = ctx.__class__(
            **{**ctx.__dict__, "provider_vendor": "anthropic", "dict_tags": {}}
        )
        summary = _summary(None, 1.0)
        mw.after_call(ctx, summary)
        item = build_line_item(
            call_context=ctx, call_result_summary=summary, float_elapsed_ms=1.0
        )
        assert str(item.usd_cost) == cost_capture.records[-1].args[1]["usd_cost"]
        assert item.usd_cost == OPUS_COST

    def test_a_batch_on_two_models_costs_the_same_on_the_event_and_the_record(
        self, cost_capture: _CaptureHandler
    ) -> None:
        mw = LoggerBackedObservabilityMiddleware(
            ObservabilitySettingsModel(emit_cost=True)
        )
        ctx = replace(
            _context(model="claude-opus-5"), provider_vendor="anthropic", dict_tags={}
        )
        summary = AiApiCallResultSummaryModel(
            provider_elapsed_ms=1.0,
            provider_request_usages=(
                AiApiProviderRequestUsage(
                    provider_prompt_tokens=1000,
                    provider_completion_tokens=100,
                    provider_reported_model="claude-sonnet-5",
                ),
                AiApiProviderRequestUsage(
                    provider_prompt_tokens=1000, provider_completion_tokens=100
                ),
                AiApiProviderRequestUsage(
                    provider_prompt_tokens=1000,
                    provider_completion_tokens=100,
                    provider_reported_model="no-such-model",
                ),
            ),
            price_multiplier=Decimal("0.5"),
        )
        mw.after_call(ctx, summary)
        item = build_line_item(
            call_context=ctx, call_result_summary=summary, float_elapsed_ms=1.0
        )
        dict_event = cost_capture.records[-1].args[1]
        assert str(item.usd_cost) == dict_event["usd_cost"]
        assert item.unpriced_requests == dict_event["unpriced_requests"] == 1

    def test_counting_tokens_writes_no_cost_event(
        self, cost_capture: _CaptureHandler
    ) -> None:
        mw = LoggerBackedObservabilityMiddleware(
            ObservabilitySettingsModel(emit_cost=True)
        )
        mw.after_call(
            replace(_context(model="claude-opus-5"), operation="count_tokens"),
            _summary(None, 1.0),
        )
        assert cost_capture.records == []

    def test_role_tier_and_method_come_from_tags(self) -> None:
        item = build_line_item(
            call_context=_context(
                tags={
                    "router_role": "classifier",
                    "route_tier": "medium",
                    "route_method": "classifier",
                }
            ),
            call_result_summary=_summary(None, 1.0),
            float_elapsed_ms=1.0,
        )
        assert item.role == "classifier"
        assert item.route_tier == "medium" and item.route_method == "classifier"

    def test_unpriced_model_is_billed_but_unpriced(self) -> None:
        item = build_line_item(
            call_context=_context(model="no-such-model"),
            call_result_summary=_summary(None, 1.0),
            float_elapsed_ms=1.0,
        )
        assert item.billed and item.usd_cost is None
        scope = RequestCostScope("x")
        scope.record(item)
        assert scope.build_report("ok").unpriced_calls == 1


# ── Wrappers ────────────────────────────────────────────────────────────────


class TestFallbackChain:
    def test_failed_primary_and_served_fallback_are_two_items_one_billed(
        self,
    ) -> None:
        chain = _chain(
            _PricedEngine("p", fail=_err(R.UNAVAILABLE, 529)),
            _PricedEngine(
                "f", vendor="anthropic", engine="claude", model="claude-opus-5"
            ),
        )
        assert chain.send_prompt("hi") == "f:ok"
        report = chain.last_request_cost
        assert report is not None and report.status == "ok"
        assert [item.outcome for item in report.calls] == ["error", "ok"]
        assert report.billed_calls == 1 and report.failed_calls == 1
        assert report.total_usd == OPUS_COST and report.wasted_usd == Decimal("0")
        assert report.served_by == "claude:claude-opus-5"
        assert report.calls[1].served and not report.calls[0].served
        # The engines were nested, so they own no report of their own.
        assert chain.primary.last_request_cost is None

    def test_exhausted_chain_reports_error_status(self) -> None:
        chain = _chain(
            _PricedEngine("p", fail=_err(R.UNAVAILABLE)),
            _PricedEngine("f", fail=_err(R.UNAVAILABLE)),
        )
        with pytest.raises(AiProviderRequestError):
            chain.send_prompt("hi")
        report = chain.last_request_cost
        assert report.status == "error" and report.failed_calls == 2
        assert report.served_by is None and report.total_usd == Decimal("0")

    def test_async_chain(self) -> None:
        chain = _chain(_PricedEngine("p", fail=_err(R.UNAVAILABLE)), _PricedEngine("f"))
        assert asyncio.run(chain.asend_prompt("hi")) == "f:ok"
        assert chain.last_request_cost.billed_calls == 1
        assert chain.last_request_cost.operation == "asend_prompt"

    def test_streaming_chain_reports_after_consumption(self) -> None:
        chain = _chain(_PricedEngine("p", fail=_err(R.UNAVAILABLE)), _PricedEngine("f"))
        stream = chain.send_prompt_streaming("hi")
        assert chain.last_request_cost is None
        assert list(stream) == ["f-1", "f-2"]
        report = chain.last_request_cost
        assert report.operation == "send_prompt_streaming"
        assert report.failed_calls == 1 and report.billed_calls == 1
        assert report.calls[1].served
        assert current_request_cost_scope() is None


class TestRouter:
    def _example_router(self) -> tuple[Any, dict[str, _PricedEngine]]:
        """
        The issue's example: the classifier picks medium; medium's first
        candidate returns a 529, its fallback fails too, and the hard tier
        answers.
        """
        engines = {
            "claude:m": _PricedEngine(
                "m",
                vendor="anthropic",
                engine="claude",
                model="claude-opus-5",
                fail=_err(R.UNAVAILABLE, 529),
            ),
            "google-gemini:g": _PricedEngine(
                "g",
                vendor="google",
                engine="google-gemini",
                model="gemini-3-pro",
                fail=_err(R.UNAVAILABLE, 503),
            ),
            "claude:h": _PricedEngine(
                "h", vendor="anthropic", engine="claude", model="claude-opus-5"
            ),
        }
        router = _router(
            engines,
            tiers=[
                _tier("medium", "claude:m", "google-gemini:g"),
                _tier("hard", "claude:h"),
            ],
            classifier=_PricedClassifier("medium"),
        )
        return router, engines

    def test_classifier_failed_attempts_and_escalation_are_one_request(self) -> None:
        router, _ = self._example_router()
        assert router.send_prompt("summarize this contract") == "h:ok"
        report = router.last_request_cost
        assert report is not None
        assert [item.role for item in report.calls] == [
            "classifier",
            "attempt",
            "attempt",
            "attempt",
        ]
        assert [item.outcome for item in report.calls] == ["ok", "error", "error", "ok"]
        assert len(report.calls) == 4
        assert report.billed_calls == 2 and report.failed_calls == 2
        assert report.classifier_usd == CLASSIFIER_COST
        assert report.total_usd == CLASSIFIER_COST + OPUS_COST
        assert report.wasted_usd == Decimal("0")
        assert report.served_by == "claude:claude-opus-5"
        assert (
            report.served_by_tier == "hard" and report.served_by_method == "classifier"
        )
        assert [item.route_tier for item in report.calls] == [
            None,
            "medium",
            "medium",
            "hard",
        ]

    def test_request_id_is_the_route_id_on_every_call(self) -> None:
        router, engines = self._example_router()
        router.send_prompt("x")
        report = router.last_request_cost
        for engine in engines.values():
            for tags in engine.tags_seen:
                assert tags["request_id"] == report.request_id
                assert tags["route_id"] == report.request_id
        assert router.classifier.tags_seen[0]["request_id"] == report.request_id
        assert dict(get_observability_context().tags) == {}

    def test_routed_log_prices_the_classifier_from_the_ledger(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        router, _ = self._example_router()
        with caplog.at_level(
            logging.INFO, logger="ai_api_unified.completions.ai_router_completions"
        ):
            router.send_prompt("x")
        routed = [
            r for r in caplog.records if getattr(r, "ai_router_event", "") == "routed"
        ]
        assert routed and routed[0].classifier_usd_cost == float(CLASSIFIER_COST)

    def test_async_router(self) -> None:
        router, _ = self._example_router()
        assert asyncio.run(router.asend_prompt("x")) == "h:ok"
        assert router.last_request_cost.billed_calls == 2

    def test_streaming_router(self) -> None:
        router, _ = self._example_router()
        assert list(router.send_prompt_streaming("x")) == ["h-1", "h-2"]
        report = router.last_request_cost
        assert report.operation == "send_prompt_streaming"
        assert len(report.calls) == 4 and report.calls[-1].served

    def test_wasted_is_a_billed_answer_nobody_used(self) -> None:
        scope = RequestCostScope("x")
        ok = build_line_item(
            call_context=_context(),
            call_result_summary=_summary(None, 1),
            float_elapsed_ms=1,
        )
        scope.record(ok)
        scope.record(ok.model_copy(update={"call_id": "call-2"}))
        scope.mark_served()
        report = scope.build_report("ok")
        assert report.total_usd == GPT_COST * 2
        assert report.wasted_usd == GPT_COST
        assert [item.served for item in report.calls] == [False, True]


class TestPlainEngineAndCallerScope:
    def test_plain_engine_call_is_a_one_call_request(self) -> None:
        engine = _PricedEngine("e")
        engine.send_prompt("hi")
        report = engine.last_request_cost
        assert report is not None and len(report.calls) == 1
        assert report.calls[0].served and report.total_usd == GPT_COST
        assert report.operation == "send_prompt"
        assert current_request_cost_scope() is None

    def test_caller_scope_composes_several_calls(self) -> None:
        engine = _PricedEngine("e")
        chain = _chain(_PricedEngine("p"))
        with request_cost_scope("workflow-step") as scope:
            assert scope.bool_owner
            engine.send_prompt("a")
            chain.send_prompt("b")
            with request_cost_scope("inner") as inner:
                assert not inner.bool_owner
                assert inner.request_id == scope.request_id
        assert scope.report.operation == "workflow-step"
        assert len(scope.report.calls) == 2
        assert scope.report.total_usd == GPT_COST * 2
        assert [item.served for item in scope.report.calls] == [True, True]
        # Nested clients did not own the request, so they keep no report.
        assert engine.last_request_cost is None
        assert chain.last_request_cost is None

    def test_caller_scope_keeps_context_ids_and_tags(self) -> None:
        token = set_observability_context(
            caller_id="svc", session_id="s1", workflow_id="w1", tags={"team": "x"}
        )
        try:
            with request_cost_scope("step", request_id="req-1") as scope:
                assert get_observability_context().tags["request_id"] == "req-1"
            assert get_observability_context().tags == {"team": "x"}
        finally:
            reset_observability_context(token)
        report = scope.report
        assert report.request_id == "req-1"
        assert (report.caller_id, report.session_id, report.workflow_id) == (
            "svc",
            "s1",
            "w1",
        )
        assert report.tags == {"team": "x"}

    def test_scope_closes_with_error_status_on_exception(self) -> None:
        with pytest.raises(RuntimeError):
            with request_cost_scope("step") as scope:
                raise RuntimeError("boom")
        assert scope.report.status == "error"
        assert current_request_cost_scope() is None


# ── An answer with no usage and no price ────────────────────────────────────


def _context_for(operation: str, model: str = "gpt-image-2"):
    """A call context for an operation the library has no token price for."""
    context = _context(model=model)
    return context.__class__(**{**context.__dict__, "operation": operation})


def _no_usage_summary(result: Any, ms: float) -> AiApiCallResultSummaryModel:
    return AiApiCallResultSummaryModel(provider_elapsed_ms=ms)


class TestAnswerWithNoUsage:
    def test_an_answered_call_with_no_usage_is_unpriced_not_free(self) -> None:
        with request_cost_scope("unit") as scope:
            execute_observed_call(
                observability_middleware=NoOpObservabilityMiddleware(),
                callable_build_call_context=lambda: _context_for("generate_images"),
                callable_execute=lambda: "image",
                callable_build_result_summary=_no_usage_summary,
            )
        report: AIRequestCostReport = scope.report
        (item,) = report.calls
        assert item.outcome == "ok" and item.usd_cost is None
        assert item.billed and item.unpriced
        assert report.billed_calls == 1 and report.unpriced_calls == 1
        assert report.total_usd == 0

    def test_a_token_model_that_reported_no_usage_is_unpriced(self) -> None:
        item = build_line_item(
            call_context=_context(),
            call_result_summary=_no_usage_summary(None, 1.0),
            float_elapsed_ms=1.0,
        )
        assert item.usd_cost is None and item.billed and item.unpriced

    def test_a_failed_call_with_no_usage_is_still_not_billed(self) -> None:
        item = build_line_item(
            call_context=_context_for("generate_images"),
            call_result_summary=None,
            float_elapsed_ms=1.0,
            exception=_err(R.UNAVAILABLE, 503),
        )
        assert item.outcome == "error" and not item.billed and not item.unpriced

    @pytest.mark.parametrize("operation", ["count_tokens", "download_video_result"])
    def test_an_operation_no_provider_charges_for_stays_free(
        self, operation: str
    ) -> None:
        item = build_line_item(
            call_context=_context_for(operation),
            call_result_summary=_no_usage_summary(None, 1.0),
            float_elapsed_ms=1.0,
        )
        assert item.outcome == "ok" and not item.billed and not item.unpriced

    def test_a_call_its_engine_marks_uncharged_is_not_billed(self) -> None:
        summary = replace(_no_usage_summary(None, 1.0), uncharged=True)
        item = build_line_item(
            call_context=_context_for("submit_video_generation"),
            call_result_summary=summary,
            float_elapsed_ms=1.0,
        )
        assert item.uncharged and not item.billed and not item.unpriced

    def test_an_uncharged_call_that_reports_usage_is_billed(self) -> None:
        item = build_line_item(
            call_context=_context_for("download_video_result", model="gpt-5.4"),
            call_result_summary=_summary(None, 1.0),
            float_elapsed_ms=1.0,
        )
        assert item.uncharged and item.billed and item.usd_cost == GPT_COST


class TestPriceMultiplier:
    def test_the_multiplier_scales_the_whole_token_cost(self) -> None:
        summary_list = _summary(None, 1.0)
        summary_half = replace(summary_list, price_multiplier=Decimal("0.5"))
        item_list = build_line_item(
            call_context=_context(),
            call_result_summary=summary_list,
            float_elapsed_ms=1.0,
        )
        item_half = build_line_item(
            call_context=_context(),
            call_result_summary=summary_half,
            float_elapsed_ms=1.0,
        )
        assert item_list.usd_cost == GPT_COST
        assert item_half.usd_cost == GPT_COST / 2

    def test_it_is_applied_once_over_several_requests(self) -> None:
        usage = AiApiProviderRequestUsage(
            provider_prompt_tokens=1000, provider_completion_tokens=500
        )
        summary = replace(
            _summary(None, 1.0),
            provider_prompt_tokens=2000,
            provider_completion_tokens=1000,
            provider_request_usages=(usage, usage),
            price_multiplier=Decimal("0.5"),
        )
        item = build_line_item(
            call_context=_context(), call_result_summary=summary, float_elapsed_ms=1.0
        )
        assert item.usd_cost == GPT_COST

    def test_each_request_bills_its_own_cache_writes(self) -> None:
        context = _context(model="claude-opus-5")
        context = context.__class__(
            **{**context.__dict__, "provider_vendor": "anthropic"}
        )
        summary = AiApiCallResultSummaryModel(
            provider_elapsed_ms=1.0,
            provider_prompt_tokens=0,
            provider_completion_tokens=0,
            provider_cache_write_1h_tokens=3_000_000,
            provider_request_usages=(
                AiApiProviderRequestUsage(
                    provider_prompt_tokens=0,
                    provider_completion_tokens=0,
                    provider_cache_write_1h_tokens=1_000_000,
                ),
                AiApiProviderRequestUsage(
                    provider_prompt_tokens=0,
                    provider_completion_tokens=0,
                    provider_cache_write_1h_tokens=2_000_000,
                ),
            ),
        )
        item = build_line_item(
            call_context=context, call_result_summary=summary, float_elapsed_ms=1.0
        )
        # claude-opus-5 writes a 1-hour cache at 10.00 per million tokens.
        assert item.usd_cost == Decimal("30.00")


class TestWrappersKeepTheBatchRecord:
    def _primed(self, client: Any, method: str) -> None:
        """Makes `client.<method>` open a request, as a real batch fetch does."""

        def _fetch(*args: Any, **kwargs: Any) -> list[Any]:
            with request_cost_scope("get_batch_results"):
                pass
            return []

        setattr(client, method, _fetch)

    def _wrappers(self) -> list[tuple[Any, Any]]:
        """(wrapper, the client it hands a batch to), for each wrapper."""
        chain = _chain(_PricedEngine("p"))
        router, _ = TestRouter()._example_router()
        return [(chain, chain.primary), (router, router._default_client)]

    @pytest.mark.parametrize("method", ["get_batch_results", "run_batch"])
    def test_a_wrapper_keeps_the_record_of_the_fetch(self, method: str) -> None:
        for wrapper, client in self._wrappers():
            self._primed(client, method)
            with collect_request_cost_reports() as list_reports:
                getattr(wrapper, method)("claude:msgbatch_1")
            assert wrapper.last_request_cost is list_reports[0]

    @pytest.mark.parametrize("method", ["get_batch_results", "run_batch"])
    def test_a_fetch_inside_a_callers_scope_leaves_the_record_alone(
        self, method: str
    ) -> None:
        for wrapper, client in self._wrappers():
            self._primed(client, method)
            wrapper.send_prompt("x")
            report_before = wrapper.last_request_cost
            assert report_before is not None
            with request_cost_scope("step"):
                getattr(wrapper, method)("claude:msgbatch_1")
            assert wrapper.last_request_cost is report_before

    def test_a_batch_that_opened_no_request_leaves_the_record_alone(self) -> None:
        def _refuse(*args: Any, **kwargs: Any) -> list[Any]:
            raise ValueError("Batch requires at least one request item.")

        for wrapper, client in self._wrappers():
            wrapper.send_prompt("x")
            report_before = wrapper.last_request_cost
            client.run_batch = _refuse
            with pytest.raises(ValueError):
                wrapper.run_batch([])
            assert wrapper.last_request_cost is report_before


# ── The caller's request id ─────────────────────────────────────────────────


@pytest.fixture
def caller_request_id() -> Iterator[str]:
    """Sets a caller's request id for the test and restores the one before."""
    token = set_request_id("caller-req-1")
    yield "caller-req-1"
    reset_request_id(token)


class TestCallerRequestId:
    def test_a_plain_call_uses_the_callers_id(self, caller_request_id: str) -> None:
        engine = _PricedEngine("e")
        engine.send_prompt("hi")
        assert engine.last_request_cost.request_id == caller_request_id
        assert engine.tags_seen[0]["request_id"] == caller_request_id

    def test_the_record_is_otherwise_the_one_written_without_it(self) -> None:
        engine = _PricedEngine("e")
        engine.send_prompt("hi")
        report_without = engine.last_request_cost
        token = set_request_id("caller-req-1")
        try:
            engine.send_prompt("hi")
        finally:
            reset_request_id(token)
        report_with = engine.last_request_cost
        assert report_with.request_id == "caller-req-1"
        assert report_with.operation == report_without.operation == "send_prompt"
        assert report_with.tags == report_without.tags
        assert report_with.total_usd == report_without.total_usd
        assert [item.role for item in report_with.calls] == [
            item.role for item in report_without.calls
        ]

    def test_it_wins_over_the_route_id_which_stays_a_tag(
        self, caller_request_id: str
    ) -> None:
        router, engines = TestRouter()._example_router()
        router.send_prompt("x")
        report = router.last_request_cost
        assert report.request_id == caller_request_id
        set_route_ids: set[str] = set()
        for engine in engines.values():
            for tags in engine.tags_seen:
                assert tags["request_id"] == caller_request_id
                set_route_ids.add(tags["route_id"])
        assert router.classifier.tags_seen[0]["request_id"] == caller_request_id
        assert len(set_route_ids) == 1
        assert set_route_ids != {caller_request_id}

    def test_async_and_streamed_routed_calls_use_it(self) -> None:
        async def _run() -> Any:
            token = set_request_id("caller-req-2")
            try:
                router, _ = TestRouter()._example_router()
                await router.asend_prompt("x")
                return router.last_request_cost
            finally:
                reset_request_id(token)

        assert asyncio.run(_run()).request_id == "caller-req-2"
        token = set_request_id("caller-req-3")
        try:
            router, _ = TestRouter()._example_router()
            list(router.send_prompt_streaming("x"))
        finally:
            reset_request_id(token)
        assert router.last_request_cost.request_id == "caller-req-3"

    def test_a_stream_reads_the_id_when_it_is_first_read(self) -> None:
        router, _ = TestRouter()._example_router()
        stream = router.send_prompt_streaming("x")
        token = set_request_id("set-after-the-stream-was-made")
        try:
            list(stream)
        finally:
            reset_request_id(token)
        assert router.last_request_cost.request_id == "set-after-the-stream-was-made"

    def test_an_id_passed_to_the_scope_wins(self, caller_request_id: str) -> None:
        with request_cost_scope("step", request_id="explicit") as scope:
            pass
        assert scope.report.request_id == "explicit"
        with request_cost_scope("step") as scope_default:
            pass
        assert scope_default.report.request_id == caller_request_id

    def test_every_request_in_the_context_has_the_same_id(
        self, caller_request_id: str
    ) -> None:
        engine = _PricedEngine("e")
        engine.send_prompt("a")
        report_first = engine.last_request_cost
        engine.send_prompt("b")
        assert report_first is not engine.last_request_cost
        assert report_first.request_id == engine.last_request_cost.request_id

    def test_reset_brings_generated_ids_back(self) -> None:
        engine = _PricedEngine("e")
        token = set_request_id("caller-req-1")
        reset_request_id(token)
        engine.send_prompt("hi")
        assert engine.last_request_cost.request_id != "caller-req-1"

    @pytest.mark.parametrize("value", [None, "", "   "])
    def test_none_or_blank_clears_it(self, value: str | None) -> None:
        token_outer = set_request_id("caller-req-1")
        token_inner = set_request_id(value)
        try:
            engine = _PricedEngine("e")
            engine.send_prompt("hi")
            assert engine.last_request_cost.request_id != "caller-req-1"
        finally:
            reset_request_id(token_inner)
            reset_request_id(token_outer)

    def test_the_id_is_trimmed(self) -> None:
        token = set_request_id("  caller-req-1  ")
        try:
            with request_cost_scope("step") as scope:
                pass
        finally:
            reset_request_id(token)
        assert scope.report.request_id == "caller-req-1"


class TestCollectRequestCostReports:
    def test_it_collects_each_request_in_closing_order(self) -> None:
        engine = _PricedEngine("e")
        engine_failing = _PricedEngine("f", fail=_err(R.UNAVAILABLE, 503))
        with collect_request_cost_reports() as list_reports:
            engine.send_prompt("a")
            report_first = engine.last_request_cost
            with pytest.raises(AiProviderRequestError):
                engine_failing.send_prompt("b")
            engine.send_prompt("c")
        assert [report.status for report in list_reports] == ["ok", "error", "ok"]
        assert list_reports[0] is report_first
        assert list_reports[2] is engine.last_request_cost
        assert list_reports[0].operation == "send_prompt"

    def test_nothing_is_collected_after_the_block(self) -> None:
        engine = _PricedEngine("e")
        with collect_request_cost_reports() as list_reports:
            pass
        engine.send_prompt("a")
        assert list_reports == []

    def test_a_context_copied_inside_the_block_stops_collecting_at_its_end(
        self,
    ) -> None:
        engine = _PricedEngine("e")
        with collect_request_cost_reports() as list_reports:
            context_copied = contextvars.copy_context()
        context_copied.run(engine.send_prompt, "a")
        assert list_reports == []

    def test_nested_blocks_each_get_the_report(self) -> None:
        engine = _PricedEngine("e")
        with collect_request_cost_reports() as list_outer:
            engine.send_prompt("a")
            with collect_request_cost_reports() as list_inner:
                engine.send_prompt("b")
        assert len(list_outer) == 2 and len(list_inner) == 1
        assert list_inner[0] is list_outer[1]

    def test_a_request_on_a_worker_thread_is_collected(self) -> None:
        async def _run() -> list[Any]:
            engine = _PricedEngine("e")
            with collect_request_cost_reports() as list_reports:
                await asyncio.to_thread(engine.send_prompt, "a")
            return list_reports

        list_collected = asyncio.run(_run())
        assert len(list_collected) == 1 and list_collected[0].status == "ok"

    def test_a_callers_scope_is_collected_once(self) -> None:
        engine = _PricedEngine("e")
        with collect_request_cost_reports() as list_reports:
            with request_cost_scope("step") as scope:
                engine.send_prompt("a")
                engine.send_prompt("b")
        assert list_reports == [scope.report]

    def test_a_collected_report_is_not_the_cost_of_a_later_error(self) -> None:
        engine = _PricedEngine("e")
        with pytest.raises(RuntimeError) as raised:
            with collect_request_cost_reports():
                engine.send_prompt("a")
                raise RuntimeError("after the call")
        assert getattr(raised.value, "cost", None) is None


# ── Emission ────────────────────────────────────────────────────────────────


class TestEmission:
    def test_request_cost_event_on_the_cost_topic(
        self, cost_capture: _CaptureHandler
    ) -> None:
        mw = LoggerBackedObservabilityMiddleware(
            ObservabilitySettingsModel(emit_cost=True)
        )
        chain = _chain(
            _PricedEngine("p", fail=_err(R.UNAVAILABLE, 529)), _PricedEngine("f")
        )
        for engine in (chain.primary, chain._client_at(1)):
            engine._observability_middleware = mw
        with patch(
            "ai_api_unified.middleware.observability.get_observability_middleware",
            return_value=mw,
        ):
            chain.send_prompt("hi")
        events = {r.args[0]: r.args[1] for r in cost_capture.records}
        assert set(events) == {"ai_api_call_cost", OBSERVABILITY_EVENT_REQUEST_COST}
        request = events[OBSERVABILITY_EVENT_REQUEST_COST]
        assert request["status"] == "ok" and request["operation"] == "send_prompt"
        assert request["total_usd"] == str(GPT_COST)
        assert request["classifier_usd"] == "0" and request["wasted_usd"] == "0"
        assert request["calls_count"] == 2
        assert request["billed_calls"] == 1 and request["failed_calls"] == 1
        assert request["served_by"] == "openai:gpt-5.4"
        assert [c["outcome"] for c in request["calls"]] == ["error", "ok"]
        assert request["calls"][0]["fallback_reason"] == "unavailable"
        assert request["calls"][1]["usd_cost"] == str(GPT_COST)
        assert request["elapsed_ms"] >= 0
        # The per-call cost event correlates with the request.
        per_call = events["ai_api_call_cost"]
        assert per_call["tag_request_id"] == request["request_id"]
        assert per_call["call_id"] == request["calls"][1]["call_id"]

    def test_no_request_event_when_emit_cost_is_off(
        self, cost_capture: _CaptureHandler
    ) -> None:
        mw = LoggerBackedObservabilityMiddleware(ObservabilitySettingsModel())
        engine = _PricedEngine("e")
        engine._observability_middleware = mw
        with patch(
            "ai_api_unified.middleware.observability.get_observability_middleware",
            return_value=mw,
        ):
            engine.send_prompt("hi")
        assert cost_capture.records == []
        # The report is still available programmatically.
        assert engine.last_request_cost.total_usd == GPT_COST

    def test_emission_failure_does_not_reach_the_caller(self) -> None:
        engine = _PricedEngine("e")
        with patch(
            "ai_api_unified.middleware.observability.get_observability_middleware",
            side_effect=RuntimeError("sink down"),
        ):
            assert engine.send_prompt("hi") == "e:ok"
        assert engine.last_request_cost is not None


class _OrgEngine(_PricedEngine):
    """A priced engine that records the thread its organization lookup ran on."""

    def __init__(self) -> None:
        super().__init__("o")
        self.list_org_threads: list[int] = []

    def _get_org_info_provider(self) -> AIProviderOrgInfoBase:
        self.list_org_threads.append(threading.get_ident())
        return AIProviderOrgInfoBase(org_id="org-1")


class TestOrgLookupOffLoop:
    """The async path looks up the provider organization on a worker thread."""

    @staticmethod
    async def _call(engine: _OrgEngine, int_calls: int = 1) -> int:
        for _ in range(int_calls):
            await engine.asend_prompt("hi")
        return threading.get_ident()

    def test_lookup_runs_on_a_worker_thread_once(self) -> None:
        engine = _OrgEngine()
        with request_cost_scope("unit"):
            int_loop_thread = asyncio.run(self._call(engine, int_calls=2))
        assert len(engine.list_org_threads) == 1
        assert engine.list_org_threads[0] != int_loop_thread

    def test_a_failed_lookup_is_not_retried(self) -> None:
        engine = _OrgEngine()
        engine._get_org_info_provider = Mock(side_effect=RuntimeError("down"))
        with request_cost_scope("unit"):
            asyncio.run(self._call(engine, int_calls=2))
        assert engine._get_org_info_provider.call_count == 1


class _SlowOrgEngine(_OrgEngine):
    """An org lookup slow enough for concurrent first calls to overlap."""

    def _get_org_info_provider(self) -> AIProviderOrgInfoBase:
        time.sleep(0.05)
        return super()._get_org_info_provider()


def test_concurrent_first_calls_make_one_org_lookup() -> None:
    engine = _SlowOrgEngine()

    async def _scenario() -> None:
        await asyncio.gather(*(engine.asend_prompt("hi") for _ in range(4)))

    with request_cost_scope("unit"):
        asyncio.run(_scenario())
    assert len(engine.list_org_threads) == 1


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
        "batch_id",
        "uncharged",
        "unpriced_requests",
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
                callable_build_result_summary=lambda result, ms: (
                    AiApiCallResultSummaryModel(
                        provider_elapsed_ms=ms,
                        provider_prompt_tokens=1000,
                        provider_completion_tokens=500,
                        provider_reported_model="provider-model-2026-01-15",
                        provider_response_id="answer-123",
                    )
                ),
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
