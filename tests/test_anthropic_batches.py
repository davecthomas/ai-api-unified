# ruff: noqa: E402

# test_anthropic_batches.py
"""
Tests for Anthropic Message Batches support on the `claude` completions engine.

Covers the capability gate, request validation, submit/status/cancel/results
normalization, the run_batch blocking wrapper, and PII redaction of batch
prompts, all against a mocked SDK client.
"""

import asyncio
import os
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

pytest.importorskip("anthropic")

from ai_api_unified import (
    collect_request_cost_reports,
    reset_request_id,
    set_request_id,
)
from ai_api_unified.ai_base import (
    AIBatchItemStatus,
    AIBatchJob,
    AIBatchRequestItem,
    AIBatchStatus,
)
from ai_api_unified.ai_provider_exceptions import (
    AiProviderCapabilityUnsupportedError,
    AiProviderRequestError,
)
from ai_api_unified.completions.ai_anthropic_completions import AiAnthropicCompletions
from ai_api_unified.middleware.observability_runtime import get_observability_context


def _build_client(model: str = "claude-opus-4-8") -> AiAnthropicCompletions:
    with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
        client = AiAnthropicCompletions(model=model)
    client.client = Mock()
    return client


def _provider_batch(
    *,
    batch_id: str = "msgbatch_123",
    processing_status: str = "in_progress",
    processing: int = 2,
    succeeded: int = 0,
    errored: int = 0,
    canceled: int = 0,
    expired: int = 0,
) -> SimpleNamespace:
    return SimpleNamespace(
        id=batch_id,
        processing_status=processing_status,
        request_counts=SimpleNamespace(
            processing=processing,
            succeeded=succeeded,
            errored=errored,
            canceled=canceled,
            expired=expired,
        ),
        created_at=None,
        ended_at=None,
    )


def _reqs() -> list[AIBatchRequestItem]:
    return [
        AIBatchRequestItem(custom_id="a", prompt="Summarize the mat."),
        AIBatchRequestItem(
            custom_id="b", prompt="Translate hi.", max_response_tokens=64
        ),
    ]


class TestCapabilityGate:
    def test_anthropic_supports_batch(self) -> None:
        client = _build_client()
        assert client.capabilities.supports_batch is True

    def test_unsupported_engine_raises(self) -> None:
        # A client whose capabilities do not declare batch support must refuse.
        client = _build_client()
        with patch.object(
            type(client),
            "capabilities",
            property(
                lambda self: client._capabilities.model_copy(
                    update={"supports_batch": False}
                )
            ),
        ):
            with pytest.raises(AiProviderCapabilityUnsupportedError, match="batch"):
                client.submit_batch(_reqs())


class TestValidation:
    def test_empty_requests_raise(self) -> None:
        client = _build_client()
        with pytest.raises(ValueError, match="at least one"):
            client.submit_batch([])

    def test_duplicate_custom_ids_raise(self) -> None:
        client = _build_client()
        dupes = [
            AIBatchRequestItem(custom_id="x", prompt="one"),
            AIBatchRequestItem(custom_id="x", prompt="two"),
        ]
        with pytest.raises(ValueError, match="unique"):
            client.submit_batch(dupes)

    def test_empty_prompt_raises(self) -> None:
        client = _build_client()
        with pytest.raises(ValueError, match="empty prompt"):
            client.submit_batch([AIBatchRequestItem(custom_id="x", prompt="   ")])

    def test_empty_custom_id_raises(self) -> None:
        client = _build_client()
        with pytest.raises(ValueError, match="custom_id cannot be empty"):
            client.submit_batch([AIBatchRequestItem(custom_id="  ", prompt="hi")])

    def test_non_positive_max_response_tokens_raises(self) -> None:
        client = _build_client()
        with pytest.raises(ValueError, match="non-positive"):
            client.submit_batch(
                [AIBatchRequestItem(custom_id="x", prompt="hi", max_response_tokens=0)]
            )


class TestJobTerminalState:
    def test_canceling_is_not_terminal(self) -> None:
        job = AIBatchJob(
            batch_id="claude:b",
            provider_batch_id="b",
            status=AIBatchStatus.CANCELING,
        )
        assert job.is_terminal is False

    def test_in_progress_is_not_terminal(self) -> None:
        job = AIBatchJob(
            batch_id="claude:b", provider_batch_id="b", status=AIBatchStatus.IN_PROGRESS
        )
        assert job.is_terminal is False

    @pytest.mark.parametrize(
        "status",
        [
            AIBatchStatus.ENDED,
            AIBatchStatus.FAILED,
            AIBatchStatus.EXPIRED,
            AIBatchStatus.CANCELED,
        ],
    )
    def test_stopped_states_are_terminal(self, status: AIBatchStatus) -> None:
        job = AIBatchJob(batch_id="claude:b", provider_batch_id="b", status=status)
        assert job.is_terminal is True


class TestSubmit:
    def test_submit_builds_requests_and_normalizes_job(self) -> None:
        client = _build_client()
        client.client.messages.batches.create.return_value = _provider_batch()

        job: AIBatchJob = client.submit_batch(_reqs())

        assert isinstance(job, AIBatchJob)
        assert job.provider_batch_id == "msgbatch_123"
        assert job.batch_id == "claude:msgbatch_123"
        assert job.status is AIBatchStatus.IN_PROGRESS
        assert job.request_count == 2
        assert job.processing_count == 2
        assert job.provider_engine == "claude"

        create_kwargs = client.client.messages.batches.create.call_args.kwargs
        sent = create_kwargs["requests"]
        assert [r["custom_id"] for r in sent] == ["a", "b"]
        assert sent[0]["params"]["model"] == "claude-opus-4-8"
        assert sent[1]["params"]["max_tokens"] == 64
        assert sent[0]["params"]["messages"][0]["content"] == "Summarize the mat."

    def test_submit_redacts_prompts(self) -> None:
        client = _build_client()
        client.pii_middleware = SimpleNamespace(
            process_input=lambda text: "[REDACTED]",
            process_output=lambda text: text,
        )
        client.client.messages.batches.create.return_value = _provider_batch()

        client.submit_batch([AIBatchRequestItem(custom_id="a", prompt="My SSN is 1")])

        sent = client.client.messages.batches.create.call_args.kwargs["requests"]
        assert sent[0]["params"]["messages"][0]["content"] == "[REDACTED]"

    @pytest.mark.parametrize(
        ("str_direction", "bool_redacted"),
        [("input_only", True), ("input_output", True), ("output_only", False)],
    )
    def test_submit_redacts_system_prompts(
        self, str_direction: str, bool_redacted: bool
    ) -> None:
        client = _build_client()
        client.pii_middleware = SimpleNamespace(
            bool_enabled=True,
            str_direction=str_direction,
            process_input=lambda text: (
                text.replace("Olivia Carter", "<PERSON>") if bool_redacted else text
            ),
            process_output=lambda text: text,
        )
        client.client.messages.batches.create.return_value = _provider_batch()

        client.submit_batch(
            [
                AIBatchRequestItem(
                    custom_id="a",
                    prompt="Summarize her account.",
                    system_prompt="You assist Olivia Carter.",
                )
            ]
        )

        sent = client.client.messages.batches.create.call_args.kwargs["requests"]
        str_system = repr(sent[0]["params"]["system"])
        assert ("Olivia Carter" not in str_system) is bool_redacted
        assert ("<PERSON>" in str_system) is bool_redacted


class TestStatusAndCancel:
    def test_get_batch_strips_namespace(self) -> None:
        client = _build_client()
        client.client.messages.batches.retrieve.return_value = _provider_batch(
            processing_status="ended", processing=0, succeeded=2
        )

        job = client.get_batch("claude:msgbatch_123")

        client.client.messages.batches.retrieve.assert_called_once_with("msgbatch_123")
        assert job.status is AIBatchStatus.ENDED
        assert job.is_terminal is True
        assert job.succeeded_count == 2

    def test_cancel_batch(self) -> None:
        client = _build_client()
        client.client.messages.batches.cancel.return_value = _provider_batch(
            processing_status="canceling"
        )

        job = client.cancel_batch(
            AIBatchJob(
                batch_id="claude:msgbatch_123",
                provider_batch_id="msgbatch_123",
                status=AIBatchStatus.IN_PROGRESS,
            )
        )

        client.client.messages.batches.cancel.assert_called_once_with("msgbatch_123")
        assert job.status is AIBatchStatus.CANCELING


class TestResults:
    def test_results_normalize_success_and_error(self) -> None:
        client = _build_client()
        client.client.messages.batches.results.return_value = iter(
            [
                SimpleNamespace(
                    custom_id="a",
                    result=SimpleNamespace(
                        type="succeeded",
                        message=SimpleNamespace(
                            content=[SimpleNamespace(type="text", text="Hello")],
                            usage=SimpleNamespace(
                                input_tokens=10,
                                output_tokens=3,
                                cache_read_input_tokens=None,
                            ),
                        ),
                    ),
                ),
                SimpleNamespace(
                    custom_id="b",
                    result=SimpleNamespace(
                        type="errored",
                        error=SimpleNamespace(type="invalid_request"),
                    ),
                ),
            ]
        )

        results = client.get_batch_results("claude:msgbatch_123")

        assert len(results) == 2
        by_id = {r.custom_id: r for r in results}
        assert by_id["a"].status is AIBatchItemStatus.SUCCEEDED
        assert by_id["a"].text == "Hello"
        assert by_id["a"].provider_prompt_tokens == 10
        assert by_id["a"].provider_completion_tokens == 3
        assert by_id["b"].status is AIBatchItemStatus.ERRORED
        assert by_id["b"].error_message == "invalid_request"

    def test_results_report_cache_reads_and_writes(self) -> None:
        client = _build_client()
        client.client.messages.batches.results.return_value = iter(
            [
                SimpleNamespace(
                    custom_id="a",
                    result=SimpleNamespace(
                        type="succeeded",
                        message=SimpleNamespace(
                            content=[SimpleNamespace(type="text", text="Hello")],
                            usage=SimpleNamespace(
                                input_tokens=10,
                                output_tokens=3,
                                cache_read_input_tokens=400,
                                cache_creation_input_tokens=2000,
                                cache_creation=SimpleNamespace(
                                    ephemeral_5m_input_tokens=0,
                                    ephemeral_1h_input_tokens=2000,
                                ),
                            ),
                        ),
                    ),
                ),
            ]
        )

        (result,) = client.get_batch_results("claude:msgbatch_123")

        assert result.provider_cached_input_tokens == 400
        assert result.provider_cache_write_1h_tokens == 2000


class TestRunBatch:
    def test_run_batch_submits_polls_and_returns_results(self) -> None:
        client = _build_client()
        client.client.messages.batches.create.return_value = _provider_batch(
            processing_status="in_progress"
        )
        # First poll still in progress, second poll ended.
        client.client.messages.batches.retrieve.side_effect = [
            _provider_batch(processing_status="in_progress"),
            _provider_batch(processing_status="ended", processing=0, succeeded=1),
        ]
        client.client.messages.batches.results.return_value = iter(
            [
                SimpleNamespace(
                    custom_id="a",
                    result=SimpleNamespace(
                        type="succeeded",
                        message=SimpleNamespace(
                            content=[SimpleNamespace(type="text", text="done")],
                            usage=SimpleNamespace(
                                input_tokens=5,
                                output_tokens=1,
                                cache_read_input_tokens=None,
                            ),
                        ),
                    ),
                )
            ]
        )

        with patch("ai_api_unified.ai_base.time.sleep", return_value=None):
            results = client.run_batch(
                [AIBatchRequestItem(custom_id="a", prompt="go")],
                poll_interval_seconds=0.01,
            )

        assert [r.custom_id for r in results] == ["a"]
        assert results[0].text == "done"
        assert client.client.messages.batches.retrieve.call_count == 2

    def test_run_batch_times_out(self) -> None:
        client = _build_client()
        client.client.messages.batches.create.return_value = _provider_batch(
            processing_status="in_progress"
        )
        client.client.messages.batches.retrieve.return_value = _provider_batch(
            processing_status="in_progress"
        )

        with patch("ai_api_unified.ai_base.time.sleep", return_value=None):
            with pytest.raises(TimeoutError, match="did not end"):
                client.run_batch(
                    [AIBatchRequestItem(custom_id="a", prompt="go")],
                    timeout_seconds=0.0,
                    poll_interval_seconds=0.01,
                )


class TestBatchErrors:
    """A provider failure raises the library's typed error, as other calls do."""

    @staticmethod
    def _rate_limited() -> Exception:
        import anthropic
        import httpx

        response = httpx.Response(
            429,
            request=httpx.Request("POST", "https://api.anthropic.com/v1/batches"),
        )
        return anthropic.RateLimitError("rate limited", response=response, body=None)

    @pytest.mark.parametrize(
        ("str_sdk_method", "str_call"),
        [
            ("create", "submit"),
            ("retrieve", "get"),
            ("results", "results"),
            ("cancel", "cancel"),
        ],
    )
    def test_sdk_error_is_mapped(self, str_sdk_method: str, str_call: str) -> None:
        client = _build_client()
        getattr(client.client.messages.batches, str_sdk_method).side_effect = (
            self._rate_limited()
        )
        calls = {
            "submit": lambda: client.submit_batch(
                [AIBatchRequestItem(custom_id="a", prompt="Hi.")]
            ),
            "get": lambda: client.get_batch("msgbatch_1"),
            "results": lambda: client.get_batch_results("msgbatch_1"),
            "cancel": lambda: client.cancel_batch("msgbatch_1"),
        }
        with pytest.raises(AiProviderRequestError) as info:
            calls[str_call]()
        assert info.value.status_code == 429


# ── The cost of a batch ─────────────────────────────────────────────────────


def _succeeded(str_custom_id: str, **usage: int | None) -> SimpleNamespace:
    """One succeeded batch result with the given usage fields."""
    return SimpleNamespace(
        custom_id=str_custom_id,
        result=SimpleNamespace(
            type="succeeded",
            message=SimpleNamespace(
                content=[SimpleNamespace(type="text", text="ok")],
                usage=SimpleNamespace(
                    **{"cache_read_input_tokens": None, **usage},
                ),
            ),
        ),
    )


def _errored(str_custom_id: str) -> SimpleNamespace:
    """One errored batch result, which the provider does not bill."""
    return SimpleNamespace(
        custom_id=str_custom_id,
        result=SimpleNamespace(
            type="errored", error=SimpleNamespace(type="invalid_request")
        ),
    )


# claude-opus-4-8 list prices per token, and the share a batch is billed at.
OPUS_INPUT: Decimal = Decimal("5.00") / 1_000_000
OPUS_OUTPUT: Decimal = Decimal("25.00") / 1_000_000
OPUS_CACHED: Decimal = Decimal("0.50") / 1_000_000
OPUS_WRITE_1H: Decimal = Decimal("10.00") / 1_000_000
BATCH_SHARE: Decimal = Decimal("0.5")
BATCH_ID: str = "claude:msgbatch_123"


class TestBatchCost:
    def test_fetching_results_writes_one_record_at_half_price(self) -> None:
        client = _build_client()
        client.client.messages.batches.results.return_value = iter(
            [
                _succeeded("a", input_tokens=10, output_tokens=3),
                _errored("b"),
                _succeeded("c", input_tokens=1000, output_tokens=500),
            ]
        )

        client.get_batch_results(BATCH_ID)

        report = client.last_request_cost
        assert report is not None and report.status == "ok"
        assert report.operation == "get_batch_results"
        assert report.request_id == BATCH_ID
        assert report.tags["batch_id"] == BATCH_ID
        (item,) = report.calls
        assert item.operation == "get_batch_results" and item.served
        assert (item.input_tokens, item.output_tokens) == (1010, 503)
        assert item.model == "claude-opus-4-8"
        usd_list: Decimal = 1010 * OPUS_INPUT + 503 * OPUS_OUTPUT
        assert report.total_usd == usd_list * BATCH_SHARE
        assert report.billed_calls == 1 and report.unpriced_calls == 0

    def test_cache_reads_and_writes_are_priced_per_request(self) -> None:
        client = _build_client()
        client.client.messages.batches.results.return_value = iter(
            [
                _succeeded(
                    "a",
                    input_tokens=10,
                    output_tokens=3,
                    cache_read_input_tokens=400,
                    cache_creation_input_tokens=2000,
                    cache_creation=SimpleNamespace(
                        ephemeral_5m_input_tokens=0,
                        ephemeral_1h_input_tokens=2000,
                    ),
                ),
                _succeeded("b", input_tokens=100, output_tokens=50),
            ]
        )

        list_results = client.get_batch_results(BATCH_ID)

        usd_list: Decimal = Decimal("0")
        for result in list_results:
            int_cached: int = result.provider_cached_input_tokens or 0
            usd_list += (
                (result.provider_prompt_tokens - int_cached) * OPUS_INPUT
                + int_cached * OPUS_CACHED
                + (result.provider_cache_write_1h_tokens or 0) * OPUS_WRITE_1H
                + result.provider_completion_tokens * OPUS_OUTPUT
            )
        (item,) = client.last_request_cost.calls
        assert item.usd_cost == usd_list * BATCH_SHARE
        assert item.cached_input_tokens == 400
        assert item.cache_write_1h_tokens == 2000

    def test_a_batch_with_no_billed_request_costs_nothing(self) -> None:
        client = _build_client()
        client.client.messages.batches.results.return_value = iter(
            [_errored("a"), _errored("b")]
        )

        client.get_batch_results(BATCH_ID)

        report = client.last_request_cost
        assert report.total_usd == 0 and report.unpriced_calls == 0
        assert report.calls[0].usd_cost == 0

    def test_a_callers_request_id_wins_and_the_batch_id_stays_a_tag(self) -> None:
        client = _build_client()
        client.client.messages.batches.results.return_value = iter(
            [_succeeded("a", input_tokens=10, output_tokens=3)]
        )
        token = set_request_id("caller-req-1")
        try:
            with collect_request_cost_reports() as list_reports:
                client.get_batch_results(BATCH_ID)
        finally:
            reset_request_id(token)
        (report,) = list_reports
        assert report.request_id == "caller-req-1"
        assert report.tags["batch_id"] == BATCH_ID
        assert get_observability_context().tags == {}

    def test_a_job_object_and_the_async_twin_are_metered_too(self) -> None:
        client = _build_client()
        client.client.messages.batches.results.return_value = iter(
            [_succeeded("a", input_tokens=10, output_tokens=3)]
        )
        job = AIBatchJob(
            batch_id=BATCH_ID,
            provider_batch_id="msgbatch_123",
            status=AIBatchStatus.ENDED,
        )

        asyncio.run(client.aget_batch_results(job))

        report = client.last_request_cost
        assert report.request_id == BATCH_ID
        assert report.total_usd == (10 * OPUS_INPUT + 3 * OPUS_OUTPUT) * BATCH_SHARE

    def test_run_batch_leaves_the_results_record(self) -> None:
        client = _build_client()
        client.client.messages.batches.create.return_value = _provider_batch(
            processing_status="ended", processing=0, succeeded=1
        )
        client.client.messages.batches.results.return_value = iter(
            [_succeeded("a", input_tokens=5, output_tokens=1)]
        )

        client.run_batch([AIBatchRequestItem(custom_id="a", prompt="go")])

        report = client.last_request_cost
        assert report.operation == "get_batch_results"
        assert report.total_usd == (5 * OPUS_INPUT + 1 * OPUS_OUTPUT) * BATCH_SHARE

    def test_a_failed_fetch_writes_an_error_record_with_no_cost(self) -> None:
        client = _build_client()
        client.client.messages.batches.results.side_effect = (
            TestBatchErrors._rate_limited()
        )

        with pytest.raises(AiProviderRequestError):
            client.get_batch_results(BATCH_ID)

        report = client.last_request_cost
        assert report.status == "error" and report.total_usd == 0
        assert report.billed_calls == 0 and report.failed_calls == 1

    def test_submitting_polling_and_canceling_write_no_record(self) -> None:
        client = _build_client()
        client.client.messages.batches.create.return_value = _provider_batch()
        client.client.messages.batches.retrieve.return_value = _provider_batch()
        client.client.messages.batches.cancel.return_value = _provider_batch()

        with collect_request_cost_reports() as list_reports:
            job = client.submit_batch(_reqs())
            client.get_batch(job)
            client.cancel_batch(job)

        assert list_reports == [] and client.last_request_cost is None
