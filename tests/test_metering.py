# tests/test_metering.py
"""
Token and cost metering: Gemini output counts include thinking tokens (billed
at the output rate), line items carry the rates' source and date, and the
request report attributes cost by service, tenant, and purpose.
"""

from __future__ import annotations

import json
import os
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest

genai = pytest.importorskip("google.genai")
pytest.importorskip("anthropic")

from ai_api_unified import AIFactory  # noqa: E402
from ai_api_unified.ai_completions_exceptions import (  # noqa: E402
    StructuredOutputValidationError,
)
from ai_api_unified.ai_models_config import clear_models_config_cache  # noqa: E402
from ai_api_unified.completions.ai_google_gemini_completions import (  # noqa: E402
    GoogleGeminiCompletions,
)
from ai_api_unified.middleware.observability_runtime import (  # noqa: E402
    reset_observability_context,
    set_observability_context,
)
from ai_api_unified.pricing.pricing_registry import (  # noqa: E402
    PROVIDER_GOOGLE,
    get_model_pricing,
)
from tests.test_prompt_cache_hints import _anthropic  # noqa: E402


def _usage(**counts: Any) -> SimpleNamespace:
    return SimpleNamespace(
        usage_metadata=SimpleNamespace(
            prompt_token_count=counts.get("prompt", 15),
            candidates_token_count=counts.get("candidates"),
            thoughts_token_count=counts.get("thoughts"),
            total_token_count=counts.get("total"),
            cached_content_token_count=None,
        )
    )


class TestGeminiThinkingTokens:
    @pytest.mark.parametrize(
        ("candidates", "thoughts", "output", "reasoning"),
        [
            (3, 336, 339, 336),
            (12, None, 12, None),
            (None, 40, 40, 40),
            (None, None, None, None),
        ],
    )
    def test_output_is_answer_plus_thinking(
        self, candidates: Any, thoughts: Any, output: Any, reasoning: Any
    ) -> None:
        response = _usage(candidates=candidates, thoughts=thoughts)
        assert (
            GoogleGeminiCompletions._extract_gemini_completion_tokens(response)
            == output
        )
        assert (
            GoogleGeminiCompletions._extract_gemini_thought_tokens(response)
            == reasoning
        )

    def test_non_integer_fields_are_ignored(self) -> None:
        # Test doubles (Mock) answer any attribute; only ints count.
        response = SimpleNamespace(usage_metadata=Mock(candidates_token_count=5))
        assert GoogleGeminiCompletions._extract_gemini_completion_tokens(response) == 5

    def test_a_thinking_call_is_priced_on_all_output_tokens(self) -> None:
        with patch.object(
            GoogleGeminiCompletions,
            "_initialize_client",
            lambda self: setattr(self, "client", Mock()),
        ):
            engine = GoogleGeminiCompletions(model="gemini-2.5-flash")
        engine.client.models.generate_content.return_value = Mock(
            candidates=[
                Mock(
                    content=Mock(parts=[genai.types.Part(text="391")]),
                    finish_reason="FinishReason.STOP",
                )
            ],
            usage_metadata=SimpleNamespace(
                prompt_token_count=15,
                candidates_token_count=3,
                thoughts_token_count=336,
                total_token_count=354,
                cached_content_token_count=None,
            ),
            text="391",
        )
        engine.send_prompt("What is 17*23?")
        item = engine.last_request_cost.calls[0]
        assert item.output_tokens == 339 and item.reasoning_tokens == 336
        rates = get_model_pricing(PROVIDER_GOOGLE, "gemini-2.5-flash").token_rates
        expected = (
            Decimal(15) * rates.input_per_1m + Decimal(339) * rates.output_per_1m
        ) / Decimal(1_000_000)
        assert item.usd_cost == expected
        assert item.pricing_source and item.pricing_source.startswith("http")
        assert item.pricing_effective_date is not None
        fields = item.to_event_fields()
        assert fields["reasoning_tokens"] == 336
        assert (
            fields["pricing_effective_date"] == item.pricing_effective_date.isoformat()
        )


class TestGeminiAudioTokens:
    def _engine(self, **dict_cached: Any) -> Any:
        """
        An engine whose answers use 100 text and 1,000 audio tokens in and
        10 tokens out.
        """
        with patch.object(
            GoogleGeminiCompletions,
            "_initialize_client",
            lambda self: setattr(self, "client", Mock()),
        ):
            engine = GoogleGeminiCompletions(model="gemini-2.5-flash-lite")
        response = Mock(
            candidates=[
                Mock(
                    content=Mock(parts=[genai.types.Part(text="hi")]),
                    finish_reason="FinishReason.STOP",
                )
            ],
            usage_metadata=SimpleNamespace(
                prompt_token_count=1_100,
                candidates_token_count=10,
                thoughts_token_count=None,
                total_token_count=1_110,
                prompt_tokens_details=[
                    SimpleNamespace(modality="MediaModality.TEXT", token_count=100),
                    SimpleNamespace(modality="MediaModality.AUDIO", token_count=1_000),
                ],
                **{"cached_content_token_count": None, **dict_cached},
            ),
            text="hi",
        )
        engine.client.models.generate_content.return_value = response
        engine.client.models.generate_content_stream.return_value = iter([response])
        return engine

    def _cost(self, bool_stream: bool, **dict_cached: Any) -> Decimal:
        engine = self._engine(**dict_cached)
        if bool_stream:
            list(engine.send_prompt_streaming("What is said here?"))
        else:
            engine.send_prompt("What is said here?")
        return engine.last_request_cost.total_usd

    def test_a_billed_failure_keeps_the_audio_price(self) -> None:
        # "hi" is not JSON, so the answer is discarded after it was billed.
        engine = self._engine(
            cached_content_token_count=600,
            cache_tokens_details=[
                SimpleNamespace(modality="MediaModality.AUDIO", token_count=600)
            ],
        )
        with pytest.raises(StructuredOutputValidationError) as caught:
            engine.send_structured_output(
                "What is said here?",
                response_schema={
                    "type": "object",
                    "properties": {"said": {"type": "string"}},
                },
            )
        assert caught.value.usage.audio_input_tokens == 1_000
        assert caught.value.usage.cached_audio_input_tokens == 600
        assert engine.last_request_cost.total_usd == (
            100 * Decimal("0.10")
            + 400 * Decimal("0.30")
            + 600 * Decimal("0.03")
            + 10 * Decimal("0.40")
        ) / Decimal(1_000_000)

    @pytest.mark.parametrize("bool_stream", [False, True])
    def test_audio_with_its_own_price_is_billed_at_it(self, bool_stream: bool) -> None:
        # $0.10 per 1M text tokens, $0.30 audio, $0.40 output.
        assert self._cost(bool_stream) == (
            100 * Decimal("0.10") + 1_000 * Decimal("0.30") + 10 * Decimal("0.40")
        ) / Decimal(1_000_000)

    @pytest.mark.parametrize("bool_stream", [False, True])
    def test_cached_audio_is_billed_at_its_cached_price(
        self, bool_stream: bool
    ) -> None:
        usd_cost: Decimal = self._cost(
            bool_stream,
            cached_content_token_count=650,
            cache_tokens_details=[
                SimpleNamespace(modality="MediaModality.TEXT", token_count=50),
                SimpleNamespace(modality="MediaModality.AUDIO", token_count=600),
            ],
        )
        # Cached: $0.01 per 1M text tokens, $0.03 audio.
        assert usd_cost == (
            50 * Decimal("0.10")
            + 400 * Decimal("0.30")
            + 50 * Decimal("0.01")
            + 600 * Decimal("0.03")
            + 10 * Decimal("0.40")
        ) / Decimal(1_000_000)


class TestAttribution:
    def test_service_from_models_json_tags_every_request(self, tmp_path: Any) -> None:
        path = tmp_path / "models.json"
        path.write_text(
            json.dumps(
                {
                    "service": "billing-api",
                    "completions": {"engine": "claude", "model": "claude-haiku-4-5"},
                }
            )
        )
        clear_models_config_cache()
        try:
            with patch.dict(
                os.environ,
                {"AI_MODELS_CONFIG": str(path), "ANTHROPIC_API_KEY": "test-key"},
            ):
                client = AIFactory.get_ai_completions_client()
        finally:
            clear_models_config_cache()
        client.client = Mock()
        client.client.messages.create.return_value = Mock(
            content=[Mock(type="text", text="hi")],
            stop_reason="end_turn",
            usage=Mock(input_tokens=5, output_tokens=1, cache_read_input_tokens=None),
        )
        client.send_conversation("sys", [{"role": "user", "content": "hi"}])
        assert client.last_request_cost.service == "billing-api"

    def test_tenant_and_purpose_reach_the_report_and_purpose_is_stripped(self) -> None:
        client = _anthropic("claude-opus-4-8")
        token = set_observability_context(tags={"tenant": "acme"})
        try:
            client.send_conversation(
                "sys",
                [{"role": "user", "content": "hi"}],
                provider_options={"purpose": "summarize"},
            )
        finally:
            reset_observability_context(token)
        report = client.last_request_cost
        assert report.tenant == "acme" and report.purpose == "summarize"
        fields = report.to_event_fields()
        assert fields["tenant"] == "acme" and fields["purpose"] == "summarize"
        assert "purpose" not in client.client.messages.create.call_args.kwargs

    def test_purpose_through_a_fallback_chain_reaches_the_report(self) -> None:
        from ai_api_unified import AIFallbackCandidate, AiFallbackCompletions

        primary = _anthropic("claude-opus-4-8")
        chain = AiFallbackCompletions(
            primary=primary,
            primary_candidate=AIFallbackCandidate(
                engine="claude", model="claude-opus-4-8"
            ),
            fallback_candidates=[AIFallbackCandidate(engine="claude", model="x")],
            client_builder=Mock(),
        )
        chain.send_conversation(
            "sys",
            [{"role": "user", "content": "hi"}],
            provider_options={"purpose": "triage"},
        )
        assert chain.last_request_cost.purpose == "triage"
        assert chain.last_request_cost.calls[0].served

    def test_no_attribution_is_none(self) -> None:
        client = _anthropic("claude-opus-4-8")
        client.send_conversation("sys", [{"role": "user", "content": "hi"}])
        report = client.last_request_cost
        assert (
            report.service is None and report.tenant is None and report.purpose is None
        )
