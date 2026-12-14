# ruff: noqa: E402

# test_model_catalog_dec_2026.py
"""
Tests for the 2026-12-14 provider model sweep.

Covers GPT-6.2 and 6.3, Gemini 4 Neon, Gemini Nano Banana 3, GLM 5.3 and 5.4
on Bedrock, the retirement dates announced since November, and the thinking
levels the new models take. Gemini Omni Flash has its own file.
"""

import os
from datetime import date
from decimal import Decimal
from enum import Enum
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from ai_api_unified import request_cost_scope
from ai_api_unified.ai_provider_exceptions import AiProviderConfigurationError
from ai_api_unified.pricing.model_pricing import ModelLifecycleStatus
from ai_api_unified.pricing.pricing_registry import (
    DICT_MODEL_INFO,
    enforce_model_lifecycle,
    get_model_info,
    get_model_pricing,
)
from ai_api_unified.thinking import (
    AIThinkingLevel,
    gemini_sdk_sends_xhigh,
    gemini_thinking_capabilities,
    gemini_thinking_config,
    openai_thinking_capabilities,
)

pytest.importorskip("openai")
pytest.importorskip("boto3")
pytest.importorskip("google.genai")

from ai_api_unified.completions.ai_bedrock_completions import AiBedrockCompletions
from ai_api_unified.completions.ai_google_gemini_completions import (
    GoogleGeminiCompletions,
)
from ai_api_unified.completions.ai_openai_completions import (
    AICompletionsCapabilitiesOpenAI,
    AiOpenAICompletions,
)
from ai_api_unified.images.ai_google_gemini_images import AIGoogleGeminiImages

LIST_NEW_OPENAI: list[str] = ["gpt-6.3-astra", "gpt-6.2-astra", "gpt-6.2-sol"]


class TestPrices:
    @pytest.mark.parametrize(
        ("str_provider", "str_model", "str_input", "str_output", "str_cached"),
        [
            ("openai", "gpt-6.3-astra", "8.00", "40.00", "0.40"),
            ("openai", "gpt-6.2-astra", "8.00", "40.00", "0.40"),
            ("openai", "gpt-6.2-sol", "2.00", "10.00", "0.10"),
            ("google", "gemini-4-neon", "3.00", "15.00", "0.15"),
            ("anthropic", "claude-opus-4-5", "5.00", "25.00", "0.50"),
            ("bedrock", "us.zai.glm-5.4", "1.54", "4.84", "0.286"),
            ("bedrock", "global.zai.glm-5.3", "1.68", "5.28", "0.312"),
        ],
    )
    def test_rates(
        self,
        str_provider: str,
        str_model: str,
        str_input: str,
        str_output: str,
        str_cached: str,
    ) -> None:
        pricing = get_model_pricing(str_provider, str_model)
        assert pricing is not None and pricing.token_rates is not None
        rates = pricing.token_rates
        assert (
            rates.input_per_1m,
            rates.output_per_1m,
            rates.cached_input_per_1m,
        ) == (Decimal(str_input), Decimal(str_output), Decimal(str_cached))

    def test_cache_writes_are_billed_from_gpt_5_6_on(self) -> None:
        for str_model in [*LIST_NEW_OPENAI, "gpt-6-luna", "gpt-5.6-sol"]:
            pricing = get_model_pricing("openai", str_model)
            assert pricing is not None and pricing.token_rates is not None
            rates = pricing.token_rates
            assert rates.cache_write_30m_per_1m == rates.input_per_1m * Decimal("1.25")
            assert rates.cache_write_12h_per_1m == rates.input_per_1m * Decimal("2.5")
        for str_model in ("gpt-5.5", "gpt-5.4"):
            pricing = get_model_pricing("openai", str_model)
            assert pricing is not None and pricing.token_rates is not None
            assert pricing.token_rates.cache_write_30m_per_1m == 0

    @pytest.mark.parametrize(
        ("str_old", "str_answering"),
        [
            ("gemini-2.5-pro", "gemini-3.8-flash"),
            ("gemini-2.5-flash", "gemini-3.5-flash-lite"),
            ("gemini-3.5-flash", "gemini-3.6-flash"),
        ],
    )
    def test_a_redirected_gemini_model_bills_as_the_one_that_answers(
        self, str_old: str, str_answering: str
    ) -> None:
        old = get_model_pricing("google", str_old)
        answering = get_model_pricing("google", str_answering)
        assert old is not None and answering is not None
        assert old.token_rates == answering.token_rates


class TestLongPromptPrices:
    """Some models bill the whole request at more once its prompt is long."""

    @staticmethod
    def _cost(str_provider: str, str_model: str, **counts: int) -> Decimal:
        pricing = get_model_pricing(str_provider, str_model)
        assert pricing is not None
        return pricing.compute_token_cost(**{"input_tokens": 0, **counts})

    def test_every_context_tier_has_its_limit(self) -> None:
        for info in DICT_MODEL_INFO.values():
            for tier in (info.pricing.tiers if info.pricing else None) or []:
                assert tier.label.startswith("context>") is (
                    tier.above_input_tokens is not None
                ), info.model

    def test_haiku_5_5(self) -> None:
        for str_provider, str_model, str_cost in (
            ("anthropic", "claude-haiku-5-5", "0.125"),
            ("bedrock", "us.anthropic.claude-haiku-5-5", "0.1375"),
        ):
            assert self._cost(
                str_provider, str_model, input_tokens=200_000, output_tokens=10_000
            ) == Decimal(str_cost)

    def test_the_limit_itself_is_still_the_base_rate(self) -> None:
        at_limit = self._cost("openai", "gpt-6.2-sol", input_tokens=272_000)
        over = self._cost("openai", "gpt-6.2-sol", input_tokens=272_001)
        assert at_limit == Decimal("0.544")
        assert over == 2 * Decimal(272_001) * Decimal("2.00") / 1_000_000

    def test_cached_and_written_tokens_count_toward_the_limit(self) -> None:
        # 60K read at $0.05 and 60K written at $0.625, each 5x its base rate.
        assert self._cost(
            "anthropic",
            "claude-haiku-5-5",
            cached_input_tokens=60_000,
            cache_write_5m_tokens=60_000,
        ) == Decimal("0.0405")

    def test_a_continuation_is_priced_on_its_own(self) -> None:
        # The first prompt is at the limit; only the sum is past it.
        def _answer(str_finish: str, int_prompt: int) -> SimpleNamespace:
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason=str_finish,
                        message=SimpleNamespace(content="x", refusal=None),
                    )
                ],
                usage=SimpleNamespace(
                    prompt_tokens=int_prompt,
                    completion_tokens=1_000,
                    total_tokens=int_prompt + 1_000,
                ),
            )

        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            client = AiOpenAICompletions(model="gpt-6.2-sol")
        client.client = Mock()
        client.client.with_options.return_value = client.client
        client.client.chat.completions.create.side_effect = [
            _answer("length", 272_000),
            _answer("stop", 10),
        ]
        with request_cost_scope("unit") as scope:
            assert client.send_prompt("hi") == "xx"
        assert scope.report is not None
        # 272,010 in at $2.00 and 2,000 out at $10.00.
        assert scope.report.total_usd == Decimal("0.56402")
        assert scope.report.calls[0].input_tokens == 272_010


class TestLifecycle:
    @pytest.mark.parametrize(
        ("str_provider", "str_model", "sunset", "str_replacement"),
        [
            ("openai", "gpt-5.1", date(2027, 4, 1), "gpt-6.2-sol"),
            ("openai", "gpt-5.3-codex", date(2027, 4, 1), "gpt-6.2-sol"),
            ("google", "gemini-4-argon", date(2026, 12, 15), "gemini-4-carbon"),
            (
                "google",
                "gemini-2.5-flash-image",
                date(2027, 3, 15),
                "gemini-3.1-flash-lite-image",
            ),
            ("bedrock", "us.deepseek.r1-v1:0", date(2027, 3, 30), "deepseek.v3.2"),
            ("anthropic", "claude-opus-4-5", date(2027, 1, 22), "claude-opus-5-5"),
            (
                "anthropic",
                "claude-opus-4-5-20251101",
                date(2027, 1, 22),
                "claude-opus-5-5",
            ),
        ],
    )
    def test_deprecated_with_its_last_day(
        self, str_provider: str, str_model: str, sunset: date, str_replacement: str
    ) -> None:
        info = get_model_info(str_provider, str_model)
        assert info is not None
        assert info.status is ModelLifecycleStatus.DEPRECATED
        assert info.sunset_date == sunset
        assert info.recommended_replacement == str_replacement

    @pytest.mark.parametrize("str_model", ["gpt-5", "gpt-5.1-codex-max"])
    def test_retired_gpt_5_names_gpt_6_2(self, str_model: str) -> None:
        with pytest.raises(AiProviderConfigurationError, match="gpt-6.2-sol"):
            enforce_model_lifecycle("openai", str_model)

    def test_no_replacement_is_itself_going_away(self) -> None:
        # Loop over every entry that names a successor the registry knows.
        for (str_provider, str_model), info in DICT_MODEL_INFO.items():
            str_next: str | None = info.recommended_replacement
            successor = get_model_info(str_provider, str_next) if str_next else None
            if successor is not None:
                assert (
                    successor.status is ModelLifecycleStatus.ACTIVE
                ), f"{str_provider} {str_model} -> {str_next}"


class TestEngines:
    @pytest.mark.parametrize("str_model", LIST_NEW_OPENAI)
    def test_openai_capabilities(self, str_model: str) -> None:
        capabilities = AICompletionsCapabilitiesOpenAI.for_model(str_model)
        assert capabilities.reasoning is True
        assert capabilities.context_window_length == 1_050_000
        assert capabilities.knowledge_cutoff_date == (
            date(2026, 6, 1) if str_model == "gpt-6.2-sol" else date(2026, 5, 18)
        )
        assert str_model in AiOpenAICompletions.list_model_names.fget(None)  # type: ignore[attr-defined]

    def test_glm_on_bedrock(self) -> None:
        with patch("ai_api_unified.ai_bedrock_base.boto3"):
            client = AiBedrockCompletions(model="us.zai.glm-5.4")
        assert "us.zai.glm-5.4" in client.list_model_names
        assert client.max_context_tokens == 1_000_000

    def test_google_models_are_listed(self) -> None:
        with patch.object(
            GoogleGeminiCompletions, "_initialize_client", lambda self: None
        ):
            client = GoogleGeminiCompletions(model="gemini-4-neon")
        assert "gemini-4-neon" in client.list_model_names
        assert "gemini-nano-banana-3" in AIGoogleGeminiImages.SUPPORTED_IMAGE_MODELS


class TestThinking:
    @pytest.fixture(autouse=True)
    def _fresh_sdk_check(self):
        gemini_sdk_sends_xhigh.cache_clear()
        yield
        gemini_sdk_sends_xhigh.cache_clear()

    @pytest.mark.parametrize("str_model", ["gemini-4-neon", "gemini-4-hydrogen"])
    def test_max_is_xhigh_when_the_sdk_knows_it(self, str_model: str) -> None:
        class _Levels(Enum):
            HIGH = "HIGH"
            XHIGH = "XHIGH"

        with patch("google.genai.types.ThinkingLevel", _Levels):
            capabilities = gemini_thinking_capabilities(str_model)
            assert capabilities is not None
            assert capabilities.levels[0] is AIThinkingLevel.LOW
            assert capabilities.levels[-1] is AIThinkingLevel.MAX
            assert gemini_thinking_config(str_model, AIThinkingLevel.MAX) == {
                "thinking_level": "XHIGH"
            }

    def test_max_is_not_offered_on_an_earlier_sdk(self) -> None:
        class _Levels(Enum):
            HIGH = "HIGH"

        with patch("google.genai.types.ThinkingLevel", _Levels):
            capabilities = gemini_thinking_capabilities("gemini-4-neon")
        assert capabilities is not None
        assert capabilities.levels[-1] is AIThinkingLevel.HIGH

    @pytest.mark.parametrize("str_model", LIST_NEW_OPENAI)
    def test_gpt_6_2_and_later_cannot_turn_reasoning_off(self, str_model: str) -> None:
        capabilities = openai_thinking_capabilities(str_model)
        assert capabilities is not None
        assert AIThinkingLevel.OFF not in capabilities.levels
