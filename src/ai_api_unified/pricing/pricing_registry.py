# pricing_registry.py

"""
Central model pricing and lifecycle registry.

Data only, plus a lifecycle chokepoint. Rates were compiled 2026-07-07 from
official provider pricing pages (see docs/pricing_research.md for the full
table, sources, and confidence). Kept separate from the provider classes so
prices update on the provider's schedule without touching provider code.

Lifecycle policy (see enforce_model_lifecycle):
    - RETIRED: raise AiProviderConfigurationError (the provider would reject it
      anyway; a clear early error beats an opaque downstream failure).
    - DEPRECATED: warn once per process (logging.warning + DeprecationWarning)
      with the sunset date and replacement, unless AI_STRICT_DEPRECATIONS is
      truthy, in which case escalate to the same error as RETIRED.
"""

from __future__ import annotations

import logging
import warnings
from datetime import date, datetime, timezone
from decimal import Decimal

from ..ai_provider_exceptions import AiProviderConfigurationError
from ..util.env_settings import EnvSettings
from .model_pricing import (
    AIModelInfo,
    AIModelPricing,
    AIPricingTier,
    AITokenRates,
    AIUpcomingRates,
    ModelLifecycleStatus,
    PricingUnit,
)

_LOGGER: logging.Logger = logging.getLogger(__name__)

# Provenance shared by this compilation.
_EFFECTIVE: date = date(2026, 7, 7)
# Later compilation date for models added after the initial 2026-07-07 sweep.
_EFFECTIVE_AUG: date = date(2026, 8, 3)
# Compilation date for models added in the 2026-09-25 sweep.
_EFFECTIVE_SEP: date = date(2026, 9, 25)
# Rates from the 2026-11-15 provider sweep.
_EFFECTIVE_NOV: date = date(2026, 11, 15)
# Amazon Ergo launch date on Bedrock (its model card).
_EFFECTIVE_ERGO: date = date(2026, 12, 1)
# Nova Sonic rates read from the AWS Price List API on 2026-12-09.
_EFFECTIVE_NOVA_SONIC: date = date(2026, 12, 9)
# Gemini Decisions API launch (Google's announcement, 2026-11-11).
_EFFECTIVE_GEMINI_DECISIONS: date = date(2026, 11, 11)
# OpenAI Realtime speech-to-speech rates, read from each model's page.
_EFFECTIVE_OPENAI_REALTIME: date = date(2026, 12, 9)
# Rates from the 2026-12-14 provider sweep.
_EFFECTIVE_DEC: date = date(2026, 12, 14)
# Claude Opus 5.6 and Sonnet 5.6 rates, read from both price lists.
_EFFECTIVE_CLAUDE_5_6: date = date(2026, 12, 22)
# Speech rates, read from each provider's price list.
_EFFECTIVE_SPEECH: date = date(2026, 12, 28)
_SRC_GEMINI_API: str = "https://aistudio.google.com/docs/pricing"
_SRC_GOOGLE_CLOUD_TTS: str = "https://cloud.google.com/text-to-speech/pricing"
_SRC_GOOGLE_CLOUD_STT: str = "https://cloud.google.com/speech-to-text/pricing"
_SRC_ELEVENLABS: str = "https://elevenlabs.io/pricing/api"
_SRC_AZURE_PRICES: str = (
    "Azure Retail Prices API (product Azure Speech), "
    "https://prices.azure.com/api/retail/prices"
)
_SRC_OPENAI_MODELS: str = "https://developers.openai.com/api/docs/models/"
# gpt-transcribe, the input-transcription model the OpenAI Realtime engine
# turns on: billed per minute of transcribed user audio.
_OPENAI_TRANSCRIBE_PER_MINUTE: str = "0.0045"
_SRC_OPENAI: str = "https://developers.openai.com/api/docs/pricing"
_SRC_GOOGLE: str = "https://ai.google.dev/gemini-api/docs/pricing"
_SRC_GOOGLE_DEP: str = "https://ai.google.dev/gemini-api/docs/deprecations"
_SRC_BEDROCK: str = "https://aws.amazon.com/bedrock/pricing/"
_SRC_BEDROCK_PRICING_API: str = (
    "AWS Price List API (service AmazonBedrock), https://aws.amazon.com/bedrock/pricing/"
)
_SRC_BEDROCK_PRICING_API_MODELS: str = (
    "AWS Price List API (service AmazonBedrockFoundationModels), "
    "https://aws.amazon.com/bedrock/pricing/"
)
_SRC_BEDROCK_ERGO: str = (
    "https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-ergo-1-0.html"
)
_SRC_ANTHROPIC: str = "https://platform.claude.com/docs/en/about-claude/models/overview"
_SRC_VOYAGE: str = "https://docs.voyageai.com/docs/pricing"
_SRC_TYPESAFE: str = "https://docs.typesafe.ai/models"
_SRC_OPENAI_DEP: str = "https://developers.openai.com/api/docs/deprecations"
_SRC_OPENAI_DECISIONS: str = "https://developers.openai.com/api/docs/guides/decisions"
_SRC_GEMINI_DECISIONS: str = "https://aistudio.google.com/docs/models/gemini-decision-1"
_SRC_ANTHROPIC_PRICING: str = "https://platform.claude.com/docs/en/about-claude/pricing"

# Cache-write rate for providers that charge nothing to populate a cache.
# Distinct from None, which means "charged but not yet rated" and falls
# back to the base input rate. Zero must be explicit so a free-write model
# is never billed at that fallback.
_FREE_WRITES: str = "0"

# Provider labels used as the first half of registry keys.
PROVIDER_OPENAI: str = "openai"
PROVIDER_GOOGLE: str = "google"
PROVIDER_BEDROCK: str = "bedrock"
PROVIDER_ANTHROPIC: str = "anthropic"
PROVIDER_VOYAGE: str = "voyage"
PROVIDER_TYPESAFE: str = "typesafe"
PROVIDER_ELEVENLABS: str = "elevenlabs"
PROVIDER_AZURE: str = "azure"


def _tok(
    input_r: str,
    output_r: str | None,
    cached_r: str | None,
    source: str,
    confidence: str = "high",
    tiers: list[AIPricingTier] | None = None,
    notes: str | None = None,
    effective: date = _EFFECTIVE,
    write_5m_r: str | None = None,
    write_1h_r: str | None = None,
    reasoning_r: str | None = None,
    audio_r: str | None = None,
    cached_audio_r: str | None = None,
) -> AIModelPricing:
    """Build a token-unit AIModelPricing from string decimals (per 1M tokens)."""
    return AIModelPricing(
        unit=PricingUnit.TOKEN,
        effective_date=effective,
        source=source,
        confidence=confidence,  # type: ignore[arg-type]
        token_rates=AITokenRates(
            input_per_1m=Decimal(input_r),
            output_per_1m=Decimal(output_r) if output_r is not None else None,
            cached_input_per_1m=Decimal(cached_r) if cached_r is not None else None,
            cache_write_5m_per_1m=(
                Decimal(write_5m_r) if write_5m_r is not None else None
            ),
            cache_write_1h_per_1m=(
                Decimal(write_1h_r) if write_1h_r is not None else None
            ),
            reasoning_per_1m=Decimal(reasoning_r) if reasoning_r is not None else None,
            audio_input_per_1m=Decimal(audio_r) if audio_r is not None else None,
            cached_audio_input_per_1m=(
                Decimal(cached_audio_r) if cached_audio_r is not None else None
            ),
        ),
        tiers=tiers,
        notes=notes,
    )


def _speech_tokens(input_r: str, output_r: str, source: str) -> AIModelPricing:
    """Speech billed by the token. These models have no prompt cache."""
    # Normal return with the pricing.
    return _tok(
        input_r,
        output_r,
        None,
        source,
        effective=_EFFECTIVE_SPEECH,
        write_5m_r=_FREE_WRITES,
        write_1h_r=_FREE_WRITES,
    )


def _gemini_speech(output_r: str, output_2027_r: str) -> AIModelPricing:
    """
    One Gemini 3.8 speech model: text in and audio out, with the rates Google
    has announced for 2027-01-01, which are double.
    """
    # Normal return with today's rates and the announced ones.
    return _speech_tokens("0.50", output_r, _SRC_GEMINI_API).model_copy(
        update={
            "upcoming": AIUpcomingRates(
                effective_date=date(2027, 1, 1),
                token_rates=_speech_tokens(
                    "1.00", output_2027_r, _SRC_GEMINI_API
                ).token_rates,
            )
        }
    )


def _per_characters(
    usd_per_1m: str, source: str, notes: str | None = None
) -> AIModelPricing:
    """Speech billed by the characters of its text."""
    # Normal return with the pricing.
    return AIModelPricing(
        unit=PricingUnit.CHARACTER,
        effective_date=_EFFECTIVE_SPEECH,
        source=source,
        per_1m_characters_usd=Decimal(usd_per_1m),
        notes=notes,
    )


def _per_minute(
    usd_per_minute: Decimal, source: str, notes: str | None = None
) -> AIModelPricing:
    """Transcription billed by the length of its audio."""
    # Normal return with the pricing.
    return AIModelPricing(
        unit=PricingUnit.MINUTE,
        effective_date=_EFFECTIVE_SPEECH,
        source=source,
        per_minute_usd=usd_per_minute,
        notes=notes,
    )


def _info(
    provider: str,
    model: str,
    pricing: AIModelPricing | None = None,
    *,
    status: ModelLifecycleStatus = ModelLifecycleStatus.ACTIVE,
    sunset: date | None = None,
    replacement: str | None = None,
) -> tuple[tuple[str, str], AIModelInfo]:
    """Build a ((provider, model), AIModelInfo) registry pair."""
    return (provider, model), AIModelInfo(
        provider=provider,
        model=model,
        status=status,
        sunset_date=sunset,
        recommended_replacement=replacement,
        pricing=pricing,
    )


def _openai_text(
    model: str,
    input_r: str,
    output_r: str,
    cached_r: str,
    *,
    writes_billed: bool = True,
) -> tuple[tuple[str, str], AIModelInfo]:
    """
    One OpenAI text model with a long-context tier: above 272K input tokens
    the whole request bills at 2x input, cached, and cache writes, and 1.5x
    output. From GPT-5.6 on a cache write costs 1.25x input for a 30-minute
    entry and 2.5x for a 12-hour one; earlier models write for free.
    """

    def _rates(factor_input: str, factor_output: str) -> AITokenRates:
        decimal_input: Decimal = Decimal(input_r) * Decimal(factor_input)
        # Normal return with one tier's rates.
        return AITokenRates(
            input_per_1m=decimal_input,
            output_per_1m=Decimal(output_r) * Decimal(factor_output),
            cached_input_per_1m=Decimal(cached_r) * Decimal(factor_input),
            cache_write_5m_per_1m=Decimal(_FREE_WRITES),
            cache_write_1h_per_1m=Decimal(_FREE_WRITES),
            cache_write_30m_per_1m=(
                decimal_input * Decimal("1.25") if writes_billed else Decimal("0")
            ),
            cache_write_12h_per_1m=(
                decimal_input * Decimal("2.5") if writes_billed else Decimal("0")
            ),
        )

    # Normal return with the registry pair.
    return _info(
        PROVIDER_OPENAI,
        model,
        AIModelPricing(
            unit=PricingUnit.TOKEN,
            effective_date=_EFFECTIVE_DEC,
            source=_SRC_OPENAI,
            token_rates=_rates("1", "1"),
            tiers=[
                AIPricingTier(
                    label="context>272k",
                    above_input_tokens=272_000,
                    token_rates=_rates("2", "1.5"),
                )
            ],
            notes="Base rates apply to <=272K input tokens; above that the "
            "whole request bills at 2x input/cached and 1.5x output.",
        ),
    )


def _openai_realtime(
    model: str,
    audio: tuple[str, str, str],
    text: tuple[str, str, str],
    image: tuple[str, str],
    *,
    status: ModelLifecycleStatus = ModelLifecycleStatus.ACTIVE,
    sunset: date | None = None,
    replacement: str | None = None,
) -> tuple[tuple[str, str], AIModelInfo]:
    """
    One OpenAI Realtime model: audio tokens at the main rates (input,
    cached input, output), text and image tokens at their tiers, and
    gpt-transcribe input transcription at the per-minute tier.
    """
    # Normal return with the registry pair.
    return _info(
        PROVIDER_OPENAI,
        model,
        _tok(
            audio[0],
            audio[2],
            audio[1],
            _SRC_OPENAI_MODELS + model,
            effective=_EFFECTIVE_OPENAI_REALTIME,
            # OpenAI caches prompts automatically; writes are free.
            write_5m_r=_FREE_WRITES,
            write_1h_r=_FREE_WRITES,
            tiers=[
                AIPricingTier(
                    label="text",
                    token_rates=AITokenRates(
                        input_per_1m=Decimal(text[0]),
                        cached_input_per_1m=Decimal(text[1]),
                        output_per_1m=Decimal(text[2]),
                        cache_write_5m_per_1m=Decimal(_FREE_WRITES),
                        cache_write_1h_per_1m=Decimal(_FREE_WRITES),
                    ),
                ),
                AIPricingTier(
                    label="image",
                    token_rates=AITokenRates(
                        input_per_1m=Decimal(image[0]),
                        cached_input_per_1m=Decimal(image[1]),
                        cache_write_5m_per_1m=Decimal(_FREE_WRITES),
                        cache_write_1h_per_1m=Decimal(_FREE_WRITES),
                    ),
                ),
                AIPricingTier(
                    label="transcription",
                    per_unit_usd=Decimal(_OPENAI_TRANSCRIBE_PER_MINUTE),
                ),
            ],
            notes="Audio tokens at the main rates; text and image tokens at "
            "their tiers; `transcription` is gpt-transcribe per minute of "
            "transcribed user audio.",
        ),
        status=status,
        sunset=sunset,
        replacement=replacement,
    )


# Registry keyed by (provider, model). Speech has per-unit pricing; images and
# video billed by the second are here for their lifecycle only. Read prices with
# get_model_pricing(), which applies a scheduled price change on its day.
DICT_MODEL_INFO: dict[tuple[str, str], AIModelInfo] = dict(
    [
        # ── OpenAI completions ──────────────────────────────────────────────
        _openai_text("gpt-6.3-astra", "8.00", "40.00", "0.40"),
        _openai_text("gpt-6.2-astra", "8.00", "40.00", "0.40"),
        _openai_text("gpt-6.2-sol", "2.00", "10.00", "0.10"),
        _openai_text("gpt-6.1-sol", "2.00", "10.00", "0.10"),
        _openai_text("gpt-6.1-terra", "1.00", "5.00", "0.05"),
        _openai_text("gpt-6-astra", "10.00", "50.00", "1.00"),
        _openai_text("gpt-6-sol", "2.00", "10.00", "0.20"),
        _openai_text("gpt-6-luna", "0.10", "0.50", "0.01"),
        _openai_text("gpt-5.6-sol", "5.00", "30.00", "0.50"),
        _openai_text("gpt-5.6-terra", "2.00", "12.00", "0.20"),
        _openai_text("gpt-5.6-luna", "0.20", "1.20", "0.02"),
        _openai_text("gpt-5.5", "5.00", "30.00", "0.50", writes_billed=False),
        _openai_text("gpt-5.4", "2.50", "15.00", "0.25", writes_billed=False),
        *[
            _info(
                PROVIDER_OPENAI,
                str_openai_model,
                status=ModelLifecycleStatus.DEPRECATED,
                sunset=date(2027, 4, 1),
                replacement="gpt-6.2-sol",
            )
            for str_openai_model in ("gpt-5.1", "gpt-5.3-codex")
        ],
        # The Decisions API (classification) bills input only, at its own
        # rate; keyed apart from the model's chat rates.
        _info(
            PROVIDER_OPENAI,
            "decisions/gpt-6-luna",
            _tok(
                "0.10",
                "0",
                "0",
                _SRC_OPENAI_DECISIONS,
                effective=_EFFECTIVE_SEP,
                write_5m_r=_FREE_WRITES,
                write_1h_r=_FREE_WRITES,
                notes="Decisions API: no cache-read, cache-write, or output charges.",
            ),
        ),
        _info(
            PROVIDER_OPENAI,
            "gpt-5.4-mini",
            _tok(
                "0.75",
                "4.50",
                "0.075",
                _SRC_OPENAI,
                write_5m_r=_FREE_WRITES,
                write_1h_r=_FREE_WRITES,
            ),
        ),
        _info(
            PROVIDER_OPENAI,
            "gpt-5.4-nano",
            _tok(
                "0.20",
                "1.25",
                "0.02",
                _SRC_OPENAI,
                write_5m_r=_FREE_WRITES,
                write_1h_r=_FREE_WRITES,
            ),
            status=ModelLifecycleStatus.DEPRECATED,
            sunset=date(2027, 4, 1),
            replacement="gpt-6-luna",
        ),
        _info(
            PROVIDER_OPENAI,
            "gpt-5.2",
            _tok(
                "1.75",
                "14.00",
                "0.175",
                _SRC_OPENAI,
                write_5m_r=_FREE_WRITES,
                write_1h_r=_FREE_WRITES,
            ),
        ),
        _info(
            PROVIDER_OPENAI,
            "gpt-5.1-codex-max",
            _tok(
                "1.25",
                "10.00",
                "0.125",
                _SRC_OPENAI,
                write_5m_r=_FREE_WRITES,
                write_1h_r=_FREE_WRITES,
            ),
            status=ModelLifecycleStatus.RETIRED,
            sunset=date(2026, 7, 23),
            replacement="gpt-6.2-sol",
        ),
        _info(
            PROVIDER_OPENAI,
            "gpt-5",
            _tok(
                "1.25",
                "10.00",
                "0.125",
                _SRC_OPENAI,
                write_5m_r=_FREE_WRITES,
                write_1h_r=_FREE_WRITES,
            ),
            status=ModelLifecycleStatus.RETIRED,
            sunset=date(2026, 12, 11),
            replacement="gpt-6.2-sol",
        ),
        _info(
            PROVIDER_OPENAI,
            "gpt-5-mini",
            _tok(
                "0.25",
                "2.00",
                "0.025",
                _SRC_OPENAI,
                write_5m_r=_FREE_WRITES,
                write_1h_r=_FREE_WRITES,
            ),
            status=ModelLifecycleStatus.RETIRED,
            sunset=date(2026, 12, 11),
            replacement="gpt-6.1-terra",
        ),
        _info(
            PROVIDER_OPENAI,
            "gpt-5-nano",
            _tok(
                "0.05",
                "0.40",
                "0.005",
                _SRC_OPENAI,
                write_5m_r=_FREE_WRITES,
                write_1h_r=_FREE_WRITES,
            ),
            status=ModelLifecycleStatus.RETIRED,
            sunset=date(2026, 12, 11),
            replacement="gpt-6-luna",
        ),
        _info(
            PROVIDER_OPENAI,
            "gpt-4.1",
            _tok(
                "2.00",
                "8.00",
                "0.50",
                _SRC_OPENAI,
                write_5m_r=_FREE_WRITES,
                write_1h_r=_FREE_WRITES,
            ),
            status=ModelLifecycleStatus.DEPRECATED,
            sunset=date(2027, 1, 14),
            replacement="gpt-6-luna",
        ),
        _info(
            PROVIDER_OPENAI,
            "gpt-4.1-mini",
            _tok(
                "0.40",
                "1.60",
                "0.10",
                _SRC_OPENAI,
                write_5m_r=_FREE_WRITES,
                write_1h_r=_FREE_WRITES,
            ),
            status=ModelLifecycleStatus.DEPRECATED,
            sunset=date(2027, 1, 14),
            replacement="gpt-6-luna",
        ),
        _info(
            PROVIDER_OPENAI,
            "gpt-4.1-nano",
            _tok(
                "0.10",
                "0.40",
                "0.025",
                _SRC_OPENAI,
                write_5m_r=_FREE_WRITES,
                write_1h_r=_FREE_WRITES,
            ),
            status=ModelLifecycleStatus.RETIRED,
            sunset=date(2026, 10, 23),
            replacement="gpt-5.6-luna",
        ),
        _info(
            PROVIDER_OPENAI,
            "o4-mini",
            _tok(
                "1.10",
                "4.40",
                "0.275",
                _SRC_OPENAI,
                write_5m_r=_FREE_WRITES,
                write_1h_r=_FREE_WRITES,
            ),
            status=ModelLifecycleStatus.RETIRED,
            sunset=date(2026, 10, 23),
            replacement="gpt-5.6-terra",
        ),
        _info(
            PROVIDER_OPENAI,
            "gpt-4o",
            _tok(
                "2.50",
                "10.00",
                "1.25",
                _SRC_OPENAI,
                write_5m_r=_FREE_WRITES,
                write_1h_r=_FREE_WRITES,
            ),
            status=ModelLifecycleStatus.DEPRECATED,
            sunset=date(2027, 1, 14),
            replacement="gpt-6-luna",
        ),
        _info(
            PROVIDER_OPENAI,
            "gpt-4o-mini",
            _tok(
                "0.15",
                "0.60",
                "0.075",
                _SRC_OPENAI,
                write_5m_r=_FREE_WRITES,
                write_1h_r=_FREE_WRITES,
            ),
            status=ModelLifecycleStatus.DEPRECATED,
            sunset=date(2027, 1, 14),
            replacement="gpt-6-luna",
        ),
        # ── OpenAI images (lifecycle only) ──────────────────────────────────
        _info(
            PROVIDER_OPENAI,
            "gpt-image-1",
            status=ModelLifecycleStatus.RETIRED,
            sunset=date(2026, 10, 23),
            replacement="gpt-image-2.6-sunburst",
        ),
        _info(
            PROVIDER_OPENAI,
            "gpt-image-1-mini",
            status=ModelLifecycleStatus.RETIRED,
            sunset=date(2026, 12, 1),
            replacement="gpt-image-2.6-sunburst",
        ),
        _info(
            PROVIDER_OPENAI,
            "gpt-image-1.5",
            status=ModelLifecycleStatus.RETIRED,
            sunset=date(2026, 12, 1),
            replacement="gpt-image-2.6-sunburst",
        ),
        _info(
            PROVIDER_OPENAI,
            "dall-e-2",
            status=ModelLifecycleStatus.RETIRED,
            replacement="gpt-image-2.6-sunburst",
        ),
        _info(
            PROVIDER_OPENAI,
            "dall-e-3",
            status=ModelLifecycleStatus.RETIRED,
            replacement="gpt-image-2.6-sunburst",
        ),
        _info(
            PROVIDER_OPENAI,
            "gpt-image-2",
            status=ModelLifecycleStatus.DEPRECATED,
            sunset=date(2027, 2, 10),
            replacement="gpt-image-2.6-sunburst",
        ),
        # ── OpenAI video (retired: the Videos API shut down with Sora 2 and
        # has no replacement; /v1/videos returns 404, probed 2026-09-25) ─────
        _info(
            PROVIDER_OPENAI,
            "sora-2",
            status=ModelLifecycleStatus.RETIRED,
            sunset=date(2026, 9, 24),
        ),
        _info(
            PROVIDER_OPENAI,
            "sora-2-pro",
            status=ModelLifecycleStatus.RETIRED,
            sunset=date(2026, 9, 24),
        ),
        # ── OpenAI embeddings (input only) ──────────────────────────────────
        _info(
            PROVIDER_OPENAI,
            "text-embedding-3-small",
            _tok("0.02", None, None, _SRC_OPENAI),
        ),
        _info(
            PROVIDER_OPENAI,
            "text-embedding-3-large",
            _tok("0.13", None, None, _SRC_OPENAI),
        ),
        _info(
            PROVIDER_OPENAI,
            "text-embedding-ada-002",
            _tok("0.10", None, None, _SRC_OPENAI),
        ),
        # ── TypeSafe Jev classification (input only) ───────────────────────
        _info(
            PROVIDER_TYPESAFE,
            "jev-latest",
            _tok(
                "0.042",
                "0",
                None,
                _SRC_TYPESAFE,
                effective=_EFFECTIVE_NOV,
                notes="Alias of the newest Jev version; input tokens only, output free.",
            ),
        ),
        _info(
            PROVIDER_TYPESAFE,
            "jev-1.14.0",
            _tok(
                "0.042",
                "0",
                None,
                _SRC_TYPESAFE,
                effective=_EFFECTIVE_NOV,
                notes="Input tokens only; output tokens are free.",
            ),
        ),
        _info(
            PROVIDER_TYPESAFE,
            "jev-1.13.0",
            _tok(
                "0.042",
                "0",
                None,
                _SRC_TYPESAFE,
                effective=_EFFECTIVE_NOV,
                notes="Input tokens only; output tokens are free.",
            ),
        ),
        # ── Voyage AI embeddings (input only) ───────────────────────────────
        _info(
            PROVIDER_VOYAGE,
            "voyage-4-large",
            _tok(
                "0.12",
                None,
                None,
                _SRC_VOYAGE,
                effective=_EFFECTIVE_SEP,
                notes="First 200M tokens per account are free.",
            ),
        ),
        _info(
            PROVIDER_VOYAGE,
            "voyage-4",
            _tok(
                "0.06",
                None,
                None,
                _SRC_VOYAGE,
                effective=_EFFECTIVE_SEP,
                notes="First 200M tokens per account are free.",
            ),
        ),
        _info(
            PROVIDER_VOYAGE,
            "voyage-4-lite",
            _tok(
                "0.02",
                None,
                None,
                _SRC_VOYAGE,
                effective=_EFFECTIVE_SEP,
                notes="First 200M tokens per account are free.",
            ),
        ),
        _info(
            PROVIDER_VOYAGE,
            "voyage-code-4",
            _tok(
                "0.12",
                None,
                None,
                _SRC_VOYAGE,
                effective=_EFFECTIVE_SEP,
                notes="First 200M tokens per account are free.",
            ),
        ),
        _info(
            PROVIDER_VOYAGE,
            "voyage-3.5",
            _tok("0.06", None, None, _SRC_VOYAGE, effective=_EFFECTIVE_SEP),
        ),
        _info(
            PROVIDER_VOYAGE,
            "voyage-3.5-lite",
            _tok("0.02", None, None, _SRC_VOYAGE, effective=_EFFECTIVE_SEP),
        ),
        _info(
            PROVIDER_VOYAGE,
            "voyage-3-lite",
            _tok("0.02", None, None, _SRC_VOYAGE),
        ),
        _info(
            PROVIDER_VOYAGE,
            "voyage-3",
            _tok("0.06", None, None, _SRC_VOYAGE),
        ),
        _info(
            PROVIDER_VOYAGE,
            "voyage-3-large",
            _tok("0.18", None, None, _SRC_VOYAGE),
        ),
        _info(
            PROVIDER_VOYAGE,
            "voyage-code-3",
            _tok("0.18", None, None, _SRC_VOYAGE),
        ),
        _info(
            PROVIDER_VOYAGE,
            "voyage-finance-2",
            _tok("0.12", None, None, _SRC_VOYAGE),
        ),
        _info(
            PROVIDER_VOYAGE,
            "voyage-law-2",
            _tok("0.12", None, None, _SRC_VOYAGE),
        ),
        # ── Google completions (active) ─────────────────────────────────────
        _info(
            PROVIDER_GOOGLE,
            "gemini-4-carbon",
            _tok(
                "4.00",
                "20.00",
                "0.20",
                _SRC_GOOGLE,
                effective=_EFFECTIVE_NOV,
                write_5m_r=_FREE_WRITES,
                write_1h_r=_FREE_WRITES,
                notes="List rates from 2026-12-01; launch pricing ($2.00 in / "
                "$10.00 out / $0.10 cached) runs through 2026-11-30. Implicit "
                "caching only.",
            ),
        ),
        _info(
            PROVIDER_GOOGLE,
            "gemini-4-argon",
            _tok(
                "4.00",
                "20.00",
                "0.20",
                _SRC_GOOGLE,
                effective=_EFFECTIVE_NOV,
                write_5m_r=_FREE_WRITES,
                write_1h_r=_FREE_WRITES,
                notes="List rates from 2026-12-01; launch pricing ($2.00 in / "
                "$10.00 out / $0.10 cached) runs through 2026-11-30. Implicit "
                "caching only.",
            ),
            status=ModelLifecycleStatus.DEPRECATED,
            sunset=date(2026, 12, 15),
            replacement="gemini-4-carbon",
        ),
        _info(
            PROVIDER_GOOGLE,
            "gemini-4-neon",
            _tok(
                "3.00",
                "15.00",
                "0.15",
                _SRC_GOOGLE,
                effective=_EFFECTIVE_DEC,
                write_5m_r=_FREE_WRITES,
                write_1h_r=_FREE_WRITES,
                notes="Paid tier only. Cache reads bill at 0.05x base input. "
                "Implicit caching only; Google bills cache writes on Gemini 4 "
                "at 1.25x input from 2027-01-12.",
            ),
        ),
        _info(
            PROVIDER_GOOGLE,
            "gemini-4-hydrogen",
            _tok(
                "1.50",
                "7.50",
                "0.075",
                _SRC_GOOGLE,
                effective=_EFFECTIVE_NOV,
                write_5m_r=_FREE_WRITES,
                write_1h_r=_FREE_WRITES,
                notes="Cache reads bill at 0.05x base input. Implicit caching only.",
            ),
        ),
        _info(
            PROVIDER_GOOGLE,
            "gemini-3.8-flash",
            _tok(
                "1.50",
                "7.50",
                "0.15",
                _SRC_GOOGLE,
                effective=_EFFECTIVE_SEP,
                write_5m_r=_FREE_WRITES,
                write_1h_r=_FREE_WRITES,
                notes="List rates; promotional pricing ($0.75 in / $3.75 out / "
                "$0.075 cached) runs through 2026-12-31.",
            ),
        ),
        _info(
            PROVIDER_GOOGLE,
            "gemini-3.7-flash",
            _tok(
                "1.50",
                "7.50",
                "0.15",
                _SRC_GOOGLE,
                effective=_EFFECTIVE_SEP,
                write_5m_r=_FREE_WRITES,
                write_1h_r=_FREE_WRITES,
                notes="List rates; promotional pricing ($0.75 in / $3.75 out / "
                "$0.075 cached) runs through 2026-12-31.",
            ),
            status=ModelLifecycleStatus.DEPRECATED,
            replacement="gemini-3.8-flash",
        ),
        _info(
            PROVIDER_GOOGLE,
            "gemini-3.6-flash",
            _tok(
                "1.50",
                "7.50",
                "0.15",
                _SRC_GOOGLE,
                effective=_EFFECTIVE_AUG,
                write_5m_r=_FREE_WRITES,
                write_1h_r=_FREE_WRITES,
                notes="List rates; promotional pricing ($0.75 in / $3.75 out / "
                "$0.075 cached) runs through 2026-12-31.",
            ),
        ),
        _info(
            PROVIDER_GOOGLE,
            "gemini-3.5-flash",
            _tok(
                "1.50",
                "7.50",
                "0.15",
                _SRC_GOOGLE,
                effective=_EFFECTIVE_DEC,
                write_5m_r=_FREE_WRITES,
                write_1h_r=_FREE_WRITES,
                notes="Google answers with gemini-3.6-flash and bills its rates.",
            ),
            status=ModelLifecycleStatus.DEPRECATED,
            replacement="gemini-3.6-flash",
        ),
        _info(
            PROVIDER_GOOGLE,
            "gemini-3.5-flash-lite",
            _tok(
                "0.30",
                "2.50",
                "0.03",
                _SRC_GOOGLE,
                effective=_EFFECTIVE_AUG,
                write_5m_r=_FREE_WRITES,
                write_1h_r=_FREE_WRITES,
                notes="One input rate for text, image, video, and audio.",
            ),
        ),
        _info(
            PROVIDER_GOOGLE,
            "gemini-3.1-flash-lite",
            _tok(
                "0.25",
                "1.50",
                "0.025",
                _SRC_GOOGLE,
                write_5m_r=_FREE_WRITES,
                write_1h_r=_FREE_WRITES,
                effective=_EFFECTIVE_AUG,
                audio_r="0.50",
                cached_audio_r="0.05",
                notes="Audio input priced higher ($0.50/1M).",
            ),
            status=ModelLifecycleStatus.DEPRECATED,
            sunset=date(2027, 5, 7),
            replacement="gemini-3.5-flash-lite",
        ),
        _info(
            PROVIDER_GOOGLE,
            "gemini-3.1-pro-preview",
            _tok(
                "2.00",
                "12.00",
                "0.20",
                _SRC_GOOGLE,
                write_5m_r=_FREE_WRITES,
                write_1h_r=_FREE_WRITES,
                effective=_EFFECTIVE_AUG,
                tiers=[
                    AIPricingTier(
                        label="context>200k",
                        above_input_tokens=200_000,
                        token_rates=AITokenRates(
                            input_per_1m=Decimal("4.00"),
                            output_per_1m=Decimal("18.00"),
                            cached_input_per_1m=Decimal("0.40"),
                            cache_write_5m_per_1m=Decimal(_FREE_WRITES),
                            cache_write_1h_per_1m=Decimal(_FREE_WRITES),
                        ),
                    )
                ],
                notes="Base rates apply to <=200K input tokens. Preview model; "
                "latest pro tier served by the Gemini API.",
            ),
        ),
        _info(
            PROVIDER_GOOGLE,
            "gemini-2.5-pro",
            _tok(
                "1.50",
                "7.50",
                "0.15",
                _SRC_GOOGLE,
                effective=_EFFECTIVE_DEC,
                write_5m_r=_FREE_WRITES,
                write_1h_r=_FREE_WRITES,
                notes="Google answers with gemini-3.8-flash since 2026-12-01 "
                "and bills its rates; accounts new to the model get a 404.",
            ),
            status=ModelLifecycleStatus.DEPRECATED,
            sunset=date(2026, 12, 1),
            replacement="gemini-3.8-flash",
        ),
        _info(
            PROVIDER_GOOGLE,
            "gemini-2.5-flash",
            _tok(
                "0.30",
                "2.50",
                "0.03",
                _SRC_GOOGLE,
                write_5m_r=_FREE_WRITES,
                write_1h_r=_FREE_WRITES,
                effective=_EFFECTIVE_DEC,
                notes="Google answers with gemini-3.5-flash-lite since "
                "2026-12-01 and bills its rates.",
            ),
            status=ModelLifecycleStatus.DEPRECATED,
            sunset=date(2026, 12, 1),
            replacement="gemini-3.5-flash-lite",
        ),
        _info(
            PROVIDER_GOOGLE,
            "gemini-2.5-flash-lite",
            _tok(
                "0.10",
                "0.40",
                "0.01",
                _SRC_GOOGLE,
                write_5m_r=_FREE_WRITES,
                write_1h_r=_FREE_WRITES,
                audio_r="0.30",
                cached_audio_r="0.03",
                notes="Audio input priced higher ($0.30/1M).",
            ),
        ),
        # ── Google completions (retired: delisted and hard 404, probed
        # 2026-08-26; sunset date below now reads as the withdrawal) ────────
        _info(
            PROVIDER_GOOGLE,
            "gemini-2.0-flash",
            _tok(
                "0.10",
                "0.40",
                None,
                _SRC_GOOGLE,
                confidence="medium",
                write_5m_r=_FREE_WRITES,
                write_1h_r=_FREE_WRITES,
            ),
            status=ModelLifecycleStatus.RETIRED,
            sunset=date(2026, 6, 1),
            replacement="gemini-3.6-flash",
        ),
        _info(
            PROVIDER_GOOGLE,
            "gemini-2.0-flash-001",
            _tok(
                "0.10",
                "0.40",
                None,
                _SRC_GOOGLE,
                confidence="medium",
                write_5m_r=_FREE_WRITES,
                write_1h_r=_FREE_WRITES,
            ),
            status=ModelLifecycleStatus.RETIRED,
            sunset=date(2026, 6, 1),
            replacement="gemini-3.6-flash",
        ),
        _info(
            PROVIDER_GOOGLE,
            "gemini-2.0-flash-lite",
            _tok(
                "0.075",
                "0.30",
                None,
                _SRC_GOOGLE,
                confidence="medium",
                write_5m_r=_FREE_WRITES,
                write_1h_r=_FREE_WRITES,
            ),
            status=ModelLifecycleStatus.RETIRED,
            sunset=date(2026, 6, 1),
            replacement="gemini-3.5-flash-lite",
        ),
        _info(
            PROVIDER_GOOGLE,
            "gemini-2.0-flash-lite-001",
            _tok(
                "0.075",
                "0.30",
                None,
                _SRC_GOOGLE,
                confidence="medium",
                write_5m_r=_FREE_WRITES,
                write_1h_r=_FREE_WRITES,
            ),
            status=ModelLifecycleStatus.RETIRED,
            sunset=date(2026, 6, 1),
            replacement="gemini-3.5-flash-lite",
        ),
        # ── Google completions (retired: hard 404) ──────────────────────────
        _info(
            PROVIDER_GOOGLE,
            "gemini-1.5-pro-002",
            status=ModelLifecycleStatus.RETIRED,
            replacement="gemini-3.8-flash",
        ),
        _info(
            PROVIDER_GOOGLE,
            "gemini-1.5-flash-002",
            status=ModelLifecycleStatus.RETIRED,
            replacement="gemini-3.6-flash",
        ),
        # ── Google embeddings ───────────────────────────────────────────────
        _info(
            PROVIDER_GOOGLE,
            "gemini-embedding-001",
            _tok("0.15", None, None, _SRC_GOOGLE, notes="Batch $0.075/1M."),
            # Active: Google lists it as a current model and gives this as the
            # earliest day it may shut down. The two models' vectors do not
            # mix, so moving means embedding stored text again.
            sunset=date(2028, 5, 14),
            replacement="gemini-embedding-2",
        ),
        _info(
            PROVIDER_GOOGLE,
            "gemini-embedding-2",
            _tok(
                "0.20",
                None,
                None,
                _SRC_GOOGLE,
                notes="Text rate; multimodal input priced separately "
                "(image $0.45/1M, audio $6.50/1M, video $12.00/1M).",
            ),
        ),
        # ── Google classification (the Decisions API) ───────────────────────
        _info(
            PROVIDER_GOOGLE,
            "gemini-decision-1",
            _tok(
                "0.10",
                "0",
                "0",
                _SRC_GEMINI_DECISIONS,
                effective=_EFFECTIVE_GEMINI_DECISIONS,
                write_5m_r=_FREE_WRITES,
                write_1h_r=_FREE_WRITES,
                notes="Decisions API: one input rate for text, image, audio, "
                "video, and PDF; no output charges; no context caching.",
            ),
        ),
        # ── Google images (Imagen 4 retired 2026-08-17 and hard 404, probed
        # 2026-09-25; rates retained for historical cost enrichment) ────────
        _info(
            PROVIDER_GOOGLE,
            "imagen-4.0-generate-001",
            AIModelPricing(
                unit=PricingUnit.IMAGE,
                effective_date=_EFFECTIVE,
                source=_SRC_GOOGLE,
                confidence="high",
                per_image_usd=Decimal("0.04"),
                tiers=[
                    AIPricingTier(label="fast", per_unit_usd=Decimal("0.02")),
                    AIPricingTier(label="standard", per_unit_usd=Decimal("0.04")),
                    AIPricingTier(label="ultra", per_unit_usd=Decimal("0.06")),
                ],
            ),
            status=ModelLifecycleStatus.RETIRED,
            sunset=date(2026, 8, 17),
            replacement="gemini-nano-banana-3",
        ),
        _info(
            PROVIDER_GOOGLE,
            "imagen-4.0-ultra-generate-001",
            status=ModelLifecycleStatus.RETIRED,
            sunset=date(2026, 8, 17),
            replacement="gemini-nano-banana-3",
        ),
        _info(
            PROVIDER_GOOGLE,
            "imagen-4.0-fast-generate-001",
            status=ModelLifecycleStatus.RETIRED,
            sunset=date(2026, 8, 17),
            replacement="gemini-nano-banana-3",
        ),
        _info(
            PROVIDER_GOOGLE,
            "gemini-3-pro-image-preview",
            status=ModelLifecycleStatus.RETIRED,
            sunset=date(2026, 6, 25),
            replacement="gemini-3-pro-image",
        ),
        _info(
            PROVIDER_GOOGLE,
            "gemini-3.1-flash-image-preview",
            status=ModelLifecycleStatus.RETIRED,
            sunset=date(2026, 6, 25),
            replacement="gemini-nano-banana-3",
        ),
        _info(
            PROVIDER_GOOGLE,
            "gemini-2.5-flash-image",
            status=ModelLifecycleStatus.DEPRECATED,
            sunset=date(2027, 3, 15),
            replacement="gemini-3.1-flash-lite-image",
        ),
        _info(
            PROVIDER_GOOGLE,
            "gemini-3.1-flash-image",
            status=ModelLifecycleStatus.DEPRECATED,
            replacement="gemini-nano-banana-3",
        ),
        _info(
            PROVIDER_GOOGLE,
            "gemini-omni-1.2-flash",
            _tok(
                "1.50",
                "12.00",
                None,
                _SRC_GOOGLE,
                effective=_EFFECTIVE_DEC,
                write_5m_r=_FREE_WRITES,
                write_1h_r=_FREE_WRITES,
                reasoning_r="9.00",
                notes="Video model: the output rate is for video tokens.",
            ),
        ),
        # ── Google video (Veo 2.0 and 3.0 retired 2026-06-30, the Veo 3.1
        # previews 2026-10-22; all hard 404, probed 2026-12-14) ─────────────
        *[
            _info(
                PROVIDER_GOOGLE,
                str_veo_model,
                status=ModelLifecycleStatus.RETIRED,
                sunset=date(2026, 10, 22),
                replacement="gemini-omni-1.2-flash",
            )
            for str_veo_model in (
                "veo-3.1-generate-preview",
                "veo-3.1-fast-generate-preview",
                "veo-3.1-lite-generate-preview",
            )
        ],
        _info(
            PROVIDER_GOOGLE,
            "veo-3.0-generate-001",
            status=ModelLifecycleStatus.RETIRED,
            sunset=date(2026, 6, 30),
            replacement="gemini-omni-1.2-flash",
        ),
        _info(
            PROVIDER_GOOGLE,
            "veo-3.0-fast-generate-001",
            status=ModelLifecycleStatus.RETIRED,
            sunset=date(2026, 6, 30),
            replacement="gemini-omni-1.2-flash",
        ),
        _info(
            PROVIDER_GOOGLE,
            "veo-2.0-generate-001",
            status=ModelLifecycleStatus.RETIRED,
            sunset=date(2026, 6, 30),
            replacement="gemini-omni-1.2-flash",
        ),
        # ── OpenAI text-to-speech (OpenAI's notice of 2026-10-01; the voice
        # engine calls the replacement over the Realtime API) ──────────────
        *[
            _info(
                PROVIDER_OPENAI,
                str_tts_model,
                pricing,
                status=ModelLifecycleStatus.DEPRECATED,
                sunset=date(2027, 1, 6),
                replacement="gpt-realtime-2.1-mini",
            )
            for str_tts_model, pricing in (
                ("tts-1", _per_characters("15.00", _SRC_OPENAI)),
                ("tts-1-hd", _per_characters("30.00", _SRC_OPENAI)),
                (
                    "gpt-4o-mini-tts",
                    _speech_tokens("0.60", "12.00", _SRC_OPENAI),
                ),
            )
        ],
        # ── Google text-to-speech (Google's notice of 2026-12-09 retires the
        # older Gemini TTS models; new and inactive projects lose access on
        # 2027-01-28) ────────────────────────────────────────────────────────
        _info(PROVIDER_GOOGLE, "gemini-3.8-flash-tts", _gemini_speech("9.00", "18.00")),
        _info(
            PROVIDER_GOOGLE,
            "gemini-3.8-flash-lite-tts",
            _gemini_speech("6.00", "12.00"),
        ),
        _info(
            PROVIDER_GOOGLE,
            "gemini-2.5-pro-tts",
            _speech_tokens("1.00", "20.00", _SRC_GOOGLE_CLOUD_TTS),
            status=ModelLifecycleStatus.DEPRECATED,
            sunset=date(2027, 6, 15),
            replacement="gemini-3.8-flash-tts",
        ),
        _info(
            PROVIDER_GOOGLE,
            "gemini-2.5-flash-tts",
            _speech_tokens("0.50", "10.00", _SRC_GOOGLE_CLOUD_TTS),
            status=ModelLifecycleStatus.DEPRECATED,
            sunset=date(2027, 6, 15),
            replacement="gemini-3.8-flash-tts",
        ),
        _info(
            PROVIDER_GOOGLE,
            "gemini-3.1-flash-tts-preview",
            _speech_tokens("1.00", "20.00", _SRC_GOOGLE_CLOUD_TTS),
            status=ModelLifecycleStatus.DEPRECATED,
            sunset=date(2026, 12, 18),
            replacement="gemini-3.8-flash-tts",
        ),
        # ── Bedrock completions (the engine reports cacheWriteInputTokens for
        # every model here, so each carries either an explicit write rate or a
        # note recording why it is unrated; unrated writes bill at base input,
        # which under-reports a premium rather than dropping the cost) ───────
        _info(
            PROVIDER_BEDROCK,
            "amazon.nova-micro-v1:0",
            _tok(
                "0.035",
                "0.14",
                "0.00875",
                _SRC_BEDROCK_PRICING_API,
                effective=_EFFECTIVE_DEC,
                write_5m_r=_FREE_WRITES,
            ),
        ),
        _info(
            PROVIDER_BEDROCK,
            "amazon.nova-lite-v1:0",
            _tok(
                "0.06",
                "0.24",
                "0.015",
                _SRC_BEDROCK_PRICING_API,
                effective=_EFFECTIVE_DEC,
                write_5m_r=_FREE_WRITES,
            ),
        ),
        _info(
            PROVIDER_BEDROCK,
            "amazon.nova-pro-v1:0",
            _tok(
                "0.80",
                "3.20",
                "0.20",
                _SRC_BEDROCK_PRICING_API,
                effective=_EFFECTIVE_DEC,
                write_5m_r=_FREE_WRITES,
            ),
        ),
        _info(
            PROVIDER_BEDROCK,
            "amazon.nova-premier-v1:0",
            _tok(
                "2.50",
                "12.50",
                None,
                _SRC_BEDROCK,
                notes="Bedrock reports cacheWriteInputTokens for this model but is partner-priced, and no authoritative AWS cache-write rate has been sourced. Writes fall back to the base input rate; if AWS charges a premium, that under-reports it. Add write_5m_r once the rate is confirmed.",
            ),
            status=ModelLifecycleStatus.RETIRED,
            replacement="amazon.nova-pro-v1:0",
        ),
        _info(
            PROVIDER_BEDROCK,
            "us.amazon.nova-2-lite-v1:0",
            _tok(
                "0.33",
                "2.75",
                "0.0825",
                _SRC_BEDROCK_PRICING_API,
                effective=_EFFECTIVE_DEC,
                write_5m_r=_FREE_WRITES,
            ),
        ),
        # Claude through the US inference profiles, which cost 10% more than
        # the global ones: input, output, cache read, 5-minute cache write,
        # 1-hour cache write.
        *[
            _info(
                PROVIDER_BEDROCK,
                str_claude_model,
                _tok(
                    tuple_rates[0],
                    tuple_rates[1],
                    tuple_rates[2],
                    _SRC_BEDROCK_PRICING_API_MODELS,
                    effective=_EFFECTIVE_DEC,
                    write_5m_r=tuple_rates[3],
                    write_1h_r=tuple_rates[4],
                ),
            )
            for str_claude_model, tuple_rates in (
                (
                    "us.anthropic.claude-fable-5-2",
                    ("8.80", "44.00", "0.22", "11.00", "17.60"),
                ),
                (
                    "us.anthropic.claude-fable-5-1",
                    ("11.00", "55.00", "0.275", "13.75", "22.00"),
                ),
                (
                    "us.anthropic.claude-opus-5-6",
                    ("4.40", "22.00", "0.22", "5.50", "8.80"),
                ),
                (
                    "us.anthropic.claude-sonnet-5-6",
                    ("2.20", "11.00", "0.11", "2.75", "4.40"),
                ),
                (
                    "us.anthropic.claude-opus-5-5",
                    ("4.40", "22.00", "0.22", "5.50", "8.80"),
                ),
                (
                    "us.anthropic.claude-sonnet-5-5",
                    ("2.20", "11.00", "0.11", "2.75", "4.40"),
                ),
                (
                    "us.anthropic.claude-opus-5",
                    ("5.50", "27.50", "0.55", "6.875", "11.00"),
                ),
                (
                    "us.anthropic.claude-sonnet-5",
                    ("2.20", "11.00", "0.22", "2.75", "4.40"),
                ),
            )
        ],
        _info(
            PROVIDER_BEDROCK,
            "us.anthropic.claude-haiku-5-5",
            _tok(
                "0.11",
                "0.55",
                "0.011",
                _SRC_BEDROCK_PRICING_API_MODELS,
                effective=_EFFECTIVE_DEC,
                write_5m_r="0.1375",
                write_1h_r="0.22",
                tiers=[
                    AIPricingTier(
                        label="context>100k",
                        above_input_tokens=100_000,
                        token_rates=AITokenRates(
                            input_per_1m=Decimal("0.55"),
                            output_per_1m=Decimal("2.75"),
                            cached_input_per_1m=Decimal("0.055"),
                            cache_write_5m_per_1m=Decimal("0.6875"),
                            cache_write_1h_per_1m=Decimal("1.10"),
                        ),
                    )
                ],
                notes="Base rates apply to prompts of <=100K input tokens "
                "(cache reads and writes included); above that the whole "
                "request bills at 5x.",
            ),
        ),
        # Amazon Ergo is priced per inference profile: the US geo profile
        # carries a 10% premium over the global one. Its cache write has a
        # 30-minute TTL, the only one it offers, filed in the default slot.
        _info(
            PROVIDER_BEDROCK,
            "us.amazon.ergo-1.0",
            _tok(
                "1.10",
                "3.30",
                "0.033",
                _SRC_BEDROCK_ERGO,
                effective=_EFFECTIVE_ERGO,
                write_5m_r="1.375",
            ),
        ),
        # Nova Sonic speech-to-speech bills speech and text tokens at
        # separate rates: the main rates are speech tokens, the `text` tier
        # text tokens (compute_speech_to_speech_cost reads both). Both
        # models price the same in every Region that serves them.
        *[
            _info(
                PROVIDER_BEDROCK,
                str_sonic_model,
                _tok(
                    "3.00",
                    "12.00",
                    None,
                    _SRC_BEDROCK_PRICING_API,
                    effective=_EFFECTIVE_NOVA_SONIC,
                    tiers=[
                        AIPricingTier(
                            label="text",
                            token_rates=AITokenRates(
                                input_per_1m=Decimal("0.33"),
                                output_per_1m=Decimal("2.75"),
                            ),
                        )
                    ],
                    notes="Speech tokens at the main rates; text tokens "
                    "(system prompt, history, transcripts, tool calls) at the "
                    "`text` tier. No prompt cache, so no cache write rate.",
                ),
            )
            for str_sonic_model in ("amazon.nova-2-sonic-v1:0", "amazon.nova-2-5-sonic")
        ],
        # ── OpenAI Realtime speech-to-speech ───────────────────────────────
        _openai_realtime(
            "gpt-realtime-2.1",
            ("32.00", "0.40", "64.00"),
            ("4.00", "0.40", "24.00"),
            ("5.00", "0.50"),
        ),
        _openai_realtime(
            "gpt-realtime-2.1-mini",
            ("10.00", "0.30", "20.00"),
            ("0.60", "0.06", "2.40"),
            ("0.80", "0.08"),
        ),
        _openai_realtime(
            "gpt-realtime-2",
            ("32.00", "0.40", "64.00"),
            ("4.00", "0.40", "24.00"),
            ("5.00", "0.50"),
            status=ModelLifecycleStatus.DEPRECATED,
            sunset=date(2027, 6, 1),
            replacement="gpt-realtime-2.1",
        ),
        _openai_realtime(
            "gpt-realtime-1.5",
            ("32.00", "0.40", "64.00"),
            ("4.00", "0.40", "16.00"),
            ("5.00", "0.50"),
        ),
        _openai_realtime(
            "gpt-realtime",
            ("32.00", "0.40", "64.00"),
            ("4.00", "0.40", "16.00"),
            ("5.00", "0.50"),
            status=ModelLifecycleStatus.DEPRECATED,
            sunset=date(2027, 1, 20),
            replacement="gpt-realtime-2.1",
        ),
        _info(
            PROVIDER_BEDROCK,
            "global.amazon.ergo-1.0",
            _tok(
                "1.00",
                "3.00",
                "0.03",
                _SRC_BEDROCK_ERGO,
                effective=_EFFECTIVE_ERGO,
                write_5m_r="1.25",
            ),
        ),
        _info(
            PROVIDER_BEDROCK,
            "us.anthropic.claude-3-5-haiku-20241022-v1:0",
            _tok(
                "0.80",
                "4.00",
                None,
                _SRC_BEDROCK,
                notes="Bedrock bills cache writes (cacheWriteInputTokens) but is "
                "partner-priced, and no authoritative AWS cache-write rate has "
                "been sourced. Writes therefore fall back to the base input "
                "rate, under-reporting the premium rather than dropping it. "
                "Add write_5m_r once the AWS rate is confirmed.",
            ),
            status=ModelLifecycleStatus.RETIRED,
            replacement="us.anthropic.claude-haiku-5-5",
        ),
        # ── Anthropic completions (native API; cached rate is the documented
        # 0.1x prompt-cache read multiplier except where an entry's note says
        # otherwise (Fable 5.x and the 5.5 and 5.6 models read cheaper). Cache writes bill above base input
        # and are priced per cache lifetime: 1.25x for the 5-minute TTL and 2x
        # for the 1-hour TTL) ────────────────────────────────────────────────
        _info(
            PROVIDER_ANTHROPIC,
            "claude-opus-5-6",
            _tok(
                "4.00",
                "20.00",
                "0.20",
                _SRC_ANTHROPIC_PRICING,
                effective=_EFFECTIVE_CLAUDE_5_6,
                write_5m_r="5.00",
                write_1h_r="8.00",
                notes="Cache reads bill at 0.05x base input, not the usual 0.1x.",
            ),
        ),
        _info(
            PROVIDER_ANTHROPIC,
            "claude-sonnet-5-6",
            _tok(
                "2.00",
                "10.00",
                "0.10",
                _SRC_ANTHROPIC_PRICING,
                effective=_EFFECTIVE_CLAUDE_5_6,
                write_5m_r="2.50",
                write_1h_r="4.00",
                notes="Cache reads bill at 0.05x base input, not the usual 0.1x.",
            ),
        ),
        _info(
            PROVIDER_ANTHROPIC,
            "claude-fable-5-2",
            _tok(
                "8.00",
                "40.00",
                "0.20",
                _SRC_ANTHROPIC_PRICING,
                effective=_EFFECTIVE_NOV,
                write_5m_r="10.00",
                write_1h_r="16.00",
                notes="Cache reads bill at 0.025x base input, not the usual 0.1x.",
            ),
        ),
        _info(
            PROVIDER_ANTHROPIC,
            "claude-sonnet-5-5",
            _tok(
                "2.00",
                "10.00",
                "0.10",
                _SRC_ANTHROPIC_PRICING,
                effective=_EFFECTIVE_NOV,
                write_5m_r="2.50",
                write_1h_r="4.00",
                notes="Cache reads bill at 0.05x base input, not the usual 0.1x "
                "(halved from 0.20 on 2026-10-07).",
            ),
        ),
        _info(
            PROVIDER_ANTHROPIC,
            "claude-haiku-5-5",
            _tok(
                "0.10",
                "0.50",
                "0.01",
                _SRC_ANTHROPIC_PRICING,
                effective=_EFFECTIVE_NOV,
                write_5m_r="0.125",
                write_1h_r="0.20",
                tiers=[
                    AIPricingTier(
                        label="context>100k",
                        above_input_tokens=100_000,
                        token_rates=AITokenRates(
                            input_per_1m=Decimal("0.50"),
                            output_per_1m=Decimal("2.50"),
                            cached_input_per_1m=Decimal("0.05"),
                            cache_write_5m_per_1m=Decimal("0.625"),
                            cache_write_1h_per_1m=Decimal("1.00"),
                        ),
                    )
                ],
                notes="Base rates apply to prompts of <=100K input tokens "
                "(cache reads and writes included); above that the whole "
                "request bills at 5x.",
            ),
        ),
        _info(
            PROVIDER_ANTHROPIC,
            "claude-fable-5-1",
            _tok(
                "10.00",
                "50.00",
                "0.25",
                _SRC_ANTHROPIC_PRICING,
                effective=_EFFECTIVE_SEP,
                write_5m_r="12.50",
                write_1h_r="20.00",
                notes="Cache reads bill at 0.025x base input, not the usual 0.1x.",
            ),
        ),
        _info(
            PROVIDER_ANTHROPIC,
            "claude-opus-5-5",
            _tok(
                "4.00",
                "20.00",
                "0.20",
                _SRC_ANTHROPIC_PRICING,
                effective=_EFFECTIVE_SEP,
                write_5m_r="5.00",
                write_1h_r="8.00",
                notes="Cache reads bill at 0.05x base input, not the usual 0.1x.",
            ),
        ),
        _info(
            PROVIDER_ANTHROPIC,
            "claude-fable-5",
            _tok(
                "10.00",
                "50.00",
                "1.00",
                _SRC_ANTHROPIC,
                write_5m_r="12.50",
                write_1h_r="20.00",
            ),
        ),
        _info(
            PROVIDER_ANTHROPIC,
            "claude-opus-5",
            _tok(
                "5.00",
                "25.00",
                "0.50",
                _SRC_ANTHROPIC,
                effective=_EFFECTIVE_AUG,
                write_5m_r="6.25",
                write_1h_r="10.00",
            ),
        ),
        _info(
            PROVIDER_ANTHROPIC,
            "claude-sonnet-5",
            _tok(
                "2.00",
                "10.00",
                "0.20",
                _SRC_ANTHROPIC_PRICING,
                effective=_EFFECTIVE_SEP,
                write_5m_r="2.50",
                write_1h_r="4.00",
                notes="The launch introductory rate became the standard price; "
                "the scheduled 2026-09-01 increase to $3/$15 was canceled.",
            ),
        ),
        _info(
            PROVIDER_ANTHROPIC,
            "claude-opus-4-8",
            _tok(
                "5.00",
                "25.00",
                "0.50",
                _SRC_ANTHROPIC,
                write_5m_r="6.25",
                write_1h_r="10.00",
            ),
        ),
        _info(
            PROVIDER_ANTHROPIC,
            "claude-opus-4-7",
            _tok(
                "5.00",
                "25.00",
                "0.50",
                _SRC_ANTHROPIC,
                write_5m_r="6.25",
                write_1h_r="10.00",
            ),
        ),
        _info(
            PROVIDER_ANTHROPIC,
            "claude-opus-4-6",
            _tok(
                "5.00",
                "25.00",
                "0.50",
                _SRC_ANTHROPIC,
                write_5m_r="6.25",
                write_1h_r="10.00",
            ),
        ),
        _info(
            PROVIDER_ANTHROPIC,
            "claude-sonnet-4-6",
            _tok(
                "3.00",
                "15.00",
                "0.30",
                _SRC_ANTHROPIC,
                write_5m_r="3.75",
                write_1h_r="6.00",
            ),
        ),
        _info(
            PROVIDER_ANTHROPIC,
            "claude-haiku-4-5",
            _tok(
                "1.00",
                "5.00",
                "0.10",
                _SRC_ANTHROPIC,
                write_5m_r="1.25",
                write_1h_r="2.00",
            ),
        ),
        _info(
            PROVIDER_ANTHROPIC,
            "claude-sonnet-4-5",
            _tok(
                "3.00",
                "15.00",
                "0.30",
                _SRC_ANTHROPIC,
                write_5m_r="3.75",
                write_1h_r="6.00",
            ),
            status=ModelLifecycleStatus.RETIRED,
            sunset=date(2026, 11, 30),
            replacement="claude-sonnet-5-5",
        ),
        *[
            _info(
                PROVIDER_ANTHROPIC,
                str_opus_model,
                _tok(
                    "5.00",
                    "25.00",
                    "0.50",
                    _SRC_ANTHROPIC,
                    effective=_EFFECTIVE_DEC,
                    write_5m_r="6.25",
                    write_1h_r="10.00",
                ),
                status=ModelLifecycleStatus.DEPRECATED,
                sunset=date(2027, 1, 22),
                replacement="claude-opus-5-5",
            )
            for str_opus_model in ("claude-opus-4-5", "claude-opus-4-5-20251101")
        ],
        # ── Anthropic completions (retired: hard 404) ───────────────────────
        # Rates are retained on entries that were priced while active so
        # historical cost enrichment can still price calls made before the
        # withdrawal date; lifecycle enforcement is independent of pricing.
        _info(
            PROVIDER_ANTHROPIC,
            "claude-opus-4-1",
            _tok(
                "15.00",
                "75.00",
                "1.50",
                _SRC_ANTHROPIC,
                write_5m_r="18.75",
                write_1h_r="30.00",
            ),
            status=ModelLifecycleStatus.RETIRED,
            sunset=date(2026, 8, 5),
            replacement="claude-opus-5",
        ),
        _info(
            PROVIDER_ANTHROPIC,
            "claude-3-7-sonnet-20250219",
            status=ModelLifecycleStatus.RETIRED,
            replacement="claude-sonnet-4-6",
        ),
        _info(
            PROVIDER_ANTHROPIC,
            "claude-3-5-haiku-20241022",
            status=ModelLifecycleStatus.RETIRED,
            replacement="claude-haiku-4-5",
        ),
        _info(
            PROVIDER_ANTHROPIC,
            "claude-3-opus-20240229",
            status=ModelLifecycleStatus.RETIRED,
            replacement="claude-opus-4-8",
        ),
        # ── Bedrock open-weight models (on-demand standard tier, us-east-1
        # unless noted; from the AWS Price List API on 2026-09-25) ───────────
        _info(
            PROVIDER_BEDROCK,
            "deepseek.v3.2",
            _tok(
                "0.62",
                "1.85",
                None,
                _SRC_BEDROCK_PRICING_API,
                effective=_EFFECTIVE_SEP,
                notes="Bedrock lists no prompt caching for this model, so no cache write "
                "rate applies.",
            ),
        ),
        _info(
            PROVIDER_BEDROCK,
            "us.deepseek.r1-v1:0",
            _tok(
                "1.35",
                "5.40",
                None,
                _SRC_BEDROCK_PRICING_API,
                effective=_EFFECTIVE_SEP,
                notes="Bedrock lists no prompt caching for this model, so no cache write "
                "rate applies.",
            ),
            status=ModelLifecycleStatus.DEPRECATED,
            sunset=date(2027, 3, 30),
            replacement="deepseek.v3.2",
        ),
        _info(
            PROVIDER_BEDROCK,
            "qwen.qwen3-next-80b-a3b",
            _tok(
                "0.14",
                "1.20",
                None,
                _SRC_BEDROCK_PRICING_API,
                confidence="medium",
                effective=_EFFECTIVE_SEP,
                notes="Bedrock lists no prompt caching for this model, so no cache write "
                "rate applies. Rate taken from the us-east-2 OpenAI-compatible (bedrock-mantle) listing; the Price List API has no Converse entry yet.",
            ),
        ),
        _info(
            PROVIDER_BEDROCK,
            "qwen.qwen3-235b-a22b-2507-v1:0",
            _tok(
                "0.22",
                "0.88",
                None,
                _SRC_BEDROCK_PRICING_API,
                effective=_EFFECTIVE_SEP,
                notes="Bedrock lists no prompt caching for this model, so no cache write "
                "rate applies. us-east-2 rate; the model is not served on the Converse API in us-east-1.",
            ),
        ),
        _info(
            PROVIDER_BEDROCK,
            "qwen.qwen3-coder-next",
            _tok(
                "0.50",
                "1.20",
                None,
                _SRC_BEDROCK_PRICING_API,
                effective=_EFFECTIVE_SEP,
                notes="Bedrock lists no prompt caching for this model, so no cache write "
                "rate applies.",
            ),
        ),
        _info(
            PROVIDER_BEDROCK,
            "qwen.qwen3-32b-v1:0",
            _tok(
                "0.15",
                "0.60",
                None,
                _SRC_BEDROCK_PRICING_API,
                effective=_EFFECTIVE_SEP,
                notes="Bedrock lists no prompt caching for this model, so no cache write "
                "rate applies.",
            ),
        ),
        # GLM 5.3 and 5.4 are served through inference profiles only. AWS
        # limits them to eligible accounts, so these entries come from the
        # model cards and the price list, with no live call behind them. The
        # cache rates apply to Bedrock's Responses and Chat Completions APIs;
        # Converse does not cache for them.
        *[
            _info(
                PROVIDER_BEDROCK,
                str_glm_model,
                _tok(
                    tuple_rates[0],
                    tuple_rates[1],
                    tuple_rates[2],
                    _SRC_BEDROCK_PRICING_API,
                    effective=_EFFECTIVE_DEC,
                    write_5m_r=tuple_rates[3],
                ),
            )
            for str_glm_model, tuple_rates in (
                ("us.zai.glm-5.4", ("1.54", "4.84", "0.286", "1.925")),
                ("global.zai.glm-5.4", ("1.40", "4.40", "0.26", "1.75")),
                ("us.zai.glm-5.3", ("1.848", "5.808", "0.3432", "2.31")),
                ("global.zai.glm-5.3", ("1.68", "5.28", "0.312", "2.10")),
            )
        ],
        _info(
            PROVIDER_BEDROCK,
            "zai.glm-5",
            _tok(
                "1.00",
                "3.20",
                None,
                _SRC_BEDROCK_PRICING_API,
                effective=_EFFECTIVE_SEP,
                notes="Bedrock lists no prompt caching for this model, so no cache write "
                "rate applies.",
            ),
        ),
        _info(
            PROVIDER_BEDROCK,
            "zai.glm-4.7",
            _tok(
                "0.60",
                "2.20",
                None,
                _SRC_BEDROCK_PRICING_API,
                effective=_EFFECTIVE_SEP,
                notes="Bedrock lists no prompt caching for this model, so no cache write "
                "rate applies.",
            ),
            status=ModelLifecycleStatus.DEPRECATED,
            sunset=date(2027, 3, 30),
            # AWS names no replacement; this is the next GLM it serves.
            replacement="zai.glm-5",
        ),
        _info(
            PROVIDER_BEDROCK,
            "zai.glm-4.7-flash",
            _tok(
                "0.07",
                "0.40",
                None,
                _SRC_BEDROCK_PRICING_API,
                effective=_EFFECTIVE_SEP,
                notes="Bedrock lists no prompt caching for this model, so no cache write "
                "rate applies.",
            ),
            # No replacement: AWS names none, and every other GLM it serves
            # costs many times more.
            status=ModelLifecycleStatus.DEPRECATED,
            sunset=date(2027, 3, 30),
        ),
        # ── Bedrock / Nova Canvas, Nova Reel, first Nova Sonic ──────────────
        # AWS ended all four and names no replacement. Bedrock has no other
        # image or video model this library runs.
        _info(
            PROVIDER_BEDROCK,
            "amazon.nova-canvas-v1:0",
            status=ModelLifecycleStatus.RETIRED,
            sunset=date(2026, 9, 30),
        ),
        _info(
            PROVIDER_BEDROCK,
            "amazon.nova-reel-v1:0",
            status=ModelLifecycleStatus.RETIRED,
            sunset=date(2026, 9, 30),
        ),
        _info(
            PROVIDER_BEDROCK,
            "amazon.nova-reel-v1:1",
            status=ModelLifecycleStatus.RETIRED,
            sunset=date(2026, 9, 30),
        ),
        _info(
            PROVIDER_BEDROCK,
            "amazon.nova-sonic-v1:0",
            status=ModelLifecycleStatus.RETIRED,
            sunset=date(2026, 9, 14),
            replacement="amazon.nova-2-5-sonic",
        ),
        # ── ElevenLabs text to speech ───────────────────────────────────────
        *[
            _info(
                PROVIDER_ELEVENLABS,
                str_model,
                _per_characters(
                    usd_per_1m,
                    _SRC_ELEVENLABS,
                    notes="The dollar price. A plan with credits spends those.",
                ),
            )
            for str_model, usd_per_1m in (
                ("eleven_v3", "80.00"),
                ("eleven_multilingual_v2", "80.00"),
                ("eleven_flash_v2_5", "40.00"),
            )
        ],
        # ── Azure text to speech ────────────────────────────────────────────
        # Azure publishes no price for the HD form of the OpenAI voices, so
        # openai_hd has none here.
        *[
            _info(
                PROVIDER_AZURE,
                str_model,
                _per_characters(
                    usd_per_1m,
                    _SRC_AZURE_PRICES,
                    notes="Pay-as-you-go. US government regions cost more, and "
                    "commitment tiers less.",
                ),
            )
            for str_model, usd_per_1m in (
                ("neural", "15.00"),
                ("neural_hd", "22.00"),
                ("openai_neural", "15.00"),
            )
        ],
        # ── Speech to text billed by the minute ─────────────────────────────
        _info(
            PROVIDER_OPENAI,
            "gpt-transcribe",
            _per_minute(Decimal(_OPENAI_TRANSCRIBE_PER_MINUTE), _SRC_OPENAI),
        ),
        _info(
            PROVIDER_GOOGLE,
            "cloud-speech-to-text",
            _per_minute(
                Decimal("0.024"),
                _SRC_GOOGLE_CLOUD_STT,
                notes="V1 standard models without data logging. Each request "
                "rounds up to a second. The first 60 minutes a month are free, "
                "which this rate does not know.",
            ),
        ),
        # ── ElevenLabs speech to text ───────────────────────────────────────
        # ElevenLabs marks scribe_v1 deprecated, names scribe_v2 as its
        # replacement, and gives no end date. The voice client sends scribe_v2.
        _info(
            PROVIDER_ELEVENLABS,
            "scribe_v2",
            _per_minute(Decimal("0.20") / 60, _SRC_ELEVENLABS, notes="$0.20 an hour."),
        ),
        _info(
            PROVIDER_ELEVENLABS,
            "scribe_v1",
            status=ModelLifecycleStatus.DEPRECATED,
            replacement="scribe_v2",
        ),
        # ── Bedrock / Titan embeddings ──────────────────────────────────────
        _info(
            PROVIDER_BEDROCK,
            "amazon.titan-embed-text-v2:0",
            _tok("0.02", None, None, _SRC_BEDROCK, confidence="medium"),
        ),
        _info(
            PROVIDER_BEDROCK,
            "amazon.titan-embed-text-v1",
            _tok("0.10", None, None, _SRC_BEDROCK, confidence="medium"),
        ),
    ]
)

# Deduped per (provider, model) so a deprecation warns once per process.
_SET_WARNED_MODELS: set[tuple[str, str]] = set()

_STRICT_DEPRECATIONS_ENV: str = "AI_STRICT_DEPRECATIONS"


def get_model_info(provider: str, model: str) -> AIModelInfo | None:
    """
    Return the registry entry for a model with today's prices, or None when
    not cataloged.
    """
    info: AIModelInfo | None = DICT_MODEL_INFO.get((provider, model))
    if info is None or info.pricing is None or info.pricing.upcoming is None:
        # Early return: no price change is scheduled.
        return info
    # Normal return with the rates in effect today.
    return info.model_copy(
        update={"pricing": info.pricing.as_of(datetime.now(timezone.utc).date())}
    )


def get_model_pricing(provider: str, model: str) -> AIModelPricing | None:
    """Return pricing for a model, or None when not cataloged or priced."""
    info: AIModelInfo | None = get_model_info(provider, model)
    return info.pricing if info is not None else None


def _strict_deprecations_enabled() -> bool:
    """Return True when AI_STRICT_DEPRECATIONS is set to a truthy value."""
    raw: str | int | float | bool | None = EnvSettings().get_setting(
        _STRICT_DEPRECATIONS_ENV, None
    )
    if raw is None:
        return False
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def _format_lifecycle_message(info: AIModelInfo) -> str:
    """Build a human-readable lifecycle message with replacement and sunset."""
    parts: list[str] = [
        f"Model '{info.model}' ({info.provider}) is {info.status.value}"
    ]
    if info.sunset_date is not None:
        # Retired models are already withdrawn, so the date reads as history;
        # deprecated ones are still served until it arrives.
        if info.status is ModelLifecycleStatus.RETIRED:
            parts.append(f"withdrawn on {info.sunset_date.isoformat()}")
        else:
            parts.append(f"scheduled for withdrawal on {info.sunset_date.isoformat()}")
    if info.recommended_replacement is not None:
        parts.append(f"use '{info.recommended_replacement}' instead")
    return "; ".join(parts) + "."


def enforce_model_lifecycle(provider: str, model: str) -> None:
    """
    Apply the lifecycle policy for a resolved (provider, model).

    Call once when a client resolves its model. Active or uncataloged models
    pass silently.

    Args:
        provider: Provider label (openai, google, bedrock).
        model: Concrete model identifier the client will use.

    Raises:
        AiProviderConfigurationError: When the model is retired, or deprecated
            and AI_STRICT_DEPRECATIONS is enabled.
    """
    info: AIModelInfo | None = get_model_info(provider, model)
    if info is None or info.status is ModelLifecycleStatus.ACTIVE:
        # Early return: active or uncataloged models need no notification.
        return None

    message: str = _format_lifecycle_message(info)

    if info.status is ModelLifecycleStatus.RETIRED:
        raise AiProviderConfigurationError(message)

    # Deprecated: escalate to an error only under strict mode.
    if _strict_deprecations_enabled():
        raise AiProviderConfigurationError(
            message + " (AI_STRICT_DEPRECATIONS is enabled)"
        )

    key: tuple[str, str] = (provider, model)
    if key not in _SET_WARNED_MODELS:
        _SET_WARNED_MODELS.add(key)
        _LOGGER.warning(message)
        warnings.warn(message, DeprecationWarning, stacklevel=3)
    # Normal return after emitting the one-time deprecation notice.
    return None
