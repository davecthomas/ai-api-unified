# model_pricing.py

"""
Structured, sourced, per-modality model pricing and lifecycle types.

Replaces the single blended ``price_per_1k_tokens`` float with descriptors that
carry input/output/cached rates separately, a provenance stamp (effective date
and source), and a lifecycle status. These are the inputs the planned
financial-ops observability layer consumes; rates use Decimal because they feed
a cost ledger.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from enum import Enum
from typing import Literal

from pydantic import BaseModel

# One million, the normalization denominator for token and character rates.
TOKENS_PER_RATE_UNIT: int = 1_000_000


class ModelLifecycleStatus(str, Enum):
    """Provider lifecycle state for a model this library can target."""

    ACTIVE = "active"
    DEPRECATED = "deprecated"  # still serves requests; scheduled for withdrawal
    RETIRED = "retired"  # provider rejects requests (e.g. hard 404)


class PricingUnit(str, Enum):
    """Canonical billing unit per modality; there is no cross-modal unit."""

    TOKEN = "token"  # per 1M tokens (completions, embeddings)
    CHARACTER = "character"  # per 1M characters (character-billed TTS)
    IMAGE = "image"  # per generated image
    SECOND = "second"  # per second of generated video
    MINUTE = "minute"  # per audio minute (transcription)


class AITokenRates(BaseModel):
    """Per-1M-token rates. output/cached are None where a modality lacks them.

    Cache writes are billed at a premium over base input and are priced per
    cache lifetime, so the two supported TTLs carry separate rates. A rate of
    zero records that the provider charges nothing to populate a cache (OpenAI
    before GPT-5.6; Google's explicit caching bills storage per hour rather
    than a per-token write). None is reserved for a write that is charged but
    not yet rated, which bills at the base input rate.

    The 5-minute and 1-hour rates are Anthropic's and Bedrock's lifetimes; the
    30-minute and 12-hour rates are OpenAI's, from GPT-5.6 on.

    reasoning_per_1m is set only where thinking has a price of its own; None
    means it bills at the output rate, as on every text model.

    audio_input_per_1m is set only where audio input has a price of its own;
    None means it bills at the input rate. cached_audio_input_per_1m is the
    same for audio read from a cache; None means the cached-input rate.
    """

    input_per_1m: Decimal
    output_per_1m: Decimal | None = None  # None for embeddings (input only)
    cached_input_per_1m: Decimal | None = None
    cache_write_5m_per_1m: Decimal | None = None
    cache_write_1h_per_1m: Decimal | None = None
    cache_write_30m_per_1m: Decimal | None = None
    cache_write_12h_per_1m: Decimal | None = None
    reasoning_per_1m: Decimal | None = None
    audio_input_per_1m: Decimal | None = None
    cached_audio_input_per_1m: Decimal | None = None


class AIPricingTier(BaseModel):
    """A conditional rate (context-length, quality, or resolution tier)."""

    label: str  # e.g. "context>200k", "quality:high", "1080p"
    # The whole request bills at token_rates when its prompt is longer than
    # this. None on a tier that does not depend on the prompt's length.
    above_input_tokens: int | None = None
    token_rates: AITokenRates | None = None
    per_unit_usd: Decimal | None = None


class AIUpcomingRates(BaseModel):
    """Token rates a provider has announced, and the day they start."""

    effective_date: date
    token_rates: AITokenRates


class AIModelPricing(BaseModel):
    """
    Provenance-stamped pricing for one model in one canonical unit.

    Exactly one rate shape is populated to match ``unit``: token_rates for
    token units, or the matching per_* field for the others.

    ``upcoming`` holds announced token rates that have not started yet.
    get_model_pricing() returns the rates of the day it is called.
    """

    unit: PricingUnit
    currency: str = "USD"
    effective_date: date
    source: str  # official pricing URL
    confidence: Literal["high", "medium", "low"] = "high"
    token_rates: AITokenRates | None = None
    per_image_usd: Decimal | None = None
    per_second_usd: Decimal | None = None
    per_1m_characters_usd: Decimal | None = None
    per_minute_usd: Decimal | None = None
    tiers: list[AIPricingTier] | None = None
    notes: str | None = None
    upcoming: AIUpcomingRates | None = None

    def as_of(self, day: date) -> AIModelPricing:
        """This pricing on one day: the upcoming rates once they start."""
        if self.upcoming is None or day < self.upcoming.effective_date:
            # Early return: the rates on record apply.
            return self
        # Normal return with the announced rates in place of the old ones.
        return self.model_copy(
            update={
                "token_rates": self.upcoming.token_rates,
                "effective_date": self.upcoming.effective_date,
                "upcoming": None,
            }
        )

    def compute_character_cost(self, int_characters: int) -> Decimal | None:
        """USD for that many characters, or None when not billed by them."""
        if self.per_1m_characters_usd is None:
            # Early return: another unit.
            return None
        # Normal return with the cost.
        return int_characters * self.per_1m_characters_usd / TOKENS_PER_RATE_UNIT

    def compute_audio_cost(self, float_seconds: float) -> Decimal | None:
        """USD for that much audio, or None when not billed by the minute."""
        if self.per_minute_usd is None:
            # Early return: another unit.
            return None
        # Normal return with the cost.
        return Decimal(str(float_seconds)) * self.per_minute_usd / 60

    def token_rates_for(self, int_prompt_tokens: int) -> AITokenRates | None:
        """
        The rates one request bills at, given the length of its whole prompt:
        cache reads and writes included.
        """
        rates: AITokenRates | None = self.token_rates
        int_highest: int = -1
        # Loop over the tiers to find the highest one the prompt passes.
        for tier in self.tiers or []:
            int_above: int | None = tier.above_input_tokens
            if (
                int_above is not None
                and tier.token_rates is not None
                and int_highest < int_above < int_prompt_tokens
            ):
                int_highest = int_above
                rates = tier.token_rates
        # Normal return with the base rates or the tier's.
        return rates

    def compute_token_cost(
        self,
        *,
        input_tokens: int,
        output_tokens: int = 0,
        cached_input_tokens: int = 0,
        cache_write_5m_tokens: int = 0,
        cache_write_1h_tokens: int = 0,
        cache_write_30m_tokens: int = 0,
        cache_write_12h_tokens: int = 0,
        reasoning_tokens: int = 0,
        audio_input_tokens: int = 0,
        cached_audio_input_tokens: int = 0,
    ) -> Decimal:
        """
        Return the USD cost of one request's token usage, at the split rates.

        Pass one request at a time: some models charge more for the whole
        request when its prompt is long, and the counts here decide that. The
        sum of several requests could pass a limit none of them did.

        Cached input tokens are billed at the cached rate and are treated as a
        subset of input_tokens (so pass the non-cached remainder as
        input_tokens). Falls back to the input rate when no cached rate exists.

        Cache-write tokens are billed at a premium over base input. Every
        count here is billed once: pass writes in addition to input_tokens,
        and leave them out of it. Anthropic and Bedrock report input that way;
        OpenAI's input count includes its 30-minute and 12-hour writes, so
        subtract those first. Each TTL bills at its own rate;
        a zero rate means writes are free on that provider, while an absent
        rate means the write is charged but unrated and falls back to the
        base input rate.

        Args:
            input_tokens: Non-cached input tokens billed at the input rate.
            output_tokens: Output tokens billed at the output rate.
            cached_input_tokens: Input tokens billed at the cached-input rate.
            cache_write_5m_tokens: Tokens written to a 5-minute-TTL cache.
            cache_write_1h_tokens: Tokens written to a 1-hour-TTL cache.
            cache_write_30m_tokens: Tokens written to a 30-minute-TTL cache.
            cache_write_12h_tokens: Tokens written to a 12-hour-TTL cache.
            reasoning_tokens: The thinking share of output_tokens. It matters
                only where the model prices thinking apart from output.
            audio_input_tokens: The audio share of input_tokens. It matters
                only where the model prices audio apart from other input.
            cached_audio_input_tokens: The audio share of
                cached_input_tokens. It matters only where the model prices
                cached audio apart from other cached input.

        Returns:
            USD cost as a Decimal.

        Raises:
            ValueError: When this pricing has no token_rates (wrong modality).
        """
        rates: AITokenRates | None = self.token_rates_for(
            input_tokens
            + cached_input_tokens
            + cache_write_5m_tokens
            + cache_write_1h_tokens
            + cache_write_30m_tokens
            + cache_write_12h_tokens
        )
        if rates is None:
            raise ValueError(
                "compute_token_cost requires token_rates; this pricing uses "
                f"unit={self.unit.value}."
            )
        cost: Decimal = Decimal("0")
        if rates.audio_input_per_1m is not None:
            int_audio: int = min(audio_input_tokens, input_tokens)
            input_tokens -= int_audio
            cost += Decimal(int_audio) * rates.audio_input_per_1m / TOKENS_PER_RATE_UNIT
        cost += Decimal(input_tokens) * rates.input_per_1m / TOKENS_PER_RATE_UNIT
        if rates.reasoning_per_1m is not None:
            int_reasoning: int = min(reasoning_tokens, output_tokens)
            output_tokens -= int_reasoning
            cost += (
                Decimal(int_reasoning) * rates.reasoning_per_1m / TOKENS_PER_RATE_UNIT
            )
        if output_tokens and rates.output_per_1m is not None:
            cost += Decimal(output_tokens) * rates.output_per_1m / TOKENS_PER_RATE_UNIT
        if rates.cached_audio_input_per_1m is not None:
            int_cached_audio: int = min(cached_audio_input_tokens, cached_input_tokens)
            cached_input_tokens -= int_cached_audio
            cost += (
                Decimal(int_cached_audio)
                * rates.cached_audio_input_per_1m
                / TOKENS_PER_RATE_UNIT
            )
        if cached_input_tokens:
            cached_rate: Decimal = (
                rates.cached_input_per_1m
                if rates.cached_input_per_1m is not None
                else rates.input_per_1m
            )
            cost += Decimal(cached_input_tokens) * cached_rate / TOKENS_PER_RATE_UNIT
        # Each TTL bills at its own rate. A rate of zero means the provider
        # charges nothing to populate a cache and is billed as free. A rate of
        # None means the write is charged but not yet rated, so it falls back
        # to base input — under-reporting the premium rather than dropping it.
        for int_write_tokens, decimal_write_rate in (
            (cache_write_5m_tokens, rates.cache_write_5m_per_1m),
            (cache_write_1h_tokens, rates.cache_write_1h_per_1m),
            (cache_write_30m_tokens, rates.cache_write_30m_per_1m),
            (cache_write_12h_tokens, rates.cache_write_12h_per_1m),
        ):
            if not int_write_tokens:
                continue
            resolved_write_rate: Decimal = (
                decimal_write_rate
                if decimal_write_rate is not None
                else rates.input_per_1m
            )
            cost += (
                Decimal(int_write_tokens) * resolved_write_rate / TOKENS_PER_RATE_UNIT
            )
        # Normal return with the computed USD cost.
        return cost

    def blended_per_1k_tokens(self) -> float:
        """
        Return a back-compat blended input+output rate per 1K tokens.

        Supports the deprecated ``price_per_1k_tokens`` surface. Uses the mean of
        input and output where both exist; input only for embeddings.
        """
        if self.token_rates is None:
            # Early return because non-token modalities have no per-1k-token rate.
            return 0.0
        rates: AITokenRates = self.token_rates
        if rates.output_per_1m is None:
            per_1m: Decimal = rates.input_per_1m
        else:
            per_1m = (rates.input_per_1m + rates.output_per_1m) / 2
        # Normal return with the blended rate converted to per-1K tokens.
        return float(per_1m / 1000)


class AIModelInfo(BaseModel):
    """Registry entry: lifecycle status and optional pricing for one model."""

    provider: str
    model: str
    status: ModelLifecycleStatus = ModelLifecycleStatus.ACTIVE
    sunset_date: date | None = None
    recommended_replacement: str | None = None
    pricing: AIModelPricing | None = None
