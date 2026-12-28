# model_catalog.py

"""
Every engine and model this library knows, as data.

`get_model_catalog` joins the engine model lists (engine_models.py), the
engine registry (ai_provider_registry.py), the pricing and lifecycle registry
(pricing/pricing_registry.py), and the descriptions (model_descriptions.py). It builds no client, imports no
provider SDK, reads no setting, and makes no network call, so it answers the
same with no keys and no extras installed.

It describes what this library version supports. It does not say what an
account can reach, what the allow and deny lists permit, or which models a
deployment configured.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import Enum

from pydantic import BaseModel, ConfigDict, computed_field

from .__version__ import __version__
from .ai_provider_registry import (
    AI_PROVIDER_CAPABILITY_CLASSIFICATION,
    AI_PROVIDER_CAPABILITY_COMPLETIONS,
    AI_PROVIDER_CAPABILITY_EMBEDDINGS,
    AI_PROVIDER_CAPABILITY_IMAGES,
    AI_PROVIDER_CAPABILITY_SPEECH_TO_SPEECH,
    AI_PROVIDER_CAPABILITY_VIDEOS,
)
from .engine_models import (
    DECISIONS_DEFAULT_MODEL,
    DECISIONS_PRICING_MODEL_PREFIX,
    DEFAULT_AZURE_TTS_MODEL,
    DEFAULT_BEDROCK_COMPLETIONS_MODEL,
    DEFAULT_CLAUDE_COMPLETIONS_MODEL,
    DEFAULT_ELEVENLABS_STT_MODEL,
    DEFAULT_ELEVENLABS_TTS_MODEL,
    DEFAULT_GEMINI_COMPLETIONS_MODEL,
    DEFAULT_GEMINI_STT_MODEL,
    DEFAULT_GOOGLE_EMBEDDINGS_MODEL,
    DEFAULT_GOOGLE_IMAGES_MODEL,
    DEFAULT_GOOGLE_TTS_MODEL,
    DEFAULT_GOOGLE_VIDEOS_MODEL,
    DEFAULT_NOVA_CANVAS_MODEL,
    DEFAULT_NOVA_REEL_MODEL,
    DEFAULT_NOVA_SONIC_MODEL,
    DEFAULT_OPENAI_COMPLETIONS_MODEL,
    DEFAULT_OPENAI_EMBEDDINGS_MODEL,
    DEFAULT_OPENAI_IMAGES_MODEL,
    DEFAULT_OPENAI_REALTIME_MODEL,
    DEFAULT_OPENAI_STT_MODEL,
    DEFAULT_OPENAI_TTS_MODEL,
    DEFAULT_OPENAI_VIDEOS_MODEL,
    DEFAULT_TITAN_EMBEDDINGS_MODEL,
    DEFAULT_VOYAGE_EMBEDDINGS_MODEL,
    DICT_TTS_MAX_SPEAKERS,
    DICT_VOYAGE_MODEL_DIMENSIONS,
    FROZENSET_AUDIO_CHUNK_TTS_MODELS,
    FROZENSET_DECISIONS_MODELS,
    FROZENSET_GEMINI_DECISIONS_MODELS,
    GEMINI_DECISIONS_DEFAULT_MODEL,
    GEMINI_MODEL_SPECS,
    GOOGLE_CLOUD_STT_MODEL,
    JEV_DEFAULT_MODEL,
    TUPLE_AZURE_TTS_MODELS,
    TUPLE_BEDROCK_COMPLETIONS_MODELS,
    TUPLE_BEDROCK_STRUCTURED_OUTPUT_MODEL_MARKERS,
    TUPLE_CLAUDE_COMPLETIONS_MODELS,
    TUPLE_ELEVENLABS_TTS_MODELS,
    TUPLE_GOOGLE_EMBEDDINGS_MODELS,
    TUPLE_GOOGLE_IMAGES_MODELS,
    TUPLE_GOOGLE_TTS_MODELS,
    TUPLE_GOOGLE_VIDEOS_MODELS,
    TUPLE_JEV_MODELS,
    TUPLE_NOVA_SONIC_MODELS,
    TUPLE_OPENAI_COMPLETIONS_MODELS,
    TUPLE_OPENAI_EMBEDDINGS_MODELS,
    TUPLE_OPENAI_IMAGES_MODELS,
    TUPLE_OPENAI_REALTIME_MODELS,
    TUPLE_OPENAI_TTS_MODELS,
    TUPLE_OPENAI_VIDEOS_MODELS,
    TUPLE_TITAN_EMBEDDINGS_MODELS,
)
from .model_descriptions import (
    DATE_DESCRIPTIONS_CHECKED,
    PROVIDER_AZURE,
    PublishedDescription,
    get_published_description,
)
from .pricing.model_pricing import (
    AIModelInfo,
    AIModelPricing,
    AITokenRates,
    ModelLifecycleStatus,
    PricingUnit,
)
from .pricing.pricing_registry import (
    PROVIDER_ANTHROPIC,
    PROVIDER_BEDROCK,
    PROVIDER_ELEVENLABS,
    PROVIDER_GOOGLE,
    PROVIDER_OPENAI,
    PROVIDER_TYPESAFE,
    PROVIDER_VOYAGE,
    get_model_info,
)

# A provider with engines but no entry in the pricing registry, like
# PROVIDER_AZURE.
PROVIDER_OPENAI_COMPATIBLE: str = "openai-compatible"


class AIModelCapability(str, Enum):
    """
    What a model is used for.

    The values are the engine registry's capability names, except that its
    `voice` is split in two: one voice engine speaks with one model and
    transcribes with another.
    """

    COMPLETIONS = AI_PROVIDER_CAPABILITY_COMPLETIONS
    EMBEDDINGS = AI_PROVIDER_CAPABILITY_EMBEDDINGS
    CLASSIFICATION = AI_PROVIDER_CAPABILITY_CLASSIFICATION
    IMAGES = AI_PROVIDER_CAPABILITY_IMAGES
    VIDEOS = AI_PROVIDER_CAPABILITY_VIDEOS
    TEXT_TO_SPEECH = "text_to_speech"
    SPEECH_TO_TEXT = "speech_to_text"
    SPEECH_TO_SPEECH = AI_PROVIDER_CAPABILITY_SPEECH_TO_SPEECH


# What each capability is for, in this library's words.
_DICT_CAPABILITY_PURPOSES: dict[AIModelCapability, str] = {
    AIModelCapability.COMPLETIONS: (
        "Writes text or structured data in reply to a prompt or conversation."
    ),
    AIModelCapability.EMBEDDINGS: (
        "Turns text into vectors for semantic search, clustering, and "
        "recommendations."
    ),
    AIModelCapability.CLASSIFICATION: (
        "Picks a label from a fixed set, for routing, tagging, and moderation."
    ),
    AIModelCapability.IMAGES: "Generates images from a text prompt.",
    AIModelCapability.VIDEOS: "Generates video from a text prompt.",
    AIModelCapability.TEXT_TO_SPEECH: (
        "Reads text aloud in a synthetic voice, for narration and spoken replies."
    ),
    AIModelCapability.SPEECH_TO_TEXT: "Transcribes recorded speech to text.",
    AIModelCapability.SPEECH_TO_SPEECH: (
        "Holds a live spoken conversation, with audio in and audio out."
    ),
}


class AIDescriptionSource(str, Enum):
    """
    Who wrote a model's description.

    PUBLISHED is quoted from the page in `description_url`. LIBRARY is this
    library's general sentence for the capability, used when nothing usable is
    published.
    """

    PUBLISHED = "published"
    LIBRARY = "library"


class AICatalogEngine(BaseModel):
    """
    One engine for one capability.

    Attributes:
        capability: What the engine does.
        engine: The engine token `models.json` and the factory take.
        provider: Who serves it: the first half of a pricing registry key,
            or azure, elevenlabs, or openai-compatible.
        default_model: The model used when none is configured. None when the
            engine has no default, or its default cannot do this job, so a
            model must be named. It can be a retired model: OpenAI video has
            no other.
        has_known_models: False when the models depend on the server or
            resource the engine points at; `models` is then empty.
        models: The models the engine lists, in the engine's order. It may
            include a retired model, and leaves out retired and older models
            the engine no longer lists; AIModelCatalog.models has every one.
        alias_of: The engine token this one is another name for, else None.
    """

    model_config = ConfigDict(frozen=True)

    capability: AIModelCapability
    engine: str
    provider: str
    default_model: str | None = None
    has_known_models: bool = True
    models: tuple[str, ...] = ()
    alias_of: str | None = None


class AICatalogSpeechFeatures(BaseModel):
    """
    What a text-to-speech model can do through this library. A voice client
    reports the same on `selected_model.capabilities`.

    Attributes:
        supports_audio_chunks: stream_audio_chunks() works with it.
        max_speakers: The most speakers one request can have, each with a
            voice. 1 means the model reads with one voice.
        supports_multi_speaker: dialogue_to_voice() works with it.
    """

    model_config = ConfigDict(frozen=True)

    supports_audio_chunks: bool = False
    max_speakers: int = 1

    @computed_field  # type: ignore[prop-decorator]
    @property
    def supports_multi_speaker(self) -> bool:
        """Whether one request can have more than one speaker."""
        # Normal return with whether the limit allows a second speaker.
        return self.max_speakers > 1


class AICatalogModelUse(BaseModel):
    """
    One capability of a model, and what it costs there.

    A model has two uses with the same capability when two engines bill it
    differently, as OpenAI's Decisions API does.

    Attributes:
        capability: What the model is used for.
        engines: The engine tokens that run it this way, aliases included.
        pricing: The full registry price, or None when the registry has none.
        speech: What the model can do when it reads text aloud. Set on every
            text_to_speech use, and None on the rest.
    """

    model_config = ConfigDict(frozen=True)

    capability: AIModelCapability
    engines: tuple[str, ...]
    pricing: AIModelPricing | None = None
    speech: AICatalogSpeechFeatures | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def purpose(self) -> str:
        """What the capability is for: the same sentence for every model."""
        # Normal return with the capability's sentence.
        return _DICT_CAPABILITY_PURPOSES[self.capability]

    @property
    def _token_rates(self) -> AITokenRates | None:
        """The base rates, when the model bills by the token."""
        if self.pricing is None or self.pricing.unit is not PricingUnit.TOKEN:
            # Early return: unpriced, or billed by another unit.
            return None
        # Normal return with the rates before any long-prompt tier.
        return self.pricing.token_rates

    @computed_field  # type: ignore[prop-decorator]
    @property
    def input_usd_per_1m_tokens(self) -> Decimal | None:
        """
        Base input price; None when unpriced or not billed by the token.

        For text to speech it is the text rate. A Realtime model's base input
        rate is for audio, and speech synthesis sends it text.
        """
        rates: AITokenRates | None = self._token_rates
        if rates is None:
            # Early return: unpriced, or billed by another unit.
            return None
        if self.capability is AIModelCapability.TEXT_TO_SPEECH:
            # Loop over the tiers to find a separate rate for text.
            for tier in self.pricing.tiers or []:
                if tier.label == "text" and tier.token_rates is not None:
                    # Early return with the text rate.
                    return tier.token_rates.input_per_1m
        # Normal return with the base input rate.
        return rates.input_per_1m

    @computed_field  # type: ignore[prop-decorator]
    @property
    def output_usd_per_1m_tokens(self) -> Decimal | None:
        """
        Base output price; None when unpriced, not billed by the token, or
        when the model has no output tokens (embeddings).
        """
        # Normal return with the base output rate, if any.
        return self._token_rates.output_per_1m if self._token_rates else None


class AICatalogModel(BaseModel):
    """
    One model of one provider.

    Attributes:
        provider: Who serves it, as on AICatalogEngine.
        model: Model id, as a request names it.
        status: active, deprecated, or retired. A model with no lifecycle
            record is active: no provider notice is recorded for it.
        sunset_date: The last day the provider serves it, or served it. A
            deprecated model can have a past date when the provider answers
            its name with a newer model. On an active model it is the
            earliest day the provider may withdraw it, not a planned one.
        recommended_replacement: The model to move to, when one is recorded.
        description: What the model is for or how good it is, for a person to
            read. Do not parse it: the wording changes between versions.
        description_source: Whether the description is quoted or this
            library's own.
        description_url: The page a quoted description comes from, else None.
            Usually the provider's. For older Claude models it is AWS's.
        uses: What it is used for, with the engines and price of each.
    """

    model_config = ConfigDict(frozen=True)

    provider: str
    model: str
    status: ModelLifecycleStatus = ModelLifecycleStatus.ACTIVE
    sunset_date: date | None = None
    recommended_replacement: str | None = None
    description: str = ""
    description_source: AIDescriptionSource = AIDescriptionSource.LIBRARY
    description_url: str | None = None
    uses: tuple[AICatalogModelUse, ...]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def capabilities(self) -> tuple[AIModelCapability, ...]:
        """Each capability once, in the order of `uses`."""
        # Normal return with the distinct capabilities.
        return tuple(dict.fromkeys(use.capability for use in self.uses))


class AIModelCatalog(BaseModel):
    """
    The whole catalog.

    Attributes:
        library_version: The ai-api-unified version that built it.
        engines: Every engine, by capability.
        models: Every model, retired ones included, by provider and id.
        descriptions_checked_on: The day the quoted descriptions were last
            compared with their pages.
    """

    model_config = ConfigDict(frozen=True)

    library_version: str
    engines: tuple[AICatalogEngine, ...]
    models: tuple[AICatalogModel, ...]
    descriptions_checked_on: date | None = None


@dataclass(frozen=True)
class _EngineEntry:
    """How one engine, or one group of aliases, appears in the catalog."""

    capability: AIModelCapability
    engine: str
    provider: str
    default_model: str | None = None
    models: tuple[str, ...] = ()
    # Models the engine no longer lists but the lifecycle registry still
    # tracks: retired ones, and older ones a caller may still name.
    unlisted_models: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    has_known_models: bool = True
    pricing_model_prefix: str = ""


# ── Models the registry tracks that no engine lists ─────────────────────────
# tests/test_model_catalog.py fails when a pricing registry entry is in
# neither an engine's list nor one of these.

_TUPLE_OPENAI_COMPLETIONS_UNLISTED: tuple[str, ...] = (
    "gpt-5.3-codex",
    "gpt-5.1",
    "gpt-5.1-codex-max",
    "gpt-5",
    "gpt-5-mini",
    "gpt-5-nano",
    "gpt-4.1-nano",
    "o4-mini",
)
_TUPLE_CLAUDE_COMPLETIONS_UNLISTED: tuple[str, ...] = (
    "claude-opus-4-5",
    "claude-opus-4-5-20251101",
    "claude-sonnet-4-5",
    "claude-opus-4-1",
    "claude-3-7-sonnet-20250219",
    "claude-3-5-haiku-20241022",
    "claude-3-opus-20240229",
)
_TUPLE_GEMINI_COMPLETIONS_UNLISTED: tuple[str, ...] = (
    "gemini-2.0-flash",
    "gemini-2.0-flash-001",
    "gemini-2.0-flash-lite",
    "gemini-2.0-flash-lite-001",
    "gemini-1.5-pro-002",
    "gemini-1.5-flash-002",
)
_TUPLE_BEDROCK_COMPLETIONS_UNLISTED: tuple[str, ...] = (
    "amazon.nova-premier-v1:0",
    "us.anthropic.claude-3-5-haiku-20241022-v1:0",
)
_TUPLE_OPENAI_IMAGES_UNLISTED: tuple[str, ...] = (
    "gpt-image-1.5",
    "gpt-image-1",
    "gpt-image-1-mini",
    "dall-e-3",
    "dall-e-2",
)
_TUPLE_GOOGLE_IMAGES_UNLISTED: tuple[str, ...] = (
    "gemini-3-pro-image-preview",
    "gemini-3.1-flash-image-preview",
    "imagen-4.0-generate-001",
    "imagen-4.0-ultra-generate-001",
    "imagen-4.0-fast-generate-001",
)
_TUPLE_GOOGLE_VIDEOS_UNLISTED: tuple[str, ...] = (
    "veo-3.1-generate-preview",
    "veo-3.1-fast-generate-preview",
    "veo-3.1-lite-generate-preview",
    "veo-3.0-generate-001",
    "veo-3.0-fast-generate-001",
    "veo-2.0-generate-001",
)
_TUPLE_NOVA_REEL_UNLISTED: tuple[str, ...] = ("amazon.nova-reel-v1:0",)
_TUPLE_NOVA_SONIC_UNLISTED: tuple[str, ...] = ("amazon.nova-sonic-v1:0",)
_TUPLE_ELEVENLABS_STT_UNLISTED: tuple[str, ...] = ("scribe_v1",)

# Every other name AiBedrockCompletions answers to. The token does not limit
# the model: each of these runs any Bedrock model, with the same default.
_TUPLE_BEDROCK_COMPLETIONS_ALIASES: tuple[str, ...] = (
    "nova",
    "anthropic",
    "llama",
    "mistral",
    "cohere",
    "ai21",
    "rerank",
    "canvas",
)


def _bedrock_classifies(str_model: str) -> bool:
    """Whether a Bedrock model has the structured output classifying needs."""
    # Normal return with the marker match the engine's capabilities use.
    return any(
        str_marker in str_model
        for str_marker in TUPLE_BEDROCK_STRUCTURED_OUTPUT_MODEL_MARKERS
    )


def _structured_output_classifier(
    completions: _EngineEntry,
    *,
    aliases: tuple[str, ...] = (),
    classifies: Callable[[str], bool] = lambda str_model: True,
) -> _EngineEntry:
    """
    The classification entry of a completions engine, which classifies
    through structured output with the same models at the same prices.

    Args:
        completions: The completions engine.
        aliases: Other tokens registered for the classifier.
        classifies: Whether a model supports structured output.
    """
    str_default: str | None = completions.default_model
    # Normal return with the models that can classify. A default that cannot
    # is reported as no default, since the classifier would refuse it.
    return _EngineEntry(
        capability=AIModelCapability.CLASSIFICATION,
        engine=completions.engine,
        provider=completions.provider,
        default_model=(
            str_default if str_default is not None and classifies(str_default) else None
        ),
        models=tuple(filter(classifies, completions.models)),
        unlisted_models=tuple(filter(classifies, completions.unlisted_models)),
        aliases=aliases,
        has_known_models=completions.has_known_models,
    )


_ENTRY_OPENAI: _EngineEntry = _EngineEntry(
    capability=AIModelCapability.COMPLETIONS,
    engine="openai",
    provider=PROVIDER_OPENAI,
    default_model=DEFAULT_OPENAI_COMPLETIONS_MODEL,
    models=TUPLE_OPENAI_COMPLETIONS_MODELS,
    unlisted_models=_TUPLE_OPENAI_COMPLETIONS_UNLISTED,
)
_ENTRY_OPENAI_RESPONSES: _EngineEntry = _EngineEntry(
    capability=AIModelCapability.COMPLETIONS,
    engine="openai-responses",
    provider=PROVIDER_OPENAI,
    default_model=DEFAULT_OPENAI_COMPLETIONS_MODEL,
    models=TUPLE_OPENAI_COMPLETIONS_MODELS,
    unlisted_models=_TUPLE_OPENAI_COMPLETIONS_UNLISTED,
)
_ENTRY_OPENAI_COMPATIBLE: _EngineEntry = _EngineEntry(
    capability=AIModelCapability.COMPLETIONS,
    engine="openai-compatible",
    provider=PROVIDER_OPENAI_COMPATIBLE,
    has_known_models=False,
)
_ENTRY_CLAUDE: _EngineEntry = _EngineEntry(
    capability=AIModelCapability.COMPLETIONS,
    engine="claude",
    provider=PROVIDER_ANTHROPIC,
    default_model=DEFAULT_CLAUDE_COMPLETIONS_MODEL,
    models=TUPLE_CLAUDE_COMPLETIONS_MODELS,
    unlisted_models=_TUPLE_CLAUDE_COMPLETIONS_UNLISTED,
)
_ENTRY_GEMINI: _EngineEntry = _EngineEntry(
    capability=AIModelCapability.COMPLETIONS,
    engine="google-gemini",
    provider=PROVIDER_GOOGLE,
    default_model=DEFAULT_GEMINI_COMPLETIONS_MODEL,
    models=tuple(GEMINI_MODEL_SPECS),
    unlisted_models=_TUPLE_GEMINI_COMPLETIONS_UNLISTED,
)
_ENTRY_BEDROCK: _EngineEntry = _EngineEntry(
    capability=AIModelCapability.COMPLETIONS,
    engine="bedrock",
    provider=PROVIDER_BEDROCK,
    default_model=DEFAULT_BEDROCK_COMPLETIONS_MODEL,
    models=TUPLE_BEDROCK_COMPLETIONS_MODELS,
    unlisted_models=_TUPLE_BEDROCK_COMPLETIONS_UNLISTED,
    aliases=_TUPLE_BEDROCK_COMPLETIONS_ALIASES,
)

_TUPLE_ENGINE_ENTRIES: tuple[_EngineEntry, ...] = (
    _ENTRY_OPENAI,
    _ENTRY_OPENAI_RESPONSES,
    _ENTRY_OPENAI_COMPATIBLE,
    _EngineEntry(
        # The model is the caller's own deployment name.
        capability=AIModelCapability.COMPLETIONS,
        engine="azure-openai",
        provider=PROVIDER_AZURE,
        has_known_models=False,
    ),
    _ENTRY_CLAUDE,
    _ENTRY_GEMINI,
    _ENTRY_BEDROCK,
    _EngineEntry(
        capability=AIModelCapability.CLASSIFICATION,
        engine="openai-decisions",
        provider=PROVIDER_OPENAI,
        default_model=DECISIONS_DEFAULT_MODEL,
        models=tuple(sorted(FROZENSET_DECISIONS_MODELS)),
        pricing_model_prefix=DECISIONS_PRICING_MODEL_PREFIX,
    ),
    _EngineEntry(
        capability=AIModelCapability.CLASSIFICATION,
        engine="google-gemini-decisions",
        provider=PROVIDER_GOOGLE,
        default_model=GEMINI_DECISIONS_DEFAULT_MODEL,
        models=tuple(sorted(FROZENSET_GEMINI_DECISIONS_MODELS)),
    ),
    _EngineEntry(
        capability=AIModelCapability.CLASSIFICATION,
        engine="jev",
        provider=PROVIDER_TYPESAFE,
        default_model=JEV_DEFAULT_MODEL,
        models=TUPLE_JEV_MODELS,
    ),
    _structured_output_classifier(_ENTRY_OPENAI),
    _structured_output_classifier(_ENTRY_OPENAI_RESPONSES),
    _structured_output_classifier(_ENTRY_OPENAI_COMPATIBLE),
    _structured_output_classifier(_ENTRY_CLAUDE),
    _structured_output_classifier(_ENTRY_GEMINI),
    _structured_output_classifier(
        _ENTRY_BEDROCK, aliases=("anthropic",), classifies=_bedrock_classifies
    ),
    _EngineEntry(
        capability=AIModelCapability.EMBEDDINGS,
        engine="openai",
        provider=PROVIDER_OPENAI,
        default_model=DEFAULT_OPENAI_EMBEDDINGS_MODEL,
        models=TUPLE_OPENAI_EMBEDDINGS_MODELS,
    ),
    _EngineEntry(
        capability=AIModelCapability.EMBEDDINGS,
        engine="google-gemini",
        provider=PROVIDER_GOOGLE,
        default_model=DEFAULT_GOOGLE_EMBEDDINGS_MODEL,
        models=TUPLE_GOOGLE_EMBEDDINGS_MODELS,
    ),
    _EngineEntry(
        capability=AIModelCapability.EMBEDDINGS,
        engine="titan",
        provider=PROVIDER_BEDROCK,
        default_model=DEFAULT_TITAN_EMBEDDINGS_MODEL,
        models=TUPLE_TITAN_EMBEDDINGS_MODELS,
    ),
    _EngineEntry(
        capability=AIModelCapability.EMBEDDINGS,
        engine="voyage",
        provider=PROVIDER_VOYAGE,
        default_model=DEFAULT_VOYAGE_EMBEDDINGS_MODEL,
        models=tuple(DICT_VOYAGE_MODEL_DIMENSIONS),
    ),
    _EngineEntry(
        capability=AIModelCapability.IMAGES,
        engine="openai",
        provider=PROVIDER_OPENAI,
        default_model=DEFAULT_OPENAI_IMAGES_MODEL,
        models=TUPLE_OPENAI_IMAGES_MODELS,
        unlisted_models=_TUPLE_OPENAI_IMAGES_UNLISTED,
    ),
    _EngineEntry(
        capability=AIModelCapability.IMAGES,
        engine="google-gemini",
        provider=PROVIDER_GOOGLE,
        default_model=DEFAULT_GOOGLE_IMAGES_MODEL,
        models=TUPLE_GOOGLE_IMAGES_MODELS,
        unlisted_models=_TUPLE_GOOGLE_IMAGES_UNLISTED,
    ),
    _EngineEntry(
        capability=AIModelCapability.IMAGES,
        engine="bedrock",
        provider=PROVIDER_BEDROCK,
        default_model=DEFAULT_NOVA_CANVAS_MODEL,
        models=(DEFAULT_NOVA_CANVAS_MODEL,),
        aliases=("nova", "nova-canvas"),
    ),
    _EngineEntry(
        capability=AIModelCapability.VIDEOS,
        engine="openai",
        provider=PROVIDER_OPENAI,
        default_model=DEFAULT_OPENAI_VIDEOS_MODEL,
        models=TUPLE_OPENAI_VIDEOS_MODELS,
    ),
    _EngineEntry(
        capability=AIModelCapability.VIDEOS,
        engine="google-gemini",
        provider=PROVIDER_GOOGLE,
        default_model=DEFAULT_GOOGLE_VIDEOS_MODEL,
        models=TUPLE_GOOGLE_VIDEOS_MODELS,
        unlisted_models=_TUPLE_GOOGLE_VIDEOS_UNLISTED,
    ),
    _EngineEntry(
        capability=AIModelCapability.VIDEOS,
        engine="bedrock",
        provider=PROVIDER_BEDROCK,
        default_model=DEFAULT_NOVA_REEL_MODEL,
        models=(DEFAULT_NOVA_REEL_MODEL,),
        unlisted_models=_TUPLE_NOVA_REEL_UNLISTED,
        aliases=("nova", "nova-reel"),
    ),
    _EngineEntry(
        capability=AIModelCapability.TEXT_TO_SPEECH,
        engine="openai",
        provider=PROVIDER_OPENAI,
        default_model=DEFAULT_OPENAI_TTS_MODEL,
        models=TUPLE_OPENAI_TTS_MODELS,
    ),
    _EngineEntry(
        capability=AIModelCapability.TEXT_TO_SPEECH,
        engine="google",
        provider=PROVIDER_GOOGLE,
        default_model=DEFAULT_GOOGLE_TTS_MODEL,
        models=TUPLE_GOOGLE_TTS_MODELS,
    ),
    _EngineEntry(
        capability=AIModelCapability.TEXT_TO_SPEECH,
        engine="azure",
        provider=PROVIDER_AZURE,
        default_model=DEFAULT_AZURE_TTS_MODEL,
        models=TUPLE_AZURE_TTS_MODELS,
    ),
    _EngineEntry(
        capability=AIModelCapability.TEXT_TO_SPEECH,
        engine="elevenlabs",
        provider=PROVIDER_ELEVENLABS,
        default_model=DEFAULT_ELEVENLABS_TTS_MODEL,
        models=TUPLE_ELEVENLABS_TTS_MODELS,
    ),
    _EngineEntry(
        capability=AIModelCapability.SPEECH_TO_TEXT,
        engine="openai",
        provider=PROVIDER_OPENAI,
        default_model=DEFAULT_OPENAI_STT_MODEL,
        models=(DEFAULT_OPENAI_STT_MODEL,),
    ),
    _EngineEntry(
        capability=AIModelCapability.SPEECH_TO_TEXT,
        engine="google",
        provider=PROVIDER_GOOGLE,
        default_model=DEFAULT_GEMINI_STT_MODEL,
        models=(DEFAULT_GEMINI_STT_MODEL, GOOGLE_CLOUD_STT_MODEL),
    ),
    # The ElevenLabs voice client transcribes with scribe_v2.
    # speech_to_text_with_fallback does not take this engine.
    _EngineEntry(
        capability=AIModelCapability.SPEECH_TO_TEXT,
        engine="elevenlabs",
        provider=PROVIDER_ELEVENLABS,
        default_model=DEFAULT_ELEVENLABS_STT_MODEL,
        models=(DEFAULT_ELEVENLABS_STT_MODEL,),
        unlisted_models=_TUPLE_ELEVENLABS_STT_UNLISTED,
    ),
    _EngineEntry(
        capability=AIModelCapability.SPEECH_TO_SPEECH,
        engine="openai-realtime",
        provider=PROVIDER_OPENAI,
        default_model=DEFAULT_OPENAI_REALTIME_MODEL,
        models=TUPLE_OPENAI_REALTIME_MODELS,
    ),
    _EngineEntry(
        capability=AIModelCapability.SPEECH_TO_SPEECH,
        engine="nova-sonic",
        provider=PROVIDER_BEDROCK,
        default_model=DEFAULT_NOVA_SONIC_MODEL,
        models=TUPLE_NOVA_SONIC_MODELS,
        unlisted_models=_TUPLE_NOVA_SONIC_UNLISTED,
    ),
)


def _catalog_engines() -> tuple[AICatalogEngine, ...]:
    """Every engine token, each alias right after the engine it names."""
    list_engines: list[AICatalogEngine] = []
    # Loop over the entries so each token, alias or not, gets its own row.
    for entry in _TUPLE_ENGINE_ENTRIES:
        for str_engine in (entry.engine, *entry.aliases):
            list_engines.append(
                AICatalogEngine(
                    capability=entry.capability,
                    engine=str_engine,
                    provider=entry.provider,
                    default_model=entry.default_model,
                    has_known_models=entry.has_known_models,
                    models=entry.models,
                    alias_of=None if str_engine == entry.engine else entry.engine,
                )
            )
    # Normal return with one row per capability and token.
    return tuple(list_engines)


def _speech_features(str_model: str) -> AICatalogSpeechFeatures:
    """What one text-to-speech model can do."""
    # Normal return with the features engine_models.py records for it.
    return AICatalogSpeechFeatures(
        supports_audio_chunks=str_model in FROZENSET_AUDIO_CHUNK_TTS_MODELS,
        max_speakers=DICT_TTS_MAX_SPEAKERS.get(str_model, 1),
    )


def _catalog_models() -> tuple[AICatalogModel, ...]:
    """Every model, with the uses of all its engines gathered."""
    # (provider, model) -> (capability, pricing key) -> engine tokens.
    dict_uses: dict[tuple[str, str], dict[tuple[AIModelCapability, str], list[str]]] = (
        {}
    )
    # Loop over the entries to gather each model's engines, grouped by
    # capability and price.
    for entry in _TUPLE_ENGINE_ENTRIES:
        for str_model in (*entry.models, *entry.unlisted_models):
            dict_uses.setdefault((entry.provider, str_model), {}).setdefault(
                (entry.capability, f"{entry.pricing_model_prefix}{str_model}"), []
            ).extend((entry.engine, *entry.aliases))

    list_models: list[AICatalogModel] = []
    # Loop over the gathered models to join each to its registry record.
    for (str_provider, str_model), dict_model_uses in sorted(dict_uses.items()):
        info: AIModelInfo | None = get_model_info(str_provider, str_model)
        list_uses: list[AICatalogModelUse] = []
        for (capability, str_pricing_key), list_engines in dict_model_uses.items():
            priced: AIModelInfo | None = get_model_info(str_provider, str_pricing_key)
            list_uses.append(
                AICatalogModelUse(
                    capability=capability,
                    engines=tuple(list_engines),
                    pricing=priced.pricing if priced is not None else None,
                    speech=(
                        _speech_features(str_model)
                        if capability is AIModelCapability.TEXT_TO_SPEECH
                        else None
                    ),
                )
            )
        published: PublishedDescription | None = get_published_description(
            str_provider, str_model
        )
        list_models.append(
            AICatalogModel(
                provider=str_provider,
                model=str_model,
                status=info.status if info is not None else ModelLifecycleStatus.ACTIVE,
                sunset_date=info.sunset_date if info is not None else None,
                recommended_replacement=(
                    info.recommended_replacement if info is not None else None
                ),
                description=(
                    published.text if published is not None else list_uses[0].purpose
                ),
                description_source=(
                    AIDescriptionSource.PUBLISHED
                    if published is not None
                    else AIDescriptionSource.LIBRARY
                ),
                description_url=published.url if published is not None else None,
                uses=tuple(list_uses),
            )
        )
    # Normal return with the models in provider and id order.
    return tuple(list_models)


def get_model_catalog() -> AIModelCatalog:
    """
    Every engine and model this library version supports.

    Needs no credentials, installed extras, or network. `model_dump_json()`
    on the result writes prices as strings, so no rate is rounded.

    Returns:
        The catalog, retired models included.
    """
    # Normal return with the catalog, built from data on each call.
    return AIModelCatalog(
        library_version=__version__,
        engines=_catalog_engines(),
        models=_catalog_models(),
        descriptions_checked_on=DATE_DESCRIPTIONS_CHECKED,
    )
