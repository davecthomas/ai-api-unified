# src/ai_api_unified/voice/ai_voice_base.py
from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from io import BytesIO
from itertools import islice
import logging
from pathlib import Path
import re
import struct
from types import MappingProxyType
import uuid
from time import sleep
from typing import Any, ClassVar, TypeVar

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, computed_field
from ai_api_unified.ai_provider_exceptions import (
    AiProviderCapabilityUnsupportedError,
    AiProviderConfigurationError,
)
from ai_api_unified.middleware.observability import (
    AiApiObservabilityMiddleware,
    get_observability_middleware,
)
from ai_api_unified.middleware.observability_runtime import (
    AiApiCallContextModel,
    AiApiCallResultSummaryModel,
    OBSERVABILITY_DIRECTION_INPUT,
    ObservabilityMetadataValue,
    TOKEN_COUNT_SOURCE_NONE,
    execute_observed_call,
    execute_observed_streaming_call,
    get_observability_context,
    push_observability_tags,
    reset_observability_context,
    resolve_originating_caller,
)
from ai_api_unified.middleware.request_cost import (
    AIRequestCostReport,
    JoinedRequestCostScope,
    RequestCostScope,
    note_billed_answers,
    request_cost_scope,
)
from ai_api_unified.pricing.model_pricing import AIModelPricing
from ai_api_unified.pricing.pricing_registry import (
    enforce_model_lifecycle,
    get_model_pricing,
)
from ai_api_unified.util._lazy_pydub import AudioSegment, play

from .ai_speech_to_text import CAPABILITY_SPEECH_TO_TEXT, OPERATION_SPEECH_TO_TEXT
from .audio_models import AudioFormat
from .speech_answer import (
    SpeechAnswer,
    current_speech_answer,
    note_reported_cost,
    speech_answer_scope,
)
from ..util.log_safety import describe_exception
from ..util.utils import is_hex_enabled

_LOGGER: logging.Logger = logging.getLogger(__name__)

# What a voice call returns: audio, or a transcript.
VoiceCallReturnType = TypeVar("VoiceCallReturnType", bytes, str)


class SpeechModelRefusedError(AiProviderConfigurationError):
    """
    The engine has no such speech model, or the model is retired. It sets a
    wrong model apart from other configuration problems, so AIVoiceFactory can
    tell a caller's mistake from the deployment's.
    """


# ──────────────────────────────────────────────────────────────────────────────
# Selected-voice container
# ──────────────────────────────────────────────────────────────────────────────
class AIVoiceSelectionBase(BaseModel):
    """Container describing a single vendor voice selection."""

    voice_id: str = Field(..., description="Vendor-specific voice identifier")
    voice_name: str = Field(..., description="Human readable name")
    language: str = Field(
        default="en", description="Primary language code, e.g. 'en' for English"
    )
    accent: str | None = Field(default=None, description="Accent descriptor")
    locale: str = Field(default="en-US", description="Locale code for the voice")
    gender: str | None = Field(
        default=None,
        description="Gender of the voice, e.g. 'male', 'female', 'neutral'",
    )

    model_config: ConfigDict = ConfigDict(frozen=True, extra="forbid")

    def as_tuple(self) -> tuple[str, str]:
        """Return ``(voice_id, voice_name)`` for convenience."""
        return self.voice_id, self.voice_name

    def __repr__(self) -> str:  # noqa: D401
        vid, vname = self.as_tuple()
        return (
            "AIVoiceSelectionBase("
            f"voice_id={vid!r}, voice_name={vname!r}, language={self.language!r}, "
            f"accent={self.accent!r}, locale={self.locale!r})"
        )


class AIVoiceDialogueTurn(BaseModel):
    """
    One thing one speaker says in a dialogue.

    Attributes:
        speaker: The speaker's name, a key of the call's `speaker_voices`.
            It is not read aloud.
        text: What the speaker says.
        style: How to say it, such as "calm, amused". It is not read aloud.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    speaker: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    style: str | None = None


class AIVoiceCapabilities(BaseModel):
    supports_ssml: bool = Field(
        False, description="Whether the TTS implementation supports SSML."
    )
    supports_streaming: bool = Field(
        False,
        description="Whether stream_audio() asks the provider for a stream. It "
        "still returns the audio whole; see supports_audio_chunks.",
    )
    audio_chunk_format: AudioFormat | None = Field(
        default=None,
        description="Format of the audio stream_audio_chunks() yields; None "
        "when the model does not support it.",
    )
    max_speakers: int = Field(
        default=1,
        ge=1,
        description="The most speakers one request can have, each with a voice.",
    )
    supports_speech_to_text: bool = Field(
        False, description="Whether the TTS implementation supports built-in STT."
    )

    # ───── Additional capabilities ─────
    supported_languages: list[str] = Field(
        default_factory=list,
        description="List of language codes supported by the vendor.",
    )
    supported_locales: list[str] = Field(
        default_factory=list,
        description="List of locale codes supported by the vendor.",
    )
    supported_audio_formats: list[AudioFormat] = Field(
        default_factory=list, description="See AudioFormat"
    )
    supports_custom_voice: bool = Field(
        False, description="Whether you can train or clone custom voices."
    )
    supports_emotion_control: bool = Field(
        False, description="Whether you can tweak emotion/style markers."
    )
    supports_prosody_settings: bool = Field(
        False, description="Tune pitch/rate/volume via API parameters."
    )
    supports_viseme_events: bool = Field(
        False, description="Emit viseme (lip-sync) timing data."
    )
    supports_word_timestamps: bool = Field(
        False, description="Return word-level time offsets in the audio."
    )
    supports_batch_synthesis: bool = Field(
        False, description="Asynchronous long-form (batch) TTS for audiobooks, etc."
    )
    supports_pronunciation_lexicon: bool = Field(
        False, description="Upload or reference custom lexicons for pronunciation."
    )
    supports_audio_profiles: bool = Field(
        False,
        description="Vendor-provided audio profiles (e.g. telephone vs headphone).",
    )
    min_speaking_rate: float | None = Field(
        default=None,
        description="Lowest speaking‑rate multiplier supported; None when the "
        "model ignores the rate.",
    )
    max_speaking_rate: float | None = Field(
        default=None,
        description="Highest speaking‑rate multiplier supported; None when the "
        "model ignores the rate.",
    )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def supports_audio_chunks(self) -> bool:
        """Whether stream_audio_chunks() works with the model."""
        # Normal return: a model that yields chunks has a format for them.
        return self.audio_chunk_format is not None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def supports_multi_speaker(self) -> bool:
        """Whether dialogue_to_voice() works with the model."""
        # Normal return with whether the limit allows a second speaker.
        return self.max_speakers > 1


class AIVoiceModelBase(BaseModel):
    """A structured container for an AI model's details and capabilities.
    a list of these is kept in the AIVoiceBase subclass instance."""

    name: str = Field(..., description="The unique identifier or name of the model.")
    display_name: str | None = Field(
        default=None, description="A human-friendly name for the model."
    )
    description: str | None = Field(
        default=None,
        description="A brief description of the model's purpose or strengths.",
    )
    capabilities: AIVoiceCapabilities = Field(
        default_factory=AIVoiceCapabilities,
        description="The specific capabilities of this model.",
    )
    is_default: bool = Field(
        default=False, description="Whether this is the default model for the vendor."
    )


@dataclass(frozen=True)
class AiApiObservedTtsResultModel:
    """
    Stores one TTS-provider result alongside metadata needed for observability emission.

    Args:
        return_value: Caller-facing audio bytes produced by the provider path.
        output_audio_byte_count: Total number of bytes returned to the caller.
        dict_metadata: Additional scalar metadata derived from the provider path.

    Returns:
        Immutable container used to build metadata-only observability output summaries.
    """

    return_value: bytes
    output_audio_byte_count: int
    dict_metadata: Mapping[str, ObservabilityMetadataValue] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        """
        Freezes caller-supplied metadata so the observed TTS result remains effectively immutable.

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


# ──────────────────────────────────────────────────────────────────────────────
# Vendor-agnostic TTS interface
# ──────────────────────────────────────────────────────────────────────────────
class AIVoiceBase(BaseModel, ABC):
    """Vendor-agnostic AI Voice interface."""

    OBSERVABILITY_CAPABILITY_TTS: ClassVar[str] = "tts"
    PROVIDER_VENDOR_OPENAI: ClassVar[str] = "openai"
    PROVIDER_VENDOR_GOOGLE: ClassVar[str] = "google"
    PROVIDER_VENDOR_AZURE: ClassVar[str] = "azure"
    PROVIDER_VENDOR_ELEVENLABS: ClassVar[str] = "elevenlabs"
    PROVIDER_ENGINE_GOOGLE_GEMINI: ClassVar[str] = "google-gemini"
    MIN_SPEED: ClassVar[float] = 0.5
    MAX_SPEED: ClassVar[float] = 2.0
    _MP3_SAMPLE_RATE_HZ: ClassVar[int] = 24_000
    _OGG_SAMPLE_RATE_HZ: ClassVar[int] = 24_000
    _LINEAR16_SAMPLE_RATE_HZ: ClassVar[int] = 48_000
    _MULAW_SAMPLE_RATE_HZ: ClassVar[int] = 8_000
    _RAW_SAMPLE_RATE_HZ: ClassVar[int] = 48_000
    _RAW_SAMPLE_WIDTH_BYTES: ClassVar[int] = 2
    _RAW_CHANNELS: ClassVar[int] = 1
    _DEFAULT_AUDIO_FORMAT_KEY: ClassVar[str] = "wav_linear16_48000"
    _PROMPT_SEPARATOR: ClassVar[str] = "\n\n"
    _WAV_HEADER_PREFIX: ClassVar[bytes] = b"RIFF"
    _FORMAT_WAV: ClassVar[str] = "wav"
    _FORMAT_MP3: ClassVar[str] = "mp3"
    _FORMAT_OGG: ClassVar[str] = "ogg"
    _OGG_OPUS_CODEC: ClassVar[str] = "libopus"
    _PCM_MULAW_CODEC: ClassVar[str] = "pcm_mulaw"
    _MP3_TARGET_BITRATE: ClassVar[str] = "64k"
    _OPUS_TARGET_BITRATE: ClassVar[str] = "64k"
    _MULAW_AUDIO_KEY: ClassVar[str] = "mulaw_8000"
    _DEFAULT_TAIL_SILENCE_MS: ClassVar[int] = (
        100  # We force 1/10th of a second of silence at the end of TTS audio to prevent abrupt cutoffs.
    )
    _TAIL_SILENCE_THRESHOLD_DBFS: ClassVar[float] = -45.0

    engine: str = Field(
        default="",
        description="Name of the TTS engine, e.g. 'elevenlabs', 'google', etc.",
    )
    # ─── required class overrides ───
    client: AIVoiceBase = Field(
        default=None, description="Vendor-specific client instance."
    )
    list_output_formats: list[AudioFormat] = Field(
        default_factory=list,
        description="Supported audio output formats (must override in subclass).",
    )
    default_audio_format: AudioFormat | None = Field(
        default=None,
        description="Default audio output format (must override in subclass).",
    )
    common_vendor_capabilities: AIVoiceCapabilities = Field(
        default_factory=AIVoiceCapabilities,
        description="Capabilities of the TTS implementation.",
    )

    list_models_capabilities: list[AIVoiceModelBase] | None = Field(
        default=None,
        description="A list of available models and their specific capabilities.",
    )
    dict_model_prices: dict[str, float] | None = Field(
        default=None,
        description="Mapping of model keys to their prices (optional)",
    )
    default_model_id: str = Field(default="", description="Default TTS model ID.")
    selected_model: AIVoiceModelBase | None = Field(default=None)
    selected_voice: AIVoiceSelectionBase | None = Field(default=None)

    #: cached list of every vendor voice
    list_available_voices: list[AIVoiceSelectionBase] = Field(default_factory=list)
    _observability_middleware: AiApiObservabilityMiddleware | None = PrivateAttr(
        default=None
    )
    # config_id / config_version / service the factory stamps; every call
    # carries them as tags.
    _dict_config_tags: dict[str, str] = PrivateAttr(default_factory=dict)
    # Raises when models.json denies a model; the factory sets it, and every
    # call applies it to the model it is about to use.
    _callable_require_model: Callable[[str], None] | None = PrivateAttr(default=None)
    _last_request_cost: AIRequestCostReport | None = PrivateAttr(default=None)
    # Non-secret label of the per-call credentials the factory built this
    # client with (ai_credentials.py), or None for the process's own.
    credential_id: str | None = None

    # Pydantic V2 config
    model_config = {"arbitrary_types_allowed": True}

    def set_config_identity(
        self,
        config_id: str | None,
        config_version: str | None = None,
        service: str | None = None,
        environment: str | None = None,
    ) -> None:
        """
        Records the configuration that built this client; every call carries
        them as the `config_id`, `config_version`, `service`, and
        `config_env` tags.
        """
        dict_tags: dict[str, str] = {}
        if service:
            dict_tags["service"] = service
        if environment:
            dict_tags["config_env"] = environment
        if config_id:
            dict_tags["config_id"] = config_id
        if config_version:
            dict_tags["config_version"] = config_version
        self._dict_config_tags = dict_tags
        # Normal return after recording the identity.
        return None

    def set_model_policy(self, callable_require_model: Callable[[str], None]) -> None:
        """
        Records the models.json check each call makes. It takes a model name
        and raises when the model is denied.
        """
        self._callable_require_model = callable_require_model
        # Normal return after recording the check.
        return None

    def _require_model_allowed(self, str_model: str) -> None:
        """Raises AiModelDeniedError when models.json denies the model."""
        if self._callable_require_model is not None:
            self._callable_require_model(str_model)
        # Normal return: permitted, or a client no factory built.
        return None

    @property
    def config_id(self) -> str | None:
        """Hash of the configuration that built this client, if any."""
        # Normal return with the stamped id.
        return self._dict_config_tags.get("config_id")

    def _get_observability_middleware(self) -> AiApiObservabilityMiddleware:
        """
        Returns the effective observability middleware instance for this voice client.

        Args:
            None

        Returns:
            Effective observability middleware instance, lazily initialized when first needed.
        """
        if self._observability_middleware is None:
            self._observability_middleware = get_observability_middleware()
        # Normal return with the lazily initialized observability middleware instance.
        return self._observability_middleware

    def _build_observability_call_context(
        self,
        *,
        operation: str,
        dict_metadata: dict[str, ObservabilityMetadataValue] | None = None,
        legacy_caller_id: str | None = None,
        capability: str | None = None,
        model_name: str | None = None,
    ) -> AiApiCallContextModel:
        """
        Builds the immutable shared call-context object for one voice provider call sequence.

        Args:
            operation: Public operation name such as `text_to_voice` or `stream_audio`.
            dict_metadata: Optional scalar metadata describing the request side of the call.
            legacy_caller_id: Optional explicit legacy caller hint overriding the provider default.
            capability: Capability of the call; None means speech synthesis.
            model_name: Model of the call; None means the client's speech model.

        Returns:
            AiApiCallContextModel containing shared metadata for input, output, and error events.
        """
        observability_context = get_observability_context()
        effective_legacy_caller_id: str | None = (
            legacy_caller_id
            if legacy_caller_id is not None
            else self._resolve_legacy_caller_id()
        )
        resolved_caller_id, caller_id_source = resolve_originating_caller(
            legacy_caller_id=effective_legacy_caller_id
        )
        dict_context_metadata: dict[str, ObservabilityMetadataValue] = dict(
            dict_metadata or {}
        )
        if observability_context.session_id is not None:
            dict_context_metadata["session_id"] = observability_context.session_id
        if observability_context.workflow_id is not None:
            dict_context_metadata["workflow_id"] = observability_context.workflow_id
        model_name = model_name or self._resolve_observability_model_name()
        ai_api_call_context: AiApiCallContextModel = AiApiCallContextModel(
            call_id=str(uuid.uuid4()),
            event_time_utc=self._get_observability_event_time_utc(),
            capability=capability or self.OBSERVABILITY_CAPABILITY_TTS,
            operation=operation,
            provider_vendor=self._resolve_observability_provider_vendor(),
            provider_engine=self._resolve_observability_provider_engine(),
            model_name=model_name,
            model_version=model_name,
            direction=OBSERVABILITY_DIRECTION_INPUT,
            originating_caller_id=resolved_caller_id,
            originating_caller_id_source=caller_id_source,
            dict_metadata=dict_context_metadata,
            dict_tags=observability_context.tags,
        )
        # Normal return with immutable voice provider call metadata.
        return ai_api_call_context

    @property
    def last_request_cost(self) -> AIRequestCostReport | None:
        """
        Cost record of the last call this client made on its own: speech
        synthesis or speech-to-text. None before the first call, and
        unchanged by a call made inside a caller's `request_cost_scope()`,
        which owns that record instead.
        """
        # Normal return with the stored record.
        return self._last_request_cost

    def _execute_voice_call_with_observability(
        self,
        *,
        operation: str,
        dict_input_metadata: dict[str, ObservabilityMetadataValue] | None,
        callable_execute: Callable[[], bytes],
        callable_build_result_summary: Callable[
            [bytes, float], AiApiCallResultSummaryModel
        ],
        legacy_caller_id: str | None = None,
    ) -> bytes:
        """
        Runs one speech synthesis call: checks the model is allowed, records
        the call and its cost, and raises provider failures typed.

        Args:
            operation: Public operation name such as `text_to_voice` or `stream_audio`.
            dict_input_metadata: Optional scalar request metadata safe for input-event logs.
            callable_execute: Zero-argument callable that performs the provider call.
            callable_build_result_summary: Callable that summarizes provider output and elapsed time.
            legacy_caller_id: Optional explicit legacy caller hint supplied by existing config.

        Returns:
            Original provider byte payload from `callable_execute`.

        Raises:
            AiModelDeniedError: models.json denies the selected model.
        """
        self._require_model_allowed(self.model_name)
        with speech_answer_scope() as answer:

            def _execute() -> bytes:
                try:
                    # Normal return with the provider's audio.
                    return self._execute_with_typed_errors(callable_execute)
                except Exception as exception:
                    answer.on_failure(exception)
                    raise

            # Normal return with the original provider byte payload.
            return self._execute_recorded_call(
                operation=operation,
                callable_build_call_context=lambda: self._build_observability_call_context(
                    operation=operation,
                    dict_metadata=dict_input_metadata,
                    legacy_caller_id=legacy_caller_id,
                ),
                callable_execute=_execute,
                callable_build_result_summary=lambda bytes_audio, provider_elapsed_ms: answer.on_summary(
                    callable_build_result_summary(bytes_audio, provider_elapsed_ms)
                ),
            )

    def _registry_pricing(self, str_model: str) -> AIModelPricing | None:
        """Today's price for one of this provider's models, if on record."""
        # Normal return with the pricing, or None.
        return get_model_pricing(
            self._resolve_observability_provider_vendor(), str_model
        )

    def _note_character_cost(self, dict_characters: Mapping[str, int]) -> None:
        """
        Notes that the provider bills this speech request, and its cost when
        the models are billed by the character.

        Args:
            dict_characters: The characters each model reads. One with no
                such price leaves the cost of the whole request unknown.
        """
        answer: SpeechAnswer = current_speech_answer()
        answer.billed = True
        usd_total: Decimal = Decimal(0)
        # Loop over the models to add up what each one reads.
        for str_model, int_characters in dict_characters.items():
            pricing: AIModelPricing | None = self._registry_pricing(str_model)
            usd_cost: Decimal | None = (
                pricing.compute_character_cost(int_characters) if pricing else None
            )
            if pricing is None or usd_cost is None:
                # Early return: a sum without this one would be too low.
                return None
            usd_total += usd_cost
            answer.cost_source = pricing.source
        answer.usd_cost = usd_total
        # Normal return after noting the cost.
        return None

    def _joined_audio(
        self, iterator_audio: Iterator[bytes], str_model: str, str_text: str
    ) -> bytes:
        """
        Reads a provider's audio to its end. The request is billed from the
        first piece on, though a later one may fail.
        """
        list_audio: list[bytes] = []
        # Loop over the pieces as they arrive.
        for bytes_piece in iterator_audio:
            if bytes_piece and not list_audio:
                self._note_character_cost({str_model: len(str_text)})
            list_audio.append(bytes_piece)
        # Normal return with the whole audio.
        return b"".join(list_audio)

    def _execute_transcription(
        self,
        *,
        audio_bytes: bytes,
        model_name: str,
        callable_execute: Callable[[Callable[[float | None], None]], str],
        callable_response_id: Callable[[], str | None] = lambda: None,
    ) -> str:
        """
        Runs one speech-to-text call and records it, priced by the length of
        the audio sent.

        Args:
            audio_bytes: The caller's audio; only its size is recorded.
            model_name: The transcription model, which is not the client's
                speech model.
            callable_execute: Performs the transcription. It may send several
                requests for long audio; they are one call on the record. It
                calls its argument after each answer with the seconds of
                audio billed, or None when unknown, so audio transcribed
                before a failure still counts as billed.
            callable_response_id: Reads the provider's id for the answer,
                once `callable_execute` has returned.

        Returns:
            The transcript. It is never recorded.
        """
        # The seconds of audio each answer was billed for.
        list_seconds: list[float | None] = []
        pricing: AIModelPricing | None = self._registry_pricing(model_name)

        def _usd_cost() -> Decimal | None:
            if pricing is None or not list_seconds or None in list_seconds:
                # Early return: no price, no answer, or an unknown length.
                return None
            # Normal return with the cost of the audio transcribed so far.
            return pricing.compute_audio_cost(sum(filter(None, list_seconds)))

        def _execute() -> str:
            try:
                # Normal return with the transcript.
                return callable_execute(list_seconds.append)
            except Exception as exception:
                usd_cost: Decimal | None = _usd_cost()
                if usd_cost is not None and pricing is not None:
                    note_reported_cost(exception, usd_cost, pricing.source)
                else:
                    note_billed_answers(exception, [None] * len(list_seconds))
                raise

        # Normal return with the provider's transcript.
        return self._execute_recorded_call(
            operation=OPERATION_SPEECH_TO_TEXT,
            callable_build_call_context=lambda: self._build_observability_call_context(
                operation=OPERATION_SPEECH_TO_TEXT,
                dict_metadata={"input_audio_byte_count": len(audio_bytes)},
                capability=CAPABILITY_SPEECH_TO_TEXT,
                model_name=model_name,
            ),
            callable_execute=_execute,
            callable_build_result_summary=lambda str_text, provider_elapsed_ms: AiApiCallResultSummaryModel(
                provider_elapsed_ms=provider_elapsed_ms,
                dict_metadata={"output_char_count": len(str_text)},
                provider_response_id=callable_response_id(),
                # Audio of no length is transcribed without a request.
                uncharged=None if list_seconds else True,
                provider_reported_usd_cost=_usd_cost(),
                provider_reported_cost_source=(
                    pricing.source
                    if pricing is not None and _usd_cost() is not None
                    else None
                ),
            ),
        )

    def _execute_recorded_call(
        self,
        *,
        operation: str,
        callable_build_call_context: Callable[[], AiApiCallContextModel],
        callable_execute: Callable[[], VoiceCallReturnType],
        callable_build_result_summary: Callable[
            [VoiceCallReturnType, float], AiApiCallResultSummaryModel
        ],
    ) -> VoiceCallReturnType:
        """
        Runs one provider call inside a request cost scope, opening the scope
        when the caller has none, and keeps the record as `last_request_cost`
        when this client opened it.
        """
        scope: RequestCostScope | JoinedRequestCostScope | None = None
        dict_identity: dict[str, str] = self._missing_config_tags()
        token: Any = push_observability_tags(dict_identity) if dict_identity else None
        try:
            with request_cost_scope(operation) as scope:
                result: VoiceCallReturnType = execute_observed_call(
                    observability_middleware=self._get_observability_middleware(),
                    callable_build_call_context=callable_build_call_context,
                    callable_execute=callable_execute,
                    callable_build_result_summary=callable_build_result_summary,
                )
                scope.mark_served()
        finally:
            if scope is not None and scope.bool_owner:
                self._last_request_cost = scope.report
            if token is not None:
                reset_observability_context(token)
        # Normal return with the provider's result.
        return result

    def _missing_config_tags(self) -> dict[str, str]:
        """This client's configuration tags that the caller has not set."""
        dict_current_tags: Mapping[str, str] = get_observability_context().tags
        # Normal return with the tags to add for one call.
        return {
            key: value
            for key, value in self._dict_config_tags.items()
            if key not in dict_current_tags
        }

    def _stream_recorded_call(
        self,
        *,
        operation: str,
        dict_input_metadata: dict[str, ObservabilityMetadataValue],
        audio_format: AudioFormat,
        callable_open_stream: Callable[[str], Iterator[bytes]],
    ) -> Iterator[bytes]:
        """
        Streaming twin of _execute_voice_call_with_observability: checks the
        model is allowed, yields the audio as it arrives, records the call and
        its cost once the stream ends or the caller stops, and raises provider
        failures typed.

        Args:
            operation: Public operation name such as `stream_audio_chunks`.
            dict_input_metadata: Scalar request metadata safe for event logs.
            audio_format: Format of the chunks.
            callable_open_stream: Opens the provider stream for the model it
                is given.

        Raises:
            AiModelDeniedError: models.json denies the selected model.
        """
        from ai_api_unified.ai_base import iterate_in_copied_context

        # The stream opens later, at its first chunk. It uses the model
        # checked here even if the caller selects another one before then.
        str_model: str = self.model_name
        self._require_model_allowed(str_model)
        # Normal return with the stream. Its cost scope and tags stay out of
        # the caller's context, so a call between chunks is its own request.
        return iterate_in_copied_context(
            lambda: self._recorded_stream(
                operation=operation,
                str_model=str_model,
                dict_input_metadata=dict_input_metadata,
                audio_format=audio_format,
                callable_open_stream=lambda: callable_open_stream(str_model),
            )
        )

    def _recorded_stream(
        self,
        *,
        operation: str,
        str_model: str,
        dict_input_metadata: dict[str, ObservabilityMetadataValue],
        audio_format: AudioFormat,
        callable_open_stream: Callable[[], Iterator[bytes]],
    ) -> Iterator[bytes]:
        """The generator behind _stream_recorded_call."""
        int_chunk_count: int = 0
        int_byte_count: int = 0
        bool_completed: bool = False

        def _open() -> Iterator[bytes]:
            nonlocal int_chunk_count, int_byte_count, bool_completed
            try:
                # Closed here, so a caller who stops early ends the request.
                with closing(callable_open_stream()) as iterator_audio:
                    # Loop over the provider's audio as it arrives.
                    for bytes_chunk in iterator_audio:
                        int_chunk_count += 1
                        int_byte_count += len(bytes_chunk)
                        yield bytes_chunk
            except Exception as exception:
                raised: Exception = self._typed_provider_error(exception)
                if int_chunk_count:
                    # The provider bills the audio it sent before failing.
                    note_billed_answers(raised, [None])
                answer.on_failure(raised)
                if raised is exception:
                    raise
                raise raised from exception
            bool_completed = True

        def _build_call_context() -> AiApiCallContextModel:
            token: Any = push_observability_tags(self._missing_config_tags())
            try:
                # Normal return with a context that names the configuration.
                return self._build_observability_call_context(
                    operation=operation,
                    dict_metadata=dict_input_metadata,
                    model_name=str_model,
                )
            finally:
                reset_observability_context(token)

        def _summarize(provider_elapsed_ms: float) -> AiApiCallResultSummaryModel:
            # Normal return with the counts of what reached the caller.
            return answer.on_summary(
                self._build_tts_observability_result_summary(
                    observed_result=AiApiObservedTtsResultModel(
                        return_value=b"",
                        output_audio_byte_count=int_byte_count,
                        dict_metadata={
                            "output_audio_format": audio_format.key,
                            "stream_chunk_count": int_chunk_count,
                            "stream_completed": bool_completed,
                        },
                    ),
                    provider_elapsed_ms=provider_elapsed_ms,
                ),
                bool_completed=bool_completed,
            )

        scope: RequestCostScope | JoinedRequestCostScope | None = None
        try:
            with (
                speech_answer_scope() as answer,
                request_cost_scope(
                    operation, dict_default_tags=self._dict_config_tags
                ) as scope,
            ):
                # Closed inside the scope, so a call the caller cuts short is
                # recorded in this request's report.
                with closing(
                    execute_observed_streaming_call(
                        observability_middleware=self._get_observability_middleware(),
                        callable_build_call_context=_build_call_context,
                        callable_open_stream=_open,
                        callable_build_result_summary=_summarize,
                    )
                ) as iterator_observed:
                    yield from iterator_observed
                scope.mark_served()
        finally:
            if scope is not None and scope.bool_owner:
                self._last_request_cost = scope.report

    def _typed_provider_error(self, exception: Exception) -> Exception:
        """
        The AiProviderRequestError for a provider failure, with its status
        and fallback reason, or the exception itself when it did not come
        from a provider SDK; see ai_provider_error_mapping.py.
        """
        from ai_api_unified.ai_provider_error_mapping import map_provider_exception

        # Normal return with the typed error, when there is one.
        return (
            map_provider_exception(
                exception,
                provider_engine=self._resolve_observability_provider_engine(),
            )
            or exception
        )

    def _execute_with_typed_errors(
        self, callable_execute: Callable[[], bytes]
    ) -> bytes:
        """
        Runs one voice provider call so an SDK failure raises
        AiProviderRequestError with its status and fallback reason.
        """
        try:
            # Normal return with the provider's audio.
            return callable_execute()
        except Exception as exception:
            typed: Exception = self._typed_provider_error(exception)
            if typed is exception:
                raise
            raise typed from exception

    def _build_tts_observability_input_metadata(
        self,
        *,
        text_to_convert: str,
        voice: AIVoiceSelectionBase | None,
        audio_format: AudioFormat | None,
        speaking_rate: float,
        use_ssml: bool,
        bool_is_streaming: bool,
        emotion_prompt: str | None = None,
    ) -> dict[str, ObservabilityMetadataValue]:
        """
        Builds metadata-only input fields for one TTS provider call.

        Args:
            text_to_convert: Sanitized text that will be synthesized by the provider.
            voice: Resolved voice selection used for the provider call when known.
            audio_format: Resolved caller-facing audio format when known.
            speaking_rate: Requested speaking-rate multiplier supplied to the provider path.
            use_ssml: True when the provider call uses SSML input.
            bool_is_streaming: True when the public API surface is the streaming variant.
            emotion_prompt: Optional emotion or style prompt supplied by the caller.

        Returns:
            Dictionary of metadata-only input fields safe for observability logging.
        """
        dict_input_metadata: dict[str, ObservabilityMetadataValue] = {
            "input_text_char_count": len(text_to_convert),
            "streaming_mode": bool_is_streaming,
            "speaking_rate": speaking_rate,
            "use_ssml": use_ssml,
        }
        if voice is not None:
            dict_input_metadata["voice_id"] = voice.voice_id
            dict_input_metadata["voice_name"] = voice.voice_name
            dict_input_metadata["voice_locale"] = voice.locale
        if audio_format is not None:
            dict_input_metadata["requested_audio_format"] = audio_format.key
            dict_input_metadata["requested_audio_extension"] = (
                audio_format.file_extension
            )
        if emotion_prompt is not None and emotion_prompt.strip() != "":
            dict_input_metadata["emotion_prompt_char_count"] = len(
                emotion_prompt.strip()
            )
        # Normal return with TTS input metadata only.
        return dict_input_metadata

    def _build_tts_observability_result_summary(
        self,
        *,
        observed_result: AiApiObservedTtsResultModel,
        provider_elapsed_ms: float,
    ) -> AiApiCallResultSummaryModel:
        """
        Builds metadata-only output fields for one observed TTS provider result.

        Args:
            observed_result: Raw provider result container returned by the wrapped call.
            provider_elapsed_ms: Measured elapsed milliseconds for the wrapped provider path.

        Returns:
            AiApiCallResultSummaryModel containing output metadata safe for observability logging.
        """
        call_result_summary: AiApiCallResultSummaryModel = AiApiCallResultSummaryModel(
            provider_elapsed_ms=provider_elapsed_ms,
            input_token_count=None,
            input_token_count_source=TOKEN_COUNT_SOURCE_NONE,
            output_token_count=None,
            output_token_count_source=TOKEN_COUNT_SOURCE_NONE,
            provider_prompt_tokens=None,
            provider_completion_tokens=None,
            provider_total_tokens=None,
            finish_reason=None,
            dict_metadata={
                "output_audio_byte_count": observed_result.output_audio_byte_count,
                **observed_result.dict_metadata,
            },
        )
        # Normal return with TTS output summary metadata derived from the provider result.
        return call_result_summary

    def _get_observability_event_time_utc(self) -> datetime:
        """
        Returns the UTC timestamp used when building shared observability call-context objects.

        Args:
            None

        Returns:
            Current UTC datetime object used for the input-side call-context event time.
        """
        event_time_utc: datetime = datetime.now(timezone.utc)
        # Normal return with the current UTC event timestamp.
        return event_time_utc

    def _resolve_observability_model_name(self) -> str | None:
        """
        Resolves a best-effort model identifier from the configured voice client state.

        Args:
            None

        Returns:
            Best-effort model identifier string, or None when the client does not expose one.
        """
        if self.selected_model is not None:
            # Early return with the actively selected voice model identifier.
            return self.selected_model.name
        if self.default_model_id.strip() != "":
            # Early return with the configured default voice model identifier.
            return self.default_model_id
        # Early return because no voice model identifier is currently available.
        return None

    def _resolve_legacy_caller_id(self) -> str | None:
        """
        Resolves the vendor-configured legacy caller identifier for observability attribution.

        Voice providers are pydantic models, so a vendor base class listed after
        `AIVoiceBase` in the MRO never has its `__init__` run and never gets to
        assign attributes such as `user`. Providers therefore override this hook
        instead of reading vendor state directly at the call site.

        Args:
            None

        Returns:
            Vendor-configured legacy caller identifier, or None when the vendor has no such setting.
        """
        # Normal return because the vendor exposes no legacy caller identifier by default.
        return None

    def _resolve_observability_provider_vendor(self) -> str:
        """
        Resolves a best-effort provider vendor label for shared observability metadata.

        Args:
            None

        Returns:
            Best-effort provider vendor label derived from the concrete voice client module.
        """
        lower_module_name: str = self.__class__.__module__.lower()
        if "openai" in lower_module_name:
            # Early return for OpenAI-backed voice clients.
            return self.PROVIDER_VENDOR_OPENAI
        if "google" in lower_module_name or "gemini" in lower_module_name:
            # Early return for Google-backed voice clients.
            return self.PROVIDER_VENDOR_GOOGLE
        if "azure" in lower_module_name:
            # Early return for Azure-backed voice clients.
            return self.PROVIDER_VENDOR_AZURE
        if "elevenlabs" in lower_module_name:
            # Early return for ElevenLabs-backed voice clients.
            return self.PROVIDER_VENDOR_ELEVENLABS
        # Normal return with a stable lower-case class-name fallback.
        return self.__class__.__name__.lower()

    def _resolve_observability_provider_engine(self) -> str:
        """
        Resolves a best-effort provider engine label for shared observability metadata.

        Args:
            None

        Returns:
            Best-effort provider engine label derived from configured engine or module name.
        """
        if self.engine.strip() != "":
            # Early return with the explicit configured voice engine identifier.
            return self.engine.strip().lower()
        lower_module_name: str = self.__class__.__module__.lower()
        if "google" in lower_module_name or "gemini" in lower_module_name:
            # Early return for Google-backed voice clients.
            return self.PROVIDER_ENGINE_GOOGLE_GEMINI
        if "openai" in lower_module_name:
            # Early return for OpenAI-backed voice clients.
            return self.PROVIDER_VENDOR_OPENAI
        if "azure" in lower_module_name:
            # Early return for Azure-backed voice clients.
            return self.PROVIDER_VENDOR_AZURE
        if "elevenlabs" in lower_module_name:
            # Early return for ElevenLabs-backed voice clients.
            return self.PROVIDER_VENDOR_ELEVENLABS
        # Normal return with a stable lower-case class-name fallback.
        return self.__class__.__name__.lower()

    def get_default_model(self) -> AIVoiceModelBase:
        """
        Returns the default model by finding the entry flagged as is_default.
        """
        if not self.list_models_capabilities:
            raise RuntimeError("Model capabilities list has not been initialized.")

        # Find the first model in the list where is_default is True.
        for model in self.list_models_capabilities:
            if model.is_default:
                return model  # Return the entire model object

        # This should ideally never be reached if initialization is correct.
        raise RuntimeError("No default model was flagged in the capabilities list.")

    @property
    def model_name(self) -> str:
        """The speech model this client uses, or "" when it names none."""
        # Normal return with the selected model's name.
        return self._resolve_observability_model_name() or ""

    def _select_model(self, model_name: str | None) -> AIVoiceModelBase:
        """
        The speech model a client is built with. A deprecated one logs its
        shutdown date.

        Args:
            model_name: A name from `list_models_capabilities`, or blank for
                the engine's default.

        Returns:
            The entry for that model.

        Raises:
            SpeechModelRefusedError: The engine has no such model, or the
                model is retired.
        """
        str_model_name: str = (model_name or "").strip()
        model: AIVoiceModelBase | None = (
            next(
                (
                    entry
                    for entry in self.list_models_capabilities or []
                    if entry.name == str_model_name
                ),
                None,
            )
            if str_model_name
            else self.get_default_model()
        )
        if model is None:
            str_known: str = ", ".join(
                entry.name for entry in self.list_models_capabilities or []
            )
            raise SpeechModelRefusedError(
                f"Voice engine {self.engine!r} has no speech model "
                f"{str_model_name!r}. Its models: {str_known}."
            )
        try:
            enforce_model_lifecycle(
                self._resolve_observability_provider_vendor(), model.name
            )
        except AiProviderConfigurationError as exception:
            raise SpeechModelRefusedError(str(exception)) from exception
        # Normal return with the model's entry.
        return model

    def get_voices_by_locale(self, locale: str) -> list[AIVoiceSelectionBase]:
        """
        Retrieve voices whose locale matches the provided locale string.
        """
        sanitized_locale: str = locale.strip().lower()
        if not sanitized_locale or not self.list_available_voices:
            return []
        list_filtered_voices: list[AIVoiceSelectionBase] = [
            voice_entry
            for voice_entry in self.list_available_voices
            if voice_entry.locale.lower() == sanitized_locale
        ]
        return list_filtered_voices

    # ------------- persistence helpers ---------------------------------- #
    def save_generated_audio(self, audio_bytes: bytes, file_name: str) -> None:
        path: Path = Path("generated/audio") / file_name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(audio_bytes)

    # ------------- duration helper ------------------------------------- #
    def get_audio_duration(self, audio_bytes: bytes) -> float:
        """Return the duration of *audio_bytes* in seconds."""
        try:
            str_format: str = self.default_audio_format.file_extension.lstrip(".")
            segment: AudioSegment = AudioSegment.from_file(
                BytesIO(audio_bytes), format=str_format
            )
            return len(segment) / 1000.0
        except Exception:
            pass

        try:
            key: str = self.default_audio_format.key
            if key.startswith("mp3_"):
                _, _, bitrate_kbps = key.split("_")
                bitrate_bps: float = float(bitrate_kbps) * 1000
                return len(audio_bytes) * 8 / bitrate_bps
            if key.startswith("pcm_"):
                sample_rate: int = int(key.split("_")[1])
                bytes_per_second: int = sample_rate * 2  # 16-bit mono PCM
                return len(audio_bytes) / bytes_per_second
            if key.startswith("ulaw_"):
                sample_rate: int = int(key.split("_")[1])
                return len(audio_bytes) / sample_rate
        except Exception:
            pass

        return 0.0

    # ─────────── Required vendor hooks ───────────
    @abstractmethod
    def text_to_voice(
        self,
        text_to_convert: str,
        voice: AIVoiceSelectionBase | None = None,
        audio_format: AudioFormat | None = None,
        speaking_rate: float = 1.0,
        use_ssml: bool = False,
    ) -> bytes:
        """
        Convert *text_to_convert* → speech bytes.

        If *voice* is supplied it overrides the currently-selected voice.
        """
        ...

    @abstractmethod
    def stream_audio(
        self,
        text: str,
        voice: AIVoiceSelectionBase | None = None,
    ) -> bytes:
        """
        Asks the provider for a stream of *text* and returns the audio whole,
        once all of it has arrived. stream_audio_chunks() returns it as it
        arrives.
        """
        ...

    # ─────────── Audio as it arrives ───────────

    def _speech_capabilities(self) -> AIVoiceCapabilities:
        """What the selected speech model supports."""
        # Normal return with the model's own capabilities, else the engine's.
        return (
            self.selected_model.capabilities
            if self.selected_model is not None
            else self.common_vendor_capabilities
        )

    def _require_audio_chunk_format(self) -> AudioFormat:
        """
        The format the selected model streams.

        Raises:
            AiProviderCapabilityUnsupportedError: It does not stream chunks.
        """
        audio_format: AudioFormat | None = (
            self._speech_capabilities().audio_chunk_format
        )
        if audio_format is None:
            raise AiProviderCapabilityUnsupportedError(
                f"{type(self).__name__} model '{self.model_name}' does not return "
                "audio as it is made. Use text_to_voice, or a model whose "
                "capabilities have supports_audio_chunks."
            )
        # Normal return with the format.
        return audio_format

    def stream_audio_chunks(
        self,
        text: str,
        voice: AIVoiceSelectionBase | None = None,
        *,
        emotion_prompt: str | None = None,
    ) -> Iterator[bytes]:
        """
        Speaks *text* and yields the audio as the provider makes it, so
        playback can start before the rest is ready.

        The request is sent when the first chunk is read. It is retried until
        then and never after, because a retry would repeat audio. Closing the
        iterator early ends the request.

        Args:
            text: The text to speak.
            voice: The voice; None means the client's selected voice.
            emotion_prompt: How to say it, for a model with
                `supports_emotion_control`. It is not read aloud.

        Returns:
            Pieces of audio in the format the model's capabilities name as
            `audio_chunk_format`. Joined in order they are the whole audio.
            Raw PCM has no file header.

        Raises:
            ValueError: The text is blank.
            AiProviderCapabilityUnsupportedError: The model does not support
                this; see `supports_audio_chunks`.
        """
        if not text or not text.strip():
            raise ValueError("Text cannot be empty or None")
        audio_format: AudioFormat = self._require_audio_chunk_format()
        chosen_voice: AIVoiceSelectionBase = (
            voice or self.selected_voice or self.get_default_voice()
        )
        # Normal return with the stream, which opens at its first chunk.
        return self._stream_recorded_call(
            operation="stream_audio_chunks",
            dict_input_metadata=self._build_tts_observability_input_metadata(
                text_to_convert=text,
                voice=chosen_voice,
                audio_format=audio_format,
                speaking_rate=1.0,
                use_ssml=False,
                bool_is_streaming=True,
                emotion_prompt=emotion_prompt,
            ),
            audio_format=audio_format,
            callable_open_stream=lambda str_model: self._open_audio_chunks(
                str_model=str_model,
                text=text.strip(),
                voice=chosen_voice,
                emotion_prompt=(emotion_prompt or "").strip() or None,
            ),
        )

    def _open_audio_chunks(
        self,
        *,
        str_model: str,
        text: str,
        voice: AIVoiceSelectionBase,
        emotion_prompt: str | None,
    ) -> Iterator[bytes]:
        """
        Yields the provider's audio for one text. An engine with a model that
        has an `audio_chunk_format` implements this.
        """
        raise NotImplementedError(
            f"{type(self).__name__} declares an audio_chunk_format but does not "
            "implement _open_audio_chunks."
        )

    def astream_audio_chunks(
        self,
        text: str,
        voice: AIVoiceSelectionBase | None = None,
        *,
        emotion_prompt: str | None = None,
    ) -> AsyncIterator[bytes]:
        """
        Async twin of stream_audio_chunks; the stream runs on a worker
        thread. Read it with `async for`. Breaking out and closing it, or
        cancelling the task that reads it, ends the request.
        """
        from ai_api_unified.ai_base import aiter_in_thread

        # Normal return with the stream, which opens at its first chunk.
        return aiter_in_thread(
            self.stream_audio_chunks(text, voice, emotion_prompt=emotion_prompt)
        )

    # ─────────── Several speakers in one request ───────────

    def _checked_dialogue(
        self,
        turns: Sequence[AIVoiceDialogueTurn],
        speaker_voices: Mapping[str, AIVoiceSelectionBase],
    ) -> dict[str, AIVoiceSelectionBase]:
        """
        The voice of each speaker who has a turn, in speaking order.

        Raises:
            AiProviderCapabilityUnsupportedError: The model reads with one
                voice.
            ValueError: There are no turns, a speaker has no voice, or there
                are more speakers than the model takes.
        """
        capabilities: AIVoiceCapabilities = self._speech_capabilities()
        if not capabilities.supports_multi_speaker:
            raise AiProviderCapabilityUnsupportedError(
                f"{type(self).__name__} model '{self.model_name}' reads with one "
                "voice. Use text_to_voice for each speaker, or a model whose "
                "capabilities have supports_multi_speaker."
            )
        if not turns:
            raise ValueError("A dialogue needs at least one turn.")
        list_speakers: list[str] = list(dict.fromkeys(turn.speaker for turn in turns))
        list_voiceless: list[str] = [
            str_speaker
            for str_speaker in list_speakers
            if speaker_voices.get(str_speaker) is None
        ]
        if list_voiceless:
            raise ValueError(f"No voice in speaker_voices for {list_voiceless}.")
        if len(list_speakers) > capabilities.max_speakers:
            raise ValueError(
                f"The dialogue has {len(list_speakers)} speakers; model "
                f"'{self.model_name}' takes at most {capabilities.max_speakers}."
            )
        # Normal return with only the voices the dialogue uses.
        return {
            str_speaker: speaker_voices[str_speaker] for str_speaker in list_speakers
        }

    def _dialogue_input_metadata(
        self,
        turns: Sequence[AIVoiceDialogueTurn],
        dict_voices: Mapping[str, AIVoiceSelectionBase],
        audio_format: AudioFormat | None,
        *,
        bool_is_streaming: bool,
    ) -> dict[str, ObservabilityMetadataValue]:
        """
        Input fields for a dialogue's events: counts and voices, and none of
        the text, styles, or speaker names.
        """
        dict_metadata: dict[str, ObservabilityMetadataValue] = (
            self._build_tts_observability_input_metadata(
                text_to_convert="".join(turn.text for turn in turns),
                voice=None,
                audio_format=audio_format,
                speaking_rate=1.0,
                use_ssml=False,
                bool_is_streaming=bool_is_streaming,
                emotion_prompt="".join(turn.style or "" for turn in turns),
            )
        )
        dict_metadata["turn_count"] = len(turns)
        dict_metadata["speaker_count"] = len(dict_voices)
        dict_metadata["voice_ids"] = ",".join(
            voice.voice_id for voice in dict_voices.values()
        )
        # Normal return with the metadata.
        return dict_metadata

    def dialogue_to_voice(
        self,
        turns: Sequence[AIVoiceDialogueTurn],
        speaker_voices: Mapping[str, AIVoiceSelectionBase],
        *,
        audio_format: AudioFormat | None = None,
    ) -> bytes:
        """
        Speaks a dialogue in one request, each speaker in their own voice.

        Args:
            turns: What is said, in order.
            speaker_voices: The voice of each speaker, by the name the turns
                use. A voice no turn uses is ignored.
            audio_format: The format to return; None means the client's
                default.

        Returns:
            The whole dialogue as one piece of audio.

        Raises:
            AiProviderCapabilityUnsupportedError: The model reads with one
                voice; see `supports_multi_speaker`.
            ValueError: There are no turns, a speaker has no voice, or there
                are more speakers than `max_speakers`.
        """
        dict_voices: dict[str, AIVoiceSelectionBase] = self._checked_dialogue(
            turns, speaker_voices
        )
        output_format: AudioFormat | None = audio_format or self.default_audio_format
        # Normal return with the dialogue's audio.
        return self._execute_voice_call_with_observability(
            operation="dialogue_to_voice",
            dict_input_metadata=self._dialogue_input_metadata(
                turns, dict_voices, output_format, bool_is_streaming=False
            ),
            callable_execute=lambda: self._synthesize_dialogue(
                turns=turns, speaker_voices=dict_voices, audio_format=output_format
            ),
            callable_build_result_summary=lambda bytes_audio, provider_elapsed_ms: self._build_tts_observability_result_summary(
                observed_result=AiApiObservedTtsResultModel(
                    return_value=bytes_audio,
                    output_audio_byte_count=len(bytes_audio),
                    dict_metadata={"output_audio_format": output_format.key},
                ),
                provider_elapsed_ms=provider_elapsed_ms,
            ),
        )

    def _synthesize_dialogue(
        self,
        *,
        turns: Sequence[AIVoiceDialogueTurn],
        speaker_voices: Mapping[str, AIVoiceSelectionBase],
        audio_format: AudioFormat,
    ) -> bytes:
        """
        Speaks a checked dialogue. An engine with a model whose
        `max_speakers` is above 1 implements this.
        """
        raise NotImplementedError(
            f"{type(self).__name__} declares max_speakers above 1 but does not "
            "implement _synthesize_dialogue."
        )

    async def adialogue_to_voice(
        self,
        turns: Sequence[AIVoiceDialogueTurn],
        speaker_voices: Mapping[str, AIVoiceSelectionBase],
        *,
        audio_format: AudioFormat | None = None,
    ) -> bytes:
        """Async twin of dialogue_to_voice; runs on a worker thread."""
        # Normal return with the dialogue's audio.
        return await asyncio.to_thread(
            self.dialogue_to_voice, turns, speaker_voices, audio_format=audio_format
        )

    def stream_dialogue_chunks(
        self,
        turns: Sequence[AIVoiceDialogueTurn],
        speaker_voices: Mapping[str, AIVoiceSelectionBase],
    ) -> Iterator[bytes]:
        """
        Speaks a dialogue and yields the audio as the provider makes it. It
        takes the arguments of dialogue_to_voice, and its chunks, retries,
        and early stops work as in stream_audio_chunks.

        Raises:
            AiProviderCapabilityUnsupportedError: The model lacks
                `supports_multi_speaker` or `supports_audio_chunks`.
            ValueError: As for dialogue_to_voice.
        """
        dict_voices: dict[str, AIVoiceSelectionBase] = self._checked_dialogue(
            turns, speaker_voices
        )
        audio_format: AudioFormat = self._require_audio_chunk_format()
        # The caller may change its list before the stream opens.
        tuple_turns: tuple[AIVoiceDialogueTurn, ...] = tuple(turns)
        # Normal return with the stream, which opens at its first chunk.
        return self._stream_recorded_call(
            operation="stream_dialogue_chunks",
            dict_input_metadata=self._dialogue_input_metadata(
                tuple_turns, dict_voices, audio_format, bool_is_streaming=True
            ),
            audio_format=audio_format,
            callable_open_stream=lambda str_model: self._open_dialogue_chunks(
                str_model=str_model, turns=tuple_turns, speaker_voices=dict_voices
            ),
        )

    def _open_dialogue_chunks(
        self,
        *,
        str_model: str,
        turns: Sequence[AIVoiceDialogueTurn],
        speaker_voices: Mapping[str, AIVoiceSelectionBase],
    ) -> Iterator[bytes]:
        """
        Yields the provider's audio for a checked dialogue. An engine with a
        model that has both capabilities implements this.
        """
        raise NotImplementedError(
            f"{type(self).__name__} declares max_speakers above 1 and an "
            "audio_chunk_format but does not implement _open_dialogue_chunks."
        )

    def astream_dialogue_chunks(
        self,
        turns: Sequence[AIVoiceDialogueTurn],
        speaker_voices: Mapping[str, AIVoiceSelectionBase],
    ) -> AsyncIterator[bytes]:
        """
        Async twin of stream_dialogue_chunks, read and closed as
        astream_audio_chunks is.
        """
        from ai_api_unified.ai_base import aiter_in_thread

        # Normal return with the stream, which opens at its first chunk.
        return aiter_in_thread(self.stream_dialogue_chunks(turns, speaker_voices))

    # ------------- async twins (worker thread) -------------------------- #

    async def atext_to_voice(
        self,
        text_to_convert: str,
        voice: AIVoiceSelectionBase | None = None,
        audio_format: AudioFormat | None = None,
        speaking_rate: float = 1.0,
        use_ssml: bool = False,
    ) -> bytes:
        """
        Async twin of text_to_voice; runs on a worker thread. Without a voice
        or format it uses the client's selected voice and default format.
        """
        # Normal return with the audio. The arguments go by keyword: every
        # engine's text_to_voice is keyword-only.
        return await asyncio.to_thread(
            self.text_to_voice,
            text_to_convert=text_to_convert,
            voice=voice or self.selected_voice or self.get_default_voice(),
            audio_format=audio_format or self.default_audio_format,
            speaking_rate=speaking_rate,
            use_ssml=use_ssml,
        )

    async def astream_audio(
        self, text: str, voice: AIVoiceSelectionBase | None = None
    ) -> bytes:
        """Async twin of stream_audio; runs on a worker thread."""
        # Normal return with the audio.
        return await asyncio.to_thread(self.stream_audio, text, voice)

    async def aspeech_to_text(
        self, audio_bytes: bytes, language: str | None = None
    ) -> str:
        """Async twin of speech_to_text; runs on a worker thread."""
        # Normal return with the transcript.
        return await asyncio.to_thread(self.speech_to_text, audio_bytes, language)

    async def aspeech_to_text_from_file(
        self, file_path: str | Path, language: str | None = None
    ) -> str:
        """Async twin of speech_to_text_from_file; runs on a worker thread."""
        # Normal return with the transcript.
        return await asyncio.to_thread(
            self.speech_to_text_from_file, file_path, language
        )

    async def atext_to_voice_with_emotion_prompt(
        self,
        *,
        emotion_prompt: str | None,
        text_to_convert: str,
        voice: AIVoiceSelectionBase,
        audio_format: AudioFormat,
        speaking_rate: float = 1.0,
    ) -> bytes:
        """Async twin of text_to_voice_with_emotion_prompt; runs on a worker thread."""
        # Normal return with the audio.
        return await asyncio.to_thread(
            self.text_to_voice_with_emotion_prompt,
            emotion_prompt=emotion_prompt,
            text_to_convert=text_to_convert,
            voice=voice,
            audio_format=audio_format,
            speaking_rate=speaking_rate,
        )

    # ------------- metadata & defaults ---------------------------------- #
    def list_voices(self) -> list[AIVoiceSelectionBase]:
        """Return a copy of all available voices."""
        return list(self.list_available_voices)

    def get_default_voice(self) -> AIVoiceSelectionBase:
        if not self.list_available_voices:
            raise RuntimeError(
                "No voices available. Call get_available_voices() first."
            )
        first_voice: AIVoiceSelectionBase = self.list_available_voices[0]
        # Copy the catalog entry whole: rebuilding from voice_id and voice_name
        # dropped language, locale, accent, and gender, and Azure and Google
        # read locale during synthesis, so the rebuilt default synthesized a
        # non-English voice under an en-US language tag.
        return first_voice.model_copy()

    def get_available_voices(self) -> list[AIVoiceSelectionBase]:
        """Return the cached list of voices."""
        return self.list_voices()

    def get_voice_name(self) -> str:
        """Return the name of the currently-selected voice, or empty if unset."""
        return self.selected_voice.voice_name if self.selected_voice else ""

    def get_voice(
        self,
        voice_id: str,
        locale: str = "en-US",
    ) -> AIVoiceSelectionBase:
        """
        Return the voice that matches both *voice_id* and *voice_locale*.

        Raises
        ------
        ValueError
            If no voice satisfies both criteria.
        """
        normalized_id: str = voice_id.strip()
        normalized_locale: str = locale.strip()

        # Deprecated voices have a bullet (•) separator; handle gracefully.
        if "•" in normalized_id:
            parts: list[str] = [segment.strip() for segment in normalized_id.split("•")]
            if len(parts) == 3:
                _LOGGER.warning(
                    "Voice identifier '%s' uses a deprecated format. "
                    "Please move to the '<voice_id>' syntax.",
                    voice_id,
                )
                normalized_locale = parts[0] or locale
                normalized_id = parts[2] or parts[-1]

        # non-en-US voices may start with the locale. Override any passed locale with the embedded locale
        embedded_locale_match: re.Match[str] | None = re.match(
            r"^([a-z]{2}-[A-Z]{2})\b", normalized_id
        )
        if embedded_locale_match:
            normalized_locale = embedded_locale_match.group(1)

        normalized_id = normalized_id.lower()
        normalized_locale = normalized_locale.lower()

        for voice in self.list_available_voices:
            if (
                voice.voice_id.lower() == normalized_id
                and voice.locale.lower() == normalized_locale
            ):
                return voice

        raise ValueError(f"No voice found with id '{voice_id}' and locale '{locale}'.")

    def get_voice_from_id(self, voice_id: str) -> AIVoiceSelectionBase:
        """
        Lookup a voice by its ID. If the ID isn’t found,
        fall back to the currently selected voice (if any),
        or else to the default voice.
        """
        # Exact‐match lookup
        for voice in self.list_available_voices:
            if voice.voice_id == voice_id:
                return AIVoiceSelectionBase(
                    voice_id=voice.voice_id,
                    voice_name=voice.voice_name,
                )

        # Fallback to what’s already selected
        if self.selected_voice is not None:
            return self.selected_voice

        # Finally, grab the first/default
        return self.get_default_voice()

    def get_voices_by_id(
        self, voice_id: str | None = None
    ) -> list[AIVoiceSelectionBase]:
        """Return voices whose IDs contain *voice_id* as a substring."""

        if not voice_id:
            return list(self.list_available_voices)

        target: str = voice_id.lower()
        list_matches: list[AIVoiceSelectionBase] = []
        for voice in self.list_available_voices:
            if target in voice.voice_id.lower():
                list_matches.append(
                    AIVoiceSelectionBase(
                        voice_id=voice.voice_id, voice_name=voice.voice_name
                    )
                )

        return list_matches

    @staticmethod
    def _get_first_pair(entries: dict[Any, Any]) -> dict[Any, Any]:
        return dict(islice(entries.items(), 1))

    def get_voice_by_name(self, voice_name: str = None) -> AIVoiceSelectionBase:
        """
        Return a voice selection by its name.

        If no voice matches, raise a ValueError.
        """
        if not voice_name:
            if self.selected_voice:
                return self.selected_voice
            else:  # if no voice is selected, return the default voice
                return self.get_default_voice()
        for voice in self.list_available_voices:
            if voice.voice_name.lower() == voice_name.lower():
                return voice
        raise ValueError(f"No voice found with name '{voice_name}'.")

    def _play_bytes(self, audio_bytes: bytes) -> None:
        try:
            seg: AudioSegment = AudioSegment.from_file(
                BytesIO(audio_bytes),
                format=self.default_audio_format.file_extension[1:],
            )
            # Resample to 48 kHz for glitch-free output
            seg = seg.set_frame_rate(48_000)
            play(seg)  # This calls pydub.play
        except Exception as exc:  # pragma: no cover - local playback only
            _LOGGER.warning("local playback failed: %s", describe_exception(exc))

    def play(self, audio_bytes: bytes) -> None:  # noqa: D401
        if not is_hex_enabled():
            self._play_bytes(audio_bytes)

    @abstractmethod
    def speech_to_text(self, audio_bytes: bytes, language: str | None = None) -> str:
        """Transcribe *audio_bytes* to text and return the result."""
        ...

    def get_audio_file_extensions(self) -> list[str]:
        """Return a list of supported audio file extensions."""
        return [fmt.file_extension for fmt in self.list_output_formats]

    def compute_adjusted_speed(
        self,
        *,
        current_speed: float,
        current_duration_s: float,
        target_duration_s: float,
    ) -> float:
        """
        Return a speaking rate that *should* bring ``current_duration_s``
        close to ``target_duration_s``.
        Default model ⇒ perfectly linear (duration ∝ 1/speed).
        Vendors can override when the relationship is non-linear.
        """
        factor: float = current_duration_s / target_duration_s
        proposed: float = current_speed * factor
        # The selected model's range, when it publishes one.
        capabilities: AIVoiceCapabilities = (
            self.selected_model.capabilities
            if self.selected_model is not None
            else self.common_vendor_capabilities
        )
        float_min: float = capabilities.min_speaking_rate or self.MIN_SPEED
        float_max: float = capabilities.max_speaking_rate or self.MAX_SPEED
        return float(min(float_max, max(float_min, proposed)))

    def get_voices_by_locales(
        self, list_locales: list[str]
    ) -> list[AIVoiceSelectionBase]:
        """
        Return a list of voices that match the given locales.

        If no voices match, return an empty list.
        """
        voices: list[AIVoiceSelectionBase] = [
            v for v in self.list_available_voices if v.locale in list_locales
        ]
        return voices

    def audition_voices(
        self,
        ai_voice_client: AIVoiceBase,
        text: str = "Hello, I'm excited for my audition.",
        voice_id_group: str | None = None,
        pause_between_auditions: bool = False,
        list_locales: list[str] = ["en-US"],
    ) -> None:
        """
        Interactively step through every voice in the configured AIVoice engine.

        For each:
        1. Wait for Enter (or 'q' to quit).
        2. Print the voice ID + name.
        3. Synthesize & play "The quick brown fox jumps over the lazy dog."
        """

        # 2) Fetch the available voices
        voices_list: list[AIVoiceSelectionBase]
        if list_locales:
            voices_list = ai_voice_client.get_voices_by_locales(list_locales)
        else:
            if voice_id_group:
                voices_list = ai_voice_client.get_voices_by_id(voice_id_group)
            else:
                voices_list = ai_voice_client.list_available_voices

        for voice in voices_list:
            voice_id: str = voice.voice_id
            voice_name: str = voice.voice_name
            if pause_between_auditions:
                user_input: str = (
                    input(
                        f"\nPress Enter to test name: '{voice_name}' id:'{voice_id}', or 'q' to quit: "
                    )
                    .strip()
                    .lower()
                )

                if user_input == "q":
                    _LOGGER.info("Aborting voice test.")
                    break

            _LOGGER.info(
                "Auditioning voice: Name=%r; ID=%r",
                voice_name,
                voice_id,
            )

            spoken_voice_name = (
                voice_name.replace("-", " ").replace("•", "").replace("en US", "")
            )
            sample_sentence: str = text

            intro: str = f"Hi! I'm voice {spoken_voice_name}. "
            sample_sentence = f"{intro} {sample_sentence}"
            try:
                ai_voice_client.selected_voice = voice
                chosen_format: AudioFormat = ai_voice_client.default_audio_format
                bool_use_ssml_candidate: bool = bool(
                    re.search(r"<\/?[a-z][^>]*>", sample_sentence)
                )

                _LOGGER.info(
                    "Audition sample sentence metadata: char_count=%s use_ssml_candidate=%s",
                    len(sample_sentence),
                    bool_use_ssml_candidate,
                )

                supports_ssml: bool = getattr(
                    self.common_vendor_capabilities, "supports_ssml", False
                )
                use_ssml: bool = bool(supports_ssml and bool_use_ssml_candidate)
                audio_bytes: bytes = ai_voice_client.text_to_voice(
                    text_to_convert=sample_sentence,
                    voice=voice,
                    audio_format=chosen_format,
                    use_ssml=use_ssml,
                )

                ai_voice_client.play(audio_bytes)
            except NotImplementedError as e:
                _LOGGER.warning("Playback not supported by this engine: %s", e)
            except Exception as e:
                _LOGGER.error(
                    "Error during synthesis/playback: %s", describe_exception(e)
                )

            if not pause_between_auditions:
                # pause for 0.5 seconds between voices
                sleep(0.5)

        _LOGGER.info("Voice auditioning complete.")

    def speech_to_text_from_file(
        self, file_path: str | Path, language: str | None = None
    ) -> str:
        """
        Read an audio file from disk and convert it to text.
        :param file_path: Path to the audio file.
        :param language: Optional language code (e.g., 'en', 'es') to specify the language of the audio.
        :return: The transcribed text.
        """
        # Read the entire file into bytes
        audio_bytes: bytes = Path(file_path).read_bytes()
        # Delegate to your existing method
        return self.speech_to_text(audio_bytes, language)

    def save_transcript_to_file(self, transcript: str, file_path: str | Path) -> None:
        """
        Works with speech to text capabilities.
        Save a transcription string to a text file.
        :param transcript: The transcribed text to save.
        :param file_path: Path where the transcript will be written.
        """
        path = Path(file_path)
        # Ensure parent directory exists
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write the transcript out as UTF-8
        path.write_text(transcript, encoding="utf-8")

    def text_to_voice_with_emotion_prompt(
        self,
        *,
        emotion_prompt: str | None,
        text_to_convert: str,
        voice: AIVoiceSelectionBase,
        audio_format: AudioFormat,
        speaking_rate: float = 1.0,  # Not supported by all vendors
    ) -> bytes:
        """
        Convert *text_to_convert* → speech bytes, with an emotion/style prompt.

        If *voice* is supplied it overrides the currently-selected voice.
        """
        raise NotImplementedError(
            "This TTS engine does not support emotion/style prompts."
        )

    def _export_audio_segment(
        self,
        *,
        audio_segment: AudioSegment,
        audio_format: AudioFormat,
    ) -> bytes:
        """
        Export an AudioSegment to bytes using the requested audio format.
        """
        output_buffer: BytesIO = BytesIO()
        requested_extension: str = audio_format.file_extension.lstrip(".")
        export_kwargs: dict[str, str] = {}
        if requested_extension == self._FORMAT_MP3:
            export_kwargs["bitrate"] = self._MP3_TARGET_BITRATE
        elif (
            requested_extension == self._FORMAT_WAV
            and audio_format.key == self._MULAW_AUDIO_KEY
        ):
            export_kwargs["codec"] = self._PCM_MULAW_CODEC
        elif requested_extension == self._FORMAT_OGG:
            export_kwargs["codec"] = self._OGG_OPUS_CODEC
            export_kwargs["bitrate"] = self._OPUS_TARGET_BITRATE

        audio_segment.export(
            output_buffer,
            format=requested_extension,
            **export_kwargs,
        )
        output_bytes: bytes = output_buffer.getvalue()
        return output_bytes

    def _convert_audio_bytes(
        self,
        *,
        audio_bytes: bytes,
        audio_format: AudioFormat,
        test_mode: bool = False,
    ) -> bytes:
        try:
            if test_mode:
                self._test_audio_bytes(
                    audio_bytes=audio_bytes,
                    audio_format=audio_format,
                )
            input_buffer: BytesIO = BytesIO(audio_bytes)
            input_buffer.seek(0)

            # Use from_file when a RIFF header is present so the header bytes are
            # not misinterpreted as PCM samples (which introduces an audible pop).
            audio_segment: AudioSegment
            if audio_bytes.startswith(self._WAV_HEADER_PREFIX):
                audio_segment = AudioSegment.from_file(
                    input_buffer, format=self._FORMAT_WAV
                )
            else:
                audio_segment = AudioSegment.from_raw(
                    input_buffer,
                    frame_rate=self._RAW_SAMPLE_RATE_HZ,
                    sample_width=self._RAW_SAMPLE_WIDTH_BYTES,
                    channels=self._RAW_CHANNELS,
                )

            if audio_segment.channels != self._RAW_CHANNELS:
                audio_segment = audio_segment.set_channels(self._RAW_CHANNELS)
            if audio_segment.sample_width != self._RAW_SAMPLE_WIDTH_BYTES:
                audio_segment = audio_segment.set_sample_width(
                    self._RAW_SAMPLE_WIDTH_BYTES
                )
            if (
                audio_format.sample_rate_hz
                and audio_format.sample_rate_hz != audio_segment.frame_rate
            ):
                audio_segment = audio_segment.set_frame_rate(
                    audio_format.sample_rate_hz
                )
            output_bytes: bytes = self._export_audio_segment(
                audio_segment=audio_segment,
                audio_format=audio_format,
            )
            output_bytes = self.audio_tail_silence(
                audio_bytes=output_bytes,
                audio_format=audio_format,
            )
            if test_mode:
                self._test_audio_bytes(
                    audio_bytes=output_bytes,
                    audio_format=audio_format,
                )
            return output_bytes
        except Exception as exc:  # pragma: no cover - depends on codecs
            _LOGGER.error(
                "Failed to convert Google TTS audio to %s: %s",
                audio_format.key,
                describe_exception(exc),
            )
            raise RuntimeError(
                f"Failed to convert Google TTS audio to {audio_format.key}: {exc}"
            ) from exc

    def audio_tail_silence(
        self,
        *,
        audio_bytes: bytes,
        audio_format: AudioFormat,
        ms_silence: int = _DEFAULT_TAIL_SILENCE_MS,
    ) -> bytes:
        """
        Ensure the audio payload ends with the requested duration of silence.
        """
        if not audio_bytes:
            return audio_bytes

        target_silence_ms: int = max(ms_silence, 0)
        if target_silence_ms == 0:
            return audio_bytes

        try:
            requested_extension: str = audio_format.file_extension.lstrip(".")
            input_buffer: BytesIO = BytesIO(audio_bytes)
            input_buffer.seek(0)
            audio_segment: AudioSegment = AudioSegment.from_file(
                input_buffer, format=requested_extension
            )
        except Exception as exc:
            _LOGGER.warning(
                "Failed to inspect audio tail for %s output: %s",
                audio_format.key,
                describe_exception(exc),
            )
            return audio_bytes

        if len(audio_segment) == 0:
            return audio_bytes

        tail_start_ms: int = max(len(audio_segment) - target_silence_ms, 0)
        tail_segment: AudioSegment = audio_segment[tail_start_ms:]
        tail_dbfs: float | None = tail_segment.dBFS

        if tail_dbfs is None or tail_dbfs <= self._TAIL_SILENCE_THRESHOLD_DBFS:
            return audio_bytes

        silence_segment: AudioSegment = AudioSegment.silent(
            duration=target_silence_ms,
            frame_rate=audio_segment.frame_rate,
        )
        if silence_segment.channels != audio_segment.channels:
            silence_segment = silence_segment.set_channels(audio_segment.channels)
        if silence_segment.sample_width != audio_segment.sample_width:
            silence_segment = silence_segment.set_sample_width(
                audio_segment.sample_width
            )

        padded_segment: AudioSegment = audio_segment.append(
            silence_segment,
            crossfade=0,
        )
        output_bytes: bytes = self._export_audio_segment(
            audio_segment=padded_segment,
            audio_format=audio_format,
        )
        return output_bytes

    def _test_audio_bytes(
        self,
        *,
        audio_bytes: bytes,
        audio_format: AudioFormat,
    ) -> None:
        """
        Inspect the opening samples for suspicious discontinuities or DC offset.

        Designed for interactive debugging; logs diagnostics and lets the caller
        decide how to remediate pops/clicks.
        """
        if not audio_bytes:
            _LOGGER.warning("TTS debug: received empty audio payload.")
            return

        sample_width: int = self._RAW_SAMPLE_WIDTH_BYTES
        if len(audio_bytes) < sample_width:
            _LOGGER.debug("TTS debug: payload shorter than one sample.")
            return

        try:
            # Examine the very first sample (and second, if available) to detect
            # abrupt jumps away from zero, which often manifest as clicks.
            first_sample: int = struct.unpack_from("<h", audio_bytes, 0)[0]
            second_sample: int | None = None
            if len(audio_bytes) >= sample_width * 2:
                second_sample = struct.unpack_from("<h", audio_bytes, sample_width)[0]

            # Evaluate the first ~10 ms of audio to see the max amplitude and mean.
            # A high mean indicates DC offset; a high max compared to the rest can
            # signal a transient pop.
            samples_to_check: int = min(
                len(audio_bytes) // sample_width,
                max(1, self._RAW_SAMPLE_RATE_HZ // 100),  # ≈ first 10 ms
            )
            window_format: str = f"<{samples_to_check}h"
            window_values: tuple[int, ...] = struct.unpack_from(
                window_format, audio_bytes, 0
            )
            max_abs: int = max(abs(value) for value in window_values)
            avg: float = sum(window_values) / len(window_values)

            leading_jump_ratio: float = (
                abs(first_sample) / max_abs if max_abs > 0 else 0.0
            )
            dc_offset_ratio: float = avg / max(1.0, max_abs)

            if leading_jump_ratio > 0.9:
                _LOGGER.info(
                    (
                        "TTS debug: pronounced edge detected (first_sample=%d, "
                        "window_max=%d, jump_ratio=%.2f). "
                        "Consider trimming or fading the opening frame."
                    ),
                    first_sample,
                    max_abs,
                    leading_jump_ratio,
                )
            elif abs(dc_offset_ratio) > 0.05:
                _LOGGER.info(
                    (
                        "TTS debug: DC offset observed (average_first_window=%.2f, "
                        "window_max=%d, offset_ratio=%.2f). "
                        "Consider high-pass filtering."
                    ),
                    avg,
                    max_abs,
                    dc_offset_ratio,
                )
            else:
                _LOGGER.debug(
                    (
                        "TTS debug: opening frame looks healthy "
                        "(first_sample=%d, second_sample=%s, window_max=%d, "
                        "avg=%.2f, samples=%d, format=%s)."
                    ),
                    first_sample,
                    second_sample,
                    max_abs,
                    avg,
                    samples_to_check,
                    audio_format.key,
                )

        except Exception as exc:
            _LOGGER.warning(
                "TTS debug: failed to inspect raw samples: %s",
                describe_exception(exc),
            )
