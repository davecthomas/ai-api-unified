# ai_speech_to_speech_base.py
"""
Speech-to-speech: a live spoken conversation with one model.

A speech-to-speech model takes audio in and speaks back over one two-way
stream, with no separate speech-to-text and text-to-speech steps. A client
opens a session, streams microphone audio into it, and reads the model's
spoken reply, transcripts, tool calls, and interruptions from one event
stream while the user keeps talking.

Audio at the library boundary is always 16-bit signed little-endian mono
PCM at a declared sample rate. Each engine converts to and from its
provider's wire format.

Usage:

    client = AIFactory.get_ai_speech_to_speech_client()
    async with await client.open_session(
        AISpeechSessionConfig(system_prompt="You are a helpful assistant.")
    ) as session:
        asyncio.create_task(stream_microphone(session))  # session.send_audio
        async for event in session.events():
            if isinstance(event, AISpeechAudioOutputEvent):
                play(event.audio)
            elif isinstance(event, AISpeechInterruptedEvent):
                stop_playback()
            elif isinstance(event, AISpeechToolCallEvent):
                await session.send_tool_result(event.tool_call.id, run(event))
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from decimal import Decimal
from types import TracebackType
from typing import Annotated, Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..ai_base import AIBase, AITool, AIToolCall, _refuse_unconsumed_api_key
from ..middleware.observability_runtime import (
    TOKEN_COUNT_SOURCE_PROVIDER,
    AiApiCallResultSummaryModel,
    ObservabilityMetadataValue,
    push_observability_tags,
)
from ..pricing.model_pricing import AIModelPricing, AIPricingTier, AITokenRates
from .pcm_resampler import PcmResampler, native_sample_rate

_LOGGER: logging.Logger = logging.getLogger(__name__)

CAPABILITY_SPEECH_TO_SPEECH: str = "speech_to_speech"
OPERATION_SPEECH_TO_SPEECH_SESSION: str = "speech_to_speech_session"
# The pricing tier holding a speech-to-speech model's text-token rates; its
# main token_rates are the speech-token rates.
PRICING_TIER_TEXT_TOKENS: str = "text"
# The tier holding image-token rates; absent, images bill at the text rates.
PRICING_TIER_IMAGE_TOKENS: str = "image"
# The tier holding the input-transcription model's price per minute of user
# audio (`per_unit_usd`); absent, transcription is not priced.
PRICING_TIER_TRANSCRIPTION_MINUTES: str = "transcription"
SECONDS_PER_MINUTE: int = 60
# A per-minute price that divides into a long decimal is rounded to 10
# places; an exact one keeps its own places.
TRANSCRIPTION_COST_QUANTUM: Decimal = Decimal("0.0000000001")
COST_SOURCE_SPEECH_TOKENS: str = "pricing registry: speech and text token rates"
# Observability tag carrying session_id on the session's cost rows and events.
TAG_SPEECH_SESSION_ID: str = "speech_session_id"
# Longest close() waits for the provider's closing events (the final usage).
CLOSE_DRAIN_SECONDS: float = 5.0
# 16-bit samples, one channel: the only audio layout at the library boundary.
PCM_SAMPLE_WIDTH_BYTES: int = 2
PCM_CHANNEL_COUNT: int = 1

# Why a session ended (`AISpeechToSpeechSession.end_reason`).
SESSION_END_CLIENT: str = "client"  # the caller closed it
SESSION_END_TIME_LIMIT: str = "time_limit"  # the provider's session length cap
SESSION_END_IDLE: str = "idle"  # the provider's limit on time without user input
SESSION_END_PROVIDER_CLOSED: str = "provider_closed"  # any other clean provider end
SESSION_END_ERROR: str = "error"  # events() raised

TypeSpeechRole = Literal["user", "assistant"]
TypeTurnDetectionSensitivity = Literal["high", "medium", "low"]
# How a session decides the user has finished speaking: `server` ends the
# turn after a pause, `semantic` also judges whether the words sound
# finished, and `manual` waits for `end_user_turn()` (push to talk).
TypeTurnDetectionMode = Literal["server", "semantic", "manual"]
TURN_DETECTION_SERVER: TypeTurnDetectionMode = "server"
TURN_DETECTION_SEMANTIC: TypeTurnDetectionMode = "semantic"
TURN_DETECTION_MANUAL: TypeTurnDetectionMode = "manual"
# What a session does when the conversation outgrows the model's context
# window: `truncate` drops the oldest turns and carries on, `error` ends the
# response with an error.
TypeContextOverflow = Literal["truncate", "error"]
CONTEXT_OVERFLOW_TRUNCATE: TypeContextOverflow = "truncate"
CONTEXT_OVERFLOW_ERROR: TypeContextOverflow = "error"
TypeSessionEndReason = Literal[
    "client", "time_limit", "idle", "provider_closed", "error"
]


class AISpeechAudioFormat(BaseModel):
    """
    16-bit signed little-endian mono PCM at one sample rate.

    Attributes:
        sample_rate_hertz: Samples per second, for example 16000 or 24000.
    """

    model_config = ConfigDict(frozen=True)

    sample_rate_hertz: int = Field(default=16000, gt=0)

    @property
    def bytes_per_second(self) -> int:
        """Bytes of PCM audio per second at this rate."""
        # Normal return with the byte rate.
        return self.sample_rate_hertz * PCM_SAMPLE_WIDTH_BYTES * PCM_CHANNEL_COUNT

    def duration_seconds(self, int_byte_count: int) -> float:
        """Seconds of audio in `int_byte_count` bytes at this rate."""
        # Normal return with the duration.
        return int_byte_count / self.bytes_per_second


class AISpeechVoice(BaseModel):
    """
    One voice a speech-to-speech model can answer in.

    Attributes:
        voice_id: The provider's voice identifier.
        locale: The voice's home locale, for example `en-US`.
        gender: `female` or `male` when the provider states it.
        polyglot: True when the voice speaks every language the model does.
        other_locales: Further locales a non-polyglot voice speaks.
    """

    model_config = ConfigDict(frozen=True)

    voice_id: str
    locale: str
    gender: Literal["female", "male"] | None = None
    polyglot: bool = False
    other_locales: list[str] = Field(default_factory=list)


class AISpeechHistoryMessage(BaseModel):
    """
    One earlier exchange replayed into a new session as text, so the model
    continues a conversation it has already had.
    """

    model_config = ConfigDict(frozen=True)

    role: TypeSpeechRole
    text: str


class AISpeechSessionConfig(BaseModel):
    """
    What one speech-to-speech session starts with.

    Attributes:
        system_prompt: Instructions for the whole session.
        voice_id: The voice to answer in; None takes the model's default.
        input_format: The sample rate of the audio `send_audio` receives.
            Any rate in the model's `input_sample_rates` works; the session
            converts to a rate the model takes when needed.
        output_format: The sample rate of the audio the session returns,
            converted from the model's own rate when needed.
        tools: Tools the model may call mid-conversation.
        tool_choice: None lets the model decide; AI_TOOL_CHOICE_ANY ("*")
            requires some tool; a tool name requires that tool.
        history: Earlier exchanges to continue from, oldest first.
        max_output_tokens: Cap on tokens the model generates per response.
        temperature: Sampling temperature, when the model accepts one.
        top_p: Nucleus sampling cutoff, when the model accepts one.
        turn_detection_sensitivity: How quickly a pause ends the user's
            turn: `high` answers after short pauses, `low` waits longer.
            None takes the model's default.
        turn_detection: How the user's turn ends: `server`, `semantic`,
            or `manual` (call `end_user_turn()`). None takes the model's
            preferred mode, the first in its `turn_detection_modes`.
        context_overflow: What happens when the conversation outgrows the
            context window: `truncate` or `error`. None takes the first of
            the model's `context_overflow_modes`, or the provider's own
            behavior when the model lists none.
    """

    model_config = ConfigDict(frozen=True)

    system_prompt: str | None = None
    voice_id: str | None = None
    input_format: AISpeechAudioFormat = Field(
        default_factory=lambda: AISpeechAudioFormat(sample_rate_hertz=16000)
    )
    output_format: AISpeechAudioFormat = Field(
        default_factory=lambda: AISpeechAudioFormat(sample_rate_hertz=24000)
    )
    tools: list[AITool] = Field(default_factory=list)
    tool_choice: str | None = None
    history: list[AISpeechHistoryMessage] = Field(default_factory=list)
    max_output_tokens: int | None = Field(default=None, gt=0)
    temperature: float | None = Field(default=None, ge=0.0, le=1.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    turn_detection_sensitivity: TypeTurnDetectionSensitivity | None = None
    turn_detection: TypeTurnDetectionMode | None = None
    context_overflow: TypeContextOverflow | None = None


class AISpeechUsage(BaseModel):
    """
    Tokens one session has used so far, split by modality, and their cost.

    Attributes:
        input_speech_tokens: Audio tokens the model heard.
        input_text_tokens: Text tokens it read (system prompt, history, typed
            input, tool results).
        input_image_tokens: Image tokens it saw (`send_image`).
        output_speech_tokens: Audio tokens it spoke.
        output_text_tokens: Text tokens it generated (transcripts, tool calls).
        cached_input_speech_tokens: The part of `input_speech_tokens` the
            provider read from its prompt cache, billed at the cached rate.
        cached_input_text_tokens: The cached part of `input_text_tokens`.
        cached_input_image_tokens: The cached part of `input_image_tokens`.
        transcription_audio_seconds: User audio a separate input-transcription
            model turned into the user's transcript, when the provider bills
            that model on its own.
        usd_cost: Cost at the registry's rates, or None when the model is not
            priced.
    """

    model_config = ConfigDict(frozen=True)

    input_speech_tokens: int = 0
    input_text_tokens: int = 0
    input_image_tokens: int = 0
    output_speech_tokens: int = 0
    output_text_tokens: int = 0
    cached_input_speech_tokens: int = 0
    cached_input_text_tokens: int = 0
    cached_input_image_tokens: int = 0
    transcription_audio_seconds: float = 0.0
    usd_cost: Decimal | None = None

    @property
    def input_tokens(self) -> int:
        """All input tokens: speech, text, and image."""
        # Normal return with the input total.
        return (
            self.input_speech_tokens
            + self.input_text_tokens
            + (self.input_image_tokens)
        )

    @property
    def cached_input_tokens(self) -> int:
        """All input tokens read from the provider's prompt cache."""
        # Normal return with the cached total.
        return (
            self.cached_input_speech_tokens
            + self.cached_input_text_tokens
            + self.cached_input_image_tokens
        )

    @property
    def output_tokens(self) -> int:
        """All output tokens, speech and text."""
        # Normal return with the output total.
        return self.output_speech_tokens + self.output_text_tokens


class AISpeechAudioOutputEvent(BaseModel):
    """A piece of the model's spoken reply, ready to play in order."""

    model_config = ConfigDict(frozen=True)

    type: Literal["audio"] = "audio"
    audio: bytes
    sample_rate_hertz: int


class AISpeechTranscriptEvent(BaseModel):
    """
    Text of what one side said.

    `final` is False for a preview of the model's reply, sent before its
    audio; an interruption can cut the spoken reply short of it. True for
    the user's recognized speech and for the text the model actually spoke,
    which arrives once its audio would have finished playing.
    """

    model_config = ConfigDict(frozen=True)

    type: Literal["transcript"] = "transcript"
    role: TypeSpeechRole
    text: str
    final: bool


class AISpeechUserSpeechStartedEvent(BaseModel):
    """The model heard the user start speaking."""

    model_config = ConfigDict(frozen=True)

    type: Literal["user_speech_started"] = "user_speech_started"


class AISpeechUserSpeechEndedEvent(BaseModel):
    """The model decided the user finished speaking."""

    model_config = ConfigDict(frozen=True)

    type: Literal["user_speech_ended"] = "user_speech_ended"


class AISpeechInterruptedEvent(BaseModel):
    """
    The user spoke (or typed) over the model, which stopped its reply to
    listen.

    Audio already received may not have played yet: a client clears its
    playback queue on this event. It can arrive after the reply's
    turn_end, because the model's audio arrives faster than it plays.
    """

    model_config = ConfigDict(frozen=True)

    type: Literal["interrupted"] = "interrupted"


class AISpeechToolCallEvent(BaseModel):
    """
    The model wants a tool run. Answer with `send_tool_result` using the
    call's id; the model waits for, or keeps talking until, the result.
    """

    model_config = ConfigDict(frozen=True)

    type: Literal["tool_call"] = "tool_call"
    tool_call: AIToolCall


class AISpeechTurnEndEvent(BaseModel):
    """
    All of the model's reply audio has arrived. It may still be playing:
    the user can interrupt until playback ends.
    """

    model_config = ConfigDict(frozen=True)

    type: Literal["turn_end"] = "turn_end"


class AISpeechUsageEvent(BaseModel):
    """The session's running usage and cost after the latest provider report."""

    model_config = ConfigDict(frozen=True)

    type: Literal["usage"] = "usage"
    usage: AISpeechUsage


AISpeechEvent = Annotated[
    AISpeechAudioOutputEvent
    | AISpeechTranscriptEvent
    | AISpeechUserSpeechStartedEvent
    | AISpeechUserSpeechEndedEvent
    | AISpeechInterruptedEvent
    | AISpeechToolCallEvent
    | AISpeechTurnEndEvent
    | AISpeechUsageEvent,
    Field(discriminator="type"),
]


class AISpeechToSpeechCapabilities(BaseModel):
    """
    What one speech-to-speech model supports, so a client can check before
    it opens a session.

    Attributes:
        model: The model identifier.
        context_window_length: Tokens of conversation the model keeps.
        max_output_tokens: Most tokens one response can generate.
        input_sample_rates: Sample rates `send_audio` accepts.
        output_sample_rates: Sample rates a session can return audio at.
        native_input_sample_rates: Rates the model takes without the
            session converting; empty means every `input_sample_rates` rate.
        native_output_sample_rates: Rates the model speaks without the
            session converting; empty means every `output_sample_rates` rate.
        turn_detection_modes: How a session can end the user's turn, the
            model's preferred mode first (the default when a config names
            none).
        supports_image_input: `send_image` works mid-session.
        context_overflow_modes: What a session can do when the conversation
            outgrows the context window, the model's default first; empty
            when the provider does not let a session choose.
        voices: The voices the model answers in.
        default_voice_id: The voice used when a session names none.
        languages: Locales the model understands and speaks.
        supports_text_input: `send_text` works mid-session.
        supports_tool_use: Sessions may offer tools.
        supports_async_tool_calls: The model keeps talking while a tool runs.
        supports_interruption: The user can talk over the model to stop it.
        supports_transcripts: The session reports text of both sides.
        supports_turn_detection_sensitivity: The session accepts
            `turn_detection_sensitivity`.
        supports_sampling_parameters: The session accepts temperature and
            top_p.
        supports_history: Sessions may start from earlier exchanges.
        max_session_seconds: Longest one session's connection stays open,
            or None for no stated limit. At this limit the provider ends the
            session and `end_reason` is `time_limit`.
        idle_timeout_seconds: How long the provider keeps a session with no
            user speech or typed input (silence does not count), or None
            for no stated limit. At this limit `end_reason` is `idle`.
        max_concurrent_sessions: Sessions one account may hold open at once
            per region, or None when not stated.
        regions: Regions that serve the model, when the provider limits them.
        pricing: Registry pricing: speech-token rates, with text-token rates
            in the `text` tier.
    """

    model_config = ConfigDict(frozen=True)

    model: str
    context_window_length: int
    max_output_tokens: int | None = None
    input_sample_rates: list[int]
    output_sample_rates: list[int]
    native_input_sample_rates: list[int] = Field(default_factory=list)
    native_output_sample_rates: list[int] = Field(default_factory=list)
    turn_detection_modes: list[TypeTurnDetectionMode] = Field(
        default_factory=lambda: [TURN_DETECTION_SERVER]
    )
    supports_image_input: bool = False
    context_overflow_modes: list[TypeContextOverflow] = Field(default_factory=list)
    voices: list[AISpeechVoice] = Field(default_factory=list)
    default_voice_id: str | None = None
    languages: list[str] = Field(default_factory=list)
    supports_text_input: bool = False
    supports_tool_use: bool = False
    supports_async_tool_calls: bool = False
    supports_interruption: bool = False
    supports_transcripts: bool = False
    supports_turn_detection_sensitivity: bool = False
    supports_sampling_parameters: bool = False
    supports_history: bool = False
    max_session_seconds: int | None = None
    idle_timeout_seconds: int | None = None
    max_concurrent_sessions: int | None = None
    regions: list[str] = Field(default_factory=list)
    pricing: AIModelPricing | None = None

    @property
    def voice_ids(self) -> list[str]:
        """The voice identifiers, in catalog order."""
        # Normal return with the ids.
        return [voice.voice_id for voice in self.voices]

    def provider_config(self, config: AISpeechSessionConfig) -> AISpeechSessionConfig:
        """
        The config an engine puts on the wire for a caller's config: audio
        rates moved to rates the model takes natively, and the turn
        detection mode filled in with the model's preferred one.

        Args:
            config: The caller's session config.

        Returns:
            A copy with the provider-side audio formats, turn detection, and
            context overflow.
        """
        int_input_rate: int = native_sample_rate(
            config.input_format.sample_rate_hertz, self.native_input_sample_rates
        )
        int_output_rate: int = native_sample_rate(
            config.output_format.sample_rate_hertz, self.native_output_sample_rates
        )
        # Normal return with the provider-side copy.
        return config.model_copy(
            update={
                "input_format": config.input_format.model_copy(
                    update={"sample_rate_hertz": int_input_rate}
                ),
                "output_format": config.output_format.model_copy(
                    update={"sample_rate_hertz": int_output_rate}
                ),
                "turn_detection": config.turn_detection or self.turn_detection_modes[0],
                "context_overflow": config.context_overflow
                or next(iter(self.context_overflow_modes), None),
            }
        )


def _pricing_tier(pricing: AIModelPricing, str_label: str) -> AIPricingTier | None:
    """The tier with this label, or None."""
    # Normal return with the first matching tier.
    return next((tier for tier in pricing.tiers or [] if tier.label == str_label), None)


def _token_cost(
    pricing: AIModelPricing,
    rates: AITokenRates,
    *,
    int_input: int,
    int_cached: int,
    int_output: int = 0,
) -> Decimal:
    """
    Cost of one modality's tokens at `rates`: the cached part of the input
    at the cached rate, the rest at the input rate.
    """
    int_cached_bounded: int = max(0, min(int_cached, int_input))
    # Normal return with the modality's cost.
    return AIModelPricing(
        unit=pricing.unit,
        effective_date=pricing.effective_date,
        source=pricing.source,
        token_rates=rates,
    ).compute_token_cost(
        input_tokens=int_input - int_cached_bounded,
        output_tokens=int_output,
        cached_input_tokens=int_cached_bounded,
    )


def compute_speech_to_speech_cost(
    pricing: AIModelPricing | None, usage: AISpeechUsage
) -> Decimal | None:
    """
    Prices a session's usage: speech tokens at the pricing's main token
    rates, text tokens at its `text` tier, image tokens at its `image` tier
    (else the text rates), the cached part of each input at its cached rate,
    and transcribed user audio at the `transcription` tier's price per
    minute when that tier exists.

    Args:
        pricing: Registry pricing for the model, or None.
        usage: The session's token counts.

    Returns:
        USD cost, or None when the model is not priced.
    """
    if pricing is None or pricing.token_rates is None:
        # Early return: no rates to price with.
        return None
    decimal_cost: Decimal = _token_cost(
        pricing,
        pricing.token_rates,
        int_input=usage.input_speech_tokens,
        int_cached=usage.cached_input_speech_tokens,
        int_output=usage.output_speech_tokens,
    )
    tier_text: AIPricingTier | None = _pricing_tier(pricing, PRICING_TIER_TEXT_TOKENS)
    # Text tokens bill at the speech rates when no text tier exists.
    text_rates: AITokenRates = (
        tier_text.token_rates
        if tier_text is not None and tier_text.token_rates is not None
        else pricing.token_rates
    )
    decimal_cost += _token_cost(
        pricing,
        text_rates,
        int_input=usage.input_text_tokens,
        int_cached=usage.cached_input_text_tokens,
        int_output=usage.output_text_tokens,
    )
    if usage.input_image_tokens:
        tier_image: AIPricingTier | None = _pricing_tier(
            pricing, PRICING_TIER_IMAGE_TOKENS
        )
        decimal_cost += _token_cost(
            pricing,
            (
                tier_image.token_rates
                if tier_image is not None and tier_image.token_rates is not None
                else text_rates
            ),
            int_input=usage.input_image_tokens,
            int_cached=usage.cached_input_image_tokens,
        )
    tier_transcription: AIPricingTier | None = _pricing_tier(
        pricing, PRICING_TIER_TRANSCRIPTION_MINUTES
    )
    if (
        usage.transcription_audio_seconds > 0
        and tier_transcription is not None
        and tier_transcription.per_unit_usd is not None
    ):
        decimal_transcription: Decimal = (
            Decimal(str(usage.transcription_audio_seconds))
            * tier_transcription.per_unit_usd
            / SECONDS_PER_MINUTE
        )
        if decimal_transcription.as_tuple().exponent < (
            TRANSCRIPTION_COST_QUANTUM.as_tuple().exponent
        ):
            decimal_transcription = decimal_transcription.quantize(
                TRANSCRIPTION_COST_QUANTUM
            )
        decimal_cost += decimal_transcription
    # Normal return with the summed cost.
    return decimal_cost


class AISpeechToSpeechSessionClosedError(RuntimeError):
    """A send or read on a session that has already closed."""


class AISpeechToSpeechSession(ABC):
    """
    One live speech-to-speech conversation.

    Send audio, text, and tool results from any task while one task reads
    `events()`. Close it (or leave its `async with` block) to end the
    conversation; closing reports the session's usage and cost once.

    The session reads the provider's stream from the moment it opens and
    queues the events for `events()`, so read them as they come: unread
    events, audio included, stay in memory until the session ends.
    """

    def __init__(
        self,
        *,
        client: AIBaseSpeechToSpeech,
        config: AISpeechSessionConfig,
    ) -> None:
        self._client: AIBaseSpeechToSpeech = client
        # The caller's config: its audio rates are what send_audio takes
        # and events() returns.
        self.config: AISpeechSessionConfig = config
        # What the engine puts on the wire: the model's own audio rates and
        # the resolved turn detection mode. Engines build their setup from
        # this, never from `config`.
        self.provider_config: AISpeechSessionConfig = (
            client.capabilities.provider_config(config)
        )
        self._resampler_input: PcmResampler = PcmResampler(
            config.input_format.sample_rate_hertz,
            self.provider_config.input_format.sample_rate_hertz,
        )
        self._resampler_output: PcmResampler = PcmResampler(
            self.provider_config.output_format.sample_rate_hertz,
            config.output_format.sample_rate_hertz,
        )
        # Serializes the input converter with its sends and with a manual
        # turn's commit, so concurrent calls never split a chunk across
        # turns or reorder converted audio.
        self._lock_input_audio: asyncio.Lock = asyncio.Lock()
        self.session_id: str = str(uuid.uuid4())
        self._usage: AISpeechUsage = AISpeechUsage()
        self._float_started_monotonic: float = time.monotonic()
        self._float_closed_monotonic: float | None = None
        self._bool_closed: bool = False
        self._bool_recorded: bool = False
        self._lock_close: asyncio.Lock = asyncio.Lock()
        self._int_audio_bytes_sent: int = 0
        self._int_audio_bytes_received: int = 0
        self._int_tool_calls: int = 0
        self._int_interruptions: int = 0
        self._bool_reading: bool = False
        self._str_end_reason: TypeSessionEndReason | None = None
        # Opening counts as user activity; speech and typed input reset it.
        self._float_last_user_activity_monotonic: float = time.monotonic()
        # The session reads the provider stream itself, from the moment it
        # opens, into this queue; events() serves the caller from it. So
        # close() waits only on this reader, never on the caller's loop, and
        # the closing usage is counted whether or not anyone is iterating.
        # Items: an event, the exception that ended the stream, or None for
        # the end.
        self._queue_events: asyncio.Queue[AISpeechEvent | BaseException | None] = (
            asyncio.Queue()
        )
        self._task_reader: asyncio.Task[None] | None = None
        self._event_reader_done: asyncio.Event = asyncio.Event()
        self._set_tasks_background: set[asyncio.Task[Any]] = set()
        # The session is reported as one observed call that starts at open
        # and finishes when close() sets this, so the report's duration and
        # outcome are the conversation's own.
        self._task_record: asyncio.Task[None] | None = None
        self._event_ended: asyncio.Event = asyncio.Event()
        # The provider error that ended the session, and its traceback as
        # the reader caught it.
        self._exception_ended: Exception | None = None
        self._traceback_ended: TracebackType | None = None

    # ─── provider hooks ───

    @abstractmethod
    async def _send_audio_provider(self, pcm: bytes) -> None:
        """Sends one chunk of input PCM to the provider."""

    @abstractmethod
    async def _send_text_provider(self, text: str) -> None:
        """Sends typed user text to the provider mid-session."""

    @abstractmethod
    async def _send_tool_result_provider(
        self, tool_call_id: str, str_content: str
    ) -> None:
        """Sends one tool result, already serialized, to the provider."""

    async def _send_image_provider(self, image: bytes, mime_type: str) -> None:
        """
        Sends one image into the conversation. Engines whose models declare
        `supports_image_input` override this.
        """
        raise NotImplementedError(f"{self._client.model} does not take images.")

    async def _end_user_turn_provider(self) -> None:
        """
        Ends the user's turn in manual turn detection. Engines whose models
        list `manual` in `turn_detection_modes` override this.
        """
        raise NotImplementedError(f"{self._client.model} has no manual turn detection.")

    @abstractmethod
    def _events_provider(self) -> AsyncIterator[AISpeechEvent]:
        """Yields provider events mapped to the neutral types until the stream ends."""

    @abstractmethod
    async def _close_provider(self) -> None:
        """Ends the input side so the provider sends its closing events."""

    async def _abort_provider(self) -> None:
        """
        Releases the connection once the closing events are in or the wait
        for them ran out, ending any read still pending. Default: nothing.
        """
        # Normal return: nothing to release.
        return None

    # ─── public API ───

    @property
    def closed(self) -> bool:
        """True once the session has closed."""
        # Normal return with the flag.
        return self._bool_closed

    @property
    def usage(self) -> AISpeechUsage:
        """Usage and cost so far; final once the session closes."""
        # Normal return with the running usage.
        return self._usage

    @property
    def end_reason(self) -> TypeSessionEndReason | None:
        """
        Why the session ended, or None while it is open:

        - `client`: the caller closed it.
        - `time_limit`: the provider's session length cap
          (`capabilities.max_session_seconds`).
        - `idle`: the provider ended it after too long without user speech
          or typed input.
        - `provider_closed`: the provider ended it cleanly for another reason.
        - `error`: `events()` raised.

        A `time_limit` or `idle` end is not an error: `events()` ends
        normally and the usage is recorded.
        """
        # Normal return with the reason.
        return self._str_end_reason

    @property
    def seconds_since_user_activity(self) -> float:
        """Seconds since the user last spoke or typed, or since opening."""
        # Normal return with the idle time.
        return time.monotonic() - self._float_last_user_activity_monotonic

    @property
    def duration_seconds(self) -> float:
        """Seconds from opening to closing, or to now while open."""
        float_end: float = (
            self._float_closed_monotonic
            if self._float_closed_monotonic is not None
            else time.monotonic()
        )
        # Normal return with the elapsed time.
        return float_end - self._float_started_monotonic

    async def send_audio(self, pcm: bytes) -> None:
        """
        Streams microphone audio into the conversation.

        Args:
            pcm: 16-bit little-endian mono PCM at the session's input rate.
                Send it as it is captured; real-time pacing is what the
                model expects.

        Raises:
            AISpeechToSpeechSessionClosedError: The session has closed, or
                the provider ended it (`end_reason` and `events()` say why).
            ValueError: The chunk is not whole 16-bit samples.
        """
        self._require_open()
        if len(pcm) % PCM_SAMPLE_WIDTH_BYTES:
            raise ValueError(
                "PCM audio must be whole 16-bit samples (an even byte count)."
            )
        if not pcm:
            # Early return: nothing to send.
            return None
        async with self._lock_input_audio:
            # The session may have closed while this call waited its turn.
            self._require_open()
            bytes_provider: bytes = self._resampler_input.convert(pcm)
            if bytes_provider:
                await self._send_audio_provider(bytes_provider)
            self._int_audio_bytes_sent += len(pcm)
        # Normal return after the send.
        return None

    async def send_text(self, text: str) -> None:
        """
        Sends typed user input into the spoken conversation.

        Raises:
            AISpeechToSpeechSessionClosedError: The session has closed, or
                the provider ended it (`end_reason` and `events()` say why).
            NotImplementedError: The model takes no text input.
        """
        self._require_open()
        if not self._client.capabilities.supports_text_input:
            raise NotImplementedError(
                f"{self._client.model} does not accept text input in a session."
            )
        await self._send_text_provider(text)
        self._float_last_user_activity_monotonic = time.monotonic()

    async def send_image(self, image: bytes, mime_type: str) -> None:
        """
        Shows the model an image mid-conversation, for example a photo or a
        screenshot the user is talking about.

        Args:
            image: The encoded image.
            mime_type: Its type, such as `image/jpeg` or `image/png`.

        Raises:
            AISpeechToSpeechSessionClosedError: The session has closed, or
                the provider ended it.
            NotImplementedError: The model takes no images
                (`supports_image_input` is False).
            ValueError: The image is empty or `mime_type` is not an image.
        """
        self._require_open()
        if not self._client.capabilities.supports_image_input:
            raise NotImplementedError(
                f"{self._client.model} does not accept images in a session."
            )
        if not image or not mime_type.startswith("image/"):
            raise ValueError("send_image needs image bytes and an image/* type.")
        await self._send_image_provider(image, mime_type)
        self._float_last_user_activity_monotonic = time.monotonic()

    async def end_user_turn(self) -> None:
        """
        In manual turn detection (push to talk), ends the user's turn so the
        model answers what it heard since the last turn.

        Raises:
            AISpeechToSpeechSessionClosedError: The session has closed, or
                the provider ended it.
            ValueError: The session's turn detection is not `manual`.
        """
        self._require_open()
        if self.provider_config.turn_detection != TURN_DETECTION_MANUAL:
            raise ValueError(
                "end_user_turn needs turn_detection='manual'; this session "
                f"uses {self.provider_config.turn_detection!r}."
            )
        async with self._lock_input_audio:
            # The session may have closed while this call waited its turn.
            self._require_open()
            # The converter holds the last ~1.5 ms for look-ahead: send it,
            # so the turn the model answers ends where the user stopped. A
            # send_audio() made meanwhile waits and goes to the next turn.
            bytes_tail: bytes = self._resampler_input.flush()
            if bytes_tail:
                await self._send_audio_provider(bytes_tail)
            await self._end_user_turn_provider()
        self._float_last_user_activity_monotonic = time.monotonic()

    async def send_tool_result(
        self,
        tool_call_id: str,
        result: dict[str, Any] | str,
        *,
        is_error: bool = False,
    ) -> None:
        """
        Answers one tool call. Every tool call needs a result, an error
        included, or the model waits.

        Args:
            tool_call_id: The `AIToolCall.id` being answered.
            result: The tool's output, a JSON-serializable dict or text.
            is_error: True when the tool failed and `result` describes why.

        Raises:
            AISpeechToSpeechSessionClosedError: The session has closed, or
                the provider ended it (`end_reason` and `events()` say why).
        """
        self._require_open()
        object_payload: Any = result
        if is_error:
            object_payload = {"error": result}
        str_content: str = (
            object_payload
            if isinstance(object_payload, str)
            else json.dumps(object_payload)
        )
        await self._send_tool_result_provider(tool_call_id, str_content)

    async def events(self) -> AsyncIterator[AISpeechEvent]:
        """
        Yields the model's audio, transcripts, tool calls, interruptions,
        turn ends, and usage, in order, until the session closes.

        Call it once per session. Events that arrive after `close()` starts,
        such as the final usage report, are still yielded. Leaving the loop
        early is safe: the session keeps reading until it closes. When the
        loop ends, the session is closed and reported, and `end_reason` says
        why.

        Raises:
            AiProviderRequestError: The provider ended the stream with an
                error. The session is closed and its usage reported.
        """
        if self._bool_reading:
            raise RuntimeError("events() is already being read for this session.")
        self._bool_reading = True
        self._start_reader()
        while True:
            item: AISpeechEvent | BaseException | None = await self._queue_events.get()
            if item is None:
                break
            if isinstance(item, BaseException):
                await self.close()
                raise item
            yield item
        # The stream ended: after close(), at a provider limit the engine
        # classified, or the provider ended the conversation on its own.
        await self.close()

    async def close(self) -> None:
        """
        Ends the conversation and reports its usage and cost. Safe to call
        more than once, from any task, including inside the `events()` loop.

        It waits up to CLOSE_DRAIN_SECONDS for the provider's closing events
        so the final usage is counted, then releases the connection. When it
        returns, the session is reported; a second call waits for the first.
        """
        async with self._lock_close:
            if self._bool_closed:
                # Early return: already closed.
                return None
            self._bool_closed = True
            self._set_end_reason(SESSION_END_CLIENT)
            try:
                # Engines send their closing events only while the stream is
                # healthy, so this is safe after the provider ended it.
                # Bounded: a stalled send must not hold close() forever.
                await asyncio.wait_for(
                    self._close_provider(), timeout=CLOSE_DRAIN_SECONDS
                )
                await self._wait_for_reader(CLOSE_DRAIN_SECONDS)
            except (asyncio.TimeoutError, Exception) as exception:
                # Fail open: the abort below releases the connection and the
                # session is still reported with the usage it has.
                _LOGGER.debug(
                    "speech_to_speech close_provider failed: %s",
                    exception.__class__.__name__,
                )
            finally:
                await self._abort_quietly()
                # The abort ends a read still pending; let the reader finish
                # so no event it already received is lost.
                await self._wait_for_reader(CLOSE_DRAIN_SECONDS)
                if self._task_reader is not None and not self._task_reader.done():
                    self._task_reader.cancel()
                self._float_closed_monotonic = time.monotonic()
                await self._record_once()
        # Normal return after closing.
        return None

    async def __aenter__(self) -> AISpeechToSpeechSession:
        # Normal return with the open session.
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.close()

    # ─── internals ───

    def _require_open(self) -> None:
        """Raises when the session has closed or the provider ended it."""
        if self._bool_closed:
            raise AISpeechToSpeechSessionClosedError(
                f"Speech-to-speech session {self.session_id} is closed."
            )
        if self._event_reader_done.is_set():
            raise AISpeechToSpeechSessionClosedError(
                f"The provider ended speech-to-speech session {self.session_id}; "
                "events() reports why."
            )

    def _set_end_reason(self, str_reason: TypeSessionEndReason) -> None:
        """Records why the session ended; the first reason recorded wins."""
        if self._str_end_reason is None:
            self._str_end_reason = str_reason

    def _start_reader(self) -> None:
        """Starts reading the provider stream into the queue, once."""
        if self._task_reader is None:
            self._task_reader = asyncio.ensure_future(self._read_provider())

    async def _read_provider(self) -> None:
        """
        Reads every provider event into the queue until the stream ends.
        Never waits on the caller, so close() can always wait on it.
        """
        bool_cancelled: bool = False
        try:
            async for event in self._events_provider():
                # Loop over the event and any reply audio its conversion
                # releases.
                for event_converted in self._convert_output(event):
                    self._queue_events.put_nowait(self._apply_event(event_converted))
            # The stream ended normally: deliver the reply audio the
            # converter still holds.
            bytes_tail: bytes = self._resampler_output.flush()
            if bytes_tail:
                self._queue_events.put_nowait(
                    self._apply_event(self._caller_audio_event(bytes_tail))
                )
        except asyncio.CancelledError:
            bool_cancelled = True
            raise
        except Exception as exception:
            self._set_end_reason(SESSION_END_ERROR)
            self._exception_ended = exception
            self._traceback_ended = exception.__traceback__
            self._queue_events.put_nowait(exception)
        finally:
            self._set_end_reason(SESSION_END_PROVIDER_CLOSED)
            self._event_reader_done.set()
            self._queue_events.put_nowait(None)
            if not self._bool_closed and not bool_cancelled:
                # The provider ended the conversation: close and report it
                # even if nobody is reading events().
                task: asyncio.Task[Any] = asyncio.ensure_future(self.close())
                self._set_tasks_background.add(task)
                task.add_done_callback(self._set_tasks_background.discard)

    async def _wait_for_reader(self, float_timeout_seconds: float) -> None:
        """Waits, up to the timeout, for the provider stream to end."""
        if self._task_reader is None:
            # Early return: the reader never started.
            return None
        try:
            await asyncio.wait_for(
                self._event_reader_done.wait(), timeout=float_timeout_seconds
            )
        except asyncio.TimeoutError:
            # Fail open: the session still closes with the usage it has.
            _LOGGER.debug("speech_to_speech reader did not end in time")
        # Normal return after waiting.
        return None

    async def _abort_quietly(self) -> None:
        """Runs _abort_provider, never raising."""
        try:
            await self._abort_provider()
        except Exception as exception:
            _LOGGER.debug(
                "speech_to_speech abort failed: %s", exception.__class__.__name__
            )

    def _emit_event(self, event: AISpeechEvent) -> None:
        """
        Delivers an event the session produced itself, not read from the
        provider stream (an interruption a caller's send caused, a held
        transcript coming due), through the same conversion and accounting
        as provider events. Dropped once the stream has ended.
        """
        if self._event_reader_done.is_set():
            # Early return: events() has already ended.
            return None
        # Loop over the event and anything its conversion releases.
        for event_converted in self._convert_output(event):
            self._queue_events.put_nowait(self._apply_event(event_converted))
        # Normal return after queueing.
        return None

    def _convert_output(self, event: AISpeechEvent) -> list[AISpeechEvent]:
        """
        Converts reply audio to the caller's rate. The converter holds the
        last ~1.5 ms of audio for look-ahead: a turn end releases it ahead
        of the turn_end event, and an interruption drops it with the rest
        of the reply the caller discards.

        Returns:
            The events to deliver: none while a short chunk waits for more
            samples, two when a turn end releases held audio.
        """
        resampler: PcmResampler = self._resampler_output
        if resampler.is_identity:
            # Early return: the provider speaks at the caller's rate.
            return [event]
        if isinstance(event, AISpeechAudioOutputEvent):
            bytes_audio: bytes = resampler.convert(event.audio)
            # Early return with the converted chunk, if any yet.
            return [self._caller_audio_event(bytes_audio)] if bytes_audio else []
        if isinstance(event, AISpeechInterruptedEvent):
            resampler.reset()
        elif isinstance(event, AISpeechTurnEndEvent):
            bytes_tail: bytes = resampler.flush()
            if bytes_tail:
                # Early return with the reply's last audio, then the turn end.
                return [self._caller_audio_event(bytes_tail), event]
        # Normal return with the event unchanged.
        return [event]

    def _caller_audio_event(self, bytes_audio: bytes) -> AISpeechAudioOutputEvent:
        """A reply audio event at the caller's output rate."""
        # Normal return with the event.
        return AISpeechAudioOutputEvent(
            audio=bytes_audio,
            sample_rate_hertz=self.config.output_format.sample_rate_hertz,
        )

    def _apply_event(self, event: AISpeechEvent) -> AISpeechEvent:
        """Folds one event into the session's usage and counters."""
        if isinstance(event, AISpeechUsageEvent):
            self._usage = event.usage.model_copy(
                update={
                    "usd_cost": compute_speech_to_speech_cost(
                        self._client.capabilities.pricing, event.usage
                    )
                }
            )
            # Early return with the priced usage event.
            return AISpeechUsageEvent(usage=self._usage)
        if isinstance(event, AISpeechAudioOutputEvent):
            self._int_audio_bytes_received += len(event.audio)
        elif isinstance(event, AISpeechToolCallEvent):
            self._int_tool_calls += 1
        elif isinstance(event, AISpeechInterruptedEvent):
            self._int_interruptions += 1
        elif isinstance(
            event, (AISpeechUserSpeechStartedEvent, AISpeechUserSpeechEndedEvent)
        ) or (isinstance(event, AISpeechTranscriptEvent) and event.role == "user"):
            self._float_last_user_activity_monotonic = time.monotonic()
        # Normal return with the event unchanged.
        return event

    def _start_record(self) -> None:
        """
        Starts the observed call that spans the session, once. It runs in a
        task made in the opener's context, so it reports to the opener's
        request-cost scope, and it finishes when close() ends the session.
        """
        if self._task_record is None:
            self._task_record = asyncio.ensure_future(self._run_record())

    async def _run_record(self) -> None:
        """Runs the session's observed call, never raising."""
        # The task runs on a copy of the opener's context made inside
        # open_session, before the caller knows the session id, so a tag the
        # caller pushes afterward never reaches it. Tag the copy here, so the
        # session's cost rows and events can be joined to its logs.
        push_observability_tags({TAG_SPEECH_SESSION_ID: self.session_id})
        try:
            await self._client._record_session(self)
        except Exception as exception:
            if self._exception_ended is not None:
                # The session's own error, raised so the report records the
                # failure; the caller gets it from events(). Give it back
                # the traceback it had.
                self._exception_ended.__traceback__ = self._traceback_ended
            else:
                # Fail open: reporting never breaks the caller's close.
                _LOGGER.warning(
                    "speech_to_speech session report failed: %s",
                    exception.__class__.__name__,
                )
        # Normal return after reporting.
        return None

    async def _record_once(self) -> None:
        """Ends the session's observed call and waits for its report, once."""
        if self._bool_recorded:
            # Early return: already reported.
            return None
        self._bool_recorded = True
        self._event_ended.set()
        # A session built without open_session reports here.
        self._start_record()
        if self._task_record is not None:
            # Shielded: a canceled close still lets the report finish.
            await asyncio.shield(self._task_record)
        # Normal return after reporting.
        return None

    def _attach_usage_to(self, exception: BaseException) -> None:
        """
        Sets the session's usage and cost on the error that ended it, the
        fields a billed failure carries, so its cost line keeps the spend.
        """
        usd_cost: Decimal | None = self._usage.usd_cost
        # Loop over the billed-failure fields.
        for str_name, value in (
            ("usage", self._usage),
            ("reported_usd_cost", usd_cost),
            (
                "reported_cost_source",
                COST_SOURCE_SPEECH_TOKENS if usd_cost is not None else None,
            ),
        ):
            try:
                setattr(exception, str_name, value)
            except (AttributeError, TypeError):
                # An exception type with slots keeps its own fields; the
                # failure is still reported, without the spend.
                pass

    def _input_metadata(self) -> dict[str, ObservabilityMetadataValue]:
        """Metadata-only request fields for the session's observability event."""
        # Normal return with scalar fields; no prompt or audio content.
        return {
            "session_id_local": self.session_id,
            "input_sample_rate_hertz": self.config.input_format.sample_rate_hertz,
            "output_sample_rate_hertz": self.config.output_format.sample_rate_hertz,
            "voice_id": self.config.voice_id
            or self._client.capabilities.default_voice_id,
            "tool_count": len(self.config.tools),
            "history_message_count": len(self.config.history),
            "has_system_prompt": self.config.system_prompt is not None,
        }

    def _result_summary(self) -> AiApiCallResultSummaryModel:
        """Usage and cost for the whole session, as one observed call."""
        usage: AISpeechUsage = self._usage
        # Normal return with the summary.
        return AiApiCallResultSummaryModel(
            provider_elapsed_ms=self.duration_seconds * 1000.0,
            input_token_count=usage.input_tokens,
            input_token_count_source=TOKEN_COUNT_SOURCE_PROVIDER,
            output_token_count=usage.output_tokens,
            output_token_count_source=TOKEN_COUNT_SOURCE_PROVIDER,
            provider_prompt_tokens=usage.input_tokens,
            provider_completion_tokens=usage.output_tokens,
            provider_cached_input_tokens=usage.cached_input_tokens or None,
            provider_total_tokens=usage.input_tokens + usage.output_tokens,
            finish_reason=self._str_end_reason,
            dict_metadata={
                "input_speech_tokens": usage.input_speech_tokens,
                "input_text_tokens": usage.input_text_tokens,
                "output_speech_tokens": usage.output_speech_tokens,
                "output_text_tokens": usage.output_text_tokens,
                "input_image_tokens": usage.input_image_tokens,
                "cached_input_tokens": usage.cached_input_tokens,
                "transcription_audio_seconds": round(
                    usage.transcription_audio_seconds, 3
                ),
                "input_audio_seconds": round(
                    self.config.input_format.duration_seconds(
                        self._int_audio_bytes_sent
                    ),
                    3,
                ),
                "output_audio_seconds": round(
                    self.config.output_format.duration_seconds(
                        self._int_audio_bytes_received
                    ),
                    3,
                ),
                "tool_call_count": self._int_tool_calls,
                "interruption_count": self._int_interruptions,
                "session_seconds": round(self.duration_seconds, 3),
            },
            provider_reported_usd_cost=usage.usd_cost,
            provider_reported_cost_source=(
                COST_SOURCE_SPEECH_TOKENS if usage.usd_cost is not None else None
            ),
        )


class AIBaseSpeechToSpeech(AIBase):
    """
    Abstract base for speech-to-speech engines.

    An engine opens sessions; each session carries one conversation. The
    client is cheap to keep and safe to share: sessions hold all
    per-conversation state.
    """

    CLIENT_TYPE_SPEECH_TO_SPEECH: ClassVar[str] = CAPABILITY_SPEECH_TO_SPEECH
    # The engine's selector token (models.json `speech_to_speech.engine`).
    PROVIDER_ENGINE_TOKEN: ClassVar[str]

    def __init__(self, model: str | None = None, **kwargs: Any) -> None:
        _refuse_unconsumed_api_key(self, kwargs)
        super().__init__(model=model)

    @property
    @abstractmethod
    def capabilities(self) -> AISpeechToSpeechCapabilities:
        """What the client's model supports."""

    @abstractmethod
    async def _open_session_provider(
        self, config: AISpeechSessionConfig
    ) -> AISpeechToSpeechSession:
        """Connects to the provider and starts one session."""

    async def open_session(
        self, config: AISpeechSessionConfig | None = None
    ) -> AISpeechToSpeechSession:
        """
        Starts one spoken conversation.

        Args:
            config: System prompt, voice, audio rates, tools, and history;
                None takes the defaults.

        Returns:
            The open session. Use it as an async context manager, or call
            `close()` when the conversation ends.

        Raises:
            ValueError: The config asks for something the model does not
                support (a sample rate, voice, tools, history, or turn
                detection setting).
            AiProviderRequestError: The provider refused the connection.
        """
        resolved_config: AISpeechSessionConfig = config or AISpeechSessionConfig()
        self.validate_session_config(resolved_config)
        session: AISpeechToSpeechSession = await self._open_session_provider(
            resolved_config
        )
        session._start_reader()
        session._start_record()
        # Normal return with the open session, already reading the provider.
        return session

    def validate_session_config(self, config: AISpeechSessionConfig) -> None:
        """
        Checks a session config against the model's capabilities before any
        connection is made.

        Raises:
            ValueError: Naming the first unsupported setting.
        """
        caps: AISpeechToSpeechCapabilities = self.capabilities
        int_input_rate: int = config.input_format.sample_rate_hertz
        if int_input_rate not in caps.input_sample_rates:
            raise ValueError(
                f"{self.model} takes input audio at {caps.input_sample_rates} Hz, "
                f"not {int_input_rate}."
            )
        int_output_rate: int = config.output_format.sample_rate_hertz
        if int_output_rate not in caps.output_sample_rates:
            raise ValueError(
                f"{self.model} speaks at {caps.output_sample_rates} Hz, "
                f"not {int_output_rate}."
            )
        if config.voice_id is not None and config.voice_id not in caps.voice_ids:
            raise ValueError(
                f"{self.model} has no voice {config.voice_id!r}; "
                f"choose one of {caps.voice_ids}."
            )
        if config.tools and not caps.supports_tool_use:
            raise ValueError(f"{self.model} does not support tools.")
        if config.history and not caps.supports_history:
            raise ValueError(f"{self.model} does not accept conversation history.")
        if (
            config.turn_detection_sensitivity is not None
            and not caps.supports_turn_detection_sensitivity
        ):
            raise ValueError(
                f"{self.model} does not accept turn_detection_sensitivity."
            )
        if (
            config.turn_detection is not None
            and config.turn_detection not in caps.turn_detection_modes
        ):
            raise ValueError(
                f"{self.model} has no {config.turn_detection!r} turn detection; "
                f"choose one of {caps.turn_detection_modes}."
            )
        if (
            config.context_overflow is not None
            and config.context_overflow not in caps.context_overflow_modes
        ):
            raise ValueError(
                f"{self.model} does not let a session choose "
                f"context_overflow={config.context_overflow!r}"
                + (
                    f"; choose one of {caps.context_overflow_modes}."
                    if caps.context_overflow_modes
                    else "."
                )
            )
        if (
            config.temperature is not None or config.top_p is not None
        ) and not caps.supports_sampling_parameters:
            raise ValueError(f"{self.model} does not accept temperature or top_p.")
        list_tool_names: list[str] = [tool.name for tool in config.tools]
        if config.tool_choice is not None and not config.tools:
            raise ValueError(
                f"tool_choice {config.tool_choice!r} needs at least one tool."
            )
        if config.tool_choice not in (None, "*") and (
            config.tool_choice not in list_tool_names
        ):
            raise ValueError(
                f"tool_choice {config.tool_choice!r} names no tool in the session."
            )
        # Normal return: the config fits the model.
        return None

    def list_voices(self) -> list[AISpeechVoice]:
        """The voices the client's model answers in."""
        # Normal return with the catalog.
        return list(self.capabilities.voices)

    async def _record_session(self, session: AISpeechToSpeechSession) -> None:
        """
        Reports one session as one observed provider call, so its usage and
        cost reach the observability events and the request cost report like
        any other call. The call starts when the session opens and finishes
        when it closes, so its duration is the conversation's. A session a
        provider error ended is reported as a failed call that still carries
        its usage.
        """

        async def _session_result() -> AISpeechUsage:
            await session._event_ended.wait()
            exception_ended: Exception | None = session._exception_ended
            if exception_ended is not None:
                session._attach_usage_to(exception_ended)
                raise exception_ended
            # Normal return with the final usage.
            return session.usage

        # The request-cost scope marks the session as the served call, so a
        # caller's report names its engine and model.
        await self._awith_request_cost_scope(
            OPERATION_SPEECH_TO_SPEECH_SESSION,
            lambda: self._execute_provider_acall_with_observability(
                capability=CAPABILITY_SPEECH_TO_SPEECH,
                operation=OPERATION_SPEECH_TO_SPEECH_SESSION,
                dict_input_metadata=session._input_metadata(),
                callable_execute=_session_result,
                callable_build_result_summary=lambda _usage, _elapsed_ms: (
                    session._result_summary()
                ),
            ),
        )


__all__ = [
    "AIBaseSpeechToSpeech",
    "AISpeechAudioFormat",
    "AISpeechAudioOutputEvent",
    "AISpeechEvent",
    "AISpeechHistoryMessage",
    "AISpeechInterruptedEvent",
    "AISpeechSessionConfig",
    "AISpeechToSpeechCapabilities",
    "AISpeechToSpeechSession",
    "AISpeechToSpeechSessionClosedError",
    "AISpeechToolCallEvent",
    "AISpeechTranscriptEvent",
    "AISpeechTurnEndEvent",
    "AISpeechUsage",
    "AISpeechUsageEvent",
    "AISpeechUserSpeechEndedEvent",
    "AISpeechUserSpeechStartedEvent",
    "AISpeechVoice",
    "CAPABILITY_SPEECH_TO_SPEECH",
    "SESSION_END_CLIENT",
    "SESSION_END_ERROR",
    "SESSION_END_IDLE",
    "SESSION_END_PROVIDER_CLOSED",
    "SESSION_END_TIME_LIMIT",
    "TAG_SPEECH_SESSION_ID",
    "TURN_DETECTION_MANUAL",
    "TURN_DETECTION_SEMANTIC",
    "TURN_DETECTION_SERVER",
    "CONTEXT_OVERFLOW_ERROR",
    "CONTEXT_OVERFLOW_TRUNCATE",
    "PRICING_TIER_IMAGE_TOKENS",
    "PRICING_TIER_TRANSCRIPTION_MINUTES",
    "TypeContextOverflow",
    "TypeSessionEndReason",
    "TypeTurnDetectionMode",
    "compute_speech_to_speech_cost",
]
