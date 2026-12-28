# src/ai_api_unified/voice/ai_voice_openai.py
"""OpenAI Text-to-Speech implementation of :class:`AIVoiceBase`."""

from __future__ import annotations

import base64
import importlib.util
import json
import logging
import shutil
import wave
from collections.abc import Callable
from dataclasses import replace
from io import BytesIO
from time import sleep
from typing import Any, ClassVar

from openai import AsyncOpenAI, BadRequestError, OpenAIError, RateLimitError
from openai.types.audio import (
    TranscriptionCreateResponse,
)
from pydantic import Field, PrivateAttr
from ai_api_unified.ai_base import RETRY_POLICY_DEFAULT, RETRY_POLICY_NONE
from ai_api_unified.ai_openai_base import (
    AIOpenAIBase,
    DEFAULT_OPENAI_USER,
)
from ai_api_unified.middleware.observability_runtime import (
    AiApiCallResultSummaryModel,
    TOKEN_COUNT_SOURCE_PROVIDER,
)
from ai_api_unified.engine_models import DEFAULT_OPENAI_STT_MODEL
from ai_api_unified.pricing.pricing_registry import (
    PROVIDER_OPENAI,
    enforce_model_lifecycle,
    get_model_pricing,
)
from ai_api_unified.speech_to_speech.ai_speech_to_speech_base import (
    COST_SOURCE_SPEECH_TOKENS,
    AISpeechUsage,
    compute_speech_to_speech_cost,
)
from ai_api_unified.ai_provider_exceptions import (
    AiFallbackReason,
    AiProviderDependencyUnavailableError,
    AiProviderRequestError,
)
from ai_api_unified.util._lazy_pydub import (
    AudioSegment,
    decode_audio,
    get_CouldntDecodeError,
)

from .ai_voice_base import (
    AiApiObservedTtsResultModel,
    AIVoiceBase,
    AIVoiceCapabilities,
    AIVoiceModelBase,
    AIVoiceSelectionBase,
)
from .audio_models import AudioFormat
from .speech_answer import SpeechAnswer, current_speech_answer
from ..util import is_hex_enabled
from ..util.env_settings import EnvSettings
from ..util.log_safety import describe_exception

_LOGGER: logging.Logger = logging.getLogger(__name__)


class AIVoiceSelectionOpenAI(AIVoiceSelectionBase):
    """Container describing an OpenAI voice."""


class AIVoiceOpenAI(AIVoiceBase, AIOpenAIBase):
    """OpenAI text-to-speech implementation."""

    DEFAULT_INSTRUCTIONS: ClassVar[str] = (
        "Speak in an energetic and clear way as if you are a radio advertisement broadcast"
    )
    # whisper-1 shuts down 2027-02-26; gpt-transcribe is its named successor.
    STT_MODEL: ClassVar[str] = DEFAULT_OPENAI_STT_MODEL
    # The speech endpoint's range; every model there honors it.
    MIN_SPEED: ClassVar[float] = 0.25
    MAX_SPEED: ClassVar[float] = 4.0
    REALTIME_MAX_SPEED: ClassVar[float] = 1.5
    # Models that speak over a Realtime WebSocket; openai_realtime_reader.py.
    FROZENSET_REALTIME_MODELS: ClassVar[frozenset[str]] = frozenset(
        {"gpt-realtime-2.1-mini", "gpt-realtime-2.1"}
    )
    # The Realtime models return raw audio. WAV needs only a header; the
    # others are encoded with ffmpeg, named here as pydub takes them.
    REALTIME_AUDIO_FORMAT_KEY: ClassVar[str] = "wav_linear16_24000"
    REALTIME_FORMAT_KEYS: ClassVar[frozenset[str]] = frozenset(
        {"mp3_24000", "opus_24000", "aac_24000", "flac_24000", "wav_linear16_24000"}
    )
    # The older models' default.
    DEFAULT_AUDIO_FORMAT_KEY: ClassVar[str] = "flac_24000"
    REALTIME_SAMPLE_RATE_HZ: ClassVar[int] = 24_000
    DICT_FFMPEG_EXPORT_BY_FORMAT: ClassVar[dict[str, dict[str, str]]] = {
        "mp3": {"format": "mp3"},
        "opus": {"format": "opus", "codec": "libopus"},
        "aac": {"format": "adts", "codec": "aac"},
        "flac": {"format": "flac"},
    }
    # Delivery instructions have no effect on these models.
    FROZENSET_MODELS_WITHOUT_INSTRUCTIONS: ClassVar[frozenset[str]] = frozenset(
        {"tts-1", "tts-1-hd"}
    )
    # The speech endpoint's one model billed by the token.
    TOKEN_BILLED_MODEL_PREFIX: ClassVar[str] = "gpt-4o-mini-tts"
    # How a body of server-sent events starts; no audio format does.
    TUPLE_EVENT_PREFIXES: ClassVar[tuple[bytes, ...]] = (b"data:", b"event:")
    _MODEL_DEFINITIONS: ClassVar[list[dict[str, Any]]] = [
        {
            "name": "gpt-realtime-2.1-mini",
            "display_name": "GPT Realtime 2.1 Mini",
            "description": "The successor OpenAI names for its older speech "
            "models. Follows delivery instructions.",
            "is_default": True,
        },
        {
            "name": "gpt-realtime-2.1",
            "display_name": "GPT Realtime 2.1",
            "description": "The larger Realtime model, at about three times "
            "the price. Follows delivery instructions.",
            "is_default": False,
        },
        {
            "name": "tts-1-hd",
            "display_name": "OpenAI High Definition TTS model",
            "description": "Deprecated: OpenAI shuts it down on 2027-01-06. "
            "Highest quality; twice the price of tts-1.",
            "is_default": False,
        },
        {
            "name": "tts-1",
            "display_name": "OpenAI Standard TTS model",
            "description": "Deprecated: OpenAI shuts it down on 2027-01-06. "
            "Standard quality.",
            "is_default": False,
        },
        {
            "name": "gpt-4o-mini-tts",
            "display_name": "GPT-4o Mini TTS model",
            "description": "Deprecated: OpenAI shuts it down on 2027-01-06. "
            "Follows delivery instructions.",
            "is_default": False,
        },
    ]

    default_model_id: str = Field(
        "gpt-realtime-2.1-mini", description="Default OpenAI TTS model"
    )

    # AIOpenAIBase.__init__ never runs implicitly for this class: pydantic's
    # BaseModel sits ahead of it in the MRO and does not chain to super(), so the
    # constructor invokes it explicitly. These private attributes back the
    # property pairs below, which is what lets that initializer's plain
    # `self.<name> = ...` assignments land on a pydantic model.
    _env: EnvSettings | None = PrivateAttr(default=None)
    _api_key: str = PrivateAttr(default="")
    _user: str = PrivateAttr(default=DEFAULT_OPENAI_USER)
    _base_url: str = PrivateAttr(default="")
    _retry_policy: str = PrivateAttr(default=RETRY_POLICY_DEFAULT)
    _backoff_delays: list[int] = PrivateAttr(default_factory=lambda: [1, 2, 4, 8, 16])
    _async_client: AsyncOpenAI | None = PrivateAttr(default=None)

    def __init__(
        self,
        *,
        engine: str,
        model_name: str | None = None,
        retry_policy: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(engine=engine, **kwargs)
        # Voice providers signal a missing key with RuntimeError (azure and
        # elevenlabs do the same), so this runs ahead of the base's ValueError to
        # keep that contract. Strip first: the base treats a whitespace-only key
        # as missing, and this guard must agree or the exception type changes.
        # A per-call key replaces the setting, which is then never read.
        str_configured_api_key: str = (
            api_key
            if api_key is not None
            else str(EnvSettings().get_setting("OPENAI_API_KEY", "") or "")
        ).strip()
        if not str_configured_api_key:
            raise RuntimeError("OPENAI_API_KEY is not set")

        # Invoke the shared initializer rather than copying it: a duplicate drifts
        # from the base the moment either side changes, and every attribute it
        # assigns routes through this class's property setters.
        AIOpenAIBase.__init__(
            self,
            retry_policy=retry_policy,
            base_url=base_url,
            api_key=api_key,
        )

        # Supported formats – all 24 kHz output
        self.list_output_formats: list[AudioFormat] = [
            AudioFormat(
                key="mp3_24000",
                description="MP3 - 24 kHz",
                file_extension=".mp3",
                sample_rate_hz=24_000,
            ),
            AudioFormat(
                key="opus_24000",
                description="Opus - 24 kHz",
                file_extension=".opus",
                sample_rate_hz=24_000,
            ),
            AudioFormat(
                key="aac_24000",
                description="AAC - 24 kHz",
                file_extension=".aac",
                sample_rate_hz=24_000,
            ),
            AudioFormat(
                key="flac_24000",
                description="FLAC - 24 kHz",
                file_extension=".flac",
                sample_rate_hz=24_000,
            ),
            AudioFormat(
                key="wav_linear16_24000",
                description="WAV (Linear16 - 24 kHz)",
                file_extension=".wav",
                sample_rate_hz=24_000,
            ),
        ]

        self.common_vendor_capabilities = AIVoiceCapabilities(
            supports_ssml=False,
            supports_streaming=True,
            supports_speech_to_text=False,
            supported_languages=["en", "es"],
            supported_locales=["en-US", "es-US"],
            supported_audio_formats=self.list_output_formats,
            supports_custom_voice=False,
            supports_emotion_control=False,
            supports_prosody_settings=True,
            supports_viseme_events=False,
            supports_word_timestamps=False,
            supports_batch_synthesis=False,
            supports_pronunciation_lexicon=False,
            supports_audio_profiles=False,
            min_speaking_rate=self.MIN_SPEED,
            max_speaking_rate=self.MAX_SPEED,
        )

        self.list_models_capabilities = self._initialize_models_and_capabilities()

        # Setting the model also sets the formats and voices; __setattr__.
        self.selected_model: AIVoiceModelBase = self._select_model(model_name)

    def __setattr__(self, name: str, value: Any) -> None:
        """Keeps the formats and voices those of the selected model."""
        super().__setattr__(name, value)
        if name == "selected_model" and value is not None:
            self._follow_selected_model(value)

    def _follow_selected_model(self, model: AIVoiceModelBase) -> None:
        """
        Offers the model's formats and voices, with its default format, and
        keeps the selected voice when the model has it.
        """
        self.list_output_formats = (
            model.capabilities.supported_audio_formats
            or self.common_vendor_capabilities.supported_audio_formats
        )
        str_default_format: str = (
            self.REALTIME_AUDIO_FORMAT_KEY
            if self._is_realtime(model.name)
            else self.DEFAULT_AUDIO_FORMAT_KEY
        )
        self.default_audio_format = next(
            (f for f in self.list_output_formats if f.key == str_default_format),
            self.list_output_formats[0],
        )
        self.list_available_voices = self._build_voice_catalog()
        str_voice_id: str | None = (
            self.selected_voice.voice_id if self.selected_voice is not None else None
        )
        self.selected_voice = next(
            (v for v in self.list_available_voices if v.voice_id == str_voice_id),
            self.list_available_voices[0],
        )
        # Normal return after the switch.
        return None

    # These mirror the plain instance attributes AIOpenAIBase.__init__ assigns on
    # every other OpenAI-backed client. They stay writable so the surface matches:
    # existing suites reassign backoff_delays and api_key on sibling capabilities.
    @property
    def env(self) -> EnvSettings | None:
        """Environment accessor resolved at construction, mirroring AIOpenAIBase."""
        return self._env

    @env.setter
    def env(self, env_settings: EnvSettings | None) -> None:
        self._env = env_settings

    @property
    def api_key(self) -> str:
        """OpenAI API key resolved at construction, mirroring AIOpenAIBase."""
        return self._api_key

    @api_key.setter
    def api_key(self, str_api_key: str) -> None:
        self._api_key = str_api_key

    @property
    def user(self) -> str:
        """Configured OPENAI_USER value, mirroring AIOpenAIBase."""
        return self._user

    @user.setter
    def user(self, str_user: str) -> None:
        self._user = str_user

    @property
    def base_url(self) -> str:
        """Resolved OpenAI base URL, mirroring AIOpenAIBase."""
        return self._base_url

    @base_url.setter
    def base_url(self, str_base_url: str) -> None:
        self._base_url = str_base_url

    @property
    def retry_policy(self) -> str:
        """Normalized retry policy applied to the SDK clients, mirroring AIOpenAIBase."""
        return self._retry_policy

    @retry_policy.setter
    def retry_policy(self, str_retry_policy: str) -> None:
        self._retry_policy = str_retry_policy

    @property
    def backoff_delays(self) -> list[int]:
        """Caller-owned backoff schedule, mirroring AIOpenAIBase."""
        return self._backoff_delays

    @backoff_delays.setter
    def backoff_delays(self, list_backoff_delays: list[int]) -> None:
        self._backoff_delays = list_backoff_delays

    def _resolve_legacy_caller_id(self) -> str | None:
        """
        Resolves the OPENAI_USER attribution value captured during construction.

        Matches the other OpenAI-backed capabilities: when OPENAI_USER is unset,
        this reports the DEFAULT_OPENAI_USER sentinel rather than None, so voice
        events carry the same caller id completions and embeddings already emit.

        Args:
            None

        Returns:
            Configured OPENAI_USER value, or the DEFAULT_OPENAI_USER sentinel when unset.
        """
        # Normal return with the OPENAI_USER value resolved at construction time.
        return self.user

    def _initialize_models_and_capabilities(self) -> list[AIVoiceModelBase]:
        """
        Creates a structured list of models and their specific capabilities.
        """
        model_list = []
        for model_def in self._MODEL_DEFINITIONS:
            # Create a unique, deep copy of the common capabilities for this model.
            model_caps = self.common_vendor_capabilities.model_copy(deep=True)
            model_caps.supports_emotion_control = self._takes_instructions(
                model_def["name"]
            )
            if self._is_realtime(model_def["name"]):
                model_caps.max_speaking_rate = self.REALTIME_MAX_SPEED
                if not self._can_encode_audio():
                    model_caps.supported_audio_formats = [self._realtime_wav_format()]

            model_list.append(
                AIVoiceModelBase(
                    name=model_def["name"],
                    display_name=model_def.get("display_name"),
                    description=model_def.get("description"),
                    # Assign the customized capabilities object to the model.
                    capabilities=model_caps,
                    is_default=model_def.get("is_default", False),
                )
            )
        return model_list

    @classmethod
    def _is_realtime(cls, str_model: str) -> bool:
        """Whether this model speaks over a Realtime WebSocket."""
        # Normal return with the membership.
        return str_model in cls.FROZENSET_REALTIME_MODELS

    @staticmethod
    def _can_encode_audio() -> bool:
        """Whether raw audio can be encoded here: pydub and ffmpeg exist."""
        # Normal return with the check; importing pydub is left to its use.
        return importlib.util.find_spec("pydub") is not None and any(
            shutil.which(str_tool) for str_tool in ("ffmpeg", "avconv")
        )

    def _realtime_wav_format(self) -> AudioFormat:
        """The one format a Realtime model's audio needs no encoder for."""
        # Normal return with the engine's WAV entry.
        return next(
            audio_format
            for audio_format in self.common_vendor_capabilities.supported_audio_formats
            if audio_format.key == self.REALTIME_AUDIO_FORMAT_KEY
        )

    def _takes_instructions(self, str_model: str) -> bool:
        """Whether delivery instructions change how this model speaks."""
        # Normal return with the documented answer.
        return str_model not in self.FROZENSET_MODELS_WITHOUT_INSTRUCTIONS

    def _instruction_kwargs(
        self, str_model: str, str_instructions: str | None = None
    ) -> dict[str, str]:
        """
        The `instructions` request field: the caller's, else the default
        delivery; nothing for a model that does not follow them.
        """
        if not self._takes_instructions(str_model):
            # Early return: the model ignores instructions.
            return {}
        # Normal return with the field.
        return {"instructions": str_instructions or self.DEFAULT_INSTRUCTIONS}

    def _usage_kwargs(self, str_model: str) -> dict[str, str]:
        """
        The field that has the speech endpoint report its token counts. It
        sends the audio as events, the last of which holds them.
        """
        # Normal return with the field, or nothing for a model that refuses it.
        return (
            {"stream_format": "sse"}
            if str_model.startswith(self.TOKEN_BILLED_MODEL_PREFIX)
            else {}
        )

    def _billed_speech(self, str_model: str, str_text: str, bytes_body: bytes) -> bytes:
        """
        Reads the speech endpoint's answer and notes what it cost.

        Args:
            str_model: The model that spoke.
            str_text: The text it was sent.
            bytes_body: The response body: events when _usage_kwargs asked
                for them, else audio. A compatible server may ignore the
                field and send audio either way.

        Returns:
            The audio.

        Raises:
            AiProviderRequestError: The events hold an error or no audio, or
                stop before the one that ends the speech.
        """
        if not bytes_body.startswith(self.TUPLE_EVENT_PREFIXES):
            self._note_character_cost({str_model: len(str_text)})
            # Early return: the body is the audio.
            return bytes_body
        list_audio: list[bytes] = []
        str_problem: str | None = "ended the speech early"
        answer: SpeechAnswer = current_speech_answer()
        answer.billed = False
        # Loop over the events, joining their audio and keeping the usage.
        for bytes_line in bytes_body.splitlines():
            bytes_data: bytes = bytes_line.removeprefix(b"data:").strip()
            if not bytes_line.startswith(b"data:") or not bytes_data.startswith(b"{"):
                continue
            dict_event: dict[str, Any] = json.loads(bytes_data)
            if dict_event.get("audio"):
                list_audio.append(base64.b64decode(dict_event["audio"]))
                answer.billed = True
            if dict_event.get("type") == "speech.audio.done":
                str_problem = None
            dict_usage: dict[str, Any] | None = dict_event.get("usage")
            if dict_usage:
                answer.input_tokens = dict_usage.get("input_tokens")
                answer.output_tokens = dict_usage.get("output_tokens")
            if dict_event.get("type") == "error" or dict_event.get("error"):
                str_problem = f"failed: {dict_event.get('error') or dict_event}"
                break
        if str_problem is None and not list_audio:
            str_problem = "returned no audio"
        if str_problem is not None:
            raise AiProviderRequestError(
                f"OpenAI speech model {str_model} {str_problem}.",
                status_code=502,
                provider_engine=self._resolve_observability_provider_engine(),
                fallback_reason=AiFallbackReason.UNAVAILABLE,
            )
        # Normal return with the audio of every event.
        return b"".join(list_audio)

    def _note_partial_speech(
        self, str_model: str, str_text: str, bytes_body: bytes
    ) -> None:
        """Notes what a body whose connection was lost had already billed."""
        # The first bytes of an event are not audio.
        bool_event_start: bool = any(
            bytes_prefix.startswith(bytes_body)
            for bytes_prefix in self.TUPLE_EVENT_PREFIXES
        )
        if not bool_event_start:
            try:
                self._billed_speech(str_model, str_text, bytes_body)
            except (AiProviderRequestError, ValueError):
                # It stops early, perhaps inside an event. The caller gets
                # the connection's own error.
                _LOGGER.debug("openai_speech_body_incomplete")
        # Normal return after noting what arrived.
        return None

    def _build_voice_catalog(self) -> list[AIVoiceSelectionOpenAI]:
        catalog: list[AIVoiceSelectionOpenAI] = []
        voices_gender: dict[str, str | None] = {
            "alloy": "male",  #
            "ash": "female",  #
            "coral": "female",  #
            "echo": "male",  #
            "sage": "female",  #
            "shimmer": "female",  #
        }
        if self._is_realtime(self.model_name):
            # OpenAI publishes no gender for these.
            voices_gender |= dict.fromkeys(("marin", "cedar", "ballad", "verse"))
        else:
            voices_gender |= {"fable": "male", "nova": "female", "onyx": "male"}
        for vid, gender in voices_gender.items():
            catalog.append(
                AIVoiceSelectionOpenAI(
                    voice_id=vid,
                    voice_name=vid.title(),
                    language="en",
                    accent="american",
                    locale="en-US",
                    gender=gender,
                )
            )
        return catalog

    @staticmethod
    def _format_to_response_key(audio_format: AudioFormat) -> str:
        mapping = {
            "mp3": "mp3",
            "opus": "opus",
            "aac": "aac",
            "flac": "flac",
            "wav_linear16": "wav",
        }
        prefix = audio_format.key.split("_")[0]
        if prefix.startswith("wav"):
            prefix = "wav_linear16"
        if prefix not in mapping:
            raise ValueError(f"Unsupported audio format: {audio_format.key}")
        return mapping[prefix]

    def _synthesize_audio_bytes(
        self,
        *,
        text_to_convert: str,
        voice: AIVoiceSelectionOpenAI,
        audio_format: AudioFormat,
        speaking_rate: float,
        instructions: str | None = None,
    ) -> bytes:
        """
        Execute one non-streaming OpenAI TTS request and return the provider audio bytes.

        Args:
            text_to_convert: Input text that should be synthesized into speech.
            voice: Resolved OpenAI voice used for the synthesis request.
            audio_format: Caller-facing audio format that determines the OpenAI response format.
            speaking_rate: Requested OpenAI speech speed multiplier.
            instructions: How to deliver the text, in place of the default.

        Returns:
            Raw audio bytes returned by the OpenAI SDK for the completed synthesis request.
        """
        response_format: str = self._format_to_response_key(audio_format)
        model_id: str = (
            self.selected_model.name if self.selected_model else self.default_model_id
        )

        try:
            response = self.client.audio.speech.create(
                model=model_id,
                voice=voice.voice_id,
                input=text_to_convert,
                response_format=response_format,
                speed=speaking_rate,
                **self._instruction_kwargs(model_id, instructions),
                **self._usage_kwargs(model_id),
            )
            try:
                response_content: bytes = response.content
            except AttributeError:
                response_content = bytes(response)
            # Normal return with the provider audio bytes for the completed synthesis request.
            return self._billed_speech(model_id, text_to_convert, response_content)
        except AiProviderRequestError:
            raise
        except OpenAIError as error:
            _LOGGER.error(
                "OpenAI TTS API error: model=%s voice=%s error=%s",
                model_id,
                voice.voice_id,
                describe_exception(error),
            )
            raise RuntimeError(f"Text-to-speech failed (API error): {error}") from error
        except Exception as error:
            _LOGGER.error(
                "Unexpected error in text_to_voice: %s", describe_exception(error)
            )
            raise RuntimeError(
                f"Text-to-speech failed (unexpected): {error}"
            ) from error

    def _require_realtime_request(
        self,
        text_to_convert: str,
        voice: AIVoiceSelectionBase,
        audio_format: AudioFormat,
        speaking_rate: float,
    ) -> str:
        """
        Refuses, before anything is billed, what a Realtime model cannot do.

        Returns:
            The audio format's short name, such as `mp3`.

        Raises:
            ValueError: The text is blank, or the voice, speaking rate, or
                audio format is not one the selected model has.
        """
        if not text_to_convert.strip():
            raise ValueError("There is no text to speak.")
        str_model: str = self.model_name
        list_voices: list[str] = [v.voice_id for v in self.list_available_voices]
        if voice.voice_id not in list_voices:
            raise ValueError(
                f"OpenAI speech model {str_model!r} has no voice "
                f"{voice.voice_id!r}. Its voices: {', '.join(list_voices)}."
            )
        if not self.MIN_SPEED <= speaking_rate <= self.REALTIME_MAX_SPEED:
            raise ValueError(
                f"OpenAI speech model {str_model!r} takes a speaking rate from "
                f"{self.MIN_SPEED} to {self.REALTIME_MAX_SPEED}, not {speaking_rate}."
            )
        str_format: str = self._format_to_response_key(audio_format)
        if audio_format.key not in self.REALTIME_FORMAT_KEYS:
            # Another engine's format, such as WAV at 48 kHz.
            raise ValueError(
                f"OpenAI speech model {str_model!r} has no audio format "
                f"{audio_format.key!r}. Its formats: "
                f"{', '.join(sorted(self.REALTIME_FORMAT_KEYS))}."
            )
        if str_format != "wav" and not self._can_encode_audio():
            raise ValueError(
                f"OpenAI speech model {str_model!r} returns raw audio, and "
                f"{str_format} needs ffmpeg and the 'voice' extra to encode it. "
                f"Install both, or ask for {self.REALTIME_AUDIO_FORMAT_KEY}."
            )
        # Normal return with the format to encode.
        return str_format

    def _read_with_realtime(
        self,
        *,
        text_to_convert: str,
        voice: AIVoiceSelectionBase,
        audio_format: AudioFormat,
        speaking_rate: float,
        delivery: str | None,
        list_usage: list[AISpeechUsage],
    ) -> bytes:
        """
        Speaks the text with a Realtime model.

        Args:
            text_to_convert: The text, read word for word.
            voice: One of this model's voices.
            audio_format: The format to return.
            speaking_rate: Speed multiplier.
            delivery: How to deliver the text, or None for a plain reading.
            list_usage: Receives the billed tokens for the call's summary.

        Returns:
            The encoded audio.

        Raises:
            ValueError: The model has no such voice, rate, or format.
            AiProviderRequestError: OpenAI failed or kept misreading the
                text. This, and a failure to encode the audio, carry what
                the attempts were billed.
        """
        from .openai_realtime_reader import OpenAIRealtimeReader

        str_format: str = self._require_realtime_request(
            text_to_convert, voice, audio_format, speaking_rate
        )
        reader: OpenAIRealtimeReader = OpenAIRealtimeReader(
            self.client,
            str_engine=self._resolve_observability_provider_engine(),
            str_model=self.model_name,
            str_voice=voice.voice_id,
            float_speed=speaking_rate,
            str_delivery=delivery,
            bool_retry=self.retry_policy != RETRY_POLICY_NONE,
            backoff_delays=self.backoff_delays,
        )
        try:
            bytes_audio: bytes = self._encode_pcm(
                bytes(reader.read(text_to_convert).pcm), str_format
            )
        except Exception as error:
            usage_failed: AISpeechUsage = self._priced(reader.reading.usage)
            if usage_failed.input_tokens or usage_failed.output_tokens:
                # The failed call's cost report reads these.
                vars(error).update(
                    usage=usage_failed,
                    reported_usd_cost=usage_failed.usd_cost,
                    reported_cost_source=COST_SOURCE_SPEECH_TOKENS,
                )
            raise
        list_usage.append(self._priced(reader.reading.usage))
        # Normal return with the audio in the caller's format.
        return bytes_audio

    def _priced(self, usage: AISpeechUsage) -> AISpeechUsage:
        """The usage with its cost at the registry's rates."""
        # Normal return with the cost filled in, or None when unpriced.
        return usage.model_copy(
            update={
                "usd_cost": compute_speech_to_speech_cost(
                    get_model_pricing(PROVIDER_OPENAI, self.model_name), usage
                )
            }
        )

    def _encode_pcm(self, bytes_pcm: bytes, str_format: str) -> bytes:
        """24 kHz 16-bit mono PCM as a WAV file, or encoded by ffmpeg."""
        buffer: BytesIO = BytesIO()
        if str_format == "wav":
            with wave.open(buffer, "wb") as wav_writer:
                wav_writer.setnchannels(self._RAW_CHANNELS)
                wav_writer.setsampwidth(self._RAW_SAMPLE_WIDTH_BYTES)
                wav_writer.setframerate(self.REALTIME_SAMPLE_RATE_HZ)
                wav_writer.writeframes(bytes_pcm)
            # Early return with the WAV file.
            return buffer.getvalue()
        segment: AudioSegment = AudioSegment(
            data=bytes_pcm,
            sample_width=self._RAW_SAMPLE_WIDTH_BYTES,
            frame_rate=self.REALTIME_SAMPLE_RATE_HZ,
            channels=self._RAW_CHANNELS,
        )
        segment.export(buffer, **self.DICT_FFMPEG_EXPORT_BY_FORMAT[str_format])
        # Normal return with the encoded file.
        return buffer.getvalue()

    def _stream_audio_bytes(
        self,
        *,
        text_to_convert: str,
        voice: AIVoiceSelectionOpenAI,
        audio_format: AudioFormat,
    ) -> bytes:
        """
        Execute one streaming OpenAI TTS request and return the aggregated audio bytes.

        Args:
            text_to_convert: Input text that should be synthesized into speech.
            voice: Resolved OpenAI voice used for the synthesis request.
            audio_format: Caller-facing audio format that determines the OpenAI response format.

        Returns:
            Combined audio bytes aggregated from the streaming OpenAI SDK response.
        """
        model_id: str = (
            self.selected_model.name if self.selected_model else self.default_model_id
        )
        # Streaming goes through with_streaming_response; speech.create() takes no
        # `stream` argument in any openai 2.x release and raises TypeError if given one.
        with self.client.audio.speech.with_streaming_response.create(
            model=model_id,
            voice=voice.voice_id,
            input=text_to_convert,
            response_format=self._format_to_response_key(audio_format),
            speed=1.0,
            **self._instruction_kwargs(model_id),
            **self._usage_kwargs(model_id),
        ) as response:
            list_body: list[bytes] = []
            try:
                # Loop over the body as it arrives, keeping what came.
                for bytes_piece in response.iter_bytes():
                    list_body.append(bytes_piece)
            except Exception:
                self._note_partial_speech(
                    model_id, text_to_convert, b"".join(list_body)
                )
                raise
            combined_audio_bytes: bytes = self._billed_speech(
                model_id, text_to_convert, b"".join(list_body)
            )
        if not is_hex_enabled():
            self._play_bytes(combined_audio_bytes)
        # Normal return with the fully aggregated streaming audio payload.
        return combined_audio_bytes

    def text_to_voice(
        self,
        *,
        text_to_convert: str,
        voice: AIVoiceSelectionOpenAI,
        audio_format: AudioFormat,
        speaking_rate: float = 1.0,
        use_ssml: bool = False,  # ignored
    ) -> bytes:
        # Normal return with caller-facing audio bytes.
        return self._observed_text_to_voice(
            operation="text_to_voice",
            text_to_convert=text_to_convert,
            voice=voice,
            audio_format=audio_format,
            speaking_rate=speaking_rate,
            use_ssml=use_ssml,
        )

    def text_to_voice_with_emotion_prompt(
        self,
        *,
        emotion_prompt: str | None,
        text_to_convert: str,
        voice: AIVoiceSelectionOpenAI,
        audio_format: AudioFormat,
        speaking_rate: float = 1.0,
    ) -> bytes:
        """
        Speaks the text with the delivery the prompt describes, which
        replaces the default delivery. A blank prompt is text_to_voice.

        Raises:
            NotImplementedError: The selected model does not follow
                delivery instructions (`supports_emotion_control`).
        """
        str_prompt: str = (emotion_prompt or "").strip()
        if str_prompt and not self._takes_instructions(self.model_name):
            raise NotImplementedError(
                f"OpenAI speech model {self.model_name!r} does not support "
                "emotion/style prompts; gpt-realtime-2.1-mini does."
            )
        # Normal return with caller-facing audio bytes.
        return self._observed_text_to_voice(
            operation="text_to_voice_with_emotion_prompt",
            text_to_convert=text_to_convert,
            voice=voice,
            audio_format=audio_format,
            speaking_rate=speaking_rate,
            emotion_prompt=str_prompt or None,
        )

    def _observed_text_to_voice(
        self,
        *,
        operation: str,
        text_to_convert: str,
        voice: AIVoiceSelectionOpenAI,
        audio_format: AudioFormat,
        speaking_rate: float,
        use_ssml: bool = False,
        emotion_prompt: str | None = None,
    ) -> bytes:
        """One synthesis call with its observability events."""
        dict_input_metadata = self._build_tts_observability_input_metadata(
            text_to_convert=text_to_convert,
            voice=voice,
            audio_format=audio_format,
            speaking_rate=speaking_rate,
            use_ssml=use_ssml,
            bool_is_streaming=False,
            emotion_prompt=emotion_prompt,
        )
        list_usage: list[AISpeechUsage] = []

        def _speak() -> bytes:
            if self._is_realtime(self.model_name):
                # Early return with a Realtime model's audio.
                return self._read_with_realtime(
                    text_to_convert=text_to_convert,
                    voice=voice,
                    audio_format=audio_format,
                    speaking_rate=speaking_rate,
                    delivery=emotion_prompt,
                    list_usage=list_usage,
                )
            # Normal return with the speech endpoint's audio.
            return self._synthesize_audio_bytes(
                text_to_convert=text_to_convert,
                voice=voice,
                audio_format=audio_format,
                speaking_rate=speaking_rate,
                instructions=emotion_prompt,
            )

        audio_bytes: bytes = self._execute_voice_call_with_observability(
            operation=operation,
            dict_input_metadata=dict_input_metadata,
            callable_execute=_speak,
            callable_build_result_summary=lambda output_audio_bytes, provider_elapsed_ms: self._summarize_speech(
                output_audio_bytes, provider_elapsed_ms, audio_format, list_usage
            ),
        )
        # Normal return with caller-facing audio bytes after optional observability wrapping.
        return audio_bytes

    def _summarize_speech(
        self,
        bytes_audio: bytes,
        provider_elapsed_ms: float,
        audio_format: AudioFormat,
        list_usage: list[AISpeechUsage],
    ) -> AiApiCallResultSummaryModel:
        """
        One call's output event. A Realtime model reports its tokens, so its
        calls carry token counts and a dollar cost; the speech endpoint
        reports neither.
        """
        summary: AiApiCallResultSummaryModel = (
            self._build_tts_observability_result_summary(
                observed_result=AiApiObservedTtsResultModel(
                    return_value=bytes_audio,
                    output_audio_byte_count=len(bytes_audio),
                    dict_metadata={"output_audio_format": audio_format.key},
                ),
                provider_elapsed_ms=provider_elapsed_ms,
            )
        )
        if not list_usage:
            # Early return: the speech endpoint reported no usage.
            return summary
        usage: AISpeechUsage = list_usage[0]
        # Normal return with the billed tokens and their cost.
        return replace(
            summary,
            input_token_count=usage.input_tokens,
            input_token_count_source=TOKEN_COUNT_SOURCE_PROVIDER,
            output_token_count=usage.output_tokens,
            output_token_count_source=TOKEN_COUNT_SOURCE_PROVIDER,
            provider_prompt_tokens=usage.input_tokens,
            provider_completion_tokens=usage.output_tokens,
            provider_cached_input_tokens=usage.cached_input_tokens or None,
            provider_total_tokens=usage.input_tokens + usage.output_tokens,
            provider_reported_usd_cost=usage.usd_cost,
            provider_reported_cost_source=(
                COST_SOURCE_SPEECH_TOKENS if usage.usd_cost is not None else None
            ),
        )

    def stream_audio(
        self, text: str, voice: AIVoiceSelectionOpenAI | None = None
    ) -> bytes:
        chosen_voice: AIVoiceSelectionOpenAI = (
            voice or self.selected_voice or self.get_default_voice()
        )
        output_audio_format: AudioFormat = self.default_audio_format
        dict_input_metadata = self._build_tts_observability_input_metadata(
            text_to_convert=text,
            voice=chosen_voice,
            audio_format=output_audio_format,
            speaking_rate=1.0,
            use_ssml=False,
            bool_is_streaming=True,
        )
        list_usage: list[AISpeechUsage] = []

        def _speak() -> bytes:
            if not self._is_realtime(self.model_name):
                # Early return with the speech endpoint's audio.
                return self._stream_audio_bytes(
                    text_to_convert=text,
                    voice=chosen_voice,
                    audio_format=output_audio_format,
                )
            bytes_audio: bytes = self._read_with_realtime(
                text_to_convert=text,
                voice=chosen_voice,
                audio_format=output_audio_format,
                speaking_rate=1.0,
                delivery=None,
                list_usage=list_usage,
            )
            self.play(bytes_audio)
            # Normal return with a Realtime model's audio.
            return bytes_audio

        audio_bytes: bytes = self._execute_voice_call_with_observability(
            operation="stream_audio",
            dict_input_metadata=dict_input_metadata,
            callable_execute=_speak,
            callable_build_result_summary=lambda output_audio_bytes, provider_elapsed_ms: self._summarize_speech(
                output_audio_bytes, provider_elapsed_ms, output_audio_format, list_usage
            ),
        )
        # Normal return with aggregated streaming audio bytes after optional observability wrapping.
        return audio_bytes

    def speech_to_text(self, audio_bytes: bytes, language: str | None = None) -> str:
        """
        Convert audio bytes to text using OpenAI's Whisper model, with automatic
        chunking for large inputs (30 s windows, 5 s overlap).
        :param audio_bytes: The audio data in bytes.
        :param language: Optional language code (e.g., 'en', 'es'). Defaults to 'en'.
        :return: The full stitched transcript.
        """
        logger = logging.getLogger(__name__)

        enforce_model_lifecycle(PROVIDER_OPENAI, self.STT_MODEL)

        # Load audio into a time-addressable segment
        try:
            audio = decode_audio(audio_bytes)
        # get_CouldntDecodeError() is evaluated only while handling the
        # exception, so importing this module never pulls in pydub.
        except get_CouldntDecodeError() as exc:
            logger.error("Failed to decode audio: %s", describe_exception(exc))
            raise ValueError(f"Could not decode audio: {exc}") from exc
        except AiProviderDependencyUnavailableError:
            raise
        except Exception as exc:
            logger.error("Unexpected error loading audio: %s", describe_exception(exc))
            raise RuntimeError(f"Unexpected error loading audio: {exc}") from exc

        # Normal return with the transcript.
        return self._execute_transcription(
            audio_bytes=audio_bytes,
            model_name=self.STT_MODEL,
            callable_execute=lambda note_answer: self._transcribe_windows(
                audio, language, note_answer
            ),
        )

    def _transcribe_windows(
        self,
        audio: AudioSegment,
        language: str | None,
        note_answer: Callable[[float | None], None],
    ) -> str:
        """Transcribes decoded audio in 30 s windows with 5 s overlap."""
        logger = logging.getLogger(__name__)
        chunk_length_s = 30
        overlap_s = 5

        total_ms = len(audio)
        chunk_ms = chunk_length_s * 1000
        overlap_ms = overlap_s * 1000

        transcripts: list[str] = []
        start = 0

        while start < total_ms:
            end = min(start + chunk_ms, total_ms)
            segment = audio[start:end]

            # Export slice to WAV in memory
            try:
                buf = BytesIO()
                segment.export(buf, format="wav")
                buf.seek(0)
                buf.name = f"audio_{start}_{end}.wav"
            except OSError as exc:
                logger.error(
                    "Failed to export audio segment: %s", describe_exception(exc)
                )
                raise RuntimeError(f"Failed to export audio segment: {exc}") from exc

            max_retries = 3
            attempt = 0
            while True:
                try:
                    resp = self.client.audio.transcriptions.create(
                        file=buf,
                        model=self.STT_MODEL,
                        response_format="text",
                        language=language or "en",
                    )
                    note_answer(len(segment) / 1000)
                    transcripts.append(
                        resp.text
                        if isinstance(resp, TranscriptionCreateResponse)
                        else resp
                    )
                    break
                except BadRequestError as exc:
                    logger.error(
                        "OpenAI bad request error: %s", describe_exception(exc)
                    )
                    raise RuntimeError(f"OpenAI bad request error: {exc}") from exc
                except RateLimitError as exc:
                    attempt += 1
                    if attempt > max_retries:
                        logger.error(
                            "Exceeded retry limit due to rate limit: %s",
                            describe_exception(exc),
                        )
                        raise RuntimeError(
                            f"Exceeded retry limit ({max_retries}) due to rate limit: {exc}"
                        ) from exc
                    backoff = 2**attempt
                    logger.warning(
                        "Rate limit hit, backing off for %s seconds (attempt %s)",
                        backoff,
                        attempt,
                    )
                    sleep(backoff)
                    buf.seek(0)
                    continue
                except OpenAIError as exc:
                    logger.error("OpenAI API error: %s", describe_exception(exc))
                    raise RuntimeError(f"OpenAI API error: {exc}") from exc
                except Exception as exc:
                    logger.error(
                        "Unexpected error during transcription: %s",
                        describe_exception(exc),
                    )
                    raise RuntimeError(
                        f"Unexpected error during transcription: {exc}"
                    ) from exc

            # Advance window (preserve overlap)
            start += chunk_ms - overlap_ms

        return " ".join(transcripts)
