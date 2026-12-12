# src/ai_api_unified/voice/ai_voice_openai.py
"""OpenAI Text-to-Speech implementation of :class:`AIVoiceBase`."""

from __future__ import annotations

import logging
from io import BytesIO
from time import sleep
from typing import Any, ClassVar

from openai import AsyncOpenAI, BadRequestError, OpenAIError, RateLimitError
from openai.types.audio import (
    TranscriptionCreateResponse,
)
from pydantic import Field, PrivateAttr
from ai_api_unified.ai_base import RETRY_POLICY_DEFAULT
from ai_api_unified.ai_openai_base import (
    AIOpenAIBase,
    DEFAULT_OPENAI_USER,
)
from ai_api_unified.util._lazy_pydub import AudioSegment, get_CouldntDecodeError

from .ai_voice_base import (
    AiApiObservedTtsResultModel,
    AIVoiceBase,
    AIVoiceCapabilities,
    AIVoiceModelBase,
    AIVoiceSelectionBase,
)
from .audio_models import AudioFormat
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
    STT_MODEL: ClassVar[str] = "gpt-transcribe"
    # Every model honors speed, gpt-4o-mini-tts included.
    MIN_SPEED: ClassVar[float] = 0.25
    MAX_SPEED: ClassVar[float] = 4.0
    # Delivery instructions have no effect on these models.
    FROZENSET_MODELS_WITHOUT_INSTRUCTIONS: ClassVar[frozenset[str]] = frozenset(
        {"tts-1", "tts-1-hd"}
    )
    _MODEL_DEFINITIONS: ClassVar[list[dict[str, Any]]] = [
        {
            "name": "tts-1-hd",
            "display_name": "OpenAI High Definition TTS model",
            "description": "Deprecated: OpenAI shuts it down on 2027-01-06. "
            "Highest quality; twice the price of tts-1.",
            "is_default": True,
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

    default_model_id: str = Field("tts-1-hd", description="Default OpenAI TTS model")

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

        self.default_audio_format: AudioFormat = next(
            fmt for fmt in self.list_output_formats if fmt.key == "flac_24000"
        )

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

        self.list_available_voices: list[AIVoiceSelectionOpenAI] = (
            self._build_voice_catalog()
        )
        if self.list_available_voices:
            first_voice = self.list_available_voices[0]
            self.selected_voice = AIVoiceSelectionOpenAI(
                voice_id=first_voice.voice_id, voice_name=first_voice.voice_name
            )
        else:
            self.selected_voice = None

        self.list_models_capabilities = self._initialize_models_and_capabilities()

        self.selected_model: AIVoiceModelBase = self._select_model(model_name)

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

    def _build_voice_catalog(self) -> list[AIVoiceSelectionOpenAI]:
        catalog: list[AIVoiceSelectionOpenAI] = []
        voices_gender = {
            "alloy": "male",  #
            "ash": "female",  #
            "coral": "female",  #
            "echo": "male",  #
            "fable": "male",  #
            "nova": "female",  #
            "onyx": "male",  #
            "sage": "female",  #
            "shimmer": "female",  #
            # "ballad": "female", # This is not available
        }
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
            )
            try:
                response_content: bytes = response.content
            except AttributeError:
                response_content = bytes(response)
            # Normal return with the provider audio bytes for the completed synthesis request.
            return response_content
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
        ) as response:
            combined_audio_bytes: bytes = b"".join(
                chunk for chunk in response.iter_bytes()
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
                "emotion/style prompts; gpt-4o-mini-tts does."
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
        audio_bytes: bytes = self._execute_voice_call_with_observability(
            operation=operation,
            dict_input_metadata=dict_input_metadata,
            callable_execute=lambda: self._synthesize_audio_bytes(
                text_to_convert=text_to_convert,
                voice=voice,
                audio_format=audio_format,
                speaking_rate=speaking_rate,
                instructions=emotion_prompt,
            ),
            callable_build_result_summary=lambda output_audio_bytes, provider_elapsed_ms: self._build_tts_observability_result_summary(
                observed_result=AiApiObservedTtsResultModel(
                    return_value=output_audio_bytes,
                    output_audio_byte_count=len(output_audio_bytes),
                    dict_metadata={"output_audio_format": audio_format.key},
                ),
                provider_elapsed_ms=provider_elapsed_ms,
            ),
        )
        # Normal return with caller-facing audio bytes after optional observability wrapping.
        return audio_bytes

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
        audio_bytes: bytes = self._execute_voice_call_with_observability(
            operation="stream_audio",
            dict_input_metadata=dict_input_metadata,
            callable_execute=lambda: self._stream_audio_bytes(
                text_to_convert=text,
                voice=chosen_voice,
                audio_format=output_audio_format,
            ),
            callable_build_result_summary=lambda output_audio_bytes, provider_elapsed_ms: self._build_tts_observability_result_summary(
                observed_result=AiApiObservedTtsResultModel(
                    return_value=output_audio_bytes,
                    output_audio_byte_count=len(output_audio_bytes),
                    dict_metadata={"output_audio_format": output_audio_format.key},
                ),
                provider_elapsed_ms=provider_elapsed_ms,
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
        chunk_length_s = 30
        overlap_s = 5

        # Load audio into a time-addressable segment
        try:
            audio = AudioSegment.from_file(BytesIO(audio_bytes))
        # get_CouldntDecodeError() is evaluated only while handling the
        # exception, so importing this module never pulls in pydub.
        except get_CouldntDecodeError() as exc:
            logger.error("Failed to decode audio: %s", describe_exception(exc))
            raise ValueError(f"Could not decode audio: {exc}") from exc
        except Exception as exc:
            logger.error("Unexpected error loading audio: %s", describe_exception(exc))
            raise RuntimeError(f"Unexpected error loading audio: {exc}") from exc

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
