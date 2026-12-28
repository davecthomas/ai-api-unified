# src/ai_api_unified/voice/ai_voice_google.py
"""Google Gemini text-to-speech.
Gemini 3.8 TTS models (the default, gemini-3.8-flash-tts, and
gemini-3.8-flash-lite-tts) synthesize through the Gemini API with
google-genai: the Gemini Developer API with an API key, or Agent Platform
(Vertex AI) with a service account. The older Gemini TTS models, which
Google retires in 2027, synthesize through the Google Cloud Text-to-Speech
API.
Authentication defaults to ``GOOGLE_AUTH_METHOD=api_key`` using
``GOOGLE_GEMINI_API_KEY``. Service-account / ADC flows remain available by
setting ``GOOGLE_AUTH_METHOD=service_account``; the key file named by
``GOOGLE_APPLICATION_CREDENTIALS`` (in ``.env`` or exported) is used when set,
otherwise Application Default Credentials. All voice synthesis requests use standard TTS input
(text).

Reference: https://cloud.google.com/text-to-speech/docs
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from email.message import Message
from io import BytesIO
import logging
import math
import time
import wave
from typing import Any, ClassVar

from google.api_core import exceptions as gexc
from google.api_core.client_options import ClientOptions
from google.cloud import speech_v1p1beta1 as speech
from google.cloud import texttospeech
from google.genai import types as genai_types
from pydantic import PrivateAttr
from ai_api_unified.ai_google_base import AIGoogleBase
from ai_api_unified.ai_provider_exceptions import (
    AiFallbackReason,
    AiProviderRefusalError,
    AiProviderRequestError,
    AiProviderRuntimeError,
)
from ai_api_unified.engine_models import (
    DICT_TTS_MAX_SPEAKERS,
    FROZENSET_AUDIO_CHUNK_TTS_MODELS,
    GOOGLE_CLOUD_STT_MODEL,
)
from ai_api_unified.middleware.request_cost import note_billed_answers
from ai_api_unified.pricing.pricing_registry import (
    PROVIDER_GOOGLE,
    enforce_model_lifecycle,
)
from ai_api_unified.util._lazy_pydub import (
    AudioSegment,
    decode_audio,
    get_CouldntDecodeError,
)
from ai_api_unified.util.env_settings import EnvSettings
from ai_api_unified.util.log_safety import describe_exception
from ai_api_unified.voice.ai_voice_base import (
    AiApiObservedTtsResultModel,
    AIVoiceBase,
    AIVoiceCapabilities,
    AIVoiceDialogueTurn,
    AIVoiceModelBase,
    AIVoiceSelectionBase,
)
from ai_api_unified.voice.ai_voice_google_gemini_voices import (
    GEMINI_LOCALES,
    GEMINI_VOICE_NAMES,
)
from ai_api_unified.voice.audio_models import AudioFormat
from ai_api_unified.voice.speech_answer import SpeechAnswer, current_speech_answer

_LOGGER: logging.Logger = logging.getLogger(__name__)


class AIVoiceSelectionGoogle(AIVoiceSelectionBase):
    """Google Gemini TTS voice selection container."""


class AIVoiceGoogle(AIVoiceBase, AIGoogleBase):
    """Google AI Gemini TTS implementation."""

    MIN_SPEED: ClassVar[float] = 0.25
    MAX_SPEED: ClassVar[float] = 2.0
    _STATIC_LATENCY_SECONDS: ClassVar[float] = 0.13
    _SMOOTHING_RATIO: ClassVar[float] = 0.75

    DEFAULT_TTS_MODEL: ClassVar[str] = "gemini-3.8-flash-tts"
    FALLBACK_TTS_MODEL: ClassVar[str] = "gemini-3.8-flash-lite-tts"
    # Models the Gemini API serves through generate_content; Cloud
    # Text-to-Speech refuses them.
    TUPLE_GENERATE_CONTENT_TTS_MODELS: ClassVar[tuple[str, ...]] = (
        "gemini-3.8-flash-tts",
        "gemini-3.8-flash-lite-tts",
    )
    # The Gemini API's audio when its MIME type names no rate.
    GEMINI_API_TTS_SAMPLE_RATE_HZ: ClassVar[int] = 24_000
    # Google's count for speech: https://aistudio.google.com/docs/pricing
    AUDIO_TOKENS_PER_SECOND: ClassVar[int] = 25
    CHARACTERS_PER_TOKEN: ClassVar[int] = 4
    WAV_HEADER_BYTES: ClassVar[int] = 44
    # The finish reasons of speech that covers the whole text.
    FROZENSET_WHOLE_FINISH_REASONS: ClassVar[frozenset[str]] = frozenset(
        {"STOP", "FINISH_REASON_UNSPECIFIED"}
    )
    # What the Gemini API streams: raw 16-bit mono PCM.
    AUDIO_CHUNK_FORMAT: ClassVar[AudioFormat] = AudioFormat(
        key="pcm_24000",
        description="Raw 16-bit little-endian mono PCM - 24 kHz, no header",
        file_extension=".pcm",
        sample_rate_hz=24_000,
    )
    _PCM_MIME_TYPE: ClassVar[str] = "audio/l16"
    _WAV_LINEAR16_24K_SAMPLE_RATE_HZ: ClassVar[int] = 24_000
    LIST_IDENTIFYING_GEMINI_TTS_MODELS: ClassVar[list[str]] = ["gemini", "tts"]
    STT_MAX_SYNC_REQUEST_BYTES: ClassVar[int] = 10 * 1024 * 1024
    STT_DEFAULT_CHUNK_LENGTH_MS: ClassVar[int] = 30_000
    STT_DEFAULT_OVERLAP_MS: ClassVar[int] = 0

    _MODEL_DEFINITIONS: ClassVar[list[dict[str, str]]] = [
        {
            "name": "gemini-3.8-flash-tts",
            "display_name": "Gemini 3.8 Flash TTS",
            "description": "Gemini speech with instruction prompts.",
            "is_default": True,
        },
        {
            "name": "gemini-3.8-flash-lite-tts",
            "display_name": "Gemini 3.8 Flash-Lite TTS",
            "description": "Lower-cost Gemini speech with instruction prompts.",
            "is_default": False,
        },
        {
            "name": "gemini-2.5-pro-tts",
            "display_name": "Gemini 2.5 Pro TTS",
            "description": "Deprecated: Google retires it on 2027-06-15. Use "
            "gemini-3.8-flash-tts.",
            "is_default": False,
        },
        {
            "name": "gemini-2.5-flash-tts",
            "display_name": "Gemini 2.5 Flash TTS",
            "description": "Deprecated: Google retires it on 2027-06-15. Use "
            "gemini-3.8-flash-tts.",
            "is_default": False,
        },
        {
            "name": "gemini-3.1-flash-tts-preview",
            "display_name": "Gemini 3.1 Flash TTS (Preview)",
            "description": "Deprecated: Google retired it on 2026-12-18. Use "
            "gemini-3.8-flash-tts.",
            "is_default": False,
        },
    ]

    _DEFAULT_LANGUAGE: ClassVar[str] = "en"
    _DEFAULT_LOCALE: ClassVar[str] = "en-US"
    _DEFAULT_ACCENT: ClassVar[str | None] = None
    _DEFAULT_SPEAKING_RATE: ClassVar[float] = 1.0

    _tts_client: texttospeech.TextToSpeechClient | None = PrivateAttr(default=None)
    # The google-genai client for the Gemini 3.8 TTS models, built at their
    # first synthesis.
    _genai_tts_client: Any = PrivateAttr(default=None)
    _env: EnvSettings | None = PrivateAttr(default=None)
    # A per-call key, which forces API-key auth for this client alone.
    _api_key: str | None = PrivateAttr(default=None)

    def __init__(
        self,
        engine: str,
        api_key: str | None = None,
        model_name: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(engine=engine, **kwargs)
        self._env = EnvSettings()
        if api_key is not None:
            if not api_key.strip():
                raise RuntimeError("The api_key passed to AIVoiceGoogle is blank.")
            self._api_key = api_key.strip()

        if self._tts_client is None:
            try:
                self._tts_client = self._create_tts_client()
            except Exception as init_error:
                _LOGGER.error(
                    "Failed to initialize Google Text-to-Speech client: %s",
                    init_error,
                    exc_info=True,
                )
                raise

        configured_model_setting: str | None = self._get_env_settings().get_setting(
            "DEFAULT_GEMINI_TTS_MODEL",
            self.DEFAULT_TTS_MODEL,
        )
        available_model_names: set[str] = {
            model_definition["name"] for model_definition in self._MODEL_DEFINITIONS
        }
        resolved_model: str = (
            configured_model_setting
            if configured_model_setting
            else self.DEFAULT_TTS_MODEL
        )
        if resolved_model not in available_model_names:
            _LOGGER.warning(
                "Unknown Gemini TTS model '%s'. Falling back to %s.",
                resolved_model,
                self.DEFAULT_TTS_MODEL,
            )
            resolved_model = self.DEFAULT_TTS_MODEL
        self.default_model_id: str = resolved_model

        self.list_output_formats: list[AudioFormat] = self._build_output_formats()
        self.default_audio_format: AudioFormat = self._determine_default_format()

        self.common_vendor_capabilities: AIVoiceCapabilities = (
            self._build_common_capabilities()
        )
        self.list_models_capabilities: list[AIVoiceModelBase] = (
            self._initialize_models_and_capabilities()
        )
        for model_entry in self.list_models_capabilities:
            model_entry.is_default = model_entry.name == self.default_model_id
        # A deprecated model logs its retirement date and replacement.
        self.selected_model = self._select_model(model_name)

        self.list_available_voices: list[AIVoiceSelectionGoogle] = (
            self._build_voice_catalog()
        )
        self.selected_voice: AIVoiceSelectionGoogle = self._resolve_voice(None)

        self.dict_model_prices: dict[str, float] | None = None

    def _get_google_auth_method(self) -> str:
        """
        Returns the active Google auth method for voice operations. A
        per-call key forces API-key auth.
        """
        if self._api_key is not None:
            # Early return: the per-call key decides the auth method.
            return self.GOOGLE_AUTH_METHOD_API_KEY
        return self._resolve_google_auth_method(self._get_env_settings())

    def _get_env_settings(self) -> EnvSettings:
        """
        Returns the lazily initialized EnvSettings instance for this client.
        """
        if self._env is None:
            self._env = EnvSettings()
        return self._env

    def _get_google_api_key(self) -> str:
        """
        Returns the configured Google API key for API-key voice auth.
        """
        if self._api_key is not None:
            # Early return with the per-call key; the setting is not read.
            return self._api_key
        api_key: str | None = self._get_env_settings().get_setting(
            "GOOGLE_GEMINI_API_KEY",
            None,
        )
        if not api_key:
            raise RuntimeError(
                "GOOGLE_GEMINI_API_KEY is not set but GOOGLE_AUTH_METHOD=api_key."
            )
        return api_key

    def _create_tts_client(self) -> texttospeech.TextToSpeechClient:
        """
        Creates a Google Text-to-Speech client using the configured auth mode.
        """
        if self._get_google_auth_method() == self.GOOGLE_AUTH_METHOD_API_KEY:
            return texttospeech.TextToSpeechClient(
                client_options=ClientOptions(api_key=self._get_google_api_key())
            )
        return texttospeech.TextToSpeechClient(
            credentials=self._load_service_account_credentials(self._get_env_settings())
        )

    def _create_stt_client(self) -> speech.SpeechClient:
        """
        Creates a Google Speech-to-Text client using the configured auth mode.
        """
        if self._get_google_auth_method() == self.GOOGLE_AUTH_METHOD_API_KEY:
            return speech.SpeechClient(
                client_options=ClientOptions(api_key=self._get_google_api_key())
            )
        return speech.SpeechClient(
            credentials=self._load_service_account_credentials(self._get_env_settings())
        )

    def _build_output_formats(self) -> list[AudioFormat]:
        list_formats: list[AudioFormat] = [
            AudioFormat(
                key="mp3_24000",
                description="MP3 - 24 kHz (CBR 64 kbps)",
                file_extension=".mp3",
                sample_rate_hz=self._MP3_SAMPLE_RATE_HZ,
            ),
            AudioFormat(
                key="ogg_opus_24000",
                description="Ogg-Opus - 24 kHz (64 kbps VBR)",
                file_extension=".ogg",
                sample_rate_hz=self._OGG_SAMPLE_RATE_HZ,
            ),
            AudioFormat(
                key="wav_linear16_24000",
                description="WAV (Linear16 - 24 kHz)",
                file_extension=".wav",
                sample_rate_hz=self._WAV_LINEAR16_24K_SAMPLE_RATE_HZ,
            ),
            AudioFormat(
                key="mulaw_8000",
                description="mu-law - 8 kHz (telephony)",
                file_extension=".wav",
                sample_rate_hz=self._MULAW_SAMPLE_RATE_HZ,
            ),
            AudioFormat(
                key=self._DEFAULT_AUDIO_FORMAT_KEY,
                description="WAV (Linear16 - 48 kHz)",
                file_extension=".wav",
                sample_rate_hz=self._LINEAR16_SAMPLE_RATE_HZ,
            ),
        ]
        return list_formats

    def _determine_default_format(self) -> AudioFormat:
        for audio_format in self.list_output_formats:
            if audio_format.key == self._DEFAULT_AUDIO_FORMAT_KEY:
                return audio_format
        return self.list_output_formats[0]

    def _build_common_capabilities(self) -> AIVoiceCapabilities:
        return AIVoiceCapabilities(
            supports_ssml=False,
            supports_streaming=False,
            supports_speech_to_text=True,
            supported_languages=[self._DEFAULT_LANGUAGE],
            supported_locales=[self._DEFAULT_LOCALE],
            supported_audio_formats=self.list_output_formats,
            supports_custom_voice=False,
            supports_emotion_control=True,
            supports_prosody_settings=False,
            supports_viseme_events=False,
            supports_word_timestamps=False,
            supports_batch_synthesis=False,
            supports_pronunciation_lexicon=False,
            supports_audio_profiles=False,
            # No Gemini TTS model takes a rate; synthesis ignores it.
            min_speaking_rate=None,
            max_speaking_rate=None,
        )

    def _initialize_models_and_capabilities(self) -> list[AIVoiceModelBase]:
        list_models: list[AIVoiceModelBase] = []
        for model_def in self._MODEL_DEFINITIONS:
            model_capabilities: AIVoiceCapabilities = (
                self.common_vendor_capabilities.model_copy(deep=True)
            )
            model_capabilities.supports_emotion_control = True
            if model_def["name"] in FROZENSET_AUDIO_CHUNK_TTS_MODELS:
                model_capabilities.audio_chunk_format = self.AUDIO_CHUNK_FORMAT
            model_capabilities.max_speakers = DICT_TTS_MAX_SPEAKERS.get(
                model_def["name"], 1
            )
            list_models.append(
                AIVoiceModelBase(
                    name=model_def["name"],
                    display_name=model_def.get("display_name"),
                    description=model_def.get("description"),
                    capabilities=model_capabilities,
                    is_default=model_def.get("is_default", False),
                )
            )
        return list_models

    def _build_voice_catalog(self) -> list[AIVoiceSelectionGoogle]:
        target_model: str | None = (
            self.selected_model.name if self.selected_model else self.default_model_id
        )
        if self.is_gemini_tts_model(target_model):
            return self._build_gemini_voice_catalog()

        list_voices: list[AIVoiceSelectionGoogle] = []

        try:
            if self._tts_client is None:
                self._tts_client = self._create_tts_client()

            response: texttospeech.ListVoicesResponse = self._tts_client.list_voices()

            for voice_metadata in response.voices:
                voice_id: str = voice_metadata.name
                if not voice_id:
                    continue

                language_codes: list[str] = list(
                    voice_metadata.language_codes or [self._DEFAULT_LOCALE]
                )
                ssml_gender: str | None = None
                if (
                    voice_metadata.ssml_gender
                    and voice_metadata.ssml_gender
                    != texttospeech.SsmlVoiceGender.SSML_VOICE_GENDER_UNSPECIFIED
                ):
                    ssml_gender = texttospeech.SsmlVoiceGender(
                        voice_metadata.ssml_gender
                    ).name.lower()

                for language_code in language_codes:
                    normalized_locale: str = language_code or self._DEFAULT_LOCALE
                    normalized_language: str = normalized_locale.split("-")[0]
                    list_voices.append(
                        AIVoiceSelectionGoogle(
                            voice_id=voice_id,
                            voice_name=voice_id,
                            language=normalized_language,
                            accent=None,
                            locale=normalized_locale,
                            gender=ssml_gender,
                        )
                    )

        except Exception as voice_error:
            _LOGGER.error(
                "Failed to retrieve voices from Google Text-to-Speech: %s",
                voice_error,
                exc_info=True,
            )
            raise

        if not list_voices:
            raise RuntimeError("Google Text-to-Speech returned no available voices.")

        return list_voices

    def is_gemini_tts_model(self, model_name: str | None) -> bool:
        """
        Check if the provided model name should use the Gemini static catalog.
        """
        if model_name is None:
            return False
        normalized_name: str = model_name.lower()
        return all(
            token in normalized_name
            for token in self.LIST_IDENTIFYING_GEMINI_TTS_MODELS
        )

    def _build_gemini_voice_catalog(self) -> list[AIVoiceSelectionGoogle]:
        """
        Construct every documented Gemini voice/locale combination.
        """
        list_voices: list[AIVoiceSelectionGoogle] = []
        for voice_name, voice_gender in GEMINI_VOICE_NAMES:
            for locale_code in GEMINI_LOCALES:
                language_code: str = (
                    locale_code.split("-")[0] if "-" in locale_code else locale_code
                )
                list_voices.append(
                    AIVoiceSelectionGoogle(
                        voice_id=voice_name,
                        voice_name=voice_name,
                        language=language_code,
                        accent=None,
                        locale=locale_code,
                        gender=voice_gender,
                    )
                )
        return list_voices

    def _resolve_voice(
        self,
        voice: AIVoiceSelectionBase | None,
    ) -> AIVoiceSelectionGoogle:
        if voice is None or not getattr(voice, "voice_id", ""):
            if not self.list_available_voices:
                raise RuntimeError("No voices available for Google Gemini TTS.")
            default_voice: AIVoiceSelectionGoogle = self.list_available_voices[0]
            return default_voice
        return AIVoiceSelectionGoogle(
            voice_id=voice.voice_id,
            voice_name=voice.voice_name,
            language=voice.language if voice.language else self._DEFAULT_LANGUAGE,
            accent=voice.accent,
            locale=voice.locale if voice.locale else self._DEFAULT_LOCALE,
            gender=voice.gender if voice.gender else None,
        )

    def text_to_voice(
        self,
        *,
        text_to_convert: str,
        voice: AIVoiceSelectionGoogle,
        audio_format: AudioFormat,
        speaking_rate: float = _DEFAULT_SPEAKING_RATE,
        use_ssml: bool = False,
    ) -> bytes:
        if use_ssml:
            _LOGGER.warning(
                "SSML is not supported for Google Gemini TTS; ignoring flag.",
            )
        if speaking_rate != self._DEFAULT_SPEAKING_RATE:
            _LOGGER.warning(
                "Google Gemini TTS ignores speaking_rate adjustments; value %s will be ignored.",
                speaking_rate,
            )
        resolved_voice: AIVoiceSelectionGoogle = self._resolve_voice(voice)
        dict_input_metadata = self._build_tts_observability_input_metadata(
            text_to_convert=text_to_convert,
            voice=resolved_voice,
            audio_format=audio_format,
            speaking_rate=self._DEFAULT_SPEAKING_RATE,
            use_ssml=False,
            bool_is_streaming=False,
        )
        audio_bytes: bytes = self._execute_voice_call_with_observability(
            operation="text_to_voice",
            dict_input_metadata=dict_input_metadata,
            callable_execute=lambda: self._synthesize_audio_bytes(
                emotion_prompt=None,
                text_to_convert=text_to_convert,
                voice=resolved_voice,
                audio_format=audio_format,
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

    def text_to_voice_with_emotion_prompt(
        self,
        *,
        emotion_prompt: str | None,
        text_to_convert: str,
        voice: AIVoiceSelectionGoogle,
        audio_format: AudioFormat,
        speaking_rate: float = _DEFAULT_SPEAKING_RATE,
    ) -> bytes:
        if speaking_rate != self._DEFAULT_SPEAKING_RATE:
            _LOGGER.warning(
                "Google Gemini TTS ignores speaking_rate adjustments; value %s will be ignored.",
                speaking_rate,
            )
        if not text_to_convert or not text_to_convert.strip():
            raise ValueError("text_to_convert must be a non-empty string")
        resolved_voice: AIVoiceSelectionGoogle = self._resolve_voice(voice)
        dict_input_metadata = self._build_tts_observability_input_metadata(
            text_to_convert=text_to_convert,
            voice=resolved_voice,
            audio_format=audio_format,
            speaking_rate=self._DEFAULT_SPEAKING_RATE,
            use_ssml=False,
            bool_is_streaming=False,
            emotion_prompt=emotion_prompt,
        )
        audio_bytes: bytes = self._execute_voice_call_with_observability(
            operation="text_to_voice_with_emotion_prompt",
            dict_input_metadata=dict_input_metadata,
            callable_execute=lambda: self._synthesize_audio_bytes(
                emotion_prompt=emotion_prompt,
                text_to_convert=text_to_convert,
                voice=resolved_voice,
                audio_format=audio_format,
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
        self,
        text: str,
        voice: AIVoiceSelectionGoogle | None = None,
    ) -> bytes:
        resolved_voice: AIVoiceSelectionGoogle = self._resolve_voice(
            voice or self.selected_voice
        )
        output_audio_format: AudioFormat = self.default_audio_format
        dict_input_metadata = self._build_tts_observability_input_metadata(
            text_to_convert=text,
            voice=resolved_voice,
            audio_format=output_audio_format,
            speaking_rate=self._DEFAULT_SPEAKING_RATE,
            use_ssml=False,
            bool_is_streaming=True,
        )
        audio_bytes: bytes = self._execute_voice_call_with_observability(
            operation="stream_audio",
            dict_input_metadata=dict_input_metadata,
            callable_execute=lambda: self._synthesize_audio_bytes(
                emotion_prompt=None,
                text_to_convert=text,
                voice=resolved_voice,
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
        # Normal return with caller-facing streaming audio bytes after optional observability wrapping.
        return audio_bytes

    def _synthesize_audio_bytes(
        self,
        *,
        emotion_prompt: str | None,
        text_to_convert: str,
        voice: AIVoiceSelectionGoogle,
        audio_format: AudioFormat,
    ) -> bytes:
        """
        Execute one Google Gemini TTS request and return caller-facing audio bytes.

        Args:
            emotion_prompt: Optional instruction prompt that steers delivery style.
            text_to_convert: Input text that should be synthesized into speech.
            voice: Resolved Google voice used for the synthesis request.
            audio_format: Caller-facing output audio format after any conversion step.

        Returns:
            Audio bytes in the requested caller-facing format.
        """
        prompt_parts: list[str] = []
        stripped_text_to_convert: str = text_to_convert.strip()
        stripped_emotion_prompt: str | None = None
        if emotion_prompt and emotion_prompt.strip():
            stripped_emotion_prompt = emotion_prompt.strip()
            prompt_parts.append(stripped_emotion_prompt)
        prompt_parts.append(stripped_text_to_convert)
        separator_length: int = len(self._PROMPT_SEPARATOR)
        prompt_char_count: int = sum(len(prompt_part) for prompt_part in prompt_parts)
        if prompt_parts:
            prompt_char_count += separator_length * (len(prompt_parts) - 1)
        int_emotion_prompt_char_count: int | None = (
            len(stripped_emotion_prompt)
            if stripped_emotion_prompt is not None
            else None
        )
        model_name: str = (
            self.selected_model.name if self.selected_model else self.default_model_id
        )
        # The model used here may have been selected after construction, so
        # its lifecycle is checked before any provider call.
        enforce_model_lifecycle(PROVIDER_GOOGLE, model_name)

        def _generate_audio() -> bytes:
            """
            Perform one raw Google TTS SDK call and return the unconverted audio payload.

            Args:
                None

            Returns:
                Raw provider audio bytes before caller-facing format conversion.
            """
            if model_name in self.TUPLE_GENERATE_CONTENT_TTS_MODELS:
                _LOGGER.debug(
                    "Gemini API TTS request dispatched: model=%s voice=%s prompt_char_count=%s emotion_prompt_char_count=%s",
                    model_name,
                    voice.voice_id,
                    prompt_char_count,
                    int_emotion_prompt_char_count,
                )
                # Early return with the Gemini API's audio as WAV.
                return self._generate_content_audio(
                    str_model=model_name,
                    voice=voice,
                    str_text=stripped_text_to_convert,
                    str_prompt=stripped_emotion_prompt,
                )
            synthesis_kwargs: dict[str, str] = {"text": stripped_text_to_convert}
            if stripped_emotion_prompt is not None:
                synthesis_kwargs["prompt"] = stripped_emotion_prompt
            synthesis_input: texttospeech.SynthesisInput = texttospeech.SynthesisInput(
                **synthesis_kwargs
            )
            voice_params: texttospeech.VoiceSelectionParams = (
                texttospeech.VoiceSelectionParams(
                    language_code=voice.locale or self._DEFAULT_LOCALE,
                    name=voice.voice_id,
                    model_name=model_name,
                )
            )
            audio_config: texttospeech.AudioConfig = texttospeech.AudioConfig(
                audio_encoding=texttospeech.AudioEncoding.LINEAR16,
                sample_rate_hertz=self._RAW_SAMPLE_RATE_HZ,
            )
            try:
                _LOGGER.debug(
                    "Google TTS request dispatched: model=%s voice=%s prompt_char_count=%s emotion_prompt_char_count=%s",
                    model_name,
                    voice.voice_id,
                    prompt_char_count,
                    int_emotion_prompt_char_count,
                )
                response: texttospeech.SynthesizeSpeechResponse = (
                    self._tts_client.synthesize_speech(
                        input=synthesis_input,
                        voice=voice_params,
                        audio_config=audio_config,
                    )
                )
                audio_content: bytes = response.audio_content
                if not audio_content:
                    raise self._unusable_audio_error(
                        "Google Text-to-Speech returned empty audio content."
                    )
                self._estimate_cloud_tts_tokens(prompt_char_count, audio_content)
                # Normal return with raw provider audio bytes.
                return audio_content
            except gexc.GoogleAPICallError as api_error:
                status_code: int | None = api_error.code if api_error else None
                _LOGGER.error(
                    "Google TTS API error: model=%s voice=%s status=%s prompt_char_count=%s emotion_prompt_char_count=%s error=%s",
                    model_name,
                    voice.voice_id,
                    status_code,
                    prompt_char_count,
                    int_emotion_prompt_char_count,
                    describe_exception(api_error),
                )
                raise
            except Exception as exc:
                _LOGGER.error(
                    "Google TTS synthesize_speech failed: model=%s voice=%s prompt_char_count=%s emotion_prompt_char_count=%s error=%s",
                    model_name,
                    voice.voice_id,
                    prompt_char_count,
                    int_emotion_prompt_char_count,
                    describe_exception(exc),
                )
                raise

        try:
            gemini_audio_bytes: bytes = self._retry_with_exponential_backoff(
                _generate_audio
            )
        except RuntimeError as runtime_error:
            _LOGGER.error(
                "Google TTS API call failed: model=%s voice=%s prompt_char_count=%s emotion_prompt_char_count=%s error=%s",
                model_name,
                voice.voice_id,
                prompt_char_count,
                int_emotion_prompt_char_count,
                describe_exception(runtime_error),
            )
            raise
        except Exception as exc:
            _LOGGER.error(
                "Google TTS API call raised unexpected error: model=%s voice=%s prompt_char_count=%s emotion_prompt_char_count=%s error=%s",
                model_name,
                voice.voice_id,
                prompt_char_count,
                int_emotion_prompt_char_count,
                describe_exception(exc),
            )
            raise RuntimeError(f"Gemini TTS API call failed: {exc}") from exc
        # Normal return with caller-facing converted audio bytes.
        return self._convert_billed_audio(gemini_audio_bytes, audio_format)

    def _estimate_cloud_tts_tokens(self, int_characters: int, bytes_wav: bytes) -> None:
        """
        Notes the tokens of a Cloud Text-to-Speech call. Google bills these
        models by the token and the API reports none, so the text is counted
        at four characters a token and the audio by its length.
        """
        int_frames: int = max(0, len(bytes_wav) - self.WAV_HEADER_BYTES) // (
            self._RAW_SAMPLE_WIDTH_BYTES * self._RAW_CHANNELS
        )
        answer: SpeechAnswer = current_speech_answer()
        answer.input_tokens = math.ceil(int_characters / self.CHARACTERS_PER_TOKEN)
        answer.output_tokens = math.ceil(
            int_frames / self._RAW_SAMPLE_RATE_HZ * self.AUDIO_TOKENS_PER_SECOND
        )
        answer.tokens_estimated = True
        # Normal return after noting the estimate.
        return None

    @staticmethod
    def _note_response(answer: SpeechAnswer, response: Any) -> None:
        """
        Keeps what a Gemini response says about the call: its tokens, model,
        and id. A stream's counts grow, so its last response has the totals.
        """
        from ai_api_unified.ai_base import (
            keep_provider_reported,
            provider_reported_kwargs,
        )

        answer.reported = keep_provider_reported(
            answer.reported,
            provider_reported_kwargs(
                response, str_model_field="model_version", str_id_field="response_id"
            ),
        )
        usage: Any = getattr(response, "usage_metadata", None)
        input_tokens: Any = getattr(usage, "prompt_token_count", None)
        output_tokens: Any = getattr(usage, "candidates_token_count", None)
        if isinstance(input_tokens, int):
            answer.input_tokens = input_tokens
        if isinstance(output_tokens, int):
            answer.output_tokens = output_tokens
        # Normal return after keeping what the response had.
        return None

    def _convert_billed_audio(
        self, bytes_audio: bytes, audio_format: AudioFormat
    ) -> bytes:
        """
        Converts audio Google returned to the caller's format. A failure here
        counts the call as billed, because Google had made the audio.
        """
        try:
            # Normal return with the converted audio.
            return self._convert_audio_bytes(
                audio_bytes=bytes_audio, audio_format=audio_format
            )
        except Exception as exception:
            note_billed_answers(exception, [None])
            raise

    def _get_genai_tts_client(self, str_model: str) -> Any:
        """
        The google-genai client for the Gemini API TTS models, built once
        with the engine's auth: the per-call key, GOOGLE_GEMINI_API_KEY, or
        the service account on Agent Platform.
        """
        if self._genai_tts_client is None:
            self._genai_tts_client = self.get_client(
                str_model,
                use_api_key=self._api_key is not None,
                api_key=self._api_key,
            )
        # Normal return with the shared client.
        return self._genai_tts_client

    def _generate_content_audio(
        self,
        *,
        str_model: str,
        voice: AIVoiceSelectionGoogle,
        str_text: str,
        str_prompt: str | None,
    ) -> bytes:
        """Speaks one text on a Gemini 3.8 TTS model, as WAV audio."""
        # Normal return with the audio.
        return self._requested_audio(
            self._speech_request(
                str_model=str_model,
                voice=voice,
                str_text=str_text,
                str_prompt=str_prompt,
            )
        )

    def _requested_audio(self, dict_request: dict[str, Any]) -> bytes:
        """
        Sends one speech request to the Gemini API.

        Returns:
            WAV audio.

        Raises:
            AiProviderRequestError: The response carried no audio, or speech
                that ends before the text does.
            AiProviderRefusalError: Gemini blocked the text, or stopped
                partway through it.
        """
        str_model: str = dict_request["model"]
        response: Any = self._get_genai_tts_client(str_model).models.generate_content(
            **dict_request
        )
        self._note_response(current_speech_answer(), response)
        # Loop over the response's audio for the first payload.
        for bytes_audio, str_mime_type in self._audio_payloads(response):
            self._require_whole_speech(
                str_model, self._block_reason(response), self._early_end(response)
            )
            # Early return with the audio as WAV.
            return self._as_wav(bytes_audio, str_mime_type)
        raise self._no_audio_error(str_model, self._block_reason(response))

    def _unusable_audio_error(self, str_message: str) -> AiProviderRequestError:
        """The error for a request Google accepted and answered badly."""
        # Normal return with the error.
        return AiProviderRequestError(
            str_message,
            status_code=502,
            provider_engine=self._resolve_observability_provider_engine(),
            fallback_reason=AiFallbackReason.UNAVAILABLE,
        )

    def _no_audio_error(
        self, str_model: str, str_block_reason: str | None
    ) -> AiProviderRuntimeError:
        """
        The error for a Gemini answer with no audio: a refusal when Gemini
        blocked the text, since a repeat would be blocked too, else a
        provider failure.
        """
        if str_block_reason is not None:
            # Early return with the refusal.
            return AiProviderRefusalError(
                f"Gemini API TTS model {str_model} declined to speak the text "
                f"({str_block_reason})."
            )
        # Normal return with the provider failure.
        return self._unusable_audio_error(
            f"Gemini API TTS model {str_model} returned no audio."
        )

    def _require_whole_speech(
        self, str_model: str, str_block_reason: str | None, str_early_end: str | None
    ) -> None:
        """
        Raises when Gemini made some audio and stopped before the end of the
        text: partial speech must not pass for all of it.
        """
        error: AiProviderRuntimeError
        if str_block_reason is not None:
            error = AiProviderRefusalError(
                f"Gemini API TTS model {str_model} declined to finish the speech "
                f"({str_block_reason}); its audio is incomplete."
            )
        elif str_early_end is not None:
            error = self._unusable_audio_error(
                f"Gemini API TTS model {str_model} ended the speech early "
                f"({str_early_end}); its audio is incomplete."
            )
        else:
            # Early return: the speech is whole.
            return None
        # Gemini bills the audio it made.
        note_billed_answers(error, [None])
        raise error

    @staticmethod
    def _has_ended(response: Any) -> bool:
        """Whether a streamed response is the one that ends the speech."""
        # Normal return with whether a candidate says why it finished.
        return any(
            isinstance(getattr(candidate, "finish_reason", None), str)
            for candidate in getattr(response, "candidates", None) or []
        )

    def _early_end(self, response: Any) -> str | None:
        """
        The reason Gemini gave for ending before the text did, or None when
        it finished or has not ended yet.
        """
        # Loop over the candidates for one with a reason other than done.
        for candidate in getattr(response, "candidates", None) or []:
            finish_reason: Any = getattr(candidate, "finish_reason", None)
            if not isinstance(finish_reason, str) or not finish_reason:
                continue
            str_reason: str = str(getattr(finish_reason, "name", finish_reason))
            if str_reason.upper() not in self.FROZENSET_WHOLE_FINISH_REASONS:
                # Early return with why it stopped.
                return str_reason
        # Normal return: nothing says it ended early.
        return None

    def _block_reason(self, response: Any) -> str | None:
        """Why Gemini blocked the text, or None when it did not say so."""
        feedback: Any = getattr(response, "prompt_feedback", None)
        block_reason: Any = getattr(feedback, "block_reason", None)
        if block_reason is not None:
            # Early return: a blocked prompt has no candidate.
            return str(block_reason)
        # Loop over the candidates for one that ended in a refusal.
        for candidate in getattr(response, "candidates", None) or []:
            str_finish_reason: str = str(getattr(candidate, "finish_reason", ""))
            if any(
                marker in str_finish_reason.upper()
                for marker in self.TUPLE_REFUSAL_FINISH_MARKERS
            ):
                # Early return with the refusal's finish reason.
                return str_finish_reason
        # Normal return: not blocked.
        return None

    def _speech_request(
        self,
        *,
        str_model: str,
        voice: AIVoiceSelectionGoogle,
        str_text: str,
        str_prompt: str | None,
    ) -> dict[str, Any]:
        """
        The Gemini API request that speaks one text.

        Args:
            str_model: The Gemini 3.8 TTS model id.
            voice: The resolved voice; its voice_id is the Gemini voice name.
            str_text: The text to speak.
            str_prompt: Optional delivery instruction, sent as the text's
                speech_metadata.style, which the model follows and does not
                speak.
        """
        # Normal return with the request.
        return self._gemini_audio_request(
            str_model,
            [
                genai_types.Part(
                    text=str_text,
                    speech_metadata=(
                        genai_types.SpeechMetadata(style=str_prompt)
                        if str_prompt
                        else None
                    ),
                )
            ],
            genai_types.SpeechConfig(
                language_code=voice.locale or self._DEFAULT_LOCALE,
                voice_config=self._voice_config(voice),
            ),
        )

    def _dialogue_request(
        self,
        str_model: str,
        turns: Sequence[AIVoiceDialogueTurn],
        speaker_voices: Mapping[str, AIVoiceSelectionBase],
    ) -> dict[str, Any]:
        """
        The Gemini API request that speaks a dialogue: one part per turn,
        and a voice for each speaker.
        """
        dict_voices: dict[str, AIVoiceSelectionGoogle] = {
            str_speaker: self._resolve_voice(voice)
            for str_speaker, voice in speaker_voices.items()
        }
        # Gemini refuses a list of one speaker, so a dialogue one speaker has
        # alone goes out as plain speech.
        bool_one_speaker: bool = len(dict_voices) == 1
        set_locales: set[str] = {
            voice.locale or self._DEFAULT_LOCALE for voice in dict_voices.values()
        }
        # Normal return with the request.
        return self._gemini_audio_request(
            str_model,
            [
                genai_types.Part(
                    text=turn.text,
                    speech_metadata=genai_types.SpeechMetadata(
                        speaker=None if bool_one_speaker else turn.speaker,
                        style=turn.style or None,
                    ),
                )
                for turn in turns
            ],
            genai_types.SpeechConfig(
                # The request takes one language. Voices set to different ones
                # leave it out, and Gemini reads it from the text.
                language_code=set_locales.pop() if len(set_locales) == 1 else None,
                voice_config=(
                    self._voice_config(next(iter(dict_voices.values())))
                    if bool_one_speaker
                    else None
                ),
                multi_speaker_voice_config=(
                    None
                    if bool_one_speaker
                    else genai_types.MultiSpeakerVoiceConfig(
                        speaker_voice_configs=[
                            genai_types.SpeakerVoiceConfig(
                                speaker=str_speaker,
                                voice_config=self._voice_config(voice),
                            )
                            for str_speaker, voice in dict_voices.items()
                        ]
                    )
                ),
            ),
        )

    @staticmethod
    def _voice_config(voice: AIVoiceSelectionGoogle) -> genai_types.VoiceConfig:
        """One of Gemini's own voices, by name."""
        # Normal return with the SDK's form of the voice.
        return genai_types.VoiceConfig(
            prebuilt_voice_config=genai_types.PrebuiltVoiceConfig(
                voice_name=voice.voice_id
            )
        )

    @staticmethod
    def _gemini_audio_request(
        str_model: str,
        list_parts: list[genai_types.Part],
        speech_config: genai_types.SpeechConfig,
    ) -> dict[str, Any]:
        """The arguments of either generate_content call, asking for audio."""
        # Normal return with the arguments.
        return {
            "model": str_model,
            "contents": [genai_types.Content(role="user", parts=list_parts)],
            "config": genai_types.GenerateContentConfig(
                response_modalities=["AUDIO"], speech_config=speech_config
            ),
        }

    def _synthesize_dialogue(
        self,
        *,
        turns: Sequence[AIVoiceDialogueTurn],
        speaker_voices: Mapping[str, AIVoiceSelectionBase],
        audio_format: AudioFormat,
    ) -> bytes:
        str_model: str = self.model_name
        enforce_model_lifecycle(PROVIDER_GOOGLE, str_model)
        dict_request: dict[str, Any] = self._dialogue_request(
            str_model, turns, speaker_voices
        )
        bytes_audio: bytes = self._retry_with_exponential_backoff(
            lambda: self._requested_audio(dict_request)
        )
        # Normal return with the audio in the caller's format.
        return self._convert_billed_audio(bytes_audio, audio_format)

    def _open_dialogue_chunks(
        self,
        *,
        str_model: str,
        turns: Sequence[AIVoiceDialogueTurn],
        speaker_voices: Mapping[str, AIVoiceSelectionBase],
    ) -> Iterator[bytes]:
        # Normal return with the Gemini API's audio as it arrives.
        return self._stream_speech_request(
            self._dialogue_request(str_model, turns, speaker_voices)
        )

    @staticmethod
    def _audio_payloads(response: Any) -> Iterator[tuple[bytes, str]]:
        """Each piece of audio in a Gemini response, with its MIME type."""
        # Loop over the candidates' parts, skipping those with no audio.
        for candidate in getattr(response, "candidates", None) or []:
            content: Any = getattr(candidate, "content", None)
            for part in getattr(content, "parts", None) or []:
                inline_data: Any = getattr(part, "inline_data", None)
                bytes_audio: bytes | None = getattr(inline_data, "data", None)
                if bytes_audio:
                    yield bytes_audio, str(getattr(inline_data, "mime_type", "") or "")

    def _open_audio_chunks(
        self,
        *,
        str_model: str,
        text: str,
        voice: AIVoiceSelectionBase,
        emotion_prompt: str | None,
    ) -> Iterator[bytes]:
        # Normal return with the Gemini API's audio as it arrives.
        return self._stream_speech_request(
            self._speech_request(
                str_model=str_model,
                voice=self._resolve_voice(voice),
                str_text=text,
                str_prompt=emotion_prompt,
            )
        )

    def _stream_speech_request(self, dict_request: dict[str, Any]) -> Iterator[bytes]:
        """
        Sends one speech request as a stream and yields its raw PCM.

        Raises:
            AiProviderRequestError: The stream had no audio, or not in the
                format AUDIO_CHUNK_FORMAT promises, or it ended before the
                text did.
            AiProviderRefusalError: Gemini blocked the text, or stopped
                partway through it.
        """
        from ai_api_unified.ai_base import register_stream_closer, stream_caller_left
        from ai_api_unified.completions.ai_google_gemini_streams import (
            GeminiStreamInterrupter,
            install_stream_hooks,
            read_with_interrupter,
        )

        answer: SpeechAnswer = current_speech_answer()
        # Until the response that ends the speech, whose counts are the last.
        answer.provisional = True
        str_model: str = dict_request["model"]
        enforce_model_lifecycle(PROVIDER_GOOGLE, str_model)
        client: Any = self._get_genai_tts_client(str_model)
        install_stream_hooks(client)
        interrupter: GeminiStreamInterrupter = GeminiStreamInterrupter()
        # Lets a cancelled async caller wake this thread while it waits.
        register_stream_closer(interrupter)
        sdk_stream: Any = None
        str_block_reason: str | None = None
        str_early_end: str | None = None

        def _audio(iterator_responses: Iterator[Any]) -> Iterator[bytes]:
            nonlocal str_block_reason, str_early_end
            # Loop over the responses for their audio.
            for response in iterator_responses:
                self._note_response(answer, response)
                str_block_reason = str_block_reason or self._block_reason(response)
                if str_block_reason is not None or self._has_ended(response):
                    answer.provisional = False
                str_early_end = str_early_end or self._early_end(response)
                for bytes_audio, str_mime_type in self._audio_payloads(response):
                    self._require_chunk_format(str_mime_type)
                    yield bytes_audio

        def _first_chunk() -> tuple[bytes, Iterator[bytes]]:
            nonlocal sdk_stream
            sdk_stream = iter(client.models.generate_content_stream(**dict_request))
            iterator_audio: Iterator[bytes] = _audio(
                read_with_interrupter(sdk_stream, interrupter)
            )
            bytes_first: bytes | None = next(iterator_audio, None)
            if bytes_first is None:
                raise self._no_audio_error(str_model, str_block_reason)
            # Normal return with the first audio and the rest of the stream.
            return bytes_first, iterator_audio

        try:
            # Only opening is retried: a retry later would repeat audio.
            bytes_first, iterator_rest = self._retry_with_exponential_backoff(
                _first_chunk
            )
            yield bytes_first
            yield from iterator_rest
            if stream_caller_left():
                # An interrupted read can look like the end of the audio.
                raise GeneratorExit
            if answer.provisional:
                # Gemini says why it finished; a cut connection does not.
                str_early_end = "the stream stopped with no finish reason"
            self._require_whole_speech(str_model, str_block_reason, str_early_end)
        except Exception as exception:
            if stream_caller_left():
                # Not a failure: the read was interrupted because the caller
                # left. Ends the way a closed stream does.
                raise GeneratorExit from exception
            raise
        finally:
            interrupter.mark_closed()
            close: Any = getattr(sdk_stream, "close", None)
            if callable(close):
                close()
            interrupter.close_response()

    def _require_chunk_format(self, str_mime_type: str) -> None:
        """
        Raises AiProviderRequestError unless the audio is what
        AUDIO_CHUNK_FORMAT says: a caller plays the chunks as that, and
        anything else is noise.
        """
        mime: Message = self._parsed_mime_type(str_mime_type)
        # Gemini names the channels only sometimes; its speech is mono.
        str_channels: str = str(mime.get_param("channels", self._RAW_CHANNELS))
        if (
            mime.get_content_type() != self._PCM_MIME_TYPE
            or str_channels != str(self._RAW_CHANNELS)
            or self._pcm_rate(str_mime_type) != self.AUDIO_CHUNK_FORMAT.sample_rate_hz
        ):
            error: AiProviderRequestError = self._unusable_audio_error(
                f"The Gemini API streamed {str_mime_type!r}, not 24 kHz PCM in mono."
            )
            # Gemini bills the audio it made, though the caller gets none.
            note_billed_answers(error, [None])
            raise error

    @staticmethod
    def _parsed_mime_type(str_mime_type: str) -> Message:
        """A MIME type with its parameters, in any case and quoted or not."""
        message: Message = Message()
        message["Content-Type"] = str_mime_type
        # Normal return with the parsed header.
        return message

    def _pcm_rate(self, str_mime_type: str) -> int:
        """The sample rate a PCM MIME type names, else the API's default."""
        str_rate: str = str(
            self._parsed_mime_type(str_mime_type).get_param("rate", "") or ""
        )
        # Normal return with the rate in hertz.
        return (
            int(str_rate) if str_rate.isdigit() else self.GEMINI_API_TTS_SAMPLE_RATE_HZ
        )

    def _as_wav(self, bytes_audio: bytes, str_mime_type: str) -> bytes:
        """
        Returns WAV audio: as given when it has a RIFF header, else raw
        16-bit mono PCM wrapped at the rate its MIME type names
        (audio/L16;codec=pcm;rate=24000).
        """
        if bytes_audio.startswith(self._WAV_HEADER_PREFIX):
            # Early return: already WAV.
            return bytes_audio
        buffer: BytesIO = BytesIO()
        with wave.open(buffer, "wb") as wav_writer:
            wav_writer.setnchannels(self._RAW_CHANNELS)
            wav_writer.setsampwidth(self._RAW_SAMPLE_WIDTH_BYTES)
            wav_writer.setframerate(self._pcm_rate(str_mime_type))
            wav_writer.writeframes(bytes_audio)
        # Normal return with the wrapped PCM.
        return buffer.getvalue()

    def compute_adjusted_speed(
        self,
        *,
        current_speed: float,
        current_duration_s: float,
        target_duration_s: float,
    ) -> float:
        pure_speech_current: float = max(
            0.01,
            current_duration_s - self._STATIC_LATENCY_SECONDS,
        )
        pure_speech_target: float = max(
            0.01,
            target_duration_s - self._STATIC_LATENCY_SECONDS,
        )
        factor: float = pure_speech_current / pure_speech_target
        smoothed_factor: float = 1.0 + (factor - 1.0) * self._SMOOTHING_RATIO
        proposed_speed: float = current_speed * smoothed_factor
        bounded_speed: float = max(self.MIN_SPEED, min(self.MAX_SPEED, proposed_speed))
        return float(bounded_speed)

    def audition_voices(
        self,
        ai_voice_client: AIVoiceBase,
        text: str = "Hello from Google Gemini TTS.",
        voice_id_group: str | None = None,
        pause_between_auditions: bool = False,
        list_locales: list[str] | None = None,
    ) -> None:
        list_locales_resolved: list[str] = (
            list_locales if list_locales is not None else [self._DEFAULT_LOCALE]
        )
        super().audition_voices(
            ai_voice_client=ai_voice_client,
            text=text,
            voice_id_group=voice_id_group,
            pause_between_auditions=pause_between_auditions,
            list_locales=list_locales_resolved,
        )

    def _recognize_with_retry(
        self,
        speech_client: speech.SpeechClient,
        recognition_config: speech.RecognitionConfig,
        recognition_audio: speech.RecognitionAudio,
        logger: logging.Logger,
        max_retries: int = 3,
    ) -> speech.RecognizeResponse:
        """
        Call Google STT once, retrying on quota or transient errors with
        exponential back-off. Payload-size errors are surfaced to the caller.
        """

        retry_count: int = 0
        while True:
            try:
                return speech_client.recognize(
                    config=recognition_config,
                    audio=recognition_audio,
                )
            except gexc.ResourceExhausted as exc:
                if retry_count >= max_retries:
                    raise RuntimeError(
                        "Google Speech-to-Text quota exhausted."
                    ) from exc
                retry_count += 1
                sleep_seconds: float = 2**retry_count
                logger.warning(
                    "Speech-to-Text quota hit; retrying in %.1f s (%d/%d)",
                    sleep_seconds,
                    retry_count,
                    max_retries,
                )
                time.sleep(sleep_seconds)
            except gexc.ServiceUnavailable as exc:
                if retry_count >= max_retries:
                    raise RuntimeError(
                        "Google Speech-to-Text service unavailable."
                    ) from exc
                retry_count += 1
                sleep_seconds = 2**retry_count
                logger.warning(
                    "Speech-to-Text service unavailable; retrying in %.1f s (%d/%d)",
                    sleep_seconds,
                    retry_count,
                    max_retries,
                )
                time.sleep(sleep_seconds)

    def speech_to_text(
        self,
        audio_bytes: bytes,
        language: str | None = None,
    ) -> str:
        """
        Transcribe ``audio_bytes`` using Google Speech-to-Text (synchronous).
        """

        logger: logging.Logger = logging.getLogger(__name__)
        language_code: str = (language or "en-US").lower()

        try:
            audio_master: AudioSegment = decode_audio(audio_bytes)
        # get_CouldntDecodeError() is evaluated only while handling the
        # exception, so importing this module never pulls in pydub.
        except get_CouldntDecodeError() as exc:
            logger.error("Audio decode failed: %s", describe_exception(exc))
            raise ValueError(f"Could not decode audio: {exc}") from exc

        speech_client: speech.SpeechClient = self._create_stt_client()
        # Normal return with the transcript.
        return self._execute_transcription(
            audio_bytes=audio_bytes,
            model_name=GOOGLE_CLOUD_STT_MODEL,
            callable_execute=lambda note_answer: self._transcribe_windows(
                speech_client, audio_master, language_code, note_answer
            ),
        )

    def _transcribe_windows(
        self,
        speech_client: speech.SpeechClient,
        audio_master: AudioSegment,
        language_code: str,
        note_answer: Callable[[float | None], None],
    ) -> str:
        """Transcribes decoded audio in windows short enough for a sync request."""
        logger: logging.Logger = logging.getLogger(__name__)

        def _build_config(sample_rate_hertz: int) -> speech.RecognitionConfig:
            return speech.RecognitionConfig(
                encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
                sample_rate_hertz=sample_rate_hertz,
                language_code=language_code,
                enable_automatic_punctuation=True,
            )

        chunk_length_ms: int = self.STT_DEFAULT_CHUNK_LENGTH_MS
        overlap_ms: int = self.STT_DEFAULT_OVERLAP_MS
        list_output_lines: list[str] = []
        start_ms: int = 0

        while start_ms < len(audio_master):
            current_window_ms: int = chunk_length_ms
            while True:
                end_ms: int = min(start_ms + current_window_ms, len(audio_master))
                segment_audio: AudioSegment = audio_master[start_ms:end_ms]

                if segment_audio.duration_seconds > 55:
                    current_window_ms //= 2
                    continue

                bytes_buffer: BytesIO = BytesIO()
                segment_audio.export(bytes_buffer, format="wav")
                bytes_segment: bytes = bytes_buffer.getvalue()

                if len(bytes_segment) <= self.STT_MAX_SYNC_REQUEST_BYTES:
                    break
                current_window_ms //= 2
                if current_window_ms < 5_000:
                    raise RuntimeError(
                        "Unable to create a chunk under 10 MB – consider "
                        "lower sample rate or asynchronous STT."
                    )

            bytes_buffer.seek(0)
            recognition_config: speech.RecognitionConfig = _build_config(
                sample_rate_hertz=segment_audio.frame_rate
            )
            recognition_audio: speech.RecognitionAudio = speech.RecognitionAudio(
                content=bytes_buffer.read()
            )

            try:
                response: speech.RecognizeResponse = self._recognize_with_retry(
                    speech_client,
                    recognition_config,
                    recognition_audio,
                    logger,
                )
            except gexc.InvalidArgument as exc:
                if "10485760" in str(exc):
                    chunk_length_ms = max(5_000, chunk_length_ms // 2)
                    logger.warning(
                        "Google flagged payload >10 MB; reducing window to %s ms",
                        chunk_length_ms,
                    )
                    continue
                raise
            # Google rounds each request up to a second.
            note_answer(math.ceil(segment_audio.duration_seconds))

            if response.results:
                for res in response.results:
                    list_output_lines.append(res.alternatives[0].transcript)

            start_ms += current_window_ms - overlap_ms

        return "\n".join(list_output_lines)
