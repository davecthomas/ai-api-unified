# src/ai_api_unified/voice/ai_voice_azure.py
from __future__ import annotations

import logging
import re
import secrets
import time
from typing import Any, ClassVar
from xml.parsers import expat

import azure.cognitiveservices.speech as speechsdk

from ..ai_provider_exceptions import AiModelDeniedError
from ..util import EnvSettings
from .ai_voice_base import (
    AiApiObservedTtsResultModel,
    AIVoiceBase,
    AIVoiceCapabilities,
    AIVoiceSelectionBase,
    AIVoiceModelBase,
)
from .audio_models import AudioFormat

logger = logging.getLogger(__name__)

# en-US-AlloyMultilingualNeural and en-US-AlloyMultilingualNeuralHD. Azure's own
# Turbo voices, such as en-US-AlloyTurboMultilingualNeural, share the names. The
# long form of a name ends "(en-US, AlloyMultilingualNeural)".
PATTERN_OPENAI_VOICE: re.Pattern[str] = re.compile(
    r"[-\s](?:alloy|echo|fable|nova|onyx|shimmer)multilingualneural(hd)?\)?\s*$",
    re.IGNORECASE,
)


# Chinese characters, wherever they are used. Azure bills each as two.
PATTERN_CHINESE_CHARACTER: re.Pattern[str] = re.compile(
    "[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]"
)

# The two SSML tags Azure does not bill, with or without a namespace prefix.
PATTERN_UNBILLED_TAG: re.Pattern[str] = re.compile(
    r"""<(/?)(?:[\w.-]+:)?(speak|voice)(?=[\s/>])((?:[^>"']|"[^"]*"|'[^']*')*)>""",
    re.IGNORECASE,
)
PATTERN_VOICE_NAME: re.Pattern[str] = re.compile(
    r"""(?<![\w:-])name\s*=\s*(?:"([^"]*)"|'([^']*)')""", re.IGNORECASE
)


class AIVoiceSelectionAzure(AIVoiceSelectionBase):
    """Container describing an Azure voice selection."""


class AIVoiceAzure(AIVoiceBase):
    """Azure Cognitive Speech Services text-to-speech implementation."""

    MIN_SPEED: ClassVar[float] = 0.5
    MAX_SPEED: ClassVar[float] = 2.0

    _MODEL_DEFINITIONS: ClassVar[list[dict[str, Any]]] = [
        {
            "name": "neural",
            "display_name": "Neural (Standard)",
            "description": "High-quality, standard neural voices.",
            "is_default": True,
        },
        {
            "name": "neural_hd",
            "display_name": "Neural HD (DragonHD)",
            "description": "Enterprise-only, high-definition neural voices.",
            "is_default": False,
        },
        {
            "name": "openai_neural",
            "display_name": "OpenAI Neural",
            "description": "Azure-exposed standard OpenAI voices.",
            "is_default": False,
        },
        {
            "name": "openai_hd",
            "display_name": "OpenAI NeuralHD",
            "description": "Azure-exposed high-definition OpenAI voices.",
            "is_default": False,
        },
    ]

    def __init__(
        self, *, engine: str, api_key: str | None = None, **kwargs: Any
    ) -> None:
        super().__init__(engine=engine, **kwargs)
        env_settings: EnvSettings = EnvSettings()
        # A per-call key replaces the setting; the region stays a setting.
        if api_key is None:
            object_api_key: object = env_settings.get_setting(
                "MICROSOFT_COGNITIVE_SERVICES_API_KEY",
                "",
            )
            api_key = object_api_key if isinstance(object_api_key, str) else ""
        api_key = api_key.strip()
        if not api_key:
            raise RuntimeError("MICROSOFT_COGNITIVE_SERVICES_API_KEY is not set")
        object_region: object = env_settings.get_setting(
            "MICROSOFT_COGNITIVE_SERVICES_REGION"
        )
        region: str | None = object_region if isinstance(object_region, str) else None
        if not region:
            raise RuntimeError("MICROSOFT_COGNITIVE_SERVICES_REGION is not set")

        self._speech_config: speechsdk.SpeechConfig = speechsdk.SpeechConfig(
            subscription=api_key,
            region=region or "",
        )
        self.client: speechsdk.SpeechSynthesizer | None = None

        self.list_output_formats: list[AudioFormat] = [
            AudioFormat(
                key="pcm_48000", description="PCM – 48 kHz", file_extension=".wav"
            ),
            AudioFormat(
                key="mp3_48000", description="MP3 – 48 kHz", file_extension=".mp3"
            ),
            AudioFormat(
                key="pcm_24000", description="PCM – 24 kHz", file_extension=".wav"
            ),
            AudioFormat(
                key="mp3_24000", description="MP3 – 24 kHz", file_extension=".mp3"
            ),
        ]
        self.default_audio_format = next(
            fmt for fmt in self.list_output_formats if fmt.key == "pcm_48000"
        )

        self.common_vendor_capabilities = AIVoiceCapabilities(
            supports_ssml=True,
            supports_streaming=False,  # Not exposed in this wrapper
            supports_speech_to_text=False,  # Not implemented in this class
            supported_languages=["en", "es"],
            supported_locales=["en-US", "es-US", "es-MX", "es-LA"],
            supported_audio_formats=self.list_output_formats,
            supports_prosody_settings=True,
            supports_pronunciation_lexicon=True,
            min_speaking_rate=self.MIN_SPEED,
            max_speaking_rate=self.MAX_SPEED,
            supports_custom_voice=True,
            supports_emotion_control=False,
            supports_viseme_events=True,
            supports_word_timestamps=True,  # Supported via boundary events
            supports_batch_synthesis=True,
            supports_audio_profiles=True,
        )

        self.list_models_capabilities = self._initialize_models_and_capabilities()
        # Model selection
        self.selected_model: AIVoiceModelBase = self.get_default_model()

        self.list_available_voices: list[AIVoiceSelectionAzure] = (
            self._build_voice_catalog()
        )
        if self.list_available_voices:
            # The whole entry: its locale is the language Azure is asked for.
            self.selected_voice = self.list_available_voices[0]
        else:
            self.selected_voice = None

    @staticmethod
    def model_for_voice(str_voice_id: str) -> str:
        """The model family an Azure voice belongs to, read from its id."""
        if ":dragonhd" in str_voice_id.lower():
            # Early return: an HD voice, such as en-US-Ava:DragonHDLatestNeural.
            return "neural_hd"
        match: re.Match[str] | None = PATTERN_OPENAI_VOICE.search(str_voice_id)
        if match is not None:
            # Early return: an OpenAI voice served by Azure.
            return "openai_hd" if match.group(1) else "openai_neural"
        # Normal return: one of the standard voices.
        return "neural"

    @staticmethod
    def _billed_characters(str_text: str) -> int:
        """
        The characters Azure bills for. A Chinese character counts as two,
        and so does one used in Japanese or Korean.
        """
        # Normal return with the length plus one more per Chinese character.
        return len(str_text) + len(PATTERN_CHINESE_CHARACTER.findall(str_text))

    def _characters_by_model(self, str_ssml: str) -> dict[str, int]:
        """
        The billed characters each model family reads in an SSML document.
        SSML can switch voices, and each family has its own price.
        """
        dict_characters: dict[str, int] = {}
        # The family of each <voice> still open, innermost last.
        list_families: list[str] = []
        int_start: int = 0

        def _count(str_text: str) -> None:
            if str_text and list_families:
                str_family: str = list_families[-1]
                dict_characters[str_family] = dict_characters.get(
                    str_family, 0
                ) + self._billed_characters(str_text)

        # Loop over the unbilled tags; the text between two is one voice's.
        for match in PATTERN_UNBILLED_TAG.finditer(str_ssml):
            _count(str_ssml[int_start : match.start()])
            int_start = match.end()
            str_closing, str_tag, str_attributes = match.groups()
            if str_tag.lower() != "voice" or str_attributes.rstrip().endswith("/"):
                continue
            if str_closing:
                # The outermost voice stays: it reads whatever is left.
                if len(list_families) > 1:
                    list_families.pop()
                continue
            name: re.Match[str] | None = PATTERN_VOICE_NAME.search(str_attributes)
            list_families.append(
                self.model_for_voice(name.group(1) or name.group(2) or "")
                if name is not None
                else list_families[-1] if list_families else "neural"
            )
        # Normal return with the counts.
        return dict_characters

    def _require_ssml_voices_allowed(self, str_ssml: str) -> None:
        """
        Applies models.json to every voice the SSML switches to. SSML goes to
        Azure unread when no family is denied.

        Raises:
            AiModelDeniedError: The SSML names a voice of a denied family.
            ValueError: A family is denied and the SSML is not well formed.
        """
        dict_denied: dict[str, AiModelDeniedError] = {}
        # Loop over the families, keeping the refusal of each denied one.
        for model in self.list_models_capabilities:
            try:
                self._require_model_allowed(model.name)
            except AiModelDeniedError as error:
                dict_denied[model.name] = error
        if not dict_denied:
            # Early return: every voice may be used.
            return None
        list_voice_ids: list[str] = []

        def _note_voice(str_tag: str, dict_attributes: dict[str, str]) -> None:
            if str_tag.rpartition(":")[2].lower() == "voice":
                list_voice_ids.extend(
                    str_value
                    for str_name, str_value in dict_attributes.items()
                    if str_name.lower() == "name"
                )

        # Without namespaces, so an undeclared prefix is Azure's to judge.
        parser = expat.ParserCreate()
        parser.StartElementHandler = _note_voice
        try:
            parser.Parse(str_ssml, True)
        except expat.ExpatError as error:
            raise ValueError(
                f"The SSML is not well formed ({error}), so its voices cannot "
                "be checked against the deny list in models.json."
            ) from error
        # Loop over the voices named, refusing the first denied one.
        for str_voice_id in list_voice_ids:
            str_family: str = self.model_for_voice(str_voice_id)
            if str_family in dict_denied:
                raise dict_denied[str_family]
        # Normal return: every voice named may be used.
        return None

    def _initialize_models_and_capabilities(self) -> list[AIVoiceModelBase]:
        """Creates a structured list of models from the definitions registry."""
        model_list = []
        for model_def in self._MODEL_DEFINITIONS:
            # Each model gets a unique copy of the common capabilities.
            model_caps = self.common_vendor_capabilities.model_copy(deep=True)

            # NOTE: Add any model-specific capability customizations here.
            # For now, all Azure models share the common capabilities.

            model_list.append(
                AIVoiceModelBase(
                    name=model_def["name"],
                    display_name=model_def.get("display_name"),
                    description=model_def.get("description"),
                    capabilities=model_caps,
                    is_default=model_def.get("is_default", False),
                )
            )
        return model_list

    def _build_voice_catalog(self) -> list[AIVoiceSelectionAzure]:
        catalog: list[AIVoiceSelectionAzure] = []
        try:
            if not self.client:
                self.client = speechsdk.SpeechSynthesizer(
                    speech_config=self._speech_config, audio_config=None
                )
            voices_result = self.client.get_voices_async().get()
            for voice in voices_result.voices:
                if voice.locale in self.common_vendor_capabilities.supported_locales:
                    catalog.append(
                        AIVoiceSelectionAzure(
                            voice_id=voice.short_name,
                            voice_name=voice.local_name or voice.short_name,
                            language=voice.locale.split("-")[0],
                            accent="american",
                            locale=voice.locale,
                            gender=(
                                voice.gender.name.lower() if voice.gender else None
                            ),
                        )
                    )
        except Exception as exc:
            logger.error("Unable to list Azure voices: %s", exc)
        return catalog

    def _format_to_sdk(
        self, audio_format: AudioFormat
    ) -> speechsdk.SpeechSynthesisOutputFormat:
        mapping: dict[str, speechsdk.SpeechSynthesisOutputFormat] = {
            "pcm_48000": speechsdk.SpeechSynthesisOutputFormat.Riff48Khz16BitMonoPcm,
            "mp3_48000": speechsdk.SpeechSynthesisOutputFormat.Audio48Khz192KBitRateMonoMp3,
            "pcm_24000": speechsdk.SpeechSynthesisOutputFormat.Riff24Khz16BitMonoPcm,
            "mp3_24000": speechsdk.SpeechSynthesisOutputFormat.Audio24Khz160KBitRateMonoMp3,
        }
        if audio_format.key not in mapping:
            raise ValueError(f"Unsupported audio format: {audio_format.key}")
        return mapping[audio_format.key]

    def _should_retry(self, is_rate_limit: bool = False) -> bool:
        """
        Increment attempt_index, decide how long to sleep, log, and return False if maxed out.
        """
        # Note: This retry logic is simplified. A more robust implementation
        # would not rely on instance variables that are reset on each call.
        self.attempt_index += 1
        if self.attempt_index >= self.max_attempts:
            logger.error("Max attempts reached. Aborting...")
            return False

        if is_rate_limit:
            sleep_seconds: float = 30.0
        else:
            jitter: float = 0.5 + secrets.randbelow(100) / 100.0
            sleep_seconds = self.backoff_seconds * jitter
            self.backoff_seconds *= self.backoff_multiplier

        prefix = "Rate limit error. " if is_rate_limit else ""
        logger.warning(
            f"{prefix}Retrying attempt "
            f"{self.attempt_index}/{self.max_attempts} "
            f"after sleeping {sleep_seconds:.1f}s…"
        )
        time.sleep(sleep_seconds)
        return True

    def text_to_voice(
        self,
        *,
        text_to_convert: str,
        voice: AIVoiceSelectionAzure,
        audio_format: AudioFormat,
        speaking_rate: float = 1.0,
        use_ssml: bool = False,
        max_attempts: int = 3,
        initial_backoff_seconds: float = 1.0,
        backoff_multiplier: int = 2,
    ) -> bytes:
        dict_input_metadata = self._build_tts_observability_input_metadata(
            text_to_convert=text_to_convert,
            voice=voice,
            audio_format=audio_format,
            speaking_rate=speaking_rate,
            use_ssml=use_ssml,
            bool_is_streaming=False,
        )
        audio_bytes: bytes = self._execute_voice_call_with_observability(
            operation="text_to_voice",
            dict_input_metadata=dict_input_metadata,
            callable_execute=lambda: self._synthesize_audio_bytes(
                text_to_convert=text_to_convert,
                voice=voice,
                audio_format=audio_format,
                speaking_rate=speaking_rate,
                use_ssml=use_ssml,
                max_attempts=max_attempts,
                initial_backoff_seconds=initial_backoff_seconds,
                backoff_multiplier=backoff_multiplier,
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

    def _synthesize_audio_bytes(
        self,
        *,
        text_to_convert: str,
        voice: AIVoiceSelectionAzure,
        audio_format: AudioFormat,
        speaking_rate: float,
        use_ssml: bool,
        max_attempts: int,
        initial_backoff_seconds: float,
        backoff_multiplier: int,
    ) -> bytes:
        """
        Execute one Azure TTS request and return the provider audio bytes.

        Args:
            text_to_convert: Input text that should be synthesized into speech.
            voice: Resolved Azure voice used for the synthesis request.
            audio_format: Caller-facing audio format configured on the Azure SDK client.
            speaking_rate: Requested speaking-rate multiplier supplied by the caller.
            use_ssml: True when the Azure synthesis call should use SSML.
            max_attempts: Maximum number of Azure synthesis attempts before surfacing failure.
            initial_backoff_seconds: Initial retry delay used for non-rate-limit retries.
            backoff_multiplier: Exponential multiplier applied to retry delays.

        Returns:
            Raw audio bytes returned by the Azure SDK for the completed synthesis request.

        Raises:
            AiModelDeniedError: models.json denies the model family of the
                voice, or of one the SSML names.
            ValueError: A family is denied and the SSML is not well formed,
                so its voices cannot be checked.
        """
        self._require_model_allowed(self.model_for_voice(voice.voice_id))
        if speaking_rate != 1.0 and not use_ssml:
            raise ValueError("speaking_rate different from 1.0 requires use_ssml=True")

        self._speech_config.speech_synthesis_voice_name = voice.voice_id
        self._speech_config.speech_synthesis_language = voice.locale
        self._speech_config.set_speech_synthesis_output_format(
            self._format_to_sdk(audio_format)
        )

        # Initialize client here to ensure config is fresh for each call
        self.client = speechsdk.SpeechSynthesizer(
            speech_config=self._speech_config, audio_config=None
        )

        if use_ssml:
            rate_prosody = (
                f"<prosody rate='{speaking_rate:.0%}'>{text_to_convert}</prosody>"
                if speaking_rate != 1.0
                else text_to_convert
            )
            payload = (
                f"<speak version='1.0' xml:lang='{voice.locale}'>"
                f"<voice name='{voice.voice_id}'>{rate_prosody}</voice></speak>"
            )
            self._require_ssml_voices_allowed(payload)

            def invoke_synthesis() -> speechsdk.SpeechSynthesisResult:
                return self.client.speak_ssml_async(payload).get()

        else:
            payload = text_to_convert

            def invoke_synthesis() -> speechsdk.SpeechSynthesisResult:
                return self.client.speak_text_async(payload).get()

        dict_characters: dict[str, int] = (
            self._characters_by_model(payload)
            if use_ssml
            else {
                self.model_for_voice(voice.voice_id): self._billed_characters(payload)
            }
        )
        attempt_index: int = 0
        last_error_message: str | None = None

        while attempt_index < max_attempts:
            attempt_index += 1
            try:
                synthesis_result: speechsdk.SpeechSynthesisResult = invoke_synthesis()

                if (
                    synthesis_result.reason
                    == speechsdk.ResultReason.SynthesizingAudioCompleted
                ):
                    self._note_character_cost(dict_characters)
                    # Normal return with the synthesized Azure audio payload.
                    return bytes(synthesis_result.audio_data)

                cancellation = synthesis_result.cancellation_details
                last_error_message = (
                    f"Azure TTS canceled: {cancellation.reason}. "
                    f"Details: {cancellation.error_details}"
                )
                # error_details is provider text that can quote the input, so
                # it goes in the raised error and not in the log.
                logger.warning("Azure TTS canceled: %s", cancellation.reason)

                if (
                    cancellation.reason == speechsdk.CancellationReason.Error
                    and "429" in cancellation.error_details
                ):
                    # Simple retry for rate limit
                    time.sleep(30)
                    continue

                raise RuntimeError(last_error_message)

            except Exception as error:
                last_error_message = str(error)
                if "401" in last_error_message:
                    raise  # Abort on auth errors

                if attempt_index >= max_attempts:
                    break

                # Simplified exponential backoff
                sleep_seconds = initial_backoff_seconds * (
                    backoff_multiplier ** (attempt_index - 1)
                )
                logger.warning(
                    f"Retrying in {sleep_seconds:.1f}s... (Attempt {attempt_index}/{max_attempts})"
                )
                time.sleep(sleep_seconds)

        raise RuntimeError(
            f"Azure TTS failed after {max_attempts} attempts. "
            f"Last error: {last_error_message}"
        )

    def stream_audio(
        self, text: str, voice: AIVoiceSelectionAzure | None = None
    ) -> bytes:
        selected_voice: AIVoiceSelectionAzure = (
            voice or self.selected_voice or self.get_default_voice()
        )
        output_audio_format: AudioFormat = self.default_audio_format
        dict_input_metadata = self._build_tts_observability_input_metadata(
            text_to_convert=text,
            voice=selected_voice,
            audio_format=output_audio_format,
            speaking_rate=1.0,
            use_ssml=False,
            bool_is_streaming=True,
        )
        audio_bytes: bytes = self._execute_voice_call_with_observability(
            operation="stream_audio",
            dict_input_metadata=dict_input_metadata,
            callable_execute=lambda: self._synthesize_audio_bytes(
                text_to_convert=text,
                voice=selected_voice,
                audio_format=output_audio_format,
                speaking_rate=1.0,
                use_ssml=False,
                max_attempts=3,
                initial_backoff_seconds=1.0,
                backoff_multiplier=2,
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

    def speech_to_text(self, audio_bytes: bytes, language: str | None = None) -> str:
        raise NotImplementedError("speech_to_text() is not supported for Azure TTS")

    def audition_voices(
        self,
        ai_voice_client: AIVoiceBase,
        text: str = "I'm excited for my Azure speech audition. The quick brown fox jumps over the lazy dog.",
        voice_id_group: str | None = None,
        pause_between_auditions: bool = False,
        list_locales: list[str] = ["en-US"],
    ) -> None:
        if "es-US" in list_locales or "es-MX" in list_locales:
            text = "Estoy emocionado por mi audición de voz de Azure. El rápido zorro marrón salta sobre el perro perezoso."
        super().audition_voices(
            ai_voice_client=ai_voice_client,
            text=text,
            voice_id_group=voice_id_group,
            pause_between_auditions=pause_between_auditions,
            list_locales=list_locales,
        )
