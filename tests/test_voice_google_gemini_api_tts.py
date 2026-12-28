"""
Google voice engine: the Gemini 3.8 TTS models synthesize through the Gemini
API, and the older Gemini TTS models Google retires in 2027 are deprecated
with their dates and replacement.
"""

from __future__ import annotations

import logging
import struct
import wave
from io import BytesIO
from typing import Any
from unittest.mock import Mock, patch

import pytest

# The Google voice engine needs the Google SDKs, and synthesis converts audio
# with pydub; skip on installs without them.
pytest.importorskip("google.genai")
pytest.importorskip("google.cloud.texttospeech")
pytest.importorskip("google.cloud.speech_v1p1beta1")
pytest.importorskip("pydub")

from ai_api_unified.pricing import pricing_registry  # noqa: E402
from ai_api_unified.pricing.pricing_registry import (  # noqa: E402
    PROVIDER_GOOGLE,
    get_model_info,
)
from ai_api_unified.pricing.model_pricing import ModelLifecycleStatus  # noqa: E402
from ai_api_unified.voice import ai_voice_google  # noqa: E402
from ai_api_unified.voice.ai_voice_google import AIVoiceGoogle  # noqa: E402


def _voice(dict_settings: dict[str, str] | None = None) -> AIVoiceGoogle:
    """An AIVoiceGoogle with API-key auth and a mocked Cloud TTS client."""
    dict_all: dict[str, str] = {
        "GOOGLE_AUTH_METHOD": "api_key",
        "GOOGLE_GEMINI_API_KEY": "test-api-key",
        **(dict_settings or {}),
    }
    env = Mock()
    env.get_setting.side_effect = lambda key, default=None: dict_all.get(key, default)
    with (
        patch.object(ai_voice_google.texttospeech, "TextToSpeechClient"),
        patch.object(ai_voice_google, "EnvSettings", return_value=env),
    ):
        # Normal return with the engine.
        return AIVoiceGoogle(engine="google")


def _pcm(int_rate: int, float_seconds: float) -> bytes:
    return struct.pack("<h", 1000) * int(int_rate * float_seconds)


def _wav(pcm: bytes, int_rate: int) -> bytes:
    buffer = BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(int_rate)
        writer.writeframes(pcm)
    return buffer.getvalue()


def _genai_response(bytes_audio: bytes, str_mime_type: str) -> Any:
    inline_data = Mock(data=bytes_audio, mime_type=str_mime_type)
    return Mock(
        candidates=[Mock(content=Mock(parts=[Mock(inline_data=inline_data)]))],
        prompt_feedback=None,
    )


def _wav_rate(bytes_audio: bytes) -> int:
    with wave.open(BytesIO(bytes_audio), "rb") as reader:
        # Normal return with the WAV's frame rate.
        return reader.getframerate()


def _format(voice: AIVoiceGoogle, str_key: str) -> Any:
    return next(f for f in voice.list_output_formats if f.key == str_key)


def test_the_default_is_gemini_3_8_flash_tts() -> None:
    voice = _voice()
    assert voice.default_model_id == "gemini-3.8-flash-tts"
    assert voice.selected_model is not None
    assert voice.selected_model.name == "gemini-3.8-flash-tts"
    assert [m.name for m in voice.list_models_capabilities] == [
        "gemini-3.8-flash-tts",
        "gemini-3.8-flash-lite-tts",
        "gemini-2.5-pro-tts",
        "gemini-2.5-flash-tts",
        "gemini-3.1-flash-tts-preview",
    ]


def test_a_3_8_model_speaks_through_the_gemini_api() -> None:
    voice = _voice()
    client = Mock()
    client.models.generate_content.return_value = _genai_response(
        _wav(_pcm(24000, 0.2), 24000), "audio/wav"
    )
    with patch.object(AIVoiceGoogle, "get_client", return_value=client) as get_client:
        bytes_out = voice.text_to_voice_with_emotion_prompt(
            emotion_prompt="Say it warmly",
            text_to_convert="Hello there.",
            voice=voice._resolve_voice(None),
            audio_format=_format(voice, "wav_linear16_24000"),
        )
    get_client.assert_called_once()
    assert get_client.call_args.args[0] == "gemini-3.8-flash-tts"
    voice._tts_client.synthesize_speech.assert_not_called()  # type: ignore[union-attr]
    kwargs = client.models.generate_content.call_args.kwargs
    assert kwargs["model"] == "gemini-3.8-flash-tts"
    part = kwargs["contents"][0].parts[0]
    assert part.text == "Hello there."
    assert part.speech_metadata.style == "Say it warmly"
    speech_config = kwargs["config"].speech_config
    assert speech_config.language_code == voice._resolve_voice(None).locale
    assert (
        speech_config.voice_config.prebuilt_voice_config.voice_name
        == voice._resolve_voice(None).voice_id
    )
    assert bytes_out.startswith(b"RIFF") and _wav_rate(bytes_out) == 24000


def test_raw_pcm_from_the_gemini_api_is_wrapped_and_resampled() -> None:
    voice = _voice()
    client = Mock()
    client.models.generate_content.return_value = _genai_response(
        _pcm(24000, 0.2), "audio/L16;codec=pcm;rate=24000"
    )
    with patch.object(AIVoiceGoogle, "get_client", return_value=client):
        bytes_out = voice.text_to_voice(
            text_to_convert="Hello there.",
            voice=voice._resolve_voice(None),
            audio_format=voice.default_audio_format,
        )
    # The 24 kHz reply is converted to the 48 kHz default format.
    assert voice.default_audio_format.sample_rate_hz == 48000
    assert _wav_rate(bytes_out) == 48000


def test_an_empty_gemini_api_reply_is_an_error() -> None:
    voice = _voice()
    client = Mock()
    client.models.generate_content.return_value = Mock(
        candidates=[], prompt_feedback=None
    )
    with (
        patch.object(AIVoiceGoogle, "get_client", return_value=client),
        patch.object(
            AIVoiceGoogle, "_retry_with_exponential_backoff", lambda self, func: func()
        ),
    ):
        with pytest.raises(RuntimeError, match="returned no audio"):
            voice.text_to_voice(
                text_to_convert="Hello there.",
                voice=voice._resolve_voice(None),
                audio_format=voice.default_audio_format,
            )


def test_a_retiring_model_still_uses_cloud_text_to_speech_and_warns(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The registry warns once per model per process; start from none warned.
    monkeypatch.setattr(pricing_registry, "_SET_WARNED_MODELS", set())
    with caplog.at_level(logging.WARNING):
        voice = _voice({"DEFAULT_GEMINI_TTS_MODEL": "gemini-2.5-pro-tts"})
    assert voice.default_model_id == "gemini-2.5-pro-tts"
    assert any(
        "2027-06-15" in record.getMessage()
        and "gemini-3.8-flash-tts" in record.getMessage()
        for record in caplog.records
    )
    voice._tts_client.synthesize_speech.return_value = Mock(  # type: ignore[union-attr]
        audio_content=_wav(_pcm(48000, 0.1), 48000)
    )
    with patch.object(AIVoiceGoogle, "get_client") as get_client:
        voice.text_to_voice(
            text_to_convert="Hello there.",
            voice=voice._resolve_voice(None),
            audio_format=voice.default_audio_format,
        )
    get_client.assert_not_called()
    voice._tts_client.synthesize_speech.assert_called_once()  # type: ignore[union-attr]


def test_a_retiring_model_selected_after_construction_is_checked_at_synthesis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    voice = _voice()
    voice.selected_model = next(
        model
        for model in voice.list_models_capabilities
        if model.name == "gemini-3.1-flash-tts-preview"
    )
    # Under strict deprecations the call is refused before the provider.
    monkeypatch.setenv("AI_STRICT_DEPRECATIONS", "true")
    with pytest.raises(Exception, match="gemini-3.1-flash-tts-preview"):
        voice.text_to_voice(
            text_to_convert="Hello there.",
            voice=voice._resolve_voice(None),
            audio_format=voice.default_audio_format,
        )
    voice._tts_client.synthesize_speech.assert_not_called()  # type: ignore[union-attr]


@pytest.mark.parametrize(
    ("str_model", "str_sunset"),
    [
        ("gemini-2.5-pro-tts", "2027-06-15"),
        ("gemini-2.5-flash-tts", "2027-06-15"),
        ("gemini-3.1-flash-tts-preview", "2026-12-18"),
    ],
)
def test_the_registry_records_googles_retirement_dates(
    str_model: str, str_sunset: str
) -> None:
    info = get_model_info(PROVIDER_GOOGLE, str_model)
    assert info is not None
    assert info.status is ModelLifecycleStatus.DEPRECATED
    assert info.sunset_date is not None
    assert info.sunset_date.isoformat() == str_sunset
    assert info.recommended_replacement == "gemini-3.8-flash-tts"


def test_the_replacements_are_active() -> None:
    for str_model in ("gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts"):
        info = get_model_info(PROVIDER_GOOGLE, str_model)
        assert info is not None and info.status is ModelLifecycleStatus.ACTIVE
