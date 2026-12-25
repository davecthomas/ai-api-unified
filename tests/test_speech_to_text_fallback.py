"""
Tests for speech_to_text_with_fallback (voice/ai_speech_to_text.py).

Both SDK clients are replaced with fakes; nothing reaches the network.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import httpx
import openai
import pytest
from google import genai

from ai_api_unified import (
    AISpeechToTextCandidate,
    AiSpeechToTextFallbackError,
    AiSpeechToTextInputError,
    aspeech_to_text_with_fallback,
    list_speech_to_text_engines,
    speech_to_text_with_fallback,
)
from ai_api_unified.ai_provider_exceptions import (
    AiFallbackReason,
    AiProviderDependencyUnavailableError,
    AiProviderRequestError,
)
from ai_api_unified.voice import ai_speech_to_text as stt

AUDIO: bytes = b"\x1a\x45\xdf\xa3fake-webm"


def _openai_error(cls: type, int_status: int) -> Exception:
    request = httpx.Request("POST", "https://api.openai.com/v1/audio/transcriptions")
    return cls(
        "boom",
        response=httpx.Response(int_status, request=request),
        body=None,
    )


class FakeOpenAI:
    """Records each client and call; answers or raises as configured."""

    list_clients: list[dict[str, Any]] = []
    list_calls: list[dict[str, Any]] = []
    raise_error: Exception | None = None
    response: Any = None

    def __init__(self, **kwargs: Any) -> None:
        FakeOpenAI.list_clients.append(kwargs)
        self.audio = SimpleNamespace(
            transcriptions=SimpleNamespace(create=self._create)
        )

    def _create(self, **kwargs: Any) -> Any:
        FakeOpenAI.list_calls.append(kwargs)
        if FakeOpenAI.raise_error is not None:
            raise FakeOpenAI.raise_error
        return FakeOpenAI.response


class FakeGenaiClient:
    """Records each client and call; answers or raises as configured."""

    list_clients: list[dict[str, Any]] = []
    list_calls: list[dict[str, Any]] = []
    raise_error: Exception | None = None

    def __init__(self, **kwargs: Any) -> None:
        FakeGenaiClient.list_clients.append(kwargs)
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, **kwargs: Any) -> Any:
        FakeGenaiClient.list_calls.append(kwargs)
        if FakeGenaiClient.raise_error is not None:
            raise FakeGenaiClient.raise_error
        return SimpleNamespace(
            text=" hello from gemini \n",
            usage_metadata=SimpleNamespace(
                prompt_token_count=110,
                candidates_token_count=4,
                prompt_tokens_details=[
                    SimpleNamespace(modality="MediaModality.TEXT", token_count=46),
                    SimpleNamespace(modality="MediaModality.AUDIO", token_count=64),
                ],
            ),
        )


@pytest.fixture(autouse=True)
def fakes(monkeypatch: pytest.MonkeyPatch) -> None:
    for fake in (FakeOpenAI, FakeGenaiClient):
        fake.list_clients = []
        fake.list_calls = []
        fake.raise_error = None
    FakeOpenAI.response = SimpleNamespace(
        text=" hello from openai ",
        usage=SimpleNamespace(type="duration", seconds=3.5),
    )
    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)
    monkeypatch.setattr(genai, "Client", FakeGenaiClient)
    # Blank process variables beat a developer's .env.
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("GOOGLE_GEMINI_API_KEY", "")
    monkeypatch.setenv("GOOGLE_AUTH_METHOD", "api_key")


BOTH: list[AISpeechToTextCandidate] = [
    AISpeechToTextCandidate(engine="openai", api_key="sk-call"),
    AISpeechToTextCandidate(engine="google", api_key="gm-call"),
]


def test_lists_engines_in_default_order() -> None:
    assert list_speech_to_text_engines() == ("openai", "google")


def test_openai_answers_with_the_call_key_and_browser_audio() -> None:
    result = speech_to_text_with_fallback(
        AUDIO, "audio/webm;codecs=opus", BOTH, language="en-US"
    )
    assert result.text == "hello from openai"
    assert (result.engine, result.model) == ("openai", "gpt-transcribe")
    assert result.audio_seconds == 3.5
    assert result.attempts == []
    assert FakeOpenAI.list_clients[0]["api_key"] == "sk-call"
    assert FakeOpenAI.list_clients[0]["base_url"] == "https://api.openai.com/v1"
    dict_call = FakeOpenAI.list_calls[0]
    assert dict_call["file"] == ("audio.webm", AUDIO, "audio/webm")
    assert dict_call["language"] == "en"
    assert FakeGenaiClient.list_calls == []


def test_safari_mp4_keeps_its_type() -> None:
    speech_to_text_with_fallback(AUDIO, "audio/mp4", BOTH[:1])
    assert FakeOpenAI.list_calls[0]["file"] == ("audio.mp4", AUDIO, "audio/mp4")
    assert "language" not in FakeOpenAI.list_calls[0]


def test_openai_token_usage_is_reported() -> None:
    FakeOpenAI.response = SimpleNamespace(
        text="hi",
        usage=SimpleNamespace(type="tokens", input_tokens=50, output_tokens=2),
    )
    result = speech_to_text_with_fallback(AUDIO, "audio/wav", BOTH[:1])
    assert (result.input_tokens, result.output_tokens) == (50, 2)
    assert result.audio_seconds is None


def test_rejected_openai_key_falls_back_to_gemini() -> None:
    FakeOpenAI.raise_error = _openai_error(openai.AuthenticationError, 401)
    result = speech_to_text_with_fallback(AUDIO, "audio/webm", BOTH, language="fr")
    assert result.text == "hello from gemini"
    assert (result.engine, result.model) == ("google", "gemini-3.5-flash-lite")
    assert result.audio_seconds is None
    assert result.audio_input_tokens == 64
    assert (result.input_tokens, result.output_tokens) == (110, 4)
    [attempt] = result.attempts
    assert attempt.engine == "openai"
    assert attempt.status_code == 401
    assert attempt.fallback_reason == AiFallbackReason.AUTH_REJECTED.value
    client_kwargs = FakeGenaiClient.list_clients[0]
    assert client_kwargs["api_key"] == "gm-call"
    assert client_kwargs["http_options"].base_url == (
        "https://generativelanguage.googleapis.com/"
    )
    dict_call = FakeGenaiClient.list_calls[0]
    part, str_instruction = dict_call["contents"]
    assert part.inline_data.mime_type == "audio/webm"
    assert part.inline_data.data == AUDIO
    assert "language fr" in str_instruction


def test_missing_openai_key_moves_to_google_env_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GOOGLE_GEMINI_API_KEY", "gm-env")
    result = speech_to_text_with_fallback(
        AUDIO,
        "audio/ogg",
        [
            AISpeechToTextCandidate(engine="openai"),
            AISpeechToTextCandidate(engine="google"),
        ],
    )
    assert result.engine == "google"
    assert FakeGenaiClient.list_clients[0]["api_key"] == "gm-env"
    assert "OPENAI_API_KEY" in result.attempts[0].message
    assert FakeOpenAI.list_calls == []


def test_rate_limit_moves_on() -> None:
    FakeOpenAI.raise_error = _openai_error(openai.RateLimitError, 429)
    result = speech_to_text_with_fallback(AUDIO, "audio/mpeg", BOTH)
    assert result.engine == "google"
    assert result.attempts[0].fallback_reason == "rate_limited"


def test_bad_request_stops_the_chain() -> None:
    FakeOpenAI.raise_error = _openai_error(openai.BadRequestError, 400)
    with pytest.raises(AiProviderRequestError) as info:
        speech_to_text_with_fallback(AUDIO, "audio/webm", BOTH)
    assert info.value.status_code == 400
    assert [a.engine for a in info.value.stt_attempts] == ["openai"]
    assert FakeGenaiClient.list_calls == []


def test_every_engine_failing_names_each_attempt() -> None:
    FakeOpenAI.raise_error = _openai_error(openai.AuthenticationError, 401)
    FakeGenaiClient.raise_error = AiProviderRequestError(
        "down", status_code=503, provider_engine="google"
    )
    with pytest.raises(AiSpeechToTextFallbackError) as info:
        speech_to_text_with_fallback(AUDIO, "audio/webm", BOTH)
    assert [a.engine for a in info.value.attempts] == ["openai", "google"]
    assert "openai/gpt-transcribe" in str(info.value)
    assert "google/gemini-3.5-flash-lite" in str(info.value)
    assert "sk-call" not in str(info.value)


def test_model_override_is_used() -> None:
    speech_to_text_with_fallback(
        AUDIO,
        "audio/webm",
        [
            AISpeechToTextCandidate(
                engine="google", model="gemini-3.8-flash", api_key="k"
            )
        ],
    )
    assert FakeGenaiClient.list_calls[0]["model"] == "gemini-3.8-flash"


def test_service_account_without_key_uses_cloud_stt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GOOGLE_AUTH_METHOD", "service_account")
    list_created: list[str] = []

    class FakeVoice:
        def speech_to_text(self, audio_bytes: bytes, language: str | None) -> str:
            return " cloud text "

    def fake_create(engine: str) -> FakeVoice:
        list_created.append(engine)
        return FakeVoice()

    monkeypatch.setattr(
        "ai_api_unified.voice.ai_voice_factory.AIVoiceFactory.create", fake_create
    )
    result = speech_to_text_with_fallback(
        AUDIO, "audio/wav", [AISpeechToTextCandidate(engine="google")]
    )
    assert (result.text, result.model) == ("cloud text", "cloud-speech-to-text")
    assert list_created == ["google"]
    assert FakeGenaiClient.list_calls == []


@pytest.mark.parametrize(
    ("audio", "mime", "candidates", "str_match"),
    [
        (b"", "audio/webm", BOTH, "empty"),
        (AUDIO, "video/webm", BOTH, "not supported"),
        (AUDIO, "audio/webm", [], "No speech-to-text engines"),
        (AUDIO, "audio/webm", [AISpeechToTextCandidate(engine="azure")], "azure"),
    ],
)
def test_bad_input_is_refused_before_any_call(
    audio: bytes, mime: str, candidates: list, str_match: str
) -> None:
    with pytest.raises(AiSpeechToTextInputError, match=str_match):
        speech_to_text_with_fallback(audio, mime, candidates)
    assert FakeOpenAI.list_calls == [] and FakeGenaiClient.list_calls == []


def test_oversized_audio_is_refused_with_the_limit() -> None:
    with pytest.raises(AiSpeechToTextInputError, match="limit is 4 bytes"):
        speech_to_text_with_fallback(AUDIO, "audio/webm", BOTH, max_bytes=4)
    assert FakeOpenAI.list_calls == []


def test_candidate_repr_hides_the_key() -> None:
    assert "sk-call" not in repr(BOTH[0])


def test_async_twin() -> None:
    result = asyncio.run(aspeech_to_text_with_fallback(AUDIO, "audio/webm", BOTH))
    assert result.engine == "openai"


def test_custom_reasons_can_stop_on_auth() -> None:
    FakeOpenAI.raise_error = _openai_error(openai.AuthenticationError, 401)
    with pytest.raises(AiProviderRequestError):
        speech_to_text_with_fallback(
            AUDIO,
            "audio/webm",
            BOTH,
            fallback_reasons=frozenset({AiFallbackReason.UNAVAILABLE}),
        )
    assert stt.FROZENSET_DEFAULT_STT_FALLBACK_REASONS >= {
        AiFallbackReason.AUTH_REJECTED
    }


@pytest.mark.parametrize(
    ("str_module", "str_class"),
    [
        ("ai_api_unified.voice.ai_voice_google", "AIVoiceGoogle"),
        ("ai_api_unified.voice.ai_voice_openai", "AIVoiceOpenAI"),
    ],
)
def test_a_missing_audio_tool_moves_on_to_the_next_engine(
    str_module: str, str_class: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("pydub")
    cls_voice = getattr(pytest.importorskip(str_module), str_class)
    # Neither ffmpeg nor ffprobe is found.
    monkeypatch.setenv("PATH", "")
    with pytest.raises(AiProviderDependencyUnavailableError, match="ffprobe") as raised:
        cls_voice.speech_to_text(cls_voice, AUDIO)
    assert stt._moves_on(raised.value, frozenset())
