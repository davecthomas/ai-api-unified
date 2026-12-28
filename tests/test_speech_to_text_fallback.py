"""
Tests for speech_to_text_with_fallback (voice/ai_speech_to_text.py).

Both SDK clients are replaced with fakes; nothing reaches the network.
"""

from __future__ import annotations

import asyncio
from decimal import Decimal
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
    collect_request_cost_reports,
    list_speech_to_text_engines,
    request_cost_scope,
    reset_request_id,
    set_request_id,
    speech_to_text_with_fallback,
)
from ai_api_unified.ai_provider_exceptions import (
    AiFallbackReason,
    AiProviderDependencyUnavailableError,
    AiProviderRequestError,
)
from ai_api_unified.middleware.observability_tags import observability_tags
from ai_api_unified.pricing.pricing_registry import get_model_pricing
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


# ── Request cost records ────────────────────────────────────────────────────

GEMINI_STT: AISpeechToTextCandidate = AISpeechToTextCandidate(
    engine="google", api_key="g-key"
)
OPENAI_STT: AISpeechToTextCandidate = AISpeechToTextCandidate(
    engine="openai", api_key="o-key"
)


def _transcribe_with_report(*candidates: AISpeechToTextCandidate) -> tuple[Any, Any]:
    """(result, the one request record the transcription wrote)."""
    with collect_request_cost_reports() as list_reports:
        result = speech_to_text_with_fallback(AUDIO, "audio/webm", list(candidates))
    (report,) = list_reports
    return result, report


def test_a_gemini_transcript_has_its_cost() -> None:
    result, report = _transcribe_with_report(GEMINI_STT)
    assert report.operation == "speech_to_text" and report.status == "ok"
    (item,) = report.calls
    assert item.provider == "google" and item.model == result.model
    assert item.input_tokens == 110 and item.output_tokens == 4 and item.served
    rates = get_model_pricing("google", result.model).token_rates
    assert report.total_usd == (
        (110 * rates.input_per_1m + 4 * rates.output_per_1m) / 1_000_000
    )
    assert report.unpriced_calls == 0 and report.wasted_usd == 0
    assert result.text not in report.model_dump_json()


def test_thinking_tokens_are_billed_output(monkeypatch: pytest.MonkeyPatch) -> None:
    generate = FakeGenaiClient._generate

    def _with_thinking(self: Any, **kwargs: Any) -> Any:
        response = generate(self, **kwargs)
        response.usage_metadata.thoughts_token_count = 20
        response.model_version = "gemini-snapshot"
        response.response_id = "resp-1"
        return response

    monkeypatch.setattr(FakeGenaiClient, "_generate", _with_thinking)
    result, report = _transcribe_with_report(GEMINI_STT)
    assert result.output_tokens == 24
    (item,) = report.calls
    assert item.output_tokens == 24 and item.reasoning_tokens == 20
    assert item.provider_reported_model == "gemini-snapshot"
    assert item.provider_response_id == "resp-1"


@pytest.mark.parametrize(
    ("str_model", "str_text", "str_audio", "str_output"),
    [
        ("gemini-3.1-flash-lite", "0.25", "0.50", "1.50"),
        ("gemini-2.5-flash-lite", "0.10", "0.30", "0.40"),
    ],
)
def test_audio_with_its_own_price_is_billed_at_it(
    str_model: str, str_text: str, str_audio: str, str_output: str
) -> None:
    # 110 input tokens: 64 of audio and the 46-token instruction.
    _, report = _transcribe_with_report(
        GEMINI_STT.model_copy(update={"model": str_model})
    )
    assert report.unpriced_calls == 0
    assert report.total_usd == (
        (46 * Decimal(str_text) + 64 * Decimal(str_audio) + 4 * Decimal(str_output))
        / 1_000_000
    )


def test_cached_audio_is_billed_at_its_cached_price(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generate = FakeGenaiClient._generate

    def _with_cache(self: Any, **kwargs: Any) -> Any:
        response = generate(self, **kwargs)
        response.usage_metadata.cached_content_token_count = 40
        response.usage_metadata.cache_tokens_details = [
            SimpleNamespace(modality="AUDIO", token_count=40)
        ]
        return response

    monkeypatch.setattr(FakeGenaiClient, "_generate", _with_cache)
    result, report = _transcribe_with_report(
        GEMINI_STT.model_copy(update={"model": "gemini-2.5-flash-lite"})
    )
    # The result still reports all 64 audio tokens, cached ones included.
    assert result.audio_input_tokens == 64
    assert report.total_usd == (
        46 * Decimal("0.10")
        + 24 * Decimal("0.30")
        + 40 * Decimal("0.03")
        + 4 * Decimal("0.40")
    ) / Decimal(1_000_000)


def test_a_transcript_billed_by_time_costs_its_length() -> None:
    _, report = _transcribe_with_report(OPENAI_STT)
    assert report.calls[0].provider == "openai"
    assert report.total_usd == Decimal("3.5") * Decimal("0.0045") / 60
    assert report.unpriced_calls == 0


def test_a_failed_engine_is_a_failed_call_on_the_same_record() -> None:
    FakeOpenAI.raise_error = _openai_error(openai.RateLimitError, 429)
    _, report = _transcribe_with_report(OPENAI_STT, GEMINI_STT)
    failed, answered = report.calls
    assert failed.provider == "openai" and failed.outcome == "error"
    assert failed.fallback_reason == AiFallbackReason.RATE_LIMITED.value
    assert not failed.billed and not failed.served
    assert answered.provider == "google" and answered.served
    assert report.status == "ok" and report.failed_calls == 1


def test_an_engine_with_no_key_is_not_a_call() -> None:
    _, report = _transcribe_with_report(
        AISpeechToTextCandidate(engine="openai"), GEMINI_STT
    )
    assert [item.provider for item in report.calls] == ["google"]


def test_a_chain_that_fails_writes_an_error_record() -> None:
    FakeOpenAI.raise_error = _openai_error(openai.RateLimitError, 429)
    with collect_request_cost_reports() as list_reports:
        with pytest.raises(AiSpeechToTextFallbackError):
            speech_to_text_with_fallback(AUDIO, "audio/webm", [OPENAI_STT])
    (report,) = list_reports
    assert report.status == "error" and report.failed_calls == 1


def test_the_async_twin_writes_the_record_with_the_callers_id() -> None:
    async def _run() -> list[Any]:
        token = set_request_id("caller-1")
        try:
            with collect_request_cost_reports() as list_reports:
                await aspeech_to_text_with_fallback(AUDIO, "audio/webm", [GEMINI_STT])
        finally:
            reset_request_id(token)
        return list_reports

    (report,) = asyncio.run(_run())
    assert report.request_id == "caller-1"


def test_the_call_carries_the_callers_tags(monkeypatch: pytest.MonkeyPatch) -> None:
    list_contexts: list[Any] = []
    build = stt._build_call_context

    def _keep(*args: Any) -> Any:
        list_contexts.append(build(*args))
        return list_contexts[-1]

    monkeypatch.setattr(stt, "_build_call_context", _keep)
    with observability_tags({"customer": "acme"}):
        _, report = _transcribe_with_report(GEMINI_STT)
    (context,) = list_contexts
    assert context.dict_tags["customer"] == "acme"
    assert context.dict_tags["request_id"] == report.request_id


def test_cloud_speech_to_text_is_recorded_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The voice client records its own call; the chain must not add another."""
    from ai_api_unified.voice.ai_voice_factory import AIVoiceFactory

    monkeypatch.setenv("GOOGLE_AUTH_METHOD", "service_account")

    class _Voice:
        def speech_to_text(self, audio: bytes, language: str | None) -> str:
            with request_cost_scope("inner") as scope:
                assert not scope.bool_owner
            return "cloud text"

    monkeypatch.setattr(AIVoiceFactory, "create", lambda *a, **k: _Voice())
    result, report = _transcribe_with_report(AISpeechToTextCandidate(engine="google"))
    assert result.text == "cloud text"
    assert report.calls == []
