# test_lifecycle_checks_every_engine.py
"""
Every engine refuses a retired model and warns on a deprecated one.

Covers the engines that skipped the check until 4.23.0: Bedrock images,
Bedrock video, Nova Sonic, and speech to text. Nothing reaches the network.
"""

from __future__ import annotations

import warnings
from datetime import date
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest

from ai_api_unified.ai_provider_exceptions import AiProviderConfigurationError
from ai_api_unified.pricing import (
    DICT_MODEL_INFO,
    ModelLifecycleStatus,
    pricing_registry,
)
from ai_api_unified.pricing.pricing_registry import enforce_model_lifecycle
from ai_api_unified.voice import ai_speech_to_text as stt

ACTIVE: ModelLifecycleStatus = ModelLifecycleStatus.ACTIVE
DEPRECATED: ModelLifecycleStatus = ModelLifecycleStatus.DEPRECATED
RETIRED: ModelLifecycleStatus = ModelLifecycleStatus.RETIRED


@pytest.fixture(autouse=True)
def fresh_warnings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each test sees the once-per-process warning, with strict mode off."""
    monkeypatch.setattr(pricing_registry, "_SET_WARNED_MODELS", set())
    monkeypatch.setenv("AI_STRICT_DEPRECATIONS", "false")


@pytest.mark.parametrize(
    ("provider", "model", "status", "sunset", "replacement"),
    [
        ("bedrock", "amazon.nova-canvas-v1:0", RETIRED, date(2026, 9, 30), None),
        ("bedrock", "amazon.nova-reel-v1:0", RETIRED, date(2026, 9, 30), None),
        ("bedrock", "amazon.nova-reel-v1:1", RETIRED, date(2026, 9, 30), None),
        (
            "bedrock",
            "amazon.nova-sonic-v1:0",
            RETIRED,
            date(2026, 9, 14),
            "amazon.nova-2-5-sonic",
        ),
        ("bedrock", "zai.glm-4.7", DEPRECATED, date(2027, 3, 30), "zai.glm-5"),
        ("bedrock", "zai.glm-4.7-flash", DEPRECATED, date(2027, 3, 30), None),
        ("elevenlabs", "scribe_v2", ACTIVE, None, None),
        ("elevenlabs", "scribe_v1", DEPRECATED, None, "scribe_v2"),
        (
            "google",
            "gemini-embedding-001",
            ACTIVE,
            date(2028, 5, 14),
            "gemini-embedding-2",
        ),
    ],
)
def test_the_record_matches_the_providers_notice(
    provider: str,
    model: str,
    status: ModelLifecycleStatus,
    sunset: date | None,
    replacement: str | None,
) -> None:
    info = DICT_MODEL_INFO[(provider, model)]
    assert (info.status, info.sunset_date, info.recommended_replacement) == (
        status,
        sunset,
        replacement,
    )


def test_a_date_on_an_active_model_changes_no_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # gemini-embedding-001 is a default, so strict mode must not refuse it.
    monkeypatch.setenv("AI_STRICT_DEPRECATIONS", "true")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        enforce_model_lifecycle("google", "gemini-embedding-001")


class TestBedrock:
    @pytest.fixture(autouse=True)
    def boto(self) -> Any:
        pytest.importorskip("boto3")
        with patch("ai_api_unified.ai_bedrock_base.boto3") as boto3:
            yield boto3

    def test_nova_canvas_is_refused_before_a_client_is_built(self, boto: Any) -> None:
        from ai_api_unified.images.ai_bedrock_images import AINovaCanvasImages

        with pytest.raises(AiProviderConfigurationError, match="retired.*2026-09-30"):
            AINovaCanvasImages(model="amazon.nova-canvas-v1:0")
        assert not boto.mock_calls

    @pytest.mark.parametrize(
        "model", ["amazon.nova-reel-v1:0", "amazon.nova-reel-v1:1"]
    )
    def test_nova_reel_is_refused_before_a_client_is_built(
        self, boto: Any, model: str
    ) -> None:
        from ai_api_unified.videos.ai_bedrock_videos import AINovaReelVideos

        with pytest.raises(AiProviderConfigurationError, match="retired.*2026-09-30"):
            AINovaReelVideos(model=model)
        assert not boto.mock_calls

    def test_the_first_nova_sonic_is_refused_and_names_the_new_one(
        self, boto: Any
    ) -> None:
        # The Nova Sonic SDK needs Python 3.12 or later.
        pytest.importorskip("aws_sdk_bedrock_runtime")
        from ai_api_unified.speech_to_speech.ai_bedrock_speech_to_speech import (
            AINovaSonicSpeechToSpeech,
        )

        with pytest.raises(AiProviderConfigurationError, match="amazon.nova-2-5-sonic"):
            AINovaSonicSpeechToSpeech(model="amazon.nova-sonic-v1:0")
        assert not boto.mock_calls


class TestSpeechToTextWithFallback:
    AUDIO: bytes = b"fake-webm"

    @pytest.fixture(autouse=True)
    def engines(self, monkeypatch: pytest.MonkeyPatch) -> dict[str, Mock]:
        dict_mocks: dict[str, Mock] = {
            "openai": Mock(
                return_value=stt.AISpeechToTextResult(
                    text="openai", engine="openai", model="m"
                )
            ),
            "google": Mock(
                return_value=stt.AISpeechToTextResult(
                    text="gemini", engine="google", model="m"
                )
            ),
        }
        monkeypatch.setattr(stt, "_openai_transcribe", dict_mocks["openai"])
        monkeypatch.setattr(stt, "_gemini_transcribe", dict_mocks["google"])
        # Normal return with the fakes, for call checks.
        return dict_mocks

    def _run(self, *candidates: tuple[str, str]) -> stt.AISpeechToTextResult:
        return stt.speech_to_text_with_fallback(
            self.AUDIO,
            "audio/webm",
            [
                stt.AISpeechToTextCandidate(engine=engine, model=model, api_key="k")
                for engine, model in candidates
            ],
        )

    def test_a_retired_model_moves_the_chain_on(self, engines: dict[str, Mock]) -> None:
        result = self._run(("google", "gemini-2.0-flash"), ("openai", "gpt-transcribe"))
        assert result.text == "openai"
        assert not engines["google"].called
        assert "retired" in result.attempts[0].message

    def test_a_retired_model_alone_fails_and_says_why(
        self, engines: dict[str, Mock]
    ) -> None:
        with pytest.raises(stt.AiSpeechToTextFallbackError, match="retired"):
            self._run(("google", "gemini-2.0-flash"))
        assert not engines["google"].called

    def test_a_deprecated_model_warns_and_runs(self) -> None:
        with pytest.warns(DeprecationWarning, match="gemini-3.1-flash-lite"):
            result = self._run(("google", "gemini-3.1-flash-lite"))
        assert result.text == "gemini"


class TestVoiceEngineSpeechToText:
    def _elevenlabs(self) -> tuple[Any, Mock]:
        pytest.importorskip("elevenlabs")
        from ai_api_unified.voice.ai_voice_elevenlabs import AIVoiceElevenLabs

        convert: Mock = Mock(return_value=SimpleNamespace(text="hello"))
        client: AIVoiceElevenLabs = AIVoiceElevenLabs.model_construct(
            engine="elevenlabs",
            client=SimpleNamespace(speech_to_text=SimpleNamespace(convert=convert)),
        )
        # Normal return with a bound call and the provider fake.
        return lambda: client.speech_to_text(b"audio"), convert

    def test_elevenlabs_sends_scribe_v2(self) -> None:
        call, convert = self._elevenlabs()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert call() == "hello"
        assert convert.call_args.kwargs["model_id"] == "scribe_v2"

    def test_strict_mode_still_transcribes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        call, convert = self._elevenlabs()
        monkeypatch.setenv("AI_STRICT_DEPRECATIONS", "true")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert call() == "hello"
        assert convert.called

    def test_strict_mode_refuses_scribe_v1(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("AI_STRICT_DEPRECATIONS", "true")
        with pytest.raises(AiProviderConfigurationError, match="scribe_v2"):
            enforce_model_lifecycle("elevenlabs", "scribe_v1")

    def test_openai_voice_refuses_a_retired_transcriber(self) -> None:
        pytest.importorskip("openai")
        from ai_api_unified.voice.ai_voice_openai import AIVoiceOpenAI

        with pytest.raises(AiProviderConfigurationError, match="retired"):
            AIVoiceOpenAI.speech_to_text(SimpleNamespace(STT_MODEL="gpt-5"), b"audio")
