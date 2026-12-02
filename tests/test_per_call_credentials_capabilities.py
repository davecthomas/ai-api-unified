# ruff: noqa: E402
# test_per_call_credentials_capabilities.py
"""
Per-call provider keys for embeddings, images, videos, and voice: each
factory builds its SDK client with the caller's key and never reads the
environment's, stamps the credential_id, checks the model with the caller's
key, and refuses an engine that cannot take one.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("openai")

from ai_api_unified import AIFactory
from ai_api_unified.ai_base import AIBaseImages, AIBaseVideos
from ai_api_unified.ai_models_config import clear_models_config_cache
from ai_api_unified.ai_provider_exceptions import AiProviderConfigurationError
from ai_api_unified.middleware.response_cache import _client_identity
from ai_api_unified.util.ai_model_checker import AiModelChecker, AiModelCheckStatus

ENV_OPENAI_KEY: str = "env-openai-key-0000"
ENV_GEMINI_KEY: str = "env-gemini-key-0000"
USER_KEY: str = "user-key-1111"
CREDENTIAL_ID: str = "user-1"

DICT_BASE_ENV: dict[str, str] = {
    "AI_MODELS_CONFIG": "",
    "OPENAI_API_KEY": ENV_OPENAI_KEY,
    "GOOGLE_GEMINI_API_KEY": ENV_GEMINI_KEY,
    "VOYAGE_API_KEY": "env-voyage-key-0000",
    "ELEVEN_LABS_API_KEY": "env-eleven-key-0000",
    "MICROSOFT_COGNITIVE_SERVICES_API_KEY": "env-azure-key-0000",
    "MICROSOFT_COGNITIVE_SERVICES_REGION": "eastus",
    "AI_MODEL_CHECK": "prune",
}


@contextmanager
def _env(**values: str) -> Iterator[None]:
    with patch.dict(os.environ, {**DICT_BASE_ENV, **values}, clear=False):
        clear_models_config_cache()
        yield
    clear_models_config_cache()


@pytest.fixture(autouse=True)
def _probes() -> Iterator[list[str | None]]:
    """Every probe answers available and records the key it was given."""
    dict_saved = dict(AiModelChecker._DICT_PROBE_BY_ENGINE)
    AiModelChecker.reset_cache()
    list_keys: list[str | None] = []

    def _probe(model: str, base_url: str | None, *, api_key: str | None = None):
        list_keys.append(api_key)
        return AiModelCheckStatus.AVAILABLE, "ok"

    for token in ("openai", "google-gemini", "bedrock"):
        AiModelChecker.register_probe(token, _probe)
    yield list_keys
    AiModelChecker._DICT_PROBE_BY_ENGINE.clear()
    AiModelChecker._DICT_PROBE_BY_ENGINE.update(dict_saved)
    AiModelChecker.reset_cache()


def _keys() -> dict[str, Any]:
    return {
        "api_keys": {"openai": USER_KEY, "google": USER_KEY},
        "credential_id": CREDENTIAL_ID,
    }


class TestEmbeddings:
    def test_openai_embeddings_use_the_callers_key(
        self, _probes: list[str | None]
    ) -> None:
        with (
            _env(),
            patch("ai_api_unified.embeddings.ai_openai_embeddings.OpenAI") as sdk,
        ):
            client = AIFactory.get_ai_embedding_client(
                "openai", "text-embedding-3-small", **_keys()
            )
        assert sdk.call_args.kwargs["api_key"] == USER_KEY
        assert client.credential_id == CREDENTIAL_ID
        assert CREDENTIAL_ID in repr(_client_identity(client))
        # The model check probed with the caller's key.
        assert _probes == [USER_KEY]

    def test_without_keys_the_environment_key_is_used(self) -> None:
        with (
            _env(),
            patch("ai_api_unified.embeddings.ai_openai_embeddings.OpenAI") as sdk,
        ):
            client = AIFactory.get_ai_embedding_client(
                "openai", "text-embedding-3-small"
            )
        assert sdk.call_args.kwargs["api_key"] == ENV_OPENAI_KEY
        assert client.credential_id is None

    def test_gemini_embeddings_pass_the_key_to_the_client(self) -> None:
        pytest.importorskip("google.genai")
        with (
            _env(),
            patch(
                "ai_api_unified.ai_google_base.AIGoogleBase.get_client",
                return_value=MagicMock(),
            ) as get_client,
        ):
            AIFactory.get_ai_embedding_client(
                "google-gemini", "gemini-embedding-001", **_keys()
            )
        assert get_client.call_args.kwargs["api_key"] == USER_KEY

    def test_voyage_uses_the_callers_key(self) -> None:
        pytest.importorskip("voyageai")
        with _env():
            client = AIFactory.get_ai_embedding_client(
                "voyage",
                "voyage-3",
                api_keys={"voyage": USER_KEY},
                credential_id=CREDENTIAL_ID,
            )
        assert client.api_key == USER_KEY

    def test_a_missing_provider_key_never_falls_back(self) -> None:
        with _env(), pytest.raises(AiProviderConfigurationError) as caught:
            AIFactory.get_ai_embedding_client(
                "openai",
                "text-embedding-3-small",
                api_keys={"google": USER_KEY},
                credential_id=CREDENTIAL_ID,
            )
        assert "openai" in str(caught.value)
        assert ENV_OPENAI_KEY not in str(caught.value)

    def test_titan_cannot_take_a_per_call_key_yet(self) -> None:
        pytest.importorskip("boto3")
        with _env(), pytest.raises(AiProviderConfigurationError, match="titan"):
            AIFactory.get_ai_embedding_client(
                "titan", None, api_keys={"openai": USER_KEY}, credential_id="u"
            )


class TestImagesAndVideos:
    def test_gemini_images_and_videos_pass_the_key(self) -> None:
        pytest.importorskip("google.genai")
        with (
            _env(IMAGE_ENGINE="google-gemini"),
            patch(
                "ai_api_unified.ai_google_base.AIGoogleBase.get_client",
                return_value=MagicMock(),
            ) as get_client,
        ):
            images = AIFactory.get_ai_images_client(**_keys())
            assert get_client.call_args.kwargs["api_key"] == USER_KEY
            videos = AIFactory.get_ai_video_client(
                video_engine="google-gemini", **_keys()
            )
            assert get_client.call_args.kwargs["api_key"] == USER_KEY
        assert images.credential_id == videos.credential_id == CREDENTIAL_ID

    def test_openai_images_use_the_callers_key(self) -> None:
        with (
            _env(IMAGE_ENGINE="openai"),
            patch("ai_api_unified.ai_openai_base.OpenAI") as sdk,
        ):
            AIFactory.get_ai_images_client(**_keys())
        assert sdk.call_args.kwargs["api_key"] == USER_KEY

    @pytest.mark.parametrize("base", [AIBaseImages, AIBaseVideos])
    def test_the_base_refuses_an_api_key_it_would_drop(self, base: type) -> None:
        with pytest.raises(TypeError, match="per-call api_key"):
            base.__init__(MagicMock(), model="m", api_key=USER_KEY)


class TestVoice:
    def test_openai_voice_uses_the_callers_key(self) -> None:
        with _env(), patch("ai_api_unified.ai_openai_base.OpenAI") as sdk:
            client = AIFactory.get_ai_voice_client("openai", **_keys())
        assert sdk.call_args.kwargs["api_key"] == USER_KEY
        assert client.credential_id == CREDENTIAL_ID

    def test_elevenlabs_uses_the_callers_key(self) -> None:
        pytest.importorskip("elevenlabs")
        # The constructor prefetches voices; the fake returns none, so no
        # call leaves the process.
        with (
            _env(),
            patch("ai_api_unified.voice.ai_voice_elevenlabs.ElevenLabs") as sdk,
            patch(
                "ai_api_unified.voice.ai_voice_elevenlabs.AIVoiceElevenLabs"
                "._list_voices_internal",
                return_value=[],
            ),
        ):
            AIFactory.get_ai_voice_client(
                "elevenlabs",
                api_keys={"elevenlabs": USER_KEY},
                credential_id=CREDENTIAL_ID,
            )
        assert sdk.call_args.kwargs["api_key"] == USER_KEY

    def test_azure_speech_uses_the_callers_key(self) -> None:
        pytest.importorskip("azure.cognitiveservices.speech")
        # The whole native SDK is faked: its synthesizer crashes on a mock.
        with (
            _env(),
            patch("ai_api_unified.voice.ai_voice_azure.speechsdk") as speechsdk,
        ):
            AIFactory.get_ai_voice_client(
                "azure",
                api_keys={"azure_speech": USER_KEY},
                credential_id=CREDENTIAL_ID,
            )
        assert speechsdk.SpeechConfig.call_args.kwargs["subscription"] == USER_KEY
