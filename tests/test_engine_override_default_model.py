# ruff: noqa: E402

"""
Tests for the model an engine override gets when the call names none.

A configured model belongs to its configured engine. An override to another
engine uses that engine's default model, never the configured one.
"""

from typing import Any, ClassVar
from unittest.mock import patch

import pytest

for str_module in ("openai", "anthropic", "boto3", "google.genai", "voyageai"):
    pytest.importorskip(str_module)

from ai_api_unified.ai_factory import AIFactory
from ai_api_unified.thinking import AIThinkingLevel
from ai_api_unified.ai_provider_exceptions import (
    AiModelDeniedError,
    AiModelRequiredError,
    AiProviderConfigurationError,
    AiProviderConfigurationValueError,
)
from ai_api_unified.completions.ai_anthropic_completions import AiAnthropicCompletions
from ai_api_unified.completions.ai_bedrock_completions import AiBedrockCompletions
from ai_api_unified.completions.ai_google_gemini_completions import (
    GoogleGeminiCompletions,
)
from ai_api_unified.completions.ai_openai_completions import AiOpenAICompletions
from ai_api_unified.embeddings.ai_voyage_embeddings import AiVoyageEmbeddings
from ai_api_unified.speech_to_speech.ai_openai_speech_to_speech import (
    DEFAULT_OPENAI_REALTIME_MODEL,
)
from ai_api_unified.videos.ai_bedrock_videos import AINovaReelVideos

SONIC: str = "amazon.nova-2-5-sonic"


@pytest.fixture(autouse=True)
def _settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fake keys, and no model selection but what a test sets."""
    for str_key in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GOOGLE_GEMINI_API_KEY",
        "VOYAGE_API_KEY",
        "AZURE_OPENAI_API_KEY",
    ):
        monkeypatch.setenv(str_key, "test-key")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com")
    monkeypatch.setenv("CLASSIFIER_ENGINE", "")
    monkeypatch.setenv("CLASSIFIER_MODEL_NAME", "")
    monkeypatch.setenv("EMBEDDING_DIMENSIONS", "0")


def _configure(
    monkeypatch: pytest.MonkeyPatch, str_prefix: str, str_engine: str, str_model: str
) -> None:
    monkeypatch.setenv(f"{str_prefix}_ENGINE", str_engine)
    monkeypatch.setenv(f"{str_prefix}_MODEL_NAME", str_model)


def _allow_retired_nova(monkeypatch: pytest.MonkeyPatch) -> None:
    """Lets a retired Nova default build: these tests are about which model wins."""
    for str_module in ("images.ai_bedrock_images", "videos.ai_bedrock_videos"):
        monkeypatch.setattr(
            f"ai_api_unified.{str_module}.enforce_model_lifecycle",
            lambda *_: None,
        )


class TestSpeechToSpeech:
    CONFIG: dict[str, Any] = {
        "speech_to_speech": {"engine": "nova-sonic", "model": SONIC},
        "model_check": {"mode": "off"},
    }

    def test_an_override_uses_its_own_default(self) -> None:
        client = AIFactory.get_ai_speech_to_speech_client(
            speech_to_speech_engine="openai-realtime", config=self.CONFIG
        )
        assert client.model == DEFAULT_OPENAI_REALTIME_MODEL

    def test_naming_the_configured_engine_keeps_its_model(self) -> None:
        # The Nova Sonic SDK needs Python 3.12 or later.
        pytest.importorskip("aws_sdk_bedrock_runtime")
        config = {
            **self.CONFIG,
            "speech_to_speech": {"engine": "nova-sonic", "model": "custom-sonic"},
        }
        client = AIFactory.get_ai_speech_to_speech_client(
            speech_to_speech_engine=" Nova-Sonic ", config=config
        )
        assert client.model == "custom-sonic"

    def test_an_explicit_model_wins(self) -> None:
        client = AIFactory.get_ai_speech_to_speech_client(
            "gpt-realtime-custom", "openai-realtime", config=self.CONFIG
        )
        assert client.model == "gpt-realtime-custom"


class TestCompletions:
    @pytest.mark.parametrize(
        ("str_engine", "class_client"),
        [
            ("claude", AiAnthropicCompletions),
            ("google-gemini", GoogleGeminiCompletions),
            ("bedrock", AiBedrockCompletions),
        ],
    )
    def test_an_override_uses_its_own_default(
        self, monkeypatch: pytest.MonkeyPatch, str_engine: str, class_client: Any
    ) -> None:
        _configure(monkeypatch, "COMPLETIONS", "openai", "gpt-6-luna")
        # The Gemini engine looks its model up while it builds.
        with patch.object(GoogleGeminiCompletions, "get_client"):
            client = AIFactory.get_ai_completions_client(completions_engine=str_engine)
        assert isinstance(client, class_client)
        assert client.completions_model == class_client.DEFAULT_COMPLETIONS_MODEL

    def test_engines_of_one_provider_share_the_configured_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _configure(monkeypatch, "COMPLETIONS", "openai", "gpt-6-luna")
        client = AIFactory.get_ai_completions_client(
            completions_engine="openai-responses"
        )
        assert client.completions_model == "gpt-6-luna"

    def test_a_model_with_no_configured_engine_goes_to_the_named_engine(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _configure(monkeypatch, "COMPLETIONS", "", "claude-haiku-5-5")
        client = AIFactory.get_ai_completions_client(completions_engine="claude")
        assert client.completions_model == "claude-haiku-5-5"

    def test_an_engine_without_a_default_asks_for_a_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _configure(monkeypatch, "COMPLETIONS", "openai", "gpt-6-luna")
        with pytest.raises(ValueError, match="needs a model"):
            AIFactory.get_ai_completions_client(completions_engine="azure-openai")

    @pytest.mark.parametrize(
        "completions",
        [
            {"engine": "claude", "model": "claude-sonnet-5-5"},
            {"engine": "claude"},
            {},
        ],
        ids=["another engine's model", "an engine and no model", "nothing"],
    )
    @pytest.mark.parametrize(
        ("capability", "engine"),
        [
            ("completions", "azure-openai"),
            ("completions", "openai-compatible"),
            ("classification", "openai-compatible"),
        ],
    )
    def test_a_missing_model_has_its_own_type(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capability: str,
        engine: str,
        completions: dict[str, str],
    ) -> None:
        """Whatever is configured, so a service can answer it as a bad request."""
        _configure(monkeypatch, "COMPLETIONS", "", "")
        monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key")
        monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com")
        monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "http://localhost:9/v1")
        config = {"model_check": {"mode": "off"}, "completions": completions}
        with pytest.raises(AiModelRequiredError, match="needs a model") as info:
            if capability == "completions":
                AIFactory.get_ai_completions_client(
                    completions_engine=engine, config=config
                )
            else:
                AIFactory.get_ai_classifier_client(
                    classifier_engine=engine, config=config
                )
        assert isinstance(info.value, ValueError)
        assert isinstance(info.value, AiProviderConfigurationError)
        assert not isinstance(info.value, AiProviderConfigurationValueError)

    def test_a_blank_fallback_uses_its_own_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _configure(monkeypatch, "COMPLETIONS", "openai", "gpt-6-luna")
        chain = AIFactory.get_ai_completions_client(fallbacks=[("claude", "")])
        fallback = chain._client_at(1)
        assert fallback.completions_model == (
            AiAnthropicCompletions.DEFAULT_COMPLETIONS_MODEL
        )


class TestPolicy:
    """A deny pattern that names a model holds when it is the default."""

    @staticmethod
    def _config(**sections: Any) -> dict[str, Any]:
        return {"model_check": {"mode": "off"}, **sections}

    def test_a_denied_completions_default(self) -> None:
        str_default = AiAnthropicCompletions.DEFAULT_COMPLETIONS_MODEL
        with pytest.raises(AiModelDeniedError) as info:
            AIFactory.get_ai_completions_client(
                completions_engine="claude",
                config=self._config(
                    completions={"engine": "openai", "model": "gpt-6-luna"},
                    deny=[f"claude:{str_default}"],
                ),
            )
        assert (info.value.engine, info.value.model) == ("claude", str_default)

    def test_a_denied_speech_default(self) -> None:
        with pytest.raises(AiModelDeniedError) as info:
            AIFactory.get_ai_speech_to_speech_client(
                speech_to_speech_engine="openai-realtime",
                config=self._config(
                    speech_to_speech={"engine": "nova-sonic", "model": SONIC},
                    deny=[f"openai-realtime:{DEFAULT_OPENAI_REALTIME_MODEL}"],
                ),
            )
        assert info.value.model == DEFAULT_OPENAI_REALTIME_MODEL

    def test_a_denied_video_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Video clients expose model_name as a method, not a property."""
        _allow_retired_nova(monkeypatch)
        with pytest.raises(AiModelDeniedError) as info:
            AIFactory.get_ai_video_client(
                video_engine="bedrock",
                config=self._config(deny=["bedrock:amazon.nova-reel-v1:1"]),
            )
        assert info.value.model == "amazon.nova-reel-v1:1"

    def test_a_denied_image_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # A per-call config has no images section, so the engine is a setting.
        _configure(monkeypatch, "IMAGE", "bedrock", "")
        _allow_retired_nova(monkeypatch)
        with pytest.raises(AiModelDeniedError) as info:
            AIFactory.get_ai_images_client(
                config=self._config(deny=["bedrock:amazon.nova-canvas-v1:0"])
            )
        assert info.value.model == "amazon.nova-canvas-v1:0"

    def test_an_engine_wide_allow_covers_the_default(self) -> None:
        client = AIFactory.get_ai_completions_client(
            completions_engine="claude",
            config=self._config(
                completions={"engine": "openai", "model": "gpt-6-luna"},
                allow=["claude:*"],
            ),
        )
        assert client.model_name == AiAnthropicCompletions.DEFAULT_COMPLETIONS_MODEL


class TestPerCallConfig:
    """A per-call config that names no model never gets the process's model."""

    OFF: ClassVar[dict[str, Any]] = {"model_check": {"mode": "off"}}

    def test_an_engine_without_a_default_asks_for_a_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _configure(monkeypatch, "COMPLETIONS", "claude", "claude-sonnet-5-5")
        monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key")
        monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com")
        with pytest.raises(AiModelRequiredError, match="no completions.model is"):
            AIFactory.get_ai_completions_client(
                completions_engine="azure-openai", config=self.OFF
            )

    def test_a_classifier_without_a_default_asks_for_a_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _configure(monkeypatch, "COMPLETIONS", "openai-compatible", "server-model")
        monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "http://localhost:9/v1")
        with pytest.raises(AiModelRequiredError, match="no completions.model is"):
            AIFactory.get_ai_classifier_client(
                classifier_engine="openai-compatible", config=self.OFF
            )

    def test_a_classifier_uses_the_configs_completions_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _configure(monkeypatch, "COMPLETIONS", "claude", "claude-sonnet-5-5")
        client = AIFactory.get_ai_classifier_client(
            classifier_engine="claude",
            config={
                **self.OFF,
                "completions": {"engine": "claude", "model": "claude-haiku-5-5"},
            },
        )
        assert client.model_name == "claude-haiku-5-5"

    def test_a_classifier_never_takes_the_process_thinking_level(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CLASSIFIER_THINKING", "high")
        kwargs = {"classifier_engine": "claude", "model_name": "claude-opus-5"}
        process = AIFactory.get_ai_classifier_client(**kwargs)
        per_call = AIFactory.get_ai_classifier_client(**kwargs, config=self.OFF)
        assert process.completions_client.thinking_level == AIThinkingLevel.HIGH
        assert per_call.completions_client.thinking_level == AIThinkingLevel.OFF


class TestEmbeddings:
    def test_an_override_uses_its_own_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _configure(monkeypatch, "EMBEDDING", "google-gemini", "gemini-embedding-001")
        openai_client = AIFactory.get_ai_embedding_client(embedding_engine="openai")
        voyage_client = AIFactory.get_ai_embedding_client(embedding_engine="voyage")
        assert openai_client.embedding_model == "text-embedding-3-small"
        assert (
            voyage_client.embedding_model == AiVoyageEmbeddings.DEFAULT_EMBEDDING_MODEL
        )

    def test_the_configured_engine_keeps_its_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _configure(monkeypatch, "EMBEDDING", "openai", "text-embedding-3-large")
        client = AIFactory.get_ai_embedding_client(embedding_engine="openai")
        assert client.embedding_model == "text-embedding-3-large"


class TestVideos:
    def test_an_override_uses_its_own_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _configure(
            monkeypatch, "VIDEO", "google-gemini", "veo-3.1-lite-generate-preview"
        )
        _allow_retired_nova(monkeypatch)
        client = AIFactory.get_ai_video_client(video_engine="bedrock")
        assert client.video_model_name == AINovaReelVideos.DEFAULT_VIDEO_MODEL


class TestClassifier:
    def test_an_override_uses_its_own_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _configure(monkeypatch, "COMPLETIONS", "openai", "gpt-6-luna")
        _configure(monkeypatch, "CLASSIFIER", "google-gemini", "gemini-3.8-flash")
        client = AIFactory.get_ai_classifier_client(classifier_engine="claude")
        assert client.model == AiAnthropicCompletions.DEFAULT_COMPLETIONS_MODEL

    def test_a_decision_engine_never_takes_a_completions_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _configure(monkeypatch, "CLASSIFIER", "openai", "gpt-5.6-luna")
        client = AIFactory.get_ai_classifier_client(
            classifier_engine="openai-decisions"
        )
        assert client.model == "gpt-6-luna"

    def test_the_completions_model_serves_its_own_engine(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _configure(monkeypatch, "COMPLETIONS", "openai", "gpt-6-luna")
        client = AIFactory.get_ai_classifier_client(classifier_engine="openai")
        assert isinstance(client.completions_client, AiOpenAICompletions)
        assert client.model == "gpt-6-luna"
