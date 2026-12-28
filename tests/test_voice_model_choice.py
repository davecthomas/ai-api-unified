"""
A caller or models.json chooses the speech model: the name is checked against
the engine's list, the allow/deny rules, and the provider, and each model
publishes and receives only what it supports.
"""

from __future__ import annotations

import asyncio
import warnings
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, Mock, patch

import pytest

from ai_api_unified.ai_factory import AIFactory
from ai_api_unified.ai_models_config import AIModelsConfig
from ai_api_unified.ai_provider_exceptions import (
    AiModelDeniedError,
    AiProviderCapabilityUnsupportedError,
    AiProviderConfigurationError,
    AiProviderConfigurationValueError,
)
from ai_api_unified.middleware.request_cost import request_cost_scope
from ai_api_unified.model_catalog import get_model_catalog
from ai_api_unified.pricing import pricing_registry
from ai_api_unified.util.ai_model_checker import AiModelChecker
from ai_api_unified.util.ai_model_checker import AiModelCheckStatus as S
from ai_api_unified.voice import ai_voice_factory
from ai_api_unified.voice.ai_voice_factory import AIVoiceFactory

# The models on OpenAI's speech endpoint; test_voice_openai_realtime.py covers
# the others.
TUPLE_OPENAI_MODELS: tuple[str, ...] = ("tts-1-hd", "tts-1", "gpt-4o-mini-tts")
OPENAI_DEFAULT_MODEL: str = "gpt-realtime-2.1-mini"


class _Speech:
    """Stands in for client.audio.speech; records each request."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.with_streaming_response = SimpleNamespace(create=self._stream)

    def create(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        return SimpleNamespace(content=b"audio")

    def _stream(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        response = SimpleNamespace(iter_bytes=lambda: [b"au", b"dio"])
        context = Mock()
        context.__enter__ = lambda _self: response
        context.__exit__ = lambda _self, *_args: None
        return context


@pytest.fixture()
def speech() -> _Speech:
    return _Speech()


@pytest.fixture()
def probes() -> Iterator[list[tuple[str, str]]]:
    """Records the provider model checks; a model named in `missing` is gone."""
    dict_saved = dict(AiModelChecker._DICT_PROBE_BY_ENGINE)
    AiModelChecker.reset_cache()
    list_calls: list[tuple[str, str]] = []

    def _probe_for(str_engine: str) -> Any:
        def _probe(model: str, base_url: str | None) -> Any:
            list_calls.append((str_engine, model))
            return S.AVAILABLE, "ok"

        return _probe

    for str_token in ("openai", "google-gemini"):
        AiModelChecker.register_probe(str_token, _probe_for(str_token))
    yield list_calls
    AiModelChecker._DICT_PROBE_BY_ENGINE.clear()
    AiModelChecker._DICT_PROBE_BY_ENGINE.update(dict_saved)
    AiModelChecker.reset_cache()


@pytest.fixture()
def settings(speech: _Speech, probes: Any) -> Iterator[dict[str, Any]]:
    """
    The settings every module reads, changed by a test in place, with the
    OpenAI SDK replaced by `speech`. `config` is the models document.
    """
    ai_openai_base = pytest.importorskip("ai_api_unified.ai_openai_base")
    ai_voice_openai = pytest.importorskip("ai_api_unified.voice.ai_voice_openai")
    dict_settings: dict[str, Any] = {
        "OPENAI_API_KEY": "test-openai-api-key",
        "AI_VOICE_ENGINE": "openai",
        "config": None,
    }
    env = Mock()
    env.get_setting.side_effect = lambda key, default=None: dict_settings.get(
        key, default
    )
    env.get_models_config.side_effect = lambda: dict_settings["config"]
    env.get_geo_residency.side_effect = lambda: dict_settings.get("geo")
    sdk = SimpleNamespace(audio=SimpleNamespace(speech=speech))
    with (
        patch("ai_api_unified.ai_factory.EnvSettings", return_value=env),
        patch.object(ai_voice_factory, "EnvSettings", return_value=env),
        patch.object(ai_voice_openai, "EnvSettings", return_value=env),
        patch.object(ai_openai_base, "EnvSettings", return_value=env),
        patch.object(ai_openai_base, "OpenAI", return_value=sdk),
        patch.object(ai_voice_openai.AIVoiceOpenAI, "_play_bytes"),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore", DeprecationWarning)
        yield dict_settings


def _speak(client: Any, **kwargs: Any) -> bytes:
    return client.text_to_voice(
        text_to_convert="hello",
        voice=client.get_default_voice(),
        audio_format=client.default_audio_format,
        **kwargs,
    )


def _speak_with_prompt(client: Any, str_prompt: str | None) -> bytes:
    return client.text_to_voice_with_emotion_prompt(
        emotion_prompt=str_prompt,
        text_to_convert="hello",
        voice=client.get_default_voice(),
        audio_format=client.default_audio_format,
    )


class TestChoosingTheModel:
    @pytest.mark.parametrize("str_model", TUPLE_OPENAI_MODELS)
    def test_the_named_model_is_the_one_called(
        self, settings: dict[str, Any], speech: _Speech, str_model: str
    ) -> None:
        client = AIFactory.get_ai_voice_client(model_name=str_model)
        assert client.model_name == client.selected_model.name == str_model
        assert _speak(client) == b"audio"
        assert client.stream_audio("hello") == b"audio"
        assert [r["model"] for r in speech.requests] == [str_model, str_model]

    def test_the_voice_factory_takes_the_model_too(
        self, settings: dict[str, Any]
    ) -> None:
        assert AIVoiceFactory.create(model_name=" tts-1 ").model_name == "tts-1"

    def test_no_model_anywhere_is_the_engines_default(
        self, settings: dict[str, Any]
    ) -> None:
        assert AIFactory.get_ai_voice_client().model_name == OPENAI_DEFAULT_MODEL
        assert (
            AIFactory.get_ai_voice_client(model_name=" ").model_name
            == OPENAI_DEFAULT_MODEL
        )
        assert AIVoiceFactory.create().model_name == OPENAI_DEFAULT_MODEL

    def test_the_configured_model_applies_on_both_entry_points(
        self, settings: dict[str, Any]
    ) -> None:
        settings["AI_VOICE_MODEL_NAME"] = "tts-1"
        assert AIFactory.get_ai_voice_client().model_name == "tts-1"
        assert AIVoiceFactory.create().model_name == "tts-1"
        # The call wins over the file.
        named = AIFactory.get_ai_voice_client(model_name="gpt-4o-mini-tts")
        assert named.model_name == "gpt-4o-mini-tts"

    def test_the_configured_model_stays_with_its_engine(
        self, settings: dict[str, Any]
    ) -> None:
        settings["AI_VOICE_ENGINE"] = "google"
        settings["AI_VOICE_MODEL_NAME"] = "gemini-3.8-flash-tts"
        client = AIFactory.get_ai_voice_client(voice_engine="openai")
        assert client.model_name == OPENAI_DEFAULT_MODEL

    def test_the_file_setting_is_voice_model(self) -> None:
        config = AIModelsConfig.model_validate(
            {"voice": {"engine": "openai", "model": "tts-1"}}
        )
        assert config.setting("AI_VOICE_MODEL_NAME") == "tts-1"

    def test_the_default_flag_does_not_follow_the_choice(
        self, settings: dict[str, Any]
    ) -> None:
        client = AIFactory.get_ai_voice_client(model_name="tts-1")
        assert client.get_default_model().name == OPENAI_DEFAULT_MODEL


class TestRefusals:
    def test_an_unknown_named_model_is_the_callers_error(
        self, settings: dict[str, Any], speech: _Speech
    ) -> None:
        for build in (AIFactory.get_ai_voice_client, AIVoiceFactory.create):
            with pytest.raises(AiProviderConfigurationError) as raised:
                build(model_name="tts-9")
            # Not the type that reports a wrong deployment setting.
            assert not isinstance(raised.value, ValueError)
            for str_model in ("'tts-9'", *TUPLE_OPENAI_MODELS):
                assert str_model in str(raised.value)

    def test_an_unknown_configured_model_is_a_configuration_error(
        self, settings: dict[str, Any]
    ) -> None:
        settings["AI_VOICE_MODEL_NAME"] = "tts-9"
        for build in (AIFactory.get_ai_voice_client, AIVoiceFactory.create):
            with pytest.raises(AiProviderConfigurationValueError, match="tts-9"):
                build()

    def test_another_configuration_problem_is_not_the_callers(
        self, settings: dict[str, Any]
    ) -> None:
        settings["OPENAI_BASE_URL_OVERRIDE"] = "http://insecure.invalid/v1"
        with pytest.raises(AiProviderConfigurationValueError, match="insecure"):
            AIFactory.get_ai_voice_client(model_name="tts-1")

    def test_a_denied_model_is_refused_before_anything_is_built(
        self, settings: dict[str, Any]
    ) -> None:
        settings["config"] = AIModelsConfig.model_validate({"deny": ["openai:tts-1"]})
        with patch.object(AIVoiceFactory, "create") as create:
            with pytest.raises(AiModelDeniedError) as raised:
                AIFactory.get_ai_voice_client(model_name="tts-1")
        create.assert_not_called()
        assert (raised.value.engine, raised.value.model) == ("openai", "tts-1")
        assert AIFactory.get_ai_voice_client(model_name="gpt-4o-mini-tts")

    def test_a_denied_default_is_refused_when_no_model_is_named(
        self, settings: dict[str, Any]
    ) -> None:
        settings["config"] = AIModelsConfig.model_validate(
            {"deny": [f"openai:{OPENAI_DEFAULT_MODEL}"]}
        )
        with pytest.raises(AiModelDeniedError, match=OPENAI_DEFAULT_MODEL):
            AIFactory.get_ai_voice_client()

    def test_an_allow_list_refuses_a_named_model_and_warns_on_the_default(
        self, settings: dict[str, Any], caplog: pytest.LogCaptureFixture
    ) -> None:
        # What models_sample.json allowed before voice read the list.
        settings["config"] = AIModelsConfig.model_validate({"allow": ["claude:*"]})
        with pytest.raises(AiModelDeniedError, match="not on the allow list"):
            AIFactory.get_ai_voice_client(model_name="tts-1")
        assert AIFactory.get_ai_voice_client().model_name == OPENAI_DEFAULT_MODEL
        assert f"openai:{OPENAI_DEFAULT_MODEL} is not on the allow list" in caplog.text

        caplog.clear()
        settings["config"] = AIModelsConfig.model_validate({"allow": ["openai:*"]})
        assert AIFactory.get_ai_voice_client(model_name="tts-1").model_name == "tts-1"
        AIFactory.get_ai_voice_client()
        assert "allow list" not in caplog.text

    @pytest.mark.parametrize(
        ("dict_rules", "str_model"),
        [
            ({"deny": ["openai:tts-1"]}, "tts-1-hd"),
            ({"allow": ["openai:tts-1-hd"]}, "tts-1-hd"),
            # The default works although the list lacks it; another does not.
            ({"allow": ["claude:*"]}, None),
        ],
    )
    def test_a_model_selected_later_is_checked_by_the_call(
        self,
        settings: dict[str, Any],
        speech: _Speech,
        dict_rules: dict[str, Any],
        str_model: str | None,
    ) -> None:
        settings["config"] = AIModelsConfig.model_validate(dict_rules)
        client = AIFactory.get_ai_voice_client(model_name=str_model)
        assert client.model_name == (str_model or OPENAI_DEFAULT_MODEL)
        client.selected_model = next(
            m for m in client.list_models_capabilities if m.name == "tts-1"
        )
        with pytest.raises(AiModelDeniedError, match="openai:tts-1 "):
            _speak(client)
        with pytest.raises(AiModelDeniedError, match="openai:tts-1 "):
            client.stream_audio("hello")
        assert speech.requests == []

    def test_a_denied_engine_is_never_built(self, settings: dict[str, Any]) -> None:
        settings["config"] = AIModelsConfig.model_validate({"deny": ["openai"]})
        with patch.object(AIVoiceFactory, "create") as create:
            with pytest.raises(AiModelDeniedError):
                AIFactory.get_ai_voice_client()
        create.assert_not_called()

    @pytest.mark.parametrize("bool_configured", [False, True])
    def test_azure_refuses_a_model_rather_than_ignoring_it(
        self, settings: dict[str, Any], bool_configured: bool
    ) -> None:
        settings["AI_VOICE_ENGINE"] = "azure"
        dict_kwargs: dict[str, str] = {"model_name": "neural_hd"}
        if bool_configured:
            settings["AI_VOICE_MODEL_NAME"] = dict_kwargs.pop("model_name")
        with pytest.raises(
            AiProviderCapabilityUnsupportedError, match="choose a voice"
        ):
            AIFactory.get_ai_voice_client(**dict_kwargs)


class _AzureSpeech:
    """Stands in for the Azure SDK; records what each reading asked for."""

    def __init__(self) -> None:
        self.list_calls: list[tuple[str, str]] = []

    def build(self, *, speech_config: Any, audio_config: Any) -> Any:
        def _speak_text_async(text: str) -> Any:
            self.list_calls.append(
                (
                    speech_config.speech_synthesis_voice_name,
                    speech_config.speech_synthesis_language,
                )
            )
            import azure.cognitiveservices.speech as speechsdk

            result = SimpleNamespace(
                reason=speechsdk.ResultReason.SynthesizingAudioCompleted,
                audio_data=b"audio",
            )
            return SimpleNamespace(get=lambda: result)

        return SimpleNamespace(
            speak_text_async=_speak_text_async, speak_ssml_async=_speak_text_async
        )


@pytest.fixture()
def azure(settings: dict[str, Any]) -> Iterator[_AzureSpeech]:
    """The azure engine with three voices; the first one speaks Spanish."""
    pytest.importorskip("azure.cognitiveservices.speech")
    from ai_api_unified.voice import ai_voice_azure

    list_voices = [
        ai_voice_azure.AIVoiceSelectionAzure(
            voice_id=str_id,
            voice_name=str_id,
            language=str_locale[:2],
            locale=str_locale,
        )
        for str_id, str_locale in (
            ("es-MX-DaliaNeural", "es-MX"),
            ("en-US-Ava:DragonHDLatestNeural", "en-US"),
            ("en-US-AlloyMultilingualNeuralHD", "en-US"),
        )
    ]
    settings |= {
        "AI_VOICE_ENGINE": "azure",
        "MICROSOFT_COGNITIVE_SERVICES_API_KEY": "test-azure-key",
        "MICROSOFT_COGNITIVE_SERVICES_REGION": "westus2",
    }
    env = Mock()
    env.get_setting.side_effect = lambda key, default=None: settings.get(key, default)
    speech = _AzureSpeech()
    with (
        patch.object(ai_voice_azure, "EnvSettings", return_value=env),
        patch.object(
            ai_voice_azure.speechsdk, "SpeechConfig", return_value=MagicMock()
        ),
        patch.object(ai_voice_azure.speechsdk, "SpeechSynthesizer", speech.build),
        patch.object(
            ai_voice_azure.AIVoiceAzure, "_build_voice_catalog", lambda _: list_voices
        ),
    ):
        yield speech


def _assert_features_match_the_catalog(client: Any, str_engine: str) -> None:
    """Every model a client lists reports what the model catalog says of it."""
    dict_catalog: dict[str, Any] = {
        model.model: use.speech
        for model in get_model_catalog().models
        for use in model.uses
        if use.speech is not None and str_engine in use.engines
    }
    assert client.list_models_capabilities
    # Loop over the client's models, each of which the catalog must have.
    for model in client.list_models_capabilities:
        speech = dict_catalog[model.name]
        assert model.capabilities.supports_multi_speaker is (
            speech.supports_multi_speaker
        ), model.name
        assert model.capabilities.max_speakers == speech.max_speakers, model.name
        assert model.capabilities.supports_audio_chunks is (
            speech.supports_audio_chunks
        ), model.name


class TestAzureVoices:
    def test_features_match_the_catalog(
        self, settings: dict[str, Any], azure: _AzureSpeech
    ) -> None:
        _assert_features_match_the_catalog(AIFactory.get_ai_voice_client(), "azure")

    @pytest.mark.parametrize(
        ("str_voice_id", "str_model"),
        [
            ("en-US-JennyNeural", "neural"),
            ("en-US-Ava:DragonHDLatestNeural", "neural_hd"),
            ("en-US-AlloyMultilingualNeural", "openai_neural"),
            ("en-US-AlloyMultilingualNeuralHD", "openai_hd"),
            ("en-US-AlloyTurboMultilingualNeural", "neural"),
            ("Microsoft Voice (en-US, AlloyMultilingualNeuralHD)", "openai_hd"),
        ],
    )
    def test_the_voice_id_gives_the_model_family(
        self, str_voice_id: str, str_model: str
    ) -> None:
        pytest.importorskip("azure.cognitiveservices.speech")
        from ai_api_unified.voice.ai_voice_azure import AIVoiceAzure

        assert AIVoiceAzure.model_for_voice(str_voice_id) == str_model

    def test_a_denied_family_is_refused_when_a_call_uses_its_voice(
        self, settings: dict[str, Any], azure: _AzureSpeech
    ) -> None:
        settings["config"] = AIModelsConfig.model_validate(
            {"deny": ["azure:neural_hd"]}
        )
        client = AIFactory.get_ai_voice_client()
        _, voice_hd, voice_openai = client.list_available_voices

        with pytest.raises(AiModelDeniedError, match="azure:neural_hd"):
            client.text_to_voice(
                text_to_convert="hello",
                voice=voice_hd,
                audio_format=client.default_audio_format,
            )
        with pytest.raises(AiModelDeniedError, match="azure:neural_hd"):
            client.stream_audio("hello", voice=voice_hd)
        assert azure.list_calls == []

        client.text_to_voice(
            text_to_convert="hello",
            voice=voice_openai,
            audio_format=client.default_audio_format,
        )
        assert azure.list_calls == [("en-US-AlloyMultilingualNeuralHD", "en-US")]

    @pytest.mark.parametrize(
        "str_tag",
        [
            "<voice name='en-US-Ava:DragonHDLatestNeural'>",
            '<voice effect=">" name = "en-US-Ava:DragonHDLatestNeural">',
            "<voice name='en-US-Ava&#58;&#68;ragonHDLatestNeural'>",
            "<!-- name=' --><voice name='en-US-Ava:DragonHDLatestNeural'>",
        ],
    )
    def test_a_denied_family_is_refused_inside_ssml(
        self, settings: dict[str, Any], azure: _AzureSpeech, str_tag: str
    ) -> None:
        settings["config"] = AIModelsConfig.model_validate(
            {"deny": ["azure:neural_hd"]}
        )
        client = AIFactory.get_ai_voice_client()
        with pytest.raises(AiModelDeniedError, match="azure:neural_hd"):
            client.text_to_voice(
                text_to_convert=f"hello</voice>{str_tag}secret",
                voice=client.get_default_voice(),
                audio_format=client.default_audio_format,
                use_ssml=True,
            )
        assert azure.list_calls == []

    def test_ssml_is_read_only_when_a_family_is_denied(
        self, settings: dict[str, Any], azure: _AzureSpeech
    ) -> None:
        def _speak_ssml(str_text: str) -> None:
            client = AIFactory.get_ai_voice_client()
            client.text_to_voice(
                text_to_convert=str_text,
                voice=client.get_default_voice(),
                audio_format=client.default_audio_format,
                use_ssml=True,
            )

        str_broken = "salt & pepper <break>"
        _speak_ssml(str_broken)
        settings["config"] = AIModelsConfig.model_validate(
            {"deny": ["azure:neural_hd"]}
        )
        with pytest.raises(ValueError, match="not well formed"):
            _speak_ssml(str_broken)
        # Words that only look like a voice, and a prefix Azure knows.
        _speak_ssml("say name='en-US-Ava:DragonHDLatestNeural' aloud")
        _speak_ssml("<mstts:express-as style='cheerful'>hello</mstts:express-as>")
        assert len(azure.list_calls) == 3

    def test_an_allow_list_without_azure_refuses_no_voice(
        self, settings: dict[str, Any], azure: _AzureSpeech
    ) -> None:
        dict_rules: dict[str, Any] = {"allow": ["claude:*"]}
        for bool_refused in (False, True):
            settings["config"] = AIModelsConfig.model_validate(dict_rules)
            client = AIFactory.get_ai_voice_client()
            voice_hd = client.list_available_voices[1]
            if bool_refused:
                with pytest.raises(AiModelDeniedError, match="allow list"):
                    client.stream_audio("hello", voice=voice_hd)
            else:
                assert client.stream_audio("hello", voice=voice_hd) == b"audio"
            # An allow list that names a family means the others are out.
            dict_rules = {"allow": ["azure:neural"]}

    def test_the_selected_voice_keeps_its_language(self, azure: _AzureSpeech) -> None:
        client = AIFactory.get_ai_voice_client()
        assert asyncio.run(client.atext_to_voice("hola")) == b"audio"
        assert azure.list_calls == [("es-MX-DaliaNeural", "es-MX")]


class TestModelCheck:
    def test_a_chosen_openai_model_is_checked_with_the_provider(
        self, settings: dict[str, Any], probes: list[tuple[str, str]]
    ) -> None:
        settings["AI_MODEL_CHECK"] = "prune"
        AIFactory.get_ai_voice_client(model_name="tts-1")
        assert probes == [("openai", "tts-1")]

    def test_a_model_the_provider_dropped_is_refused(
        self, settings: dict[str, Any]
    ) -> None:
        settings["AI_MODEL_CHECK"] = "prune"
        AiModelChecker.register_probe(
            "openai", lambda model, base_url: (S.MISSING, "fake 404")
        )
        with pytest.raises(
            ValueError, match=r"voice model openai:tts-1 .*voice\.model"
        ):
            AIFactory.get_ai_voice_client(model_name="tts-1")

    def test_the_default_and_a_custom_address_are_not_checked(
        self, settings: dict[str, Any], probes: list[tuple[str, str]]
    ) -> None:
        settings["AI_MODEL_CHECK"] = "prune"
        AIFactory.get_ai_voice_client()
        # A server named on the call may have no model catalog to ask.
        AIFactory.get_ai_voice_client(
            model_name="tts-1", base_url="https://gateway.invalid/v1"
        )
        assert probes == []

    @pytest.mark.parametrize(
        "dict_address, str_expected",
        [
            ({}, "https://api.openai.com/v1"),
            ({"OPENAI_BASE_URL": "https://old.invalid/v1"}, "https://old.invalid/v1"),
            (
                {"OPENAI_BASE_URL_OVERRIDE": "https://new.invalid/v1"},
                "https://new.invalid/v1",
            ),
            ({"geo": "US"}, "https://us.api.openai.com/v1"),
        ],
    )
    def test_the_check_asks_the_address_the_client_calls(
        self,
        settings: dict[str, Any],
        dict_address: dict[str, str],
        str_expected: str,
    ) -> None:
        settings.update(dict_address, AI_MODEL_CHECK="prune")
        list_asked: list[str | None] = []

        def _probe(model: str, base_url: str | None) -> Any:
            list_asked.append(base_url)
            return S.AVAILABLE, "ok"

        AiModelChecker.register_probe("openai", _probe)
        client = AIFactory.get_ai_voice_client(model_name="tts-1")
        assert list_asked == [client.base_url] == [str_expected]


class TestADocumentForOneCall:
    """A models document passed on the call decides what is checked and built."""

    @pytest.fixture()
    def process_document(self, monkeypatch: pytest.MonkeyPatch) -> None:
        pytest.importorskip("openai")
        for str_name in ("AI_VOICE_ENGINE", "AI_VOICE_MODEL_NAME"):
            monkeypatch.delenv(str_name, raising=False)
        monkeypatch.setenv("OPENAI_API_KEY", "test-openai-api-key")
        monkeypatch.setenv(
            "AI_MODELS_CONFIG",
            '{"voice": {"engine": "openai", "model": "tts-1-hd"},'
            ' "model_check": {"mode": "off"}}',
        )

    @staticmethod
    def _build(**kwargs: Any) -> Any:
        dict_document: dict[str, Any] = {"model_check": {"mode": "off"}, **kwargs}
        return AIFactory.get_ai_voice_client(config=dict_document)

    def test_its_model_is_built(self, process_document: None) -> None:
        client = self._build(
            voice={"engine": "openai", "model": "tts-1"}, deny=["openai:tts-1-hd"]
        )
        assert client.model_name == "tts-1"

    def test_the_process_model_never_completes_it(
        self, process_document: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(
            "AI_MODELS_CONFIG", '{"voice": {"engine": "openai", "model": "tts-1"}}'
        )
        assert (
            self._build(voice={"engine": "openai"}).model_name == OPENAI_DEFAULT_MODEL
        )

    def test_it_wins_over_the_environment(
        self, process_document: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("AI_VOICE_ENGINE", "elevenlabs")
        monkeypatch.setenv("AI_VOICE_MODEL_NAME", "tts-1-hd")
        client = self._build(voice={"engine": "openai", "model": "tts-1"})
        assert (client.engine, client.model_name) == ("openai", "tts-1")
        with pytest.raises(ValueError, match="voice.engine"):
            self._build()

    def test_its_bad_model_is_a_configuration_error(
        self, process_document: None
    ) -> None:
        with pytest.raises(AiProviderConfigurationValueError, match="tts-9"):
            self._build(voice={"engine": "openai", "model": "tts-9"})


class TestOpenAiModelDifferences:
    def test_features_match_the_catalog(self, settings: dict[str, Any]) -> None:
        _assert_features_match_the_catalog(AIFactory.get_ai_voice_client(), "openai")

    def test_published_capabilities(self, settings: dict[str, Any]) -> None:
        client = AIFactory.get_ai_voice_client()
        assert {
            m.name: (
                m.capabilities.supports_emotion_control,
                m.capabilities.min_speaking_rate,
                m.capabilities.max_speaking_rate,
            )
            for m in client.list_models_capabilities
        } == {
            "gpt-realtime-2.1-mini": (True, 0.25, 1.5),
            "gpt-realtime-2.1": (True, 0.25, 1.5),
            "tts-1-hd": (False, 0.25, 4.0),
            "tts-1": (False, 0.25, 4.0),
            "gpt-4o-mini-tts": (True, 0.25, 4.0),
        }

    @pytest.mark.parametrize("str_model", ["tts-1", "tts-1-hd"])
    def test_instructions_are_not_sent_to_models_that_ignore_them(
        self, settings: dict[str, Any], speech: _Speech, str_model: str
    ) -> None:
        client = AIFactory.get_ai_voice_client(model_name=str_model)
        _speak(client, speaking_rate=1.5)
        client.stream_audio("hello")
        _speak_with_prompt(client, " ")
        assert all("instructions" not in r for r in speech.requests)
        assert speech.requests[0]["speed"] == 1.5
        with pytest.raises(NotImplementedError, match=str_model):
            _speak_with_prompt(client, "whisper")
        assert len(speech.requests) == 3

    def test_a_prompt_replaces_the_default_delivery(
        self, settings: dict[str, Any], speech: _Speech
    ) -> None:
        client = AIFactory.get_ai_voice_client(model_name="gpt-4o-mini-tts")
        _speak(client)
        _speak_with_prompt(client, " whisper ")
        _speak_with_prompt(client, None)
        assert [r["instructions"] for r in speech.requests] == [
            client.DEFAULT_INSTRUCTIONS,
            "whisper",
            client.DEFAULT_INSTRUCTIONS,
        ]

    def test_the_cost_report_names_the_chosen_model(
        self, settings: dict[str, Any]
    ) -> None:
        with request_cost_scope("speak") as scope:
            _speak(AIFactory.get_ai_voice_client(model_name="tts-1"))
        assert scope.report is not None
        assert [call.model for call in scope.report.calls] == ["tts-1"]

    def test_the_shutdown_is_logged(
        self, settings: dict[str, Any], caplog: pytest.LogCaptureFixture
    ) -> None:
        with patch.object(pricing_registry, "_SET_WARNED_MODELS", set()):
            AIFactory.get_ai_voice_client(model_name="gpt-4o-mini-tts")
        assert "'gpt-4o-mini-tts' (openai) is deprecated" in caplog.text
        assert "2027-01-06" in caplog.text
        assert f"use '{OPENAI_DEFAULT_MODEL}' instead" in caplog.text


class TestGoogle:
    @pytest.fixture()
    def build(self) -> Any:
        for str_module in (
            "google.genai",
            "google.cloud.texttospeech",
            "google.cloud.speech_v1p1beta1",
        ):
            pytest.importorskip(str_module)
        from ai_api_unified.voice import ai_voice_google

        def _build(str_setting: str | None = None, **kwargs: Any) -> Any:
            env = Mock()
            env.get_setting.side_effect = lambda key, default=None: {
                "GOOGLE_AUTH_METHOD": "api_key",
                "GOOGLE_GEMINI_API_KEY": "test-api-key",
                "DEFAULT_GEMINI_TTS_MODEL": str_setting,
            }.get(key, default)
            with (
                patch.object(ai_voice_google.texttospeech, "TextToSpeechClient"),
                patch.object(ai_voice_google, "EnvSettings", return_value=env),
            ):
                return ai_voice_google.AIVoiceGoogle(engine="google", **kwargs)

        return _build

    def test_the_named_model_wins_over_the_older_setting(self, build: Any) -> None:
        client = build("gemini-3.8-flash-tts", model_name="gemini-3.8-flash-lite-tts")
        assert client.model_name == "gemini-3.8-flash-lite-tts"
        assert client.get_default_model().name == "gemini-3.8-flash-tts"
        assert build("gemini-3.8-flash-lite-tts").model_name == (
            "gemini-3.8-flash-lite-tts"
        )

    def test_a_model_not_used_logs_no_retirement(
        self, build: Any, caplog: pytest.LogCaptureFixture
    ) -> None:
        with patch.object(pricing_registry, "_SET_WARNED_MODELS", set()):
            build("gemini-2.5-pro-tts", model_name="gemini-3.8-flash-tts")
        assert "deprecated" not in caplog.text

    def test_an_unknown_model_is_refused(self, build: Any) -> None:
        with pytest.raises(AiProviderConfigurationError, match="gemini-3.8-flash-tts"):
            build(model_name="gemini-9-tts")

    def test_features_match_the_catalog(self, build: Any) -> None:
        _assert_features_match_the_catalog(build(), "google")

    def test_no_model_claims_a_speaking_rate(self, build: Any) -> None:
        for model in build().list_models_capabilities:
            assert model.capabilities.min_speaking_rate is None
            assert model.capabilities.max_speaking_rate is None
            assert model.capabilities.supports_emotion_control is True


class TestElevenLabs:
    @pytest.fixture()
    def sdk(self) -> Iterator[Mock]:
        pytest.importorskip("elevenlabs")
        from ai_api_unified.voice import ai_voice_elevenlabs

        sdk = Mock()
        sdk.text_to_speech.convert.return_value = b"audio"
        voice = ai_voice_elevenlabs.AIVoiceSelectionElevenLabs(
            voice_id="v1", voice_name="One"
        )
        with (
            patch.object(ai_voice_elevenlabs, "ElevenLabs", return_value=sdk),
            patch.object(
                ai_voice_elevenlabs.AIVoiceElevenLabs,
                "_list_voices_internal",
                return_value=[voice],
            ) as list_voices,
        ):
            sdk.list_voices = list_voices
            yield sdk

    def _build(self, **kwargs: Any) -> Any:
        from ai_api_unified.voice.ai_voice_elevenlabs import AIVoiceElevenLabs

        return AIVoiceElevenLabs(engine="elevenlabs", api_key="test-key", **kwargs)

    def test_features_match_the_catalog(self, sdk: Mock) -> None:
        _assert_features_match_the_catalog(self._build(), "elevenlabs")

    def test_the_named_model_is_the_one_called(self, sdk: Mock) -> None:
        client = self._build(model_name="eleven_flash_v2_5")
        _speak(client)
        kwargs = sdk.text_to_speech.convert.call_args.kwargs
        assert kwargs["model_id"] == "eleven_flash_v2_5"
        assert kwargs["voice_settings"] is None

    def test_an_unknown_model_costs_no_request(self, sdk: Mock) -> None:
        with pytest.raises(AiProviderConfigurationError, match="eleven_v3"):
            self._build(model_name="eleven_v9")
        sdk.list_voices.assert_not_called()

    def test_the_published_speaking_rate_is_honored(self, sdk: Mock) -> None:
        client = self._build()
        _speak(client, speaking_rate=1.1)
        _speak(client, speaking_rate=1.1, voice_settings={"stability": 0.5})
        _speak(client, speaking_rate=1.1, voice_settings={"speed": 0.8})
        assert [
            call.kwargs["voice_settings"]
            for call in sdk.text_to_speech.convert.call_args_list
        ] == [{"speed": 1.1}, {"speed": 1.1, "stability": 0.5}, {"speed": 0.8}]

    def test_every_model_lists_the_audio_formats(self, sdk: Mock) -> None:
        client = self._build()
        for model in client.list_models_capabilities:
            assert model.capabilities.supported_audio_formats == (
                client.list_output_formats
            )
            assert model.capabilities.supported_audio_formats
