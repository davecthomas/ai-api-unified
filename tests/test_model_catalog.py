# test_model_catalog.py
"""
The model catalog is complete, agrees with the engines, and needs nothing.

It is built from data alone, so these tests compare that data with the engine
classes, the engine registry, and the pricing registry. A model or engine
added in one place and not the other fails here.
"""

from __future__ import annotations

import json
import subprocess
import sys
from decimal import Decimal
from typing import Any

import pytest

from ai_api_unified import (
    AICatalogEngine,
    AICatalogModel,
    AICatalogModelUse,
    AIDescriptionSource,
    AIModelCapability,
    AIModelCatalog,
    ModelLifecycleStatus,
    get_model_catalog,
)
from ai_api_unified.__version__ import __version__
from ai_api_unified.ai_provider_registry import (
    AI_PROVIDER_CAPABILITY_VOICE,
    DICT_TUPLE_AI_PROVIDER_REGISTRY,
)
from ai_api_unified.engine_models import DECISIONS_PRICING_MODEL_PREFIX
from ai_api_unified.model_descriptions import (
    DATE_DESCRIPTIONS_CHECKED,
    DICT_PUBLISHED_DESCRIPTIONS,
    FROZENSET_MODELS_WITHOUT_PUBLISHED_DESCRIPTION,
    PublishedDescription,
)
from ai_api_unified.pricing import DICT_MODEL_INFO
from ai_api_unified.voice.ai_speech_to_text import list_speech_to_text_engines

CATALOG: AIModelCatalog = get_model_catalog()
DICT_ENGINES: dict[tuple[str, str], AICatalogEngine] = {
    (engine.capability.value, engine.engine): engine for engine in CATALOG.engines
}
DICT_MODELS: dict[tuple[str, str], AICatalogModel] = {
    (model.provider, model.model): model for model in CATALOG.models
}


def _use(str_provider: str, str_model: str, str_engine: str) -> AICatalogModelUse:
    """The one use of a model that names an engine outside completions."""
    # Normal return with the classification use for the engine.
    return next(
        use
        for use in DICT_MODELS[(str_provider, str_model)].uses
        if use.capability is AIModelCapability.CLASSIFICATION
        and str_engine in use.engines
    )


class TestCompleteness:
    def test_every_registered_engine_is_listed_and_no_other(self) -> None:
        set_registered: set[tuple[str, str]] = {
            (
                (
                    "text_to_speech"
                    if str_capability == AI_PROVIDER_CAPABILITY_VOICE
                    else str_capability
                ),
                str_engine,
            )
            for str_capability, str_engine in DICT_TUPLE_AI_PROVIDER_REGISTRY
        }
        set_cataloged: set[tuple[str, str]] = {
            tuple_key for tuple_key in DICT_ENGINES if tuple_key[0] != "speech_to_text"
        }
        assert set_cataloged == set_registered

    def test_every_speech_to_text_engine_is_listed(self) -> None:
        set_engines: set[str] = {
            str_engine
            for str_capability, str_engine in DICT_ENGINES
            if str_capability == "speech_to_text"
        }
        # ElevenLabs transcribes through its voice client only.
        assert set_engines == {*list_speech_to_text_engines(), "elevenlabs"}

    def test_every_pricing_registry_entry_has_a_capability(self) -> None:
        list_missing: list[str] = [
            f"{str_provider}:{str_model}"
            for str_provider, str_model in DICT_MODEL_INFO
            if (str_provider, str_model.removeprefix(DECISIONS_PRICING_MODEL_PREFIX))
            not in DICT_MODELS
        ]
        assert not list_missing, (
            "Pricing registry entries the catalog does not place. Add each to "
            "its engine's list in engine_models.py, or to the matching "
            f"_UNLISTED tuple in model_catalog.py: {list_missing}"
        )

    def test_no_engine_or_model_is_listed_twice(self) -> None:
        assert len(DICT_ENGINES) == len(CATALOG.engines)
        assert len(DICT_MODELS) == len(CATALOG.models)
        for model in CATALOG.models:
            for use in model.uses:
                assert len(set(use.engines)) == len(use.engines), model.model

    def test_each_engine_model_and_default_has_a_use_for_that_engine(self) -> None:
        for engine in CATALOG.engines:
            for str_model in engine.models:
                assert any(
                    use.capability is engine.capability and engine.engine in use.engines
                    for use in DICT_MODELS[(engine.provider, str_model)].uses
                ), (engine.engine, str_model)
            assert engine.default_model is None or engine.default_model in engine.models


class TestAgreesWithTheEngines:
    def _assert_engine(
        self,
        str_capability: str,
        str_engine: str,
        list_models: list[str],
        str_default: str,
    ) -> None:
        engine: AICatalogEngine = DICT_ENGINES[(str_capability, str_engine)]
        assert list(engine.models) == list_models
        assert engine.default_model == str_default

    @staticmethod
    def _property(cls: Any) -> list[str]:
        # The lists are plain data; read them without running __init__.
        return list(cls.list_model_names.fget(cls.__new__(cls)))

    def test_openai(self) -> None:
        pytest.importorskip("openai")
        from ai_api_unified.completions.ai_openai_completions import (
            AiOpenAICompletions,
        )
        from ai_api_unified.completions.ai_openai_responses_completions import (
            AiOpenAIResponsesCompletions,
        )
        from ai_api_unified.embeddings.ai_openai_embeddings import AiOpenAIEmbeddings
        from ai_api_unified.images.ai_openai_images import AIOpenAIImages
        from ai_api_unified.speech_to_speech.ai_openai_speech_to_speech import (
            DEFAULT_OPENAI_REALTIME_MODEL,
            AIOpenAIRealtimeSpeechToSpeech,
        )
        from ai_api_unified.videos.ai_openai_videos import AIOpenAIVideos
        from ai_api_unified.voice.ai_voice_openai import AIVoiceOpenAI

        for str_engine, cls in (
            ("openai", AiOpenAICompletions),
            ("openai-responses", AiOpenAIResponsesCompletions),
        ):
            self._assert_engine(
                "completions",
                str_engine,
                self._property(cls),
                cls.DEFAULT_COMPLETIONS_MODEL,
            )
        self._assert_engine(
            "embeddings",
            "openai",
            self._property(AiOpenAIEmbeddings),
            AiOpenAIEmbeddings.embedding_model_default,
        )
        self._assert_engine(
            "images",
            "openai",
            AIOpenAIImages.SUPPORTED_IMAGE_MODELS,
            AIOpenAIImages.DEFAULT_IMAGE_MODEL,
        )
        self._assert_engine(
            "videos",
            "openai",
            AIOpenAIVideos.SUPPORTED_VIDEO_MODELS,
            AIOpenAIVideos.DEFAULT_VIDEO_MODEL,
        )
        self._assert_engine(
            "speech_to_speech",
            "openai-realtime",
            list(AIOpenAIRealtimeSpeechToSpeech.SUPPORTED_SPEECH_TO_SPEECH_MODELS),
            DEFAULT_OPENAI_REALTIME_MODEL,
        )
        self._assert_voice("openai", AIVoiceOpenAI)
        assert DICT_ENGINES[("speech_to_text", "openai")].models == (
            AIVoiceOpenAI.STT_MODEL,
        )

    def test_claude(self) -> None:
        pytest.importorskip("anthropic")
        from ai_api_unified.completions.ai_anthropic_completions import (
            AiAnthropicCompletions,
        )

        self._assert_engine(
            "completions",
            "claude",
            self._property(AiAnthropicCompletions),
            AiAnthropicCompletions.DEFAULT_COMPLETIONS_MODEL,
        )

    def test_google(self) -> None:
        pytest.importorskip("google.genai")
        pytest.importorskip("google.cloud.texttospeech")
        pytest.importorskip("google.cloud.speech_v1p1beta1")
        from ai_api_unified.completions.ai_google_gemini_completions import (
            GEMINI_MODEL_SPECS,
            GoogleGeminiCompletions,
        )
        from ai_api_unified.embeddings.ai_google_gemini_embeddings import (
            GoogleGeminiEmbeddings,
        )
        from ai_api_unified.images.ai_google_gemini_images import AIGoogleGeminiImages
        from ai_api_unified.videos.ai_google_gemini_videos import AIGoogleGeminiVideos
        from ai_api_unified.voice.ai_voice_google import AIVoiceGoogle

        self._assert_engine(
            "completions",
            "google-gemini",
            list(GEMINI_MODEL_SPECS),
            GoogleGeminiCompletions.DEFAULT_COMPLETIONS_MODEL,
        )
        self._assert_engine(
            "embeddings",
            "google-gemini",
            self._property(GoogleGeminiEmbeddings),
            GoogleGeminiEmbeddings.DEFAULT_EMBEDDING_MODEL,
        )
        self._assert_engine(
            "images",
            "google-gemini",
            AIGoogleGeminiImages.SUPPORTED_IMAGE_MODELS,
            AIGoogleGeminiImages.DEFAULT_IMAGE_MODEL,
        )
        self._assert_engine(
            "videos",
            "google-gemini",
            AIGoogleGeminiVideos.SUPPORTED_VIDEO_MODELS,
            AIGoogleGeminiVideos.DEFAULT_VIDEO_MODEL,
        )
        self._assert_voice("google", AIVoiceGoogle)

    def test_bedrock(self) -> None:
        pytest.importorskip("boto3")
        from ai_api_unified.completions.ai_bedrock_completions import (
            AiBedrockCompletions,
            AICompletionsCapabilitiesBedrock,
        )
        from ai_api_unified.embeddings.ai_titan_embeddings import AiTitanEmbeddings
        from ai_api_unified.images.ai_bedrock_images import AINovaCanvasImages
        from ai_api_unified.videos.ai_bedrock_videos import AINovaReelVideos

        list_models: list[str] = self._property(AiBedrockCompletions)
        for engine in CATALOG.engines:
            if engine.provider != "bedrock":
                continue
            if engine.capability is AIModelCapability.COMPLETIONS:
                self._assert_engine(
                    "completions",
                    engine.engine,
                    list_models,
                    AiBedrockCompletions.DEFAULT_COMPLETIONS_MODEL,
                )
            elif engine.capability is AIModelCapability.CLASSIFICATION:
                # Exactly the models the classifier would accept.
                assert list(engine.models) == [
                    str_model
                    for str_model in list_models
                    if AICompletionsCapabilitiesBedrock.for_model(
                        str_model, context_window_length=0
                    ).supports_structured_output
                ]
                # Nova Lite, the completions default, cannot classify.
                assert engine.default_model is None
        assert list(DICT_ENGINES[("embeddings", "titan")].models) == self._property(
            AiTitanEmbeddings
        )
        assert DICT_ENGINES[("images", "bedrock")].models == (
            AINovaCanvasImages.DEFAULT_MODEL_ID,
        )
        self._assert_engine(
            "videos",
            "bedrock",
            AINovaReelVideos.SUPPORTED_VIDEO_MODELS,
            AINovaReelVideos.DEFAULT_VIDEO_MODEL,
        )

    def test_nova_sonic(self) -> None:
        # The async Bedrock SDK needs Python 3.12.
        pytest.importorskip("aws_sdk_bedrock_runtime")
        from ai_api_unified.speech_to_speech.ai_bedrock_speech_to_speech import (
            DEFAULT_NOVA_SONIC_MODEL,
            AINovaSonicSpeechToSpeech,
        )

        self._assert_engine(
            "speech_to_speech",
            "nova-sonic",
            list(AINovaSonicSpeechToSpeech.SUPPORTED_SPEECH_TO_SPEECH_MODELS),
            DEFAULT_NOVA_SONIC_MODEL,
        )

    def test_voyage(self) -> None:
        pytest.importorskip("voyageai")
        from ai_api_unified.embeddings.ai_voyage_embeddings import AiVoyageEmbeddings

        self._assert_engine(
            "embeddings",
            "voyage",
            self._property(AiVoyageEmbeddings),
            AiVoyageEmbeddings.DEFAULT_EMBEDDING_MODEL,
        )

    def test_elevenlabs_voice(self) -> None:
        pytest.importorskip("elevenlabs")
        from ai_api_unified.voice.ai_voice_elevenlabs import AIVoiceElevenLabs

        self._assert_voice("elevenlabs", AIVoiceElevenLabs)

    def test_azure_voice(self) -> None:
        pytest.importorskip("azure.cognitiveservices.speech")
        from ai_api_unified.voice.ai_voice_azure import AIVoiceAzure

        self._assert_voice("azure", AIVoiceAzure)

    def _assert_voice(self, str_engine: str, cls: Any) -> None:
        self._assert_engine(
            "text_to_speech",
            str_engine,
            [dict_model["name"] for dict_model in cls._MODEL_DEFINITIONS],
            next(
                dict_model["name"]
                for dict_model in cls._MODEL_DEFINITIONS
                if dict_model["is_default"]
            ),
        )

    def test_speech_features(self) -> None:
        # Chunks, several speakers, and how many.
        dict_expected: dict[str, tuple[bool, bool, int]] = {
            "gemini-3.8-flash-tts": (True, True, 2),
            "gemini-3.8-flash-lite-tts": (True, True, 2),
        }
        # Loop over every use: speech models all answer, and nothing else does.
        for model in CATALOG.models:
            for use in model.uses:
                if use.capability is not AIModelCapability.TEXT_TO_SPEECH:
                    assert use.speech is None, model.model
                    continue
                assert use.speech is not None, model.model
                assert (
                    use.speech.supports_audio_chunks,
                    use.speech.supports_multi_speaker,
                    use.speech.max_speakers,
                ) == dict_expected.get(model.model, (False, False, 1)), model.model

    def test_an_alias_loads_the_same_class_as_the_engine_it_names(self) -> None:
        for engine in CATALOG.engines:
            if engine.alias_of is None:
                continue
            str_capability: str = engine.capability.value
            named = DICT_ENGINES[(str_capability, engine.alias_of)]
            assert named.alias_of is None
            assert (named.models, named.default_model) == (
                engine.models,
                engine.default_model,
            )
            assert (
                DICT_TUPLE_AI_PROVIDER_REGISTRY[
                    (str_capability, engine.engine)  # type: ignore[index]
                ].str_class_name
                == DICT_TUPLE_AI_PROVIDER_REGISTRY[
                    (str_capability, engine.alias_of)  # type: ignore[index]
                ].str_class_name
            )

    def test_only_the_open_ended_engines_have_unknown_models(self) -> None:
        assert {
            (engine.capability.value, engine.engine)
            for engine in CATALOG.engines
            if not engine.has_known_models
        } == {
            ("completions", "openai-compatible"),
            ("completions", "azure-openai"),
            ("classification", "openai-compatible"),
        }
        for engine in CATALOG.engines:
            assert engine.has_known_models == bool(engine.models), engine.engine


class TestLifecycleAndPricing:
    def test_lifecycle_matches_the_registry(self) -> None:
        for tuple_key, info in DICT_MODEL_INFO.items():
            model: AICatalogModel | None = DICT_MODELS.get(tuple_key)
            if model is None:
                continue
            assert (
                model.status,
                model.sunset_date,
                model.recommended_replacement,
            ) == (info.status, info.sunset_date, info.recommended_replacement)

    def test_retired_models_are_included(self) -> None:
        set_retired: set[tuple[str, str]] = {
            tuple_key
            for tuple_key, info in DICT_MODEL_INFO.items()
            if info.status is ModelLifecycleStatus.RETIRED
        }
        assert set_retired
        assert set_retired == {
            (model.provider, model.model)
            for model in CATALOG.models
            if model.status is ModelLifecycleStatus.RETIRED
        }

    def test_each_replacement_is_active_and_does_the_same_work(self) -> None:
        for model in CATALOG.models:
            if model.recommended_replacement is None:
                continue
            replacement: AICatalogModel = DICT_MODELS[
                (model.provider, model.recommended_replacement)
            ]
            assert replacement.status is ModelLifecycleStatus.ACTIVE, model.model
            assert set(model.capabilities) <= set(replacement.capabilities), model.model

    def test_a_decisions_price_entry_shares_its_models_lifecycle(self) -> None:
        # The catalog has one status per model. If Decisions ever retires a
        # model that chat still serves, the status has to move to the use.
        for (str_provider, str_model), info in DICT_MODEL_INFO.items():
            if str_model.startswith(DECISIONS_PRICING_MODEL_PREFIX):
                model = DICT_MODELS[
                    (
                        str_provider,
                        str_model.removeprefix(DECISIONS_PRICING_MODEL_PREFIX),
                    )
                ]
                assert (model.status, model.sunset_date) == (
                    info.status,
                    info.sunset_date,
                )

    def test_a_model_exposes_each_capability_at_its_own_price(self) -> None:
        model: AICatalogModel = DICT_MODELS[("openai", "gpt-6-luna")]
        assert model.capabilities == (
            AIModelCapability.COMPLETIONS,
            AIModelCapability.CLASSIFICATION,
        )
        chat: AICatalogModelUse = _use("openai", "gpt-6-luna", "openai-responses")
        decisions: AICatalogModelUse = _use("openai", "gpt-6-luna", "openai-decisions")
        assert chat.output_usd_per_1m_tokens == Decimal("0.50")
        assert decisions.output_usd_per_1m_tokens == Decimal("0")

        mini: AICatalogModel = DICT_MODELS[("openai", "gpt-realtime-2.1-mini")]
        assert set(mini.capabilities) == {
            AIModelCapability.TEXT_TO_SPEECH,
            AIModelCapability.SPEECH_TO_SPEECH,
        }

    @pytest.mark.parametrize(
        ("model", "text_rate", "audio_rate"),
        [
            ("gpt-realtime-2.1-mini", "0.60", "10.00"),
            ("gpt-realtime-2.1", "4.00", "32.00"),
        ],
    )
    def test_speech_synthesis_input_is_priced_as_text(
        self, model: str, text_rate: str, audio_rate: str
    ) -> None:
        dict_uses: dict[AIModelCapability, AICatalogModelUse] = {
            use.capability: use for use in DICT_MODELS[("openai", model)].uses
        }
        synthesis = dict_uses[AIModelCapability.TEXT_TO_SPEECH]
        conversation = dict_uses[AIModelCapability.SPEECH_TO_SPEECH]
        assert synthesis.input_usd_per_1m_tokens == Decimal(text_rate)
        assert conversation.input_usd_per_1m_tokens == Decimal(audio_rate)
        # Both speak, so both bill audio output.
        assert (
            synthesis.output_usd_per_1m_tokens == conversation.output_usd_per_1m_tokens
        )

    def test_token_prices_are_null_when_there_is_none(self) -> None:
        def _prices(str_provider: str, str_model: str) -> tuple[Any, Any]:
            use = DICT_MODELS[(str_provider, str_model)].uses[0]
            return use.input_usd_per_1m_tokens, use.output_usd_per_1m_tokens

        # Priced both ways, input only, per image, and not at all.
        assert _prices("anthropic", "claude-opus-5-6") == (Decimal("4"), Decimal("20"))
        assert _prices("openai", "text-embedding-3-small") == (Decimal("0.02"), None)
        assert _prices("google", "imagen-4.0-generate-001") == (None, None)
        assert _prices("elevenlabs", "eleven_v3") == (None, None)

    def test_the_json_keeps_prices_exact_and_reads_back(self) -> None:
        str_json: str = CATALOG.model_dump_json()
        dict_document: dict[str, Any] = json.loads(str_json)
        assert dict_document["library_version"] == __version__
        dict_model: dict[str, Any] = next(
            item for item in dict_document["models"] if item["model"] == "gpt-6-luna"
        )
        assert dict_model["capabilities"] == ["completions", "classification"]
        assert dict_model["uses"][0]["input_usd_per_1m_tokens"] == "0.10"
        assert AIModelCatalog.model_validate_json(str_json) == CATALOG


class TestDescriptions:
    def test_every_model_is_quoted_or_named_as_having_nothing_published(
        self,
    ) -> None:
        set_library: set[tuple[str, str]] = {
            key
            for key, model in DICT_MODELS.items()
            if model.description_source is AIDescriptionSource.LIBRARY
        }
        # A new model must get a quote, or be named as having none.
        assert set_library == set(FROZENSET_MODELS_WITHOUT_PUBLISHED_DESCRIPTION)

    def test_every_recorded_quote_belongs_to_a_catalog_model(self) -> None:
        set_used: set[tuple[str, PublishedDescription]] = {
            (model.provider, PublishedDescription(model.description, url))
            for model in CATALOG.models
            if (url := model.description_url) is not None
        }
        set_recorded: set[tuple[str, PublishedDescription]] = {
            (str_provider, published)
            for (str_provider, _), published in DICT_PUBLISHED_DESCRIPTIONS.items()
        }
        # A quote left behind by a removed model fails here.
        assert set_recorded == set_used

    def test_a_quoted_description_names_its_page_and_the_rest_name_none(
        self,
    ) -> None:
        for model in CATALOG.models:
            assert model.description, model.model
            if model.description_source is AIDescriptionSource.PUBLISHED:
                assert model.description_url is not None, model.model
                assert model.description_url.startswith("https://"), model.model
            else:
                assert model.description_url is None, model.model
                assert model.description == model.uses[0].purpose, model.model

    def test_a_quote_is_one_plain_line(self) -> None:
        for published in DICT_PUBLISHED_DESCRIPTIONS.values():
            assert published.text == " ".join(published.text.split()), published.text
            assert not set("*`[]<>") & set(published.text), published.text
            assert 10 <= len(published.text) <= 400, published.text

    def test_descriptions_say_what_the_provider_says(self) -> None:
        def _description(str_provider: str, str_model: str) -> str:
            return DICT_MODELS[(str_provider, str_model)].description

        assert _description("openai", "tts-1-hd") == (
            "Text-to-speech model optimized for quality"
        )
        assert _description("openai", "tts-1") == (
            "Text-to-speech model optimized for speed"
        )
        assert "studio-grade voice fidelity" in _description(
            "google", "gemini-3.8-flash-tts"
        )
        assert _description("elevenlabs", "eleven_flash_v2_5") == (
            "Our fast, affordable speech synthesis model"
        )
        assert _description("azure", "openai_hd") == "Optimized for quality."
        assert _description("voyage", "voyage-code-4") == (
            "Optimized for code retrieval and coding agent use cases."
        )

    def test_a_bedrock_region_prefix_does_not_change_the_description(self) -> None:
        us: AICatalogModel = DICT_MODELS[("bedrock", "us.zai.glm-5.4")]
        everywhere: AICatalogModel = DICT_MODELS[("bedrock", "global.zai.glm-5.4")]
        assert us.description == everywhere.description
        assert us.description_source is AIDescriptionSource.PUBLISHED
        assert us.description_url == everywhere.description_url

    def test_a_model_with_nothing_published_gets_its_capability_sentence(
        self,
    ) -> None:
        model: AICatalogModel = DICT_MODELS[("openai", "dall-e-3")]
        assert model.description_source is AIDescriptionSource.LIBRARY
        assert model.description == "Generates images from a text prompt."

    def test_every_use_says_what_its_capability_is_for(self) -> None:
        dict_purposes: dict[AIModelCapability, set[str]] = {}
        for model in CATALOG.models:
            for use in model.uses:
                dict_purposes.setdefault(use.capability, set()).add(use.purpose)
        assert set(dict_purposes) == set(AIModelCapability)
        # One sentence per capability, and no two capabilities share one.
        assert all(len(set_texts) == 1 for set_texts in dict_purposes.values())
        assert len(set().union(*dict_purposes.values())) == len(AIModelCapability)

    def test_each_default_model_still_served_has_a_quoted_description(self) -> None:
        for engine in CATALOG.engines:
            if engine.default_model is None:
                continue
            model: AICatalogModel = DICT_MODELS[(engine.provider, engine.default_model)]
            if model.status is not ModelLifecycleStatus.RETIRED:
                assert (
                    model.description_source is AIDescriptionSource.PUBLISHED
                ), engine.default_model

    def test_the_json_carries_the_descriptions(self) -> None:
        dict_document: dict[str, Any] = json.loads(CATALOG.model_dump_json())
        assert dict_document["descriptions_checked_on"] == (
            DATE_DESCRIPTIONS_CHECKED.isoformat()
        )
        dict_model: dict[str, Any] = next(
            item for item in dict_document["models"] if item["model"] == "tts-1-hd"
        )
        assert dict_model["description_source"] == "published"
        assert dict_model["description_url"] == (
            "https://developers.openai.com/api/docs/models/tts-1-hd"
        )
        assert dict_model["uses"][0]["purpose"] == (
            "Reads text aloud in a synthetic voice, for narration and spoken replies."
        )


# Run in a new interpreter with every provider SDK missing, no environment,
# and no sockets. Prints the catalog.
STR_OFFLINE_SCRIPT: str = """
import importlib.abc, socket, sys

BLOCKED = (
    "openai", "anthropic", "boto3", "botocore", "google", "voyageai", "azure",
    "elevenlabs", "aws_sdk_bedrock_runtime", "smithy_core", "websockets",
)

class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None

def refuse(*args, **kwargs):
    raise AssertionError("the catalog opened a socket")

sys.meta_path.insert(0, Blocker())
socket.socket.connect = refuse
socket.getaddrinfo = refuse

from ai_api_unified import get_model_catalog

sys.stdout.write(get_model_catalog().model_dump_json())
"""


def test_the_catalog_needs_no_sdk_key_or_network(tmp_path: Any) -> None:
    # tmp_path has no .env or models.json to read.
    completed = subprocess.run(
        [sys.executable, "-c", STR_OFFLINE_SCRIPT],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env={"PYTHONPATH": ":".join(filter(None, sys.path))},
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    assert AIModelCatalog.model_validate_json(completed.stdout) == CATALOG
