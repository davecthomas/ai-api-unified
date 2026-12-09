# test_readme_supported_models.py
"""
Keeps the README "Supported models" table in step with the engines.

Every model an engine catalogs must appear in the table, so adding a model
to an engine without documenting it fails here. Retired models and
non-model IDs are the listed exceptions.
"""

from pathlib import Path

import pytest

README_PATH: Path = Path(__file__).resolve().parents[1] / "README.md"
TABLE_START: str = "<!-- supported-models:start -->"
TABLE_END: str = "<!-- supported-models:end -->"
# "o4-mini-high" is a reasoning setting on o4-mini, not an OpenAI model ID.
FROZENSET_EXCLUDED: frozenset[str] = frozenset({"o4-mini-high"})


def _table_text() -> str:
    str_readme: str = README_PATH.read_text()
    int_start: int = str_readme.index(TABLE_START)
    int_end: int = str_readme.index(TABLE_END)
    return str_readme[int_start:int_end]


def _catalogs() -> dict[str, list[str]]:
    pytest.importorskip("openai")
    pytest.importorskip("anthropic")
    pytest.importorskip("boto3")
    pytest.importorskip("google.genai")
    pytest.importorskip("google.cloud.texttospeech")
    pytest.importorskip("google.cloud.speech_v1p1beta1")
    pytest.importorskip("voyageai")
    from ai_api_unified.classification.ai_google_gemini_decisions_classifier import (
        FROZENSET_GEMINI_DECISIONS_MODELS,
    )
    from ai_api_unified.classification.ai_openai_decisions_classifier import (
        FROZENSET_DECISIONS_MODELS,
    )
    from ai_api_unified.classification.ai_typesafe_jev_classifier import (
        TUPLE_JEV_MODELS,
    )
    from ai_api_unified.completions.ai_anthropic_completions import (
        AiAnthropicCompletions,
    )
    from ai_api_unified.completions.ai_bedrock_completions import (
        AiBedrockCompletions,
    )
    from ai_api_unified.completions.ai_google_gemini_completions import (
        GEMINI_MODEL_SPECS,
    )
    from ai_api_unified.completions.ai_openai_completions import AiOpenAICompletions
    from ai_api_unified.embeddings.ai_google_gemini_embeddings import (
        GoogleGeminiEmbeddings,
    )
    from ai_api_unified.embeddings.ai_openai_embeddings import AiOpenAIEmbeddings
    from ai_api_unified.embeddings.ai_titan_embeddings import AiTitanEmbeddings
    from ai_api_unified.embeddings.ai_voyage_embeddings import (
        AIEmbeddingsCapabilitiesVoyage,
    )
    from ai_api_unified.images.ai_google_gemini_images import AIGoogleGeminiImages
    from ai_api_unified.images.ai_openai_images import AIOpenAIImages
    from ai_api_unified.speech_to_speech.ai_openai_speech_to_speech import (
        AIOpenAIRealtimeSpeechToSpeech,
    )
    from ai_api_unified.videos.ai_google_gemini_videos import AIGoogleGeminiVideos
    from ai_api_unified.voice.ai_voice_google import AIVoiceGoogle

    def _property(cls: type, str_name: str) -> list[str]:
        # The catalogs are plain lists; read them without running __init__.
        return list(getattr(cls, str_name).fget(cls.__new__(cls)))

    dict_speech: dict[str, list[str]] = {}
    try:
        from ai_api_unified.speech_to_speech.ai_bedrock_speech_to_speech import (
            AINovaSonicSpeechToSpeech,
        )

        dict_speech["nova-sonic speech to speech"] = list(
            AINovaSonicSpeechToSpeech.SUPPORTED_SPEECH_TO_SPEECH_MODELS
        )
    except ImportError:
        # The async Bedrock SDK needs Python 3.12; older runs skip Nova.
        pass

    # Normal return with every engine catalog keyed by a readable label.
    return {
        **dict_speech,
        "openai completions": _property(AiOpenAICompletions, "list_model_names"),
        "claude completions": _property(AiAnthropicCompletions, "list_model_names"),
        "gemini completions": list(GEMINI_MODEL_SPECS),
        "bedrock completions": _property(AiBedrockCompletions, "list_model_names"),
        "openai embeddings": _property(AiOpenAIEmbeddings, "list_model_names"),
        "gemini embeddings": _property(GoogleGeminiEmbeddings, "list_model_names"),
        "titan embeddings": _property(AiTitanEmbeddings, "list_model_names"),
        "voyage embeddings": list(AIEmbeddingsCapabilitiesVoyage.DICT_MODEL_DIMENSIONS),
        "openai decisions classification": sorted(FROZENSET_DECISIONS_MODELS),
        "gemini decisions classification": sorted(FROZENSET_GEMINI_DECISIONS_MODELS),
        "jev classification": list(TUPLE_JEV_MODELS),
        "openai images": list(AIOpenAIImages.SUPPORTED_IMAGE_MODELS),
        "gemini images": list(AIGoogleGeminiImages.SUPPORTED_IMAGE_MODELS),
        "gemini video": list(AIGoogleGeminiVideos.SUPPORTED_VIDEO_MODELS),
        "openai speech to speech": list(
            AIOpenAIRealtimeSpeechToSpeech.SUPPORTED_SPEECH_TO_SPEECH_MODELS
        ),
        "google text to speech": [
            dict_model["name"] for dict_model in AIVoiceGoogle._MODEL_DEFINITIONS
        ],
    }


def test_every_cataloged_model_is_in_the_readme_table() -> None:
    str_table: str = _table_text()
    list_missing: list[str] = [
        f"{str_label}: {str_model}"
        for str_label, list_models in _catalogs().items()
        for str_model in list_models
        if str_model not in FROZENSET_EXCLUDED and f"`{str_model}`" not in str_table
    ]
    assert not list_missing, (
        "Models cataloged in code but missing from the README 'Supported "
        f"models' table: {list_missing}"
    )


def test_the_table_marks_each_deprecated_model_and_its_date() -> None:
    # The table marks a deprecated model "⚠ until <sunset>" (or "⚠" with no
    # date) from the lifecycle registry, and never marks an active one.
    from ai_api_unified.pricing.model_pricing import ModelLifecycleStatus
    from ai_api_unified.pricing.pricing_registry import DICT_MODEL_INFO

    str_table: str = _table_text()
    list_wrong: list[str] = []
    # Loop over the registry entries the table names.
    for (str_provider, str_model), info in DICT_MODEL_INFO.items():
        str_token: str = f"`{str_model}`"
        if str_token not in str_table:
            continue
        if info.status is ModelLifecycleStatus.DEPRECATED:
            str_expected: str = (
                f"{str_token} ⚠ until {info.sunset_date.isoformat()}"
                if info.sunset_date is not None
                else f"{str_token} ⚠"
            )
            if str_expected not in str_table:
                list_wrong.append(f"{str_provider}:{str_model} needs {str_expected!r}")
        elif (
            info.status is ModelLifecycleStatus.ACTIVE and f"{str_token} ⚠" in str_table
        ):
            list_wrong.append(f"{str_provider}:{str_model} is active but marked ⚠")
    assert not list_wrong, (
        "README 'Supported models' lifecycle marks disagree with the registry: "
        f"{list_wrong}"
    )
