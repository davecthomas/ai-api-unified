# test_named_embedding_setups.py
"""
Named embeddings setups: `embeddings.setups` in models.json, picked per call
with get_ai_embedding_client(setup=...). The default `embeddings` block is
unchanged, and a named setup gets the same policy and model checks.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any
from unittest.mock import Mock, patch

import pytest

from ai_api_unified import AIFactory
from ai_api_unified.ai_base import AIBase
from ai_api_unified.ai_models_config import AIModelsConfig, parse_models_document
from ai_api_unified.ai_provider_exceptions import AiModelUnreachableError
from ai_api_unified.util.ai_model_checker import AiModelChecker
from ai_api_unified.util.ai_model_checker import AiModelCheckStatus as S


class _FakeClient:
    """Stands in for a provider class; records its constructor arguments."""

    set_config_identity = AIBase.set_config_identity
    config_id = AIBase.config_id
    config_version = AIBase.config_version
    _dict_config_tags: Any = {}

    def __init__(
        self, model: Any = None, dimensions: int = 0, task_type: str = "", **_: Any
    ) -> None:
        self.model = model
        self.dimensions = dimensions
        self.task_type = task_type


@pytest.fixture(autouse=True)
def _fake_probes() -> Iterator[list[str]]:
    """The gemini probe answers from the model id: 'gone' missing, 'badkey' unreachable."""
    dict_saved = dict(AiModelChecker._DICT_PROBE_BY_ENGINE)
    AiModelChecker.reset_cache()
    list_calls: list[str] = []

    def _probe(model: str, base_url: str | None) -> Any:
        list_calls.append(model)
        if "gone" in model:
            return S.MISSING, "fake 404"
        if "badkey" in model:
            return S.UNREACHABLE, "fake 401"
        return S.AVAILABLE, "ok"

    AiModelChecker.register_probe("google-gemini", _probe)
    yield list_calls
    AiModelChecker._DICT_PROBE_BY_ENGINE.clear()
    AiModelChecker._DICT_PROBE_BY_ENGINE.update(dict_saved)
    AiModelChecker.reset_cache()


def _document(**dict_extra: Any) -> dict[str, Any]:
    return {
        "embeddings": {
            "engine": "google-gemini",
            "model": "gemini-embedding-001",
            "dimensions": 1536,
            "setups": {
                "rag_small": {
                    "engine": "google-gemini",
                    "model": "gemini-embedding-001",
                    "dimensions": 768,
                    "task_type": "RETRIEVAL_QUERY",
                },
                "rag_large": {
                    "engine": "google-gemini",
                    "model": "gemini-embedding-001",
                    "dimensions": 1536,
                },
            },
        },
        **dict_extra,
    }


def _build(**kwargs: Any) -> Any:
    with (
        patch("ai_api_unified.ai_factory.get_ai_provider_spec", return_value=Mock()),
        patch(
            "ai_api_unified.ai_factory.load_ai_provider_class", return_value=_FakeClient
        ),
    ):
        return AIFactory.get_ai_embedding_client(**kwargs)


def test_two_setups_side_by_side_in_one_process() -> None:
    dict_doc: dict[str, Any] = _document()
    small: Any = _build(config=dict_doc, setup="rag_small")
    large: Any = _build(config=dict_doc, setup="rag_large")

    assert (small.dimensions, small.task_type) == (768, "RETRIEVAL_QUERY")
    assert (large.dimensions, large.task_type) == (1536, "")
    assert small.model == large.model == "gemini-embedding-001"
    assert small.config_id != large.config_id


def test_default_block_is_used_when_no_setup_is_named() -> None:
    client: Any = _build(config=_document())

    assert client.dimensions == 1536
    assert client.model == "gemini-embedding-001"


def test_models_json_without_setups_behaves_as_before() -> None:
    client: Any = _build(
        config={"embeddings": {"engine": "google-gemini", "dimensions": 768}}
    )

    assert client.dimensions == 768


def test_named_setup_ignores_the_embedding_environment_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EMBEDDING_DIMENSIONS", "256")
    monkeypatch.setenv("EMBEDDING_TASK_TYPE", "SEMANTIC_SIMILARITY")

    client: Any = _build(config=_document(), setup="rag_large")

    assert (client.dimensions, client.task_type) == (1536, "")


def test_unknown_setup_lists_the_defined_names() -> None:
    with pytest.raises(ValueError, match=r"'nope'.*rag_large.*rag_small"):
        _build(config=_document(), setup="nope")


def test_setup_without_any_setups_defined_says_none() -> None:
    with pytest.raises(ValueError, match="defined: none"):
        _build(config={"embeddings": {"engine": "google-gemini"}}, setup="x")


def test_deny_list_applies_to_a_named_setup() -> None:
    dict_doc: dict[str, Any] = _document(deny=["google-gemini:gemini-embedding-001"])

    with pytest.raises(Exception, match="gemini-embedding-001"):
        _build(config=dict_doc, setup="rag_small")


def test_allow_list_applies_to_a_named_setup() -> None:
    dict_doc: dict[str, Any] = _document(allow=["google-gemini:gemini-embedding-2"])

    with pytest.raises(Exception, match="gemini-embedding-001"):
        _build(config=dict_doc, setup="rag_large")


@pytest.mark.parametrize("str_mode", ["prune", "strict"])
def test_model_check_names_the_setup_in_a_missing_error(str_mode: str) -> None:
    dict_doc: dict[str, Any] = _document(model_check={"mode": str_mode})
    dict_doc["embeddings"]["setups"]["rag_small"]["model"] = "embed-gone"

    with pytest.raises(ValueError, match=r"embeddings\.setups\.rag_small\.model"):
        _build(config=dict_doc, setup="rag_small")


def test_model_check_unreachable_raises_for_a_named_setup() -> None:
    dict_doc: dict[str, Any] = _document()
    dict_doc["embeddings"]["setups"]["rag_small"]["model"] = "embed-badkey"

    with pytest.raises(AiModelUnreachableError):
        _build(config=dict_doc, setup="rag_small")


def test_model_check_off_skips_the_named_setup_check() -> None:
    dict_doc: dict[str, Any] = _document(model_check={"mode": "off"})
    dict_doc["embeddings"]["setups"]["rag_small"]["model"] = "embed-gone"

    assert _build(config=dict_doc, setup="rag_small").model == "embed-gone"


def test_each_setup_is_checked_on_its_own(_fake_probes: list[str]) -> None:
    dict_doc: dict[str, Any] = _document()
    dict_doc["embeddings"]["setups"]["rag_large"]["model"] = "embed-gone"

    # The healthy setup builds; the broken one raises; no fallback between them.
    assert _build(config=dict_doc, setup="rag_small").dimensions == 768
    with pytest.raises(ValueError, match="rag_large"):
        _build(config=dict_doc, setup="rag_large")


def test_engine_argument_wins_and_drops_the_setups_model() -> None:
    client: Any = _build(
        config=_document(), setup="rag_small", embedding_engine="openai"
    )

    # The setup's model belongs to google-gemini, so openai uses its default.
    assert client.model == ""


def test_model_name_argument_wins_over_the_setup() -> None:
    client: Any = _build(
        config=_document(), setup="rag_small", model_name="gemini-embedding-2"
    )

    assert client.model == "gemini-embedding-2"
    assert client.dimensions == 768


def test_setup_needs_an_engine_and_a_name() -> None:
    with pytest.raises(ValueError):
        parse_models_document({"embeddings": {"setups": {"a": {"model": "m"}}}})
    with pytest.raises(ValueError):
        parse_models_document({"embeddings": {"setups": {" ": {"engine": "openai"}}}})
    with pytest.raises(ValueError):
        parse_models_document(
            {"embeddings": {"setups": {"a": {"engine": "openai", "bogus": 1}}}}
        )


def test_shipped_schema_describes_setups() -> None:
    from ai_api_unified.config_schema import models_config_schema

    dict_defs: dict[str, Any] = models_config_schema()["$defs"]

    assert "setups" in dict_defs["AIEmbeddingsSelection"]["properties"]
    assert dict_defs["AIEmbeddingsSetup"]["required"] == ["engine"]


def test_models_file_with_setups_passes_the_validator(tmp_path: Any) -> None:
    import json

    from ai_api_unified.config_schema import validate_config_file

    path_file: Any = tmp_path / "models.json"
    path_file.write_text(json.dumps(_document()), encoding="utf-8")

    assert validate_config_file(str(path_file)) == []


def test_environments_merge_over_setups() -> None:
    import json

    from ai_api_unified.ai_models_config import load_models_config

    dict_doc: dict[str, Any] = {
        "embeddings": {
            "engine": "openai",
            "setups": {"a": {"engine": "openai", "dimensions": 1}},
        },
        "environments": {
            "prod": {
                "embeddings": {
                    "setups": {
                        "a": {"engine": "openai", "dimensions": 2},
                        "b": {"engine": "titan"},
                    }
                }
            }
        },
    }

    config: AIModelsConfig = load_models_config(json.dumps(dict_doc), "prod")

    assert config.embeddings.engine == "openai"
    assert config.embeddings.setups is not None
    assert config.embeddings.setups["a"].dimensions == 2
    assert "b" in config.embeddings.setups
