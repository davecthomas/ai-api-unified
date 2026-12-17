"""
Tests for the optional Gemini embeddings task_type (4.20.0).

The request config carries task_type only when one is set. A client without
one sends the same request as before. models.json supplies it as
embeddings.task_type, and the response cache keys on it.
"""

from typing import Any
from unittest.mock import MagicMock, Mock, patch

import pytest

pytest.importorskip("google.genai")

from ai_api_unified.ai_factory import AIFactory  # noqa: E402
from ai_api_unified.ai_models_config import AIModelsConfig  # noqa: E402
from ai_api_unified.embeddings import (
    ai_google_gemini_embeddings as embeddings_module,
)  # noqa: E402
from ai_api_unified.embeddings.ai_google_gemini_embeddings import (  # noqa: E402
    GoogleGeminiEmbeddings,
)
from ai_api_unified.middleware.response_cache import (  # noqa: E402
    _client_identity,
    build_cache_key,
)

TASK_TYPE: str = "SEMANTIC_SIMILARITY"


def _build_client(
    *,
    dimensions: int = 0,
    task_type: str | None = None,
    env_settings: dict[str, str] | None = None,
) -> GoogleGeminiEmbeddings:
    """Build a client with mocked settings and a mocked Gemini SDK client."""
    dict_env: dict[str, str] = env_settings or {}
    with (
        patch.object(embeddings_module, "genai") as mock_genai,
        patch.object(embeddings_module, "EnvSettings") as mock_env,
    ):
        mock_env_instance = Mock()
        mock_env_instance.get_setting.side_effect = lambda key, default=None: (
            dict_env.get(key, default)
        )
        mock_env.return_value = mock_env_instance
        mock_genai.Client.return_value = MagicMock()
        return GoogleGeminiEmbeddings(
            model="gemini-embedding-001",
            dimensions=dimensions,
            api_key="test-key",
            task_type=task_type,
        )


def _stub_embed_response(count: int) -> Mock:
    """Return an embed_content response holding `count` three-value vectors."""
    mock_embedding = Mock()
    mock_embedding.values = [0.1, 0.2, 0.3]
    mock_response = Mock()
    mock_response.embeddings = [mock_embedding for _ in range(count)]
    mock_response.metadata = None
    mock_response.usage_metadata = None
    return mock_response


def _embed_call_kwargs(client: GoogleGeminiEmbeddings) -> dict[str, Any]:
    """Return the kwargs of the single embed_content call."""
    mock_embed: Mock = client.client.models.embed_content
    mock_embed.assert_called_once()
    return mock_embed.call_args.kwargs


@pytest.mark.parametrize("path", ["single", "batch"])
class TestGeminiEmbeddingsTaskType:
    def _run(self, client: GoogleGeminiEmbeddings, path: str) -> dict[str, Any]:
        client.client.models.embed_content.return_value = _stub_embed_response(
            1 if path == "single" else 2
        )
        if path == "single":
            client.generate_embeddings("hello world")
        else:
            client.generate_embeddings_batch(["hello", "world"])
        return _embed_call_kwargs(client)

    def test_task_type_is_sent_when_set(self, path: str) -> None:
        client = _build_client(task_type=TASK_TYPE)
        kwargs = self._run(client, path)
        assert kwargs["config"].task_type == TASK_TYPE
        assert kwargs["config"].output_dimensionality is None

    def test_task_type_is_sent_with_custom_dimensions(self, path: str) -> None:
        client = _build_client(dimensions=768, task_type=TASK_TYPE)
        config = self._run(client, path)["config"]
        assert config.task_type == TASK_TYPE
        assert config.output_dimensionality == 768

    def test_no_config_when_task_type_is_not_set(self, path: str) -> None:
        client = _build_client()
        assert "config" not in self._run(client, path)

    def test_dimensions_only_config_has_no_task_type(self, path: str) -> None:
        client = _build_client(dimensions=768)
        config = self._run(client, path)["config"]
        assert config.output_dimensionality == 768
        assert config.task_type is None
        assert "task_type" not in config.model_dump(exclude_none=True)


def test_task_type_is_sent_on_the_multimodal_path() -> None:
    client = _build_client(task_type=TASK_TYPE)
    client.client.models.embed_content.return_value = _stub_embed_response(1)
    client._embed_one_content_observed(
        contents=["hello"],
        dict_payload_extra={"text": "hello"},
        str_operation_context="embedding",
    )
    assert _embed_call_kwargs(client)["config"].task_type == TASK_TYPE


def test_multimodal_path_has_no_config_without_task_type() -> None:
    client = _build_client()
    client.client.models.embed_content.return_value = _stub_embed_response(1)
    client._embed_one_content_observed(
        contents=["hello"],
        dict_payload_extra={"text": "hello"},
        str_operation_context="embedding",
    )
    assert "config" not in _embed_call_kwargs(client)


def test_task_type_comes_from_env_setting() -> None:
    client = _build_client(env_settings={"EMBEDDING_TASK_TYPE": TASK_TYPE})
    assert client.task_type == TASK_TYPE


def test_constructor_task_type_overrides_env_setting() -> None:
    client = _build_client(
        task_type="RETRIEVAL_DOCUMENT",
        env_settings={"EMBEDDING_TASK_TYPE": TASK_TYPE},
    )
    assert client.task_type == "RETRIEVAL_DOCUMENT"


@pytest.mark.parametrize("blank", ["", "   "])
def test_blank_task_type_counts_as_unset(blank: str) -> None:
    client = _build_client(task_type=blank)
    assert client.task_type is None


def test_models_json_supplies_the_task_type() -> None:
    config = AIModelsConfig.model_validate(
        {"embeddings": {"engine": "google-gemini", "task_type": TASK_TYPE}}
    )
    assert config.setting("EMBEDDING_TASK_TYPE") == TASK_TYPE


def test_models_json_without_a_task_type_supplies_none() -> None:
    config = AIModelsConfig.model_validate({"embeddings": {"engine": "google-gemini"}})
    assert config.setting("EMBEDDING_TASK_TYPE") is None


def _embeddings_key(client: GoogleGeminiEmbeddings) -> str:
    """The response cache key for one embeddings call on this client."""
    return build_cache_key(
        client, "embeddings", "generate_embeddings", {"text": "hello world"}
    )


def test_cache_keys_differ_by_task_type() -> None:
    key_none = _embeddings_key(_build_client())
    key_similarity = _embeddings_key(_build_client(task_type=TASK_TYPE))
    key_document = _embeddings_key(_build_client(task_type="RETRIEVAL_DOCUMENT"))
    assert len({key_none, key_similarity, key_document}) == 3


def test_cache_key_without_a_task_type_is_unchanged() -> None:
    # No task_type field in the identity, so existing cache keys still match.
    assert "task_type" not in _client_identity(_build_client())
    assert _client_identity(_build_client(task_type=TASK_TYPE))["task_type"] == (
        TASK_TYPE
    )


FACTORY_EMBEDDINGS: dict[str, Any] = {
    "engine": "google-gemini",
    "model": "gemini-embedding-001",
}


@pytest.fixture
def _offline_gemini(monkeypatch: pytest.MonkeyPatch) -> Any:
    """A fake key and a mocked Gemini SDK, so the factory builds offline."""
    monkeypatch.setenv("GOOGLE_GEMINI_API_KEY", "test-key")
    monkeypatch.delenv("EMBEDDING_TASK_TYPE", raising=False)
    with patch.object(embeddings_module, "genai") as mock_genai:
        mock_genai.Client.return_value = MagicMock()
        yield mock_genai


@pytest.mark.usefixtures("_offline_gemini")
def test_factory_forwards_a_per_call_task_type() -> None:
    client = AIFactory.get_ai_embedding_client(
        config={
            "embeddings": {**FACTORY_EMBEDDINGS, "task_type": TASK_TYPE},
            "model_check": {"mode": "off"},
        }
    )
    assert client.task_type == TASK_TYPE


@pytest.mark.usefixtures("_offline_gemini")
def test_per_call_config_without_a_task_type_ignores_the_process_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "AI_MODELS_CONFIG",
        '{"embeddings": {"engine": "google-gemini", '
        '"task_type": "RETRIEVAL_DOCUMENT"}}',
    )
    client = AIFactory.get_ai_embedding_client(
        config={"embeddings": FACTORY_EMBEDDINGS, "model_check": {"mode": "off"}}
    )
    assert client.task_type is None
