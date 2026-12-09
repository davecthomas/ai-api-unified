# tests/test_gemini_init_outage.py
"""
The Gemini engine checks its model with models.get while it is built. A
provider outage there (5xx, 429, timeout, refused connection) must not stop
the build, so a fallback chain can start and serve; a configuration error
(bad key, denial, unknown model) still raises.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import Mock, patch

import pytest

genai = pytest.importorskip("google.genai")
gerr = pytest.importorskip("google.genai.errors")
httpx = pytest.importorskip("httpx")

from ai_api_unified import ai_google_base  # noqa: E402
from ai_api_unified.ai_google_base import (  # noqa: E402
    AIGoogleBase,
    gemini_init_failure_is_transient,
)

DICT_SETTINGS: dict[str, str] = {
    "GOOGLE_AUTH_METHOD": "api_key",
    "GOOGLE_GEMINI_API_KEY": "test-api-key",
}


def _api_error(cls: Any, int_code: int, str_message: str) -> Exception:
    return cls(int_code, {"error": {"message": str_message, "status": "X"}})


def _get_client(error: Exception) -> Any:
    client = Mock()
    client.models.get.side_effect = error
    with (
        patch.object(ai_google_base.genai, "Client", return_value=client),
        patch.object(ai_google_base, "EnvSettings") as mock_env,
    ):
        mock_env.return_value.get_setting.side_effect = (
            lambda key, default=None: DICT_SETTINGS.get(key, default)
        )
        # Normal return with what get_client returned.
        return client, AIGoogleBase().get_client(model="gemini-2.5-flash")


@pytest.mark.parametrize(
    "error",
    [
        _api_error(gerr.ServerError, 503, "backend error"),
        _api_error(gerr.ClientError, 429, "slow down"),
        httpx.ReadTimeout("timed out"),
        httpx.ConnectError("refused"),
    ],
    ids=["503", "429", "timeout", "connect"],
)
def test_outage_at_init_returns_the_client(error: Exception) -> None:
    assert gemini_init_failure_is_transient(error)
    client, returned = _get_client(error)
    assert returned is client


@pytest.mark.parametrize(
    "error",
    [
        _api_error(gerr.ClientError, 400, "API key not valid"),
        _api_error(gerr.ClientError, 403, "permission denied"),
        _api_error(gerr.ClientError, 404, "model not found"),
        _api_error(gerr.ClientError, 429, "quota exceeded per day"),
    ],
    ids=["bad-key", "denied", "unknown-model", "daily-quota"],
)
def test_configuration_errors_still_stop_the_build(error: Exception) -> None:
    assert not gemini_init_failure_is_transient(error)
    with pytest.raises(RuntimeError):
        _get_client(error)


@pytest.mark.parametrize(
    "error",
    [
        _api_error(gerr.ClientError, 400, "API key not valid"),
        _api_error(gerr.ClientError, 401, "unauthenticated"),
        _api_error(gerr.ClientError, 403, "permission denied"),
    ],
    ids=["bad-key", "401", "denied"],
)
def test_refused_credentials_are_a_typed_configuration_error(
    error: Exception,
) -> None:
    # Typed, so the factory and callers report a provider that is not
    # configured rather than an internal failure. Still a RuntimeError.
    from ai_api_unified import AiProviderConfigurationValueError

    with pytest.raises(AiProviderConfigurationValueError) as exc_info:
        _get_client(error)
    assert "refused the Gemini credentials" in str(exc_info.value)
    assert exc_info.value.__cause__ is error
    assert isinstance(exc_info.value, RuntimeError)


def test_an_unknown_model_is_a_request_error_with_its_status() -> None:
    # The same type a 404 raises once the client is built. Only the caller
    # knows whether it named the model or a deployment default did, so the
    # status travels with the error; it is not configuration.
    from ai_api_unified import AiProviderRequestError
    from ai_api_unified.ai_provider_exceptions import (
        AiFallbackReason,
        AiProviderConfigurationError,
    )

    error = _api_error(gerr.ClientError, 404, "model not found")
    with pytest.raises(AiProviderRequestError, match="no model") as info:
        _get_client(error)
    assert info.value.status_code == 404
    assert info.value.fallback_reason is AiFallbackReason.MODEL_UNAVAILABLE
    assert not isinstance(info.value, (AiProviderConfigurationError, ValueError))
    assert info.value.__cause__ is error


def test_an_unknown_model_through_the_factory_keeps_its_status() -> None:
    from ai_api_unified import AIFactory, AiProviderRequestError

    pytest.importorskip("google.genai.decisions")
    client = Mock()
    client.models.get.side_effect = _api_error(gerr.ClientError, 404, "model not found")
    with (
        patch.object(ai_google_base.genai, "Client", return_value=client),
        patch(
            "ai_api_unified.util.env_settings.EnvSettings.get_setting",
            side_effect=lambda key, default=None: DICT_SETTINGS.get(key, default),
        ),
        patch.object(ai_google_base, "EnvSettings") as mock_env,
        pytest.raises(AiProviderRequestError) as exc_info,
    ):
        mock_env.return_value.get_setting.side_effect = (
            lambda key, default=None: DICT_SETTINGS.get(key, default)
        )
        AIFactory.get_ai_classifier_client(
            classifier_engine="google-gemini-decisions",
            model_name="gemini-decision-1",
        )
    assert exc_info.value.status_code == 404
    assert exc_info.value.provider_engine == "google-gemini-decisions"


def test_any_other_init_failure_is_in_the_provider_hierarchy() -> None:
    # The router skips a classifier that raises ValueError or AiProviderError;
    # a bare RuntimeError would crash its construction instead.
    from ai_api_unified.ai_provider_exceptions import (
        AiProviderConfigurationError,
        AiProviderRuntimeError,
    )

    error = _api_error(gerr.ClientError, 429, "quota exceeded per day")
    with pytest.raises(AiProviderRuntimeError) as info:
        _get_client(error)
    assert not isinstance(info.value, AiProviderConfigurationError)
    assert info.value.__cause__ is error


def test_a_missing_api_key_is_a_typed_configuration_error() -> None:
    from ai_api_unified import AiProviderConfigurationValueError

    with (
        patch.dict(DICT_SETTINGS, {"GOOGLE_GEMINI_API_KEY": ""}),
        pytest.raises(AiProviderConfigurationValueError, match="not configured"),
    ):
        _get_client(_api_error(gerr.ClientError, 404, "never reached"))


def test_a_refused_key_through_the_factory_names_the_engine() -> None:
    from ai_api_unified import AIFactory, AiProviderConfigurationValueError

    pytest.importorskip("google.genai.decisions")
    client = Mock()
    client.models.get.side_effect = _api_error(
        gerr.ClientError, 400, "API key not valid"
    )
    with (
        patch.object(ai_google_base.genai, "Client", return_value=client),
        patch(
            "ai_api_unified.util.env_settings.EnvSettings.get_setting",
            side_effect=lambda key, default=None: DICT_SETTINGS.get(key, default),
        ),
        patch.object(ai_google_base, "EnvSettings") as mock_env,
        pytest.raises(AiProviderConfigurationValueError) as exc_info,
    ):
        mock_env.return_value.get_setting.side_effect = (
            lambda key, default=None: DICT_SETTINGS.get(key, default)
        )
        AIFactory.get_ai_classifier_client(
            classifier_engine="google-gemini-decisions",
            model_name="gemini-decision-1",
        )
    assert "google-gemini-decisions" in str(exc_info.value)


def test_the_router_skips_a_gemini_classifier_whose_key_is_refused() -> None:
    # A refused key used to raise a bare RuntimeError, which the router's
    # classifier resolution does not catch, so building the router crashed.
    pytest.importorskip("google.genai.decisions")
    from ai_api_unified import (
        AIFactory,
        AIRouterClassifierConfig,
        AIRouterConfig,
        AIRouterTier,
    )
    from ai_api_unified.util.env_settings import EnvSettings

    client = Mock()
    client.models.get.side_effect = _api_error(
        gerr.ClientError, 400, "API key not valid"
    )
    router_config = AIRouterConfig(
        tiers=[
            AIRouterTier(name="easy", models=["claude:e"]),
            AIRouterTier(name="hard", models=["claude:h"]),
        ],
        default_tier="easy",
        classifier=AIRouterClassifierConfig(
            engine="google-gemini-decisions", model="gemini-decision-1"
        ),
    )
    with (
        patch.object(ai_google_base.genai, "Client", return_value=client),
        patch(
            "ai_api_unified.util.env_settings.EnvSettings.get_setting",
            side_effect=lambda key, default=None: DICT_SETTINGS.get(key, default),
        ),
        patch.object(ai_google_base, "EnvSettings") as mock_env,
    ):
        mock_env.return_value.get_setting.side_effect = (
            lambda key, default=None: DICT_SETTINGS.get(key, default)
        )
        classifier, str_reason = AIFactory._resolve_router_classifier(
            env_settings=EnvSettings(), router_config=router_config
        )
    assert classifier is None
    assert str_reason is not None
    assert "AiProviderConfigurationValueError" in str_reason


@pytest.mark.parametrize(
    "str_module, str_class",
    [
        (
            "ai_api_unified.embeddings.ai_google_gemini_embeddings",
            "GoogleGeminiEmbeddings",
        ),
        ("ai_api_unified.images.ai_google_gemini_images", "AIGoogleGeminiImages"),
        ("ai_api_unified.videos.ai_google_gemini_videos", "AIGoogleGeminiVideos"),
    ],
    ids=["embeddings", "images", "videos"],
)
def test_an_engine_without_a_token_names_itself_on_a_404(
    str_module: str, str_class: str
) -> None:
    # Only completions and the Decisions classifier declare
    # PROVIDER_ENGINE_TOKEN; the others resolve their name.
    import importlib

    from ai_api_unified import AiProviderRequestError

    cls: Any = getattr(importlib.import_module(str_module), str_class)
    engine: Any = object.__new__(cls)
    client = Mock()
    client.models.get.side_effect = _api_error(gerr.ClientError, 404, "no model")
    with (
        patch.object(ai_google_base.genai, "Client", return_value=client),
        patch.object(ai_google_base, "EnvSettings") as mock_env,
        pytest.raises(AiProviderRequestError) as info,
    ):
        mock_env.return_value.get_setting.side_effect = (
            lambda key, default=None: DICT_SETTINGS.get(key, default)
        )
        engine.get_client(model="gemini-no-such-model")
    assert info.value.provider_engine == "google-gemini"


def test_engine_naming_never_hides_the_error() -> None:
    class _Resolves(AIGoogleBase):
        def _resolve_observability_provider_engine(self) -> str:
            return "google"

    class _Breaks(AIGoogleBase):
        def _resolve_observability_provider_engine(self) -> str:
            raise AttributeError("engine")

    assert _Resolves()._engine_token_for_errors() == "google"
    assert _Breaks()._engine_token_for_errors() is None
    assert AIGoogleBase()._engine_token_for_errors() is None
