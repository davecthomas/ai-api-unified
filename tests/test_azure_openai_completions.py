# ruff: noqa: E402
# test_azure_openai_completions.py
"""
Tests for the `azure-openai` engine against a mocked OpenAI SDK client:
the v1 base URL, key and Entra ID auth, deployment pricing through the
pricing aliases, the request shape, per-call keys, and factory resolution.
"""

import asyncio
import logging
from typing import Any
from unittest.mock import Mock, patch

import pytest

pytest.importorskip("openai")

from ai_api_unified.ai_factory import AIFactory
from ai_api_unified.ai_provider_exceptions import (
    AiProviderConfigurationError,
    AiProviderDependencyUnavailableError,
)
from ai_api_unified.completions import ai_azure_openai_completions as azure
from ai_api_unified.completions.ai_azure_openai_completions import (
    AiAzureOpenAICompletions,
    parse_deployments,
)
from ai_api_unified.middleware.observability_runtime import AiApiCallContextModel
from ai_api_unified.middleware.request_cost import resolve_call_pricing
from ai_api_unified.pricing.pricing_registry import get_model_pricing

ENDPOINT: str = "https://res.openai.azure.com"
DEPLOYMENT: str = "prod-gpt"


def _settings(**overrides: str) -> dict[str, str]:
    dict_settings: dict[str, str] = {
        "AZURE_OPENAI_ENDPOINT": ENDPOINT,
        "AZURE_OPENAI_API_KEY": "az-key",
        "COMPLETIONS_MODEL_NAME": DEPLOYMENT,
        "AZURE_OPENAI_DEPLOYMENTS": f"{DEPLOYMENT}=gpt-5.4",
    }
    dict_settings.update(overrides)
    return dict_settings


def _patch_settings(dict_settings: dict[str, str]) -> Any:
    def _get_setting(str_key: str, default: Any = None) -> Any:
        return dict_settings.get(str_key, default)

    return patch(
        "ai_api_unified.util.env_settings.EnvSettings.get_setting",
        side_effect=_get_setting,
    )


def _build(**overrides: str) -> AiAzureOpenAICompletions:
    with _patch_settings(_settings(**overrides)):
        client = AiAzureOpenAICompletions()
    return client


def _context(client: AiAzureOpenAICompletions) -> AiApiCallContextModel:
    """The call context the client builds for a send_prompt call."""
    with _patch_settings(_settings()):
        return client._build_observability_call_context(
            capability="completions", operation="send_prompt"
        )


def _chat_response(content: str) -> Mock:
    message = Mock(spec=["content", "tool_calls", "refusal", "model_dump"])
    message.content = content
    message.tool_calls = None
    message.refusal = None
    message.model_dump = Mock(side_effect=TypeError("test double"))
    return Mock(
        choices=[Mock(message=message, finish_reason="stop")],
        usage=Mock(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            prompt_tokens_details=Mock(cached_tokens=None),
        ),
    )


class TestEndpoint:
    @pytest.mark.parametrize(
        "endpoint",
        [ENDPOINT, f"{ENDPOINT}/", f"{ENDPOINT}/openai/v1", f"{ENDPOINT}/openai/v1/"],
    )
    def test_v1_base_url(self, endpoint: str) -> None:
        client = _build(AZURE_OPENAI_ENDPOINT=endpoint)
        assert client.base_url == f"{ENDPOINT}/openai/v1/"

    def test_endpoint_is_required(self) -> None:
        with pytest.raises(AiProviderConfigurationError, match="AZURE_OPENAI_ENDPOINT"):
            _build(AZURE_OPENAI_ENDPOINT="")

    def test_plaintext_endpoint_is_rejected(self) -> None:
        with pytest.raises(AiProviderConfigurationError):
            _build(AZURE_OPENAI_ENDPOINT="http://res.openai.azure.com")


class TestAuth:
    def test_key_is_required_for_key_auth(self) -> None:
        with pytest.raises(ValueError, match="AZURE_OPENAI_API_KEY"):
            _build(AZURE_OPENAI_API_KEY="")

    def test_unknown_auth_is_refused(self) -> None:
        with pytest.raises(AiProviderConfigurationError, match="AZURE_OPENAI_AUTH"):
            _build(AZURE_OPENAI_AUTH="password")

    def test_entra_id_passes_a_token_provider(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        list_scopes: list[str] = []

        def _provider(str_scope: str) -> Any:
            list_scopes.append(str_scope)
            return lambda: "entra-token"

        monkeypatch.setattr(azure, "_entra_token_provider", _provider)
        client = _build(AZURE_OPENAI_API_KEY="", AZURE_OPENAI_AUTH="entra_id")
        assert list_scopes == [azure.DEFAULT_TOKEN_SCOPE]
        # The SDK asks the provider for a token before each request. Older
        # SDK releases return None from the refresh, so the key is read after.
        client.client._refresh_api_key()
        assert client.client.api_key == "entra-token"
        # The async client gets an async provider over the same token source.
        asyncio.run(client.async_client._refresh_api_key())
        assert client.async_client.api_key == "entra-token"

    def test_route_preview_prices_a_mapped_deployment(self) -> None:
        client = _build()
        preview = client.preview_route("Hello", max_response_tokens=100)
        assert preview.usd_input is not None and preview.usd_input > 0
        assert preview.usd_max is not None and preview.usd_max > preview.usd_input

    def test_entra_id_without_azure_identity_names_the_extra(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import builtins

        real_import = builtins.__import__

        def _no_azure(name: str, *args: Any, **kwargs: Any) -> Any:
            if name.startswith("azure.identity"):
                raise ImportError("no azure-identity")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _no_azure)
        with pytest.raises(AiProviderDependencyUnavailableError, match="azure_openai"):
            _build(AZURE_OPENAI_API_KEY="", AZURE_OPENAI_AUTH="entra_id")


class TestDeployments:
    def test_parse_forms(self) -> None:
        assert parse_deployments("a=gpt-5.4, b = gpt-6.1-sol") == {
            "a": "gpt-5.4",
            "b": "gpt-6.1-sol",
        }
        assert parse_deployments('{"a": "gpt-5.4"}') == {"a": "gpt-5.4"}
        assert parse_deployments(None) == {}
        with pytest.raises(AiProviderConfigurationError):
            parse_deployments("just-a-name")

    def test_mapped_deployment_is_priced_as_its_model(self) -> None:
        client = _build()
        openai_rates = get_model_pricing("openai", "gpt-5.4").token_rates
        assert client.capabilities.pricing.token_rates == openai_rates
        # Cost events price the call from its own context.
        assert resolve_call_pricing(_context(client)).token_rates == openai_rates

    def test_a_remap_never_reprices_an_existing_client(self) -> None:
        first = _build()
        second = _build(AZURE_OPENAI_DEPLOYMENTS=f"{DEPLOYMENT}=gpt-6.1-sol")
        assert resolve_call_pricing(_context(first)).token_rates == (
            get_model_pricing("openai", "gpt-5.4").token_rates
        )
        assert resolve_call_pricing(_context(second)).token_rates == (
            get_model_pricing("openai", "gpt-6.1-sol").token_rates
        )
        # A removed mapping leaves nothing behind for a new client.
        assert (
            resolve_call_pricing(_context(_build(AZURE_OPENAI_DEPLOYMENTS=""))) is None
        )

    def test_a_deployment_named_like_its_model_stays_priced(self) -> None:
        for _ in range(2):
            client = _build(
                COMPLETIONS_MODEL_NAME="gpt-5.4",
                AZURE_OPENAI_DEPLOYMENTS="gpt-5.4=gpt-5.4",
            )
            assert client.capabilities.pricing is not None
            assert resolve_call_pricing(_context(client)) is not None

    def test_lifecycle_follows_the_mapped_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        list_checked: list[tuple[str, str]] = []
        monkeypatch.setattr(
            azure,
            "enforce_model_lifecycle",
            lambda provider, model: list_checked.append((provider, model)),
        )
        _build(AZURE_OPENAI_DEPLOYMENTS=f"{DEPLOYMENT}=gpt-4.1")
        assert list_checked == [("openai", "gpt-4.1")]

    def test_a_model_openai_retired_still_runs_on_azure(self) -> None:
        # Azure serves gpt-5 until 2027; OpenAI shut it down on 2026-12-11.
        client = _build(AZURE_OPENAI_DEPLOYMENTS=f"{DEPLOYMENT}=gpt-5")
        assert client.capabilities.pricing is not None

    def test_unmapped_deployment_warns_and_runs_unpriced(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING):
            client = _build(
                COMPLETIONS_MODEL_NAME="unmapped-deployment",
                AZURE_OPENAI_DEPLOYMENTS="",
            )
        assert client.capabilities.pricing is None
        assert "unmapped-deployment" in caplog.text


class TestRequests:
    def test_deployment_is_the_model_and_tokens_use_completion_field(self) -> None:
        client = _build()
        client.client = Mock()
        client.client.chat.completions.create.return_value = _chat_response("hi")
        assert client.send_prompt("Hello", max_response_tokens=64) == "hi"
        kwargs = client.client.chat.completions.create.call_args.kwargs
        assert kwargs["model"] == DEPLOYMENT
        assert kwargs["max_completion_tokens"] == 64
        assert "reasoning_effort" not in kwargs

    def test_labels_name_azure(self) -> None:
        client = _build()
        assert client._resolve_observability_provider_vendor() == "azure_openai"
        assert client._resolve_observability_provider_engine() == "azure-openai"


class TestFactory:
    def test_factory_builds_with_a_per_call_key(self) -> None:
        with _patch_settings(_settings(AZURE_OPENAI_API_KEY="")):
            client = AIFactory.get_ai_completions_client(
                completions_engine="azure-openai",
                api_keys={"azure_openai": "caller-key"},
                credential_id="caller-1",
            )
        assert isinstance(client, AiAzureOpenAICompletions)
        assert client.client.api_key == "caller-key"
        assert client.credential_id == "caller-1"


def test_a_mapped_deployment_keeps_its_models_context_window() -> None:
    from ai_api_unified.completions.ai_openai_completions import (
        AICompletionsCapabilitiesOpenAI,
    )

    client = _build()
    expected = AICompletionsCapabilitiesOpenAI.DICT_OPENAI_CONTEXT_WINDOWS.get(
        "gpt-5.4"
    )
    assert expected is not None
    assert client.max_context_tokens == expected


def test_probe_reports_entra_id_without_azure_identity_as_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import builtins

    from ai_api_unified.util.ai_model_checker import AiModelCheckStatus
    from ai_api_unified.util.ai_model_probes import probe_azure_openai

    real_import = builtins.__import__

    def _no_azure(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.startswith("azure.identity"):
            raise ImportError("no azure-identity")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_azure)
    with _patch_settings(_settings(AZURE_OPENAI_AUTH="entra_id")):
        status, _ = probe_azure_openai(DEPLOYMENT, None)
    assert status == AiModelCheckStatus.UNREACHABLE
