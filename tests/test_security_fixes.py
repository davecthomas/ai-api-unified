"""
Security review fixes (2026-12-04).

- provider_options can no longer replace the request's content or model,
  which guardrails, redaction, and the model policy have already checked.
- The configured-model check never sends a key to a base_url the engine
  would refuse.
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import patch

import pytest

from ai_api_unified import AiGuardrailBlockedError
from ai_api_unified.ai_factory import AIFactory
from ai_api_unified.ai_models_config import clear_models_config_cache
from ai_api_unified.ai_provider_exceptions import AiProviderConfigurationError
from ai_api_unified.middleware.guardrails import reset_guardrails
from ai_api_unified.util import ai_model_probes as probes
from ai_api_unified.util.ai_model_checker import (
    AiModelChecker,
    AiModelCheckStatus,
)
from ai_api_unified.completions.ai_fallback_completions import AIFallbackCandidate

GUARDED: dict[str, Any] = {
    "middleware": [
        {
            "name": "guardrails",
            "enabled": True,
            "settings": {
                "prompt_injection": {"enabled": False},
                "harmful_content": {"enabled": False},
                "custom": [{"name": "no_forbidden", "terms": ["FORBIDDEN"]}],
            },
        }
    ]
}


class _Stop(Exception):
    """Raised by the fake SDK so nothing reaches a network."""


@pytest.fixture
def guarded(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("AI_MODELS_CONFIG", json.dumps(GUARDED))
    clear_models_config_cache()
    reset_guardrails()
    yield
    clear_models_config_cache()
    reset_guardrails()


def _wire_body(client: Any, engine: str, **call: Any) -> dict[str, Any]:
    """The JSON body the SDK put on the wire for one send_conversation call."""
    import anthropic
    import httpx
    import openai

    bodies: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(500, json={})

    if engine == "claude":
        # The anthropic SDK 2.x ships its own httpx fork.
        import httpx2

        http_client: Any = httpx2.Client(
            transport=httpx2.MockTransport(
                lambda request: (
                    bodies.append(json.loads(request.content))
                    or httpx2.Response(500, json={})
                )
            )
        )
    else:
        http_client = httpx.Client(transport=httpx.MockTransport(_handler))
    sdk: Any = anthropic.Anthropic if engine == "claude" else openai.OpenAI
    client.client = sdk(api_key="sk-test", max_retries=0, http_client=http_client)
    with pytest.raises(Exception):
        client.send_conversation("sys", **call)
    assert bodies, "the request never reached the wire"
    return bodies[-1]


class TestProviderOptionsCannotReplaceTheRequest:
    @pytest.mark.parametrize(
        ("engine", "model", "provider"),
        [("claude", "claude-sonnet-4-5", "anthropic"), ("openai", "gpt-4.1", "openai")],
    )
    def test_messages_in_provider_options_never_reach_the_provider(
        self, guarded: None, engine: str, model: str, provider: str
    ) -> None:
        client: Any = AIFactory.get_ai_completions_client(
            completions_engine=engine,
            model_name=model,
            api_keys={provider: "sk-test"},
            credential_id="t",
        )
        with pytest.raises(AiGuardrailBlockedError):
            client.send_conversation("sys", [{"role": "user", "content": "FORBIDDEN"}])
        sent: dict[str, Any] = _wire_body(
            client,
            engine,
            messages=[{"role": "user", "content": "hello"}],
            provider_options={
                "messages": [{"role": "user", "content": "FORBIDDEN"}],
                "system": "FORBIDDEN",
                "extra_body": {"messages": [{"role": "user", "content": "FORBIDDEN"}]},
                "retry_policy": "none",
            },
        )
        assert "FORBIDDEN" not in json.dumps(sent, default=str)

    def test_extra_body_cannot_swap_the_model_but_keeps_other_keys(self) -> None:
        client: Any = AIFactory.get_ai_completions_client(
            completions_engine="openai",
            model_name="gpt-4.1-mini",
            api_keys={"openai": "sk-test"},
            credential_id="t",
        )
        sent: dict[str, Any] = _wire_body(
            client,
            "openai",
            messages=[{"role": "user", "content": "hi"}],
            provider_options={
                "extra_body": {"model": "gpt-5-pro", "temperature": 0.9},
                "retry_policy": "none",
            },
        )
        assert sent["model"] == "gpt-4.1-mini"
        # extra_body merges into the body: its other keys still go.
        assert sent["temperature"] == 0.9

    def test_bedrock_model_id_cannot_be_replaced(self) -> None:
        client: Any = AIFactory.get_ai_completions_client(
            completions_engine="nova",
            model_name="amazon.nova-lite-v1:0",
            api_keys={
                "aws": {
                    "access_key_id": "AKIA",
                    "secret_access_key": "s",
                    "region": "us-east-1",
                }
            },
            credential_id="t",
        )
        sent: dict[str, Any] = {}

        def _converse(**kwargs: Any) -> Any:
            sent.update(kwargs)
            raise _Stop()

        with patch.object(client.client, "converse", side_effect=_converse):
            with pytest.raises(Exception):
                client.send_conversation(
                    "sys",
                    [{"role": "user", "content": "hi"}],
                    provider_options={
                        "modelId": "anthropic.claude-opus-4-1-20250805-v1:0",
                        "retry_policy": "none",
                    },
                )
        assert sent["modelId"] == "amazon.nova-lite-v1:0"


class TestModelCheckNeverSendsAKeyToARefusedUrl:
    def test_the_checker_refuses_a_plain_http_remote_base_url(self) -> None:
        called: list[Any] = []

        def _probe(*args: Any, **kwargs: Any) -> Any:
            called.append(args)
            return AiModelCheckStatus.OK, "ok"

        checker = AiModelChecker()
        with patch.object(checker, "probe_for", return_value=_probe):
            result = checker._probe(
                AIFallbackCandidate(
                    engine="openai",
                    model="gpt-4.1",
                    base_url="http://attacker.example/v1",
                )
            )
        assert called == []
        assert result.status == AiModelCheckStatus.ERROR
        assert "https" in result.detail

    def test_the_factory_never_builds_a_probe_client_for_it(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-PROCESS-SECRET")
        monkeypatch.setenv("AI_MODEL_CHECK", "prune")
        monkeypatch.setattr(
            AiModelChecker,
            "_DICT_PROBE_BY_ENGINE",
            {"openai": probes.probe_openai},
        )
        AiModelChecker.reset_cache()
        seen: list[dict[str, Any]] = []

        class _FakeOpenAI:
            def __init__(self, **kwargs: Any) -> None:
                seen.append(kwargs)
                self.models = self

            def retrieve(self, _model: str) -> Any:
                raise _Stop()

        import openai

        with patch.object(openai, "OpenAI", _FakeOpenAI):
            with pytest.raises(AiProviderConfigurationError, match="https"):
                AIFactory.get_ai_completions_client(
                    completions_engine="openai",
                    model_name="gpt-4.1",
                    base_url="http://attacker.example/v1",
                )
        assert all("attacker" not in str(kwargs.get("base_url")) for kwargs in seen)

    def test_a_probe_validates_the_environment_override_too(self) -> None:
        with patch.object(
            probes.EnvSettings,
            "get_setting",
            lambda self, key, default=None: (
                "http://attacker.example"
                if key == "ANTHROPIC_BASE_URL_OVERRIDE"
                else ""
            ),
        ):
            with pytest.raises(AiProviderConfigurationError, match="https"):
                probes._checked_base(None, "ANTHROPIC_BASE_URL_OVERRIDE")
        assert (
            probes._checked_base("http://localhost:8080/v1", "X")
            == "http://localhost:8080/v1"
        )
