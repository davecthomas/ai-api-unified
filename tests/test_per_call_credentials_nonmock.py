# tests/test_per_call_credentials_nonmock.py
"""
Live proof that a client built with per-call keys authenticates with them
and not with the environment's key.

For each provider whose key is configured, the test reads that key, then
sets the environment's key to a value the provider rejects, and builds a
client through the factory with the real key passed as `api_keys`. The
configured-model check must find the model (it would be unreachable on the
environment's key), and one short prompt must be answered. The reverse is
checked too: a rejected key passed as `api_keys` makes the model
unreachable although the environment's key is good.

    poetry run pytest -m nonmock tests/test_per_call_credentials_nonmock.py -q -s
"""

from __future__ import annotations

import pytest

from ai_api_unified import AIFactory
from ai_api_unified.ai_provider_exceptions import AiProviderConfigurationError
from ai_api_unified.util.ai_model_checker import AiModelChecker, AiModelCheckStatus
from ai_api_unified.util.env_settings import EnvSettings

pytestmark = pytest.mark.nonmock

STR_REJECTED_KEY: str = "rejected-key-for-per-call-credentials-test"
STR_PROMPT: str = "Reply with the single word: ok"

# (provider, key setting, engine, model)
LIST_PROVIDERS: list[tuple[str, str, str, str]] = [
    ("anthropic", "ANTHROPIC_API_KEY", "claude", "claude-haiku-5-5"),
    ("openai", "OPENAI_API_KEY", "openai", "gpt-6-luna"),
    ("google", "GOOGLE_GEMINI_API_KEY", "google-gemini", "gemini-3.5-flash-lite"),
]


def _document(str_engine: str, str_model: str) -> dict[str, object]:
    return {
        "model_check": {"mode": "prune"},
        "completions": {"engine": str_engine, "model": str_model, "thinking": "off"},
    }


@pytest.mark.parametrize(
    ("str_provider", "str_setting", "str_engine", "str_model"), LIST_PROVIDERS
)
def test_the_per_call_key_is_the_one_used(
    str_provider: str,
    str_setting: str,
    str_engine: str,
    str_model: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    str_real_key: str = str(EnvSettings().get_setting(str_setting, "") or "").strip()
    if not str_real_key:
        pytest.skip(f"Skipping: {str_setting} is not configured")
    monkeypatch.setenv(str_setting, STR_REJECTED_KEY)
    monkeypatch.setenv("GOOGLE_AUTH_METHOD", "api_key")
    AiModelChecker.reset_cache()

    client = AIFactory.get_ai_completions_client(
        config=_document(str_engine, str_model),
        api_keys={str_provider: str_real_key},
        credential_id=f"live-test-{str_provider}",
    )
    list_report = AIFactory.last_model_check_report()
    assert [result.status for result in list_report] == [AiModelCheckStatus.AVAILABLE]
    assert client.credential_id == f"live-test-{str_provider}"
    str_answer: str = client.send_prompt(STR_PROMPT)
    assert "ok" in str_answer.lower()


@pytest.mark.parametrize(
    ("str_provider", "str_setting", "str_engine", "str_model"), LIST_PROVIDERS
)
def test_a_rejected_per_call_key_never_falls_back_to_the_environment(
    str_provider: str, str_setting: str, str_engine: str, str_model: str
) -> None:
    if not str(EnvSettings().get_setting(str_setting, "") or "").strip():
        pytest.skip(f"Skipping: {str_setting} is not configured")
    AiModelChecker.reset_cache()
    with pytest.raises((AiProviderConfigurationError, RuntimeError)) as caught:
        AIFactory.get_ai_completions_client(
            config=_document(str_engine, str_model),
            api_keys={str_provider: STR_REJECTED_KEY},
            credential_id=f"live-test-rejected-{str_provider}",
        )
    assert STR_REJECTED_KEY not in str(caught.value)
