# tests/test_per_call_credentials.py
"""
Per-call provider keys and per-call models documents.

Covers: the engines' optional `api_key`, the factory's `api_keys` /
`credential_id` / `config` arguments, that a call with per-call keys never
reads a key from the environment, that the model-check memo, the cooldown
keys, and the response cache identity are kept per credential_id, that a
key never appears in a repr, a log line, or an error, and that a call
using none of this behaves as before.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from ai_api_unified import AIFactory, AiFallbackCompletions
from ai_api_unified.ai_credentials import (
    FROZENSET_CREDENTIAL_PROVIDERS,
    AICredentials,
    credential_provider_for_engine,
    resolve_credentials,
)
from ai_api_unified.ai_models_config import (
    AIModelsConfig,
    clear_models_config_cache,
    load_models_config,
    parse_models_document,
)
from ai_api_unified.ai_provider_exceptions import (
    AiFallbackReason,
    AiProviderConfigurationError,
)
from ai_api_unified.completions.ai_fallback_completions import AIFallbackCandidate
from ai_api_unified.completions.ai_fallback_cooldown import AiCandidateCooldowns
from ai_api_unified.middleware.response_cache import _client_identity
from ai_api_unified.util.ai_model_checker import AiModelChecker, AiModelCheckStatus as S

pytest.importorskip("anthropic")
pytest.importorskip("openai")

ENV_ANTHROPIC_KEY: str = "env-anthropic-key-0000"
ENV_OPENAI_KEY: str = "env-openai-key-0000"
ENV_GEMINI_KEY: str = "env-gemini-key-0000"
USER_ANTHROPIC_KEY: str = "user-anthropic-key-1111"
USER_OPENAI_KEY: str = "user-openai-key-1111"
USER_GEMINI_KEY: str = "user-gemini-key-1111"
TUPLE_ALL_KEYS: tuple[str, ...] = (
    ENV_ANTHROPIC_KEY,
    ENV_OPENAI_KEY,
    ENV_GEMINI_KEY,
    USER_ANTHROPIC_KEY,
    USER_OPENAI_KEY,
    USER_GEMINI_KEY,
)

CLAUDE_MODEL: str = "claude-haiku-4-5"
CLAUDE_OTHER_MODEL: str = "claude-sonnet-5"
OPENAI_MODEL: str = "gpt-5.4-mini"

DICT_BASE_ENV: dict[str, str] = {
    # Blank turns the repository's own models.json off for these tests.
    "AI_MODELS_CONFIG": "",
    "ANTHROPIC_API_KEY": ENV_ANTHROPIC_KEY,
    "OPENAI_API_KEY": ENV_OPENAI_KEY,
    "GOOGLE_GEMINI_API_KEY": ENV_GEMINI_KEY,
    "COMPLETIONS_ENGINE": "claude",
    "COMPLETIONS_MODEL_NAME": CLAUDE_MODEL,
    "COMPLETIONS_FALLBACKS": "",
    "COMPLETIONS_ROUTER_CONFIG": "",
    "COMPLETIONS_ROUTER_CLASSIFIER": "",
    "CLASSIFIER_ENGINE": "",
    "AI_MODEL_CHECK": "prune",
    "ANTHROPIC_ADMIN_KEY": "env-admin-key-0000",
}


@contextmanager
def _env(**values: str) -> Iterator[None]:
    with patch.dict(os.environ, {**DICT_BASE_ENV, **values}, clear=False):
        clear_models_config_cache()
        yield
    clear_models_config_cache()


@pytest.fixture(autouse=True)
def _fake_sdks() -> Iterator[dict[str, MagicMock]]:
    """The provider SDK constructors, replaced so nothing reaches a network."""
    with (
        patch("ai_api_unified.ai_anthropic_base.Anthropic") as mock_anthropic,
        patch("ai_api_unified.ai_openai_base.OpenAI") as mock_openai,
    ):
        yield {"anthropic": mock_anthropic, "openai": mock_openai}


@pytest.fixture(autouse=True)
def _fake_probes() -> Iterator[list[dict[str, Any]]]:
    """Probes that answer from a table and record what they were called with."""
    dict_saved = dict(AiModelChecker._DICT_PROBE_BY_ENGINE)
    dict_saved_settings = dict(AiModelChecker._DICT_CREDENTIAL_SETTINGS_BY_ENGINE)
    AiModelChecker.reset_cache()
    AiCandidateCooldowns.reset()
    list_calls: list[dict[str, Any]] = []

    def _probe(model: str, base_url: str | None, *, api_key: str | None = None):
        list_calls.append({"model": model, "api_key": api_key})
        if "gone" in model:
            return S.MISSING, "fake 404"
        return S.AVAILABLE, "ok"

    for token in ("claude", "openai", "openai-decisions", "google-gemini"):
        AiModelChecker.register_probe(token, _probe)
    yield list_calls
    AiModelChecker._DICT_PROBE_BY_ENGINE.clear()
    AiModelChecker._DICT_PROBE_BY_ENGINE.update(dict_saved)
    AiModelChecker._DICT_CREDENTIAL_SETTINGS_BY_ENGINE.clear()
    AiModelChecker._DICT_CREDENTIAL_SETTINGS_BY_ENGINE.update(dict_saved_settings)
    AiModelChecker.reset_cache()
    AiCandidateCooldowns.reset()


def _sdk_key(mock_constructor: MagicMock) -> str:
    """The api_key the SDK client was last constructed with."""
    return mock_constructor.call_args.kwargs["api_key"]


def _assert_no_key(str_text: str) -> None:
    for str_key in TUPLE_ALL_KEYS:
        assert str_key not in str_text


# ── AICredentials ───────────────────────────────────────────────────────────


class TestCredentialsObject:
    def test_repr_and_str_name_providers_and_never_a_key(self) -> None:
        credentials = AICredentials(
            credential_id="user-1:v1",
            api_keys={"anthropic": USER_ANTHROPIC_KEY, "openai": USER_OPENAI_KEY},
        )
        for str_text in (repr(credentials), str(credentials), f"{credentials}"):
            _assert_no_key(str_text)
            assert "user-1:v1" in str_text and "anthropic" in str_text

    def test_it_cannot_be_pickled(self) -> None:
        credentials = AICredentials(
            credential_id="u", api_keys={"openai": USER_OPENAI_KEY}
        )
        with pytest.raises(TypeError, match="not picklable"):
            pickle.dumps(credentials)

    def test_unknown_provider_is_refused_without_echoing_the_key(self) -> None:
        with pytest.raises(ValueError, match="unknown provider") as caught:
            AICredentials(credential_id="u", api_keys={"bogus": USER_OPENAI_KEY})
        _assert_no_key(str(caught.value))
        # A string where AWS credentials belong is refused, also without it.
        with pytest.raises(ValueError, match="aws entry") as caught:
            AICredentials(credential_id="u", api_keys={"aws": USER_OPENAI_KEY})
        _assert_no_key(str(caught.value))

    def test_blank_keys_are_dropped(self) -> None:
        credentials = AICredentials(
            credential_id="u", api_keys={"openai": "  ", "anthropic": "k"}
        )
        assert credentials.providers == frozenset({"anthropic"})

    @pytest.mark.parametrize("str_id", ["", "   ", "has space", "x" * 129, "a|b"])
    def test_bad_credential_id_is_refused(self, str_id: str) -> None:
        with pytest.raises(ValueError, match="credential_id"):
            AICredentials(credential_id=str_id, api_keys={})

    def test_keys_need_a_credential_id(self) -> None:
        with pytest.raises(ValueError, match="needs a credential_id"):
            resolve_credentials({"openai": USER_OPENAI_KEY}, None)
        assert resolve_credentials(None, None) is None

    def test_engine_to_provider(self) -> None:
        assert credential_provider_for_engine("claude") == "anthropic"
        assert credential_provider_for_engine("openai-responses") == "openai"
        assert credential_provider_for_engine("google-gemini") == "google"
        assert credential_provider_for_engine("openai-compatible") == (
            "openai_compatible"
        )
        # The Bedrock tokens take per-call AWS credentials from 3.39.0.
        assert credential_provider_for_engine("nova") == "aws"
        assert credential_provider_for_engine("no-such-engine") is None

    def test_missing_reason_names_the_provider_and_the_id(self) -> None:
        credentials = AICredentials(
            credential_id="user-9", api_keys={"openai": USER_OPENAI_KEY}
        )
        assert credentials.missing_reason("openai") is None
        str_reason = credentials.missing_reason("claude") or ""
        assert "anthropic" in str_reason and "user-9" in str_reason
        assert "does not take a per-call" in (
            credentials.missing_reason("no-such-engine") or ""
        )
        assert "'aws'" in (credentials.missing_reason("nova") or "")
        with pytest.raises(AiProviderConfigurationError, match="never uses"):
            credentials.require_key_for_engine("claude")


# ── Engine constructors ─────────────────────────────────────────────────────


class TestEngineApiKeyArgument:
    def test_anthropic_uses_the_passed_key_and_no_admin_key(
        self, _fake_sdks: dict[str, MagicMock]
    ) -> None:
        from ai_api_unified.completions.ai_anthropic_completions import (
            AiAnthropicCompletions,
        )

        with _env():
            client = AiAnthropicCompletions(
                model=CLAUDE_MODEL, api_key=USER_ANTHROPIC_KEY
            )
        assert _sdk_key(_fake_sdks["anthropic"]) == USER_ANTHROPIC_KEY
        assert client.admin_key == ""

    def test_anthropic_without_the_argument_reads_the_environment(
        self, _fake_sdks: dict[str, MagicMock]
    ) -> None:
        from ai_api_unified.completions.ai_anthropic_completions import (
            AiAnthropicCompletions,
        )

        with _env():
            client = AiAnthropicCompletions(model=CLAUDE_MODEL)
        assert _sdk_key(_fake_sdks["anthropic"]) == ENV_ANTHROPIC_KEY
        assert client.admin_key == "env-admin-key-0000"
        assert client.credential_id is None

    def test_openai_uses_the_passed_key(self, _fake_sdks: dict[str, MagicMock]) -> None:
        from ai_api_unified.completions.ai_openai_completions import (
            AiOpenAICompletions,
        )

        with _env():
            AiOpenAICompletions(model=OPENAI_MODEL, api_key=USER_OPENAI_KEY)
            assert _sdk_key(_fake_sdks["openai"]) == USER_OPENAI_KEY
            AiOpenAICompletions(model=OPENAI_MODEL)
            assert _sdk_key(_fake_sdks["openai"]) == ENV_OPENAI_KEY

    def test_openai_compatible_uses_the_passed_key(
        self, _fake_sdks: dict[str, MagicMock]
    ) -> None:
        from ai_api_unified.completions.ai_openai_compatible_completions import (
            AiOpenAICompatibleCompletions,
        )

        with _env(OPENAI_COMPATIBLE_BASE_URL="http://127.0.0.1:8000/v1"):
            AiOpenAICompatibleCompletions(
                model="local-model", api_key="user-compat-key"
            )
        assert _sdk_key(_fake_sdks["openai"]) == "user-compat-key"

    def test_gemini_uses_the_passed_key_even_under_service_account_auth(self) -> None:
        pytest.importorskip("google.genai")
        from ai_api_unified.completions import ai_google_gemini_completions as module

        with (
            _env(GOOGLE_AUTH_METHOD="service_account"),
            patch.object(module, "genai") as mock_genai,
            patch.object(module, "gerr"),
            # The client copies both names there, so restore them there too.
            patch.object(module.ai_google_base_module, "genai"),
            patch.object(module.ai_google_base_module, "gerr"),
        ):
            module.GoogleGeminiCompletions(
                model="gemini-3.5-flash-lite", api_key=USER_GEMINI_KEY
            )
        dict_kwargs = mock_genai.Client.call_args.kwargs
        assert dict_kwargs["api_key"] == USER_GEMINI_KEY
        assert "vertexai" not in dict_kwargs

    @pytest.mark.parametrize("str_blank", ["", "   "])
    def test_a_blank_passed_key_fails_and_never_falls_back(
        self, str_blank: str, _fake_sdks: dict[str, MagicMock]
    ) -> None:
        from ai_api_unified.completions.ai_anthropic_completions import (
            AiAnthropicCompletions,
        )
        from ai_api_unified.completions.ai_openai_completions import (
            AiOpenAICompletions,
        )

        with _env():
            with pytest.raises(ValueError, match="blank"):
                AiAnthropicCompletions(model=CLAUDE_MODEL, api_key=str_blank)
            with pytest.raises(ValueError, match="blank"):
                AiOpenAICompletions(model=OPENAI_MODEL, api_key=str_blank)
        assert not _fake_sdks["anthropic"].called
        assert not _fake_sdks["openai"].called


# ── The factory with per-call keys ──────────────────────────────────────────


class TestFactoryWithApiKeys:
    def test_no_new_argument_means_the_environment_key_and_no_credential_id(
        self, _fake_sdks: dict[str, MagicMock], _fake_probes: list[dict[str, Any]]
    ) -> None:
        with _env():
            client = AIFactory.get_ai_completions_client()
        assert _sdk_key(_fake_sdks["anthropic"]) == ENV_ANTHROPIC_KEY
        assert client.credential_id is None
        # The probe is called as it always was: two positional arguments.
        assert _fake_probes == [{"model": CLAUDE_MODEL, "api_key": None}]
        assert "credential_id" not in _client_identity(client)

    def test_primary_is_built_with_the_callers_key(
        self, _fake_sdks: dict[str, MagicMock], _fake_probes: list[dict[str, Any]]
    ) -> None:
        with _env():
            client = AIFactory.get_ai_completions_client(
                api_keys={"anthropic": USER_ANTHROPIC_KEY}, credential_id="user-1:v1"
            )
        assert _sdk_key(_fake_sdks["anthropic"]) == USER_ANTHROPIC_KEY
        assert client.credential_id == "user-1:v1"
        assert _fake_probes == [{"model": CLAUDE_MODEL, "api_key": USER_ANTHROPIC_KEY}]
        # Guardrail checks read these to bill the caller (guardrails.py).
        assert client._call_credentials.credential_id == "user-1:v1"
        assert client._call_credentials.key_for_provider("anthropic") == (
            USER_ANTHROPIC_KEY
        )

    def test_a_client_on_the_process_keys_carries_no_credentials(
        self, _fake_sdks: dict[str, MagicMock], _fake_probes: list[dict[str, Any]]
    ) -> None:
        with _env():
            client = AIFactory.get_ai_completions_client()
        assert client._call_credentials is None

    def test_a_provider_without_a_key_fails_and_the_environment_key_is_not_used(
        self, _fake_sdks: dict[str, MagicMock], caplog: pytest.LogCaptureFixture
    ) -> None:
        with _env(), caplog.at_level(logging.DEBUG):
            with pytest.raises(AiProviderConfigurationError) as caught:
                AIFactory.get_ai_completions_client(
                    api_keys={"openai": USER_OPENAI_KEY}, credential_id="user-2"
                )
        assert not _fake_sdks["anthropic"].called
        str_error = str(caught.value)
        assert "anthropic" in str_error and "user-2" in str_error
        assert isinstance(caught.value, ValueError)
        _assert_no_key(str_error)
        _assert_no_key(caplog.text)

    def test_an_empty_key_map_still_never_uses_the_environment(
        self, _fake_sdks: dict[str, MagicMock]
    ) -> None:
        with _env(), pytest.raises(AiProviderConfigurationError):
            AIFactory.get_ai_completions_client(api_keys={}, credential_id="user-3")
        assert not _fake_sdks["anthropic"].called

    def test_keys_without_a_credential_id_are_refused(self) -> None:
        with _env(), pytest.raises(ValueError, match="needs a credential_id"):
            AIFactory.get_ai_completions_client(
                api_keys={"anthropic": USER_ANTHROPIC_KEY}
            )

    def test_an_engine_with_no_per_call_key_is_refused(self) -> None:
        with _env(AI_MODEL_CHECK="off"):
            with pytest.raises(AiProviderConfigurationError, match="per-call"):
                AIFactory.get_ai_completions_client(
                    completions_engine="nova",
                    model_name="amazon.nova-lite-v1:0",
                    api_keys={"anthropic": USER_ANTHROPIC_KEY},
                    credential_id="user-4",
                )

    def test_a_fallback_on_a_provider_without_a_key_is_pruned(
        self,
        _fake_sdks: dict[str, MagicMock],
        _fake_probes: list[dict[str, Any]],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        with _env(), caplog.at_level(logging.WARNING):
            client = AIFactory.get_ai_completions_client(
                fallbacks=[("openai", OPENAI_MODEL), ("claude", CLAUDE_OTHER_MODEL)],
                api_keys={"anthropic": USER_ANTHROPIC_KEY},
                credential_id="user-5",
            )
        assert isinstance(client, AiFallbackCompletions)
        assert [c.label for c in client.candidates] == [
            f"claude:{CLAUDE_MODEL}",
            f"claude:{CLAUDE_OTHER_MODEL}",
        ]
        # The keyless provider was never probed, with any key.
        assert all(call["model"] != OPENAI_MODEL for call in _fake_probes)
        assert client.credential_id == "user-5"
        _assert_no_key(caplog.text)

    def test_with_the_check_off_a_keyless_fallback_is_never_built_from_the_environment(
        self, _fake_sdks: dict[str, MagicMock]
    ) -> None:
        with _env(AI_MODEL_CHECK="off"):
            client = AIFactory.get_ai_completions_client(
                fallbacks=[("openai", OPENAI_MODEL)],
                api_keys={"anthropic": USER_ANTHROPIC_KEY},
                credential_id="user-6",
            )
            assert isinstance(client, AiFallbackCompletions)
            with pytest.raises(AiProviderConfigurationError):
                client._client_builder(client.candidates[1])
        assert not _fake_sdks["openai"].called

    def test_fallbacks_are_built_with_the_callers_key_for_their_own_provider(
        self, _fake_sdks: dict[str, MagicMock]
    ) -> None:
        with _env():
            client = AIFactory.get_ai_completions_client(
                fallbacks=[("openai", OPENAI_MODEL)],
                api_keys={"anthropic": USER_ANTHROPIC_KEY, "openai": USER_OPENAI_KEY},
                credential_id="user-7",
            )
            assert isinstance(client, AiFallbackCompletions)
            fallback = client._client_builder(client.candidates[1])
        assert _sdk_key(_fake_sdks["openai"]) == USER_OPENAI_KEY
        assert fallback.credential_id == "user-7"

    def test_a_credential_id_alone_partitions_without_changing_the_key(
        self, _fake_sdks: dict[str, MagicMock]
    ) -> None:
        with _env():
            client = AIFactory.get_ai_completions_client(credential_id="tenant-a")
        assert _sdk_key(_fake_sdks["anthropic"]) == ENV_ANTHROPIC_KEY
        assert client.credential_id == "tenant-a"

    def test_classifier_is_built_with_the_callers_key(
        self, _fake_sdks: dict[str, MagicMock]
    ) -> None:
        with _env():
            classifier = AIFactory.get_ai_classifier_client(
                classifier_engine="openai-decisions",
                api_keys={"openai": USER_OPENAI_KEY},
                credential_id="user-8",
            )
            assert _sdk_key(_fake_sdks["openai"]) == USER_OPENAI_KEY
            assert classifier.credential_id == "user-8"
            with pytest.raises(AiProviderConfigurationError):
                AIFactory.get_ai_classifier_client(
                    classifier_engine="openai-decisions",
                    api_keys={"anthropic": USER_ANTHROPIC_KEY},
                    credential_id="user-8",
                )

    def test_structured_classifier_engine_gets_the_key_and_the_id(
        self, _fake_sdks: dict[str, MagicMock]
    ) -> None:
        with _env():
            classifier = AIFactory.get_ai_classifier_client(
                classifier_engine="claude",
                model_name=CLAUDE_MODEL,
                api_keys={"anthropic": USER_ANTHROPIC_KEY},
                credential_id="user-8",
            )
        assert _sdk_key(_fake_sdks["anthropic"]) == USER_ANTHROPIC_KEY
        assert classifier._completions.credential_id == "user-8"


# ── What is kept per credential_id ──────────────────────────────────────────


class TestPerCredentialState:
    def test_model_check_is_memoized_per_credential_id(
        self, _fake_probes: list[dict[str, Any]]
    ) -> None:
        with _env():
            for _ in range(2):
                AIFactory.get_ai_completions_client(
                    api_keys={"anthropic": USER_ANTHROPIC_KEY}, credential_id="a"
                )
            assert len(_fake_probes) == 1
            AIFactory.get_ai_completions_client(
                api_keys={"anthropic": "another-users-key"}, credential_id="b"
            )
            AIFactory.get_ai_completions_client()
        assert [call["api_key"] for call in _fake_probes] == [
            USER_ANTHROPIC_KEY,
            "another-users-key",
            None,
        ]

    def test_a_missing_key_is_unreachable_without_a_probe(
        self, _fake_probes: list[dict[str, Any]]
    ) -> None:
        credentials = AICredentials(
            credential_id="a", api_keys={"openai": USER_OPENAI_KEY}
        )
        with _env():
            result = AiModelChecker().check(
                AIFallbackCandidate(engine="claude", model=CLAUDE_MODEL), credentials
            )
        assert result.status is S.UNREACHABLE
        assert "anthropic" in result.detail and _fake_probes == []
        _assert_no_key(result.detail)

    def test_memo_fingerprint_is_the_id_and_never_a_key(self) -> None:
        credentials = AICredentials(
            credential_id="user-1:v2", api_keys={"anthropic": USER_ANTHROPIC_KEY}
        )
        candidate = AIFallbackCandidate(engine="claude", model=CLAUDE_MODEL)
        with _env():
            key = AiModelChecker._key(candidate, credentials)
            key_env = AiModelChecker._key(candidate)
        assert key[3] == "cred:user-1:v2"
        assert key_env[3] != key[3]
        _assert_no_key(repr(key))

    def test_one_callers_bench_does_not_rest_the_model_for_another(self) -> None:
        dict_candidate: dict[str, Any] = {
            "str_engine": "claude",
            "str_model": CLAUDE_MODEL,
            "base_url": None,
        }
        with _env():
            AiCandidateCooldowns.bench(
                **dict_candidate,
                reason=AiFallbackReason.AUTH_REJECTED,
                bool_account_wide=True,
                float_seconds=60.0,
                str_label="claude",
                credential_id="user-a",
            )
            assert AiCandidateCooldowns.resting(
                **dict_candidate, credential_id="user-a"
            )
            assert AiCandidateCooldowns.resting(**dict_candidate) is None
            assert (
                AiCandidateCooldowns.resting(**dict_candidate, credential_id="user-b")
                is None
            )
            # And the other way: the process's own bench is not a caller's.
            AiCandidateCooldowns.bench(
                **dict_candidate,
                reason=AiFallbackReason.RATE_LIMITED,
                bool_account_wide=False,
                float_seconds=60.0,
                str_label="claude",
            )
            assert AiCandidateCooldowns.resting(**dict_candidate)
            assert (
                AiCandidateCooldowns.resting(**dict_candidate, credential_id="user-b")
                is None
            )

    def test_cooldown_keys_without_an_id_are_what_they_always_were(self) -> None:
        assert (
            AiCandidateCooldowns._candidate_key("claude", "m", None)
            == "cd:v1:cand:claude|m|"
        )
        assert AiCandidateCooldowns._account_key("claude", None) == "cd:v1:acct:claude|"
        assert AiCandidateCooldowns._candidate_key(
            "claude", "m", None, "user-a"
        ).endswith(":claude|m||cred=user-a")

    def test_a_chain_takes_its_credential_id_from_its_primary(self) -> None:
        with _env():
            client = AIFactory.get_ai_completions_client(
                fallbacks=[("claude", CLAUDE_OTHER_MODEL)],
                api_keys={"anthropic": USER_ANTHROPIC_KEY},
                credential_id="user-c",
            )
            assert isinstance(client, AiFallbackCompletions)
            assert client._cooldown_scope() == {"credential_id": "user-c"}
            plain = AIFactory.get_ai_completions_client(
                fallbacks=[("claude", CLAUDE_OTHER_MODEL)]
            )
            assert isinstance(plain, AiFallbackCompletions)
            assert plain._cooldown_scope() == {}

    def test_response_cache_identity_differs_per_credential_id(self) -> None:
        with _env():
            client_a = AIFactory.get_ai_completions_client(
                api_keys={"anthropic": USER_ANTHROPIC_KEY}, credential_id="user-a"
            )
            client_b = AIFactory.get_ai_completions_client(
                api_keys={"anthropic": "another-users-key"}, credential_id="user-b"
            )
        identity_a = _client_identity(client_a)
        identity_b = _client_identity(client_b)
        assert identity_a["credential_id"] == "user-a"
        assert identity_a != identity_b
        assert {**identity_a, "credential_id": "user-b"} == identity_b
        _assert_no_key(repr(identity_a) + repr(identity_b))


# ── The per-call models document ────────────────────────────────────────────


class TestPerCallDocument:
    def test_the_document_supplies_engine_model_and_chain(self) -> None:
        dict_document: dict[str, Any] = {
            "completions": {
                "engine": "claude",
                "model": CLAUDE_OTHER_MODEL,
                "fallbacks": [f"claude:{CLAUDE_MODEL}"],
            }
        }
        with _env(COMPLETIONS_MODEL_NAME="process-model-not-used"):
            client = AIFactory.get_ai_completions_client(config=dict_document)
        assert isinstance(client, AiFallbackCompletions)
        assert [c.label for c in client.candidates] == [
            f"claude:{CLAUDE_OTHER_MODEL}",
            f"claude:{CLAUDE_MODEL}",
        ]

    def test_the_process_chain_never_completes_a_document(self) -> None:
        with _env(COMPLETIONS_FALLBACKS=f"openai:{OPENAI_MODEL}"):
            client = AIFactory.get_ai_completions_client(
                config={"completions": {"engine": "claude", "model": CLAUDE_MODEL}}
            )
            assert not isinstance(client, AiFallbackCompletions)
            # Without a document the process chain applies, as always.
            assert isinstance(
                AIFactory.get_ai_completions_client(), AiFallbackCompletions
            )

    def test_explicit_arguments_win_over_the_document(self) -> None:
        with _env():
            client = AIFactory.get_ai_completions_client(
                model_name=CLAUDE_MODEL,
                config={"completions": {"engine": "claude", "model": "ignored-model"}},
            )
        assert client.model_name == CLAUDE_MODEL

    def test_the_documents_deny_list_applies(self) -> None:
        with _env(), pytest.raises(ValueError, match="allow/deny"):
            AIFactory.get_ai_completions_client(
                config={
                    "deny": [f"claude:{CLAUDE_MODEL}"],
                    "completions": {"engine": "claude", "model": CLAUDE_MODEL},
                }
            )

    def test_the_documents_model_check_mode_applies(
        self, _fake_probes: list[dict[str, Any]]
    ) -> None:
        with _env():
            AIFactory.get_ai_completions_client(
                config={
                    "model_check": {"mode": "off"},
                    "completions": {"engine": "claude", "model": CLAUDE_MODEL},
                }
            )
        assert _fake_probes == []

    def test_thinking_comes_from_the_document_or_the_default(self) -> None:
        with _env():
            client_high = AIFactory.get_ai_completions_client(
                config={
                    "completions": {
                        "engine": "claude",
                        "model": CLAUDE_MODEL,
                        "thinking": "high",
                    }
                }
            )
            client_default = AIFactory.get_ai_completions_client(
                config={"completions": {"engine": "claude", "model": CLAUDE_MODEL}}
            )
        assert client_high.thinking_level.value == "high"
        assert client_default.thinking_level.value == "medium"

    def test_config_version_and_service_come_from_the_document(self) -> None:
        with _env():
            client = AIFactory.get_ai_completions_client(
                config={
                    "config_version": "user-7-2026-11",
                    "service": "tenant-app",
                    "completions": {"engine": "claude", "model": CLAUDE_MODEL},
                }
            )
        assert client.config_version == "user-7-2026-11"

    def test_two_documents_give_two_config_ids(self) -> None:
        with _env():
            client_one = AIFactory.get_ai_completions_client(
                config={"completions": {"engine": "claude", "model": CLAUDE_MODEL}}
            )
            client_two = AIFactory.get_ai_completions_client(
                config={
                    "completions": {
                        "engine": "claude",
                        "model": CLAUDE_MODEL,
                        "fallbacks": [f"claude:{CLAUDE_OTHER_MODEL}"],
                    }
                }
            )
        assert client_one.config_id and client_one.config_id != client_two.config_id

    def test_document_forms(self) -> None:
        dict_document: dict[str, Any] = {
            "completions": {"engine": "claude", "model": CLAUDE_MODEL}
        }
        config = parse_models_document(dict_document)
        assert isinstance(config, AIModelsConfig)
        assert parse_models_document(config) is config
        assert parse_models_document(config.model_dump_json(exclude_none=True)) == (
            parse_models_document(dict_document)
        )
        with pytest.raises(ValueError, match="file path"):
            parse_models_document("models.json")

    def test_document_and_keys_together(self, _fake_sdks: dict[str, MagicMock]) -> None:
        dict_document: dict[str, Any] = {
            "providers": {"anthropic": {"credential_ref": "users/7/anthropic"}},
            "completions": {
                "engine": "claude",
                "model": CLAUDE_MODEL,
                "fallbacks": [f"openai:{OPENAI_MODEL}"],
            },
        }
        with _env():
            client = AIFactory.get_ai_completions_client(
                config=dict_document,
                api_keys={"anthropic": USER_ANTHROPIC_KEY},
                credential_id="user-7:v1",
            )
        # The OpenAI fallback has no key for this caller, so it is pruned.
        assert not isinstance(client, AiFallbackCompletions)
        assert _sdk_key(_fake_sdks["anthropic"]) == USER_ANTHROPIC_KEY


# ── credential_ref in models.json ───────────────────────────────────────────


class TestCredentialRef:
    def test_credential_ref_is_carried_and_listed(self) -> None:
        config = load_models_config(
            '{"providers": {"openai": {"credential_ref": "users/7/openai"},'
            ' "google": {"credential_ref": "users/7/google"}}}'
        )
        assert config.providers.credential_refs() == {
            "openai": "users/7/openai",
            "google": "users/7/google",
        }
        assert AIModelsConfig().providers.credential_refs() == {}

    def test_every_credential_provider_can_name_a_reference(self) -> None:
        # One providers entry per credential provider, so an application can
        # name every key a caller may bring.
        config = load_models_config(
            json.dumps(
                {
                    "providers": {
                        provider: {"credential_ref": f"users/7/{provider}"}
                        for provider in FROZENSET_CREDENTIAL_PROVIDERS
                    }
                }
            )
        )
        assert set(config.providers.credential_refs()) == set(
            FROZENSET_CREDENTIAL_PROVIDERS
        )

    def test_a_key_field_is_still_refused(self) -> None:
        with pytest.raises(ValueError, match="invalid"):
            load_models_config('{"providers": {"openai": {"api_key": "sk-x"}}}')
        with pytest.raises(ValueError, match="invalid"):
            load_models_config('{"providers": {"voyage": {"api_key": "pa-x"}}}')

    def test_credential_ref_is_not_a_setting(self) -> None:
        config = load_models_config(
            '{"providers": {"openai": {"credential_ref": "users/7/openai"}}}'
        )
        assert config.setting("OPENAI_API_KEY") is None
