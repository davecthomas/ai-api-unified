# ruff: noqa: E402
# test_bedrock_per_call_credentials.py
"""
Per-call AWS credentials for the Bedrock engines: the credential type never
shows a value, every AWS client an engine builds comes from one session made
from the caller's credentials, and the model check probes with them.
"""

from __future__ import annotations

import os
import pickle
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("boto3")

from ai_api_unified import AIFactory
from ai_api_unified.ai_credentials import AIAwsCredentials, AICredentials
from ai_api_unified.ai_models_config import clear_models_config_cache
from ai_api_unified.ai_provider_exceptions import AiProviderConfigurationError
from ai_api_unified.util import ai_model_probes
from ai_api_unified.util.ai_model_checker import AiModelChecker, AiModelCheckStatus

ACCESS_KEY_ID: str = "AKIAUSERKEY000000000"
SECRET: str = "user-secret-access-key-1111"
TOKEN: str = "user-session-token-1111"
DICT_AWS: dict[str, str] = {
    "access_key_id": ACCESS_KEY_ID,
    "secret_access_key": SECRET,
    "session_token": TOKEN,
    "region": "us-west-2",
}
DICT_BASE_ENV: dict[str, str] = {
    "AI_MODELS_CONFIG": "",
    "AWS_REGION": "us-east-1",
    "AWS_ACCESS_KEY_ID": "AKIAENVKEY0000000000",
    "AWS_SECRET_ACCESS_KEY": "env-secret-0000",
    "AI_MODEL_CHECK": "prune",
    "COMPLETIONS_FALLBACKS": "",
    "COMPLETIONS_ROUTER_CONFIG": "",
}


@contextmanager
def _env(**values: str) -> Iterator[None]:
    with patch.dict(os.environ, {**DICT_BASE_ENV, **values}, clear=False):
        clear_models_config_cache()
        yield
    clear_models_config_cache()


@pytest.fixture(autouse=True)
def _probes() -> Iterator[list[Any]]:
    dict_saved = dict(AiModelChecker._DICT_PROBE_BY_ENGINE)
    AiModelChecker.reset_cache()
    list_keys: list[Any] = []

    def _probe(model: str, base_url: str | None, *, api_key: Any = None):
        list_keys.append(api_key)
        return AiModelCheckStatus.AVAILABLE, "ok"

    for token in ("bedrock", "nova", "titan"):
        AiModelChecker.register_probe(token, _probe)
    yield list_keys
    AiModelChecker._DICT_PROBE_BY_ENGINE.clear()
    AiModelChecker._DICT_PROBE_BY_ENGINE.update(dict_saved)
    AiModelChecker.reset_cache()


def _session_kwargs(session: MagicMock) -> dict[str, Any]:
    return session.call_args.kwargs


class TestCredentialType:
    def test_repr_hides_every_value_and_pickling_is_refused(self) -> None:
        credentials = AIAwsCredentials.from_value(DICT_AWS)
        text = repr(credentials) + str(credentials)
        assert ACCESS_KEY_ID not in text and SECRET not in text and TOKEN not in text
        with pytest.raises(TypeError):
            pickle.dumps(credentials)

    def test_blank_parts_are_refused(self) -> None:
        with pytest.raises(ValueError):
            AIAwsCredentials.from_value({"access_key_id": ACCESS_KEY_ID})
        with pytest.raises(ValueError):
            AIAwsCredentials.from_value("not-a-mapping")

    def test_bedrock_tokens_resolve_to_the_aws_entry(self) -> None:
        credentials = AICredentials(credential_id="u", api_keys={"aws": DICT_AWS})
        for engine in ("bedrock", "anthropic", "nova", "titan", "nova-reel"):
            key = credentials.require_key_for_engine(engine)
            assert isinstance(key, AIAwsCredentials)
            assert key.access_key_id == ACCESS_KEY_ID
        assert ACCESS_KEY_ID not in repr(credentials)


class TestEngines:
    def test_bedrock_completions_build_every_client_from_the_session(
        self, _probes: list[Any]
    ) -> None:
        with (
            _env(),
            patch("ai_api_unified.ai_bedrock_base.boto3") as boto3,
        ):
            client = AIFactory.get_ai_completions_client(
                completions_engine="bedrock",
                model_name="amazon.nova-lite-v1:0",
                api_keys={"aws": DICT_AWS},
                credential_id="user-1",
            )
            # The org lookup's STS client comes from the same session.
            client._aws_client("sts", region_name=client.region)
        assert _session_kwargs(boto3.Session) == {
            "aws_access_key_id": ACCESS_KEY_ID,
            "aws_secret_access_key": SECRET,
            "aws_session_token": TOKEN,
            "region_name": "us-west-2",
        }
        assert client.region == "us-west-2"
        assert not boto3.client.called
        services = [c.args[0] for c in boto3.Session.return_value.client.call_args_list]
        assert services == ["bedrock-runtime", "sts"]
        assert client.credential_id == "user-1"
        assert isinstance(_probes[0], AIAwsCredentials)

    def test_without_credentials_the_chain_is_used(self) -> None:
        with _env(), patch("ai_api_unified.ai_bedrock_base.boto3") as boto3:
            AIFactory.get_ai_completions_client(
                completions_engine="bedrock", model_name="amazon.nova-lite-v1:0"
            )
        assert not boto3.Session.called
        assert boto3.client.called

    def test_titan_embeddings_use_the_session(self) -> None:
        with (
            _env(),
            patch("ai_api_unified.embeddings.ai_titan_embeddings.boto3") as boto3,
        ):
            AIFactory.get_ai_embedding_client(
                "titan",
                None,
                api_keys={"aws": DICT_AWS},
                credential_id="user-1",
            )
        assert _session_kwargs(boto3.Session)["aws_access_key_id"] == ACCESS_KEY_ID
        assert not boto3.client.called

    def test_nova_reel_reads_its_bucket_with_the_callers_credentials(self) -> None:
        with (
            _env(),
            patch("ai_api_unified.ai_bedrock_base.boto3") as boto3,
            # Nova Reel is retired; this test is about whose keys are used.
            patch("ai_api_unified.videos.ai_bedrock_videos.enforce_model_lifecycle"),
        ):
            AIFactory.get_ai_video_client(
                video_engine="nova-reel",
                api_keys={"aws": DICT_AWS},
                credential_id="user-1",
            )
        services = [c.args[0] for c in boto3.Session.return_value.client.call_args_list]
        assert "s3" in services
        assert not boto3.client.called

    def test_a_call_without_an_aws_entry_never_falls_back(self) -> None:
        with _env(), pytest.raises(AiProviderConfigurationError) as caught:
            AIFactory.get_ai_completions_client(
                completions_engine="bedrock",
                model_name="amazon.nova-lite-v1:0",
                api_keys={"openai": "user-openai-key"},
                credential_id="user-1",
            )
        assert "aws" in str(caught.value)


def test_probe_uses_the_callers_session() -> None:
    credentials = AIAwsCredentials.from_value(DICT_AWS)
    with patch("boto3.Session") as session, patch("boto3.client") as process_client:
        status, _ = ai_model_probes.probe_bedrock(
            "amazon.nova-lite-v1:0", None, api_key=credentials
        )
    assert status == AiModelCheckStatus.AVAILABLE
    assert session.call_args.kwargs["aws_access_key_id"] == ACCESS_KEY_ID
    assert not process_client.called


def test_a_bedrock_classifier_takes_the_callers_credentials() -> None:
    with _env(), patch("ai_api_unified.ai_bedrock_base.boto3") as boto3:
        classifier = AIFactory.get_ai_classifier_client(
            classifier_engine="bedrock",
            # A Bedrock model with structured output, which classification needs.
            model_name="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
            api_keys={"aws": DICT_AWS},
            credential_id="user-1",
        )
    assert _session_kwargs(boto3.Session)["aws_access_key_id"] == ACCESS_KEY_ID
    assert not boto3.client.called
    assert classifier is not None
