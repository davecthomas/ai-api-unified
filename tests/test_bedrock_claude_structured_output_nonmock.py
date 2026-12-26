# tests/test_bedrock_claude_structured_output_nonmock.py
"""
Live structured output on each Claude model on Amazon Bedrock.

The library sends the schema in Converse outputConfig and the thinking level in
additionalModelRequestFields.output_config, so this confirms that AWS accepts
the two together on every model.

Run with AWS credentials that can call the models:

    poetry run pytest -m nonmock tests/test_bedrock_claude_structured_output_nonmock.py -q -s
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any

import pytest

from ai_api_unified import AIFactory, AiProviderRequestError
from ai_api_unified.engine_models import TUPLE_BEDROCK_COMPLETIONS_MODELS
from tests.conftest import DICT_DUMMY_AWS_CREDENTIALS

pytestmark = pytest.mark.nonmock

LIST_CLAUDE_MODELS: list[str] = [
    str_model for str_model in TUPLE_BEDROCK_COMPLETIONS_MODELS if "claude" in str_model
]
SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
}


@pytest.fixture(scope="module", autouse=True)
def _real_aws_credentials() -> Iterator[None]:
    """
    Lets boto3 find real credentials, and skips when there are none.

    Without AWS_PROFILE, conftest.py fills in placeholder keys, which hide a
    default profile or a role, and pairs real access keys with a placeholder
    session token. This takes the placeholders out while these tests run.
    """
    boto3 = pytest.importorskip("boto3")
    with pytest.MonkeyPatch.context() as monkeypatch:
        for str_name, str_placeholder in DICT_DUMMY_AWS_CREDENTIALS.items():
            if str_name != "AWS_DEFAULT_REGION" and (
                os.environ.get(str_name) == str_placeholder
            ):
                monkeypatch.delenv(str_name)
        # An earlier test may have built the shared session on placeholders.
        monkeypatch.setattr(boto3, "DEFAULT_SESSION", None)
        try:
            boto3.client("sts", region_name="us-east-1").get_caller_identity()
        except Exception as exception:  # noqa: BLE001 - any credential failure skips
            pytest.skip(
                f"Skipping: no usable AWS credentials ({type(exception).__name__})"
            )
        yield


@pytest.mark.parametrize("str_level", ["low", "high"])
@pytest.mark.parametrize("str_model", LIST_CLAUDE_MODELS)
def test_bedrock_returns_json_that_matches_the_schema(
    str_model: str, str_level: str
) -> None:
    client = AIFactory.get_ai_completions_client(
        completions_engine="bedrock", model_name=str_model, thinking=str_level
    )
    try:
        result = client.send_structured_output(
            "What is the capital of France?",
            response_schema=SCHEMA,
            max_response_tokens=4096,
        )
    except AiProviderRequestError as exception:
        if (
            exception.fallback_reason is not None
            and exception.fallback_reason.value
            in (
                "quota_exhausted",
                "auth_rejected",
            )
        ):
            pytest.skip(f"Skipping: account cannot call {str_model} ({exception})")
        raise
    print(f"\n  {str_model} {str_level}: {result.data} {client.last_thinking}")
    assert result.data is not None and "paris" in result.data["city"].lower()
