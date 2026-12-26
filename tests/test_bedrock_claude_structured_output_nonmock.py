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

from typing import Any

import pytest

from ai_api_unified import AIFactory, AiProviderRequestError
from ai_api_unified.engine_models import TUPLE_BEDROCK_COMPLETIONS_MODELS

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
def _require_aws_credentials() -> None:
    try:
        import boto3

        boto3.client("sts", region_name="us-east-1").get_caller_identity()
    except Exception as exception:  # noqa: BLE001 - any credential failure skips
        pytest.skip(f"Skipping: no usable AWS credentials ({type(exception).__name__})")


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
            # AWS can take about 90 seconds to prepare a new schema.
            request_timeout_seconds=180.0,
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
