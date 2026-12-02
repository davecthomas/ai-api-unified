# test_azure_openai_nonmock.py
"""
Live Azure OpenAI test. Skipped unless AZURE_OPENAI_ENDPOINT, a key or
Entra ID auth, and AZURE_OPENAI_TEST_DEPLOYMENT are set.
"""

import os

import pytest

pytest.importorskip("openai")

pytestmark = pytest.mark.nonmock

DEPLOYMENT: str = os.environ.get("AZURE_OPENAI_TEST_DEPLOYMENT", "")


@pytest.mark.skipif(
    not (os.environ.get("AZURE_OPENAI_ENDPOINT") and DEPLOYMENT),
    reason="AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_TEST_DEPLOYMENT are not set",
)
def test_live_send_prompt() -> None:
    from ai_api_unified.ai_factory import AIFactory

    client = AIFactory.get_ai_completions_client(
        completions_engine="azure-openai", model_name=DEPLOYMENT
    )
    text: str = client.send_prompt(
        "Reply with the single word: ready.", max_response_tokens=64
    )
    assert "ready" in text.lower()
