# tests/test_discarded_answers_billed.py
"""
strict_schema_prompt bills the answers it could not use: one cut off at the
token limit, one that is not the JSON it asked for, and each one a retry
replaced. No provider is reached.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest

pytest.importorskip("openai")
pytest.importorskip("anthropic")
pytest.importorskip("boto3")
pytest.importorskip("google.genai")

from ai_api_unified import (  # noqa: E402
    AIStructuredPrompt,
    StructuredResponseTokenLimitError,
    get_model_pricing,
)
from ai_api_unified.completions.ai_google_gemini_completions import (  # noqa: E402
    GoogleGeminiCompletions,
)
from ai_api_unified.completions.ai_openai_completions import (  # noqa: E402
    AiOpenAICompletions,
)
from ai_api_unified.completions.ai_openai_responses_completions import (  # noqa: E402
    AiOpenAIResponsesCompletions,
)
from tests.test_anthropic_completions import (  # noqa: E402
    _build_client as _build_anthropic,
    _text_response,
)
from tests.test_bedrock_claude_strict_schema import (  # noqa: E402
    _build_client as _build_bedrock,
)
from tests.test_openai_storage_and_cache_writes import (  # noqa: E402
    _client as _build_openai,
)
from tests.test_request_cost import TestRouter as _RouterTests  # noqa: E402

INT_INPUT: int = 1_000
INT_OUTPUT: int = 500
CUT_OFF: str = '{"city": "Par'
NOT_JSON: str = "Paris, I think."
GOOD: str = json.dumps({"city": "Paris"})


class _Capital(AIStructuredPrompt):
    city: str

    @staticmethod
    def get_prompt(input_text: str = "") -> str:
        return input_text


def _openai(*answers: str, truncated: bool = False) -> Any:
    client, create = _build_openai(AiOpenAICompletions, "gpt-5.4")
    create.side_effect = [
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="length" if truncated else "stop",
                    message=SimpleNamespace(function_call=None, content=str_answer),
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=INT_INPUT,
                completion_tokens=INT_OUTPUT,
                total_tokens=INT_INPUT + INT_OUTPUT,
                prompt_tokens_details=None,
            ),
        )
        for str_answer in answers
    ]
    return client


def _responses(*answers: str, truncated: bool = False) -> Any:
    client, create = _build_openai(AiOpenAIResponsesCompletions, "gpt-5.4")
    create.side_effect = [
        SimpleNamespace(
            output_text=str_answer,
            status="incomplete" if truncated else "completed",
            usage=SimpleNamespace(
                input_tokens=INT_INPUT,
                output_tokens=INT_OUTPUT,
                total_tokens=INT_INPUT + INT_OUTPUT,
                input_tokens_details=None,
            ),
        )
        for str_answer in answers
    ]
    return client


def _anthropic(*answers: str, truncated: bool = False) -> Any:
    client = _build_anthropic("claude-opus-4-8")
    client.client.messages.create.side_effect = [
        _text_response(
            str_answer,
            stop_reason="max_tokens" if truncated else "end_turn",
            input_tokens=INT_INPUT,
            output_tokens=INT_OUTPUT,
        )
        for str_answer in answers
    ]
    return client


def _gemini(*answers: str, truncated: bool = False) -> Any:
    with patch.object(
        GoogleGeminiCompletions,
        "_initialize_client",
        lambda self: setattr(self, "client", Mock()),
    ):
        client = GoogleGeminiCompletions(model="gemini-2.5-flash-lite")
    client.client.models.generate_content.side_effect = [
        SimpleNamespace(
            text=str_answer,
            candidates=[
                SimpleNamespace(finish_reason="MAX_TOKENS" if truncated else "STOP")
            ],
            usage_metadata=SimpleNamespace(
                prompt_token_count=INT_INPUT,
                candidates_token_count=INT_OUTPUT,
                thoughts_token_count=None,
                total_token_count=INT_INPUT + INT_OUTPUT,
                cached_content_token_count=None,
            ),
        )
        for str_answer in answers
    ]
    return client


def _bedrock(*answers: str, truncated: bool = False) -> Any:
    client = _build_bedrock("amazon.nova-lite-v1:0", "")
    client.backoff_delays = [0.0] * len(answers)
    client.client.converse.side_effect = [
        {
            "output": {
                "message": {"role": "assistant", "content": [{"text": str_answer}]}
            },
            "stopReason": "max_tokens" if truncated else "end_turn",
            "usage": {
                "inputTokens": INT_INPUT,
                "outputTokens": INT_OUTPUT,
                "totalTokens": INT_INPUT + INT_OUTPUT,
            },
        }
        for str_answer in answers
    ]
    return client


DICT_ENGINES: dict[str, tuple[Callable[..., Any], str, str]] = {
    "openai": (_openai, "openai", "gpt-5.4"),
    "openai-responses": (_responses, "openai", "gpt-5.4"),
    "claude": (_anthropic, "anthropic", "claude-opus-4-8"),
    "google-gemini": (_gemini, "google", "gemini-2.5-flash-lite"),
    "bedrock": (_bedrock, "bedrock", "amazon.nova-lite-v1:0"),
}


def _price_of_one(str_engine: str) -> Decimal:
    _, str_provider, str_model = DICT_ENGINES[str_engine]
    pricing = get_model_pricing(str_provider, str_model)
    assert pricing is not None
    return pricing.compute_token_cost(input_tokens=INT_INPUT, output_tokens=INT_OUTPUT)


@pytest.fixture(autouse=True)
def _no_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "ai_api_unified.completions.ai_openai_completions.time.sleep", lambda _: None
    )


@pytest.mark.parametrize("str_engine", list(DICT_ENGINES))
class TestOneDiscardedAnswer:
    def _assert_billed(self, client: Any, str_engine: str, error: Any) -> None:
        assert error.usage.input_tokens == INT_INPUT
        assert error.usage.output_tokens == INT_OUTPUT
        report = client.last_request_cost
        assert report.status == "error"
        assert report.billed_calls == 1 and report.failed_calls == 1
        assert report.unpriced_calls == 0
        assert report.total_usd == report.wasted_usd == _price_of_one(str_engine)

    def test_an_answer_cut_off_at_the_token_limit(self, str_engine: str) -> None:
        client = DICT_ENGINES[str_engine][0](CUT_OFF, truncated=True)
        # The Responses engine reports the cut-off answer as invalid JSON.
        cls_error: type[Exception] = (
            ValueError
            if str_engine == "openai-responses"
            else StructuredResponseTokenLimitError
        )
        with pytest.raises(cls_error) as caught:
            client.strict_schema_prompt("Capital of France?", _Capital)
        self._assert_billed(client, str_engine, caught.value)

    def test_an_answer_that_does_not_fit_the_model(self, str_engine: str) -> None:
        client = DICT_ENGINES[str_engine][0]('{"town": "Paris"}')
        with pytest.raises((ValueError, RuntimeError)) as caught:
            client.strict_schema_prompt("Capital of France?", _Capital)
        self._assert_billed(client, str_engine, caught.value)


@pytest.mark.parametrize("str_engine", ["openai", "bedrock"])
class TestRetriedAnswers:
    """These two engines ask again when an answer is not JSON."""

    def test_every_discarded_answer_is_billed(self, str_engine: str) -> None:
        client = DICT_ENGINES[str_engine][0](NOT_JSON, NOT_JSON, NOT_JSON)
        with pytest.raises(RuntimeError):
            client.strict_schema_prompt("Capital of France?", _Capital)
        report = client.last_request_cost
        assert report.total_usd == 3 * _price_of_one(str_engine)
        (item,) = report.calls
        assert item.input_tokens == 3 * INT_INPUT

    def test_a_good_answer_does_not_hide_the_discarded_one(
        self, str_engine: str
    ) -> None:
        client = DICT_ENGINES[str_engine][0](NOT_JSON, GOOD)
        answer = client.strict_schema_prompt("Capital of France?", _Capital)
        assert answer.city == "Paris"
        report = client.last_request_cost
        assert report.status == "ok" and report.unpriced_calls == 0
        assert report.total_usd == 2 * _price_of_one(str_engine)


@pytest.mark.parametrize("bool_truncated", [False, True])
def test_a_router_keeps_the_record_of_the_call_it_hands_over(
    bool_truncated: bool,
) -> None:
    router, _ = _RouterTests()._example_router()
    router._default_client = _openai(
        CUT_OFF if bool_truncated else GOOD, truncated=bool_truncated
    )
    try:
        router.strict_schema_prompt("Capital of France?", _Capital)
    except StructuredResponseTokenLimitError:
        assert bool_truncated
    report = router.last_request_cost
    assert report is not None
    assert report.status == ("error" if bool_truncated else "ok")
    assert report.total_usd == _price_of_one("openai")


def test_a_cut_off_answer_with_no_usage_is_billed_and_unpriced() -> None:
    client = _anthropic(CUT_OFF, truncated=True)
    (response,) = client.client.messages.create.side_effect
    response.usage = None
    client.client.messages.create.side_effect = [response]
    with pytest.raises(StructuredResponseTokenLimitError):
        client.strict_schema_prompt("Capital of France?", _Capital)
    report = client.last_request_cost
    assert report.billed_calls == 1 and report.unpriced_calls == 1


def test_a_request_that_was_never_answered_is_not_billed() -> None:
    client = _anthropic()
    client.client.messages.create.side_effect = RuntimeError("down")
    with pytest.raises(RuntimeError):
        client.strict_schema_prompt("Capital of France?", _Capital)
    assert client.last_request_cost.billed_calls == 0
