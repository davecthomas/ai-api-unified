# ruff: noqa: E402

# test_openai_storage_and_cache_writes.py
"""
Tests for what OpenAI keeps of a call and what its prompt cache costs.

Covers store=False on every request path, the generated image that has to be
replayed as content because of it, the system prompt's place from GPT-6.2 on,
and cache writes from the response through to the price.
"""

import asyncio
import os
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest

pytest.importorskip("openai")

from ai_api_unified import request_cost_scope
from ai_api_unified.ai_base import AIStructuredPrompt
from ai_api_unified.completions.ai_openai_completions import AiOpenAICompletions
from ai_api_unified.completions.ai_openai_responses_completions import (
    AiOpenAIResponsesCompletions,
)
from ai_api_unified.completions.ai_openai_responses_tools import (
    STR_REPLAYED_IMAGE,
    AIToolAdapterOpenAIResponses,
    appends_instructions,
)
from ai_api_unified.middleware.observability_runtime import (
    AiApiCallResultSummaryModel,
)
from ai_api_unified.middleware.request_cost import (
    AIRequestCostLineItem,
    compute_call_cost,
)
from ai_api_unified.pricing.pricing_registry import get_model_pricing

MESSAGES: list[dict[str, Any]] = [{"role": "user", "content": "Weather in Paris?"}]
DICT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"name": {"type": "string"}},
    "required": ["name"],
}


class _Person(AIStructuredPrompt):
    name: str | None = None

    @staticmethod
    def get_prompt(input_text: str = "") -> str:
        return input_text


class _Sent(BaseException):
    """Ends a call once its request is captured, past every retry handler."""


def _client(
    cls: type, model: str = "gpt-6.2-sol", base_url: str | None = None
) -> tuple[Any, Mock]:
    """A client, and the mocked call that receives each of its requests."""
    with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
        client: Any = cls(model=model)
    if base_url is not None:
        client.base_url = base_url
    client.client = Mock()
    client.client.with_options.return_value = client.client
    # Normal return with the client and the request it makes.
    return client, (
        client.client.responses.create
        if cls is AiOpenAIResponsesCompletions
        else client.client.chat.completions.create
    )


def _request(client: Any, create: Mock, callable_call: Any) -> dict[str, Any]:
    """Sends one call and returns the keyword arguments OpenAI would get."""
    create.side_effect = _Sent()
    with pytest.raises(_Sent):
        callable_call(client)
    return create.call_args.kwargs


DICT_CALLS: dict[str, Any] = {
    "send_prompt": lambda client: client.send_prompt("hi", system_prompt="s"),
    "send_prompt_streaming": lambda client: list(client.send_prompt_streaming("hi")),
    "strict_schema_prompt": lambda client: client.strict_schema_prompt("hi", _Person),
    "send_conversation": lambda client: client.send_conversation("s", MESSAGES),
    "send_conversation_streaming": lambda client: list(
        client.send_conversation_streaming("s", MESSAGES)
    ),
    "send_structured_output": lambda client: client.send_structured_output(
        "hi", response_schema=DICT_SCHEMA, system_prompt="s"
    ),
}
DICT_ASYNC_CALLS: dict[str, Any] = {
    "asend_prompt": lambda client: client.asend_prompt("hi", system_prompt="s"),
    "asend_conversation": lambda client: client.asend_conversation("s", MESSAGES),
    "asend_structured_output": lambda client: client.asend_structured_output(
        "hi", response_schema=DICT_SCHEMA, system_prompt="s"
    ),
}
TUPLE_ENGINES: tuple[type, ...] = (AiOpenAICompletions, AiOpenAIResponsesCompletions)


@pytest.mark.parametrize("cls", TUPLE_ENGINES)
class TestNothingIsStored:
    @pytest.mark.parametrize("str_call", list(DICT_CALLS))
    def test_every_call_opts_out(self, cls: type, str_call: str) -> None:
        client, create = _client(cls)
        assert _request(client, create, DICT_CALLS[str_call])["store"] is False

    @pytest.mark.parametrize("str_call", list(DICT_ASYNC_CALLS))
    def test_every_async_call_opts_out(self, cls: type, str_call: str) -> None:
        client, _ = _client(cls)
        async_create = AsyncMock(side_effect=_Sent())
        async_client = Mock()
        async_client.with_options.return_value = async_client
        async_client.responses.create = async_create
        async_client.chat.completions.create = async_create
        client._async_client = async_client
        with pytest.raises(_Sent):
            asyncio.run(DICT_ASYNC_CALLS[str_call](client))
        assert async_create.call_args.kwargs["store"] is False

    @pytest.mark.parametrize("str_call", list(DICT_CALLS))
    def test_a_compatible_server_is_not_sent_the_field(
        self, cls: type, str_call: str
    ) -> None:
        client, create = _client(cls, base_url="https://llm.example.com/v1")
        assert "store" not in _request(client, create, DICT_CALLS[str_call])

    def test_the_caller_can_ask_openai_to_keep_it(self, cls: type) -> None:
        for callable_call in (
            lambda client: client.send_conversation(
                "s", MESSAGES, provider_options={"store": True}
            ),
            lambda client: client.send_structured_output(
                "hi", response_schema=DICT_SCHEMA, provider_options={"store": True}
            ),
        ):
            client, create = _client(cls)
            assert _request(client, create, callable_call)["store"] is True


def _image_call(**fields: Any) -> dict[str, Any]:
    return {"type": "image_generation_call", "id": "ig_1", "result": "QUJD", **fields}


class TestGeneratedImageReplay:
    """OpenAI finds a replayed image by id, and an unstored one has none."""

    def test_an_image_goes_back_as_content(self) -> None:
        client, create = _client(AiOpenAIResponsesCompletions)
        list_messages: list[Any] = [
            *MESSAGES,
            _image_call(output_format="webp"),
            {"role": "user", "content": "What color is it?"},
        ]
        kwargs = _request(
            client, create, lambda c: c.send_conversation("s", list_messages)
        )
        assert kwargs["input"][2] == {
            "role": "user",
            "content": [
                {"type": "input_text", "text": STR_REPLAYED_IMAGE},
                {"type": "input_image", "image_url": "data:image/webp;base64,QUJD"},
            ],
        }
        assert kwargs["input"][3] == list_messages[2]
        # The caller's history is not edited.
        assert list_messages[1] == _image_call(output_format="webp")

    def test_storing_this_turn_does_not_mean_the_last_one_was(self) -> None:
        # The turn that made the image may have run with the default.
        client, create = _client(AiOpenAIResponsesCompletions)
        kwargs = _request(
            client,
            create,
            lambda c: c.send_conversation(
                "s",
                [*MESSAGES, _image_call(), _image_call(result=None)],
                provider_options={"store": True},
            ),
        )
        assert _image_call() not in kwargs["input"]
        assert kwargs["input"][2]["content"][1]["type"] == "input_image"
        # With no bytes to send, its id is the only way back.
        assert kwargs["input"][3] == _image_call(result=None)

    def test_another_server_gets_the_history_as_it_is(self) -> None:
        client, create = _client(
            AiOpenAIResponsesCompletions, base_url="https://llm.example.com/v1"
        )
        kwargs = _request(
            client, create, lambda c: c.send_conversation("s", [_image_call()])
        )
        assert _image_call() in kwargs["input"]

    @pytest.mark.parametrize("result", [None, ""])
    def test_a_call_that_made_no_image_is_left_out(self, result: Any) -> None:
        dict_request: dict[str, Any] = {
            "store": False,
            "input": [*MESSAGES, SimpleNamespace(**_image_call(result=result))],
        }
        AIToolAdapterOpenAIResponses.keep_unstored_images(dict_request)
        assert dict_request["input"] == MESSAGES

    def test_a_plain_text_input_is_untouched(self) -> None:
        dict_request: dict[str, Any] = {"store": False, "input": "hi"}
        AIToolAdapterOpenAIResponses.keep_unstored_images(dict_request)
        assert dict_request == {"store": False, "input": "hi"}


class TestSystemPromptPlacement:
    @pytest.mark.parametrize(
        ("str_model", "bool_appends"),
        [
            ("gpt-6.2-sol", True),
            ("gpt-6.2-astra", True),
            ("gpt-6.3-astra", True),
            ("gpt-7", True),
            ("gpt-6.1-sol", False),
            ("gpt-6-luna", False),
            ("gpt-5.6-sol", False),
            ("gpt-4o-mini", False),
            ("o4-mini", False),
        ],
    )
    def test_which_models_append_instructions(
        self, str_model: str, bool_appends: bool
    ) -> None:
        assert appends_instructions(str_model) is bool_appends

    @pytest.mark.parametrize(
        "str_call", ["send_prompt", "send_conversation", "send_structured_output"]
    )
    def test_it_is_the_first_message_from_gpt_6_2(self, str_call: str) -> None:
        client, create = _client(AiOpenAIResponsesCompletions)
        kwargs = _request(client, create, DICT_CALLS[str_call])
        assert "instructions" not in kwargs
        assert [item["role"] for item in kwargs["input"]] == ["developer", "user"]
        assert kwargs["input"][0]["content"] == "s"

    def test_earlier_models_keep_instructions(self) -> None:
        client, create = _client(AiOpenAIResponsesCompletions, "gpt-6.1-sol")
        kwargs = _request(client, create, DICT_CALLS["send_prompt"])
        assert (kwargs["instructions"], kwargs["input"]) == ("s", "hi")


# ── Cache writes ────────────────────────────────────────────────────────────


def _details(**fields: Any) -> Any:
    return SimpleNamespace(
        usage=SimpleNamespace(input_tokens_details=SimpleNamespace(**fields))
    )


class TestCacheWriteCounts:
    @pytest.mark.parametrize(
        ("response", "tuple_expected"),
        [
            (_details(cached_tokens=0, cache_write_tokens=40), (40, None)),
            (
                _details(
                    cache_write_tokens=100,
                    cache_write_tokens_details={
                        "ttl_30m_tokens": 30,
                        "ttl_12h_tokens": 70,
                    },
                ),
                (30, 70),
            ),
            # Models before GPT-5.6, and compatible servers, report none.
            (_details(cached_tokens=0), (None, None)),
            (SimpleNamespace(usage=None), (None, None)),
            (Mock(), (None, None)),
        ],
    )
    def test_responses(
        self, response: Any, tuple_expected: tuple[int | None, int | None]
    ) -> None:
        dict_writes = AiOpenAIResponsesCompletions._responses_cache_writes(response)
        assert (
            dict_writes["provider_cache_write_30m_tokens"],
            dict_writes["provider_cache_write_12h_tokens"],
        ) == tuple_expected

    def test_chat(self) -> None:
        completion = SimpleNamespace(
            usage=SimpleNamespace(
                prompt_tokens_details=SimpleNamespace(cache_write_tokens=40)
            )
        )
        extract = AiOpenAICompletions._extract_openai_cache_write_tokens
        assert extract(completion) == 40
        assert extract(SimpleNamespace(usage=None)) is None
        assert extract(Mock()) is None


class TestCacheWriteCost:
    @staticmethod
    def _cost(str_model: str, **counts: int) -> Decimal:
        cost = compute_call_cost(
            get_model_pricing("openai", str_model),
            AiApiCallResultSummaryModel(
                provider_elapsed_ms=1.0,
                provider_prompt_tokens=1_000_000,
                provider_completion_tokens=0,
                **counts,
            ),
        )
        assert cost is not None
        return cost

    def test_a_written_token_is_billed_once_at_the_write_rate(self) -> None:
        decimal_plain: Decimal = self._cost("gpt-6-luna")
        assert decimal_plain == Decimal("0.10")
        assert self._cost(
            "gpt-6-luna", provider_cache_write_30m_tokens=1_000_000
        ) == decimal_plain * Decimal("1.25")
        assert self._cost(
            "gpt-6-luna", provider_cache_write_12h_tokens=1_000_000
        ) == decimal_plain * Decimal("2.5")

    @pytest.mark.parametrize(
        "str_field", ["cache_write_30m_tokens", "cache_write_12h_tokens"]
    )
    def test_writes_alone_are_a_charge(self, str_field: str) -> None:
        pricing = get_model_pricing("openai", "gpt-6-luna")
        assert pricing is not None
        assert compute_call_cost(
            pricing,
            AiApiCallResultSummaryModel(
                provider_elapsed_ms=1.0, **{f"provider_{str_field}": 1_000}
            ),
        )
        # An unpriced model's call still counts as billed.
        item = AIRequestCostLineItem(
            call_id="c",
            role="primary",
            provider="openai",
            provider_engine="openai",
            operation="send_prompt",
            model="m",
            outcome="ok",
            **{str_field: 1_000},
        )
        assert item.billed

    def test_a_turn_is_reported_with_its_writes(self) -> None:
        client, create = _client(AiOpenAIResponsesCompletions)
        create.return_value = Mock(
            output=[],
            output_text="Sunny.",
            status="completed",
            usage=SimpleNamespace(
                input_tokens=10_000,
                output_tokens=100,
                total_tokens=10_100,
                input_tokens_details=SimpleNamespace(
                    cached_tokens=2_000, cache_write_tokens=6_000
                ),
                output_tokens_details=SimpleNamespace(reasoning_tokens=0),
            ),
        )
        with request_cost_scope("unit") as scope:
            turn = client.send_conversation("s", MESSAGES)
        assert turn.usage.cache_write_30m_tokens == 6_000
        assert scope.report is not None
        item = scope.report.calls[0]
        assert item.cache_write_30m_tokens == 6_000
        pricing = get_model_pricing("openai", "gpt-6.2-sol")
        assert pricing is not None and pricing.token_rates is not None
        rates = pricing.token_rates
        assert rates.cached_input_per_1m is not None
        # 2,000 uncached, 2,000 read, 6,000 written, 100 answered.
        decimal_expected: Decimal = (
            2_000 * rates.input_per_1m
            + 2_000 * rates.cached_input_per_1m
            + 6_000 * rates.input_per_1m * Decimal("1.25")
            + 100 * rates.output_per_1m
        ) / 1_000_000
        assert item.usd_cost == decimal_expected
        assert turn.cost is not None and turn.cost.total_usd == decimal_expected
