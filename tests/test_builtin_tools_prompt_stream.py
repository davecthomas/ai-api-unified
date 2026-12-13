# test_builtin_tools_prompt_stream.py
"""
Mocked tests for what a streamed prompt reports about its built-in tools
(AIPromptStream, AIAsyncPromptStream), on an engine, a fallback chain, and a
router, and for the built-in tool fields of the cost events.
"""

import asyncio
import logging
from collections.abc import Iterator
from decimal import Decimal
from typing import Any
from unittest.mock import patch

import pytest

from ai_api_unified import AIAsyncPromptStream, AIPromptStream
from ai_api_unified.ai_base import AICompletionsPromptParamsBase
from ai_api_unified.ai_provider_exceptions import (
    AiFallbackReason,
    AiProviderTurnPausedError,
)
from ai_api_unified.completions.ai_fallback_completions import (
    DEFAULT_FALLBACK_REASONS,
    AiFallbackCompletions,
    AIFallbackCandidate,
)
from ai_api_unified.middleware.observability import (
    COST_LOGGER_NAME,
    LoggerBackedObservabilityMiddleware,
)
from ai_api_unified.middleware.middleware_config import ObservabilitySettingsModel
from ai_api_unified.middleware.structured_logging import build_structured_extra
from tests.test_builtin_tools_anthropic import (
    LIST_FIRST,
    LIST_SECOND,
    _client,
    _events,
    _search_result,
    _text,
    _use,
)
from tests.test_model_router import _FakeClassifier, _router
from tests.test_request_cost import _err

PARAMS = AICompletionsPromptParamsBase(builtin_tools=["web_search"])
STR_URL: str = "https://example.com/a"


def _cited(str_text: str) -> dict[str, Any]:
    """A text block that cites one page."""
    return {
        **_text(str_text),
        "citations": [
            {
                "type": "web_search_result_location",
                "url": STR_URL,
                "title": "A",
                "cited_text": "a",
            }
        ],
    }


def _searching_client(*list_parts: Any) -> Any:
    """A Claude client whose streams are the given parts, in order."""
    client = _client()
    client.client.messages.create.side_effect = list(list_parts) or [
        iter(
            _events(
                [
                    _use("s1", "web_search", query="a"),
                    _search_result("s1"),
                    _cited("Hi."),
                ]
            )
        )
    ]
    return client


def _assert_reported(stream: Any) -> None:
    assert stream.builtin_tool_uses == {"web_search": 1}
    assert [source.url for source in stream.sources] == [STR_URL]
    assert [call.kind for call in stream.builtin_tool_calls] == ["web_search"]


def _assert_empty(stream: Any) -> None:
    assert stream.builtin_tool_uses == {}
    assert stream.sources == []
    assert stream.builtin_tool_calls == []


class TestPromptStream:
    def test_an_engine_reports_after_the_last_piece(self) -> None:
        stream = _searching_client().send_prompt_streaming("Hi", other_params=PARAMS)
        assert isinstance(stream, AIPromptStream)
        assert next(stream) == "Hi."
        _assert_empty(stream)
        assert list(stream) == []
        _assert_reported(stream)

    def test_the_async_twin_reports_too(self) -> None:
        async def _run() -> Any:
            stream = _searching_client().asend_prompt_streaming(
                "Hi", other_params=PARAMS
            )
            assert isinstance(stream, AIAsyncPromptStream)
            _assert_empty(stream)
            assert [piece async for piece in stream] == ["Hi."]
            return stream

        _assert_reported(asyncio.run(_run()))

    def test_a_chain_reports_the_model_that_answered(self) -> None:
        dict_candidates = {
            "primary_candidate": AIFallbackCandidate(
                engine="claude", model="a", base_url="https://a.test"
            ),
            "fallback_candidates": [
                AIFallbackCandidate(
                    engine="claude", model="b", base_url="https://b.test"
                )
            ],
        }
        chain = AiFallbackCompletions(
            primary=_searching_client(_err(AiFallbackReason.UNAVAILABLE)),
            client_builder=lambda candidate: _searching_client(),
            fallback_on=DEFAULT_FALLBACK_REASONS,
            **dict_candidates,
        )
        stream = chain.send_prompt_streaming("Hi", other_params=PARAMS)
        assert list(stream) == ["Hi."]
        _assert_reported(stream)

    def test_a_router_reports_the_tier_that_answered(self) -> None:
        router = _router(
            {"claude:e": _searching_client(), "claude:h": _searching_client()},
            classifier=_FakeClassifier("easy"),
        )
        stream = router.send_prompt_streaming("Hi", other_params=PARAMS)
        assert list(stream) == ["Hi."]
        _assert_reported(stream)

    def test_text_that_reached_the_caller_keeps_its_sources_on_an_error(self) -> None:
        client = _client()
        list_events = _events(
            [
                _use("s1", "web_search", query="a"),
                _search_result("s1"),
                _cited("Part."),
            ],
            "pause_turn",
        )
        client.client.messages.create.side_effect = lambda **_: iter(list_events)
        stream = client.send_prompt_streaming("Hi", other_params=PARAMS)
        with pytest.raises(AiProviderTurnPausedError):
            list(stream)
        assert [source.url for source in stream.sources] == [STR_URL]

    def test_a_prompt_sent_between_two_pieces_reports_for_itself(self) -> None:
        outer = _searching_client().send_prompt_streaming("Hi", other_params=PARAMS)
        next(outer)
        inner = _searching_client().send_prompt_streaming("Hi", other_params=PARAMS)
        assert list(inner) == ["Hi."]
        _assert_reported(inner)
        _assert_empty(outer)
        list(outer)
        _assert_reported(outer)

    def test_a_plain_prompt_has_nothing_to_report(self) -> None:
        client = _client()
        with patch.object(
            client, "_send_prompt_streaming_provider", return_value=iter(["a", "b"])
        ):
            stream = client.send_prompt_streaming("Hi")
        assert list(stream) == ["a", "b"]
        _assert_empty(stream)

    def test_stopping_early_closes_the_provider_stream(self) -> None:
        list_closed: list[bool] = []

        def _pieces() -> Iterator[str]:
            try:
                yield "a"
                yield "b"
            finally:
                list_closed.append(True)

        stream = AIPromptStream(_pieces())
        assert next(stream) == "a"
        stream.close()
        assert list_closed == [True]

        async def _first() -> None:
            pieces = AIAsyncPromptStream(_pieces)
            assert await pieces.__anext__() == "a"
            await pieces.aclose()

        asyncio.run(_first())
        assert list_closed == [True, True]


class _Records(logging.Handler):
    """Keeps each cost event's name and fields."""

    def __init__(self) -> None:
        super().__init__()
        self.events: list[tuple[str, dict[str, Any]]] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.events.append(record.args)  # type: ignore[arg-type]


@pytest.fixture
def cost_events() -> Iterator[list[tuple[str, dict[str, Any]]]]:
    handler = _Records()
    logger = logging.getLogger(COST_LOGGER_NAME)
    int_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    yield handler.events
    logger.removeHandler(handler)
    logger.setLevel(int_level)


def _metered_prompt(client: Any) -> None:
    """Streams one prompt with cost events on."""
    mw = LoggerBackedObservabilityMiddleware(ObservabilitySettingsModel(emit_cost=True))
    client._observability_middleware = mw
    with patch(
        "ai_api_unified.middleware.observability.get_observability_middleware",
        return_value=mw,
    ):
        list(client.send_prompt_streaming("Hi", other_params=PARAMS))


class TestCostEvents:
    def test_the_calls_of_a_resumed_turn_share_a_turn_id(self, cost_events) -> None:
        client = _searching_client(
            iter(_events(LIST_FIRST, "pause_turn")), iter(_events(LIST_SECOND))
        )
        _metered_prompt(client)
        list_calls = [f for name, f in cost_events if name == "ai_api_call_cost"]
        assert len(list_calls) == 2
        assert list_calls[0]["turn_id"] and (
            list_calls[0]["turn_id"] == list_calls[1]["turn_id"]
        )
        (request,) = [f for name, f in cost_events if name == "ai_api_request_cost"]
        assert [call["turn_id"] for call in request["calls"]] == [
            fields["turn_id"] for fields in list_calls
        ]

    def test_a_tool_with_no_price_is_named(self, cost_events) -> None:
        client = _searching_client(
            iter(_events([_use("s1", "web_search", query="a"), _search_result("s1")]))
        )
        with patch(
            "ai_api_unified.middleware.request_cost.builtin_tool_cost",
            return_value=(None, ("web_search",)),
        ):
            _metered_prompt(client)
        dict_events = dict(cost_events)
        call = dict_events["ai_api_call_cost"]
        assert call["builtin_tool_uses"] == {"web_search": 1}
        assert call["builtin_tool_usd"] is None
        assert call["builtin_tool_unpriced"] == ["web_search"]
        item = dict_events["ai_api_request_cost"]["calls"][0]
        assert item["builtin_tool_unpriced"] == ["web_search"]
        extra = build_structured_extra("ai_api_call_cost", call)
        assert ["web_search"] in extra.values()

    def test_a_priced_tool_is_not(self, cost_events) -> None:
        _metered_prompt(_searching_client())
        call = dict(cost_events)["ai_api_call_cost"]
        assert Decimal(call["builtin_tool_usd"]) == Decimal("0.01")
        assert call["builtin_tool_unpriced"] == []

    def test_other_calls_keep_their_fields(self, cost_events) -> None:
        _metered_prompt(_searching_client(iter(_events([_text("Hi.")]))))
        call = dict(cost_events)["ai_api_call_cost"]
        assert not [name for name in call if name.startswith("builtin_tool")]
