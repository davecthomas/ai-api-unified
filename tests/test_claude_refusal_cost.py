# tests/test_claude_refusal_cost.py
"""
The cost recorded for a request Claude's safety classifiers declined follows
the published rule on every path: a refusal partway through the answer is
billed, and one before any output is billed only in some categories. No
provider is reached.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

pytest.importorskip("anthropic")
pytest.importorskip("boto3")

import httpx  # noqa: E402
from anthropic import APIConnectionError  # noqa: E402
from botocore.exceptions import EndpointConnectionError  # noqa: E402

from ai_api_unified import (  # noqa: E402
    AIFinishReason,
    AIStructuredPrompt,
    get_model_pricing,
)
from ai_api_unified.ai_base import AICompletionsPromptParamsBase  # noqa: E402
from ai_api_unified.ai_provider_exceptions import (  # noqa: E402
    AiProviderRefusalError,
    AiProviderRequestError,
)
from ai_api_unified.completions.ai_anthropic_completions import (  # noqa: E402
    AiAnthropicCompletions,
)
from ai_api_unified.middleware.observability_runtime import (  # noqa: E402
    AiApiCallResultSummaryModel,
)
from tests.test_anthropic_completions import (  # noqa: E402
    _build_client as _build_anthropic,
)
from tests.test_bedrock_claude_strict_schema import (  # noqa: E402
    _build_client as _build_bedrock,
)

CLAUDE_MODEL: str = "claude-opus-5"
BEDROCK_MODEL: str = "us.anthropic.claude-opus-5"
INT_INPUT: int = 1_000
INT_OUTPUT: int = 40
PARTIAL: str = "Half an ans"
MESSAGES: list[dict[str, Any]] = [{"role": "user", "content": "x"}]

# (category, whether Claude had started answering, whether it is billed)
REFUSALS: list[Any] = [
    pytest.param("cyber", True, True, id="partway-cyber"),
    pytest.param(None, True, True, id="partway-no-category"),
    pytest.param("bio", False, True, id="before-bio"),
    pytest.param("frontier_llm", False, True, id="before-frontier_llm"),
    pytest.param("reasoning_extraction", False, True, id="before-reasoning"),
    pytest.param("cyber", False, False, id="before-cyber"),
    pytest.param("cryptanalysis", False, False, id="before-cryptanalysis"),
    pytest.param("general_harms", False, False, id="before-general_harms"),
    pytest.param(None, False, False, id="before-no-category"),
    # A category added after this release is never recorded as free.
    pytest.param("new_category", False, True, id="before-unknown"),
]


class _Answer(AIStructuredPrompt):
    answer: str = ""

    @staticmethod
    def get_prompt(**kwargs: Any) -> str:
        return "x"


def _cost(str_provider: str, str_model: str, bool_output: bool) -> Decimal:
    """What the registry says the refused request costs when it is billed."""
    rates = get_model_pricing(str_provider, str_model).token_rates
    return (
        INT_INPUT * rates.input_per_1m
        + (INT_OUTPUT if bool_output else 0) * rates.output_per_1m
    ) / 1_000_000


def _assert_recorded(client: Any, usd_expected: Decimal | None) -> None:
    """The record has one call: billed at that cost, or not billed at all."""
    report = client.last_request_cost
    assert len(report.calls) == 1
    # Never "billed at an unknown cost": the rule always gives an answer.
    assert report.unpriced_calls == 0
    if usd_expected is None:
        assert report.billed_calls == 0 and report.total_usd == 0
        assert report.calls[0].usd_cost is None
    else:
        assert report.billed_calls == 1 and report.total_usd == usd_expected


# ── The Claude engine ───────────────────────────────────────────────────────


def _message(str_category: str | None, bool_output: bool) -> SimpleNamespace:
    """A refused Messages response."""
    return SimpleNamespace(
        id="msg_1",
        model=CLAUDE_MODEL,
        container=None,
        content=(
            [SimpleNamespace(type="text", text=PARTIAL, citations=None)]
            if bool_output
            else []
        ),
        stop_reason="refusal",
        stop_details=SimpleNamespace(
            type="refusal", category=str_category, explanation=None
        ),
        usage=SimpleNamespace(
            input_tokens=INT_INPUT,
            output_tokens=INT_OUTPUT if bool_output else 0,
            cache_read_input_tokens=None,
        ),
    )


def _events(message: SimpleNamespace) -> list[SimpleNamespace]:
    """The stream the same refusal arrives as."""
    list_events: list[SimpleNamespace] = [
        SimpleNamespace(
            type="message_start",
            message=SimpleNamespace(
                id=message.id,
                model=message.model,
                usage=SimpleNamespace(
                    input_tokens=INT_INPUT,
                    cache_read_input_tokens=None,
                    output_tokens=1,
                ),
            ),
        )
    ]
    if message.content:
        list_events += [
            SimpleNamespace(
                type="content_block_start",
                index=0,
                content_block=SimpleNamespace(type="text", text=""),
            ),
            SimpleNamespace(
                type="content_block_delta",
                index=0,
                delta=SimpleNamespace(type="text_delta", text=PARTIAL),
            ),
            SimpleNamespace(type="content_block_stop", index=0),
        ]
    return [
        *list_events,
        SimpleNamespace(
            type="message_delta",
            delta=SimpleNamespace(
                stop_reason="refusal", stop_details=message.stop_details
            ),
            usage=SimpleNamespace(output_tokens=message.usage.output_tokens),
        ),
        SimpleNamespace(type="message_stop"),
    ]


async def _aiter(list_events: list[Any]) -> AsyncIterator[Any]:
    # Loop over the events, as the SDK's async stream does.
    for event in list_events:
        yield event


def _anthropic(message: SimpleNamespace, *, stream: bool) -> AiAnthropicCompletions:
    """A Claude client whose next answer is that refusal."""
    client = _build_anthropic(CLAUDE_MODEL)
    client.client.with_options.return_value = client.client
    client.client.messages.create.return_value = (
        iter(_events(message)) if stream else message
    )
    async_client = Mock()
    async_client.with_options.return_value = async_client
    async_client.messages.create = AsyncMock(
        return_value=_aiter(_events(message)) if stream else message
    )
    client._async_client = async_client
    return client


def _raises(callable_call: Callable[[Any], Any]) -> Callable[[Any], None]:
    """A path that raises AiProviderRefusalError for a refusal."""

    def _run(client: Any) -> None:
        with pytest.raises(AiProviderRefusalError):
            callable_call(client)

    return _run


# Above this output limit the engine streams a structured call internally.
INT_STREAMED_LIMIT: int = AiAnthropicCompletions.NONSTREAMING_MAX_TOKENS_THRESHOLD + 1

# (whether the answer arrives as a stream, the call)
ANTHROPIC_PATHS: dict[str, tuple[bool, Callable[[Any], Any]]] = {
    "send_prompt": (False, _raises(lambda c: c.send_prompt("x"))),
    "asend_prompt": (False, _raises(lambda c: asyncio.run(c.asend_prompt("x")))),
    "strict_schema_prompt": (
        False,
        _raises(lambda c: c.strict_schema_prompt("x", _Answer)),
    ),
    "send_prompt_builtin_tools": (
        False,
        _raises(
            lambda c: c.send_prompt(
                "x",
                other_params=AICompletionsPromptParamsBase(
                    builtin_tools=["web_search"]
                ),
            )
        ),
    ),
    "send_structured_output": (
        False,
        lambda c: c.send_structured_output("x", response_model=_Answer),
    ),
    "send_structured_output_streamed": (
        True,
        lambda c: c.send_structured_output(
            "x", response_model=_Answer, max_response_tokens=INT_STREAMED_LIMIT
        ),
    ),
    "asend_structured_output": (
        False,
        lambda c: asyncio.run(c.asend_structured_output("x", response_model=_Answer)),
    ),
    "asend_structured_output_streamed": (
        True,
        lambda c: asyncio.run(
            c.asend_structured_output(
                "x", response_model=_Answer, max_response_tokens=INT_STREAMED_LIMIT
            )
        ),
    ),
    "send_conversation": (False, lambda c: c.send_conversation("s", MESSAGES)),
    "asend_conversation": (
        False,
        lambda c: asyncio.run(c.asend_conversation("s", MESSAGES)),
    ),
    "send_conversation_streaming": (
        True,
        lambda c: list(c.send_conversation_streaming("s", MESSAGES)),
    ),
    "send_prompt_streaming": (True, lambda c: list(c.send_prompt_streaming("x"))),
}


@pytest.mark.parametrize("str_path", list(ANTHROPIC_PATHS))
@pytest.mark.parametrize(("str_category", "bool_output", "bool_billed"), REFUSALS)
def test_a_claude_refusal_costs_what_anthropic_bills(
    str_path: str, str_category: str | None, bool_output: bool, bool_billed: bool
) -> None:
    bool_stream, callable_call = ANTHROPIC_PATHS[str_path]
    client = _anthropic(_message(str_category, bool_output), stream=bool_stream)
    callable_call(client)
    _assert_recorded(
        client,
        _cost("anthropic", CLAUDE_MODEL, bool_output) if bool_billed else None,
    )


WEB_SEARCH: AICompletionsPromptParamsBase = AICompletionsPromptParamsBase(
    builtin_tools=["web_search"]
)

# (whether the answer arrives as a stream, a call that raises on a refusal)
RAISING_PATHS: dict[str, tuple[bool, Callable[[Any], Any]]] = {
    "send_prompt": (False, lambda c: c.send_prompt("x")),
    "asend_prompt": (False, lambda c: asyncio.run(c.asend_prompt("x"))),
    "strict_schema_prompt": (False, lambda c: c.strict_schema_prompt("x", _Answer)),
    "send_prompt_builtin_tools": (
        False,
        lambda c: c.send_prompt("x", other_params=WEB_SEARCH),
    ),
    "asend_prompt_builtin_tools": (
        False,
        lambda c: asyncio.run(c.asend_prompt("x", other_params=WEB_SEARCH)),
    ),
    "send_prompt_streaming_builtin_tools": (
        True,
        lambda c: list(c.send_prompt_streaming("x", other_params=WEB_SEARCH)),
    ),
}


@pytest.mark.parametrize("str_path", list(RAISING_PATHS))
@pytest.mark.parametrize(("str_category", "bool_output", "bool_billed"), REFUSALS)
def test_a_refusal_error_has_the_tokens_the_provider_bills(
    str_path: str, str_category: str | None, bool_output: bool, bool_billed: bool
) -> None:
    bool_stream, callable_call = RAISING_PATHS[str_path]
    client = _anthropic(_message(str_category, bool_output), stream=bool_stream)
    with pytest.raises(AiProviderRefusalError) as caught:
        callable_call(client)
    if bool_billed:
        assert caught.value.usage.input_tokens == INT_INPUT
    else:
        assert caught.value.usage is None


@pytest.mark.parametrize(
    ("str_category", "int_billed"), [("cyber", INT_INPUT), ("bio", 2 * INT_INPUT)]
)
def test_a_resumed_turn_that_ends_in_a_refusal_has_only_its_billed_tokens(
    str_category: str, int_billed: int
) -> None:
    paused = _message(None, True)
    paused.stop_reason, paused.stop_details = "pause_turn", None
    client = _anthropic(paused, stream=False)
    client.client.messages.create.side_effect = [paused, _message(str_category, False)]
    with pytest.raises(AiProviderRefusalError) as caught:
        client.send_prompt("x", other_params=WEB_SEARCH)
    assert caught.value.usage.input_tokens == int_billed


def test_an_unbilled_refusal_still_reports_its_tokens_to_the_caller() -> None:
    client = _anthropic(_message("cyber", False), stream=False)
    turn = client.send_conversation("s", MESSAGES)
    assert turn.finish_reason == AIFinishReason.REFUSAL
    assert turn.usage.input_tokens == INT_INPUT


def test_an_unbilled_refusal_keeps_its_tokens_in_the_call_event() -> None:
    client = _anthropic(_message("cyber", False), stream=False)
    list_summaries: list[AiApiCallResultSummaryModel] = []
    build = client._build_completions_observability_result_summary

    def _spy(**kwargs: Any) -> AiApiCallResultSummaryModel:
        list_summaries.append(build(**kwargs))
        return list_summaries[-1]

    client._build_completions_observability_result_summary = _spy
    client.send_conversation("s", MESSAGES)
    (summary,) = list_summaries
    assert summary.input_token_count == INT_INPUT
    assert summary.uncharged and summary.provider_prompt_tokens is None


# (an opened block, the pieces that follow it, whether Claude had output)
OPENED_BLOCKS: list[Any] = [
    pytest.param({"type": "text", "text": ""}, [], False, id="empty-text"),
    pytest.param(
        {"type": "text", "text": ""},
        [{"type": "text_delta", "text": ""}],
        False,
        id="empty-text-delta",
    ),
    # Reasoning the caller is not shown arrives with no text.
    pytest.param(
        {"type": "thinking", "thinking": "", "signature": ""},
        [{"type": "thinking_delta", "thinking": ""}],
        True,
        id="hidden-reasoning",
    ),
]


@pytest.mark.parametrize(
    "str_path", [name for name, (stream, _) in ANTHROPIC_PATHS.items() if stream]
)
@pytest.mark.parametrize(("dict_block", "list_deltas", "bool_output"), OPENED_BLOCKS)
def test_an_empty_streamed_text_block_is_not_output(
    str_path: str,
    dict_block: dict[str, Any],
    list_deltas: list[dict[str, Any]],
    bool_output: bool,
) -> None:
    message = _message("cyber", False)
    first, *list_rest = _events(message)
    list_events = [
        first,
        SimpleNamespace(
            type="content_block_start",
            index=0,
            content_block=SimpleNamespace(**dict_block),
        ),
        *[
            SimpleNamespace(
                type="content_block_delta", index=0, delta=SimpleNamespace(**dict_delta)
            )
            for dict_delta in list_deltas
        ],
        SimpleNamespace(type="content_block_stop", index=0),
        *list_rest,
    ]
    client = _anthropic(message, stream=True)
    client.client.messages.create.return_value = iter(list_events)
    client._async_client.messages.create = AsyncMock(return_value=_aiter(list_events))
    ANTHROPIC_PATHS[str_path][1](client)
    _assert_recorded(
        client, _cost("anthropic", CLAUDE_MODEL, False) if bool_output else None
    )


@pytest.mark.parametrize(("dict_block", "list_deltas", "bool_output"), OPENED_BLOCKS)
def test_an_empty_text_block_is_not_output(
    dict_block: dict[str, Any], list_deltas: list[dict[str, Any]], bool_output: bool
) -> None:
    message = _message("cyber", False)
    message.content = [SimpleNamespace(**dict_block)]
    client = _anthropic(message, stream=False)
    client.send_conversation("s", MESSAGES)
    _assert_recorded(
        client, _cost("anthropic", CLAUDE_MODEL, False) if bool_output else None
    )


# ── Claude batches ──────────────────────────────────────────────────────────

BATCH_SHARE: Decimal = Decimal("0.5")


def _batched(str_custom_id: str, message: SimpleNamespace) -> SimpleNamespace:
    """One refused request in a batch: its result type is "succeeded"."""
    return SimpleNamespace(
        custom_id=str_custom_id,
        result=SimpleNamespace(type="succeeded", message=message),
    )


@pytest.mark.parametrize(("str_category", "bool_output", "bool_billed"), REFUSALS)
def test_a_refused_batch_request_costs_what_anthropic_bills(
    str_category: str | None, bool_output: bool, bool_billed: bool
) -> None:
    client = _build_anthropic(CLAUDE_MODEL)
    client.client.messages.batches.results.return_value = iter(
        [_batched("a", _message(str_category, bool_output))]
    )
    (item,) = client.get_batch_results("msgbatch_1")
    assert item.uncharged is not bool_billed
    assert item.provider_prompt_tokens == INT_INPUT
    _assert_recorded(
        client,
        (
            _cost("anthropic", CLAUDE_MODEL, bool_output) * BATCH_SHARE
            if bool_billed
            else None
        ),
    )


def test_an_unbilled_batch_refusal_adds_nothing_to_the_answered_ones() -> None:
    client = _build_anthropic(CLAUDE_MODEL)
    answered = _message(None, True)
    answered.stop_reason, answered.stop_details = "end_turn", None
    client.client.messages.batches.results.return_value = iter(
        [_batched("a", answered), _batched("b", _message("cyber", False))]
    )
    list_items = client.get_batch_results("msgbatch_1")
    assert [item.uncharged for item in list_items] == [False, True]
    _assert_recorded(client, _cost("anthropic", CLAUDE_MODEL, True) * BATCH_SHARE)


# ── Claude on Bedrock ───────────────────────────────────────────────────────


def _converse(str_category: str | None, bool_output: bool) -> dict[str, Any]:
    """A refused Converse response: AWS names the stop reason its own way."""
    return {
        "output": {
            "message": {
                "role": "assistant",
                "content": [{"text": PARTIAL}] if bool_output else [],
            }
        },
        "stopReason": "content_filtered",
        "additionalModelResponseFields": {
            "stop_details": {
                "type": "refusal",
                "category": str_category,
                "explanation": None,
            }
        },
        "usage": {
            "inputTokens": INT_INPUT,
            "outputTokens": INT_OUTPUT if bool_output else 0,
            "totalTokens": INT_INPUT + (INT_OUTPUT if bool_output else 0),
        },
    }


def _converse_stream(dict_response: dict[str, Any]) -> dict[str, Any]:
    """The stream the same refusal arrives as."""
    list_deltas: list[dict[str, Any]] = [
        {"contentBlockDelta": {"contentBlockIndex": 0, "delta": dict_block}}
        for dict_block in dict_response["output"]["message"]["content"]
    ]
    return {
        "stream": iter(
            [
                *list_deltas,
                {
                    "messageStop": {
                        "stopReason": dict_response["stopReason"],
                        "additionalModelResponseFields": dict_response[
                            "additionalModelResponseFields"
                        ],
                    }
                },
                {"metadata": {"usage": dict_response["usage"]}},
            ]
        )
    }


def _bedrock(dict_response: dict[str, Any], str_model: str = BEDROCK_MODEL) -> Any:
    """A Bedrock client whose next answer is that refusal."""
    client = _build_bedrock(str_model, "")
    client.client.converse.return_value = dict_response
    client.client.converse_stream.side_effect = lambda **_: _converse_stream(
        dict_response
    )
    return client


def _fails(callable_call: Callable[[Any], Any]) -> Callable[[Any], None]:
    """A path that raises for an answer with no usable text."""

    def _run(client: Any) -> None:
        with pytest.raises(RuntimeError):
            callable_call(client)

    return _run


BEDROCK_PATHS: dict[str, Callable[[Any], Any]] = {
    "send_prompt": lambda c: c.send_prompt("x"),
    "strict_schema_prompt": _fails(lambda c: c.strict_schema_prompt("x", _Answer)),
    "send_structured_output": lambda c: c.send_structured_output(
        "x", response_model=_Answer
    ),
    "send_conversation": lambda c: c.send_conversation("s", MESSAGES),
    "send_conversation_streaming": lambda c: list(
        c.send_conversation_streaming("s", MESSAGES)
    ),
    "send_prompt_streaming": lambda c: list(c.send_prompt_streaming("x")),
}


@pytest.mark.parametrize("str_path", list(BEDROCK_PATHS))
@pytest.mark.parametrize(("str_category", "bool_output", "bool_billed"), REFUSALS)
def test_a_bedrock_claude_refusal_costs_what_aws_bills(
    str_path: str, str_category: str | None, bool_output: bool, bool_billed: bool
) -> None:
    client = _bedrock(_converse(str_category, bool_output))
    BEDROCK_PATHS[str_path](client)
    _assert_recorded(
        client,
        _cost("bedrock", BEDROCK_MODEL, bool_output) if bool_billed else None,
    )


@pytest.mark.parametrize(
    "str_path", ["send_prompt_streaming", "send_conversation_streaming"]
)
@pytest.mark.parametrize(
    ("dict_delta", "bool_output"),
    [
        pytest.param({"text": ""}, False, id="empty-text"),
        pytest.param({}, False, id="nothing"),
        pytest.param({"reasoningContent": {"text": ""}}, False, id="empty-reasoning"),
        # Reasoning the caller is not shown arrives as a signature alone.
        pytest.param(
            {"reasoningContent": {"signature": "sig"}}, True, id="hidden-reasoning"
        ),
        pytest.param({"reasoningContent": {"text": "Hm."}}, True, id="reasoning"),
    ],
)
def test_an_empty_bedrock_text_delta_is_not_output(
    str_path: str, dict_delta: dict[str, Any], bool_output: bool
) -> None:
    dict_response = _converse("cyber", False)
    client = _bedrock(dict_response)

    def _open(**_: Any) -> dict[str, Any]:
        event = {"contentBlockDelta": {"contentBlockIndex": 0, "delta": dict_delta}}
        return {
            "stream": iter([event, *_converse_stream(dict_response)["stream"]]),
        }

    client.client.converse_stream.side_effect = _open
    BEDROCK_PATHS[str_path](client)
    _assert_recorded(
        client, _cost("bedrock", BEDROCK_MODEL, False) if bool_output else None
    )


def test_an_empty_bedrock_text_block_is_not_output() -> None:
    dict_response = _converse("cyber", False)
    dict_response["output"]["message"]["content"] = [{"text": ""}]
    client = _bedrock(dict_response)
    client.send_conversation("s", MESSAGES)
    _assert_recorded(client, None)


def _drop_bedrock_stream(client: Any, dict_response: dict[str, Any]) -> None:
    """The whole answer arrives, then the connection is lost."""

    def _dropped() -> Any:
        yield from _converse_stream(dict_response)["stream"]
        raise EndpointConnectionError(endpoint_url="https://bedrock.test")

    client.client.converse_stream.side_effect = lambda **_: {"stream": _dropped()}


@pytest.mark.parametrize(
    ("str_category", "bool_billed"), [("cyber", False), ("bio", True)]
)
def test_a_connection_lost_after_a_refusal_costs_what_aws_bills(
    str_category: str, bool_billed: bool
) -> None:
    dict_response = _converse(str_category, False)
    client = _bedrock(dict_response)
    _drop_bedrock_stream(client, dict_response)
    with pytest.raises(AiProviderRequestError):
        list(client.send_conversation_streaming("s", MESSAGES))
    _assert_recorded(
        client, _cost("bedrock", BEDROCK_MODEL, False) if bool_billed else None
    )


# Of Claude's streams, only Bedrock's conversation stream prices a call whose
# connection drops. If another starts to, a free refusal must stay free.
def test_a_free_refusal_stays_free_when_a_bedrock_prompt_stream_drops() -> None:
    dict_response = _converse("cyber", False)
    client = _bedrock(dict_response)
    _drop_bedrock_stream(client, dict_response)
    with pytest.raises(Exception):
        BEDROCK_PATHS["send_prompt_streaming"](client)
    _assert_recorded(client, None)


@pytest.mark.parametrize(
    "str_path", ["send_conversation_streaming", "send_prompt_streaming"]
)
def test_a_free_refusal_stays_free_when_a_claude_stream_drops(str_path: str) -> None:
    message = _message("cyber", False)
    client = _anthropic(message, stream=True)

    def _dropped() -> Any:
        # Everything but message_stop arrives.
        yield from _events(message)[:-1]
        raise APIConnectionError(request=httpx.Request("POST", "https://api.test"))

    client.client.messages.create.return_value = _dropped()
    with pytest.raises(Exception):
        ANTHROPIC_PATHS[str_path][1](client)
    _assert_recorded(client, None)


def _request(client: Any) -> dict[str, Any]:
    """The request the last call sent, streamed or not."""
    call = client.client.converse.call_args or client.client.converse_stream.call_args
    return call.kwargs


@pytest.mark.parametrize("str_path", list(BEDROCK_PATHS))
def test_bedrock_asks_claude_for_the_refusal_category(str_path: str) -> None:
    client = _bedrock(_converse("cyber", False))
    BEDROCK_PATHS[str_path](client)
    assert _request(client)["additionalModelResponseFieldPaths"] == ["/stop_details"]


def test_a_callers_own_response_paths_are_kept() -> None:
    client = _bedrock(_converse("cyber", False))
    client.send_conversation(
        "s",
        MESSAGES,
        provider_options={"additionalModelResponseFieldPaths": ["/stop_sequence"]},
    )
    assert _request(client)["additionalModelResponseFieldPaths"] == [
        "/stop_sequence",
        "/stop_details",
    ]


@pytest.mark.parametrize("bool_stream", [False, True])
def test_a_full_list_of_response_paths_is_sent_as_it_is(bool_stream: bool) -> None:
    # Bedrock refuses an eleventh path, so the category stays unknown and the
    # refusal is billed, never recorded as free.
    list_paths = [f"/field_{int_at}" for int_at in range(10)]
    dict_response = _converse("cyber", False)
    dict_response["additionalModelResponseFields"] = None
    client = _bedrock(dict_response)
    dict_options = {"additionalModelResponseFieldPaths": list_paths}
    if bool_stream:
        list(
            client.send_conversation_streaming(
                "s", MESSAGES, provider_options=dict_options
            )
        )
    else:
        client.send_conversation("s", MESSAGES, provider_options=dict_options)
    assert _request(client)["additionalModelResponseFieldPaths"] == list_paths
    _assert_recorded(client, _cost("bedrock", BEDROCK_MODEL, False))


def test_another_vendors_model_on_bedrock_is_left_as_it_was() -> None:
    # The rule is Anthropic's: a filtered Nova answer stays billed.
    str_model: str = "amazon.nova-lite-v1:0"
    client = _bedrock(_converse(None, False), str_model)
    client.send_conversation("s", MESSAGES)
    assert "additionalModelResponseFieldPaths" not in _request(client)
    _assert_recorded(client, _cost("bedrock", str_model, False))


def test_a_guardrail_stop_is_not_a_claude_refusal() -> None:
    dict_response = _converse(None, False)
    dict_response["stopReason"] = "guardrail_intervened"
    client = _bedrock(dict_response)
    client.send_conversation("s", MESSAGES)
    _assert_recorded(client, _cost("bedrock", BEDROCK_MODEL, False))
