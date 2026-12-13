# test_conversation_streaming.py
"""
Mocked tests for send_conversation_streaming and asend_conversation_streaming:
the base template (gating, the one-piece default, the model-pin refusal),
Anthropic's native stream (text and thinking deltas, rebuilt tool calls and
thinking signatures, metering), thinking_text on blocking Anthropic turns,
and failover in fallback chains and the router before the first event.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator, Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest

from ai_api_unified import (
    AIBaseCompletions,
    AICompletionsCapabilitiesBase,
    AIConversationStreamEvent,
    AIFinishReason,
    AIRouterConfig,
    AIRouterTier,
    AITool,
    AITurnResult,
    AiFallbackCompletions,
    AiProviderRequestError,
    AiRouterCompletions,
)
from ai_api_unified.ai_provider_exceptions import (
    AiFallbackReason,
    AiProviderCapabilityUnsupportedError,
)
from ai_api_unified.completions.ai_fallback_completions import (
    DEFAULT_FALLBACK_REASONS,
    AIFallbackCandidate,
)

anthropic = pytest.importorskip("anthropic")

from ai_api_unified.completions.ai_anthropic_completions import (  # noqa: E402
    AiAnthropicCompletions,
)

MESSAGES: list[dict[str, Any]] = [{"role": "user", "content": "Weather in Paris?"}]


def _weather_tool() -> AITool:
    return AITool(
        name="get_weather",
        description="Current weather for a city.",
        input_schema={
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    )


def _collect(
    stream: Iterator[AIConversationStreamEvent],
) -> list[AIConversationStreamEvent]:
    return list(stream)


async def _acollect(
    stream: AsyncIterator[AIConversationStreamEvent],
) -> list[AIConversationStreamEvent]:
    return [event async for event in stream]


# ── Fakes ───────────────────────────────────────────────────────────────────


def _err(status: int = 503) -> AiProviderRequestError:
    return AiProviderRequestError(
        "fail", status_code=status, fallback_reason=AiFallbackReason.UNAVAILABLE
    )


class _TurnEngine(AIBaseCompletions):
    """Serves a blocking turn through the provider hook, or raises `fail`."""

    def __init__(
        self,
        name: str,
        *,
        fail: Exception | None = None,
        fail_mid_stream: bool = False,
        tool_use: bool = True,
    ) -> None:
        super().__init__(model=name)
        self.fail = fail
        self.fail_mid_stream = fail_mid_stream
        self.FALLBACK_ENGINE_FAMILY = "anthropic"
        self.calls: list[str] = []
        self._caps = AICompletionsCapabilitiesBase(
            context_window_length=1000,
            supports_streaming=True,
            supports_tool_use=tool_use,
            supports_structured_output=True,
            supports_async=True,
        )

    @property
    def capabilities(self) -> AICompletionsCapabilitiesBase:
        return self._caps

    @property
    def list_model_names(self) -> list[str]:
        return [str(self.model)]

    @property
    def max_context_tokens(self) -> int:
        return 1000

    def send_prompt(self, prompt: str, **kwargs: Any) -> str:
        return f"{self.model}:ok"

    def strict_schema_prompt(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def _send_conversation_provider(self, **kwargs: Any) -> AITurnResult:
        self.calls.append("turn")
        if self.fail is not None and not self.fail_mid_stream:
            raise self.fail
        return AITurnResult(
            text=f"{self.model}:turn",
            finish_reason=AIFinishReason.COMPLETE,
            raw_content=[{"type": "text", "text": f"{self.model}:turn"}],
        )

    def _send_conversation_streaming_provider(
        self, **kwargs: Any
    ) -> Iterator[AIConversationStreamEvent]:
        if not self.fail_mid_stream:
            yield from super()._send_conversation_streaming_provider(**kwargs)
            return
        self.calls.append("turn")
        yield AIConversationStreamEvent(text="partial")
        assert self.fail is not None
        raise self.fail


def _chain(*engines: _TurnEngine) -> AiFallbackCompletions:
    list_rest: list[_TurnEngine] = list(engines[1:])
    dict_by_label: dict[str, _TurnEngine] = {
        f"fake:{engine.model}": engine for engine in list_rest
    }
    return AiFallbackCompletions(
        primary=engines[0],
        primary_candidate=AIFallbackCandidate(
            engine="fake",
            model=str(engines[0].model),
            base_url=f"https://{engines[0].model}.test",
        ),
        fallback_candidates=[
            AIFallbackCandidate(
                engine="fake",
                model=str(engine.model),
                base_url=f"https://{engine.model}.test",
            )
            for engine in list_rest
        ],
        client_builder=Mock(side_effect=lambda c: dict_by_label[c.label]),
    )


def _router(engines: dict[str, _TurnEngine]) -> AiRouterCompletions:
    config = AIRouterConfig(
        tiers=[
            AIRouterTier(name="easy", models=["claude:e"]),  # type: ignore[call-arg]
            AIRouterTier(name="hard", models=["claude:h"]),  # type: ignore[call-arg]
        ],
    )
    return AiRouterCompletions(
        default_client=_TurnEngine("d"),
        config=config,
        classifier=None,
        client_builder=Mock(side_effect=lambda candidate: engines[candidate.label]),
        fallback_on=DEFAULT_FALLBACK_REASONS,
        cooldown=False,
    )


# ── Base template ───────────────────────────────────────────────────────────


class TestBaseTemplate:
    def test_default_sends_text_then_turn(self) -> None:
        events = _collect(_TurnEngine("m").send_conversation_streaming("s", MESSAGES))
        assert [e.text for e in events[:-1]] == ["m:turn"]
        assert events[-1].turn is not None
        assert events[-1].turn.text == "m:turn"
        assert events[-1].text is None

    def test_async_twin_yields_the_same_events(self) -> None:
        events = asyncio.run(
            _acollect(_TurnEngine("m").asend_conversation_streaming("s", MESSAGES))
        )
        assert events[0].text == "m:turn"
        assert events[-1].turn is not None and events[-1].turn.text == "m:turn"

    def test_model_pin_is_refused(self) -> None:
        with pytest.raises(ValueError, match="pins a model"):
            _TurnEngine("m").send_conversation_streaming(
                "s", MESSAGES, provider_options={"model": "claude:x"}
            )

    def test_cache_option_is_dropped(self) -> None:
        events = _collect(
            _TurnEngine("m").send_conversation_streaming(
                "s", MESSAGES, provider_options={"cache": "on"}
            )
        )
        assert events[-1].turn is not None

    def test_no_tool_use_capability_raises(self) -> None:
        with pytest.raises(AiProviderCapabilityUnsupportedError):
            _TurnEngine("m", tool_use=False).send_conversation_streaming("s", MESSAGES)

    def test_empty_messages_rejected(self) -> None:
        with pytest.raises(ValueError):
            _TurnEngine("m").send_conversation_streaming("s", [])


# ── Fallback chain and router ───────────────────────────────────────────────


class TestFailover:
    def test_chain_falls_over_before_the_first_event(self) -> None:
        primary = _TurnEngine("p", fail=_err())
        backup = _TurnEngine("b")
        events = _collect(
            _chain(primary, backup).send_conversation_streaming("s", MESSAGES)
        )
        turn = events[-1].turn
        assert turn is not None and turn.text == "b:turn"
        assert turn.provider_engine == "fake"
        assert turn.model_name == "b"
        assert primary.calls == ["turn"] and backup.calls == ["turn"]

    def test_chain_does_not_restart_after_the_first_event(self) -> None:
        primary = _TurnEngine("p", fail=_err(), fail_mid_stream=True)
        backup = _TurnEngine("b")
        stream = _chain(primary, backup).send_conversation_streaming("s", MESSAGES)
        assert next(stream).text == "partial"
        with pytest.raises(AiProviderRequestError):
            next(stream)
        assert backup.calls == []

    def test_router_streams_from_the_named_tier(self) -> None:
        engines = {"claude:e": _TurnEngine("e"), "claude:h": _TurnEngine("h")}
        events = _collect(
            _router(engines).send_conversation_streaming(
                "s", MESSAGES, provider_options={"route": "hard"}
            )
        )
        turn = events[-1].turn
        assert turn is not None and turn.text == "h:turn"
        assert turn.route_tier == "hard"
        assert engines["claude:e"].calls == []

    def test_router_escalates_before_the_first_event(self) -> None:
        engines = {
            "claude:e": _TurnEngine("e", fail=_err()),
            "claude:h": _TurnEngine("h"),
        }
        events = _collect(
            _router(engines).send_conversation_streaming(
                "s", MESSAGES, provider_options={"route": "easy"}
            )
        )
        turn = events[-1].turn
        assert turn is not None and turn.text == "h:turn"
        assert turn.route_tier == "hard"


# ── Anthropic native stream ─────────────────────────────────────────────────


def _anthropic_client() -> AiAnthropicCompletions:
    with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
        client = AiAnthropicCompletions(model="claude-opus-4-8")
    client.client = Mock()
    return client


def _ns(**kwargs: Any) -> SimpleNamespace:
    return SimpleNamespace(**kwargs)


def _tool_turn_events() -> list[SimpleNamespace]:
    return [
        _ns(
            type="message_start",
            message=_ns(
                usage=_ns(
                    input_tokens=20, cache_read_input_tokens=None, output_tokens=1
                )
            ),
        ),
        _ns(
            type="content_block_start",
            index=0,
            content_block=_ns(type="thinking", thinking="", signature=""),
        ),
        _ns(
            type="content_block_delta",
            index=0,
            delta=_ns(type="thinking_delta", thinking="Let me"),
        ),
        _ns(
            type="content_block_delta",
            index=0,
            delta=_ns(type="thinking_delta", thinking=" check."),
        ),
        _ns(
            type="content_block_delta",
            index=0,
            delta=_ns(type="signature_delta", signature="sig123"),
        ),
        _ns(type="content_block_stop", index=0),
        _ns(
            type="content_block_start", index=1, content_block=_ns(type="text", text="")
        ),
        _ns(
            type="content_block_delta",
            index=1,
            delta=_ns(type="text_delta", text="It is "),
        ),
        _ns(
            type="content_block_delta",
            index=1,
            delta=_ns(type="text_delta", text="sunny."),
        ),
        _ns(type="content_block_stop", index=1),
        _ns(
            type="content_block_start",
            index=2,
            content_block=_ns(
                type="tool_use", id="toolu_1", name="get_weather", input={}
            ),
        ),
        _ns(
            type="content_block_delta",
            index=2,
            delta=_ns(type="input_json_delta", partial_json='{"city": '),
        ),
        _ns(
            type="content_block_delta",
            index=2,
            delta=_ns(type="input_json_delta", partial_json='"Paris"}'),
        ),
        _ns(type="content_block_stop", index=2),
        _ns(
            type="message_delta",
            delta=_ns(stop_reason="tool_use"),
            usage=_ns(output_tokens=42),
        ),
        _ns(type="message_stop"),
    ]


class TestAnthropicStream:
    def test_streams_pieces_then_rebuilt_turn(self) -> None:
        client = _anthropic_client()
        client.client.messages.create.return_value = iter(_tool_turn_events())
        events = _collect(
            client.send_conversation_streaming("s", MESSAGES, tools=[_weather_tool()])
        )
        assert [(e.thinking, e.text) for e in events[:-1]] == [
            ("Let me", None),
            (" check.", None),
            (None, "It is "),
            (None, "sunny."),
        ]
        turn = events[-1].turn
        assert turn is not None
        assert turn.text == "It is sunny."
        assert turn.thinking_text == "Let me check."
        assert turn.finish_reason == AIFinishReason.TOOL_USE
        assert [(c.id, c.name, c.input) for c in turn.tool_calls] == [
            ("toolu_1", "get_weather", {"city": "Paris"})
        ]
        assert turn.raw_content[0] == {
            "type": "thinking",
            "thinking": "Let me check.",
            "signature": "sig123",
        }
        assert turn.raw_content[2]["input"] == {"city": "Paris"}
        assert turn.usage.input_tokens == 20
        assert turn.usage.output_tokens == 42
        assert turn.provider == "anthropic"
        kwargs = client.client.messages.create.call_args.kwargs
        assert kwargs["stream"] is True
        assert kwargs["tools"][0]["name"] == "get_weather"

    def test_async_stream(self) -> None:
        client = _anthropic_client()
        client.client.messages.create.return_value = iter(_tool_turn_events())
        events = asyncio.run(
            _acollect(
                client.asend_conversation_streaming(
                    "s", MESSAGES, tools=[_weather_tool()]
                )
            )
        )
        assert [e.text for e in events if e.text] == ["It is ", "sunny."]
        assert events[-1].turn is not None
        assert events[-1].turn.tool_calls[0].input == {"city": "Paris"}

    def test_a_tool_call_cut_off_by_max_tokens_is_refused(self) -> None:
        # The input stops mid-JSON and the turn ends on max_tokens: the
        # caller must never get get_weather with empty arguments.
        list_events = _tool_turn_events()
        # Event 11 carries '{"city": '; the rest of the input never comes.
        list_events[12] = _ns(type="content_block_stop", index=2)
        list_events[13] = _ns(
            type="message_delta",
            delta=_ns(stop_reason="max_tokens"),
            usage=_ns(output_tokens=42),
        )
        list_events[14] = _ns(type="message_stop")
        client = _anthropic_client()
        client.client.messages.create.return_value = iter(list_events[:15])
        events: list[Any] = []
        with pytest.raises(AiProviderRequestError) as raised:
            for event in client.send_conversation_streaming(
                "s", MESSAGES, tools=[_weather_tool()]
            ):
                events.append(event)
        assert "get_weather (toolu_1)" in str(raised.value)
        assert "max_response_tokens" in str(raised.value)
        assert raised.value.fallback_reason is None
        # The text already streamed; no turn was handed over.
        assert [e.text for e in events if e.text] == ["It is ", "sunny."]
        assert all(e.turn is None for e in events)

    @pytest.mark.parametrize("bool_input", [False, True])
    def test_a_refusal_before_a_tool_calls_input_is_refused(
        self, bool_input: bool
    ) -> None:
        # Without this the caller would run get_weather with no arguments.
        list_events = _tool_turn_events()
        if not bool_input:
            del list_events[11:13]
        list_events[-2].delta.stop_reason = "refusal"
        client = _anthropic_client()
        client.client.messages.create.return_value = iter(list_events)
        block = Mock(
            spec=["type", "id", "name", "input"], type="tool_use", id="toolu_1"
        )
        block.name = "get_weather"
        block.input = {"city": "Paris"} if bool_input else {}
        blocking_client = _anthropic_client()
        blocking_client.client.messages.create.return_value = Mock(
            content=[block],
            stop_reason="refusal",
            usage=Mock(input_tokens=5, output_tokens=3, cache_read_input_tokens=None),
        )
        list_calls: list[Any] = [
            lambda: _collect(
                client.send_conversation_streaming(
                    "s", MESSAGES, tools=[_weather_tool()]
                )
            )[-1].turn,
            lambda: blocking_client.send_conversation(
                "s", MESSAGES, tools=[_weather_tool()]
            ),
        ]
        for call in list_calls:
            if bool_input:
                turn = call()
                assert turn.finish_reason == AIFinishReason.REFUSAL
                assert turn.tool_calls[0].input == {"city": "Paris"}
                continue
            with pytest.raises(AiProviderRequestError, match="get_weather") as raised:
                call()
            assert "max_response_tokens" not in str(raised.value)

    def test_a_tool_call_with_malformed_input_is_refused(self) -> None:
        list_events = _tool_turn_events()
        list_events[12] = _ns(
            type="content_block_delta",
            index=2,
            delta=_ns(type="input_json_delta", partial_json='"Paris"]'),
        )
        client = _anthropic_client()
        client.client.messages.create.return_value = iter(list_events)
        with pytest.raises(AiProviderRequestError) as raised:
            _collect(
                client.send_conversation_streaming(
                    "s", MESSAGES, tools=[_weather_tool()]
                )
            )
        assert "stop_reason 'tool_use'" in str(raised.value)

    def test_open_error_is_typed(self) -> None:
        client = _anthropic_client()
        client.client.messages.create.side_effect = anthropic.APIConnectionError(
            request=Mock()
        )
        with pytest.raises(AiProviderRequestError):
            _collect(client.send_conversation_streaming("s", MESSAGES))

    def test_blocking_turn_carries_thinking_text(self) -> None:
        client = _anthropic_client()
        client.client.messages.create.return_value = Mock(
            content=[
                Mock(
                    spec=["type", "thinking", "signature"],
                    type="thinking",
                    thinking="Reasoning.",
                    signature="s1",
                ),
                Mock(spec=["type", "text"], type="text", text="Answer."),
            ],
            stop_reason="end_turn",
            usage=Mock(input_tokens=5, output_tokens=3, cache_read_input_tokens=None),
        )
        turn = client.send_conversation("s", MESSAGES)
        assert turn.text == "Answer."
        assert turn.thinking_text == "Reasoning."
        assert turn.raw_content[0] == {
            "type": "thinking",
            "thinking": "Reasoning.",
            "signature": "s1",
        }


def test_a_claude_stream_cut_off_before_message_stop_is_refused() -> None:
    # The connection drops after the text: no message_stop, so no turn.
    client = _anthropic_client()
    client.client.messages.create.return_value = iter(_tool_turn_events()[:10])
    events: list[Any] = []
    with pytest.raises(AiProviderRequestError, match="message_stop"):
        for event in client.send_conversation_streaming(
            "s", MESSAGES, tools=[_weather_tool()]
        ):
            events.append(event)
    assert [e.text for e in events if e.text] == ["It is ", "sunny."]
    assert all(e.turn is None for e in events)


def test_chain_stream_raises_the_first_failure_when_the_sibling_rejects_history() -> (
    None
):
    # A Messages-shaped history binds the call to one family. The sibling's
    # 400 rejecting it must not hide the 503 that moved the call.
    first = _err(503)
    rejection = AiProviderRequestError(
        "rejected", status_code=400, fallback_reason=None
    )
    history: list[dict[str, Any]] = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": [{"type": "text", "text": "x"}]},
        {"role": "user", "content": "more"},
    ]
    chain = _chain(_TurnEngine("p", fail=first), _TurnEngine("s", fail=rejection))
    with pytest.raises(AiProviderRequestError) as raised:
        _collect(chain.send_conversation_streaming("s", history))
    assert raised.value is first
    assert raised.value.__cause__ is rejection


def test_chain_stream_tags_each_try_with_its_chain_position() -> None:
    from ai_api_unified.completions.ai_fallback_completions import (
        TAG_CANDIDATE_INDEX,
    )
    from ai_api_unified.middleware.observability_runtime import (
        get_observability_context,
    )

    seen: list[str | None] = []

    class _Tagged(_TurnEngine):
        def _send_conversation_provider(self, **kwargs: Any) -> AITurnResult:
            seen.append(get_observability_context().tags.get(TAG_CANDIDATE_INDEX))
            return super()._send_conversation_provider(**kwargs)

    chain = _chain(_Tagged("p", fail=_err()), _Tagged("b"))
    _collect(chain.send_conversation_streaming("s", MESSAGES))
    assert seen == ["0", "1"]
    assert TAG_CANDIDATE_INDEX not in get_observability_context().tags


def test_a_streamed_chain_checks_the_input_once() -> None:
    # Before, each candidate re-ran the checks (and paid for them again).
    from ai_api_unified.middleware import guardrails as gr

    calls: list[str] = []

    def _run_checks(op: str, direction: str, *args: Any, **kwargs: Any) -> list:
        calls.append(direction)
        return []

    with (
        patch.object(gr, "guardrails_enabled", lambda: True),
        patch.object(gr, "run_checks", _run_checks),
    ):
        events = _collect(
            _chain(
                _TurnEngine("p", fail=_err()), _TurnEngine("b")
            ).send_conversation_streaming("s", MESSAGES)
        )
    assert events[-1].turn is not None and events[-1].turn.model_name == "b"
    assert calls.count(gr.DIRECTION_INPUT) == 1


def test_a_streamed_router_checks_the_input_before_routing() -> None:
    from ai_api_unified.middleware import guardrails as gr

    order: list[str] = []

    def _run_checks(op: str, direction: str, *args: Any, **kwargs: Any) -> list:
        order.append(f"check:{direction}")
        return []

    router = _router({"claude:e": _TurnEngine("e"), "claude:h": _TurnEngine("h")})
    real_select = router._select

    def _select(*args: Any, **kwargs: Any) -> Any:
        order.append("route")
        return real_select(*args, **kwargs)

    with (
        patch.object(gr, "guardrails_enabled", lambda: True),
        patch.object(gr, "run_checks", _run_checks),
        patch.object(router, "_select", _select),
    ):
        _collect(router.send_conversation_streaming("s", MESSAGES))
    assert order[:2] == [f"check:{gr.DIRECTION_INPUT}", "route"]
    assert order.count(f"check:{gr.DIRECTION_INPUT}") == 1
