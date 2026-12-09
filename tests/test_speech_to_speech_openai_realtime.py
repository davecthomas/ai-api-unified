"""
Mocked tests for the OpenAI Realtime speech-to-speech engine: capabilities,
the session.update it sends, event mapping, interruption, response
sequencing, errors, and cost. A fake connection stands in for the WebSocket.
"""

from __future__ import annotations

import asyncio
import base64
import math
from array import array
from decimal import Decimal
from typing import Any

import pytest

pytest.importorskip("openai")

from ai_api_unified import AIFactory  # noqa: E402
from ai_api_unified.ai_base import AIProviderOrgInfoBase, AITool  # noqa: E402
from ai_api_unified.ai_provider_exceptions import (  # noqa: E402
    AiFallbackReason,
    AiProviderRequestError,
)
from ai_api_unified.pricing.pricing_registry import (  # noqa: E402
    PROVIDER_OPENAI,
    get_model_info,
)
from ai_api_unified.speech_to_speech import (  # noqa: E402
    AISpeechAudioFormat,
    AISpeechAudioOutputEvent,
    AISpeechEvent,
    AISpeechHistoryMessage,
    AISpeechInterruptedEvent,
    AISpeechSessionConfig,
    AISpeechToolCallEvent,
    AISpeechTranscriptEvent,
    AISpeechTurnEndEvent,
    AISpeechUsageEvent,
    AISpeechUserSpeechStartedEvent,
)
from ai_api_unified.speech_to_speech.ai_openai_speech_to_speech import (  # noqa: E402
    AIOpenAIRealtimeSession,
    AIOpenAIRealtimeSpeechToSpeech,
    build_openai_realtime_history_items,
    build_openai_realtime_session_update,
    map_openai_realtime_exception,
)

MODEL: str = "gpt-realtime-2.1"
SESSION_CREATED: dict[str, Any] = {"type": "session.created", "session": {}}


class FakeConnection:
    """Records sent events and replays queued server events."""

    def __init__(self, list_events: list[dict[str, Any]]) -> None:
        self.list_sent: list[dict[str, Any]] = []
        self.queue: asyncio.Queue[dict[str, Any] | BaseException] = asyncio.Queue()
        for dict_event in list_events:
            self.queue.put_nowait(dict_event)
        self.bool_closed: bool = False
        # What the provider answers to session.update, ahead of the queue.
        self.dict_session_update_reply: dict[str, Any] = {"type": "session.updated"}
        self.list_replies: list[dict[str, Any]] = []
        # Event types whose send fails, as a dropped socket would.
        self.set_failing_types: set[str] = set()

    async def send(self, dict_event: dict[str, Any]) -> None:
        if self.bool_closed:
            raise ConnectionClosedOK("closed")
        if dict_event["type"] in self.set_failing_types:
            raise OSError("socket write failed")
        self.list_sent.append(dict_event)
        if dict_event["type"] == "session.update":
            self.list_replies.append(self.dict_session_update_reply)

    async def recv(self) -> dict[str, Any]:
        if self.list_replies:
            return self.list_replies.pop(0)
        item = await self.queue.get()
        if isinstance(item, BaseException):
            raise item
        return item

    async def close(self) -> None:
        self.bool_closed = True
        self.queue.put_nowait(ConnectionClosedOK("closed"))

    def push(self, dict_event: dict[str, Any]) -> None:
        self.queue.put_nowait(dict_event)

    def sent_types(self) -> list[str]:
        return [str(event["type"]) for event in self.list_sent]


class ConnectionClosed(Exception):
    """Stands in for websockets.exceptions.ConnectionClosed."""


class ConnectionClosedOK(ConnectionClosed):
    """Stands in for websockets.exceptions.ConnectionClosedOK."""


class ConnectionClosedError(ConnectionClosed):
    """Stands in for websockets.exceptions.ConnectionClosedError."""


class FakeManager:
    def __init__(self, connection: FakeConnection) -> None:
        self.connection = connection

    async def enter(self) -> FakeConnection:
        return self.connection


def _client(
    connection: FakeConnection, model: str = MODEL
) -> AIOpenAIRealtimeSpeechToSpeech:
    client = AIOpenAIRealtimeSpeechToSpeech(model=model, api_key="test-key")
    # A known (empty) organization, so recording a session makes no request.
    client._org_info_cache = AIProviderOrgInfoBase()  # type: ignore[attr-defined]
    client.async_client.realtime.connect = (  # type: ignore[method-assign]
        lambda **kwargs: FakeManager(connection)
    )
    return client


def _run(coroutine: Any) -> Any:
    return asyncio.run(coroutine)


def _pcm(int_rate: int, float_seconds: float) -> bytes:
    return array(
        "h",
        [
            int(4000 * math.sin(2 * math.pi * 440 * index / int_rate))
            for index in range(int(int_rate * float_seconds))
        ],
    ).tobytes()


def _b64(pcm: bytes) -> str:
    return base64.b64encode(pcm).decode("ascii")


async def _collect(session: Any) -> list[AISpeechEvent]:
    return [event async for event in session.events()]


def _function_call(str_arguments: str, str_status: str = "completed") -> dict[str, Any]:
    return {
        "type": "function_call",
        "status": str_status,
        "call_id": "c1",
        "name": "get_time",
        "arguments": str_arguments,
    }


RESPONSE_USAGE: dict[str, Any] = {
    "input_tokens": 61,
    "output_tokens": 78,
    "input_token_details": {
        "audio_tokens": 40,
        "text_tokens": 21,
        "image_tokens": 0,
        "cached_tokens": 10,
        "cached_tokens_details": {
            "audio_tokens": 0,
            "text_tokens": 10,
            "image_tokens": 0,
        },
    },
    "output_token_details": {"audio_tokens": 51, "text_tokens": 27},
}


# ── Capabilities ────────────────────────────────────────────────────────────


class TestCapabilities:
    def test_default_model_and_catalog(self) -> None:
        client = AIOpenAIRealtimeSpeechToSpeech(api_key="test-key")
        assert client.model == MODEL
        assert client.list_model_names() == [
            "gpt-realtime-2.1",
            "gpt-realtime-2.1-mini",
            "gpt-realtime-2",
            "gpt-realtime-1.5",
            "gpt-realtime",
        ]

    def test_capabilities_describe_the_model(self) -> None:
        caps = AIOpenAIRealtimeSpeechToSpeech(api_key="test-key").capabilities
        assert caps.input_sample_rates == [8000, 16000, 24000]
        assert caps.native_input_sample_rates == [24000]
        assert caps.native_output_sample_rates == [24000]
        assert caps.turn_detection_modes == ["semantic", "server", "manual"]
        assert caps.context_overflow_modes == ["truncate", "error"]
        assert caps.supports_image_input and caps.supports_tool_use
        assert not caps.supports_sampling_parameters
        assert caps.default_voice_id == "marin" and "cedar" in caps.voice_ids
        assert caps.max_session_seconds == 3600
        assert caps.context_window_length == 128_000
        assert caps.pricing is not None
        assert [tier.label for tier in caps.pricing.tiers or []] == [
            "text",
            "image",
            "transcription",
        ]

    def test_older_models_have_smaller_limits(self) -> None:
        caps = AIOpenAIRealtimeSpeechToSpeech(
            model="gpt-realtime-1.5", api_key="test-key"
        ).capabilities
        assert caps.context_window_length == 32_000
        assert caps.max_output_tokens == 4_096

    def test_deprecated_models_name_their_replacement(self) -> None:
        info = get_model_info(PROVIDER_OPENAI, "gpt-realtime-2")
        assert info is not None and info.recommended_replacement == MODEL
        assert str(info.sunset_date) == "2027-06-01"

    def test_factory_builds_the_engine_with_a_per_call_key(self) -> None:
        client = AIFactory.get_ai_speech_to_speech_client(
            config={
                "speech_to_speech": {"engine": "openai-realtime", "model": MODEL},
                "model_check": {"mode": "off"},
            },
            api_keys={"openai": "user-key"},
            credential_id="user-1",
        )
        assert isinstance(client, AIOpenAIRealtimeSpeechToSpeech)
        assert client.api_key == "user-key"


# ── Session setup ───────────────────────────────────────────────────────────


class TestSessionUpdate:
    def _update(self, **kwargs: Any) -> dict[str, Any]:
        client = AIOpenAIRealtimeSpeechToSpeech(api_key="test-key")
        provider_config = client.capabilities.provider_config(
            AISpeechSessionConfig(**kwargs)
        )
        return build_openai_realtime_session_update(provider_config, "marin")["session"]

    def test_defaults_take_the_best_settings(self) -> None:
        session = self._update()
        dict_input = session["audio"]["input"]
        assert dict_input["format"] == {"type": "audio/pcm", "rate": 24000}
        assert dict_input["turn_detection"] == {
            "type": "semantic_vad",
            "eagerness": "auto",
        }
        assert dict_input["transcription"] == {"model": "gpt-transcribe"}
        assert session["audio"]["output"]["voice"] == "marin"
        assert session["truncation"] == "auto"
        assert "tools" not in session

    def test_sensitivity_maps_to_each_mode(self) -> None:
        assert self._update(turn_detection_sensitivity="high")["audio"]["input"][
            "turn_detection"
        ] == {"type": "semantic_vad", "eagerness": "high"}
        assert self._update(turn_detection="server", turn_detection_sensitivity="low")[
            "audio"
        ]["input"]["turn_detection"] == {
            "type": "server_vad",
            "silence_duration_ms": 800,
        }
        assert (
            self._update(turn_detection="manual")["audio"]["input"]["turn_detection"]
            is None
        )

    def test_prompt_tools_and_limits(self) -> None:
        tool = AITool(
            name="get_time",
            description="Current time.",
            input_schema={"type": "object"},
        )
        session = self._update(
            system_prompt="Be brief.",
            voice_id="cedar",
            tools=[tool],
            tool_choice="get_time",
            max_output_tokens=500,
            context_overflow="error",
        )
        assert session["instructions"] == "Be brief."
        assert session["audio"]["output"]["voice"] == "cedar"
        assert session["tools"] == [
            {
                "type": "function",
                "name": "get_time",
                "description": "Current time.",
                "parameters": {"type": "object"},
            }
        ]
        assert session["tool_choice"] == {"type": "function", "name": "get_time"}
        assert session["max_output_tokens"] == 500
        assert session["truncation"] == "disabled"
        assert self._update(tools=[tool], tool_choice="*")["tool_choice"] == "required"
        assert self._update(tools=[tool])["tool_choice"] == "auto"

    def test_history_replays_as_conversation_items(self) -> None:
        list_items = build_openai_realtime_history_items(
            AISpeechSessionConfig(
                history=[
                    AISpeechHistoryMessage(role="user", text="Hi"),
                    AISpeechHistoryMessage(role="assistant", text="Hello"),
                ]
            )
        )
        assert [item["item"]["content"][0] for item in list_items] == [
            {"type": "input_text", "text": "Hi"},
            {"type": "output_text", "text": "Hello"},
        ]

    def test_sampling_parameters_are_refused(self) -> None:
        with pytest.raises(ValueError, match="temperature"):
            AIOpenAIRealtimeSpeechToSpeech(api_key="test-key").validate_session_config(
                AISpeechSessionConfig(temperature=0.5)
            )


# ── A conversation ──────────────────────────────────────────────────────────


class TestConversation:
    def test_one_spoken_turn(self) -> None:
        async def scenario() -> tuple[FakeConnection, Any, list[AISpeechEvent]]:
            connection = FakeConnection([SESSION_CREATED])
            session = await _client(connection).open_session(
                AISpeechSessionConfig(
                    input_format=AISpeechAudioFormat(sample_rate_hertz=16000),
                    output_format=AISpeechAudioFormat(sample_rate_hertz=16000),
                )
            )
            await session.send_audio(_pcm(16000, 0.1))
            for dict_event in [
                {"type": "input_audio_buffer.speech_started", "item_id": "u1"},
                {"type": "input_audio_buffer.speech_stopped", "item_id": "u1"},
                {"type": "response.created", "response": {"id": "r1"}},
                {
                    "type": "conversation.item.input_audio_transcription.completed",
                    "item_id": "u1",
                    "transcript": "What is the capital of France?",
                    "usage": {"type": "duration", "seconds": 4.0},
                },
                {"type": "response.output_audio_transcript.delta", "delta": "Paris"},
                {
                    "type": "response.output_audio.delta",
                    "item_id": "a1",
                    "delta": _b64(_pcm(24000, 0.2)),
                },
                {
                    "type": "response.output_audio_transcript.done",
                    "transcript": "The capital of France is Paris.",
                },
                {
                    "type": "response.done",
                    "response": {"status": "completed", "usage": RESPONSE_USAGE},
                },
            ]:
                connection.push(dict_event)
            task = asyncio.create_task(_collect(session))
            await asyncio.sleep(0.35)
            await session.close()
            return connection, session, await task

        connection, session, list_events = _run(scenario())
        # The setup went out at 24 kHz, and the caller's audio was converted.
        assert connection.list_sent[0]["type"] == "session.update"
        list_appends = [
            base64.b64decode(event["audio"])
            for event in connection.list_sent
            if event["type"] == "input_audio_buffer.append"
        ]
        assert 2300 * 2 <= sum(len(pcm) for pcm in list_appends) <= 2400 * 2
        # The reply came back at the caller's 16 kHz.
        list_audio = [e for e in list_events if isinstance(e, AISpeechAudioOutputEvent)]
        assert {e.sample_rate_hertz for e in list_audio} == {16000}
        assert 6300 <= sum(len(e.audio) for e in list_audio) <= 6400
        list_text = [
            (e.role, e.final, e.text)
            for e in list_events
            if isinstance(e, AISpeechTranscriptEvent)
        ]
        assert list_text == [
            ("user", True, "What is the capital of France?"),
            ("assistant", False, "Paris"),
            ("assistant", True, "The capital of France is Paris."),
        ]
        assert any(isinstance(e, AISpeechTurnEndEvent) for e in list_events)
        assert any(isinstance(e, AISpeechUserSpeechStartedEvent) for e in list_events)
        # Nothing was playing when the user started, so no interruption.
        assert not any(isinstance(e, AISpeechInterruptedEvent) for e in list_events)
        usage = session.usage
        assert usage.input_speech_tokens == 40 and usage.cached_input_text_tokens == 10
        assert usage.transcription_audio_seconds == 4.0
        # 40 audio in at $32, 51 out at $64; 11 text in at $4, 10 cached at
        # $0.40, 27 out at $24; 4 s of gpt-transcribe at $0.0045 a minute.
        assert usage.usd_cost == Decimal("0.00554")
        assert session.end_reason == "client"

    def test_interrupting_the_reply_tells_the_model_what_was_heard(self) -> None:
        async def scenario() -> tuple[FakeConnection, list[AISpeechEvent]]:
            connection = FakeConnection([SESSION_CREATED])
            session = await _client(connection).open_session()
            connection.push({"type": "response.created", "response": {}})
            connection.push(
                {
                    "type": "response.output_audio.delta",
                    "item_id": "a1",
                    "delta": _b64(_pcm(24000, 2.0)),
                }
            )
            await asyncio.sleep(0.2)
            connection.push({"type": "input_audio_buffer.speech_started"})
            task = asyncio.create_task(_collect(session))
            await asyncio.sleep(0.05)
            await session.close()
            return connection, await task

        connection, list_events = _run(scenario())
        list_types = [type(event).__name__ for event in list_events]
        assert list_types.index("AISpeechInterruptedEvent") < list_types.index(
            "AISpeechUserSpeechStartedEvent"
        )
        list_truncates = [
            e for e in connection.list_sent if e["type"] == "conversation.item.truncate"
        ]
        assert len(list_truncates) == 1
        assert list_truncates[0]["item_id"] == "a1"
        # About 0.2 s of the 2 s reply had played.
        assert 100 <= list_truncates[0]["audio_end_ms"] <= 1000

    def test_a_tool_result_waits_for_the_running_response(self) -> None:
        async def scenario() -> tuple[FakeConnection, list[AISpeechEvent], list[str]]:
            connection = FakeConnection([SESSION_CREATED])
            session = await _client(connection).open_session(
                AISpeechSessionConfig(
                    tools=[
                        AITool(
                            name="get_time",
                            description="Current time.",
                            input_schema={"type": "object"},
                        )
                    ]
                )
            )
            connection.push({"type": "response.created", "response": {}})
            connection.push(
                {
                    "type": "response.output_item.done",
                    "item": _function_call('{"zone": "UTC"}'),
                }
            )
            list_events: list[AISpeechEvent] = []
            async for event in session.events():
                list_events.append(event)
                if isinstance(event, AISpeechToolCallEvent):
                    break
            await session.send_tool_result("c1", {"time": "3:15 PM"})
            list_before_done: list[str] = connection.sent_types()
            connection.push(
                {"type": "response.done", "response": {"status": "completed"}}
            )
            await asyncio.sleep(0.05)
            await session.close()
            return connection, list_events, list_before_done

        connection, list_events, list_before_done = _run(scenario())
        event_call = list_events[-1]
        assert isinstance(event_call, AISpeechToolCallEvent)
        assert event_call.tool_call.input == {"zone": "UTC"}
        # The result went in at once, the new response only after response.done.
        assert list_before_done[-1] == "conversation.item.create"
        assert "response.create" not in list_before_done
        assert connection.sent_types().count("response.create") == 1

    def test_typing_over_the_model_cancels_and_answers_the_text(self) -> None:
        async def scenario() -> FakeConnection:
            connection = FakeConnection([SESSION_CREATED])
            session = await _client(connection).open_session()
            connection.push({"type": "response.created", "response": {}})
            await asyncio.sleep(0.05)
            await session.send_text("Actually, what about Spain?")
            assert connection.sent_types()[-1] == "response.cancel"
            connection.push(
                {
                    "type": "response.done",
                    "response": {
                        "status": "cancelled",
                        "status_details": {"reason": "client_cancelled"},
                    },
                }
            )
            await asyncio.sleep(0.05)
            await session.close()
            return connection

        assert _run(scenario()).sent_types()[-1] == "response.create"

    def test_typing_stops_a_reply_that_finished_generating(self) -> None:
        async def scenario() -> tuple[FakeConnection, list[AISpeechEvent]]:
            connection = FakeConnection([SESSION_CREATED])
            session = await _client(connection).open_session()
            for dict_event in [
                {"type": "response.created", "response": {"id": "r1"}},
                {
                    "type": "response.output_audio.delta",
                    "response_id": "r1",
                    "item_id": "a1",
                    "delta": _b64(_pcm(24000, 2.0)),
                },
                {
                    "type": "response.done",
                    "response": {"id": "r1", "status": "completed"},
                },
            ]:
                connection.push(dict_event)
            task = asyncio.create_task(_collect(session))
            await asyncio.sleep(0.2)
            await session.send_text("Stop, a different question.")
            # No further server event: the interruption is delivered at once.
            await asyncio.sleep(0.05)
            await session.close()
            return connection, await task

        connection, list_events = _run(scenario())
        # The reply was cut where playback stood, before the new message.
        list_sent = connection.sent_types()
        int_truncate = list_sent.index("conversation.item.truncate")
        assert int_truncate < list_sent.index("conversation.item.create")
        assert 100 <= connection.list_sent[int_truncate]["audio_end_ms"] <= 1000
        # No response was running, so the text is answered at once.
        assert list_sent[-1] == "response.create"
        list_types = [type(e).__name__ for e in list_events]
        assert list_types.index("AISpeechTurnEndEvent") < list_types.index(
            "AISpeechInterruptedEvent"
        )

    def test_an_interruption_cuts_the_playing_reply_and_deletes_queued_ones(
        self,
    ) -> None:
        async def scenario() -> FakeConnection:
            connection = FakeConnection([SESSION_CREATED])
            session = await _client(connection).open_session()
            assert isinstance(session, AIOpenAIRealtimeSession)
            list_now = [100.0]
            session._func_clock = lambda: list_now[0]
            # Reply A: 4 s of audio. Reply B arrives while A still plays.
            await session._map_event(
                {
                    "type": "response.output_audio.delta",
                    "item_id": "a1",
                    "delta": _b64(_pcm(24000, 4.0)),
                }
            )
            list_now[0] = 100.1
            await session._map_event(
                {
                    "type": "response.output_audio.delta",
                    "item_id": "b1",
                    "delta": _b64(_pcm(24000, 1.0)),
                }
            )
            list_now[0] = 100.2
            list_events = await session._map_event(
                {"type": "input_audio_buffer.speech_started"}
            )
            assert isinstance(list_events[0], AISpeechInterruptedEvent)
            await session.close()
            return connection

        connection = _run(scenario())
        assert [
            e
            for e in connection.list_sent
            if e["type"] in ("conversation.item.truncate", "conversation.item.delete")
        ] == [
            {
                "type": "conversation.item.truncate",
                "item_id": "a1",
                "content_index": 0,
                "audio_end_ms": 200,
            },
            {"type": "conversation.item.delete", "item_id": "b1"},
        ]

    def test_a_gap_in_the_reply_audio_does_not_count_as_heard(self) -> None:
        async def scenario() -> FakeConnection:
            connection = FakeConnection([SESSION_CREATED])
            session = await _client(connection).open_session()
            assert isinstance(session, AIOpenAIRealtimeSession)
            list_now = [100.0]
            session._func_clock = lambda: list_now[0]
            # One second plays, nothing for a second, then another second.
            for float_now in (100.0, 102.0):
                list_now[0] = float_now
                await session._map_event(
                    {
                        "type": "response.output_audio.delta",
                        "item_id": "a1",
                        "delta": _b64(_pcm(24000, 1.0)),
                    }
                )
            list_now[0] = 102.1
            await session._map_event({"type": "input_audio_buffer.speech_started"})
            await session.close()
            return connection

        connection = _run(scenario())
        list_truncates = [
            e for e in connection.list_sent if e["type"] == "conversation.item.truncate"
        ]
        assert [e["audio_end_ms"] for e in list_truncates] == [1100]

    def test_audio_from_an_interrupted_response_is_dropped(self) -> None:
        async def scenario() -> list[AISpeechEvent]:
            connection = FakeConnection([SESSION_CREATED])
            session = await _client(connection).open_session()
            connection.push({"type": "response.created", "response": {"id": "r1"}})
            connection.push(
                {
                    "type": "response.output_audio.delta",
                    "response_id": "r1",
                    "item_id": "a1",
                    "delta": _b64(_pcm(24000, 2.0)),
                }
            )
            task = asyncio.create_task(_collect(session))
            await asyncio.sleep(0.1)
            await session.send_text("Wait.")
            # Audio the provider sent before it saw the cancel.
            connection.push(
                {
                    "type": "response.output_audio.delta",
                    "response_id": "r1",
                    "item_id": "a1",
                    "delta": _b64(_pcm(24000, 0.5)),
                }
            )
            await asyncio.sleep(0.05)
            await session.close()
            return await task

        list_types = [type(e).__name__ for e in _run(scenario())]
        int_interrupted = list_types.index("AISpeechInterruptedEvent")
        assert "AISpeechAudioOutputEvent" not in list_types[int_interrupted:]

    def test_a_cancelled_response_is_muted_before_its_first_audio(self) -> None:
        async def scenario() -> tuple[FakeConnection, list[AISpeechEvent]]:
            connection = FakeConnection([SESSION_CREATED])
            session = await _client(connection).open_session()
            connection.push({"type": "response.created", "response": {"id": "r1"}})
            task = asyncio.create_task(_collect(session))
            await asyncio.sleep(0.05)
            await session.send_text("Never mind.")
            # Audio the provider sent before it saw the cancel.
            connection.push(
                {
                    "type": "response.output_audio.delta",
                    "response_id": "r1",
                    "item_id": "a1",
                    "delta": _b64(_pcm(24000, 0.5)),
                }
            )
            await asyncio.sleep(0.05)
            await session.close()
            return connection, await task

        connection, list_events = _run(scenario())
        assert connection.sent_types()[-1] == "response.cancel"
        assert not any(isinstance(e, AISpeechAudioOutputEvent) for e in list_events)

    def test_a_tool_call_from_an_interrupted_response_is_not_run(self) -> None:
        async def scenario() -> tuple[FakeConnection, list[AISpeechEvent]]:
            connection = FakeConnection([SESSION_CREATED])
            session = await _client(connection).open_session()
            connection.push({"type": "response.created", "response": {"id": "r1"}})
            task = asyncio.create_task(_collect(session))
            await asyncio.sleep(0.05)
            await session.send_text("Never mind.")
            # A call the provider finished before it saw the cancel.
            connection.push(
                {
                    "type": "response.output_item.done",
                    "response_id": "r1",
                    "item": {**_function_call('{"zone": "UTC"}'), "id": "fc1"},
                }
            )
            await asyncio.sleep(0.05)
            await session.close()
            return connection, await task

        connection, list_events = _run(scenario())
        assert not any(isinstance(e, AISpeechToolCallEvent) for e in list_events)
        assert {"type": "conversation.item.delete", "item_id": "fc1"} in (
            connection.list_sent
        )

    def test_the_final_transcript_waits_for_the_audio_to_play(self) -> None:
        async def scenario() -> tuple[list[bool], list[AISpeechEvent]]:
            connection = FakeConnection([SESSION_CREATED])
            session = await _client(connection).open_session()
            for dict_event in [
                {"type": "response.created", "response": {"id": "r1"}},
                {
                    "type": "response.output_audio.delta",
                    "response_id": "r1",
                    "item_id": "a1",
                    "delta": _b64(_pcm(24000, 0.3)),
                },
                {
                    "type": "response.output_audio_transcript.done",
                    "response_id": "r1",
                    "item_id": "a1",
                    "transcript": "Hello there.",
                },
            ]:
                connection.push(dict_event)
            list_events: list[AISpeechEvent] = []

            async def collect() -> None:
                async for event in session.events():
                    list_events.append(event)

            task = asyncio.create_task(collect())
            list_seen: list[bool] = []
            for float_wait in (0.1, 0.35):
                await asyncio.sleep(float_wait)
                list_seen.append(
                    any(
                        isinstance(e, AISpeechTranscriptEvent) and e.final
                        for e in list_events
                    )
                )
            await session.close()
            await task
            return list_seen, list_events

        list_seen, list_events = _run(scenario())
        # Held while the 0.3 s reply plays, delivered once it has.
        assert list_seen == [False, True]

    def test_an_interrupted_reply_has_no_final_transcript(self) -> None:
        async def scenario() -> list[AISpeechEvent]:
            connection = FakeConnection([SESSION_CREATED])
            session = await _client(connection).open_session()
            for dict_event in [
                {"type": "response.created", "response": {"id": "r1"}},
                {
                    "type": "response.output_audio.delta",
                    "response_id": "r1",
                    "item_id": "a1",
                    "delta": _b64(_pcm(24000, 2.0)),
                },
                {
                    "type": "response.output_audio_transcript.done",
                    "response_id": "r1",
                    "item_id": "a1",
                    "transcript": "A long answer the user cut short.",
                },
                {
                    "type": "response.done",
                    "response": {"id": "r1", "status": "completed"},
                },
            ]:
                connection.push(dict_event)
            task = asyncio.create_task(_collect(session))
            await asyncio.sleep(0.1)
            connection.push({"type": "input_audio_buffer.speech_started"})
            await asyncio.sleep(0.05)
            await session.close()
            return await task

        list_events = _run(scenario())
        assert any(isinstance(e, AISpeechInterruptedEvent) for e in list_events)
        assert not any(
            isinstance(e, AISpeechTranscriptEvent) and e.final for e in list_events
        )

    def test_an_unfinished_tool_call_is_not_run(self) -> None:
        async def scenario() -> list[AISpeechEvent]:
            connection = FakeConnection([SESSION_CREATED])
            session = await _client(connection).open_session()
            connection.push(
                {
                    "type": "response.output_item.done",
                    "item": _function_call('{"zone": "UT', str_status="incomplete"),
                }
            )
            task = asyncio.create_task(_collect(session))
            await asyncio.sleep(0.05)
            await session.close()
            return await task

        assert not any(isinstance(e, AISpeechToolCallEvent) for e in _run(scenario()))

    def test_malformed_tool_arguments_go_back_to_the_model(self) -> None:
        async def scenario() -> tuple[FakeConnection, list[AISpeechEvent]]:
            connection = FakeConnection([SESSION_CREATED])
            session = await _client(connection).open_session()
            connection.push({"type": "response.created", "response": {"id": "r1"}})
            connection.push(
                {"type": "response.output_item.done", "item": _function_call("[1, 2]")}
            )
            connection.push(
                {
                    "type": "response.done",
                    "response": {"id": "r1", "status": "completed"},
                }
            )
            task = asyncio.create_task(_collect(session))
            await asyncio.sleep(0.05)
            await session.close()
            return connection, await task

        connection, list_events = _run(scenario())
        assert not any(isinstance(e, AISpeechToolCallEvent) for e in list_events)
        list_outputs = [
            e["item"]
            for e in connection.list_sent
            if e["type"] == "conversation.item.create"
        ]
        assert list_outputs[-1]["type"] == "function_call_output"
        assert list_outputs[-1]["call_id"] == "c1"
        assert "error" in list_outputs[-1]["output"]
        # The model gets another turn to retry.
        assert connection.sent_types()[-1] == "response.create"

    def test_images_and_manual_turns(self) -> None:
        async def scenario() -> FakeConnection:
            connection = FakeConnection([SESSION_CREATED])
            session = await _client(connection).open_session(
                AISpeechSessionConfig(turn_detection="manual")
            )
            await session.send_image(b"\x89PNG", "image/png")
            await session.end_user_turn()
            await session.close()
            return connection

        connection = _run(scenario())
        dict_image = connection.list_sent[1]["item"]["content"][0]
        assert dict_image == {
            "type": "input_image",
            "image_url": "data:image/png;base64," + _b64(b"\x89PNG"),
        }
        assert connection.sent_types()[2:] == [
            "input_audio_buffer.commit",
            "response.create",
        ]


# ── Endings and errors ──────────────────────────────────────────────────────


class TestEndings:
    def test_the_time_limit_ends_the_session_cleanly(self) -> None:
        async def scenario() -> Any:
            connection = FakeConnection([SESSION_CREATED])
            session = await _client(connection).open_session()
            connection.push(
                {
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "code": "session_expired",
                        "message": "Your session hit the maximum duration of 60 minutes.",
                    },
                }
            )
            await _collect(session)
            await session.close()
            return session

        assert _run(scenario()).end_reason == "time_limit"

    def test_a_refused_event_does_not_end_the_session(self) -> None:
        async def scenario() -> list[AISpeechEvent]:
            connection = FakeConnection([SESSION_CREATED])
            session = await _client(connection).open_session()
            connection.push(
                {
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "code": "invalid_value",
                        "message": "bad",
                    },
                }
            )
            connection.push(
                {"type": "response.done", "response": {"status": "completed"}}
            )
            task = asyncio.create_task(_collect(session))
            await asyncio.sleep(0.05)
            await session.close()
            return await task

        assert any(isinstance(e, AISpeechTurnEndEvent) for e in _run(scenario()))

    def test_an_unknown_model_fails_the_open(self) -> None:
        async def scenario() -> FakeConnection:
            connection = FakeConnection(
                [
                    {
                        "type": "error",
                        "error": {
                            "type": "invalid_request_error",
                            "code": "model_not_found",
                            "message": "The model does not exist.",
                        },
                    }
                ]
            )
            with pytest.raises(AiProviderRequestError) as caught:
                await _client(connection).open_session()
            assert caught.value.status_code == 404
            assert caught.value.fallback_reason is AiFallbackReason.MODEL_UNAVAILABLE
            return connection

        assert _run(scenario()).bool_closed

    def test_refused_settings_fail_the_open(self) -> None:
        async def scenario() -> FakeConnection:
            connection = FakeConnection([SESSION_CREATED])
            connection.dict_session_update_reply = {
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "code": "invalid_value",
                    "message": "Invalid voice.",
                },
            }
            with pytest.raises(AiProviderRequestError) as caught:
                await _client(connection).open_session()
            assert caught.value.status_code == 400
            assert "Invalid voice." in str(caught.value)
            return connection

        assert _run(scenario()).bool_closed

    def test_a_failed_response_ends_the_session_with_its_usage(self) -> None:
        async def scenario() -> tuple[Any, list[AISpeechEvent]]:
            connection = FakeConnection([SESSION_CREATED])
            session = await _client(connection).open_session()
            connection.push(
                {
                    "type": "response.done",
                    "response": {
                        "status": "failed",
                        "status_details": {
                            "type": "failed",
                            "error": {
                                "type": "server_error",
                                "code": None,
                                "message": "The model had a hiccup.",
                            },
                        },
                        "usage": RESPONSE_USAGE,
                    },
                }
            )
            list_events: list[AISpeechEvent] = []
            with pytest.raises(AiProviderRequestError) as caught:
                async for event in session.events():
                    list_events.append(event)
            assert caught.value.fallback_reason is AiFallbackReason.UNAVAILABLE
            assert "The model had a hiccup." in str(caught.value)
            await session.close()
            return session, list_events

        session, list_events = _run(scenario())
        assert session.end_reason == "error"
        assert session.usage.output_speech_tokens == 51
        assert not any(isinstance(e, AISpeechTurnEndEvent) for e in list_events)

    def test_a_failed_follow_up_send_keeps_the_finished_responses_usage(
        self,
    ) -> None:
        async def scenario() -> Any:
            connection = FakeConnection([SESSION_CREATED])
            session = await _client(connection).open_session(
                AISpeechSessionConfig(
                    tools=[
                        AITool(
                            name="get_time",
                            description="Current time.",
                            input_schema={"type": "object"},
                        )
                    ]
                )
            )
            connection.push({"type": "response.created", "response": {"id": "r1"}})
            await asyncio.sleep(0.05)
            await session.send_tool_result("c1", {"time": "3:15 PM"})
            connection.set_failing_types.add("response.create")
            connection.push(
                {
                    "type": "response.done",
                    "response": {
                        "id": "r1",
                        "status": "completed",
                        "usage": RESPONSE_USAGE,
                    },
                }
            )
            with pytest.raises(AiProviderRequestError):
                await _collect(session)
            await session.close()
            return session

        session = _run(scenario())
        assert session.usage.output_speech_tokens == 51
        assert session.end_reason == "error"

    def test_a_dropped_connection_is_an_error(self) -> None:
        async def scenario() -> Any:
            connection = FakeConnection([SESSION_CREATED])
            session = await _client(connection).open_session()
            connection.queue.put_nowait(ConnectionClosedError("1011 internal error"))
            with pytest.raises(AiProviderRequestError) as caught:
                await _collect(session)
            assert caught.value.fallback_reason is AiFallbackReason.UNAVAILABLE
            await session.close()
            return session

        session = _run(scenario())
        assert session.end_reason == "error"

    def test_sends_after_the_provider_ends_raise_closed(self) -> None:
        async def scenario() -> None:
            connection = FakeConnection([SESSION_CREATED])
            session = await _client(connection).open_session()
            connection.queue.put_nowait(ConnectionClosedOK("1000"))
            await _collect(session)
            connection.bool_closed = True
            from ai_api_unified.speech_to_speech import (
                AISpeechToSpeechSessionClosedError,
            )

            with pytest.raises(AISpeechToSpeechSessionClosedError):
                await session.send_text("hello?")
            await session.close()

        _run(scenario())

    def test_a_refused_handshake_keeps_its_status(self) -> None:
        class Response:
            status_code = 401

        class InvalidStatus(Exception):
            response = Response()

        error = map_openai_realtime_exception(InvalidStatus("401"))
        assert error.status_code == 401
        assert error.fallback_reason is AiFallbackReason.AUTH_REJECTED


def test_usage_events_carry_the_running_total() -> None:
    async def scenario() -> list[AISpeechUsageEvent]:
        connection = FakeConnection([SESSION_CREATED])
        session = await _client(connection).open_session()
        assert isinstance(session, AIOpenAIRealtimeSession)
        for _ in range(2):
            connection.push(
                {"type": "response.done", "response": {"usage": RESPONSE_USAGE}}
            )
        task = asyncio.create_task(_collect(session))
        await asyncio.sleep(0.05)
        await session.close()
        return [e for e in await task if isinstance(e, AISpeechUsageEvent)]

    list_usage = _run(scenario())
    assert [e.usage.output_speech_tokens for e in list_usage] == [51, 102]
