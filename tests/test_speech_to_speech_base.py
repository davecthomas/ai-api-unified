"""
The speech-to-speech capability's shared contract (4.5.0): session config
validation, the session lifecycle (send, events, close, drain), usage and
cost, the factory, and AiModelDeniedError. Runs on a fake engine, so it
needs no provider SDK.
"""

from __future__ import annotations

import asyncio
import json
from array import array
import pickle
import traceback
from collections.abc import AsyncIterator
from decimal import Decimal
from typing import Any, ClassVar

import pytest

from ai_api_unified import AIFactory, AiModelDeniedError, request_cost_scope
from ai_api_unified.ai_provider_exceptions import AiProviderRequestError
from ai_api_unified.ai_provider_loader import _build_dependency_message
from ai_api_unified.ai_provider_registry import DICT_TUPLE_AI_PROVIDER_REGISTRY
from ai_api_unified.ai_base import AITool
from ai_api_unified.ai_credentials import credential_provider_for_engine
from ai_api_unified.ai_models_config import AIModelsConfig
from ai_api_unified.pricing.pricing_registry import (
    PROVIDER_BEDROCK,
    PROVIDER_OPENAI,
    get_model_pricing,
)
from ai_api_unified.speech_to_speech import (
    ai_speech_to_speech_base as speech_base_module,
)
from ai_api_unified.speech_to_speech import (
    AIBaseSpeechToSpeech,
    AISpeechAudioFormat,
    AISpeechAudioOutputEvent,
    AISpeechEvent,
    AISpeechHistoryMessage,
    AISpeechInterruptedEvent,
    AISpeechSessionConfig,
    AISpeechToolCallEvent,
    AISpeechToSpeechCapabilities,
    AISpeechToSpeechSession,
    AISpeechToSpeechSessionClosedError,
    AISpeechTranscriptEvent,
    AISpeechTurnEndEvent,
    AISpeechUsage,
    AISpeechUsageEvent,
    AISpeechUserSpeechStartedEvent,
    AISpeechVoice,
    TAG_SPEECH_SESSION_ID,
    compute_speech_to_speech_cost,
)
from ai_api_unified.ai_base import AIToolCall

SONIC: str = "amazon.nova-2-5-sonic"


class FakeSession(AISpeechToSpeechSession):
    """Records what was sent; replays scripted events."""

    def __init__(self, *, client: Any, config: AISpeechSessionConfig) -> None:
        super().__init__(client=client, config=config)
        self.list_sent: list[tuple[str, Any]] = []
        self.list_events: list[AISpeechEvent] = []
        self.list_closing_events: list[AISpeechEvent] = []
        self.exception_after: Exception | None = None
        self.int_close_calls: int = 0
        self.event_hold_open: asyncio.Event | None = None

    async def _send_audio_provider(self, pcm: bytes) -> None:
        # Yield like a network send, so concurrent callers interleave.
        await asyncio.sleep(0)
        self.list_sent.append(("audio", pcm))

    async def _send_text_provider(self, text: str) -> None:
        self.list_sent.append(("text", text))

    async def _send_tool_result_provider(
        self, tool_call_id: str, str_content: str
    ) -> None:
        self.list_sent.append(("tool_result", (tool_call_id, str_content)))

    async def _send_image_provider(self, image: bytes, mime_type: str) -> None:
        self.list_sent.append(("image", (image, mime_type)))

    async def _end_user_turn_provider(self) -> None:
        await asyncio.sleep(0)
        self.list_sent.append(("end_turn", None))

    async def _events_provider(self) -> AsyncIterator[AISpeechEvent]:
        for event in self.list_events:
            yield event
        if self.exception_after is not None:
            raise self.exception_after
        if self.event_hold_open is not None:
            await self.event_hold_open.wait()
            for event in self.list_closing_events:
                yield event

    async def _close_provider(self) -> None:
        self.int_close_calls += 1
        if self.event_hold_open is not None:
            self.event_hold_open.set()


class FakeSpeechClient(AIBaseSpeechToSpeech):
    PROVIDER_ENGINE_TOKEN: ClassVar[str] = "fake"

    def __init__(self, model: str | None = SONIC, **kwargs: Any) -> None:
        super().__init__(model=model, **kwargs)
        self.session: FakeSession | None = None
        self.bool_tools: bool = True
        self.list_input_rates: list[int] = [16000]
        self.list_output_rates: list[int] = [24000]
        self.list_native_input_rates: list[int] = []
        self.list_native_output_rates: list[int] = []
        self.list_turn_modes: list[str] = ["server"]
        self.list_overflow_modes: list[str] = []
        self.bool_images: bool = False

    def list_model_names(self) -> list[str]:
        return [SONIC]

    @property
    def capabilities(self) -> AISpeechToSpeechCapabilities:
        return AISpeechToSpeechCapabilities(
            model=self.model or SONIC,
            context_window_length=1000,
            input_sample_rates=self.list_input_rates,
            output_sample_rates=self.list_output_rates,
            native_input_sample_rates=self.list_native_input_rates,
            native_output_sample_rates=self.list_native_output_rates,
            turn_detection_modes=self.list_turn_modes,
            context_overflow_modes=self.list_overflow_modes,
            supports_image_input=self.bool_images,
            voices=[AISpeechVoice(voice_id="v1", locale="en-US")],
            default_voice_id="v1",
            supports_text_input=True,
            supports_tool_use=self.bool_tools,
            pricing=get_model_pricing(PROVIDER_BEDROCK, SONIC),
        )

    async def _open_session_provider(
        self, config: AISpeechSessionConfig
    ) -> FakeSession:
        self.session = FakeSession(client=self, config=config)
        return self.session


def _run(coroutine: Any) -> Any:
    return asyncio.run(coroutine)


async def _collect(session: AISpeechToSpeechSession) -> list[AISpeechEvent]:
    return [event async for event in session.events()]


# ── Config validation ───────────────────────────────────────────────────────


class TestValidateSessionConfig:
    def test_defaults_fit(self) -> None:
        FakeSpeechClient().validate_session_config(AISpeechSessionConfig())

    @pytest.mark.parametrize(
        ("dict_config", "str_fragment"),
        [
            (
                {"input_format": AISpeechAudioFormat(sample_rate_hertz=8000)},
                "input audio",
            ),
            (
                {"output_format": AISpeechAudioFormat(sample_rate_hertz=16000)},
                "speaks at",
            ),
            ({"voice_id": "nobody"}, "no voice"),
            ({"tool_choice": "*"}, "needs at least one tool"),
            (
                {
                    "tool_choice": "missing",
                    "tools": [
                        AITool(
                            name="t", description="d", input_schema={"type": "object"}
                        )
                    ],
                },
                "names no tool",
            ),
        ],
    )
    def test_unsupported_settings_raise_before_connecting(
        self, dict_config: dict[str, Any], str_fragment: str
    ) -> None:
        client = FakeSpeechClient()
        with pytest.raises(ValueError, match=str_fragment):
            _run(client.open_session(AISpeechSessionConfig(**dict_config)))
        assert client.session is None

    def test_tools_refused_when_unsupported(self) -> None:
        client = FakeSpeechClient()
        client.bool_tools = False
        tool = AITool(name="t", description="d", input_schema={"type": "object"})
        with pytest.raises(ValueError, match="does not support tools"):
            client.validate_session_config(AISpeechSessionConfig(tools=[tool]))

    def test_history_refused_when_unsupported(self) -> None:
        history = [AISpeechHistoryMessage(role="user", text="hi")]
        with pytest.raises(ValueError, match="history"):
            FakeSpeechClient().validate_session_config(
                AISpeechSessionConfig(history=history)
            )

    def test_sampling_refused_when_unsupported(self) -> None:
        with pytest.raises(ValueError, match="temperature"):
            FakeSpeechClient().validate_session_config(
                AISpeechSessionConfig(temperature=0.5)
            )


# ── Session lifecycle ───────────────────────────────────────────────────────


class TestSession:
    def test_send_audio_rejects_half_samples_and_counts_bytes(self) -> None:
        async def scenario() -> FakeSession:
            client = FakeSpeechClient()
            session = await client.open_session()
            with pytest.raises(ValueError, match="16-bit"):
                await session.send_audio(b"\x00")
            await session.send_audio(b"")
            await session.send_audio(b"\x01\x02")
            await session.close()
            return client.session  # type: ignore[return-value]

        session = _run(scenario())
        assert session.list_sent == [("audio", b"\x01\x02")]
        assert session._int_audio_bytes_sent == 2

    def test_sends_after_close_raise(self) -> None:
        async def scenario() -> None:
            session = await FakeSpeechClient().open_session()
            await session.close()
            with pytest.raises(AISpeechToSpeechSessionClosedError):
                await session.send_audio(b"\x00\x00")
            with pytest.raises(AISpeechToSpeechSessionClosedError):
                await session.send_text("hi")

        _run(scenario())

    def test_tool_result_serializes_dicts_and_wraps_errors(self) -> None:
        async def scenario() -> FakeSession:
            client = FakeSpeechClient()
            session = await client.open_session()
            await session.send_tool_result("t1", {"time": "noon"})
            await session.send_tool_result("t2", "plain")
            await session.send_tool_result("t3", "boom", is_error=True)
            await session.close()
            return client.session  # type: ignore[return-value]

        list_sent = _run(scenario()).list_sent
        assert list_sent[0] == ("tool_result", ("t1", json.dumps({"time": "noon"})))
        assert list_sent[1] == ("tool_result", ("t2", "plain"))
        assert list_sent[2] == ("tool_result", ("t3", json.dumps({"error": "boom"})))

    def test_events_price_usage_and_count(self) -> None:
        async def scenario() -> tuple[list[AISpeechEvent], AISpeechToSpeechSession]:
            client = FakeSpeechClient()
            session = await client.open_session()
            assert isinstance(session, FakeSession)
            session.list_events = [
                AISpeechAudioOutputEvent(
                    audio=b"\x00" * 48000, sample_rate_hertz=24000
                ),
                AISpeechToolCallEvent(tool_call=AIToolCall(id="1", name="t", input={})),
                AISpeechInterruptedEvent(),
                AISpeechUsageEvent(
                    usage=AISpeechUsage(
                        input_speech_tokens=1_000_000, output_text_tokens=1_000_000
                    )
                ),
            ]
            return await _collect(session), session

        list_events, session = _run(scenario())
        usage_event = list_events[-1]
        assert isinstance(usage_event, AISpeechUsageEvent)
        # $3.00 per 1M input speech tokens + $2.75 per 1M output text tokens.
        assert usage_event.usage.usd_cost == Decimal("5.75")
        assert session.usage.usd_cost == Decimal("5.75")
        assert session.closed  # the provider ended the stream, so it closed
        dict_metadata = session._result_summary().dict_metadata
        assert dict_metadata["output_audio_seconds"] == 1.0
        assert dict_metadata["tool_call_count"] == 1
        assert dict_metadata["interruption_count"] == 1

    def test_provider_error_closes_and_raises(self) -> None:
        async def scenario() -> FakeSession:
            client = FakeSpeechClient()
            session = await client.open_session()
            assert isinstance(session, FakeSession)
            session.exception_after = RuntimeError("stream broke")
            with pytest.raises(RuntimeError, match="stream broke"):
                await _collect(session)
            return session

        session = _run(scenario())
        assert session.closed and session.int_close_calls == 1

    def test_close_is_idempotent_and_records_once(self) -> None:
        async def scenario() -> FakeSession:
            client = FakeSpeechClient()
            session = await client.open_session()
            await session.close()
            await session.close()
            return client.session  # type: ignore[return-value]

        session = _run(scenario())
        assert session.int_close_calls == 1 and session._bool_recorded

    def test_close_without_a_reader_keeps_the_final_usage(self) -> None:
        async def scenario() -> FakeSession:
            client = FakeSpeechClient()
            session = await client.open_session()
            assert isinstance(session, FakeSession)
            session.event_hold_open = asyncio.Event()
            session.list_closing_events = [
                AISpeechUsageEvent(usage=AISpeechUsage(output_speech_tokens=10))
            ]
            await session.close()
            return session

        assert _run(scenario()).usage.output_speech_tokens == 10

    def test_close_waits_for_the_running_reader(self) -> None:
        async def scenario() -> tuple[list[AISpeechEvent], FakeSession]:
            client = FakeSpeechClient()
            session = await client.open_session()
            assert isinstance(session, FakeSession)
            session.event_hold_open = asyncio.Event()
            session.list_closing_events = [
                AISpeechTranscriptEvent(role="assistant", text="bye", final=True),
                AISpeechUsageEvent(usage=AISpeechUsage(output_speech_tokens=7)),
            ]
            task = asyncio.create_task(_collect(session))
            await asyncio.sleep(0)
            await session.close()
            return await task, session

        list_events, session = _run(scenario())
        assert [event.type for event in list_events] == ["transcript", "usage"]
        assert session.usage.output_speech_tokens == 7

    def _held_session(self, client: FakeSpeechClient) -> Any:
        async def scenario() -> FakeSession:
            session = await client.open_session()
            assert isinstance(session, FakeSession)
            session.list_events = [
                AISpeechTranscriptEvent(role="user", text="bye", final=True)
            ]
            session.event_hold_open = asyncio.Event()
            session.list_closing_events = [
                AISpeechUsageEvent(usage=AISpeechUsage(output_speech_tokens=3))
            ]
            return session

        return scenario()

    @pytest.mark.parametrize("bool_in_own_task", [False, True])
    def test_close_inside_the_loop_reports_before_returning(
        self, bool_in_own_task: bool
    ) -> None:
        # In its own task: what asyncio.wait_for does on Python 3.11, and
        # what a loop body that awaits a helper task does on any version.
        async def scenario() -> tuple[list[str], FakeSession]:
            session = await self._held_session(FakeSpeechClient())
            list_seen: list[str] = []
            async for event in session.events():
                list_seen.append(event.type)
                if event.type == "transcript":
                    awaitable: Any = (
                        asyncio.ensure_future(session.close())
                        if bool_in_own_task
                        else session.close()
                    )
                    await asyncio.wait_for(awaitable, timeout=1)
                    # The closing usage is in and reported when close returns.
                    assert session._bool_recorded
                    assert session.usage.output_speech_tokens == 3
            return list_seen, session

        list_seen, session = _run(scenario())
        # The loop still yields the closing events.
        assert list_seen == ["transcript", "usage"]

    def test_close_from_another_task_while_the_loop_body_waits(self) -> None:
        async def scenario() -> tuple[FakeSession, Any]:
            client = FakeSpeechClient()
            with request_cost_scope("talk") as scope:
                session = await self._held_session(client)
                event_never: asyncio.Event = asyncio.Event()

                async def read() -> None:
                    async for _event in session.events():
                        # The loop body is busy (playback, a tool call).
                        await event_never.wait()

                task_read = asyncio.create_task(read())
                await asyncio.sleep(0.01)
                await asyncio.wait_for(session.close(), timeout=1)
                assert session._bool_recorded
                task_read.cancel()
            return session, scope.report

        session, report = _run(scenario())
        assert session.usage.output_speech_tokens == 3
        assert len(report.calls) == 1

    def test_leaving_the_loop_then_closing_counts_the_closing_usage(self) -> None:
        async def scenario() -> FakeSession:
            session = await self._held_session(FakeSpeechClient())
            async for _event in session.events():
                break
            await asyncio.wait_for(session.close(), timeout=1)
            return session

        session = _run(scenario())
        assert session._bool_recorded and session.usage.output_speech_tokens == 3

    def test_two_closes_do_not_stall_each_other(self) -> None:
        async def scenario() -> FakeSession:
            session = await self._held_session(FakeSpeechClient())

            async def read() -> None:
                async for event in session.events():
                    if event.type == "usage":
                        # A goodbye handler closing on the closing event.
                        await session.close()

            task_read = asyncio.create_task(read())
            await asyncio.sleep(0.01)
            # A watchdog closes while the reader waits on the provider.
            await asyncio.wait_for(session.close(), timeout=1)
            await asyncio.wait_for(task_read, timeout=1)
            return session

        session = _run(scenario())
        assert session._bool_recorded and session.usage.output_speech_tokens == 3

    def test_a_stalled_close_provider_does_not_hold_close(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(speech_base_module, "CLOSE_DRAIN_SECONDS", 0.1)

        async def stalled_close_provider() -> None:
            await asyncio.Event().wait()

        async def scenario() -> FakeSession:
            session = await FakeSpeechClient().open_session()
            assert isinstance(session, FakeSession)
            session.event_hold_open = asyncio.Event()
            session._close_provider = stalled_close_provider  # type: ignore[method-assign]
            await asyncio.wait_for(session.close(), timeout=2)
            return session

        session = _run(scenario())
        assert session.closed and session._bool_recorded

    def test_close_inside_the_reader_then_leaving_the_loop(self) -> None:
        async def scenario() -> FakeSession:
            session = await self._held_session(FakeSpeechClient())
            events = session.events()
            async for event in events:
                await session.close()
                break
            await events.aclose()
            return session

        session = _run(scenario())
        assert session.closed and session._bool_recorded

    def test_end_reasons(self) -> None:
        async def scenario() -> tuple[Any, Any, Any]:
            session_open = await FakeSpeechClient().open_session()
            assert session_open.end_reason is None
            # The provider ends the stream on its own.
            await _collect(session_open)
            session_client = await FakeSpeechClient().open_session()
            await session_client.close()
            return session_open, session_client, None

        session_provider, session_client, _ = _run(scenario())
        assert session_provider.end_reason == "provider_closed"
        assert session_client.end_reason == "client"

    def test_user_speech_and_typing_reset_the_idle_clock(self) -> None:
        async def scenario() -> list[bool]:
            session = await FakeSpeechClient().open_session()
            assert isinstance(session, FakeSession)
            list_reset: list[bool] = []
            session._float_last_user_activity_monotonic -= 100
            await session.send_text("hello")
            list_reset.append(session.seconds_since_user_activity < 5)
            session._float_last_user_activity_monotonic -= 100
            session._apply_event(AISpeechUserSpeechStartedEvent())
            list_reset.append(session.seconds_since_user_activity < 5)
            session._float_last_user_activity_monotonic -= 100
            session._apply_event(
                AISpeechTranscriptEvent(role="assistant", text="hi", final=True)
            )
            list_reset.append(session.seconds_since_user_activity < 5)
            await session.close()
            return list_reset

        assert _run(scenario()) == [True, True, False]

    def test_events_can_only_be_read_once(self) -> None:
        async def scenario() -> None:
            session = await FakeSpeechClient().open_session()
            await _collect(session)
            with pytest.raises(RuntimeError, match="already"):
                await _collect(session)

        _run(scenario())

    def test_closing_reports_one_cost_line(self) -> None:
        async def scenario() -> Any:
            client = FakeSpeechClient()
            with request_cost_scope("talk") as scope:
                session = await client.open_session()
                assert isinstance(session, FakeSession)
                session.list_events = [
                    AISpeechUsageEvent(
                        usage=AISpeechUsage(
                            input_speech_tokens=100_000, output_speech_tokens=100_000
                        )
                    )
                ]
                await _collect(session)
            return scope.report

        report = _run(scenario())
        assert len(report.calls) == 1
        # 100k speech tokens in at $3.00/1M plus 100k out at $12.00/1M.
        assert report.total_usd == Decimal("1.5")
        # The session is the served call, so the report names it.
        assert report.served_by_model == SONIC
        assert report.served_by_engine is not None

    def test_the_cost_line_times_the_whole_conversation(self) -> None:
        async def scenario() -> Any:
            with request_cost_scope("talk") as scope:
                session = await FakeSpeechClient().open_session()
                assert isinstance(session, FakeSession)
                # The provider stays connected until close().
                session.event_hold_open = asyncio.Event()
                await asyncio.sleep(0.2)
                await session.close()
            return scope.report

        report = _run(scenario())
        assert len(report.calls) == 1 and report.calls[0].elapsed_ms >= 150

    def test_a_provider_error_is_a_failed_call_that_keeps_its_usage(self) -> None:
        exception_provider = AiProviderRequestError(
            "slow down", status_code=429, provider_engine="fake"
        )

        async def scenario() -> Any:
            with request_cost_scope("talk") as scope:
                session = await FakeSpeechClient().open_session()
                assert isinstance(session, FakeSession)
                session.list_events = [
                    AISpeechUsageEvent(
                        usage=AISpeechUsage(
                            input_speech_tokens=100_000, output_speech_tokens=100_000
                        )
                    )
                ]
                session.exception_after = exception_provider
                with pytest.raises(AiProviderRequestError) as info:
                    await _collect(session)
            return scope.report, info.value

        report, error = _run(scenario())
        assert error is exception_provider
        assert len(report.calls) == 1
        assert report.calls[0].outcome == "error"
        assert report.calls[0].error_type == "AiProviderRequestError"
        assert report.total_usd == Decimal("1.5")
        assert error.usage.output_speech_tokens == 100_000
        # Reporting the failure does not add its own frames to the
        # caller's traceback.
        list_frames = [
            frame.name for frame in traceback.extract_tb(error.__traceback__)
        ]
        assert "_session_result" not in list_frames

    def test_a_session_with_no_caller_scope_stores_its_own_report(self) -> None:
        async def scenario() -> Any:
            client = FakeSpeechClient()
            session = await client.open_session()
            await _collect(session)
            return client.last_request_cost, session.session_id

        report, str_session_id = _run(scenario())
        assert report is not None and report.served_by_model == SONIC
        # The report carries the session id, which the caller only learns
        # after open_session returns, too late to tag the report itself.
        assert report.tags[TAG_SPEECH_SESSION_ID] == str_session_id


# ── Capability-driven behavior ──────────────────────────────────────────────


def _resampling_client() -> FakeSpeechClient:
    """A model that takes and speaks only 24 kHz, like most realtime APIs."""
    client = FakeSpeechClient()
    client.list_input_rates = [8000, 16000, 24000]
    client.list_output_rates = [8000, 16000, 24000]
    client.list_native_input_rates = [24000]
    client.list_native_output_rates = [24000]
    return client


class TestCapabilityDriven:
    def test_audio_is_converted_to_the_models_rate_and_back(self) -> None:
        async def scenario() -> tuple[FakeSession, list[AISpeechEvent]]:
            session = await _resampling_client().open_session(
                AISpeechSessionConfig(
                    input_format=AISpeechAudioFormat(sample_rate_hertz=16000),
                    output_format=AISpeechAudioFormat(sample_rate_hertz=16000),
                )
            )
            assert isinstance(session, FakeSession)
            session.list_events = [
                AISpeechAudioOutputEvent(
                    audio=b"\x01\x00" * 2400, sample_rate_hertz=24000
                )
            ]
            # 100 ms at 16 kHz.
            await session.send_audio(b"\x02\x00" * 1600)
            return session, await _collect(session)

        session, list_events = _run(scenario())
        assert session.provider_config.input_format.sample_rate_hertz == 24000
        assert session.provider_config.output_format.sample_rate_hertz == 24000
        # The provider got 24 kHz: about 2400 samples for 100 ms, less the
        # ~1.5 ms the converter holds until the next chunk or end of turn.
        int_sent = sum(len(pcm) for kind, pcm in session.list_sent if kind == "audio")
        assert 2360 * 2 <= int_sent <= 2400 * 2
        # The caller got all 100 ms back at 16 kHz, labeled so: the stream's
        # end released the converter's tail.
        list_audio = [e for e in list_events if isinstance(e, AISpeechAudioOutputEvent)]
        assert {e.sample_rate_hertz for e in list_audio} == {16000}
        assert sum(len(e.audio) for e in list_audio) == 1600 * 2
        # Usage counts the caller's audio, at the caller's rate.
        assert session._int_audio_bytes_sent == 1600 * 2

    def test_rates_the_model_takes_pass_through(self) -> None:
        async def scenario() -> FakeSession:
            session = await FakeSpeechClient().open_session()
            assert isinstance(session, FakeSession)
            await session.send_audio(b"\x02\x00" * 10)
            return session

        session = _run(scenario())
        assert session.list_sent == [("audio", b"\x02\x00" * 10)]
        assert session.provider_config.input_format == session.config.input_format

    def test_turn_detection_defaults_to_the_preferred_mode(self) -> None:
        client = FakeSpeechClient()
        client.list_turn_modes = ["semantic", "server", "manual"]
        config = client.capabilities.provider_config(AISpeechSessionConfig())
        assert config.turn_detection == "semantic"

    def test_an_unsupported_turn_detection_is_refused(self) -> None:
        with pytest.raises(ValueError, match="no 'semantic' turn detection"):
            FakeSpeechClient().validate_session_config(
                AISpeechSessionConfig(turn_detection="semantic")
            )

    def test_end_user_turn_needs_manual_turn_detection(self) -> None:
        async def scenario() -> FakeSession:
            client = FakeSpeechClient()
            session = await client.open_session()
            with pytest.raises(ValueError, match="turn_detection='manual'"):
                await session.end_user_turn()
            client.list_turn_modes = ["server", "manual"]
            session_manual = await client.open_session(
                AISpeechSessionConfig(turn_detection="manual")
            )
            await session_manual.end_user_turn()
            await session.close()
            await session_manual.close()
            assert isinstance(session_manual, FakeSession)
            return session_manual

        assert ("end_turn", None) in _run(scenario()).list_sent

    def test_end_user_turn_sends_the_whole_turn(self) -> None:
        async def scenario() -> FakeSession:
            client = _resampling_client()
            client.list_turn_modes = ["manual"]
            session = await client.open_session(
                AISpeechSessionConfig(
                    turn_detection="manual",
                    input_format=AISpeechAudioFormat(sample_rate_hertz=16000),
                )
            )
            assert isinstance(session, FakeSession)
            session.event_hold_open = asyncio.Event()
            await session.send_audio(b"\x02\x00" * 1600)
            await session.end_user_turn()
            await session.close()
            return session

        session = _run(scenario())
        list_kinds = [kind for kind, _ in session.list_sent]
        assert list_kinds[-1] == "end_turn"
        # All 100 ms reached the model before the turn ended.
        int_sent = sum(len(pcm) for kind, pcm in session.list_sent if kind == "audio")
        assert int_sent == 2400 * 2

    def test_end_user_turn_never_splits_a_concurrent_chunk(self) -> None:
        async def scenario() -> FakeSession:
            client = _resampling_client()
            client.list_turn_modes = ["manual"]
            session = await client.open_session(
                AISpeechSessionConfig(
                    turn_detection="manual",
                    input_format=AISpeechAudioFormat(sample_rate_hertz=16000),
                )
            )
            assert isinstance(session, FakeSession)
            session.event_hold_open = asyncio.Event()
            await asyncio.gather(
                session.send_audio(b"\x02\x00" * 1600),
                session.end_user_turn(),
                session.send_audio(b"\x02\x00" * 1600),
            )
            await session.close()
            return session

        session = _run(scenario())
        int_end_turn = session.list_sent.index(("end_turn", None))
        # The turn holds exactly the first 100 ms; the second chunk waits
        # for the next turn.
        int_before = sum(
            len(pcm)
            for kind, pcm in session.list_sent[:int_end_turn]
            if kind == "audio"
        )
        assert int_before == 2400 * 2

    def test_calls_waiting_for_the_audio_lock_see_a_close(self) -> None:
        async def scenario() -> FakeSession:
            client = _resampling_client()
            client.list_turn_modes = ["manual"]
            session = await client.open_session(
                AISpeechSessionConfig(turn_detection="manual")
            )
            assert isinstance(session, FakeSession)
            session.event_hold_open = asyncio.Event()
            await session._lock_input_audio.acquire()
            task_audio = asyncio.create_task(session.send_audio(b"\x02\x00" * 4))
            task_turn = asyncio.create_task(session.end_user_turn())
            await asyncio.sleep(0)
            await session.close()
            session._lock_input_audio.release()
            for task in (task_audio, task_turn):
                with pytest.raises(AISpeechToSpeechSessionClosedError):
                    await task
            return session

        session = _run(scenario())
        assert session.list_sent == []
        assert session._int_audio_bytes_sent == 0

    def test_a_turn_end_releases_the_replys_last_audio(self) -> None:
        async def scenario() -> list[AISpeechEvent]:
            session = await _resampling_client().open_session(
                AISpeechSessionConfig(
                    output_format=AISpeechAudioFormat(sample_rate_hertz=16000)
                )
            )
            assert isinstance(session, FakeSession)
            session.list_events = [
                AISpeechAudioOutputEvent(
                    audio=b"\x01\x00" * 2400, sample_rate_hertz=24000
                ),
                AISpeechTurnEndEvent(),
            ]
            session.event_hold_open = asyncio.Event()
            task = asyncio.create_task(_collect(session))
            await asyncio.sleep(0.01)
            await session.close()
            return await task

        list_events = _run(scenario())
        int_turn_end = next(
            index
            for index, event in enumerate(list_events)
            if isinstance(event, AISpeechTurnEndEvent)
        )
        list_audio = [
            e
            for e in list_events[:int_turn_end]
            if isinstance(e, AISpeechAudioOutputEvent)
        ]
        # The whole reply arrives before turn_end.
        assert sum(len(e.audio) for e in list_audio) == 1600 * 2

    def test_an_interruption_drops_the_held_reply_audio(self) -> None:
        async def scenario() -> list[AISpeechEvent]:
            session = await _resampling_client().open_session(
                AISpeechSessionConfig(
                    output_format=AISpeechAudioFormat(sample_rate_hertz=16000)
                )
            )
            assert isinstance(session, FakeSession)
            session.list_events = [
                AISpeechAudioOutputEvent(
                    audio=b"\x00\x40" * 2400, sample_rate_hertz=24000
                ),
                AISpeechInterruptedEvent(),
                AISpeechAudioOutputEvent(
                    audio=b"\x01\x00" * 2400, sample_rate_hertz=24000
                ),
                AISpeechTurnEndEvent(),
            ]
            return await _collect(session)

        list_events = _run(scenario())
        int_interrupted = next(
            index
            for index, event in enumerate(list_events)
            if isinstance(event, AISpeechInterruptedEvent)
        )
        list_after = [
            e
            for e in list_events[int_interrupted:]
            if isinstance(e, AISpeechAudioOutputEvent)
        ]
        # Only the new reply's 100 ms; none of the interrupted one's tail.
        assert sum(len(e.audio) for e in list_after) == 1600 * 2
        assert max(abs(v) for v in array("h", list_after[0].audio)) < 0x100

    def test_context_overflow_is_refused_when_the_model_offers_no_choice(
        self,
    ) -> None:
        with pytest.raises(ValueError, match="does not let a session choose"):
            FakeSpeechClient().validate_session_config(
                AISpeechSessionConfig(context_overflow="truncate")
            )

    def test_context_overflow_defaults_to_the_models_first_mode(self) -> None:
        client = FakeSpeechClient()
        assert (
            client.capabilities.provider_config(
                AISpeechSessionConfig()
            ).context_overflow
            is None
        )
        client.list_overflow_modes = ["truncate", "error"]
        assert (
            client.capabilities.provider_config(
                AISpeechSessionConfig()
            ).context_overflow
            == "truncate"
        )
        client.validate_session_config(AISpeechSessionConfig(context_overflow="error"))

    def test_send_image_needs_a_model_that_takes_images(self) -> None:
        async def scenario() -> FakeSession:
            client = FakeSpeechClient()
            session = await client.open_session()
            with pytest.raises(NotImplementedError, match="does not accept images"):
                await session.send_image(b"\x89PNG", "image/png")
            await session.close()
            client.bool_images = True
            session_images = await client.open_session()
            with pytest.raises(ValueError, match="image/"):
                await session_images.send_image(b"\x89PNG", "text/plain")
            await session_images.send_image(b"\x89PNG", "image/png")
            await session_images.close()
            assert isinstance(session_images, FakeSession)
            return session_images

        assert ("image", (b"\x89PNG", "image/png")) in _run(scenario()).list_sent


# ── Cost ────────────────────────────────────────────────────────────────────


class TestCost:
    def test_speech_and_text_tokens_bill_at_their_own_rates(self) -> None:
        pricing = get_model_pricing(PROVIDER_BEDROCK, SONIC)
        usage = AISpeechUsage(
            input_speech_tokens=1_000_000,
            output_speech_tokens=1_000_000,
            input_text_tokens=1_000_000,
            output_text_tokens=1_000_000,
        )
        assert compute_speech_to_speech_cost(pricing, usage) == Decimal("18.08")

    def test_unpriced_model_costs_none(self) -> None:
        assert compute_speech_to_speech_cost(None, AISpeechUsage()) is None

    def test_cached_image_and_transcription_bill_at_their_own_rates(self) -> None:
        pricing = get_model_pricing(PROVIDER_OPENAI, "gpt-realtime-2.1")
        usage = AISpeechUsage(
            input_speech_tokens=1_000_000,
            cached_input_speech_tokens=500_000,
            input_text_tokens=1_000_000,
            cached_input_text_tokens=1_000_000,
            input_image_tokens=1_000_000,
            cached_input_image_tokens=0,
            transcription_audio_seconds=600.0,
        )
        # Audio: 0.5M at $32 plus 0.5M cached at $0.40. Text: 1M cached at
        # $0.40. Image: 1M at $5. Transcription: 10 minutes at $0.0045.
        assert compute_speech_to_speech_cost(pricing, usage) == Decimal("21.645")

    def test_cached_counts_above_the_input_are_capped(self) -> None:
        pricing = get_model_pricing(PROVIDER_OPENAI, "gpt-realtime-2.1")
        usage = AISpeechUsage(input_speech_tokens=10, cached_input_speech_tokens=50)
        # All 10 bill at the cached rate; the excess is ignored.
        assert compute_speech_to_speech_cost(pricing, usage) == Decimal("0.000004")

    def test_transcription_cost_keeps_exact_places(self) -> None:
        pricing = get_model_pricing(PROVIDER_OPENAI, "gpt-realtime-2.1")
        usage = AISpeechUsage(transcription_audio_seconds=4.0)
        assert str(compute_speech_to_speech_cost(pricing, usage)) == "0.00030"
        # A price that divides into a long decimal rounds to 10 places.
        assert pricing is not None and pricing.tiers is not None
        tier = next(t for t in pricing.tiers if t.label == "transcription")
        odd = pricing.model_copy(
            update={
                "tiers": [tier.model_copy(update={"per_unit_usd": Decimal("0.001")})]
            }
        )
        cost = compute_speech_to_speech_cost(
            odd, AISpeechUsage(transcription_audio_seconds=1.0)
        )
        assert cost == Decimal("0.0000166667")

    def test_without_a_transcription_tier_transcription_is_unpriced(self) -> None:
        pricing = get_model_pricing(PROVIDER_BEDROCK, SONIC)
        usage = AISpeechUsage(transcription_audio_seconds=60.0)
        assert compute_speech_to_speech_cost(pricing, usage) == Decimal("0")

    @pytest.mark.parametrize("str_model", [SONIC, "amazon.nova-2-sonic-v1:0"])
    def test_both_sonic_models_are_priced(self, str_model: str) -> None:
        pricing = get_model_pricing(PROVIDER_BEDROCK, str_model)
        assert pricing is not None and pricing.tiers is not None
        assert pricing.tiers[0].label == "text"


# ── Factory and config ──────────────────────────────────────────────────────


class TestFactory:
    def test_config_section_and_env_overlay_keys(self) -> None:
        config = AIModelsConfig.model_validate(
            {"speech_to_speech": {"engine": "nova-sonic", "model": SONIC}}
        )
        assert config.speech_to_speech.engine == "nova-sonic"
        assert config.speech_to_speech.model == SONIC

    def test_nova_sonic_takes_aws_credentials(self) -> None:
        assert credential_provider_for_engine("nova-sonic") == "aws"

    def test_an_empty_per_call_config_ignores_the_environment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("SPEECH_TO_SPEECH_ENGINE", "nova-sonic")
        with pytest.raises(ValueError, match="speech_to_speech.engine"):
            AIFactory.get_ai_speech_to_speech_client(config={})

    def test_engine_must_be_configured(self) -> None:
        with pytest.raises(ValueError, match="speech_to_speech.engine"):
            AIFactory.get_ai_speech_to_speech_client(config={})

    def test_unknown_engine(self) -> None:
        with pytest.raises(ValueError, match="Unsupported SPEECH_TO_SPEECH engine"):
            AIFactory.get_ai_speech_to_speech_client(
                config={"speech_to_speech": {"engine": "nope"}}
            )

    def test_denied_model_raises_the_policy_error(self) -> None:
        with pytest.raises(AiModelDeniedError) as info:
            AIFactory.get_ai_speech_to_speech_client(
                config={
                    "speech_to_speech": {"engine": "nova-sonic", "model": SONIC},
                    "deny": [f"nova-sonic:{SONIC}"],
                }
            )
        assert isinstance(info.value, ValueError)
        assert (info.value.engine, info.value.model) == ("nova-sonic", SONIC)
        assert info.value.reason

    def test_the_policy_error_survives_pickling(self) -> None:
        error = AiModelDeniedError("no", engine="e", model="m", reason="denied")
        copied = pickle.loads(pickle.dumps(error))
        assert isinstance(copied, AiModelDeniedError)
        assert (str(copied), copied.engine, copied.model, copied.reason) == (
            "no",
            "e",
            "m",
            "denied",
        )

    def test_an_extra_that_needs_a_newer_python_says_so(self) -> None:
        spec = DICT_TUPLE_AI_PROVIDER_REGISTRY[
            ("speech_to_speech", "nova-sonic")
        ].model_copy(update={"tuple_min_python": (99, 0)})
        str_message = _build_dependency_message(spec, "aws_sdk_bedrock_runtime")
        assert "needs Python 99.0 or later" in str_message
        assert "poetry add" not in str_message
