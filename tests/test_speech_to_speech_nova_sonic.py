"""
The Nova Sonic speech-to-speech engine (4.5.0): opening events, the output
event mapping (transcripts, barge-in, tool calls, usage), error mapping,
capabilities, and a whole session over a fake bidirectional stream. Needs
the bedrock_speech extra (Python 3.12+).
"""

from __future__ import annotations

import asyncio
import base64
import json
from typing import Any

import pytest

pytest.importorskip("aws_sdk_bedrock_runtime")

from ai_api_unified import AIFactory  # noqa: E402
from ai_api_unified.ai_base import AITool  # noqa: E402
from ai_api_unified.ai_credentials import AIAwsCredentials  # noqa: E402
from ai_api_unified.ai_provider_exceptions import (  # noqa: E402
    AiFallbackReason,
    AiProviderRequestError,
)
from ai_api_unified.speech_to_speech import (  # noqa: E402
    AISpeechHistoryMessage,
    AISpeechSessionConfig,
    AISpeechToSpeechSessionClosedError,
)
from ai_api_unified.speech_to_speech import (  # noqa: E402
    ai_bedrock_speech_to_speech as sonic_module,
)
from ai_api_unified.speech_to_speech.ai_bedrock_speech_to_speech import (  # noqa: E402
    AINovaSonicSpeechToSpeech,
    NovaSonicEventMapper,
    build_nova_sonic_setup_events,
    classify_nova_sonic_session_end,
    map_nova_sonic_error,
)

SONIC: str = "amazon.nova-2-5-sonic"


def _types(list_events: list[Any]) -> list[str]:
    return [event.type for event in list_events]


# ── Opening events ──────────────────────────────────────────────────────────


class TestSetupEvents:
    def _build(self, **kwargs: Any) -> list[dict[str, Any]]:
        return build_nova_sonic_setup_events(
            AISpeechSessionConfig(**kwargs),
            str_prompt_name="p",
            str_audio_content_name="a",
            str_default_voice_id="matthew",
        )

    def test_minimal_session(self) -> None:
        list_events = self._build()
        assert [next(iter(e)) for e in list_events] == [
            "sessionStart",
            "promptStart",
            "contentStart",
        ]
        dict_start = list_events[0]["sessionStart"]
        assert dict_start == {"inferenceConfiguration": {"maxTokens": 1024}}
        dict_audio_out = list_events[1]["promptStart"]["audioOutputConfiguration"]
        assert dict_audio_out["voiceId"] == "matthew"
        assert dict_audio_out["sampleRateHertz"] == 24000
        dict_mic = list_events[2]["contentStart"]
        assert (dict_mic["type"], dict_mic["role"], dict_mic["interactive"]) == (
            "AUDIO",
            "USER",
            True,
        )
        assert dict_mic["audioInputConfiguration"]["sampleRateHertz"] == 16000

    def test_options_reach_the_wire(self) -> None:
        tool = AITool(name="clock", description="time", input_schema={"type": "object"})
        list_events = self._build(
            system_prompt="Be brief.",
            history=[
                AISpeechHistoryMessage(role="user", text="hi"),
                AISpeechHistoryMessage(role="assistant", text="hello"),
            ],
            voice_id="tiffany",
            tools=[tool],
            tool_choice="*",
            temperature=0.5,
            top_p=0.9,
            max_output_tokens=200,
            turn_detection_sensitivity="low",
        )
        dict_start = list_events[0]["sessionStart"]
        assert dict_start["inferenceConfiguration"] == {
            "maxTokens": 200,
            "temperature": 0.5,
            "topP": 0.9,
        }
        assert dict_start["turnDetectionConfiguration"] == {
            "endpointingSensitivity": "LOW"
        }
        dict_prompt = list_events[1]["promptStart"]
        assert dict_prompt["audioOutputConfiguration"]["voiceId"] == "tiffany"
        assert dict_prompt["toolConfiguration"]["toolChoice"] == {"any": {}}
        dict_spec = dict_prompt["toolConfiguration"]["tools"][0]["toolSpec"]
        assert dict_spec["name"] == "clock"
        assert json.loads(dict_spec["inputSchema"]["json"]) == {"type": "object"}
        list_roles = [
            e["contentStart"]["role"] for e in list_events if "contentStart" in e
        ]
        assert list_roles == ["SYSTEM", "USER", "ASSISTANT", "USER"]
        list_texts = [
            e["textInput"]["content"] for e in list_events if "textInput" in e
        ]
        assert list_texts == ["Be brief.", "hi", "hello"]

    def test_named_tool_choice(self) -> None:
        tool = AITool(name="clock", description="time", input_schema={"type": "object"})
        dict_prompt = self._build(tools=[tool], tool_choice="clock")[1]["promptStart"]
        assert dict_prompt["toolConfiguration"]["toolChoice"] == {
            "tool": {"name": "clock"}
        }


# ── Output mapping ──────────────────────────────────────────────────────────


def _content_start(
    str_id: str, str_type: str, str_role: str, str_stage: str | None = None
) -> dict:
    dict_body: dict[str, Any] = {
        "contentId": str_id,
        "type": str_type,
        "role": str_role,
    }
    if str_stage is not None:
        dict_body["additionalModelFields"] = json.dumps({"generationStage": str_stage})
    return {"contentStart": dict_body}


class TestEventMapper:
    def _map(self, mapper: NovaSonicEventMapper, list_raw: list[dict]) -> list[Any]:
        list_out: list[Any] = []
        for dict_raw in list_raw:
            list_out.extend(mapper.map(dict_raw))
        return list_out

    def test_a_spoken_turn(self) -> None:
        mapper = NovaSonicEventMapper(int_output_sample_rate_hertz=24000)
        list_events = self._map(
            mapper,
            [
                {"completionStart": {}},
                {"userSpeechStart": {}},
                _content_start("u", "TEXT", "USER", "FINAL"),
                {"textOutput": {"contentId": "u", "role": "USER", "content": "hi"}},
                {"contentEnd": {"contentId": "u", "stopReason": "PARTIAL_TURN"}},
                {"userSpeechEnd": {}},
                _content_start("s", "TEXT", "ASSISTANT", "SPECULATIVE"),
                {
                    "textOutput": {
                        "contentId": "s",
                        "role": "ASSISTANT",
                        "content": "Hello.",
                    }
                },
                {"contentEnd": {"contentId": "s", "stopReason": "PARTIAL_TURN"}},
                _content_start("a", "AUDIO", "ASSISTANT"),
                {
                    "audioOutput": {
                        "contentId": "a",
                        "content": base64.b64encode(b"\x01\x02").decode(),
                    }
                },
                {"contentEnd": {"contentId": "a", "stopReason": "END_TURN"}},
                _content_start("f", "TEXT", "ASSISTANT", "FINAL"),
                {
                    "textOutput": {
                        "contentId": "f",
                        "role": "ASSISTANT",
                        "content": "Hello.",
                    }
                },
                {"contentEnd": {"contentId": "f", "stopReason": "END_TURN"}},
                {"someFutureEvent": {}},
            ],
        )
        assert _types(list_events) == [
            "user_speech_started",
            "transcript",
            "user_speech_ended",
            "transcript",
            "audio",
            "turn_end",
            "transcript",
        ]
        assert list_events[1].role == "user" and list_events[1].final
        assert list_events[3].role == "assistant" and not list_events[3].final
        assert list_events[4].audio == b"\x01\x02"
        assert list_events[4].sample_rate_hertz == 24000
        assert list_events[6].final and list_events[6].text == "Hello."

    def test_barge_in_reported_once_per_reply(self) -> None:
        mapper = NovaSonicEventMapper(int_output_sample_rate_hertz=24000)
        list_events = self._map(
            mapper,
            [
                _content_start("a", "AUDIO", "ASSISTANT"),
                _content_start("i", "TEXT", "ASSISTANT", "FINAL"),
                {
                    "textOutput": {
                        "contentId": "i",
                        "role": "ASSISTANT",
                        "content": '{ "interrupted" : true }',
                    }
                },
                {"contentEnd": {"contentId": "i", "stopReason": "INTERRUPTED"}},
                {"contentEnd": {"contentId": "a", "stopReason": "INTERRUPTED"}},
                _content_start("b", "AUDIO", "ASSISTANT"),
                {"contentEnd": {"contentId": "b", "stopReason": "INTERRUPTED"}},
            ],
        )
        assert _types(list_events) == ["interrupted", "interrupted"]

    def test_tool_use(self) -> None:
        mapper = NovaSonicEventMapper(int_output_sample_rate_hertz=24000)
        list_events = mapper.map(
            {
                "toolUse": {
                    "toolUseId": "t1",
                    "toolName": "clock",
                    "content": '{"zone": "UTC"}',
                }
            }
        )
        assert list_events[0].tool_call.id == "t1"
        assert list_events[0].tool_call.name == "clock"
        assert list_events[0].tool_call.input == {"zone": "UTC"}

    def test_tool_use_with_unparseable_input(self) -> None:
        mapper = NovaSonicEventMapper(int_output_sample_rate_hertz=24000)
        list_events = mapper.map(
            {"toolUse": {"toolUseId": "t", "toolName": "x", "content": "not json"}}
        )
        assert list_events[0].tool_call.input == {"raw": "not json"}

    def test_usage_totals(self) -> None:
        mapper = NovaSonicEventMapper(int_output_sample_rate_hertz=24000)
        list_events = mapper.map(
            {
                "usageEvent": {
                    "details": {
                        "total": {
                            "input": {"speechTokens": 254, "textTokens": 835},
                            "output": {"speechTokens": 54, "textTokens": 30},
                        }
                    }
                }
            }
        )
        usage = list_events[0].usage
        assert (usage.input_speech_tokens, usage.input_text_tokens) == (254, 835)
        assert (usage.output_speech_tokens, usage.output_text_tokens) == (54, 30)

    def test_braces_in_speech_are_not_a_barge_in(self) -> None:
        mapper = NovaSonicEventMapper(int_output_sample_rate_hertz=24000)
        mapper.map(_content_start("s", "TEXT", "ASSISTANT", "FINAL"))
        list_events = mapper.map(
            {
                "textOutput": {
                    "contentId": "s",
                    "role": "ASSISTANT",
                    "content": "{curly} text",
                }
            }
        )
        assert _types(list_events) == ["transcript"]


# ── Errors ──────────────────────────────────────────────────────────────────


def _sdk_error(str_name: str, str_message: str) -> Exception:
    class_error = type(str_name, (Exception,), {})
    exception = class_error(str_message)
    exception.message = str_message  # type: ignore[attr-defined]
    return exception


class TestErrorMapping:
    @pytest.mark.parametrize(
        ("str_name", "int_status", "reason"),
        [
            ("ThrottlingException", 429, AiFallbackReason.RATE_LIMITED),
            ("ServiceQuotaExceededException", 429, AiFallbackReason.QUOTA_EXHAUSTED),
            ("AccessDeniedException", 403, AiFallbackReason.AUTH_REJECTED),
            ("ServiceUnavailableException", 503, AiFallbackReason.UNAVAILABLE),
            ("ModelStreamErrorException", 424, AiFallbackReason.UNAVAILABLE),
        ],
    )
    def test_bedrock_errors(
        self, str_name: str, int_status: int, reason: AiFallbackReason
    ) -> None:
        error = map_nova_sonic_error(_sdk_error(str_name, "x"))
        assert isinstance(error, AiProviderRequestError)
        assert (error.status_code, error.fallback_reason) == (int_status, reason)
        assert error.provider_engine == "nova-sonic"

    def test_invalid_model_can_fall_back(self) -> None:
        error = map_nova_sonic_error(
            _sdk_error(
                "ValidationException", "The provided model identifier is invalid."
            )
        )
        assert error.status_code == 400
        assert error.fallback_reason is AiFallbackReason.MODEL_UNAVAILABLE

    def test_invalid_voice_is_the_callers_to_fix(self) -> None:
        error = map_nova_sonic_error(
            _sdk_error("ValidationException", "Received invalid id: 'nobody'.")
        )
        assert error.status_code == 400 and error.fallback_reason is None

    def test_transport_failure_has_no_status(self) -> None:
        error = map_nova_sonic_error(ConnectionError("reset"))
        assert error.status_code is None
        assert error.fallback_reason is AiFallbackReason.UNAVAILABLE

    def test_a_mapped_error_passes_through(self) -> None:
        original = AiProviderRequestError(
            "no creds",
            status_code=None,
            provider_engine="nova-sonic",
            fallback_reason=AiFallbackReason.AUTH_REJECTED,
        )
        assert map_nova_sonic_error(original) is original

    def test_the_sdk_wrapper_is_unwrapped(self) -> None:
        smithy_error = _sdk_error("SmithyError", "wrapped")
        smithy_error.__cause__ = _sdk_error("AccessDeniedException", "denied")
        error = map_nova_sonic_error(smithy_error)
        assert error.status_code == 403
        assert error.fallback_reason is AiFallbackReason.AUTH_REJECTED


# ── Engine and capabilities ─────────────────────────────────────────────────


class TestEngine:
    def test_factory_builds_the_engine(self) -> None:
        client = AIFactory.get_ai_speech_to_speech_client(
            config={
                "speech_to_speech": {"engine": "nova-sonic", "model": SONIC},
                "model_check": {"mode": "off"},
            }
        )
        assert isinstance(client, AINovaSonicSpeechToSpeech)
        assert client.PROVIDER_ENGINE_TOKEN == "nova-sonic"
        assert client.model == SONIC

    def test_a_per_call_config_is_not_overridden_by_the_environment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("SPEECH_TO_SPEECH_ENGINE", "nope")
        monkeypatch.setenv("SPEECH_TO_SPEECH_MODEL_NAME", "nope-model")
        client = AIFactory.get_ai_speech_to_speech_client(
            config={"speech_to_speech": {"engine": "nova-sonic", "model": SONIC}}
        )
        assert isinstance(client, AINovaSonicSpeechToSpeech)
        assert client.model == SONIC

    def test_default_model(self) -> None:
        assert AINovaSonicSpeechToSpeech().model == SONIC

    def test_per_call_aws_credentials_sign_the_stream(self) -> None:
        client = AINovaSonicSpeechToSpeech(
            aws_credentials=AIAwsCredentials(
                access_key_id="AKIDEXAMPLE",
                secret_access_key="secret",
                region="us-west-2",
            )
        )
        assert client.region == "us-west-2"
        assert client._boto_session_for_stream() is client._boto_session

    def test_capabilities(self) -> None:
        caps = AINovaSonicSpeechToSpeech(model="amazon.nova-2-sonic-v1:0").capabilities
        assert caps.context_window_length == 1_000_000
        assert caps.default_voice_id in caps.voice_ids
        assert {"tiffany", "matthew"} <= {v.voice_id for v in caps.voices if v.polyglot}
        assert caps.input_sample_rates == [8000, 16000, 24000]
        assert caps.max_session_seconds == 480
        assert caps.idle_timeout_seconds == 295
        assert caps.turn_detection_modes == ["server"]
        assert not caps.supports_image_input
        # Nova speaks every rate it accepts, so the session never converts.
        assert caps.native_input_sample_rates == []
        assert caps.native_output_sample_rates == []
        assert caps.supports_interruption and caps.supports_tool_use
        assert caps.pricing is not None
        assert AINovaSonicSpeechToSpeech().list_model_names() == [
            SONIC,
            "amazon.nova-2-sonic-v1:0",
        ]

    def test_unserved_region_refused_before_connecting(self) -> None:
        client = AINovaSonicSpeechToSpeech(region="eu-west-1")
        with pytest.raises(ValueError, match="eu-west-1"):
            asyncio.run(client.open_session())


# ── A whole session over a fake stream ──────────────────────────────────────


class FakeOutput:
    def __init__(self, list_raw: list[dict], queue: asyncio.Queue) -> None:
        self._queue = queue
        for dict_raw in list_raw:
            queue.put_nowait(dict_raw)

    async def receive(self) -> Any:
        dict_raw = await self._queue.get()
        if dict_raw is None:
            return None

        class _Value:
            bytes_ = json.dumps({"event": dict_raw}).encode()

        class _Result:
            value = _Value()

        return _Result()


class FakeInput:
    def __init__(self, stream: FakeStream) -> None:
        self._stream = stream

    async def send(self, chunk: Any) -> None:
        dict_event = json.loads(chunk.value.bytes_)["event"]
        if self._stream.exception_on_send is not None and "audioInput" in dict_event:
            raise self._stream.exception_on_send
        self._stream.list_sent.append(dict_event)
        if "sessionEnd" in dict_event:
            self._stream.queue.put_nowait(
                {
                    "usageEvent": {
                        "details": {
                            "total": {
                                "input": {"speechTokens": 5},
                                "output": {"speechTokens": 9},
                            }
                        }
                    }
                }
            )
            self._stream.queue.put_nowait({"completionEnd": {}})
            self._stream.queue.put_nowait(None)

    async def close(self) -> None:
        self._stream.bool_input_closed = True


class FakeStream:
    def __init__(self, list_raw: list[dict]) -> None:
        self.list_sent: list[dict] = []
        self.queue: asyncio.Queue = asyncio.Queue()
        self.input_stream = FakeInput(self)
        self._output = FakeOutput(list_raw, self.queue)
        self.bool_input_closed = False
        self.bool_closed = False
        self.bool_client_closed = False
        self.exception_on_send: Exception | None = None

    async def await_output(self) -> tuple[Any, FakeOutput]:
        return None, self._output

    async def close(self) -> None:
        self.bool_closed = True


class TestSessionOverFakeStream:
    def _patch(self, monkeypatch: pytest.MonkeyPatch, stream: FakeStream) -> None:
        class FakeSdkClient:
            def __init__(self, config: Any) -> None:
                pass

            async def invoke_model_with_bidirectional_stream(
                self, request: Any
            ) -> FakeStream:
                assert request.model_id == SONIC
                stream.bool_invoked = True  # type: ignore[attr-defined]
                return stream

            async def close(self) -> None:
                stream.bool_client_closed = True

        class FakeConfig:
            @staticmethod
            async def resolve(**kwargs: Any) -> Any:
                return kwargs

        monkeypatch.setattr(sonic_module, "AsyncBedrockRuntimeClient", FakeSdkClient)
        monkeypatch.setattr(sonic_module, "AsyncBedrockRuntimeConfig", FakeConfig)
        monkeypatch.setattr(sonic_module, "AWSCRTHTTPClient", lambda: None)

    def test_round_trip(self, monkeypatch: pytest.MonkeyPatch) -> None:
        stream = FakeStream(
            [
                _content_start("s", "TEXT", "ASSISTANT", "SPECULATIVE"),
                {
                    "textOutput": {
                        "contentId": "s",
                        "role": "ASSISTANT",
                        "content": "Hi.",
                    }
                },
                {"toolUse": {"toolUseId": "t1", "toolName": "clock", "content": "{}"}},
            ]
        )
        self._patch(monkeypatch, stream)

        async def scenario() -> tuple[list[Any], Any]:
            client = AINovaSonicSpeechToSpeech(region="us-east-1")
            session = await client.open_session(
                AISpeechSessionConfig(system_prompt="Be brief.")
            )
            await session.send_audio(b"\x01\x02")
            await session.send_text("typed")
            await session.send_tool_result("t1", {"time": "noon"})
            list_events: list[Any] = []

            async def read() -> None:
                async for event in session.events():
                    list_events.append(event)
                    if event.type == "tool_call":
                        await session.close()

            await asyncio.wait_for(read(), timeout=5)
            return list_events, session

        list_events, session = asyncio.run(scenario())
        assert _types(list_events) == ["transcript", "tool_call", "usage"]
        assert session.closed and session.usage.output_speech_tokens == 9
        list_names = [next(iter(e)) for e in stream.list_sent]
        assert list_names[:2] == ["sessionStart", "promptStart"]
        int_audio = list_names.index("audioInput")
        str_mic_name = stream.list_sent[int_audio]["audioInput"]["contentName"]
        assert (
            base64.b64decode(stream.list_sent[int_audio]["audioInput"]["content"])
            == b"\x01\x02"
        )
        list_tool = [e for e in stream.list_sent if "toolResult" in e]
        assert json.loads(list_tool[0]["toolResult"]["content"]) == {"time": "noon"}
        assert list_names[-3:] == ["contentEnd", "promptEnd", "sessionEnd"]
        assert stream.list_sent[-3]["contentEnd"]["contentName"] == str_mic_name
        assert stream.bool_input_closed and stream.bool_closed
        # The SDK client (its CRT event loop and connection) is released too.
        assert stream.bool_client_closed

    def test_unresolvable_credentials_raise_before_connecting(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stream = FakeStream([])
        self._patch(monkeypatch, stream)

        class NoCredentials:
            def get_credentials(self) -> None:
                return None

        monkeypatch.setattr(
            AINovaSonicSpeechToSpeech,
            "_boto_session_for_stream",
            lambda self: NoCredentials(),
        )

        async def scenario() -> None:
            await asyncio.wait_for(
                AINovaSonicSpeechToSpeech(region="us-east-1").open_session(),
                timeout=2,
            )

        with pytest.raises(AiProviderRequestError) as info:
            asyncio.run(scenario())
        assert info.value.fallback_reason == AiFallbackReason.AUTH_REJECTED
        assert not getattr(stream, "bool_invoked", False)

    def test_a_send_after_the_provider_ended_raises_the_closed_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stream = FakeStream([])
        stream.exception_on_send = OSError("Failed to write to stream.")
        self._patch(monkeypatch, stream)

        async def scenario() -> None:
            session = await AINovaSonicSpeechToSpeech(region="us-east-1").open_session()
            try:
                with pytest.raises(AISpeechToSpeechSessionClosedError):
                    await session.send_audio(b"\x00\x00")
            finally:
                await session.close()

        asyncio.run(scenario())

    def test_stream_error_maps_and_closes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stream = FakeStream([])

        async def failing_receive() -> Any:
            raise _sdk_error("ThrottlingException", "slow down")

        stream._output.receive = failing_receive  # type: ignore[method-assign]
        self._patch(monkeypatch, stream)

        async def scenario() -> Any:
            session = await AINovaSonicSpeechToSpeech(region="us-east-1").open_session()
            with pytest.raises(AiProviderRequestError) as info:
                async for _ in session.events():
                    pass
            return info.value, session

        error, session = asyncio.run(scenario())
        assert error.status_code == 429 and session.closed
        assert session.end_reason == "error"

    @pytest.mark.parametrize(
        ("str_name", "str_message", "float_open", "float_idle", "str_reason"),
        [
            ("ModelTimeoutException", "Model has timed out.", 481, 10, "time_limit"),
            ("ValidationException", "Invalid input request, fix.", 290, 290, "idle"),
        ],
    )
    def test_a_provider_limit_ends_the_session_cleanly(
        self,
        monkeypatch: pytest.MonkeyPatch,
        str_name: str,
        str_message: str,
        float_open: float,
        float_idle: float,
        str_reason: str,
    ) -> None:
        stream = FakeStream([])

        async def limit_receive() -> Any:
            raise _sdk_error(str_name, str_message)

        stream._output.receive = limit_receive  # type: ignore[method-assign]
        self._patch(monkeypatch, stream)

        async def scenario() -> Any:
            session = await AINovaSonicSpeechToSpeech(region="us-east-1").open_session()
            # Age the session as if it had run that long.
            session._float_started_monotonic -= float_open
            session._float_last_user_activity_monotonic -= float_idle
            async for _ in session.events():
                pass
            return session

        session = asyncio.run(scenario())
        assert session.closed and session._bool_recorded
        assert session.end_reason == str_reason

    def test_a_canceled_open_closes_the_stream(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stream = FakeStream([])
        self._patch(monkeypatch, stream)

        async def hang_start(self: Any, str_voice: str) -> None:
            await asyncio.Event().wait()

        monkeypatch.setattr(sonic_module.AINovaSonicSession, "_start", hang_start)

        async def scenario() -> None:
            task = asyncio.ensure_future(
                AINovaSonicSpeechToSpeech(region="us-east-1").open_session()
            )
            await asyncio.sleep(0.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(scenario())
        assert stream.bool_closed and stream.bool_client_closed

    def test_a_client_close_reports_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stream = FakeStream([])
        self._patch(monkeypatch, stream)

        async def scenario() -> Any:
            session = await AINovaSonicSpeechToSpeech(region="us-east-1").open_session()
            await session.close()
            return session

        assert asyncio.run(scenario()).end_reason == "client"


class TestSessionEndClassification:
    @pytest.mark.parametrize(
        ("str_name", "str_message", "float_open", "float_idle", "expected"),
        [
            # Nova's two limits.
            ("ModelTimeoutException", "timed out", 480.6, 5, "time_limit"),
            ("ValidationException", "Invalid input request", 290, 290, "idle"),
            (
                "ValidationException",
                "RequestId=x : Timed out waiting for audio bytes or interactive "
                "content. Please ensure gaps between audio bytes and interactive "
                "content are less than 295 seconds.",
                296,
                296,
                "idle",
            ),
            # A timeout well before the cap is a real failure.
            ("ModelTimeoutException", "timed out", 60, 5, None),
            # A validation error soon after input is the caller's to fix.
            ("ValidationException", "Invalid input request", 290, 20, None),
            ("ValidationException", "Received invalid id: 'x'.", 290, 290, None),
            ("ThrottlingException", "slow down", 480, 480, None),
        ],
    )
    def test_classifies_only_nova_limits(
        self,
        str_name: str,
        str_message: str,
        float_open: float,
        float_idle: float,
        expected: str | None,
    ) -> None:
        assert (
            classify_nova_sonic_session_end(
                _sdk_error(str_name, str_message),
                float_seconds_open=float_open,
                float_seconds_since_user_activity=float_idle,
                int_max_session_seconds=480,
            )
            == expected
        )
