# tests/test_voice_audio_chunks.py
"""
stream_audio_chunks() yields speech as the provider makes it: which models
support it, what the caller receives, retries, early stops, and the cost
record. No provider is reached.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator
from typing import Any
from unittest.mock import Mock, patch

import pytest

pytest.importorskip("google.genai")
pytest.importorskip("google.cloud.texttospeech")
pytest.importorskip("google.cloud.speech_v1p1beta1")
pytest.importorskip("pydub")

from google.genai import errors as gerr  # noqa: E402

from ai_api_unified import get_model_catalog, request_cost_scope  # noqa: E402
from ai_api_unified.ai_provider_exceptions import (  # noqa: E402
    AiProviderCapabilityUnsupportedError,
    AiProviderRequestError,
)
from ai_api_unified.middleware.observability_runtime import (  # noqa: E402
    get_observability_context,
)
from ai_api_unified.voice.ai_voice_google import AIVoiceGoogle  # noqa: E402
from tests.test_observability_tts_phase_f import (  # noqa: E402
    RecordingObservabilityMiddleware,
)
from tests.test_voice_google_gemini_api_tts import (  # noqa: E402
    _genai_response,
    _voice,
)

PCM_MIME: str = "audio/l16; rate=24000; channels=1"
TEXT: str = "The train leaves at nine."


class _Provider:
    """A Gemini client whose streams are set by the test."""

    def __init__(self, *streams: Callable[[], Iterator[Any]]) -> None:
        self.list_requests: list[dict[str, Any]] = []
        self.int_closed: int = 0
        self._list_streams: list[Callable[[], Iterator[Any]]] = list(streams)
        self.models = self

    def generate_content_stream(self, **kwargs: Any) -> Iterator[Any]:
        self.list_requests.append(kwargs)
        stream = self._list_streams.pop(0)
        try:
            yield from stream()
        finally:
            self.int_closed += 1


def _pieces(*list_audio: bytes, mime: str = PCM_MIME) -> Callable[[], Iterator[Any]]:
    def _stream() -> Iterator[Any]:
        for bytes_audio in list_audio:
            yield _genai_response(bytes_audio, mime)
        # The last response has usage and no audio.
        yield Mock(candidates=[])

    return _stream


def _failing(*list_audio: bytes, code: int = 503) -> Callable[[], Iterator[Any]]:
    def _stream() -> Iterator[Any]:
        for bytes_audio in list_audio:
            yield _genai_response(bytes_audio, PCM_MIME)
        raise gerr.ServerError(code, {"error": {"code": code, "message": "down"}})

    return _stream


@pytest.fixture
def voice() -> Iterator[AIVoiceGoogle]:
    client: AIVoiceGoogle = _voice()
    client.initial_delay = 0.0
    client.max_jitter = 0.0
    client._observability_middleware = RecordingObservabilityMiddleware()
    yield client


def _use(client: AIVoiceGoogle, provider: _Provider) -> None:
    client._genai_tts_client = provider


class TestWhatTheCallerReceives:
    def test_audio_arrives_piece_by_piece(self, voice: AIVoiceGoogle) -> None:
        list_sent: list[bytes] = []

        def _stream() -> Iterator[Any]:
            for bytes_audio in (b"aa", b"bb", b"cc"):
                list_sent.append(bytes_audio)
                yield _genai_response(bytes_audio, PCM_MIME)

        provider = _Provider(_stream)
        _use(voice, provider)
        chunks = voice.stream_audio_chunks(TEXT)
        assert provider.list_requests == []
        assert next(chunks) == b"aa"
        # The rest has not been read, so the caller is not kept waiting.
        assert list_sent == [b"aa"]
        assert list(chunks) == [b"bb", b"cc"]
        assert provider.int_closed == 1

    def test_the_request_names_the_text_voice_and_delivery(
        self, voice: AIVoiceGoogle
    ) -> None:
        provider = _Provider(_pieces(b"aa"))
        _use(voice, provider)
        voice.selected_voice = next(
            v for v in voice.list_available_voices if v.voice_id == "Puck"
        )
        list(voice.stream_audio_chunks(f" {TEXT} ", emotion_prompt=" calm "))
        (request,) = provider.list_requests
        (part,) = request["contents"][0].parts
        assert request["model"] == "gemini-3.8-flash-tts"
        assert part.text == TEXT and part.speech_metadata.style == "calm"
        speech = request["config"].speech_config
        assert speech.voice_config.prebuilt_voice_config.voice_name == "Puck"

    @pytest.mark.parametrize(
        "str_mime",
        [
            "audio/wav",
            "audio/mulaw",
            "audio/l16; rate=48000",
            "audio/l16; rate=24000; channels=2",
            "audio/l160; rate=24000",
            "audio/L16;RATE=48000",
            'audio/L16;rate="48000"',
            "",
        ],
    )
    def test_audio_in_another_format_is_an_error(
        self, voice: AIVoiceGoogle, str_mime: str
    ) -> None:
        _use(voice, _Provider(_pieces(b"aa", mime=str_mime)))
        with pytest.raises(RuntimeError, match="not 24 kHz PCM"):
            next(voice.stream_audio_chunks(TEXT))
        # Gemini made the audio, so it bills it.
        assert voice.last_request_cost.billed_calls == 1

    @pytest.mark.parametrize(
        "str_mime",
        [
            "audio/L16;codec=pcm;rate=24000",
            'audio/L16; Rate="24000"; Channels=1',
            "audio/l16",
            PCM_MIME,
        ],
    )
    def test_each_way_to_name_the_format_is_accepted(
        self, voice: AIVoiceGoogle, str_mime: str
    ) -> None:
        _use(voice, _Provider(_pieces(b"aa", mime=str_mime)))
        assert list(voice.stream_audio_chunks(TEXT)) == [b"aa"]

    def test_the_model_checked_is_the_model_used(self, voice: AIVoiceGoogle) -> None:
        provider = _Provider(_pieces(b"aa"))
        _use(voice, provider)
        chunks = voice.stream_audio_chunks(TEXT)
        voice.selected_model = next(
            m
            for m in voice.list_models_capabilities
            if m.name == "gemini-3.8-flash-lite-tts"
        )
        list(chunks)
        assert provider.list_requests[0]["model"] == "gemini-3.8-flash-tts"
        (item,) = voice.last_request_cost.calls
        assert item.model == "gemini-3.8-flash-tts"

    def test_a_stream_with_no_audio_is_an_error(self, voice: AIVoiceGoogle) -> None:
        _use(voice, _Provider(_pieces()))
        with pytest.raises(RuntimeError, match="returned no audio"):
            list(voice.stream_audio_chunks(TEXT))


class TestFailures:
    def test_a_failure_before_any_audio_is_retried(self, voice: AIVoiceGoogle) -> None:
        provider = _Provider(_failing(), _pieces(b"aa", b"bb"))
        _use(voice, provider)
        assert list(voice.stream_audio_chunks(TEXT)) == [b"aa", b"bb"]
        assert len(provider.list_requests) == 2

    def test_a_failure_after_audio_is_raised_typed_and_billed(
        self, voice: AIVoiceGoogle
    ) -> None:
        provider = _Provider(_failing(b"aa"), _pieces(b"never"))
        _use(voice, provider)
        list_received: list[bytes] = []
        with pytest.raises(AiProviderRequestError) as caught:
            for chunk in voice.stream_audio_chunks(TEXT):
                list_received.append(chunk)
        assert list_received == [b"aa"] and len(provider.list_requests) == 1
        assert caught.value.status_code == 503
        report = voice.last_request_cost
        assert report.status == "error"
        assert report.billed_calls == 1 and report.unpriced_calls == 1

    def test_a_failure_with_no_audio_is_not_billed(self, voice: AIVoiceGoogle) -> None:
        voice.max_retries = 0
        _use(voice, _Provider(_failing()))
        with pytest.raises(AiProviderRequestError):
            list(voice.stream_audio_chunks(TEXT))
        assert voice.last_request_cost.failed_calls == 1
        assert voice.last_request_cost.billed_calls == 0


class TestRefusedBeforeAnyRequest:
    def test_blank_text(self, voice: AIVoiceGoogle) -> None:
        with pytest.raises(ValueError, match="empty"):
            voice.stream_audio_chunks("  ")

    def test_a_model_that_returns_audio_whole(self, voice: AIVoiceGoogle) -> None:
        voice.selected_model = next(
            m for m in voice.list_models_capabilities if m.name == "gemini-2.5-pro-tts"
        )
        with pytest.raises(
            AiProviderCapabilityUnsupportedError, match="gemini-2.5-pro-tts"
        ):
            voice.stream_audio_chunks(TEXT)

    def test_a_model_models_json_denies(self, voice: AIVoiceGoogle) -> None:
        voice.set_model_policy(Mock(side_effect=PermissionError("denied")))
        with pytest.raises(PermissionError):
            voice.stream_audio_chunks(TEXT)


class TestStoppingEarly:
    def test_closing_ends_the_request_and_records_it(
        self, voice: AIVoiceGoogle
    ) -> None:
        provider = _Provider(_pieces(b"aa", b"bb", b"cc"))
        _use(voice, provider)
        chunks = voice.stream_audio_chunks(TEXT)
        next(chunks)
        chunks.close()
        assert provider.int_closed == 1
        assert voice.last_request_cost.billed_calls == 1
        ((_, summary),) = voice._observability_middleware.list_after_events
        assert summary.dict_metadata["stream_completed"] is False
        assert summary.dict_metadata["output_audio_byte_count"] == 2

    def test_closing_the_async_stream_ends_the_request_at_once(
        self, voice: AIVoiceGoogle
    ) -> None:
        def _endless() -> Iterator[Any]:
            while True:
                yield _genai_response(b"aa", PCM_MIME)

        provider = _Provider(_endless)
        _use(voice, provider)

        async def _run() -> None:
            chunks = voice.astream_audio_chunks(TEXT)
            assert await anext(chunks) == b"aa"
            await chunks.aclose()
            assert provider.int_closed == 1

        asyncio.run(_run())
        assert voice.last_request_cost.billed_calls == 1


class TestRecords:
    def test_a_finished_stream_writes_one_record_and_event(
        self, voice: AIVoiceGoogle
    ) -> None:
        voice.set_config_identity("cfg-1", service="narrator")
        _use(voice, _Provider(_pieces(b"aa", b"bbbb")))
        list(voice.stream_audio_chunks(TEXT, emotion_prompt="calm"))
        report = voice.last_request_cost
        assert report.operation == "stream_audio_chunks" and report.status == "ok"
        assert report.tags["service"] == "narrator"
        (item,) = report.calls
        assert item.model == "gemini-3.8-flash-tts" and item.served
        ((context, summary),) = voice._observability_middleware.list_after_events
        assert context.dict_tags["service"] == "narrator"
        assert context.dict_metadata["streaming_mode"] is True
        assert context.dict_metadata["emotion_prompt_char_count"] == 4
        assert summary.dict_metadata["output_audio_byte_count"] == 6
        assert summary.dict_metadata["stream_chunk_count"] == 2
        assert summary.dict_metadata["stream_completed"] is True
        assert TEXT not in str(context) and TEXT not in str(summary)

    def test_a_call_between_chunks_is_its_own_request(
        self, voice: AIVoiceGoogle
    ) -> None:
        voice.set_config_identity("cfg-1", service="narrator")
        _use(voice, _Provider(_pieces(b"aa", b"bb")))
        chunks = voice.stream_audio_chunks(TEXT)
        next(chunks)
        assert get_observability_context().tags == {}
        with request_cost_scope("another-call") as scope:
            pass
        assert scope.bool_owner
        assert list(chunks) == [b"bb"]
        assert voice.last_request_cost.status == "ok"

    def test_a_stream_joins_the_callers_scope(self, voice: AIVoiceGoogle) -> None:
        voice.set_config_identity("cfg-1", service="narrator")
        _use(voice, _Provider(_pieces(b"aa"), _pieces(b"bb")))
        with request_cost_scope("narrate-page") as scope:
            list(voice.stream_audio_chunks(TEXT))
            list(voice.stream_audio_chunks(TEXT))
        assert len(scope.report.calls) == 2 and scope.report.calls[-1].served
        assert voice.last_request_cost is None
        for context, _ in voice._observability_middleware.list_after_events:
            assert context.dict_tags["service"] == "narrator"


def test_each_model_reports_what_the_catalog_does(voice: AIVoiceGoogle) -> None:
    dict_catalog = {
        model.model: use.speech
        for model in get_model_catalog().models
        for use in model.uses
        if "google" in use.engines and use.speech is not None
    }
    for model in voice.list_models_capabilities:
        capabilities = model.capabilities
        assert capabilities.supports_audio_chunks is (
            dict_catalog[model.name].supports_audio_chunks
        ), model.name
    assert voice.selected_model.capabilities.audio_chunk_format.key == "pcm_24000"
    assert voice.selected_model.capabilities.model_dump()["supports_audio_chunks"]


def test_stream_audio_uses_the_selected_voice(voice: AIVoiceGoogle) -> None:
    voice.selected_voice = next(
        v for v in voice.list_available_voices if v.voice_id == "Puck"
    )
    with patch.object(
        AIVoiceGoogle, "_synthesize_audio_bytes", return_value=b"x"
    ) as synthesize:
        voice.stream_audio(TEXT)
    assert synthesize.call_args.kwargs["voice"].voice_id == "Puck"
