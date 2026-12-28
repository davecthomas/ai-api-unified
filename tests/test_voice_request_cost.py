# tests/test_voice_request_cost.py
"""
Voice clients write a request cost record for each call: speech synthesis and
speech-to-text. No provider is reached.
"""

from __future__ import annotations

from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

pytest.importorskip("azure.cognitiveservices.speech")
pytest.importorskip("elevenlabs")
pytest.importorskip("google.cloud.speech_v1")
pytest.importorskip("pydub")

import httpx  # noqa: E402
import openai  # noqa: E402
from google.api_core import exceptions as gexc  # noqa: E402

from ai_api_unified import (  # noqa: E402
    collect_request_cost_reports,
    request_cost_scope,
    reset_request_id,
    set_request_id,
)
from ai_api_unified.ai_provider_exceptions import AiFallbackReason  # noqa: E402
from ai_api_unified.engine_models import (  # noqa: E402
    DEFAULT_ELEVENLABS_STT_MODEL,
    GOOGLE_CLOUD_STT_MODEL,
)
from ai_api_unified.middleware.observability_tags import (  # noqa: E402
    observability_tags,
)
from ai_api_unified.voice import ai_voice_google, ai_voice_openai  # noqa: E402
from tests.test_observability_tts_phase_f import (  # noqa: E402
    TEST_OPENAI_AUDIO_BYTES,
    TEST_OPENAI_MODEL,
    TEST_TEXT_TO_CONVERT,
    RecordingObservabilityMiddleware,
    _build_elevenlabs_voice_client,
    _build_google_voice_client,
    _build_openai_voice_client,
)

TRANSCRIPT: str = "the secret transcript"


def _openai_client(callable_create: Any = None) -> Any:
    return _build_openai_voice_client(
        middleware=RecordingObservabilityMiddleware(),
        callable_create=callable_create
        or (lambda **_: SimpleNamespace(content=TEST_OPENAI_AUDIO_BYTES)),
    )


def _openai_rejected_key() -> openai.AuthenticationError:
    request = httpx.Request("POST", "https://api.openai.com/v1/audio/transcriptions")
    return openai.AuthenticationError(
        "rejected", response=httpx.Response(401, request=request), body=None
    )


def _speak(client: Any) -> bytes:
    return client.text_to_voice(
        text_to_convert=TEST_TEXT_TO_CONVERT,
        voice=client.selected_voice,
        audio_format=client.default_audio_format,
    )


class TestSpeechSynthesis:
    def test_a_call_writes_one_record(self) -> None:
        client = _openai_client()
        client.set_config_identity("cfg-1", service="narrator")
        assert client.last_request_cost is None

        with collect_request_cost_reports() as list_reports:
            _speak(client)

        (report,) = list_reports
        assert client.last_request_cost is report
        assert report.operation == "text_to_voice" and report.status == "ok"
        assert report.tags["service"] == "narrator"
        (item,) = report.calls
        assert item.provider == "openai" and item.model == TEST_OPENAI_MODEL
        assert item.served

    def test_the_call_event_carries_the_callers_tags(self) -> None:
        client = _openai_client()
        with observability_tags({"customer": "acme"}):
            _speak(client)
        ((context, _),) = client._observability_middleware.list_after_events
        assert context.dict_tags["customer"] == "acme"
        assert context.dict_tags["request_id"] == client.last_request_cost.request_id

    def test_a_model_with_no_price_is_unpriced_not_free(self) -> None:
        client = _openai_client()
        client.selected_model = client.selected_model.model_copy(
            update={"name": "a-model-with-no-price"}
        )
        _speak(client)
        report = client.last_request_cost
        assert report.total_usd == 0
        assert report.billed_calls == 1 and report.unpriced_calls == 1

    def test_a_failure_writes_an_error_record(self) -> None:
        def _fail(**_: Any) -> Any:
            raise RuntimeError("provider down")

        client = _openai_client(_fail)
        with pytest.raises(RuntimeError):
            _speak(client)
        report = client.last_request_cost
        assert report.status == "error"
        assert report.failed_calls == 1 and report.billed_calls == 0

    def test_the_callers_request_id_is_used(self) -> None:
        client = _openai_client()
        token = set_request_id("caller-1")
        try:
            _speak(client)
        finally:
            reset_request_id(token)
        assert client.last_request_cost.request_id == "caller-1"

    def test_a_call_joins_the_callers_scope(self) -> None:
        client = _openai_client()
        with request_cost_scope("narrate-page") as scope:
            _speak(client)
            _speak(client)
        assert scope.report.operation == "narrate-page"
        assert len(scope.report.calls) == 2
        # Without served calls, a priced one would count as wasted.
        assert scope.report.calls[-1].served
        assert client.last_request_cost is None


class _FakeAudio:
    """Audio of a set length, sliced by milliseconds as pydub's segments are."""

    frame_rate: int = 16_000

    def __init__(self, int_ms: int) -> None:
        self.int_ms = int_ms
        self.duration_seconds = int_ms / 1000

    def __len__(self) -> int:
        return self.int_ms

    def __getitem__(self, part: slice) -> _FakeAudio:
        return _FakeAudio(min(part.stop, self.int_ms) - part.start)

    def export(self, buffer: Any, format: str) -> None:
        buffer.write(b"wav")


class TestSpeechToText:
    def _openai(self, monkeypatch: pytest.MonkeyPatch, create: Any) -> Any:
        monkeypatch.setattr(
            ai_voice_openai, "decode_audio", lambda audio: _FakeAudio(40_000)
        )
        client = _openai_client()
        client.client.audio.transcriptions = SimpleNamespace(create=create)
        return client

    def test_openai_writes_one_record_for_all_its_chunks(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        create = Mock(return_value=TRANSCRIPT)
        client = self._openai(monkeypatch, create)
        assert TRANSCRIPT in client.speech_to_text(b"audio")
        assert create.call_count == 2

        report = client.last_request_cost
        assert report.operation == "speech_to_text"
        (item,) = report.calls
        assert item.provider == "openai" and item.model == client.STT_MODEL
        # Two windows, of 30 s and 15 s.
        assert item.billed and item.served
        assert item.usd_cost == Decimal("45") * Decimal("0.0045") / 60
        assert TRANSCRIPT not in report.model_dump_json()

    def test_audio_transcribed_before_a_failure_is_billed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = self._openai(
            monkeypatch, Mock(side_effect=[TRANSCRIPT, _openai_rejected_key()])
        )
        with pytest.raises(RuntimeError, match="OpenAI API error"):
            client.speech_to_text(b"audio")

        report = client.last_request_cost
        (item,) = report.calls
        assert item.outcome == "error"
        assert report.billed_calls == 1 and report.unpriced_calls == 0
        assert item.usd_cost == Decimal("30") * Decimal("0.0045") / 60
        assert item.fallback_reason == AiFallbackReason.AUTH_REJECTED.value
        assert TRANSCRIPT not in report.model_dump_json()

    def test_audio_of_no_length_sends_no_request_and_is_not_billed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        create = Mock()
        client = self._openai(monkeypatch, create)
        monkeypatch.setattr(
            ai_voice_openai, "decode_audio", lambda audio: _FakeAudio(0)
        )
        assert client.speech_to_text(b"audio") == ""
        create.assert_not_called()
        report = client.last_request_cost
        assert report.billed_calls == 0 and report.unpriced_calls == 0

    def test_a_failure_before_any_answer_is_not_billed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = self._openai(monkeypatch, Mock(side_effect=_openai_rejected_key()))
        with pytest.raises(RuntimeError):
            client.speech_to_text(b"audio")
        report = client.last_request_cost
        assert report.billed_calls == 0 and report.failed_calls == 1

    def test_the_event_holds_no_transcript(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = self._openai(monkeypatch, Mock(return_value=TRANSCRIPT))
        client.speech_to_text(b"audio")
        ((context, summary),) = client._observability_middleware.list_after_events
        assert context.capability == "speech_to_text"
        assert TRANSCRIPT not in repr(context) + repr(summary)

    def test_audio_that_does_not_decode_writes_no_record(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = _openai_client()

        def _refuse(audio: bytes) -> Any:
            raise RuntimeError("not audio")

        monkeypatch.setattr(ai_voice_openai, "decode_audio", _refuse)
        with pytest.raises(RuntimeError):
            client.speech_to_text(b"audio")
        assert client.last_request_cost is None

    def _google(
        self, monkeypatch: pytest.MonkeyPatch, int_ms: int, recognize: Any
    ) -> Any:
        monkeypatch.setattr(
            ai_voice_google, "decode_audio", lambda audio: _FakeAudio(int_ms)
        )
        client = _build_google_voice_client(
            middleware=RecordingObservabilityMiddleware(),
            callable_synthesize=Mock(),
        )
        object.__setattr__(client, "_create_stt_client", lambda: Mock())
        object.__setattr__(client, "_recognize_with_retry", recognize)
        return client

    def test_google_cloud_failure_says_why(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The first window is silence: no text, but Google still billed it.
        client = self._google(
            monkeypatch,
            100_000,
            Mock(side_effect=[SimpleNamespace(results=[]), gexc.Forbidden("no")]),
        )
        with pytest.raises(gexc.Forbidden):
            client.speech_to_text(b"audio")
        (item,) = client.last_request_cost.calls
        assert item.error_type == "Forbidden"
        assert item.fallback_reason == AiFallbackReason.AUTH_REJECTED.value
        assert item.billed and item.usd_cost == Decimal("0.012")

    def test_google_cloud_names_its_transcription_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        response = SimpleNamespace(
            results=[
                SimpleNamespace(alternatives=[SimpleNamespace(transcript=TRANSCRIPT)])
            ]
        )
        client = self._google(monkeypatch, 10_000, Mock(return_value=response))
        assert TRANSCRIPT in client.speech_to_text(b"audio")
        (item,) = client.last_request_cost.calls
        assert item.provider == "google" and item.model == GOOGLE_CLOUD_STT_MODEL
        assert item.usd_cost == Decimal("0.004")

    @pytest.mark.parametrize(("seconds", "usd"), [(1800.0, "0.1"), (None, None)])
    def test_elevenlabs_names_its_transcription_model(
        self, seconds: float | None, usd: str | None
    ) -> None:
        client = _build_elevenlabs_voice_client(
            middleware=RecordingObservabilityMiddleware(), callable_stream=Mock()
        )
        client.client.speech_to_text = SimpleNamespace(
            convert=lambda **_: SimpleNamespace(
                text=TRANSCRIPT, transcription_id="tr-1", audio_duration_secs=seconds
            )
        )
        assert client.speech_to_text(b"audio") == TRANSCRIPT
        (item,) = client.last_request_cost.calls
        assert item.provider == "elevenlabs"
        assert item.model == DEFAULT_ELEVENLABS_STT_MODEL
        assert item.provider_response_id == "tr-1"
        if usd is None:
            # The answer did not say how long the audio was.
            assert item.unpriced
        else:
            assert round(item.usd_cost, 10) == Decimal(usd)
