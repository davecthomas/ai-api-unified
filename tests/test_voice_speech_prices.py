# tests/test_voice_speech_prices.py
"""
What a speech call costs, on every engine: the published price of each model,
the rates Google starts on 2027-01-01, and the errors for speech Gemini ends
before the text does. No provider is reached.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Iterator
from contextlib import nullcontext
from datetime import date, datetime, timezone
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest

pytest.importorskip("azure.cognitiveservices.speech")
pytest.importorskip("elevenlabs")
pytest.importorskip("google.genai")
pytest.importorskip("google.cloud.texttospeech")
pytest.importorskip("google.cloud.speech_v1p1beta1")
pytest.importorskip("pydub")

from google.genai import types as genai_types  # noqa: E402

from ai_api_unified.ai_provider_exceptions import (  # noqa: E402
    AiProviderRefusalError,
    AiProviderRequestError,
)
from ai_api_unified.model_catalog import (  # noqa: E402
    AIModelCapability,
    get_model_catalog,
)
from ai_api_unified.pricing import (  # noqa: E402
    DICT_MODEL_INFO,
    get_model_pricing,
    pricing_registry,
)
from ai_api_unified.voice import ai_voice_azure, ai_voice_openai  # noqa: E402
from ai_api_unified.voice.ai_voice_azure import (  # noqa: E402
    AIVoiceAzure,
    AIVoiceSelectionAzure,
)
from ai_api_unified.voice.ai_voice_base import AIVoiceDialogueTurn  # noqa: E402
from ai_api_unified.voice.ai_voice_google import AIVoiceGoogle  # noqa: E402
from ai_api_unified.voice.speech_answer import current_speech_answer  # noqa: E402
from tests.test_observability_tts_phase_f import (  # noqa: E402
    RecordingObservabilityMiddleware,
    _build_elevenlabs_voice_client,
    _build_openai_voice_client,
)
from tests.test_voice_google_gemini_api_tts import _pcm, _voice, _wav  # noqa: E402

PCM_MIME: str = "audio/l16; rate=24000; channels=1"
TEXT: str = "The train leaves at nine."
FLASH: str = "gemini-3.8-flash-tts"
BEFORE: date = date(2026, 12, 31)
AFTER: date = date(2027, 1, 1)
# 20 text tokens in and 200 audio tokens out.
USD_FLASH_BEFORE: Decimal = Decimal("0.00181")
USD_FLASH_AFTER: Decimal = Decimal("0.00362")
TUPLE_CUT_OFF: tuple[tuple[str, type[Exception]], ...] = (
    ("SAFETY", AiProviderRefusalError),
    ("PROHIBITED_CONTENT", AiProviderRefusalError),
    ("MAX_TOKENS", AiProviderRequestError),
    ("OTHER", AiProviderRequestError),
)


@pytest.fixture(autouse=True)
def today(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Sets the day prices are read for; 2026-12-31 unless a test says."""

    def _set(day: date) -> None:
        clock = Mock(wraps=datetime)
        clock.now.side_effect = lambda tz=None: datetime(
            day.year, day.month, day.day, 12, tzinfo=timezone.utc
        )
        monkeypatch.setattr(pricing_registry, "datetime", clock)

    _set(BEFORE)
    return _set


def _response(
    bytes_audio: bytes | None,
    str_finish: str | None = None,
    int_input: int | None = 20,
    int_output: int | None = 200,
) -> genai_types.GenerateContentResponse:
    """The SDK's own response type, so its enums are the real ones."""
    list_parts: list[genai_types.Part] = (
        [
            genai_types.Part(
                inline_data=genai_types.Blob(data=bytes_audio, mime_type=PCM_MIME)
            )
        ]
        if bytes_audio
        else []
    )
    return genai_types.GenerateContentResponse(
        candidates=[
            genai_types.Candidate(
                content=genai_types.Content(role="model", parts=list_parts),
                finish_reason=str_finish,
            )
        ],
        usage_metadata=(
            genai_types.GenerateContentResponseUsageMetadata(
                prompt_token_count=int_input, candidates_token_count=int_output
            )
            if int_input is not None
            else None
        ),
        model_version=FLASH,
        response_id="resp-1",
    )


class _Gemini:
    """A Gemini client that answers whole and streamed calls alike."""

    def __init__(self, str_finish: str = "STOP", bool_usage: bool = True) -> None:
        self.models = self
        self.str_finish = str_finish
        self.int_input: int | None = 20 if bool_usage else None

    def generate_content(self, **_: Any) -> Any:
        return _response(_pcm(24_000, 0.1), self.str_finish, self.int_input)

    def generate_content_stream(self, **_: Any) -> Iterator[Any]:
        # Gemini's counts grow with the audio.
        yield _response(_pcm(24_000, 0.1), None, self.int_input, 50)
        yield _response(_pcm(24_000, 0.1), None, self.int_input, 120)
        yield _response(None, self.str_finish, self.int_input, 200)


def _google(gemini: _Gemini | None = None, str_model: str = FLASH) -> AIVoiceGoogle:
    voice: AIVoiceGoogle = _voice()
    voice.selected_model = next(
        m for m in voice.list_models_capabilities if m.name == str_model
    )
    voice._observability_middleware = RecordingObservabilityMiddleware()
    voice._genai_tts_client = gemini or _Gemini()
    return voice


def _wav_format(voice: AIVoiceGoogle) -> Any:
    return next(f for f in voice.list_output_formats if f.key.startswith("wav"))


def _whole(voice: AIVoiceGoogle) -> bytes:
    return voice.text_to_voice(
        text_to_convert=TEXT,
        voice=voice.get_default_voice(),
        audio_format=_wav_format(voice),
    )


def _dialogue_args(voice: AIVoiceGoogle) -> tuple[Any, Any]:
    list_voices = voice.list_available_voices[:2]
    return (
        [AIVoiceDialogueTurn(speaker=s, text=TEXT) for s in ("Ann", "Bo")],
        dict(zip(("Ann", "Bo"), list_voices)),
    )


def _whole_dialogue(voice: AIVoiceGoogle) -> bytes:
    return voice.dialogue_to_voice(
        *_dialogue_args(voice), audio_format=_wav_format(voice)
    )


def _stream(voice: AIVoiceGoogle) -> list[bytes]:
    return list(voice.stream_audio_chunks(TEXT))


def _stream_dialogue(voice: AIVoiceGoogle) -> list[bytes]:
    return list(voice.stream_dialogue_chunks(*_dialogue_args(voice)))


TUPLE_WAYS: tuple[Any, ...] = (_whole, _whole_dialogue, _stream, _stream_dialogue)


class TestEveryModelHasAPrice:
    # Azure publishes no price for the HD form of the OpenAI voices.
    SET_NO_PUBLISHED_PRICE: frozenset[tuple[str, str]] = frozenset(
        {("azure", "openai_hd")}
    )

    @pytest.mark.parametrize(
        "capability",
        [AIModelCapability.TEXT_TO_SPEECH, AIModelCapability.SPEECH_TO_TEXT],
    )
    def test_no_speech_model_lacks_one(self, capability: AIModelCapability) -> None:
        set_unpriced: set[tuple[str, str]] = {
            (model.provider, model.model)
            for model in get_model_catalog().models
            for use in model.uses
            if use.capability is capability and use.pricing is None
            # Its price page lists none; it is superseded by scribe_v2.
            and model.model != "scribe_v1"
        }
        assert set_unpriced <= self.SET_NO_PUBLISHED_PRICE


class TestScheduledRates:
    def test_the_rates_change_on_their_day(self, today: Any) -> None:
        assert get_model_pricing("google", FLASH).token_rates.output_per_1m == 9
        today(AFTER)
        pricing = get_model_pricing("google", FLASH)
        assert pricing.token_rates.input_per_1m == 1
        assert pricing.token_rates.output_per_1m == 18
        assert pricing.effective_date == AFTER and pricing.upcoming is None

    def test_both_models_double(self) -> None:
        for str_model in (FLASH, "gemini-3.8-flash-lite-tts"):
            pricing = DICT_MODEL_INFO[("google", str_model)].pricing
            rates, later = pricing.token_rates, pricing.upcoming.token_rates
            assert later.input_per_1m == 2 * rates.input_per_1m
            assert later.output_per_1m == 2 * rates.output_per_1m

    def test_the_catalog_shows_the_change_before_it_happens(self) -> None:
        use = next(
            use
            for model in get_model_catalog().models
            if model.model == FLASH
            for use in model.uses
        )
        assert use.pricing.upcoming.effective_date == AFTER


class TestGeminiCost:
    @pytest.mark.parametrize("way", TUPLE_WAYS)
    @pytest.mark.parametrize(
        ("day", "usd"), [(BEFORE, USD_FLASH_BEFORE), (AFTER, USD_FLASH_AFTER)]
    )
    def test_each_way_of_speaking(
        self, today: Any, way: Any, day: date, usd: Decimal
    ) -> None:
        today(day)
        voice = _google()
        way(voice)
        report = voice.last_request_cost
        (item,) = report.calls
        assert report.total_usd == usd and report.unpriced_calls == 0
        assert not item.estimated
        assert item.provider_reported_model == FLASH
        assert item.provider_response_id == "resp-1"

    def test_a_stream_stopped_early_is_an_estimate(self) -> None:
        voice = _google()
        chunks = voice.stream_audio_chunks(TEXT)
        next(chunks)
        next(chunks)
        chunks.close()
        (item,) = voice.last_request_cost.calls
        assert item.usd_cost == Decimal("0.00109") and item.estimated

    @pytest.mark.parametrize(
        ("str_finish", "usd", "bool_estimated"),
        [(None, "0.00109", True), ("STOP", "0.00181", False)],
    )
    def test_a_stream_that_fails_is_exact_only_after_the_last_counts(
        self, str_finish: str | None, usd: str, bool_estimated: bool
    ) -> None:
        class _Lost(_Gemini):
            def generate_content_stream(self, **_: Any) -> Iterator[Any]:
                yield _response(_pcm(24_000, 0.1), None, 20, 120)
                if str_finish:
                    yield _response(None, str_finish)
                raise RuntimeError("connection lost")

        voice = _google(_Lost())
        with pytest.raises(RuntimeError, match="connection lost"):
            _stream(voice)
        (item,) = voice.last_request_cost.calls
        assert item.usd_cost == Decimal(usd) and item.estimated is bool_estimated

    def test_two_open_streams_keep_their_own_counts(self) -> None:
        first, second = _google(), _google()
        chunks_first = first.stream_audio_chunks(TEXT)
        chunks_second = second.stream_audio_chunks(TEXT)
        next(chunks_first)
        next(chunks_second)
        list(chunks_first)
        chunks_second.close()
        assert first.last_request_cost.total_usd == USD_FLASH_BEFORE
        assert second.last_request_cost.total_usd == Decimal("0.00046")
        assert current_speech_answer().input_tokens is None

    def test_an_answer_with_no_counts_is_unpriced(self) -> None:
        voice = _google(_Gemini(bool_usage=False))
        _whole(voice)
        assert voice.last_request_cost.unpriced_calls == 1

    def test_audio_that_does_not_convert_is_still_costed(self) -> None:
        voice = _google()
        with patch.object(
            AIVoiceGoogle, "_convert_audio_bytes", side_effect=RuntimeError("no ffmpeg")
        ):
            with pytest.raises(RuntimeError, match="no ffmpeg"):
                _whole(voice)
        report = voice.last_request_cost
        assert report.status == "error" and report.total_usd == USD_FLASH_BEFORE

    def test_an_older_model_is_estimated_from_its_audio(self) -> None:
        voice = _google(str_model="gemini-2.5-flash-tts")
        voice._tts_client.synthesize_speech.side_effect = None
        voice._tts_client.synthesize_speech.return_value = Mock(
            audio_content=_wav(_pcm(48_000, 2.0), 48_000)
        )
        _whole(voice)
        (item,) = voice.last_request_cost.calls
        # 25 characters are 7 tokens, and 2 seconds are 50.
        assert item.usd_cost == Decimal("0.0005035") and item.estimated
        with patch.object(
            AIVoiceGoogle, "_convert_audio_bytes", side_effect=RuntimeError("no ffmpeg")
        ):
            with pytest.raises(RuntimeError, match="no ffmpeg"):
                _whole(voice)
        (failed,) = voice.last_request_cost.calls
        assert failed.usd_cost == item.usd_cost and failed.estimated


class TestSpeechThatEndsEarly:
    @pytest.mark.parametrize("way", TUPLE_WAYS)
    @pytest.mark.parametrize(("str_finish", "error_type"), TUPLE_CUT_OFF)
    def test_it_is_an_error_and_is_costed(
        self, way: Any, str_finish: str, error_type: type[Exception]
    ) -> None:
        voice = _google(_Gemini(str_finish))
        with pytest.raises(error_type, match="incomplete"):
            way(voice)
        report = voice.last_request_cost
        assert report.status == "error" and report.total_usd == USD_FLASH_BEFORE
        (item,) = report.calls
        assert not item.estimated
        assert item.provider_reported_model == FLASH
        assert item.provider_response_id == "resp-1"

    @pytest.mark.parametrize("way", [_stream, _stream_dialogue])
    def test_a_stream_that_just_stops_is_an_error(self, way: Any) -> None:
        class _Stops(_Gemini):
            def generate_content_stream(self, **_: Any) -> Iterator[Any]:
                yield _response(_pcm(24_000, 0.1), None, 20, 120)

        voice = _google(_Stops())
        with pytest.raises(AiProviderRequestError, match="no finish reason"):
            way(voice)
        (item,) = voice.last_request_cost.calls
        assert item.usd_cost == Decimal("0.00109") and item.estimated

    def test_a_stream_yields_its_audio_first(self) -> None:
        voice = _google(_Gemini("MAX_TOKENS"))
        list_chunks: list[bytes] = []
        with pytest.raises(AiProviderRequestError, match="MAX_TOKENS"):
            for bytes_chunk in voice.stream_audio_chunks(TEXT):
                list_chunks.append(bytes_chunk)
        assert len(list_chunks) == 2

    def test_with_no_counts_it_is_billed_at_an_unknown_cost(self) -> None:
        voice = _google(_Gemini("OTHER", bool_usage=False))
        with pytest.raises(AiProviderRequestError):
            _whole(voice)
        report = voice.last_request_cost
        assert report.billed_calls == 1 and report.unpriced_calls == 1


class TestCharacterPrices:
    def _azure(self, monkeypatch: pytest.MonkeyPatch) -> AIVoiceAzure:
        sdk = ai_voice_azure.speechsdk
        result = Mock(
            reason=sdk.ResultReason.SynthesizingAudioCompleted, audio_data=b"audio"
        )
        synthesizer = Mock()
        synthesizer.speak_text_async.return_value.get.return_value = result
        synthesizer.speak_ssml_async.return_value.get.return_value = result
        monkeypatch.setattr(sdk, "SpeechSynthesizer", Mock(return_value=synthesizer))
        monkeypatch.setenv("MICROSOFT_COGNITIVE_SERVICES_API_KEY", "test-key")
        monkeypatch.setenv("MICROSOFT_COGNITIVE_SERVICES_REGION", "eastus")
        voice = AIVoiceAzure(engine="azure")
        voice._observability_middleware = RecordingObservabilityMiddleware()
        return voice

    @pytest.mark.parametrize(
        ("str_voice", "str_text", "bool_ssml", "usd"),
        [
            ("en-US-JennyNeural", "a" * 1000, False, "0.015"),
            ("en-US-Ava:DragonHDLatestNeural", "a" * 1000, False, "0.022"),
            ("en-US-AlloyMultilingualNeural", "a" * 1000, False, "0.015"),
            # A Chinese character counts twice; Japanese kana once.
            ("zh-CN-XiaoxiaoNeural", "漢" * 500, False, "0.015"),
            ("ja-JP-NanamiNeural", "か" * 1000, False, "0.015"),
            # Tags inside <voice> are billed.
            ("en-US-JennyNeural", "<p>" + "a" * 993 + "</p>", True, "0.015"),
        ],
    )
    def test_azure(
        self,
        monkeypatch: pytest.MonkeyPatch,
        str_voice: str,
        str_text: str,
        bool_ssml: bool,
        usd: str,
    ) -> None:
        voice = self._azure(monkeypatch)
        voice.text_to_voice(
            text_to_convert=str_text,
            voice=AIVoiceSelectionAzure(
                voice_id=str_voice, voice_name=str_voice, locale="en-US"
            ),
            audio_format=voice.default_audio_format,
            use_ssml=bool_ssml,
        )
        assert voice.last_request_cost.total_usd == Decimal(usd)

    def test_an_azure_voice_with_no_published_price(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        voice = self._azure(monkeypatch)
        voice.text_to_voice(
            text_to_convert=TEXT,
            voice=AIVoiceSelectionAzure(
                voice_id="en-US-AlloyMultilingualNeuralHD",
                voice_name="Alloy",
                locale="en-US",
            ),
            audio_format=voice.default_audio_format,
        )
        assert voice.last_request_cost.unpriced_calls == 1

    @pytest.mark.parametrize(
        ("str_inner", "usd"),
        [
            # 1,000 characters by Jenny, and 1,000 by an HD voice.
            ("en-US-Ava:DragonHDLatestNeural", "0.037"),
            ("en-US-AlloyMultilingualNeuralHD", None),
        ],
    )
    @pytest.mark.parametrize("str_quote", ["'", '"'])
    def test_azure_ssml_that_switches_voices(
        self,
        monkeypatch: pytest.MonkeyPatch,
        str_inner: str,
        usd: str | None,
        str_quote: str,
    ) -> None:
        voice = self._azure(monkeypatch)
        str_tag: str = f"<voice name={str_quote}{str_inner}{str_quote} effect='a>b'>"
        voice.text_to_voice(
            text_to_convert="a" * 600 + f"{str_tag}{'b' * 1000}</voice>" + "c" * 400,
            voice=AIVoiceSelectionAzure(
                voice_id="en-US-JennyNeural", voice_name="Jenny", locale="en-US"
            ),
            audio_format=voice.default_audio_format,
            use_ssml=True,
        )
        report = voice.last_request_cost
        assert report.billed_calls == 1
        assert report.unpriced_calls == (1 if usd is None else 0)
        assert report.total_usd == Decimal(usd or 0)

    @pytest.mark.parametrize("bool_stream", [False, True])
    @pytest.mark.parametrize(
        ("list_audio", "usd"),
        [([b"a"], "0.08"), ([b"", b"a"], "0.08"), ([b""], "0"), ([], "0")],
    )
    def test_elevenlabs_audio_that_stops(
        self, bool_stream: bool, list_audio: list[bytes], usd: str
    ) -> None:
        def _failing(**_: Any) -> Iterator[bytes]:
            yield from list_audio
            raise RuntimeError("connection lost")

        client = _build_elevenlabs_voice_client(
            middleware=RecordingObservabilityMiddleware(), callable_stream=_failing
        )
        client.client.text_to_speech.convert = _failing
        with pytest.raises(RuntimeError, match="connection lost"):
            self._elevenlabs_speak(client, bool_stream)
        report = client.last_request_cost
        assert report.total_usd == Decimal(usd)
        assert report.billed_calls == (1 if Decimal(usd) else 0)

    @staticmethod
    def _elevenlabs_speak(client: Any, bool_stream: bool) -> None:
        with patch("ai_api_unified.voice.ai_voice_elevenlabs.stream"):
            if bool_stream:
                client.stream_audio("a" * 1000, client.selected_voice)
            else:
                client.text_to_voice(
                    text_to_convert="a" * 1000,
                    voice=client.selected_voice,
                    audio_format=client.default_audio_format,
                )

    @pytest.mark.parametrize("bool_stream", [False, True])
    def test_elevenlabs(self, bool_stream: bool) -> None:
        client = _build_elevenlabs_voice_client(
            middleware=RecordingObservabilityMiddleware(),
            callable_stream=lambda **_: iter([b"a", b"b"]),
        )
        client.client.text_to_speech.convert = lambda **_: iter([b"a", b"b"])
        self._elevenlabs_speak(client, bool_stream)
        assert client.last_request_cost.total_usd == Decimal("0.08")


def _events(*list_audio: bytes, dict_usage: dict[str, int] | None) -> bytes:
    """A speech endpoint body of server-sent events, as OpenAI writes them."""
    list_events: list[dict[str, Any]] = [
        {"type": "speech.audio.delta", "audio": base64.b64encode(b).decode()}
        for b in list_audio
    ]
    list_events.append({"type": "speech.audio.done", "usage": dict_usage})
    str_body: str = "".join(f"data: {json.dumps(e)}\n\n" for e in list_events)
    return f"{str_body}data: [DONE]\n\n".encode()


class TestOpenAISpeechEndpoint:
    MINI: str = "gpt-4o-mini-tts"
    USAGE: dict[str, int] = {"input_tokens": 1000, "output_tokens": 100}

    def _client(self, str_model: str, bytes_body: bytes) -> tuple[Any, list[Any]]:
        list_requests: list[dict[str, Any]] = []

        def _create(**kwargs: Any) -> Any:
            list_requests.append(kwargs)
            return SimpleNamespace(content=bytes_body)

        class _Streaming:
            def __init__(self, **kwargs: Any) -> None:
                list_requests.append(kwargs)

            def __enter__(self) -> Any:
                # Split mid-event, as the network does.
                return SimpleNamespace(
                    iter_bytes=lambda: iter([bytes_body[:7], bytes_body[7:]])
                )

            def __exit__(self, *_: Any) -> None:
                return None

        client = _build_openai_voice_client(
            middleware=RecordingObservabilityMiddleware(),
            callable_create=_create,
            callable_streaming_create=_Streaming,
        )
        client.selected_model = next(
            m for m in client.list_models_capabilities if m.name == str_model
        )
        return client, list_requests

    def _speak(self, client: Any, bool_stream: bool, str_text: str = TEXT) -> bytes:
        if bool_stream:
            with patch.object(ai_voice_openai, "is_hex_enabled", return_value=True):
                return client.stream_audio(str_text, client.selected_voice)
        return client.text_to_voice(
            text_to_convert=str_text,
            voice=client.selected_voice,
            audio_format=client.default_audio_format,
        )

    @pytest.mark.parametrize("bool_stream", [False, True])
    def test_token_counts_come_from_the_last_event(self, bool_stream: bool) -> None:
        client, list_requests = self._client(
            self.MINI, _events(b"RIFF", b"data:\n", dict_usage=self.USAGE)
        )
        assert self._speak(client, bool_stream) == b"RIFFdata:\n"
        assert list_requests[0]["stream_format"] == "sse"
        (item,) = client.last_request_cost.calls
        assert item.usd_cost == Decimal("0.0018") and not item.estimated

    def test_a_server_that_sends_audio_anyway(self) -> None:
        client, _ = self._client(self.MINI, b"RIFFaudio")
        assert self._speak(client, False) == b"RIFFaudio"
        assert client.last_request_cost.unpriced_calls == 1

    @pytest.mark.parametrize("bool_stream", [False, True])
    @pytest.mark.parametrize(
        ("bytes_end", "str_match"),
        [
            (b'data: {"type": "error", "error": {"message": "down"}}\n\n', "down"),
            (b'event: error\ndata: {"error": {"message": "down"}}\n\n', "down"),
            (b"", "early"),
        ],
    )
    def test_audio_then_a_failure_is_an_error_and_billed(
        self, bool_stream: bool, bytes_end: bytes, str_match: str
    ) -> None:
        bytes_audio: bytes = _events(b"RIFF", dict_usage=None).split(b"\n\n")[0]
        client, _ = self._client(self.MINI, bytes_audio + b"\n\n" + bytes_end)
        with pytest.raises(AiProviderRequestError, match=str_match):
            self._speak(client, bool_stream)
        report = client.last_request_cost
        assert report.billed_calls == 1 and report.unpriced_calls == 1

    @pytest.mark.parametrize(
        ("bytes_body", "int_billed", "usd"),
        [
            # An error event alone, then half of the next event.
            (b'data: {"type": "error"}\n\ndata: {"ty', 0, None),
            (_events(b"RIFF", dict_usage=None)[:-60], 1, None),
            (_events(b"RIFF", dict_usage=USAGE), 1, "0.0018"),
            (b"", 0, None),
            (b"da", 0, None),
        ],
    )
    def test_a_connection_lost_partway_keeps_what_arrived(
        self, bytes_body: bytes, int_billed: int, usd: str | None
    ) -> None:
        def _lost() -> Iterator[bytes]:
            if bytes_body:
                yield bytes_body
            raise ConnectionError("connection lost")

        client, _ = self._client(self.MINI, b"")
        client.client.audio.speech.with_streaming_response = SimpleNamespace(
            create=lambda **_: nullcontext(SimpleNamespace(iter_bytes=_lost))
        )
        with pytest.raises(ConnectionError):
            self._speak(client, True)
        report = client.last_request_cost
        assert report.billed_calls == int_billed
        assert report.total_usd == Decimal(usd or 0)

    def test_an_error_before_any_audio_is_not_billed(self) -> None:
        client, _ = self._client(self.MINI, b'data: {"type": "error"}\n\n')
        with pytest.raises(AiProviderRequestError):
            self._speak(client, True)
        assert client.last_request_cost.billed_calls == 0

    def test_events_with_no_audio_are_an_error(self) -> None:
        client, _ = self._client(self.MINI, _events(dict_usage=self.USAGE))
        with pytest.raises(RuntimeError, match="returned no audio"):
            self._speak(client, False)
        assert client.last_request_cost.total_usd == Decimal("0.0018")

    @pytest.mark.parametrize("bool_stream", [False, True])
    @pytest.mark.parametrize(("str_model", "usd"), [("tts-1", 15), ("tts-1-hd", 30)])
    def test_older_models_are_billed_by_the_character(
        self, str_model: str, usd: int, bool_stream: bool
    ) -> None:
        client, list_requests = self._client(str_model, b"RIFFaudio")
        self._speak(client, bool_stream, "a" * 1000)
        assert "stream_format" not in list_requests[0]
        assert client.last_request_cost.total_usd == Decimal(usd) / 1000
