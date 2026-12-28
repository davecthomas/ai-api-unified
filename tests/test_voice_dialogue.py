# tests/test_voice_dialogue.py
"""
dialogue_to_voice() and stream_dialogue_chunks() speak several speakers in one
request: what Gemini is sent, what is refused first, and the record. No
provider is reached.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from typing import Any
from unittest.mock import Mock, patch

import pytest

pytest.importorskip("google.genai")
pytest.importorskip("google.cloud.texttospeech")
pytest.importorskip("google.cloud.speech_v1p1beta1")
pytest.importorskip("pydub")

from ai_api_unified import AIVoiceDialogueTurn  # noqa: E402
from ai_api_unified.ai_provider_exceptions import (  # noqa: E402
    AiProviderCapabilityUnsupportedError,
)
from ai_api_unified.voice.ai_voice_google import AIVoiceGoogle  # noqa: E402
from tests.test_observability_tts_phase_f import (  # noqa: E402
    RecordingObservabilityMiddleware,
)
from tests.test_voice_audio_chunks import _last_response  # noqa: E402
from tests.test_voice_google_gemini_api_tts import (  # noqa: E402
    _format,
    _genai_response,
    _pcm,
    _voice,
    _wav,
    _wav_rate,
)

PCM_MIME: str = "audio/l16; rate=24000; channels=1"
TURNS: list[AIVoiceDialogueTurn] = [
    AIVoiceDialogueTurn(speaker="Joe", text="Did you book it?", style="hurried"),
    AIVoiceDialogueTurn(speaker="Jane", text="Yes, on Tuesday."),
    AIVoiceDialogueTurn(speaker="Joe", text="Thank goodness."),
]


@pytest.fixture
def client() -> Iterator[AIVoiceGoogle]:
    voice: AIVoiceGoogle = _voice()
    voice._observability_middleware = RecordingObservabilityMiddleware()
    sdk = Mock()
    sdk.models.generate_content.return_value = _genai_response(
        _wav(_pcm(24000, 0.2), 24000), "audio/wav"
    )
    sdk.models.generate_content_stream.side_effect = lambda **_: iter(
        [
            _genai_response(b"aa", PCM_MIME),
            _genai_response(b"bb", PCM_MIME),
            _last_response(),
        ]
    )
    voice._genai_tts_client = sdk
    yield voice


def _voices(client: AIVoiceGoogle, **names: str) -> dict[str, Any]:
    """Speaker names to Gemini voices, given as Name="VoiceId:locale"."""
    dict_voices: dict[str, Any] = {}
    for str_speaker, str_voice in names.items():
        str_id, _, str_locale = str_voice.partition(":")
        dict_voices[str_speaker] = next(
            v
            for v in client.list_available_voices
            if v.voice_id == str_id and v.locale == (str_locale or "en-US")
        )
    return dict_voices


def _request(client: AIVoiceGoogle) -> dict[str, Any]:
    return client._genai_tts_client.models.generate_content.call_args.kwargs


class TestTheRequest:
    def test_each_turn_names_its_speaker_and_each_speaker_a_voice(
        self, client: AIVoiceGoogle
    ) -> None:
        bytes_audio = client.dialogue_to_voice(
            TURNS,
            _voices(client, Jane="Kore", Joe="Puck", Unused="Charon"),
            audio_format=_format(client, "wav_linear16_24000"),
        )
        assert _wav_rate(bytes_audio) == 24000
        client._genai_tts_client.models.generate_content.assert_called_once()
        request = _request(client)
        assert request["model"] == "gemini-3.8-flash-tts"
        assert [
            (part.speech_metadata.speaker, part.text, part.speech_metadata.style)
            for part in request["contents"][0].parts
        ] == [
            ("Joe", "Did you book it?", "hurried"),
            ("Jane", "Yes, on Tuesday.", None),
            ("Joe", "Thank goodness.", None),
        ]
        speech = request["config"].speech_config
        assert speech.voice_config is None and speech.language_code == "en-US"
        assert [
            (
                entry.speaker,
                entry.voice_config.prebuilt_voice_config.voice_name,
            )
            for entry in speech.multi_speaker_voice_config.speaker_voice_configs
        ] == [("Joe", "Puck"), ("Jane", "Kore")]

    def test_one_speaker_goes_out_as_plain_speech(self, client: AIVoiceGoogle) -> None:
        # Gemini refuses a multi-speaker request with one speaker.
        client.dialogue_to_voice([TURNS[0], TURNS[2]], _voices(client, Joe="Puck"))
        request = _request(client)
        speech = request["config"].speech_config
        assert speech.multi_speaker_voice_config is None
        assert speech.voice_config.prebuilt_voice_config.voice_name == "Puck"
        list_metadata = [p.speech_metadata for p in request["contents"][0].parts]
        assert [m.speaker for m in list_metadata] == [None, None]
        assert list_metadata[0].style == "hurried"

    def test_voices_in_two_languages_send_none(self, client: AIVoiceGoogle) -> None:
        client.dialogue_to_voice(TURNS, _voices(client, Joe="Puck", Jane="Kore:fr-FR"))
        assert _request(client)["config"].speech_config.language_code is None

    def test_the_default_format_applies(self, client: AIVoiceGoogle) -> None:
        bytes_audio = client.dialogue_to_voice(
            TURNS, _voices(client, Joe="Puck", Jane="Kore")
        )
        assert _wav_rate(bytes_audio) == client.default_audio_format.sample_rate_hz

    def test_a_stream_sends_the_same_request(self, client: AIVoiceGoogle) -> None:
        dict_voices = _voices(client, Joe="Puck", Jane="Kore")
        client.dialogue_to_voice(TURNS, dict_voices)
        assert list(client.stream_dialogue_chunks(TURNS, dict_voices)) == [b"aa", b"bb"]
        stream = client._genai_tts_client.models.generate_content_stream
        assert stream.call_args.kwargs == _request(client)

    def test_a_stream_speaks_what_it_was_given(self, client: AIVoiceGoogle) -> None:
        list_turns = list(TURNS)
        chunks = client.stream_dialogue_chunks(
            list_turns, _voices(client, Joe="Puck", Jane="Kore")
        )
        list_turns.clear()
        client.selected_model = next(
            m
            for m in client.list_models_capabilities
            if m.name == "gemini-3.8-flash-lite-tts"
        )
        list(chunks)
        request = (
            client._genai_tts_client.models.generate_content_stream.call_args.kwargs
        )
        assert len(request["contents"][0].parts) == 3
        assert request["model"] == "gemini-3.8-flash-tts"

    def test_the_async_twins(self, client: AIVoiceGoogle) -> None:
        dict_voices = _voices(client, Joe="Puck", Jane="Kore")

        async def _run() -> tuple[bytes, list[bytes]]:
            return (
                await client.adialogue_to_voice(TURNS, dict_voices),
                [c async for c in client.astream_dialogue_chunks(TURNS, dict_voices)],
            )

        bytes_audio, list_chunks = asyncio.run(_run())
        assert bytes_audio.startswith(b"RIFF") and list_chunks == [b"aa", b"bb"]


@pytest.mark.parametrize("str_method", ["dialogue_to_voice", "stream_dialogue_chunks"])
class TestRefusedBeforeAnyRequest:
    def _refused(
        self,
        client: AIVoiceGoogle,
        str_method: str,
        turns: Any,
        voices: Any,
        error: type[Exception],
        match: str,
    ) -> None:
        with pytest.raises(error, match=match):
            getattr(client, str_method)(turns, voices)
        client._genai_tts_client.models.generate_content.assert_not_called()
        client._genai_tts_client.models.generate_content_stream.assert_not_called()

    def test_a_model_with_one_voice(
        self, client: AIVoiceGoogle, str_method: str
    ) -> None:
        client.selected_model = next(
            m for m in client.list_models_capabilities if m.name == "gemini-2.5-pro-tts"
        )
        self._refused(
            client,
            str_method,
            TURNS,
            _voices(client, Joe="Puck", Jane="Kore"),
            AiProviderCapabilityUnsupportedError,
            "gemini-2.5-pro-tts",
        )

    def test_too_many_speakers(self, client: AIVoiceGoogle, str_method: str) -> None:
        self._refused(
            client,
            str_method,
            [*TURNS, AIVoiceDialogueTurn(speaker="Sam", text="Hi.")],
            _voices(client, Joe="Puck", Jane="Kore", Sam="Charon"),
            ValueError,
            "3 speakers.*at most 2",
        )

    def test_a_speaker_with_no_voice(
        self, client: AIVoiceGoogle, str_method: str
    ) -> None:
        self._refused(
            client, str_method, TURNS, _voices(client, Joe="Puck"), ValueError, "Jane"
        )

    def test_no_turns(self, client: AIVoiceGoogle, str_method: str) -> None:
        self._refused(client, str_method, [], {}, ValueError, "at least one turn")

    def test_a_denied_model(self, client: AIVoiceGoogle, str_method: str) -> None:
        client.set_model_policy(Mock(side_effect=PermissionError("denied")))
        self._refused(
            client,
            str_method,
            TURNS,
            _voices(client, Joe="Puck", Jane="Kore"),
            PermissionError,
            "denied",
        )


@pytest.mark.parametrize(
    "dict_turn", [{"speaker": " ", "text": "Hi."}, {"speaker": "Joe", "text": " "}]
)
def test_a_turn_needs_a_speaker_and_text(dict_turn: dict[str, str]) -> None:
    with pytest.raises(ValueError):
        AIVoiceDialogueTurn(**dict_turn)


@pytest.mark.parametrize("bool_stream", [False, True])
def test_the_record_has_counts_and_no_words(
    client: AIVoiceGoogle, bool_stream: bool
) -> None:
    dict_voices = _voices(client, Joe="Puck", Jane="Kore")
    if bool_stream:
        list(client.stream_dialogue_chunks(TURNS, dict_voices))
    else:
        client.dialogue_to_voice(TURNS, dict_voices)
    report = client.last_request_cost
    assert report.status == "ok" and report.billed_calls == 1
    assert report.operation == (
        "stream_dialogue_chunks" if bool_stream else "dialogue_to_voice"
    )
    ((context, summary),) = client._observability_middleware.list_after_events
    assert context.dict_metadata["turn_count"] == 3
    assert context.dict_metadata["speaker_count"] == 2
    assert context.dict_metadata["voice_ids"] == "Puck,Kore"
    assert context.dict_metadata["streaming_mode"] is bool_stream
    str_event: str = f"{context} {summary}"
    for str_private in ("Joe", "Jane", "Tuesday", "hurried"):
        assert str_private not in str_event


@pytest.mark.parametrize("bool_dialogue", [False, True])
def test_audio_the_library_cannot_convert_is_still_billed(
    client: AIVoiceGoogle, bool_dialogue: bool
) -> None:
    dict_voices = _voices(client, Joe="Puck", Jane="Kore")
    with (
        patch.object(
            AIVoiceGoogle, "_convert_audio_bytes", side_effect=OSError("no encoder")
        ),
        pytest.raises(OSError, match="no encoder"),
    ):
        if bool_dialogue:
            client.dialogue_to_voice(TURNS, dict_voices)
        else:
            client.text_to_voice(
                text_to_convert="Hello.",
                voice=dict_voices["Joe"],
                audio_format=client.default_audio_format,
            )
    report = client.last_request_cost
    assert report.status == "error"
    assert report.billed_calls == 1 and report.unpriced_calls == 1
