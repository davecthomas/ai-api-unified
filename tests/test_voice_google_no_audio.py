# tests/test_voice_google_no_audio.py
"""
What a caller gets when Google answers a speech request without audio the
library can use: a provider failure, or a refusal when Gemini blocked the
text. No provider is reached.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

pytest.importorskip("google.genai")
pytest.importorskip("google.cloud.texttospeech")
pytest.importorskip("google.cloud.speech_v1p1beta1")
pytest.importorskip("pydub")

from google.genai import types as genai_types  # noqa: E402

from ai_api_unified import AIVoiceDialogueTurn  # noqa: E402
from ai_api_unified.ai_provider_exceptions import (  # noqa: E402
    AiFallbackReason,
    AiProviderRefusalError,
    AiProviderRequestError,
)
from ai_api_unified.voice.ai_voice_google import AIVoiceGoogle  # noqa: E402
from tests.test_voice_google_gemini_api_tts import (  # noqa: E402
    _genai_response,
    _voice,
)

TURNS: list[AIVoiceDialogueTurn] = [
    AIVoiceDialogueTurn(speaker="Joe", text="Did you book it?"),
    AIVoiceDialogueTurn(speaker="Jane", text="Yes, on Tuesday."),
]


def _speakers(client: AIVoiceGoogle) -> dict[str, Any]:
    list_voices = client.list_available_voices
    return {"Joe": list_voices[0], "Jane": list_voices[1]}


def _speak(client: AIVoiceGoogle) -> None:
    client.text_to_voice(
        text_to_convert="Hello.",
        voice=client._resolve_voice(None),
        audio_format=client.default_audio_format,
    )


def _speak_dialogue(client: AIVoiceGoogle) -> None:
    client.dialogue_to_voice(TURNS, _speakers(client))


def _stream(client: AIVoiceGoogle) -> None:
    list(client.stream_audio_chunks("Hello."))


def _stream_dialogue(client: AIVoiceGoogle) -> None:
    list(client.stream_dialogue_chunks(TURNS, _speakers(client)))


EACH_WAY_TO_SPEAK = pytest.mark.parametrize(
    "speak", [_speak, _speak_dialogue, _stream, _stream_dialogue]
)


@pytest.fixture
def client() -> Iterator[AIVoiceGoogle]:
    voice: AIVoiceGoogle = _voice()
    voice._genai_tts_client = Mock()
    yield voice


def _answer(client: AIVoiceGoogle, response: Any) -> Any:
    models = client._genai_tts_client.models
    models.generate_content.return_value = response
    models.generate_content_stream.side_effect = lambda **_: iter([response])
    return models


def _finished(reason: genai_types.FinishReason) -> Any:
    return genai_types.GenerateContentResponse(
        candidates=[genai_types.Candidate(finish_reason=reason)]
    )


def _is_a_bad_gateway(error: AiProviderRequestError) -> None:
    assert error.status_code == 502
    assert error.provider_engine == "google"
    assert error.fallback_reason is AiFallbackReason.UNAVAILABLE
    # Callers that caught the RuntimeError raised before still do.
    assert isinstance(error, RuntimeError)


@EACH_WAY_TO_SPEAK
@pytest.mark.parametrize(
    "response",
    [
        genai_types.GenerateContentResponse(),
        _finished(genai_types.FinishReason.STOP),
        _finished(genai_types.FinishReason.OTHER),
    ],
)
def test_no_audio_is_a_provider_failure(
    client: AIVoiceGoogle, speak: Callable[[AIVoiceGoogle], None], response: Any
) -> None:
    models = _answer(client, response)
    with pytest.raises(AiProviderRequestError, match="returned no audio") as caught:
        speak(client)
    _is_a_bad_gateway(caught.value)
    # Sent once, as before: a repeat could be billed again.
    int_requests = (
        models.generate_content.call_count + models.generate_content_stream.call_count
    )
    assert int_requests == 1
    assert client.last_request_cost.status == "error"


@EACH_WAY_TO_SPEAK
@pytest.mark.parametrize(
    "response",
    [
        genai_types.GenerateContentResponse(
            prompt_feedback=genai_types.GenerateContentResponsePromptFeedback(
                block_reason=genai_types.BlockedReason.PROHIBITED_CONTENT
            )
        ),
        _finished(genai_types.FinishReason.SAFETY),
        _finished(genai_types.FinishReason.PROHIBITED_CONTENT),
    ],
)
def test_blocked_text_is_a_refusal(
    client: AIVoiceGoogle, speak: Callable[[AIVoiceGoogle], None], response: Any
) -> None:
    _answer(client, response)
    with pytest.raises(AiProviderRefusalError, match="SAFETY|PROHIBITED_CONTENT"):
        speak(client)


@pytest.mark.parametrize("speak", [_stream, _stream_dialogue])
def test_streamed_audio_in_another_format_is_a_provider_failure(
    client: AIVoiceGoogle, speak: Callable[[AIVoiceGoogle], None]
) -> None:
    _answer(client, _genai_response(b"aa", "audio/l16; rate=48000"))
    with pytest.raises(AiProviderRequestError, match="not 24 kHz PCM") as caught:
        speak(client)
    _is_a_bad_gateway(caught.value)
    assert client.last_request_cost.billed_calls == 1


def test_an_empty_cloud_text_to_speech_answer_is_a_provider_failure(
    client: AIVoiceGoogle,
) -> None:
    client.selected_model = next(
        model
        for model in client.list_models_capabilities
        if model.name not in client.TUPLE_GENERATE_CONTENT_TTS_MODELS
    )
    client._tts_client.synthesize_speech.return_value = SimpleNamespace(
        audio_content=b""
    )
    with pytest.raises(AiProviderRequestError, match="empty audio") as caught:
        _speak(client)
    _is_a_bad_gateway(caught.value)
