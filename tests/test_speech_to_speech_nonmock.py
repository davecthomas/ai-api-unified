# tests/test_speech_to_speech_nonmock.py
"""
Live Nova Sonic speech-to-speech sessions on Bedrock (4.5.0). Each turn is
typed, so no audio fixture is needed: the model still answers in speech,
while the test streams microphone silence to keep the model's clock running.

Needs AWS credentials for an account with Nova Sonic access in us-east-1
(AWS_PROFILE in .env) and the bedrock_speech extra:

    poetry run pytest -m nonmock tests/test_speech_to_speech_nonmock.py -q -s

A run costs under a cent.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

pytest.importorskip("aws_sdk_bedrock_runtime")

from ai_api_unified.ai_base import AITool  # noqa: E402
from ai_api_unified.speech_to_speech import AISpeechSessionConfig  # noqa: E402
from ai_api_unified.speech_to_speech.ai_bedrock_speech_to_speech import (  # noqa: E402
    MODEL_NOVA_2_5_SONIC,
    MODEL_NOVA_2_SONIC,
    AINovaSonicSpeechToSpeech,
)

pytestmark = pytest.mark.nonmock

SILENCE_32_MS: bytes = b"\x00" * 1024
TURN_TIMEOUT_SECONDS: float = 30.0


def _require_aws() -> None:
    import boto3

    if boto3.Session().get_credentials() is None:
        pytest.skip("No AWS credentials (set AWS_PROFILE in .env).")


async def _talk(
    client: AINovaSonicSpeechToSpeech,
    config: AISpeechSessionConfig,
    str_text: str,
    *,
    dict_tool_results: dict[str, Any] | None = None,
) -> tuple[list[Any], Any]:
    """Types one turn, answers tool calls, waits for the spoken reply."""
    session = await client.open_session(config)
    list_events: list[Any] = []
    event_reply_done: asyncio.Event = asyncio.Event()

    async def read() -> None:
        async for event in session.events():
            list_events.append(event)
            if event.type == "tool_call" and dict_tool_results is not None:
                await session.send_tool_result(
                    event.tool_call.id, dict_tool_results[event.tool_call.name]
                )
            if event.type == "transcript" and event.role == "assistant" and event.final:
                event_reply_done.set()

    async def keep_mic_open() -> None:
        while True:
            await session.send_audio(SILENCE_32_MS)
            await asyncio.sleep(0.032)

    task_read = asyncio.create_task(read())
    task_mic = asyncio.create_task(keep_mic_open())
    try:
        await session.send_text(str_text)
        await asyncio.wait_for(event_reply_done.wait(), timeout=TURN_TIMEOUT_SECONDS)
    finally:
        task_mic.cancel()
        await session.close()
        await asyncio.wait_for(task_read, timeout=10)
    return list_events, session


@pytest.mark.parametrize("str_model", [MODEL_NOVA_2_5_SONIC, MODEL_NOVA_2_SONIC])
def test_a_typed_question_gets_a_spoken_answer(str_model: str) -> None:
    _require_aws()
    client = AINovaSonicSpeechToSpeech(model=str_model, region="us-east-1")
    list_events, session = asyncio.run(
        _talk(
            client,
            AISpeechSessionConfig(
                system_prompt="Answer in one short sentence.", voice_id="tiffany"
            ),
            "What is the capital of France?",
        )
    )
    list_types = [event.type for event in list_events]
    assert "audio" in list_types and "turn_end" in list_types
    str_final = " ".join(
        e.text
        for e in list_events
        if e.type == "transcript" and e.role == "assistant" and e.final
    )
    assert "paris" in str_final.lower()
    assert session.usage.output_speech_tokens > 0
    assert session.usage.usd_cost is not None and session.usage.usd_cost > 0


def test_a_tool_round_trip() -> None:
    _require_aws()
    clock = AITool(
        name="get_current_time",
        description="Returns the current time in the user's time zone.",
        input_schema={"type": "object", "properties": {}, "required": []},
    )
    list_events, _ = asyncio.run(
        _talk(
            AINovaSonicSpeechToSpeech(region="us-east-1"),
            AISpeechSessionConfig(
                system_prompt="Use the get_current_time tool for time questions. "
                "Answer in one short sentence.",
                tools=[clock],
            ),
            "What time is it right now?",
            dict_tool_results={"get_current_time": {"time": "3:15 PM"}},
        )
    )
    list_calls = [e.tool_call for e in list_events if e.type == "tool_call"]
    assert list_calls and list_calls[0].name == "get_current_time"
    str_final = " ".join(
        e.text
        for e in list_events
        if e.type == "transcript" and e.role == "assistant" and e.final
    )
    # Spoken answers write numbers as words ("three fifteen").
    str_lower = str_final.lower()
    assert ("3" in str_lower or "three" in str_lower) and (
        "15" in str_lower or "fifteen" in str_lower
    )
