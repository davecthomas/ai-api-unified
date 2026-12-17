# tests/test_adk_unified_llm_nonmock.py
"""
Live ADK agents on UnifiedLlm: a tool call, then a follow-up question sent
through a new Runner, a new UnifiedLlm, and a new completions client that
read the same SQLite session store. The follow-up streams. The second model
can only answer if the first turn's history, tool call and result included,
came back from the store.

Run with:
    poetry run pytest -m nonmock tests/test_adk_unified_llm_nonmock.py -q
"""

from __future__ import annotations

import asyncio
import os
import socket
from typing import Any

import pytest

pytest.importorskip("google.adk")

from google.adk.agents import LlmAgent  # noqa: E402
from google.adk.agents.run_config import RunConfig, StreamingMode  # noqa: E402
from google.adk.runners import Runner  # noqa: E402
from google.adk.sessions.sqlite_session_service import (  # noqa: E402
    SqliteSessionService,
)
from google.genai import types  # noqa: E402

from ai_api_unified import AIFactory, AiProviderRequestError  # noqa: E402
from ai_api_unified.adk import UnifiedLlm  # noqa: E402

pytestmark = pytest.mark.nonmock

APP_NAME: str = "adk_live"
USER_ID: str = "user-1"
CONFIGURED: str = "configured"


def get_weather(city: str) -> dict[str, Any]:
    """Get the current temperature in Celsius for a city."""
    return {"city": city, "temp_c": 17}


def get_account_status() -> dict[str, Any]:
    """Get the current customer's account status and plan."""
    return {"status": "active", "plan": "gold"}


WEATHER_AGENT: dict[str, Any] = {
    "name": "weather_helper",
    "instruction": (
        "You answer weather questions. Always call get_weather for a "
        "city's weather; never guess."
    ),
    "tools": [get_weather],
}
ACCOUNT_AGENT: dict[str, Any] = {
    "name": "account_helper",
    "instruction": (
        "You answer account questions. Always call get_account_status; " "never guess."
    ),
    "tools": [get_account_status],
}


def _skip_without(str_key: str, str_host: str) -> None:
    if not os.environ.get(str_key):
        pytest.skip(f"Skipping: {str_key} not set")
    try:
        socket.gethostbyname(str_host)
    except OSError as exception:
        pytest.skip(f"Skipping: DNS unavailable for {str_host}: {exception}")


def _runner(
    db_path: str,
    str_engine: str,
    str_model: str,
    dict_agent: dict[str, Any] | None = None,
) -> Runner:
    """
    A Runner on a newly built client, as another server would have. The
    "configured" engine builds the process's own client: its fallback chain
    or router included. dict_agent gives the agent's name, instruction, and
    tools (the weather agent by default).
    """
    llm: UnifiedLlm = (
        UnifiedLlm()
        if str_engine == CONFIGURED
        else UnifiedLlm(
            client=AIFactory.get_ai_completions_client(
                completions_engine=str_engine, model_name=str_model, fallbacks=[]
            )
        )
    )
    agent = LlmAgent(model=llm, **(dict_agent or WEATHER_AGENT))
    return Runner(
        app_name=APP_NAME,
        agent=agent,
        session_service=SqliteSessionService(db_path=db_path),
    )


async def _run(
    runner: Runner, session_id: str, str_text: str, run_config: RunConfig | None
) -> list[Any]:
    list_events: list[Any] = []
    async for event in runner.run_async(
        user_id=USER_ID,
        session_id=session_id,
        new_message=types.Content(role="user", parts=[types.Part(text=str_text)]),
        run_config=run_config or RunConfig(),
    ):
        list_events.append(event)
    return list_events


def _final_text(list_events: list[Any]) -> str:
    return "".join(
        part.text
        for event in list_events
        if not event.partial and event.content and event.content.parts
        for part in event.content.parts
        if part.text and not part.thought
    )


LIVE_ENGINES: list[tuple[str, str, str, str]] = [
    ("claude", "claude-haiku-4-5", "ANTHROPIC_API_KEY", "api.anthropic.com"),
    (
        "google-gemini",
        "gemini-3.6-flash",
        "GOOGLE_GEMINI_API_KEY",
        "generativelanguage.googleapis.com",
    ),
    # Chat Completions refuses function tools while gpt-5.4-mini thinks;
    # the Responses API takes both.
    ("openai-responses", "gpt-5.4-mini", "OPENAI_API_KEY", "api.openai.com"),
    # UnifiedLlm() on the live-test models config: a router whose
    # default chain falls back from Gemini to Claude.
    (
        CONFIGURED,
        "",
        "GOOGLE_GEMINI_API_KEY",
        "generativelanguage.googleapis.com",
    ),
]


@pytest.mark.parametrize("str_engine, str_model, str_key, str_host", LIVE_ENGINES)
def test_tool_turn_then_streamed_follow_up_on_a_new_instance(
    tmp_path,
    monkeypatch,
    models_config_path,
    str_engine,
    str_model,
    str_key,
    str_host,
):
    _skip_without(str_key, str_host)
    if str_engine == CONFIGURED:
        monkeypatch.setenv("AI_MODELS_CONFIG", models_config_path)
    db_path: str = str(tmp_path / "sessions.db")

    async def _scenario() -> tuple[list[Any], list[Any]]:
        first_runner: Runner = _runner(db_path, str_engine, str_model)
        session = await first_runner.session_service.create_session(
            app_name=APP_NAME, user_id=USER_ID
        )
        first_events = await _run(
            first_runner, session.id, "What is the weather in Lisbon?", None
        )
        second_runner: Runner = _runner(db_path, str_engine, str_model)
        second_events = await _run(
            second_runner,
            session.id,
            "Which city did I ask about, and what temperature did the tool "
            "report? Answer in one short sentence.",
            RunConfig(streaming_mode=StreamingMode.SSE),
        )
        return first_events, second_events

    try:
        first_events, second_events = asyncio.run(_scenario())
    except AiProviderRequestError as exception:
        if exception.fallback_reason is not None and (
            exception.fallback_reason.value in ("quota_exhausted", "auth_rejected")
        ):
            pytest.skip(f"Skipping: provider account cannot serve ({exception})")
        raise

    list_calls: list[Any] = [
        part.function_call
        for event in first_events
        if event.content and event.content.parts
        for part in event.content.parts
        if part.function_call is not None
    ]
    assert [call.name for call in list_calls] == ["get_weather"]
    assert "17" in _final_text(first_events)

    assert any(event.partial for event in second_events)
    str_answer: str = _final_text(second_events)
    assert "Lisbon" in str_answer
    assert "17" in str_answer


NAME: str = "Olivia Carter"
EMAIL: str = "olivia.carter@example.com"


@pytest.mark.parametrize("str_engine, str_model, str_key, str_host", LIVE_ENGINES)
def test_redacted_conversation_keeps_pii_from_the_model(
    tmp_path,
    monkeypatch,
    models_config_path,
    str_engine,
    str_model,
    str_key,
    str_host,
):
    """
    With input redaction on, the model never sees the user's name or email,
    the tool turn still runs, and the follow-up still streams from a new
    instance.
    """
    pytest.importorskip("presidio_analyzer")
    _skip_without(str_key, str_host)
    if str_engine == CONFIGURED:
        monkeypatch.setenv("AI_MODELS_CONFIG", models_config_path)
    path_config = tmp_path / "pii.yaml"
    path_config.write_text(
        "middleware:\n"
        '  - name: "pii_redaction"\n'
        "    enabled: true\n"
        "    settings:\n"
        '      direction: "input_only"\n'
    )
    monkeypatch.setenv("AI_MIDDLEWARE_CONFIG_PATH", str(path_config))
    db_path: str = str(tmp_path / "sessions.db")

    async def _scenario() -> tuple[list[Any], list[Any]]:
        first_runner: Runner = _runner(db_path, str_engine, str_model, ACCOUNT_AGENT)
        session = await first_runner.session_service.create_session(
            app_name=APP_NAME, user_id=USER_ID
        )
        first_events = await _run(
            first_runner,
            session.id,
            f"I'm {NAME}, email {EMAIL}. What is my account status?",
            None,
        )
        second_runner: Runner = _runner(db_path, str_engine, str_model, ACCOUNT_AGENT)
        second_events = await _run(
            second_runner,
            session.id,
            "Repeat my name and email exactly as you received them, then the "
            "plan the tool reported. Answer in one short sentence.",
            RunConfig(streaming_mode=StreamingMode.SSE),
        )
        return first_events, second_events

    try:
        first_events, second_events = asyncio.run(_scenario())
    except AiProviderRequestError as exception:
        if exception.fallback_reason is not None and (
            exception.fallback_reason.value in ("quota_exhausted", "auth_rejected")
        ):
            pytest.skip(f"Skipping: provider account cannot serve ({exception})")
        raise

    list_calls: list[Any] = [
        part.function_call
        for event in first_events
        if event.content and event.content.parts
        for part in event.content.parts
        if part.function_call is not None
    ]
    assert [call.name for call in list_calls] == ["get_account_status"]
    assert any(event.partial for event in second_events)
    str_answer: str = _final_text(first_events) + _final_text(second_events)
    assert "gold" in _final_text(second_events).lower()
    assert NAME not in str_answer
    assert EMAIL not in str_answer
