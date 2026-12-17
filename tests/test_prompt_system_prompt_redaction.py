"""
Prompt calls redact the system prompt under input PII redaction (4.20.0).

send_prompt, asend_prompt, strict_schema_prompt, astrict_schema_prompt, and
send_prompt_streaming redact the `system_prompt` keyword and
`other_params.system_prompt` once per call before the engine sees them,
and leave the caller's parameters unchanged.
"""

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from ai_api_unified.ai_base import (
    AIBaseCompletions,
    AICompletionsCapabilitiesBase,
    AICompletionsPromptParamsBase,
    AIStructuredPrompt,
)
from ai_api_unified.builtin_tools import AIBuiltinToolKind, normalize_builtin_tools

SYSTEM: str = "You assist Olivia with her account."
REDACTED_SYSTEM: str = "You assist <PERSON> with her account."


class _CountingPiiMiddleware:
    """Redacts the name Olivia on input and counts the calls."""

    def __init__(self, str_direction: str, *, bool_enabled: bool = True) -> None:
        self.bool_enabled = bool_enabled
        self.str_direction = str_direction
        self.int_calls = 0

    def process_input(self, str_text: str) -> str:
        if self.bool_enabled and self.str_direction in ("input_only", "input_output"):
            self.int_calls += 1
            return str_text.replace("Olivia", "<PERSON>")
        return str_text

    def process_output(self, str_text: str) -> str:
        return str_text


class _Answer(AIStructuredPrompt):
    answer: str = ""

    @staticmethod
    def get_prompt() -> str | None:
        return None


class _RecordingEngine(AIBaseCompletions):
    """An engine that records the system prompts it was handed."""

    def __init__(self) -> None:
        super().__init__(model="stub-model")
        self.list_system: list[str | None] = []
        self.list_params_system: list[str | None] = []

    @property
    def capabilities(self) -> AICompletionsCapabilitiesBase:
        return AICompletionsCapabilitiesBase(
            context_window_length=1000, supports_streaming=True, supports_async=True
        )

    @property
    def list_model_names(self) -> list[str]:
        return ["stub-model"]

    @property
    def max_context_tokens(self) -> int:
        return 1000

    @property
    def price_per_1k_tokens(self) -> float:
        return 0.0

    def _record(self, system_prompt: str | None, other_params: Any) -> None:
        self.list_system.append(system_prompt)
        self.list_params_system.append(getattr(other_params, "system_prompt", None))

    def send_prompt(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        max_response_tokens: int | None = None,
        request_timeout_seconds: float | None = None,
        other_params: AICompletionsPromptParamsBase | None = None,
    ) -> str:
        self._record(system_prompt, other_params)
        return "ok"

    async def _asend_prompt_provider(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        max_response_tokens: int | None = None,
        request_timeout_seconds: float | None = None,
        other_params: AICompletionsPromptParamsBase | None = None,
    ) -> str:
        self._record(system_prompt, other_params)
        return "ok"

    def strict_schema_prompt(
        self,
        prompt: str,
        response_model: type[AIStructuredPrompt],
        max_response_tokens: int = 512,
        *,
        other_params: AICompletionsPromptParamsBase | None = None,
    ) -> AIStructuredPrompt:
        self._record(None, other_params)
        return response_model(answer="ok")

    def _send_prompt_streaming_provider(self, prompt, *, other_params=None):
        self._record(None, other_params)
        yield "chunk"


def _engine(str_direction: str = "input_only", **kwargs: Any) -> _RecordingEngine:
    engine = _RecordingEngine()
    engine.pii_middleware = _CountingPiiMiddleware(str_direction, **kwargs)
    return engine


def _params() -> AICompletionsPromptParamsBase:
    return AICompletionsPromptParamsBase(system_prompt=SYSTEM)


def test_send_prompt_redacts_the_system_prompt_keyword() -> None:
    engine = _engine()
    engine.send_prompt("hi", system_prompt=SYSTEM)
    assert engine.list_system == [REDACTED_SYSTEM]


def test_send_prompt_redacts_the_params_system_prompt_and_keeps_the_callers() -> None:
    engine = _engine()
    params = _params()
    engine.send_prompt("hi", other_params=params)
    assert engine.list_params_system == [REDACTED_SYSTEM]
    assert params.system_prompt == SYSTEM


def test_asend_prompt_redacts_both_once() -> None:
    engine = _engine()
    asyncio.run(engine.asend_prompt("hi", system_prompt=SYSTEM, other_params=_params()))
    assert engine.list_system == [REDACTED_SYSTEM]
    assert engine.list_params_system == [REDACTED_SYSTEM]
    assert engine.pii_middleware.int_calls == 2


def test_strict_schema_prompt_redacts_the_params_system_prompt() -> None:
    engine = _engine()
    engine.strict_schema_prompt("hi", _Answer, other_params=_params())
    assert engine.list_params_system == [REDACTED_SYSTEM]


def test_astrict_schema_prompt_redacts_once_across_the_worker_thread() -> None:
    engine = _engine()
    asyncio.run(engine.astrict_schema_prompt("hi", _Answer, other_params=_params()))
    assert engine.list_params_system == [REDACTED_SYSTEM]
    assert engine.pii_middleware.int_calls == 1


def test_send_prompt_streaming_redacts_the_params_system_prompt() -> None:
    engine = _engine()
    assert list(engine.send_prompt_streaming("hi", other_params=_params())) == ["chunk"]
    assert engine.list_params_system == [REDACTED_SYSTEM]


@pytest.mark.parametrize(
    ("str_direction", "bool_enabled"),
    [("output_only", True), ("input_only", False)],
)
def test_system_prompt_unchanged_without_input_redaction(
    str_direction: str, bool_enabled: bool
) -> None:
    engine = _engine(str_direction, bool_enabled=bool_enabled)
    engine.send_prompt("hi", system_prompt=SYSTEM, other_params=_params())
    assert engine.list_system == [SYSTEM]
    assert engine.list_params_system == [SYSTEM]


def test_params_without_a_system_prompt_pass_through_as_given() -> None:
    engine = _engine()
    params = AICompletionsPromptParamsBase()
    assert engine._redacted_prompt_params(params) is params
    assert isinstance(params, BaseModel)


class _BuiltinToolEngine(_RecordingEngine):
    """Accepts any built-in tool and records the one-turn stream it opens."""

    def __init__(self) -> None:
        super().__init__()
        self.list_messages: list[Any] = []

    @property
    def capabilities(self) -> AICompletionsCapabilitiesBase:
        return AICompletionsCapabilitiesBase(
            context_window_length=1000, supports_streaming=True, supports_tool_use=True
        )

    def _checked_builtin_tools(self, builtin_tools: Any, list_tools: Any) -> Any:
        return normalize_builtin_tools(builtin_tools)

    def _require_no_caller_run(self, tuple_tools: Any) -> None:
        return None

    def _send_conversation_streaming_provider(self, **kwargs: Any) -> Any:
        self.list_system.append(kwargs["system_prompt"])
        self.list_messages.append(kwargs["messages"])
        yield SimpleNamespace(text="chunk", turn=None)


def test_builtin_tools_stream_redacts_prompt_and_system_prompt_once() -> None:
    engine = _BuiltinToolEngine()
    engine.pii_middleware = _CountingPiiMiddleware("input_only")
    params = AICompletionsPromptParamsBase(
        system_prompt=SYSTEM, builtin_tools=[AIBuiltinToolKind.WEB_SEARCH]
    )
    chunks = list(
        engine.send_prompt_streaming("Find Olivia's order.", other_params=params)
    )
    assert chunks == ["chunk"]
    assert engine.list_system == [REDACTED_SYSTEM]
    assert "Olivia" not in repr(engine.list_messages)
    assert "<PERSON>" in repr(engine.list_messages)
    # One redaction for the prompt and one for the system prompt.
    assert engine.pii_middleware.int_calls == 2
