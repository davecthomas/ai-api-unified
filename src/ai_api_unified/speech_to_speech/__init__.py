"""
Speech-to-speech: live spoken conversations with one model.

This package exports the shared interface only. Engines load through
AIFactory.get_ai_speech_to_speech_client, so their optional SDKs import only
when an engine is built.
"""

from __future__ import annotations

from .ai_speech_to_speech_base import (
    CAPABILITY_SPEECH_TO_SPEECH,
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
    AISpeechUserSpeechEndedEvent,
    AISpeechUserSpeechStartedEvent,
    AISpeechVoice,
    compute_speech_to_speech_cost,
)

__all__: list[str] = [
    "AIBaseSpeechToSpeech",
    "AISpeechAudioFormat",
    "AISpeechAudioOutputEvent",
    "AISpeechEvent",
    "AISpeechHistoryMessage",
    "AISpeechInterruptedEvent",
    "AISpeechSessionConfig",
    "AISpeechToolCallEvent",
    "AISpeechToSpeechCapabilities",
    "AISpeechToSpeechSession",
    "AISpeechToSpeechSessionClosedError",
    "AISpeechTranscriptEvent",
    "AISpeechTurnEndEvent",
    "AISpeechUsage",
    "AISpeechUsageEvent",
    "AISpeechUserSpeechEndedEvent",
    "AISpeechUserSpeechStartedEvent",
    "AISpeechVoice",
    "CAPABILITY_SPEECH_TO_SPEECH",
    "compute_speech_to_speech_cost",
]
