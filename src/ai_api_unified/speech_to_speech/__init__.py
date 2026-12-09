"""
Speech-to-speech: live spoken conversations with one model.

This package exports the shared interface only. Engines load through
AIFactory.get_ai_speech_to_speech_client, so their optional SDKs import only
when an engine is built.
"""

from __future__ import annotations

from .ai_speech_to_speech_base import (
    CAPABILITY_SPEECH_TO_SPEECH,
    SESSION_END_CLIENT,
    SESSION_END_ERROR,
    SESSION_END_IDLE,
    SESSION_END_PROVIDER_CLOSED,
    SESSION_END_TIME_LIMIT,
    TAG_SPEECH_SESSION_ID,
    TURN_DETECTION_MANUAL,
    TURN_DETECTION_SEMANTIC,
    TURN_DETECTION_SERVER,
    TypeSessionEndReason,
    TypeTurnDetectionMode,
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
    "SESSION_END_CLIENT",
    "SESSION_END_ERROR",
    "SESSION_END_IDLE",
    "SESSION_END_PROVIDER_CLOSED",
    "SESSION_END_TIME_LIMIT",
    "TAG_SPEECH_SESSION_ID",
    "TURN_DETECTION_MANUAL",
    "TURN_DETECTION_SEMANTIC",
    "TURN_DETECTION_SERVER",
    "TypeSessionEndReason",
    "TypeTurnDetectionMode",
    "compute_speech_to_speech_cost",
]
