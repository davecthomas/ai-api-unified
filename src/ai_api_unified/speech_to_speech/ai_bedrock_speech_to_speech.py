# ai_bedrock_speech_to_speech.py
"""
Amazon Nova Sonic speech-to-speech on Bedrock.

Nova Sonic runs over Bedrock's bidirectional stream
(InvokeModelWithBidirectionalStream). boto3 has no method for that API, so
this engine uses AWS's async SDK, aws-sdk-bedrock-runtime, over the CRT HTTP
client (the ai-api-unified[bedrock_speech] extra). Credentials still come
from boto3: the engine's boto3 Session resolves them (profiles, `aws login`,
SSO, per-call AIAwsCredentials) and hands them to the SDK, which on its own
reads neither `aws login` nor SSO profiles.

Wire format: every input and output event is one JSON object
`{"event": {"<name>": {...}}}`. One prompt holds the whole conversation; the
microphone streams into one interactive AUDIO content that stays open until
the session closes.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, ClassVar

import boto3
from aws_sdk_bedrock_runtime.aio.client import AsyncBedrockRuntimeClient
from aws_sdk_bedrock_runtime.aio.config import AsyncBedrockRuntimeConfig
from aws_sdk_bedrock_runtime.models import (
    BidirectionalInputPayloadPart,
    InvokeModelWithBidirectionalStreamInputChunk,
    InvokeModelWithBidirectionalStreamOperationInput,
)
from smithy_aws_core.identity.components import AWSCredentialsIdentity
from smithy_http.aio.crt import AWSCRTHTTPClient

from ..ai_base import AIToolCall
from ..ai_bedrock_base import AIBedrockBase
from ..ai_provider_exceptions import AiFallbackReason, AiProviderRequestError
from ..engine_models import DEFAULT_NOVA_SONIC_MODEL, TUPLE_NOVA_SONIC_MODELS
from ..pricing.model_pricing import AIModelPricing
from ..pricing.pricing_registry import (
    PROVIDER_BEDROCK,
    enforce_model_lifecycle,
    get_model_pricing,
)
from .ai_speech_to_speech_base import (
    CLOSE_DRAIN_SECONDS,
    SESSION_END_IDLE,
    SESSION_END_TIME_LIMIT,
    AISpeechToSpeechSessionClosedError,
    AIBaseSpeechToSpeech,
    AISpeechAudioOutputEvent,
    AISpeechEvent,
    AISpeechInterruptedEvent,
    AISpeechSessionConfig,
    AISpeechToolCallEvent,
    AISpeechToSpeechCapabilities,
    AISpeechToSpeechSession,
    AISpeechTranscriptEvent,
    AISpeechTurnEndEvent,
    AISpeechUsage,
    AISpeechUsageEvent,
    AISpeechUserSpeechEndedEvent,
    AISpeechUserSpeechStartedEvent,
    AISpeechVoice,
)

_LOGGER: logging.Logger = logging.getLogger(__name__)

NOVA_SONIC_ENGINE_TOKEN: str = "nova-sonic"
MODEL_NOVA_2_5_SONIC: str = "amazon.nova-2-5-sonic"
MODEL_NOVA_2_SONIC: str = "amazon.nova-2-sonic-v1:0"
DEFAULT_NOVA_SONIC_VOICE: str = "matthew"
# maxTokens per response when the session sets no max_output_tokens.
DEFAULT_NOVA_SONIC_MAX_TOKENS: int = 1024
NOVA_SONIC_MAX_OUTPUT_TOKENS: int = 64_000
NOVA_SONIC_SAMPLE_RATES: list[int] = [8000, 16000, 24000]
NOVA_SONIC_MAX_SESSION_SECONDS: int = 480
# Longest open_session waits for Bedrock to accept the stream.
NOVA_SONIC_OPEN_TIMEOUT_SECONDS: float = 30.0
NOVA_SONIC_MAX_CONCURRENT_SESSIONS: int = 20
NOVA_SONIC_REGIONS: list[str] = [
    "us-east-1",
    "us-west-2",
    "eu-north-1",
    "ap-northeast-1",
]

# Nova 2 Sonic's voices; tiffany and matthew speak every supported language.
LIST_NOVA_SONIC_VOICES: list[AISpeechVoice] = [
    AISpeechVoice(voice_id="tiffany", locale="en-US", gender="female", polyglot=True),
    AISpeechVoice(voice_id="matthew", locale="en-US", gender="male", polyglot=True),
    AISpeechVoice(voice_id="amy", locale="en-GB", gender="female"),
    AISpeechVoice(voice_id="olivia", locale="en-AU", gender="female"),
    AISpeechVoice(
        voice_id="kiara", locale="en-IN", gender="female", other_locales=["hi-IN"]
    ),
    AISpeechVoice(
        voice_id="arjun", locale="en-IN", gender="male", other_locales=["hi-IN"]
    ),
    AISpeechVoice(voice_id="ambre", locale="fr-FR", gender="female"),
    AISpeechVoice(voice_id="florian", locale="fr-FR", gender="male"),
    AISpeechVoice(voice_id="beatrice", locale="it-IT", gender="female"),
    AISpeechVoice(voice_id="lorenzo", locale="it-IT", gender="male"),
    AISpeechVoice(voice_id="tina", locale="de-DE", gender="female"),
    AISpeechVoice(voice_id="lennart", locale="de-DE", gender="male"),
    AISpeechVoice(voice_id="lupe", locale="es-US", gender="female"),
    AISpeechVoice(voice_id="carlos", locale="es-US", gender="male"),
    AISpeechVoice(voice_id="carolina", locale="pt-BR", gender="female"),
    AISpeechVoice(voice_id="leo", locale="pt-BR", gender="male"),
]
LIST_NOVA_SONIC_LANGUAGES: list[str] = [
    "en-US",
    "en-GB",
    "en-AU",
    "en-IN",
    "fr-FR",
    "it-IT",
    "de-DE",
    "es-US",
    "pt-BR",
    "hi-IN",
]
DICT_CONTEXT_WINDOW_BY_MODEL: dict[str, int] = {
    MODEL_NOVA_2_5_SONIC: 256_000,
    MODEL_NOVA_2_SONIC: 1_000_000,
}

# Bedrock error names -> HTTP status. The bidirectional stream reports
# errors as modeled exceptions without a status, so the engine supplies it.
DICT_STATUS_BY_ERROR_NAME: dict[str, int] = {
    "ValidationException": 400,
    "AccessDeniedException": 403,
    "ResourceNotFoundException": 404,
    "ModelTimeoutException": 408,
    "ThrottlingException": 429,
    "ServiceQuotaExceededException": 429,
    "ModelNotReadyException": 429,
    "ModelStreamErrorException": 424,
    "ModelErrorException": 424,
    "InternalServerException": 500,
    "ServiceUnavailableException": 503,
}
DICT_FALLBACK_REASON_BY_ERROR_NAME: dict[str, AiFallbackReason] = {
    "ThrottlingException": AiFallbackReason.RATE_LIMITED,
    "ModelNotReadyException": AiFallbackReason.UNAVAILABLE,
    "ServiceQuotaExceededException": AiFallbackReason.QUOTA_EXHAUSTED,
    "ServiceUnavailableException": AiFallbackReason.UNAVAILABLE,
    "InternalServerException": AiFallbackReason.UNAVAILABLE,
    "ModelStreamErrorException": AiFallbackReason.UNAVAILABLE,
    "ModelErrorException": AiFallbackReason.UNAVAILABLE,
    "ModelTimeoutException": AiFallbackReason.UNAVAILABLE,
    "ResourceNotFoundException": AiFallbackReason.MODEL_UNAVAILABLE,
    "AccessDeniedException": AiFallbackReason.AUTH_REJECTED,
}
DICT_SENSITIVITY_BY_LEVEL: dict[str, str] = {
    "high": "HIGH",
    "medium": "MEDIUM",
    "low": "LOW",
}
DICT_ROLE_BY_HISTORY_ROLE: dict[str, str] = {"user": "USER", "assistant": "ASSISTANT"}


def _unwrap_smithy_error(exception: BaseException) -> BaseException:
    """
    The smithy SDK wraps errors it does not model (a credential failure in
    the identity resolver, for example) in SmithyError; the cause is the
    error that says what went wrong.
    """
    while type(exception).__name__ == "SmithyError" and exception.__cause__:
        exception = exception.__cause__
    # Normal return with the innermost meaningful error.
    return exception


def map_nova_sonic_error(exception: BaseException) -> AiProviderRequestError:
    """
    Maps one bidirectional-stream failure to AiProviderRequestError.

    Args:
        exception: What the SDK raised.

    Returns:
        The typed error, carrying a status and fallback reason when the
        exception names a Bedrock error.
    """
    if isinstance(exception, AiProviderRequestError):
        # Early return: already mapped (credential resolution, for example).
        return exception
    exception = _unwrap_smithy_error(exception)
    if isinstance(exception, AiProviderRequestError):
        # Early return: the SDK wrapped an error this module raised.
        return exception
    str_name: str = type(exception).__name__
    str_message: str = str(getattr(exception, "message", None) or exception)
    int_status: int | None = DICT_STATUS_BY_ERROR_NAME.get(str_name)
    reason: AiFallbackReason | None = DICT_FALLBACK_REASON_BY_ERROR_NAME.get(str_name)
    if str_name == "ValidationException":
        # An invalid model id is the one validation failure another model
        # could serve; a bad voice or event is the caller's to fix.
        reason = (
            AiFallbackReason.MODEL_UNAVAILABLE
            if "model identifier is invalid" in str_message.lower()
            else None
        )
    if int_status is None:
        # Early return: a transport or SDK failure with no Bedrock status.
        return AiProviderRequestError(
            f"Nova Sonic stream failed: {str_name}: {str_message}",
            status_code=None,
            provider_engine=NOVA_SONIC_ENGINE_TOKEN,
            fallback_reason=AiFallbackReason.UNAVAILABLE,
        )
    # Normal return with the Bedrock error's status and reason.
    return AiProviderRequestError(
        f"Nova Sonic {str_name}: {str_message}",
        status_code=int_status,
        provider_engine=NOVA_SONIC_ENGINE_TOKEN,
        fallback_reason=reason,
        account_wide=False if str_name == "AccessDeniedException" else None,
    )


# Nova ends a session itself in two measured ways (2026-12-09, live):
# ModelTimeoutException at its 480 s cap, and a ValidationException 295 s
# after the last user speech or typed input (streamed silence does not
# count). The idle message has come in two wordings: "Invalid input
# request" and "Timed out waiting for audio bytes or interactive content
# ... less than 295 seconds". A real validation failure (a bad voice or
# event) arrives within seconds of opening, so the idle threshold keeps the
# two apart.
NOVA_SONIC_TIME_LIMIT_MARGIN_SECONDS: float = 30.0
NOVA_SONIC_IDLE_SECONDS: int = 295
NOVA_SONIC_IDLE_MIN_SECONDS: float = 240.0
# The CRT coroutine that writes a stream's request body in its own task.
CRT_BODY_WRITER_QUALNAME: str = "AIOHttp2ClientStream._set_request_body_generator"
TUPLE_NOVA_SONIC_IDLE_MESSAGES: tuple[str, ...] = (
    "invalid input request",
    "timed out waiting for audio bytes or interactive content",
)


def classify_nova_sonic_session_end(
    exception: BaseException,
    *,
    float_seconds_open: float,
    float_seconds_since_user_activity: float,
    int_max_session_seconds: int | None,
) -> str | None:
    """
    Tells Nova's own session limits apart from real failures.

    Args:
        exception: What the stream raised.
        float_seconds_open: How long the session has been open.
        float_seconds_since_user_activity: Time since the user last spoke
            or typed.
        int_max_session_seconds: The model's session length cap.

    Returns:
        SESSION_END_TIME_LIMIT or SESSION_END_IDLE when the error is one of
        Nova's limits, or None for a real failure.
    """
    str_name: str = type(exception).__name__
    str_message: str = str(getattr(exception, "message", None) or exception).lower()
    if (
        str_name == "ModelTimeoutException"
        and int_max_session_seconds is not None
        and float_seconds_open
        >= int_max_session_seconds - NOVA_SONIC_TIME_LIMIT_MARGIN_SECONDS
    ):
        # Early return: the session reached Nova's length cap.
        return SESSION_END_TIME_LIMIT
    if (
        str_name == "ValidationException"
        and any(
            str_marker in str_message for str_marker in TUPLE_NOVA_SONIC_IDLE_MESSAGES
        )
        and float_seconds_since_user_activity >= NOVA_SONIC_IDLE_MIN_SECONDS
    ):
        # Early return: Nova ended a session with no recent user input.
        return SESSION_END_IDLE
    # Normal return: a real failure.
    return None


def build_nova_sonic_setup_events(
    config: AISpeechSessionConfig,
    *,
    str_prompt_name: str,
    str_audio_content_name: str,
    str_default_voice_id: str,
) -> list[dict[str, Any]]:
    """
    The events that open a Nova Sonic conversation: sessionStart,
    promptStart, the system prompt, any history, and the start of the
    interactive audio content the microphone streams into.

    Args:
        config: The session config.
        str_prompt_name: The conversation's prompt name.
        str_audio_content_name: The microphone content's name.
        str_default_voice_id: The voice used when the config names none.

    Returns:
        Event bodies, in send order, each `{"<name>": {...}}`.
    """
    dict_inference: dict[str, Any] = {
        "maxTokens": config.max_output_tokens or DEFAULT_NOVA_SONIC_MAX_TOKENS
    }
    if config.temperature is not None:
        dict_inference["temperature"] = config.temperature
    if config.top_p is not None:
        dict_inference["topP"] = config.top_p
    dict_session_start: dict[str, Any] = {"inferenceConfiguration": dict_inference}
    if config.turn_detection_sensitivity is not None:
        dict_session_start["turnDetectionConfiguration"] = {
            "endpointingSensitivity": DICT_SENSITIVITY_BY_LEVEL[
                config.turn_detection_sensitivity
            ]
        }
    dict_prompt_start: dict[str, Any] = {
        "promptName": str_prompt_name,
        "textOutputConfiguration": {"mediaType": "text/plain"},
        "audioOutputConfiguration": {
            "mediaType": "audio/lpcm",
            "sampleRateHertz": config.output_format.sample_rate_hertz,
            "sampleSizeBits": 16,
            "channelCount": 1,
            "voiceId": config.voice_id or str_default_voice_id,
            "encoding": "base64",
            "audioType": "SPEECH",
        },
    }
    if config.tools:
        dict_prompt_start["toolUseOutputConfiguration"] = {
            "mediaType": "application/json"
        }
        dict_tool_choice: dict[str, Any] = {"auto": {}}
        if config.tool_choice == "*":
            dict_tool_choice = {"any": {}}
        elif config.tool_choice is not None:
            dict_tool_choice = {"tool": {"name": config.tool_choice}}
        dict_prompt_start["toolConfiguration"] = {
            "tools": [
                {
                    "toolSpec": {
                        "name": tool.name,
                        "description": tool.description,
                        "inputSchema": {"json": json.dumps(tool.input_schema)},
                    }
                }
                for tool in config.tools
            ],
            "toolChoice": dict_tool_choice,
        }
    list_events: list[dict[str, Any]] = [
        {"sessionStart": dict_session_start},
        {"promptStart": dict_prompt_start},
    ]
    list_texts: list[tuple[str, str]] = []
    if config.system_prompt:
        list_texts.append(("SYSTEM", config.system_prompt))
    list_texts.extend(
        (DICT_ROLE_BY_HISTORY_ROLE[message.role], message.text)
        for message in config.history
    )
    for str_role, str_text in list_texts:
        list_events.extend(
            _text_content_events(
                str_prompt_name=str_prompt_name,
                str_role=str_role,
                str_text=str_text,
                bool_interactive=False,
            )
        )
    list_events.append(
        {
            "contentStart": {
                "promptName": str_prompt_name,
                "contentName": str_audio_content_name,
                "type": "AUDIO",
                "interactive": True,
                "role": "USER",
                "audioInputConfiguration": {
                    "mediaType": "audio/lpcm",
                    "sampleRateHertz": config.input_format.sample_rate_hertz,
                    "sampleSizeBits": 16,
                    "channelCount": 1,
                    "audioType": "SPEECH",
                    "encoding": "base64",
                },
            }
        }
    )
    # Normal return with the opening events.
    return list_events


def _text_content_events(
    *,
    str_prompt_name: str,
    str_role: str,
    str_text: str,
    bool_interactive: bool,
) -> list[dict[str, Any]]:
    """One TEXT content: contentStart, textInput, contentEnd."""
    str_content_name: str = str(uuid.uuid4())
    # Normal return with the three events.
    return [
        {
            "contentStart": {
                "promptName": str_prompt_name,
                "contentName": str_content_name,
                "type": "TEXT",
                "interactive": bool_interactive,
                "role": str_role,
                "textInputConfiguration": {"mediaType": "text/plain"},
            }
        },
        {
            "textInput": {
                "promptName": str_prompt_name,
                "contentName": str_content_name,
                "content": str_text,
            }
        },
        {
            "contentEnd": {
                "promptName": str_prompt_name,
                "contentName": str_content_name,
            }
        },
    ]


def _is_interruption_marker(str_text: str) -> bool:
    """True for the `{ "interrupted" : true }` text Nova sends on barge-in."""
    str_stripped: str = str_text.strip()
    if not str_stripped.startswith("{"):
        # Early return: ordinary speech text.
        return False
    try:
        object_parsed: Any = json.loads(str_stripped)
    except ValueError:
        # Early return: braces in ordinary text.
        return False
    # Normal return with the marker test.
    return isinstance(object_parsed, dict) and object_parsed.get("interrupted") is True


@dataclass
class _ContentState:
    """What one open output content is."""

    str_type: str
    str_role: str
    bool_speculative: bool


class NovaSonicEventMapper:
    """
    Maps Nova Sonic output events to the library's speech events.

    Stateful per session: it tracks each open content's type, role, and
    generation stage, and reports one interruption per reply however many
    signals Nova sends.

    Nova plays the model's reply on a real-time clock driven by the input
    audio. It sends the reply's text before the audio, marked SPECULATIVE
    (reported with final=False), then the text actually spoken, marked
    FINAL (final=True), once playback of it would have ended. Input that
    arrives before then is a barge-in, even after the reply's audio has all
    been sent.
    """

    def __init__(self, *, int_output_sample_rate_hertz: int) -> None:
        self._int_output_sample_rate_hertz: int = int_output_sample_rate_hertz
        self._dict_content_by_id: dict[str, _ContentState] = {}
        self._bool_interrupt_reported: bool = False

    def map(self, dict_event: dict[str, Any]) -> list[AISpeechEvent]:
        """
        Maps one output event body (`{"<name>": {...}}`).

        Returns:
            Zero or more library events, in order.
        """
        if not dict_event:
            # Early return: nothing to map.
            return []
        str_name, object_body = next(iter(dict_event.items()))
        dict_body: dict[str, Any] = object_body if isinstance(object_body, dict) else {}
        callable_handler = getattr(self, f"_on_{str_name}", None)
        if callable_handler is None:
            _LOGGER.debug("nova sonic event ignored: %s", str_name)
            # Early return: an event the library does not surface.
            return []
        # Normal return with the handler's events.
        return callable_handler(dict_body)

    # ─── handlers, one per Nova event name ───

    def _on_contentStart(self, dict_body: dict[str, Any]) -> list[AISpeechEvent]:
        str_stage: str = ""
        object_fields: Any = dict_body.get("additionalModelFields")
        if isinstance(object_fields, str) and object_fields:
            try:
                str_stage = str(json.loads(object_fields).get("generationStage", ""))
            except (ValueError, AttributeError):
                str_stage = ""
        state: _ContentState = _ContentState(
            str_type=str(dict_body.get("type", "")),
            str_role=str(dict_body.get("role", "")),
            bool_speculative=str_stage == "SPECULATIVE",
        )
        self._dict_content_by_id[str(dict_body.get("contentId", ""))] = state
        if state.str_role == "ASSISTANT" and state.str_type == "AUDIO":
            # A new spoken reply: a later barge-in is a new interruption.
            self._bool_interrupt_reported = False
        # Normal return: a content start is bookkeeping only.
        return []

    def _on_textOutput(self, dict_body: dict[str, Any]) -> list[AISpeechEvent]:
        str_text: str = str(dict_body.get("content", ""))
        if _is_interruption_marker(str_text):
            # Early return with the barge-in, reported once per reply.
            return self._interrupted()
        if not str_text.strip():
            # Early return: no text to report.
            return []
        state: _ContentState | None = self._dict_content_by_id.get(
            str(dict_body.get("contentId", ""))
        )
        str_role: str = str(dict_body.get("role") or (state.str_role if state else ""))
        if str_role == "USER":
            # Early return with the user's recognized speech.
            return [AISpeechTranscriptEvent(role="user", text=str_text, final=True)]
        bool_final: bool = not (state.bool_speculative if state else False)
        # Normal return with the model's text.
        return [
            AISpeechTranscriptEvent(role="assistant", text=str_text, final=bool_final)
        ]

    def _on_audioOutput(self, dict_body: dict[str, Any]) -> list[AISpeechEvent]:
        str_content: str = str(dict_body.get("content", ""))
        if not str_content:
            # Early return: an empty audio chunk.
            return []
        # Normal return with the decoded PCM.
        return [
            AISpeechAudioOutputEvent(
                audio=base64.b64decode(str_content),
                sample_rate_hertz=self._int_output_sample_rate_hertz,
            )
        ]

    def _on_toolUse(self, dict_body: dict[str, Any]) -> list[AISpeechEvent]:
        object_input: Any = dict_body.get("content", "")
        if isinstance(object_input, str):
            try:
                object_input = json.loads(object_input) if object_input else {}
            except ValueError:
                object_input = {"raw": object_input}
        dict_input: dict[str, Any] = (
            object_input if isinstance(object_input, dict) else {"value": object_input}
        )
        # Normal return with the tool request.
        return [
            AISpeechToolCallEvent(
                tool_call=AIToolCall(
                    id=str(dict_body.get("toolUseId", "")),
                    name=str(dict_body.get("toolName", "")),
                    input=dict_input,
                )
            )
        ]

    def _on_contentEnd(self, dict_body: dict[str, Any]) -> list[AISpeechEvent]:
        state: _ContentState | None = self._dict_content_by_id.pop(
            str(dict_body.get("contentId", "")), None
        )
        str_stop: str = str(dict_body.get("stopReason", ""))
        if str_stop == "INTERRUPTED":
            # Early return with the barge-in, reported once per reply.
            return self._interrupted()
        bool_reply_audio_done: bool = (
            state is not None
            and state.str_role == "ASSISTANT"
            and state.str_type == "AUDIO"
            and str_stop == "END_TURN"
        )
        if not bool_reply_audio_done:
            # Early return: a partial turn, a tool call, or a text content.
            return []
        # Normal return: the reply's audio has all been sent.
        return [AISpeechTurnEndEvent()]

    def _on_usageEvent(self, dict_body: dict[str, Any]) -> list[AISpeechEvent]:
        dict_total: dict[str, Any] = (dict_body.get("details") or {}).get("total") or {}
        dict_input: dict[str, Any] = dict_total.get("input") or {}
        dict_output: dict[str, Any] = dict_total.get("output") or {}
        # Normal return with the running totals.
        return [
            AISpeechUsageEvent(
                usage=AISpeechUsage(
                    input_speech_tokens=int(dict_input.get("speechTokens", 0)),
                    input_text_tokens=int(dict_input.get("textTokens", 0)),
                    output_speech_tokens=int(dict_output.get("speechTokens", 0)),
                    output_text_tokens=int(dict_output.get("textTokens", 0)),
                )
            )
        ]

    def _on_userSpeechStart(self, dict_body: dict[str, Any]) -> list[AISpeechEvent]:
        # Normal return with the speech-start signal.
        return [AISpeechUserSpeechStartedEvent()]

    def _on_userSpeechEnd(self, dict_body: dict[str, Any]) -> list[AISpeechEvent]:
        # Normal return with the speech-end signal.
        return [AISpeechUserSpeechEndedEvent()]

    def _interrupted(self) -> list[AISpeechEvent]:
        """One interruption per reply, however many signals arrive."""
        if self._bool_interrupt_reported:
            # Early return: this reply's interruption is already reported.
            return []
        self._bool_interrupt_reported = True
        # Normal return with the interruption.
        return [AISpeechInterruptedEvent()]


def _log_task_error(task: asyncio.Task[Any]) -> None:
    """Reads a finished task's error so asyncio does not print it."""
    if task.cancelled():
        # Early return: a canceled task has no error to read.
        return None
    exception: BaseException | None = task.exception()
    if exception is not None:
        _LOGGER.debug("nova sonic body writer ended: %s", exception.__class__.__name__)
    # Normal return after reading the error.
    return None


def _consume_body_writer_error(stream: Any) -> None:
    """
    The CRT writes the request body in its own task, and its last write
    fails when Nova already ended the stream (an idle or time limit).
    Nothing in the SDK reads that error, so asyncio would print "Task
    exception was never retrieved" for every such session. This reads it.

    The task is matched by the request body it writes, so only this
    session's task is touched. Call it before the stream closes, while the
    body generator is still suspended. If the SDK's internals change, no
    task matches and this does nothing.
    """
    try:
        body: Any = stream.input_stream._writer
        # Loop over the running tasks to find this stream's body writer.
        for task in asyncio.all_tasks():
            coroutine: Any = task.get_coro()
            if getattr(coroutine, "__qualname__", "") != CRT_BODY_WRITER_QUALNAME:
                continue
            frame_writer: Any = getattr(coroutine, "cr_frame", None)
            if frame_writer is None:
                continue
            generator: Any = getattr(
                frame_writer.f_locals.get("self"), "_request_body_generator", None
            )
            frame_generator: Any = getattr(generator, "ag_frame", None)
            if (
                frame_generator is None
                or frame_generator.f_locals.get("body") is not body
            ):
                continue
            task.add_done_callback(_log_task_error)
    except Exception as exception:
        _LOGGER.debug(
            "nova sonic body writer lookup failed: %s", exception.__class__.__name__
        )


async def _close_stream_and_client(stream: Any, sdk_client: Any) -> None:
    """
    Closes the event stream, then the SDK client, each bounded by
    CLOSE_DRAIN_SECONDS and neither raising: the stream's close first waits
    for the initial response, which a broken stream may never send.
    """
    if stream is not None:
        _consume_body_writer_error(stream)
    for str_label, object_closable in (("stream", stream), ("client", sdk_client)):
        if object_closable is None:
            continue
        try:
            await asyncio.wait_for(object_closable.close(), timeout=CLOSE_DRAIN_SECONDS)
        except Exception as exception:
            _LOGGER.debug(
                "nova sonic %s close failed: %s",
                str_label,
                exception.__class__.__name__,
            )


class _BotoIdentityResolver:
    """
    Resolves SigV4 credentials for the async SDK from a boto3 Session, so
    every credential source boto3 reads works here too.
    """

    def __init__(self, boto_session: Any) -> None:
        self._boto_session: Any = boto_session

    async def get_identity(self, *, properties: Any) -> AWSCredentialsIdentity:
        """Returns current credentials; botocore refreshes them as they expire."""
        frozen: Any = await asyncio.to_thread(self._frozen_credentials)
        # Normal return with the identity.
        return AWSCredentialsIdentity(
            access_key_id=frozen.access_key,
            secret_access_key=frozen.secret_key,
            session_token=frozen.token,
        )

    def _frozen_credentials(self) -> Any:
        try:
            credentials: Any = self._boto_session.get_credentials()
            frozen: Any = (
                credentials.get_frozen_credentials()
                if credentials is not None
                else None
            )
        except Exception as exception:
            # An expired `aws login` or SSO token, a bad profile, and so on.
            raise AiProviderRequestError(
                "AWS credentials for Nova Sonic could not be resolved: "
                f"{type(exception).__name__}: {exception}",
                status_code=None,
                provider_engine=NOVA_SONIC_ENGINE_TOKEN,
                fallback_reason=AiFallbackReason.AUTH_REJECTED,
            ) from exception
        if frozen is None:
            raise AiProviderRequestError(
                "No AWS credentials found for Nova Sonic. Set AWS_PROFILE (for "
                "example an `aws login` profile) or pass per-call AWS credentials.",
                status_code=None,
                provider_engine=NOVA_SONIC_ENGINE_TOKEN,
                fallback_reason=AiFallbackReason.AUTH_REJECTED,
            )
        # Normal return with a consistent snapshot.
        return frozen


class AINovaSonicSession(AISpeechToSpeechSession):
    """One Nova Sonic conversation over a Bedrock bidirectional stream."""

    def __init__(
        self,
        *,
        client: AINovaSonicSpeechToSpeech,
        config: AISpeechSessionConfig,
        stream: Any,
        sdk_client: Any = None,
    ) -> None:
        super().__init__(client=client, config=config)
        self._stream: Any = stream
        # The SDK client owns a CRT event loop and connection pool; the
        # session closes it when it ends.
        self._sdk_client: Any = sdk_client
        self._str_prompt_name: str = str(uuid.uuid4())
        self._str_audio_content_name: str = str(uuid.uuid4())
        self._lock_send: asyncio.Lock = asyncio.Lock()
        self._mapper: NovaSonicEventMapper = NovaSonicEventMapper(
            int_output_sample_rate_hertz=(
                self.provider_config.output_format.sample_rate_hertz
            )
        )
        self._bool_stream_failed: bool = False

    async def _start(self, str_default_voice_id: str) -> None:
        """Sends the opening events."""
        async with self._lock_send:
            for dict_event in build_nova_sonic_setup_events(
                self.provider_config,
                str_prompt_name=self._str_prompt_name,
                str_audio_content_name=self._str_audio_content_name,
                str_default_voice_id=str_default_voice_id,
            ):
                await self._send_event(dict_event)

    async def _send_event(self, dict_event: dict[str, Any]) -> None:
        """Sends one event body as `{"event": ...}`."""
        await self._stream.input_stream.send(
            InvokeModelWithBidirectionalStreamInputChunk(
                value=BidirectionalInputPayloadPart(
                    bytes_=json.dumps({"event": dict_event}).encode("utf-8")
                )
            )
        )

    async def _send_caller_event(self, dict_event: dict[str, Any]) -> None:
        """
        Sends one event for the caller, raising only documented errors: the
        SDK raises a bare OSError once the provider has ended the stream.
        """
        try:
            await self._send_event(dict_event)
        except Exception as exception:
            if (
                self.closed
                or self._bool_stream_failed
                or isinstance(exception, OSError)
            ):
                raise AISpeechToSpeechSessionClosedError(
                    f"Speech-to-speech session {self.session_id} has ended; "
                    "events() reports why."
                ) from exception
            raise map_nova_sonic_error(exception) from exception

    async def _send_audio_provider(self, pcm: bytes) -> None:
        async with self._lock_send:
            await self._send_caller_event(
                {
                    "audioInput": {
                        "promptName": self._str_prompt_name,
                        "contentName": self._str_audio_content_name,
                        "content": base64.b64encode(pcm).decode("ascii"),
                    }
                }
            )

    async def _send_text_provider(self, text: str) -> None:
        async with self._lock_send:
            for dict_event in _text_content_events(
                str_prompt_name=self._str_prompt_name,
                str_role="USER",
                str_text=text,
                bool_interactive=True,
            ):
                await self._send_caller_event(dict_event)

    async def _send_tool_result_provider(
        self, tool_call_id: str, str_content: str
    ) -> None:
        str_content_name: str = str(uuid.uuid4())
        async with self._lock_send:
            await self._send_caller_event(
                {
                    "contentStart": {
                        "promptName": self._str_prompt_name,
                        "contentName": str_content_name,
                        "type": "TOOL",
                        "interactive": False,
                        "role": "TOOL",
                        "toolResultInputConfiguration": {
                            "toolUseId": tool_call_id,
                            "type": "TEXT",
                            "textInputConfiguration": {"mediaType": "text/plain"},
                        },
                    }
                }
            )
            await self._send_caller_event(
                {
                    "toolResult": {
                        "promptName": self._str_prompt_name,
                        "contentName": str_content_name,
                        "content": str_content,
                    }
                }
            )
            await self._send_caller_event(
                {
                    "contentEnd": {
                        "promptName": self._str_prompt_name,
                        "contentName": str_content_name,
                    }
                }
            )

    async def _events_provider(self) -> AsyncIterator[AISpeechEvent]:
        try:
            _, output = await self._stream.await_output()
            while True:
                result: Any = await output.receive()
                if result is None:
                    # Normal end: the provider closed the stream.
                    return
                bytes_payload: Any = getattr(
                    getattr(result, "value", None), "bytes_", None
                )
                if not bytes_payload:
                    continue
                dict_message: Any = json.loads(bytes_payload)
                dict_event: Any = (
                    dict_message.get("event")
                    if isinstance(dict_message, dict)
                    else None
                )
                for event in self._mapper.map(dict_event or {}):
                    yield event
        except Exception as exception:
            if self.closed:
                # Any read failure after close() started (an error answering
                # the half-close, or the abort) ends a deliberate close.
                _LOGGER.debug(
                    "nova sonic read ended after close: %s",
                    exception.__class__.__name__,
                )
                # Early return: the stream was closed on purpose.
                return
            self._bool_stream_failed = True
            str_limit: str | None = classify_nova_sonic_session_end(
                exception,
                float_seconds_open=self.duration_seconds,
                float_seconds_since_user_activity=self.seconds_since_user_activity,
                int_max_session_seconds=self._client.capabilities.max_session_seconds,
            )
            if str_limit is not None:
                _LOGGER.info(
                    "nova sonic session %s ended at the provider's %s limit",
                    self.session_id,
                    str_limit,
                )
                self._set_end_reason(str_limit)  # type: ignore[arg-type]
                # Early return: a provider limit is a clean end, not an error.
                return
            raise map_nova_sonic_error(exception) from exception

    async def _close_provider(self) -> None:
        if not self._bool_stream_failed:
            try:
                async with self._lock_send:
                    await self._send_event(
                        {
                            "contentEnd": {
                                "promptName": self._str_prompt_name,
                                "contentName": self._str_audio_content_name,
                            }
                        }
                    )
                    await self._send_event(
                        {"promptEnd": {"promptName": self._str_prompt_name}}
                    )
                    await self._send_event({"sessionEnd": {}})
            except Exception as exception:
                # Fail open: the stream may already be gone.
                _LOGGER.debug(
                    "nova sonic closing events not sent: %s",
                    exception.__class__.__name__,
                )
        try:
            await self._stream.input_stream.close()
        except Exception as exception:
            _LOGGER.debug(
                "nova sonic input close failed: %s", exception.__class__.__name__
            )

    async def _abort_provider(self) -> None:
        # Whatever the provider has not finished by now is cut off, so a
        # read still waiting on the stream ends quietly; then the SDK
        # client's CRT event loop and connection are released.
        await _close_stream_and_client(self._stream, self._sdk_client)


class AINovaSonicSpeechToSpeech(AIBedrockBase, AIBaseSpeechToSpeech):
    """
    Amazon Nova Sonic (Nova 2 Sonic, Nova 2.5 Sonic) speech-to-speech on
    Bedrock. In-Region only: us-east-1, us-west-2, eu-north-1, and
    ap-northeast-1.
    """

    PROVIDER_ENGINE_TOKEN: ClassVar[str] = NOVA_SONIC_ENGINE_TOKEN
    SUPPORTED_SPEECH_TO_SPEECH_MODELS: ClassVar[tuple[str, ...]] = (
        TUPLE_NOVA_SONIC_MODELS
    )

    def __init__(self, model: str | None = None, **kwargs: Any) -> None:
        """
        Args:
            model: Nova Sonic model id; defaults to Nova 2.5 Sonic.
            **kwargs: AIBedrockBase options: region, aws_credentials,
                bedrock_client.
        """
        resolved_model: str = model or DEFAULT_NOVA_SONIC_MODEL
        enforce_model_lifecycle(PROVIDER_BEDROCK, resolved_model)
        AIBedrockBase.__init__(self, model=resolved_model, **kwargs)

    def list_model_names(self) -> list[str]:
        """The Nova Sonic models this engine opens sessions on."""
        # Normal return with the catalog.
        return list(self.SUPPORTED_SPEECH_TO_SPEECH_MODELS)

    @property
    def capabilities(self) -> AISpeechToSpeechCapabilities:
        """What the client's Nova Sonic model supports."""
        str_model: str = self.model or DEFAULT_NOVA_SONIC_MODEL
        pricing: AIModelPricing | None = get_model_pricing(PROVIDER_BEDROCK, str_model)
        # Normal return with the descriptor.
        return AISpeechToSpeechCapabilities(
            model=str_model,
            context_window_length=DICT_CONTEXT_WINDOW_BY_MODEL.get(
                str_model, DICT_CONTEXT_WINDOW_BY_MODEL[DEFAULT_NOVA_SONIC_MODEL]
            ),
            max_output_tokens=NOVA_SONIC_MAX_OUTPUT_TOKENS,
            input_sample_rates=list(NOVA_SONIC_SAMPLE_RATES),
            output_sample_rates=list(NOVA_SONIC_SAMPLE_RATES),
            voices=list(LIST_NOVA_SONIC_VOICES),
            default_voice_id=DEFAULT_NOVA_SONIC_VOICE,
            languages=list(LIST_NOVA_SONIC_LANGUAGES),
            supports_text_input=True,
            supports_tool_use=True,
            supports_async_tool_calls=True,
            supports_interruption=True,
            supports_transcripts=True,
            supports_turn_detection_sensitivity=True,
            supports_sampling_parameters=True,
            supports_history=True,
            max_session_seconds=NOVA_SONIC_MAX_SESSION_SECONDS,
            idle_timeout_seconds=NOVA_SONIC_IDLE_SECONDS,
            max_concurrent_sessions=NOVA_SONIC_MAX_CONCURRENT_SESSIONS,
            regions=list(NOVA_SONIC_REGIONS),
            pricing=pricing,
        )

    def _boto_session_for_stream(self) -> Any:
        """The boto3 Session whose credentials sign the stream."""
        if self._boto_session is not None:
            # Early return with the per-call session.
            return self._boto_session
        # Normal return with the process's credential chain.
        return boto3.Session(region_name=self.region)

    async def _open_session_provider(
        self, config: AISpeechSessionConfig
    ) -> AINovaSonicSession:
        if self.region not in NOVA_SONIC_REGIONS:
            raise ValueError(
                f"{self.model} is served in {NOVA_SONIC_REGIONS}, not {self.region}. "
                "Set AWS_REGION or the client's region to one of them."
            )
        resolver: _BotoIdentityResolver = _BotoIdentityResolver(
            self._boto_session_for_stream()
        )
        # Resolve credentials before connecting: the SDK resolves them in a
        # background task whose failure never reaches the caller, so a
        # missing or expired credential would hang the open.
        await asyncio.to_thread(resolver._frozen_credentials)
        sdk_client: Any = None
        try:
            sdk_config: Any = await AsyncBedrockRuntimeConfig.resolve(
                region=self.region,
                transport=AWSCRTHTTPClient(),
                aws_credentials_identity_resolver=resolver,
            )
            sdk_client = AsyncBedrockRuntimeClient(config=sdk_config)
            stream: Any = await asyncio.wait_for(
                sdk_client.invoke_model_with_bidirectional_stream(
                    InvokeModelWithBidirectionalStreamOperationInput(
                        model_id=self.model
                    )
                ),
                timeout=NOVA_SONIC_OPEN_TIMEOUT_SECONDS,
            )
        except BaseException as exception:
            await _close_stream_and_client(None, sdk_client)
            if not isinstance(exception, Exception):
                # Cancellation or an interrupt: cleaned up, raised unchanged.
                raise
            if isinstance(exception, asyncio.TimeoutError):
                raise AiProviderRequestError(
                    "Nova Sonic did not open a stream within "
                    f"{NOVA_SONIC_OPEN_TIMEOUT_SECONDS:.0f} s.",
                    status_code=None,
                    provider_engine=NOVA_SONIC_ENGINE_TOKEN,
                    fallback_reason=AiFallbackReason.UNAVAILABLE,
                ) from exception
            raise map_nova_sonic_error(exception) from exception
        session: AINovaSonicSession = AINovaSonicSession(
            client=self, config=config, stream=stream, sdk_client=sdk_client
        )
        try:
            await session._start(DEFAULT_NOVA_SONIC_VOICE)
        except BaseException as exception:
            # The stream is open but no session reaches the caller, so close
            # it here, on cancellation too.
            await _close_stream_and_client(stream, sdk_client)
            if not isinstance(exception, Exception):
                # Cancellation or an interrupt: cleaned up, raised unchanged.
                raise
            raise map_nova_sonic_error(exception) from exception
        # Normal return with the open session.
        return session


__all__ = [
    "AINovaSonicSession",
    "AINovaSonicSpeechToSpeech",
    "DEFAULT_NOVA_SONIC_MODEL",
    "MODEL_NOVA_2_5_SONIC",
    "MODEL_NOVA_2_SONIC",
    "NOVA_SONIC_ENGINE_TOKEN",
    "NovaSonicEventMapper",
    "build_nova_sonic_setup_events",
    "map_nova_sonic_error",
]
