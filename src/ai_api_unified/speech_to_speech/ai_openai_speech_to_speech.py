"""
OpenAI Realtime speech-to-speech engine (`openai-realtime`).

One session is one Realtime API WebSocket: the session configures the model
with `session.update`, streams the caller's audio with
`input_audio_buffer.append`, and maps the server's events to the neutral
speech events. The models speak and hear 24 kHz PCM; the session base
converts 8 and 16 kHz callers.

Behavior a caller sees:
- Turn detection defaults to `semantic` (semantic VAD). `server` (silence
  VAD) and `manual` (push to talk with `end_user_turn()`) are also offered.
- The user's speech is transcribed by gpt-transcribe, billed per minute and
  included in the session's cost.
- When the user talks over the reply, the session tells the model how much
  of the reply's audio had played (counted in real time from its arrival),
  so the conversation keeps only what the user heard.
- The session ends at the provider's 60-minute limit with `end_reason`
  `time_limit`. A dropped connection is not reopened: a new connection would
  be a new session without the conversation.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any, ClassVar

from ..ai_base import AI_TOOL_CHOICE_ANY, AIToolCall
from ..ai_openai_base import AIOpenAIBase
from ..ai_provider_exceptions import AiFallbackReason, AiProviderRequestError
from ..pricing.model_pricing import AIModelPricing
from ..pricing.pricing_registry import (
    PROVIDER_OPENAI,
    enforce_model_lifecycle,
    get_model_pricing,
)
from .ai_speech_to_speech_base import (
    CONTEXT_OVERFLOW_ERROR,
    CONTEXT_OVERFLOW_TRUNCATE,
    SESSION_END_TIME_LIMIT,
    TURN_DETECTION_MANUAL,
    TURN_DETECTION_SEMANTIC,
    TURN_DETECTION_SERVER,
    AIBaseSpeechToSpeech,
    AISpeechAudioOutputEvent,
    AISpeechEvent,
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
)

_LOGGER: logging.Logger = logging.getLogger(__name__)

OPENAI_REALTIME_ENGINE_TOKEN: str = "openai-realtime"
MODEL_GPT_REALTIME_2_1: str = "gpt-realtime-2.1"
MODEL_GPT_REALTIME_2_1_MINI: str = "gpt-realtime-2.1-mini"
MODEL_GPT_REALTIME_2: str = "gpt-realtime-2"
MODEL_GPT_REALTIME_1_5: str = "gpt-realtime-1.5"
MODEL_GPT_REALTIME: str = "gpt-realtime"
DEFAULT_OPENAI_REALTIME_MODEL: str = MODEL_GPT_REALTIME_2_1
# Context window and per-response output cap, from each model's page.
DICT_LIMITS_BY_MODEL: dict[str, tuple[int, int]] = {
    MODEL_GPT_REALTIME_2_1: (128_000, 32_000),
    MODEL_GPT_REALTIME_2_1_MINI: (128_000, 32_000),
    MODEL_GPT_REALTIME_2: (128_000, 32_000),
    MODEL_GPT_REALTIME_1_5: (32_000, 4_096),
    MODEL_GPT_REALTIME: (32_000, 4_096),
}
# The models take and speak only 24 kHz PCM; the session converts the rest.
OPENAI_REALTIME_SAMPLE_RATE: int = 24000
OPENAI_REALTIME_CALLER_SAMPLE_RATES: tuple[int, ...] = (8000, 16000, 24000)
OPENAI_REALTIME_MAX_SESSION_SECONDS: int = 3600
OPENAI_REALTIME_OPEN_TIMEOUT_SECONDS: float = 15.0
# Voices from the Realtime conversations guide; marin and cedar are the
# ones OpenAI recommends for quality. Every voice speaks every language.
TUPLE_OPENAI_REALTIME_VOICE_IDS: tuple[str, ...] = (
    "marin",
    "cedar",
    "alloy",
    "ash",
    "ballad",
    "coral",
    "echo",
    "sage",
    "shimmer",
    "verse",
)
DEFAULT_OPENAI_REALTIME_VOICE: str = "marin"
# The input-transcription model: current, made for Realtime input, and
# billed per minute (the registry's `transcription` tier).
OPENAI_REALTIME_TRANSCRIPTION_MODEL: str = "gpt-transcribe"
# Semantic VAD eagerness and silence VAD pause length per sensitivity.
DICT_EAGERNESS_BY_SENSITIVITY: dict[str, str] = {
    "high": "high",
    "medium": "medium",
    "low": "low",
}
DICT_SILENCE_MS_BY_SENSITIVITY: dict[str, int] = {
    "high": 300,
    "medium": 500,
    "low": 800,
}
DICT_TRUNCATION_BY_OVERFLOW: dict[str, str] = {
    CONTEXT_OVERFLOW_TRUNCATE: "auto",
    CONTEXT_OVERFLOW_ERROR: "disabled",
}
ERROR_CODE_SESSION_EXPIRED: str = "session_expired"
# Error codes that end the session; others answer one client event and the
# session carries on.
DICT_FATAL_ERROR_BY_CODE: dict[str, tuple[int, AiFallbackReason]] = {
    "model_not_found": (404, AiFallbackReason.MODEL_UNAVAILABLE),
    "invalid_api_key": (401, AiFallbackReason.AUTH_REJECTED),
    "insufficient_quota": (429, AiFallbackReason.QUOTA_EXHAUSTED),
    "rate_limit_exceeded": (429, AiFallbackReason.RATE_LIMITED),
}
ERROR_TYPE_SERVER: str = "server_error"
# response.done reasons for a response the client cancelled.
RESPONSE_STATUS_CANCELLED: str = "cancelled"
RESPONSE_STATUS_FAILED: str = "failed"
ITEM_STATUS_COMPLETED: str = "completed"
ITEM_TYPE_FUNCTION_CALL: str = "function_call"
RESPONSE_REASON_CLIENT_CANCELLED: str = "client_cancelled"
MILLISECONDS_PER_SECOND: int = 1000


def _get(obj: Any, str_name: str, default: Any = None) -> Any:
    """Reads a field from an SDK model or a dict."""
    if isinstance(obj, dict):
        # Early return with the dict value.
        return obj.get(str_name, default)
    # Normal return with the attribute.
    return getattr(obj, str_name, default)


def map_openai_realtime_error(
    str_code: str | None,
    str_type: str | None,
    str_message: str,
    *,
    str_engine: str = OPENAI_REALTIME_ENGINE_TOKEN,
) -> AiProviderRequestError:
    """
    Maps one Realtime `error` event to AiProviderRequestError.

    Args:
        str_code: The error's code, such as `model_not_found`.
        str_type: The error's type, such as `invalid_request_error`.
        str_message: The provider's message.
        str_engine: Engine token the error is reported under.

    Returns:
        The typed error, with a status and fallback reason for the codes
        another model or account could serve.
    """
    tuple_mapped: tuple[int, AiFallbackReason] | None = DICT_FATAL_ERROR_BY_CODE.get(
        str_code or ""
    )
    if tuple_mapped is not None:
        # Early return with the code's status and reason.
        return AiProviderRequestError(
            f"OpenAI Realtime {str_code}: {str_message}",
            status_code=tuple_mapped[0],
            provider_engine=str_engine,
            fallback_reason=tuple_mapped[1],
        )
    if str_type == ERROR_TYPE_SERVER:
        # Early return: a provider-side failure another model could serve.
        return AiProviderRequestError(
            f"OpenAI Realtime server error: {str_message}",
            status_code=500,
            provider_engine=str_engine,
            fallback_reason=AiFallbackReason.UNAVAILABLE,
        )
    # Normal return: a request the caller must fix.
    return AiProviderRequestError(
        f"OpenAI Realtime {str_code or str_type}: {str_message}",
        status_code=400,
        provider_engine=str_engine,
        fallback_reason=None,
    )


def map_openai_realtime_exception(
    exception: BaseException, *, str_engine: str = OPENAI_REALTIME_ENGINE_TOKEN
) -> AiProviderRequestError:
    """
    Maps a connection failure (a refused handshake or a dropped socket) to
    AiProviderRequestError.

    Args:
        exception: What the SDK or websockets raised.
        str_engine: Engine token the error is reported under.

    Returns:
        The typed error; a handshake refusal keeps its HTTP status.
    """
    if isinstance(exception, AiProviderRequestError):
        # Early return: already mapped.
        return exception
    object_response: Any = getattr(exception, "response", None)
    int_status: int | None = _get(object_response, "status_code")
    if isinstance(int_status, int):
        reason: AiFallbackReason | None = (
            AiFallbackReason.AUTH_REJECTED
            if int_status in (401, 403)
            else (
                AiFallbackReason.RATE_LIMITED
                if int_status == 429
                else AiFallbackReason.UNAVAILABLE if int_status >= 500 else None
            )
        )
        # Early return with the handshake's status.
        return AiProviderRequestError(
            f"OpenAI Realtime refused the connection with status {int_status}.",
            status_code=int_status,
            provider_engine=str_engine,
            fallback_reason=reason,
        )
    # Normal return: a transport failure with no status.
    return AiProviderRequestError(
        f"OpenAI Realtime connection failed: {type(exception).__name__}: "
        f"{exception}",
        status_code=None,
        provider_engine=str_engine,
        fallback_reason=AiFallbackReason.UNAVAILABLE,
    )


def _is_connection_closed(exception: BaseException) -> bool:
    """True for the websockets and SDK exceptions a closed socket raises."""
    # Loop over the exception's classes, since either library may raise.
    for cls in type(exception).__mro__:
        if cls.__name__ in ("ConnectionClosed", "WebSocketConnectionClosedError"):
            # Early return: a closed connection.
            return True
    # Normal return: some other failure.
    return False


def _is_clean_close(exception: BaseException) -> bool:
    """True when the socket closed normally (code 1000 or 1001)."""
    # Loop over the exception's classes for websockets' clean-close type.
    for cls in type(exception).__mro__:
        if cls.__name__ == "ConnectionClosedOK":
            # Early return: a normal close.
            return True
    # Normal return: an abnormal close or another failure.
    return False


def build_openai_realtime_session_update(
    config: AISpeechSessionConfig, str_default_voice_id: str
) -> dict[str, Any]:
    """
    The `session.update` event for a provider-side session config.

    Args:
        config: The session's provider config (24 kHz rates, resolved turn
            detection and context overflow).
        str_default_voice_id: Voice when the config names none.

    Returns:
        The event body.
    """
    dict_input: dict[str, Any] = {
        "format": {"type": "audio/pcm", "rate": OPENAI_REALTIME_SAMPLE_RATE},
        "transcription": {"model": OPENAI_REALTIME_TRANSCRIPTION_MODEL},
        "turn_detection": _turn_detection(config),
    }
    dict_session: dict[str, Any] = {
        "type": "realtime",
        "output_modalities": ["audio"],
        "audio": {
            "input": dict_input,
            "output": {
                "format": {"type": "audio/pcm", "rate": OPENAI_REALTIME_SAMPLE_RATE},
                "voice": config.voice_id or str_default_voice_id,
            },
        },
    }
    if config.system_prompt:
        dict_session["instructions"] = config.system_prompt
    if config.max_output_tokens is not None:
        dict_session["max_output_tokens"] = config.max_output_tokens
    if config.context_overflow is not None:
        dict_session["truncation"] = DICT_TRUNCATION_BY_OVERFLOW[
            config.context_overflow
        ]
    if config.tools:
        dict_session["tools"] = [
            {
                "type": "function",
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.input_schema,
            }
            for tool in config.tools
        ]
        dict_session["tool_choice"] = _tool_choice(config.tool_choice)
    # Normal return with the event.
    return {"type": "session.update", "session": dict_session}


def _turn_detection(config: AISpeechSessionConfig) -> dict[str, Any] | None:
    """The `turn_detection` setting for the config's mode and sensitivity."""
    if config.turn_detection == TURN_DETECTION_MANUAL:
        # Early return: no VAD; end_user_turn() commits each turn.
        return None
    if config.turn_detection == TURN_DETECTION_SERVER:
        dict_server: dict[str, Any] = {"type": "server_vad"}
        if config.turn_detection_sensitivity is not None:
            dict_server["silence_duration_ms"] = DICT_SILENCE_MS_BY_SENSITIVITY[
                config.turn_detection_sensitivity
            ]
        # Early return with silence VAD.
        return dict_server
    # Normal return with semantic VAD, the models' preferred mode.
    return {
        "type": "semantic_vad",
        "eagerness": DICT_EAGERNESS_BY_SENSITIVITY.get(
            config.turn_detection_sensitivity or "", "auto"
        ),
    }


def _tool_choice(str_tool_choice: str | None) -> str | dict[str, str]:
    """The Realtime `tool_choice` for the neutral one."""
    if str_tool_choice is None:
        # Early return: the model decides.
        return "auto"
    if str_tool_choice == AI_TOOL_CHOICE_ANY:
        # Early return: some tool is required.
        return "required"
    # Normal return: this tool is required.
    return {"type": "function", "name": str_tool_choice}


def build_openai_realtime_history_items(
    config: AISpeechSessionConfig,
) -> list[dict[str, Any]]:
    """`conversation.item.create` events replaying the config's history."""
    list_events: list[dict[str, Any]] = []
    # Loop over the earlier exchanges, oldest first.
    for message in config.history:
        bool_user: bool = message.role == "user"
        list_events.append(
            {
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user" if bool_user else "assistant",
                    "content": [
                        {
                            "type": "input_text" if bool_user else "output_text",
                            "text": message.text,
                        }
                    ],
                },
            }
        )
    # Normal return with the history events.
    return list_events


@dataclass
class _ReplyPlayback:
    """
    One reply item's audio on the caller's playback timeline: the spans,
    in monotonic seconds, during which its chunks play. A gap between
    chunks is a separate span, so it never counts as heard.
    """

    str_item_id: str
    list_spans: list[tuple[float, float]] = field(default_factory=list)

    def add(self, float_start: float, float_end: float) -> None:
        """Adds one chunk's span, joining it to the last when they touch."""
        if self.list_spans and self.list_spans[-1][1] == float_start:
            self.list_spans[-1] = (self.list_spans[-1][0], float_end)
            # Early return: the chunk continues the last span.
            return
        self.list_spans.append((float_start, float_end))

    @property
    def float_starts(self) -> float:
        """When the item's first chunk starts playing."""
        # Normal return with the first span's start.
        return self.list_spans[0][0]

    @property
    def float_ends(self) -> float:
        """When the item's last received chunk finishes playing."""
        # Normal return with the last span's end.
        return self.list_spans[-1][1]

    def heard_ms(self, float_now: float) -> int:
        """Milliseconds of the item played by float_now."""
        float_heard: float = sum(
            max(0.0, min(float_now, float_end) - float_start)
            for float_start, float_end in self.list_spans
        )
        # Normal return, rounded down so it never exceeds the audio sent; the
        # microsecond absorbs float error in the clock arithmetic.
        return int(float_heard * MILLISECONDS_PER_SECOND + 1e-3)


class AIOpenAIRealtimeSession(AISpeechToSpeechSession):
    """One OpenAI Realtime conversation over one WebSocket."""

    def __init__(
        self,
        *,
        client: AIOpenAIRealtimeSpeechToSpeech,
        config: AISpeechSessionConfig,
        connection: Any,
    ) -> None:
        super().__init__(client=client, config=config)
        self._connection: Any = connection
        self._lock_send: asyncio.Lock = asyncio.Lock()
        self._bool_connection_failed: bool = False
        # Response bookkeeping: response.create while one is active is an
        # error, so a wanted response waits for response.done.
        self._bool_response_active: bool = False
        self._bool_response_wanted: bool = False
        self._str_response_id_active: str | None = None
        # The reader sends a wanted response.create only after delivering
        # the finished response's events, so a failed send keeps its usage.
        self._bool_response_create_due: bool = False
        # A failed response ends the session after its usage is delivered.
        self._exception_after_events: AiProviderRequestError | None = None
        # Real-time playback clock for the reply audio, to tell the model
        # how much the user heard when they interrupt. Replies play in
        # arrival order; each item keeps the spans it played.
        self._func_clock: Callable[[], float] = time.monotonic
        self._float_playback_ends_monotonic: float = 0.0
        self._list_playback: list[_ReplyPlayback] = []
        # Audio still arriving from a response the user interrupted is
        # dropped: the cancel is on its way. An interruption before the
        # response's id is known mutes the next response.created.
        self._set_response_ids_muted: set[str] = set()
        self._bool_mute_next_response: bool = False
        # The model's final transcript of each reply item, held until its
        # audio would have finished playing.
        self._dict_final_transcripts: dict[str, asyncio.TimerHandle] = {}
        # Running usage totals; each update is reported in full.
        self._dict_usage: dict[str, int] = {}
        self._float_transcription_seconds: float = 0.0

    async def _send(self, dict_event: dict[str, Any]) -> None:
        """Sends one client event."""
        async with self._lock_send:
            await self._connection.send(dict_event)

    async def _send_caller_event(self, dict_event: dict[str, Any]) -> None:
        """
        Sends one event for the caller, raising only documented errors: a
        send after the socket closed means the session has ended.
        """
        try:
            await self._send(dict_event)
        except Exception as exception:
            if (
                self.closed
                or self._bool_connection_failed
                or _is_connection_closed(exception)
            ):
                raise AISpeechToSpeechSessionClosedError(
                    f"Speech-to-speech session {self.session_id} has ended; "
                    "events() reports why."
                ) from exception
            raise map_openai_realtime_exception(exception) from exception

    async def _start(
        self, str_default_voice_id: str, float_timeout_seconds: float
    ) -> None:
        """
        Configures the session, waits for the provider to accept the
        settings, and replays the history.

        Raises:
            AiProviderRequestError: The provider refused the settings.
            asyncio.TimeoutError: No acknowledgment within the timeout.
        """
        await self._send(
            build_openai_realtime_session_update(
                self.provider_config, str_default_voice_id
            )
        )
        await asyncio.wait_for(
            self._wait_for_session_updated(), timeout=float_timeout_seconds
        )
        # Loop over the history items in order.
        for dict_event in build_openai_realtime_history_items(self.provider_config):
            await self._send(dict_event)

    async def _wait_for_session_updated(self) -> None:
        """Reads until session.updated, raising the provider's refusal."""
        while True:
            event: Any = await self._connection.recv()
            str_type: str = str(_get(event, "type", ""))
            if str_type == "session.updated":
                # Early return: the settings took effect.
                return
            if str_type == "error":
                object_error: Any = _get(event, "error")
                raise map_openai_realtime_error(
                    _get(object_error, "code"),
                    _get(object_error, "type"),
                    str(_get(object_error, "message", "")),
                )
            # No input has been sent yet, so nothing here is the caller's.
            _LOGGER.debug("openai realtime event before session.updated: %s", str_type)

    async def _request_response(self, *, bool_interrupt: bool = False) -> None:
        """
        Asks the model to answer: now when no response is running, else
        after the running one ends (cancelling it first when the user's new
        input interrupts it).
        """
        if not self._bool_response_active:
            self._bool_response_active = True
            await self._send_caller_event({"type": "response.create"})
            # Early return: the response starts now.
            return
        self._bool_response_wanted = True
        if bool_interrupt:
            await self._send_caller_event({"type": "response.cancel"})

    async def _send_audio_provider(self, pcm: bytes) -> None:
        await self._send_caller_event(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(pcm).decode("ascii"),
            }
        )

    async def _send_text_provider(self, text: str) -> None:
        # Typing over the reply stops it, whether or not the model is still
        # generating it.
        if await self._interrupt_playback():
            self._emit_event(AISpeechInterruptedEvent())
        await self._send_caller_event(
            {
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": text}],
                },
            }
        )
        await self._request_response(bool_interrupt=True)

    async def _send_tool_result_provider(
        self, tool_call_id: str, str_content: str
    ) -> None:
        await self._send_caller_event(
            {
                "type": "conversation.item.create",
                "item": {
                    "type": "function_call_output",
                    "call_id": tool_call_id,
                    "output": str_content,
                },
            }
        )
        await self._request_response()

    async def _send_image_provider(self, image: bytes, mime_type: str) -> None:
        str_data_url: str = f"data:{mime_type};base64," + base64.b64encode(
            image
        ).decode("ascii")
        await self._send_caller_event(
            {
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_image", "image_url": str_data_url}],
                },
            }
        )

    async def _end_user_turn_provider(self) -> None:
        await self._send_caller_event({"type": "input_audio_buffer.commit"})
        await self._request_response()

    def _track_reply_audio(self, str_item_id: str | None, int_byte_count: int) -> None:
        """Puts one reply audio chunk on the real-time playback timeline."""
        float_now: float = self._func_clock()
        float_start: float = max(float_now, self._float_playback_ends_monotonic)
        float_end: float = (
            float_start + int_byte_count / 2 / OPENAI_REALTIME_SAMPLE_RATE
        )
        str_item: str = str_item_id or ""
        # Items that finished playing need nothing at an interruption; the
        # chunk's own item keeps its spans so far.
        self._list_playback = [
            playback
            for playback in self._list_playback
            if playback.float_ends > float_now or playback.str_item_id == str_item
        ]
        playback_item: _ReplyPlayback | None = next(
            (p for p in self._list_playback if p.str_item_id == str_item), None
        )
        if playback_item is None:
            playback_item = _ReplyPlayback(str_item_id=str_item)
            self._list_playback.append(playback_item)
        playback_item.add(float_start, float_end)
        self._float_playback_ends_monotonic = float_end

    async def _interrupt_playback(self) -> bool:
        """
        When reply audio is still playing, tells the model what the user
        heard: the playing item is truncated where playback stopped, and
        items queued behind it are deleted. Audio still arriving from the
        running response is dropped. Returns True when audio was playing,
        so the caller emits `interrupted`.
        """
        float_now: float = self._func_clock()
        if self._bool_response_active:
            # The running response is being cancelled: drop its audio, even
            # before its first chunk arrives.
            if self._str_response_id_active is None:
                self._bool_mute_next_response = True
            else:
                self._set_response_ids_muted.add(self._str_response_id_active)
        if float_now >= self._float_playback_ends_monotonic:
            # Early return: nothing was playing.
            return False
        list_events: list[dict[str, Any]] = []
        # Loop over the items whose audio had not finished playing.
        for playback in self._list_playback:
            if playback.float_ends <= float_now or not playback.str_item_id:
                continue
            if playback.float_starts >= float_now:
                list_events.append(
                    {
                        "type": "conversation.item.delete",
                        "item_id": playback.str_item_id,
                    }
                )
            else:
                list_events.append(
                    {
                        "type": "conversation.item.truncate",
                        "item_id": playback.str_item_id,
                        "content_index": 0,
                        "audio_end_ms": playback.heard_ms(float_now),
                    }
                )
        # The cut items were not heard in full: their final transcripts
        # never come due.
        for dict_event in list_events:
            handle: asyncio.TimerHandle | None = self._dict_final_transcripts.pop(
                str(dict_event["item_id"]), None
            )
            if handle is not None:
                handle.cancel()
        self._list_playback = []
        self._float_playback_ends_monotonic = float_now
        try:
            # Loop over the truncations and deletions in playback order.
            for dict_event in list_events:
                await self._send(dict_event)
        except Exception as exception:
            # Fail open: the interruption still reaches the caller.
            _LOGGER.debug(
                "openai realtime truncate not sent: %s", exception.__class__.__name__
            )
        # Normal return: audio was playing.
        return True

    def _usage_event(self) -> AISpeechUsageEvent:
        """The session's running usage so far."""
        dict_usage: dict[str, int] = self._dict_usage
        # Normal return with the cumulative usage.
        return AISpeechUsageEvent(
            usage=AISpeechUsage(
                input_speech_tokens=dict_usage.get("input_audio", 0),
                input_text_tokens=dict_usage.get("input_text", 0),
                input_image_tokens=dict_usage.get("input_image", 0),
                output_speech_tokens=dict_usage.get("output_audio", 0),
                output_text_tokens=dict_usage.get("output_text", 0),
                cached_input_speech_tokens=dict_usage.get("cached_audio", 0),
                cached_input_text_tokens=dict_usage.get("cached_text", 0),
                cached_input_image_tokens=dict_usage.get("cached_image", 0),
                transcription_audio_seconds=self._float_transcription_seconds,
            )
        )

    def _add_response_usage(self, object_usage: Any) -> None:
        """Adds one response.done usage block to the running totals."""
        object_input: Any = _get(object_usage, "input_token_details")
        object_cached: Any = _get(object_input, "cached_tokens_details")
        object_output: Any = _get(object_usage, "output_token_details")
        # Loop over the (total key, details object, field) triples.
        for str_key, object_details, str_field in (
            ("input_audio", object_input, "audio_tokens"),
            ("input_text", object_input, "text_tokens"),
            ("input_image", object_input, "image_tokens"),
            ("cached_audio", object_cached, "audio_tokens"),
            ("cached_text", object_cached, "text_tokens"),
            ("cached_image", object_cached, "image_tokens"),
            ("output_audio", object_output, "audio_tokens"),
            ("output_text", object_output, "text_tokens"),
        ):
            self._dict_usage[str_key] = self._dict_usage.get(str_key, 0) + int(
                _get(object_details, str_field, 0) or 0
            )

    def _final_transcript(self, str_item_id: str, str_text: str) -> list[AISpeechEvent]:
        """
        The final transcript of one reply item: returned now when its audio
        has finished playing, else delivered when it will have, unless an
        interruption cuts the item first.
        """
        event_final: AISpeechTranscriptEvent = AISpeechTranscriptEvent(
            role="assistant", text=str_text, final=True
        )
        playback_item: _ReplyPlayback | None = next(
            (p for p in self._list_playback if p.str_item_id == str_item_id), None
        )
        float_wait: float = (
            playback_item.float_ends - self._func_clock()
            if playback_item is not None
            else 0.0
        )
        if float_wait <= 0.0:
            # Early return: the text is already heard.
            return [event_final]

        def _release() -> None:
            if self._dict_final_transcripts.pop(str_item_id, None) is not None:
                self._emit_event(event_final)

        self._dict_final_transcripts[str_item_id] = (
            asyncio.get_running_loop().call_later(float_wait, _release)
        )
        # Normal return: the transcript comes due later.
        return []

    async def _map_event(self, event: Any) -> list[AISpeechEvent]:
        """Maps one server event to neutral events, acting on it as needed."""
        str_type: str = str(_get(event, "type", ""))
        if str_type == "response.output_audio.delta":
            bytes_audio: bytes = base64.b64decode(_get(event, "delta", "") or "")
            if not bytes_audio or (
                _get(event, "response_id") in self._set_response_ids_muted
            ):
                # Early return: an empty chunk, or audio from an
                # interrupted response.
                return []
            self._track_reply_audio(_get(event, "item_id"), len(bytes_audio))
            # Early return with the reply audio.
            return [
                AISpeechAudioOutputEvent(
                    audio=bytes_audio, sample_rate_hertz=OPENAI_REALTIME_SAMPLE_RATE
                )
            ]
        if str_type == "response.output_audio_transcript.delta":
            str_delta: str = str(_get(event, "delta", "") or "")
            # Early return with the reply's text as it is generated.
            return (
                [AISpeechTranscriptEvent(role="assistant", text=str_delta, final=False)]
                if str_delta
                else []
            )
        if str_type == "response.output_audio_transcript.done":
            if _get(event, "response_id") in self._set_response_ids_muted:
                # Early return: the user interrupted this reply.
                return []
            # Early return with the reply's whole text, now or once its
            # audio would have finished playing.
            return self._final_transcript(
                str(_get(event, "item_id", "") or ""),
                str(_get(event, "transcript", "") or ""),
            )
        if str_type == "input_audio_buffer.speech_started":
            list_started: list[AISpeechEvent] = []
            if await self._interrupt_playback():
                list_started.append(AISpeechInterruptedEvent())
            list_started.append(AISpeechUserSpeechStartedEvent())
            # Early return with the user's speech start.
            return list_started
        if str_type == "input_audio_buffer.speech_stopped":
            # Early return with the user's speech end.
            return [AISpeechUserSpeechEndedEvent()]
        if str_type == "conversation.item.input_audio_transcription.delta":
            str_user_delta: str = str(_get(event, "delta", "") or "")
            # Early return with the user's words as they are recognized.
            return (
                [AISpeechTranscriptEvent(role="user", text=str_user_delta, final=False)]
                if str_user_delta
                else []
            )
        if str_type == "conversation.item.input_audio_transcription.completed":
            object_usage: Any = _get(event, "usage")
            if _get(object_usage, "type") == "duration":
                self._float_transcription_seconds += float(
                    _get(object_usage, "seconds", 0.0) or 0.0
                )
            # Early return with the user's recognized speech and the usage.
            return [
                AISpeechTranscriptEvent(
                    role="user",
                    text=str(_get(event, "transcript", "") or ""),
                    final=True,
                ),
                self._usage_event(),
            ]
        if str_type == "response.created":
            self._bool_response_active = True
            self._str_response_id_active = _get(_get(event, "response"), "id")
            if self._bool_mute_next_response:
                self._bool_mute_next_response = False
                if self._str_response_id_active is not None:
                    self._set_response_ids_muted.add(self._str_response_id_active)
            # Early return: bookkeeping only.
            return []
        if str_type == "response.output_item.done":
            if _get(event, "response_id") in self._set_response_ids_muted:
                await self._drop_muted_tool_call(_get(event, "item"))
                # Early return: the caller interrupted this response, so its
                # tool call is not run.
                return []
            # Early return with the tool call, if the item is a finished one.
            return await self._tool_call_events(_get(event, "item"))
        if str_type == "response.done":
            # Early return with the response's end events.
            return await self._on_response_done(_get(event, "response"))
        # Normal return: an event the neutral types do not carry.
        return []

    async def _drop_muted_tool_call(self, object_item: Any) -> None:
        """
        Removes a function call that finished in a response the caller
        interrupted, so the model does not see a call that was never
        answered. Fails open: the drop matters more than the cleanup.
        """
        if _get(object_item, "type") != ITEM_TYPE_FUNCTION_CALL:
            # Early return: not a tool call.
            return None
        str_item_id: str = str(_get(object_item, "id", "") or "")
        _LOGGER.info(
            "openai realtime dropped tool call %s from an interrupted response",
            _get(object_item, "name"),
        )
        if not str_item_id:
            # Early return: no item to delete.
            return None
        try:
            await self._send(
                {"type": "conversation.item.delete", "item_id": str_item_id}
            )
        except Exception as exception:
            _LOGGER.debug("openai realtime item delete failed: %s", exception)
        # Normal return after the delete.
        return None

    async def _tool_call_events(self, object_item: Any) -> list[AISpeechEvent]:
        """
        The tool call a finished function_call item asks for. A call from a
        cancelled or cut-off response is not run, and arguments that are
        not a JSON object go back to the model as an error for it to retry.
        """
        if (
            _get(object_item, "type") != ITEM_TYPE_FUNCTION_CALL
            or _get(object_item, "status") != ITEM_STATUS_COMPLETED
        ):
            # Early return: another item, or a call the model did not finish.
            return []
        str_call_id: str = str(_get(object_item, "call_id", "") or "")
        str_arguments: str = str(_get(object_item, "arguments", "") or "") or "{}"
        try:
            dict_input: Any = json.loads(str_arguments)
        except json.JSONDecodeError:
            dict_input = None
        if not isinstance(dict_input, dict):
            _LOGGER.warning(
                "openai realtime tool call %s arguments are not a JSON object",
                _get(object_item, "name"),
            )
            await self._send(
                {
                    "type": "conversation.item.create",
                    "item": {
                        "type": "function_call_output",
                        "call_id": str_call_id,
                        "output": json.dumps(
                            {"error": "The arguments were not a JSON object."}
                        ),
                    },
                }
            )
            self._bool_response_wanted = True
            # Early return: the model retries; the caller runs nothing.
            return []
        # Normal return with the tool call.
        return [
            AISpeechToolCallEvent(
                tool_call=AIToolCall(
                    id=str_call_id,
                    name=str(_get(object_item, "name", "")),
                    input=dict_input,
                )
            )
        ]

    async def _on_response_done(self, object_response: Any) -> list[AISpeechEvent]:
        """
        Usage and turn end. A response the caller asked for meanwhile is
        due once these events are delivered; a failed response ends the
        session after its usage.
        """
        list_events: list[AISpeechEvent] = []
        self._bool_response_active = False
        self._set_response_ids_muted.discard(str(_get(object_response, "id", "")))
        self._str_response_id_active = None
        str_status: str | None = _get(object_response, "status")
        object_details: Any = _get(object_response, "status_details")
        if (
            str_status == RESPONSE_STATUS_CANCELLED
            and _get(object_details, "reason") == RESPONSE_REASON_CLIENT_CANCELLED
            and await self._interrupt_playback()
        ):
            list_events.append(AISpeechInterruptedEvent())
        object_usage: Any = _get(object_response, "usage")
        if object_usage is not None:
            self._add_response_usage(object_usage)
            list_events.append(self._usage_event())
        if str_status == RESPONSE_STATUS_FAILED:
            object_error: Any = _get(object_details, "error")
            self._bool_response_wanted = False
            self._exception_after_events = map_openai_realtime_error(
                _get(object_error, "code"),
                _get(object_error, "type"),
                str(_get(object_error, "message", "") or "the response failed."),
            )
            # Early return with the failed response's usage.
            return list_events
        list_events.append(AISpeechTurnEndEvent())
        if self._bool_response_wanted:
            self._bool_response_wanted = False
            self._bool_response_active = True
            self._bool_response_create_due = True
        # Normal return with the end-of-response events.
        return list_events

    async def _events_provider(self) -> AsyncIterator[AISpeechEvent]:
        try:
            while True:
                event: Any = await self._connection.recv()
                if _get(event, "type") == "error":
                    object_error: Any = _get(event, "error")
                    str_code: str | None = _get(object_error, "code")
                    str_kind: str | None = _get(object_error, "type")
                    str_message: str = str(_get(object_error, "message", ""))
                    if str_code == ERROR_CODE_SESSION_EXPIRED:
                        _LOGGER.info(
                            "openai realtime session %s ended at the provider's "
                            "time limit",
                            self.session_id,
                        )
                        self._bool_connection_failed = True
                        self._set_end_reason(SESSION_END_TIME_LIMIT)
                        # Early return: a provider limit is a clean end.
                        return
                    if str_code in DICT_FATAL_ERROR_BY_CODE or (
                        str_kind == ERROR_TYPE_SERVER
                    ):
                        self._bool_connection_failed = True
                        raise map_openai_realtime_error(str_code, str_kind, str_message)
                    # One client event was refused; the session carries on.
                    _LOGGER.warning(
                        "openai realtime refused an event: %s: %s",
                        str_code,
                        str_message,
                    )
                    continue
                for event_neutral in await self._map_event(event):
                    yield event_neutral
                if self._exception_after_events is not None:
                    exception_failed: AiProviderRequestError = (
                        self._exception_after_events
                    )
                    self._exception_after_events = None
                    self._bool_connection_failed = True
                    raise exception_failed
                if self._bool_response_create_due:
                    self._bool_response_create_due = False
                    await self._send({"type": "response.create"})
        except AiProviderRequestError:
            raise
        except Exception as exception:
            if self.closed:
                # Any read failure after close() started ends a deliberate
                # close.
                _LOGGER.debug(
                    "openai realtime read ended after close: %s",
                    exception.__class__.__name__,
                )
                # Early return: the socket was closed on purpose.
                return
            self._bool_connection_failed = True
            if _is_clean_close(exception):
                # Early return: the provider closed the socket normally;
                # end_reason stays provider_closed.
                return
            raise map_openai_realtime_exception(exception) from exception

    async def _close_provider(self) -> None:
        # Loop over the held transcripts: they never come due once closed.
        for handle in self._dict_final_transcripts.values():
            handle.cancel()
        self._dict_final_transcripts.clear()
        try:
            await self._connection.close()
        except Exception as exception:
            # Fail open: the socket may already be gone.
            _LOGGER.debug(
                "openai realtime close failed: %s", exception.__class__.__name__
            )

    async def _abort_provider(self) -> None:
        await self._close_provider()


class AIOpenAIRealtimeSpeechToSpeech(AIOpenAIBase, AIBaseSpeechToSpeech):
    """
    OpenAI Realtime speech-to-speech: gpt-realtime-2.1 (default),
    gpt-realtime-2.1-mini, gpt-realtime-2, gpt-realtime-1.5, and gpt-realtime.
    Uses OPENAI_API_KEY and the OpenAI base-URL settings, like the other
    OpenAI engines.
    """

    PROVIDER_ENGINE_TOKEN: ClassVar[str] = OPENAI_REALTIME_ENGINE_TOKEN
    SUPPORTED_SPEECH_TO_SPEECH_MODELS: ClassVar[tuple[str, ...]] = (
        MODEL_GPT_REALTIME_2_1,
        MODEL_GPT_REALTIME_2_1_MINI,
        MODEL_GPT_REALTIME_2,
        MODEL_GPT_REALTIME_1_5,
        MODEL_GPT_REALTIME,
    )

    def __init__(self, model: str | None = None, **kwargs: Any) -> None:
        """
        Args:
            model: Realtime model id; defaults to gpt-realtime-2.1.
            **kwargs: AIOpenAIBase options: api_key, base_url, retry_policy.
        """
        resolved_model: str = model or DEFAULT_OPENAI_REALTIME_MODEL
        AIOpenAIBase.__init__(self, **kwargs)
        AIBaseSpeechToSpeech.__init__(self, model=resolved_model)
        enforce_model_lifecycle(PROVIDER_OPENAI, resolved_model)

    def list_model_names(self) -> list[str]:
        """The Realtime models this engine opens sessions on."""
        # Normal return with the catalog.
        return list(self.SUPPORTED_SPEECH_TO_SPEECH_MODELS)

    @property
    def capabilities(self) -> AISpeechToSpeechCapabilities:
        """What the client's Realtime model supports."""
        str_model: str = self.model or DEFAULT_OPENAI_REALTIME_MODEL
        tuple_limits: tuple[int, int] = DICT_LIMITS_BY_MODEL.get(
            str_model, DICT_LIMITS_BY_MODEL[DEFAULT_OPENAI_REALTIME_MODEL]
        )
        pricing: AIModelPricing | None = get_model_pricing(PROVIDER_OPENAI, str_model)
        # Normal return with the descriptor.
        return AISpeechToSpeechCapabilities(
            model=str_model,
            context_window_length=tuple_limits[0],
            max_output_tokens=tuple_limits[1],
            input_sample_rates=list(OPENAI_REALTIME_CALLER_SAMPLE_RATES),
            output_sample_rates=list(OPENAI_REALTIME_CALLER_SAMPLE_RATES),
            native_input_sample_rates=[OPENAI_REALTIME_SAMPLE_RATE],
            native_output_sample_rates=[OPENAI_REALTIME_SAMPLE_RATE],
            turn_detection_modes=[
                TURN_DETECTION_SEMANTIC,
                TURN_DETECTION_SERVER,
                TURN_DETECTION_MANUAL,
            ],
            supports_image_input=True,
            context_overflow_modes=[CONTEXT_OVERFLOW_TRUNCATE, CONTEXT_OVERFLOW_ERROR],
            voices=[
                AISpeechVoice(voice_id=str_voice, locale="en-US", polyglot=True)
                for str_voice in TUPLE_OPENAI_REALTIME_VOICE_IDS
            ],
            default_voice_id=DEFAULT_OPENAI_REALTIME_VOICE,
            supports_text_input=True,
            supports_tool_use=True,
            supports_async_tool_calls=False,
            supports_interruption=True,
            supports_transcripts=True,
            supports_turn_detection_sensitivity=True,
            supports_sampling_parameters=False,
            supports_history=True,
            max_session_seconds=OPENAI_REALTIME_MAX_SESSION_SECONDS,
            pricing=pricing,
        )

    async def _open_session_provider(
        self, config: AISpeechSessionConfig
    ) -> AIOpenAIRealtimeSession:
        manager: Any = self.async_client.realtime.connect(
            model=self.model, max_retries=0
        )
        connection: Any = None
        try:
            connection = await asyncio.wait_for(
                manager.enter(), timeout=OPENAI_REALTIME_OPEN_TIMEOUT_SECONDS
            )
            # The first event says whether the model opened: session.created,
            # or an error such as model_not_found before the socket closes.
            first_event: Any = await asyncio.wait_for(
                connection.recv(), timeout=OPENAI_REALTIME_OPEN_TIMEOUT_SECONDS
            )
            if _get(first_event, "type") == "error":
                object_error: Any = _get(first_event, "error")
                raise map_openai_realtime_error(
                    _get(object_error, "code"),
                    _get(object_error, "type"),
                    str(_get(object_error, "message", "")),
                )
            session: AIOpenAIRealtimeSession = AIOpenAIRealtimeSession(
                client=self, config=config, connection=connection
            )
            await session._start(
                DEFAULT_OPENAI_REALTIME_VOICE, OPENAI_REALTIME_OPEN_TIMEOUT_SECONDS
            )
        except BaseException as exception:
            # No session reaches the caller, so close the socket here, on
            # cancellation too.
            if connection is not None:
                try:
                    await connection.close()
                except Exception as exception_close:
                    _LOGGER.debug(
                        "openai realtime close after a failed open: %s",
                        exception_close.__class__.__name__,
                    )
            if not isinstance(exception, Exception) or isinstance(
                exception, AiProviderRequestError
            ):
                # Cancellation, an interrupt, or an already-typed refusal:
                # cleaned up, raised unchanged.
                raise
            if isinstance(exception, asyncio.TimeoutError):
                raise AiProviderRequestError(
                    "OpenAI Realtime did not open a session within "
                    f"{OPENAI_REALTIME_OPEN_TIMEOUT_SECONDS:.0f} s.",
                    status_code=None,
                    provider_engine=OPENAI_REALTIME_ENGINE_TOKEN,
                    fallback_reason=AiFallbackReason.UNAVAILABLE,
                ) from exception
            raise map_openai_realtime_exception(exception) from exception
        # Normal return with the open, configured session.
        return session


__all__ = [
    "AIOpenAIRealtimeSession",
    "AIOpenAIRealtimeSpeechToSpeech",
    "DEFAULT_OPENAI_REALTIME_MODEL",
    "MODEL_GPT_REALTIME",
    "MODEL_GPT_REALTIME_1_5",
    "MODEL_GPT_REALTIME_2",
    "MODEL_GPT_REALTIME_2_1",
    "MODEL_GPT_REALTIME_2_1_MINI",
    "OPENAI_REALTIME_ENGINE_TOKEN",
    "build_openai_realtime_history_items",
    "build_openai_realtime_session_update",
    "map_openai_realtime_error",
    "map_openai_realtime_exception",
]
