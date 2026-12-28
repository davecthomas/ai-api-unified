"""
Speech-to-text across providers, with fallback.

`speech_to_text_with_fallback` takes recorded audio as bytes plus its MIME
type and an ordered list of engines, each with an optional per-call API key.
It tries the engines in order and returns the first transcript, naming the
engine and model that produced it.

Engines:

- "openai": the OpenAI transcription endpoint. It takes browser recordings
  (audio/webm with Opus, Safari's audio/mp4) as they are.
- "google": with an API key (passed in the call, or GOOGLE_AUTH_METHOD=api_key
  in the environment), a Gemini generateContent call with the audio attached
  inline. A Gemini API key from AI Studio works; Cloud Speech-to-Text does not
  need to be enabled. With GOOGLE_AUTH_METHOD=service_account and no key in
  the call, Cloud Speech-to-Text through AIVoiceGoogle.

A failure moves to the next engine when it carries a fallback reason in
`fallback_reasons` (by default: unavailable, rate limited, quota exhausted,
auth rejected, model unavailable), or when the engine has no key, its SDK
extra is not installed, or its model is retired. Any other failure (a bad request, an audio format
the provider rejects) stops the chain and is raised as it is. When every
engine fails, AiSpeechToTextFallbackError names each attempt.

Input checks run once, before any engine is called: empty audio, a MIME type
no engine here accepts, and audio over `max_bytes` raise
AiSpeechToTextInputError. Duration is not checked, since that would mean
decoding the audio locally.

One transcription writes one request cost record holding every engine it
called. An engine with no key was never called, so it is not on the record.
Gemini models are priced; a model with no token price on record, such as
OpenAI's transcription models, is recorded as unpriced.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Callable, TypeVar

from pydantic import BaseModel, ConfigDict, Field

from ai_api_unified.ai_base import provider_reported_kwargs
from ai_api_unified.ai_provider_exceptions import (
    AiFallbackReason,
    AiProviderConfigurationError,
    AiProviderConfigurationValueError,
    AiProviderDependencyUnavailableError,
    AiProviderRequestError,
    AiProviderRuntimeError,
)
from ai_api_unified.engine_models import (
    DEFAULT_GEMINI_STT_MODEL,
    DEFAULT_OPENAI_STT_MODEL,
    GOOGLE_CLOUD_STT_MODEL,
)
from ai_api_unified.middleware.observability import get_observability_middleware
from ai_api_unified.middleware.observability_runtime import (
    AiApiCallContextModel,
    AiApiCallResultSummaryModel,
    OBSERVABILITY_DIRECTION_INPUT,
    ObservabilityMetadataValue,
    TOKEN_COUNT_SOURCE_NONE,
    TOKEN_COUNT_SOURCE_PROVIDER,
    execute_observed_call,
    get_observability_context,
    resolve_originating_caller,
)
from ai_api_unified.middleware.request_cost import request_cost_scope
from ai_api_unified.pricing.model_pricing import AIModelPricing
from ai_api_unified.pricing.pricing_registry import (
    PROVIDER_GOOGLE,
    PROVIDER_OPENAI,
    enforce_model_lifecycle,
    get_model_pricing,
)
from ai_api_unified.util.env_settings import EnvSettings
from ai_api_unified.util.log_safety import describe_exception

_LOGGER: logging.Logger = logging.getLogger(__name__)

STT_ENGINE_OPENAI: str = "openai"
STT_ENGINE_GOOGLE: str = "google"
# Order is the recommended default fallback order.
TUPLE_SPEECH_TO_TEXT_ENGINES: tuple[str, ...] = (STT_ENGINE_OPENAI, STT_ENGINE_GOOGLE)

# The names a transcription has on cost records and events.
CAPABILITY_SPEECH_TO_TEXT: str = "speech_to_text"
OPERATION_SPEECH_TO_TEXT: str = "speech_to_text"

TypedCallReturnType = TypeVar("TypedCallReturnType")

OPENAI_STT_BASE_URL: str = "https://api.openai.com/v1"
# Gemini caps a whole inline request at 20 MB; OpenAI caps a file at 25 MB.
DEFAULT_STT_MAX_BYTES: int = 19 * 1024 * 1024
STT_TIMEOUT_SECONDS: float = 120.0

GEMINI_STT_INSTRUCTION: str = (
    "Transcribe the speech in this audio exactly as spoken. Return only the "
    "transcript text, with no labels, timestamps, or commentary. If there is "
    "no speech, return nothing."
)

# Audio MIME type (parameters stripped) to the file extension OpenAI reads
# the format from. Every engine here accepts these.
DICT_STT_MIME_EXTENSIONS: dict[str, str] = {
    "audio/webm": "webm",
    "audio/mp4": "mp4",
    "audio/m4a": "m4a",
    "audio/x-m4a": "m4a",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/wave": "wav",
    "audio/ogg": "ogg",
    "audio/flac": "flac",
    "audio/x-flac": "flac",
}

FROZENSET_DEFAULT_STT_FALLBACK_REASONS: frozenset[AiFallbackReason] = frozenset(
    {
        AiFallbackReason.UNAVAILABLE,
        AiFallbackReason.RATE_LIMITED,
        AiFallbackReason.QUOTA_EXHAUSTED,
        AiFallbackReason.AUTH_REJECTED,
        AiFallbackReason.MODEL_UNAVAILABLE,
    }
)


class AiSpeechToTextInputError(AiProviderConfigurationValueError):
    """The audio was refused before any engine was called (size, type, empty)."""


class AISpeechToTextCandidate(BaseModel):
    """
    One engine to try.

    Attributes:
        engine: "openai" or "google".
        model: Model override; None uses the engine default.
        api_key: Key for this call alone. None reads the engine's usual
            environment setting (OPENAI_API_KEY, GOOGLE_GEMINI_API_KEY, or
            the Google service account).
    """

    model_config = ConfigDict(frozen=True)

    engine: str
    model: str | None = None
    api_key: str | None = Field(default=None, repr=False)


class AISpeechToTextAttempt(BaseModel):
    """One engine that failed before the chain moved on."""

    engine: str
    model: str
    error_type: str
    message: str
    status_code: int | None = None
    fallback_reason: str | None = None


class AISpeechToTextResult(BaseModel):
    """
    A transcript and what produced it.

    Attributes:
        text: The transcript, stripped. Empty when the audio held no speech.
        engine: The engine that answered.
        model: The model that answered.
        audio_seconds: Audio length, when the provider reports it (OpenAI
            models billed by duration). None otherwise.
        audio_input_tokens: The audio share of input_tokens, when the
            provider reports it (Gemini). Some models bill audio tokens at a
            higher rate than text tokens.
        input_tokens: Billed input tokens, when the provider reports them.
        output_tokens: Billed output tokens, thinking included, when the
            provider reports them.
        attempts: Engines that failed before this one, in order.
    """

    text: str
    engine: str
    model: str
    audio_seconds: float | None = None
    audio_input_tokens: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    attempts: list[AISpeechToTextAttempt] = Field(default_factory=list)


@dataclass(frozen=True)
class _Transcription:
    """
    One provider's answer, with what the cost record needs besides the
    result: `reported` holds the model and answer id the provider wrote.
    """

    result: AISpeechToTextResult
    reasoning_tokens: int | None = None
    cached_input_tokens: int | None = None
    cached_audio_input_tokens: int | None = None
    reported: dict[str, str | None] = field(default_factory=dict)


class AiSpeechToTextFallbackError(AiProviderRuntimeError):
    """Every engine failed; `attempts` holds one entry per engine, in order."""

    def __init__(self, attempts: list[AISpeechToTextAttempt]) -> None:
        str_summary: str = "; ".join(
            f"{attempt.engine}/{attempt.model}: {attempt.error_type}: {attempt.message}"
            for attempt in attempts
        )
        super().__init__(f"Speech-to-text failed on every engine. {str_summary}")
        self.attempts: list[AISpeechToTextAttempt] = attempts


def list_speech_to_text_engines() -> tuple[str, ...]:
    """
    The engines `speech_to_text_with_fallback` accepts, in the default order.

    A caller holding keys for some of these can offer speech-to-text when
    any of them is present: an OpenAI key for "openai", a Gemini API key for
    "google".
    """
    # Normal return with the supported engine tokens.
    return TUPLE_SPEECH_TO_TEXT_ENGINES


def normalize_audio_mime_type(mime_type: str) -> str:
    """
    The MIME type without parameters, lowercased ("audio/webm;codecs=opus"
    becomes "audio/webm").

    Raises:
        AiSpeechToTextInputError: When no engine here accepts the type.
    """
    str_base: str = (mime_type or "").split(";", 1)[0].strip().lower()
    if str_base not in DICT_STT_MIME_EXTENSIONS:
        raise AiSpeechToTextInputError(
            f"Audio type {mime_type!r} is not supported for speech-to-text. "
            f"Supported: {', '.join(sorted(DICT_STT_MIME_EXTENSIONS))}."
        )
    # Normal return with the bare MIME type.
    return str_base


def speech_to_text_with_fallback(
    audio_bytes: bytes,
    mime_type: str,
    candidates: Sequence[AISpeechToTextCandidate],
    *,
    language: str | None = None,
    max_bytes: int = DEFAULT_STT_MAX_BYTES,
    fallback_reasons: frozenset[AiFallbackReason] = (
        FROZENSET_DEFAULT_STT_FALLBACK_REASONS
    ),
) -> AISpeechToTextResult:
    """
    Transcribe audio on the first engine in `candidates` that succeeds.

    Args:
        audio_bytes: The recording.
        mime_type: Its MIME type, e.g. "audio/webm;codecs=opus" or "audio/mp4".
        candidates: Engines to try, in order.
        language: Optional language hint, ISO 639-1 ("en") or BCP-47
            ("en-US"). None lets the provider detect it.
        max_bytes: Larger audio is refused before any call.
        fallback_reasons: Failure reasons that move to the next engine.

    Returns:
        The transcript, the engine and model that produced it, usage where
        reported, and the attempts that failed first.

    Raises:
        AiSpeechToTextInputError: Empty, oversized, or unsupported audio, or
            no candidates, or an unknown engine.
        AiProviderRequestError: An engine failed for a reason not in
            `fallback_reasons`; earlier attempts are on `.stt_attempts`.
        AiSpeechToTextFallbackError: Every engine failed.
    """
    str_mime: str = _validate_input(audio_bytes, mime_type, candidates, max_bytes)
    with request_cost_scope(OPERATION_SPEECH_TO_TEXT) as scope:
        result: AISpeechToTextResult = _transcribe_on_first(
            audio_bytes, str_mime, candidates, language, fallback_reasons
        )
        scope.mark_served()
    # Normal return with the first transcript.
    return result


def _transcribe_on_first(
    audio_bytes: bytes,
    str_mime: str,
    candidates: Sequence[AISpeechToTextCandidate],
    language: str | None,
    fallback_reasons: frozenset[AiFallbackReason],
) -> AISpeechToTextResult:
    """The transcript from the first engine that answers."""
    list_attempts: list[AISpeechToTextAttempt] = []
    # Loop over the engines in order until one answers.
    for candidate in candidates:
        str_engine: str = candidate.engine.strip().lower()
        str_model: str = _model_for(str_engine, candidate)
        try:
            result: AISpeechToTextResult = _transcribe_once(
                str_engine, str_model, candidate, audio_bytes, str_mime, language
            )
        except Exception as exception:
            attempt: AISpeechToTextAttempt = _attempt_from(
                str_engine, str_model, exception
            )
            if not _moves_on(exception, fallback_reasons):
                setattr(exception, "stt_attempts", [*list_attempts, attempt])
                raise
            _LOGGER.warning(
                "Speech-to-text on %s/%s failed (%s); trying the next engine.",
                str_engine,
                str_model,
                attempt.fallback_reason or attempt.error_type,
            )
            list_attempts.append(attempt)
            continue
        # Normal return with the first transcript.
        return result.model_copy(update={"attempts": list_attempts})
    raise AiSpeechToTextFallbackError(list_attempts)


async def aspeech_to_text_with_fallback(
    audio_bytes: bytes,
    mime_type: str,
    candidates: Sequence[AISpeechToTextCandidate],
    *,
    language: str | None = None,
    max_bytes: int = DEFAULT_STT_MAX_BYTES,
    fallback_reasons: frozenset[AiFallbackReason] = (
        FROZENSET_DEFAULT_STT_FALLBACK_REASONS
    ),
) -> AISpeechToTextResult:
    """Async twin of speech_to_text_with_fallback; runs on a worker thread."""
    # Normal return with the worker thread's result.
    return await asyncio.to_thread(
        speech_to_text_with_fallback,
        audio_bytes,
        mime_type,
        candidates,
        language=language,
        max_bytes=max_bytes,
        fallback_reasons=fallback_reasons,
    )


def _validate_input(
    audio_bytes: bytes,
    mime_type: str,
    candidates: Sequence[AISpeechToTextCandidate],
    max_bytes: int,
) -> str:
    """Refuses bad input up front; returns the bare MIME type."""
    if not candidates:
        raise AiSpeechToTextInputError("No speech-to-text engines were given.")
    # Loop to refuse an unknown engine before any call is made.
    for candidate in candidates:
        if candidate.engine.strip().lower() not in TUPLE_SPEECH_TO_TEXT_ENGINES:
            raise AiSpeechToTextInputError(
                f"Engine {candidate.engine!r} does not support speech-to-text. "
                f"Supported: {', '.join(TUPLE_SPEECH_TO_TEXT_ENGINES)}."
            )
    if not audio_bytes:
        raise AiSpeechToTextInputError("The audio is empty.")
    if len(audio_bytes) > max_bytes:
        raise AiSpeechToTextInputError(
            f"The audio is {len(audio_bytes):,} bytes; the limit is "
            f"{max_bytes:,} bytes. Record a shorter clip."
        )
    # Normal return with the bare MIME type.
    return normalize_audio_mime_type(mime_type)


def _model_for(str_engine: str, candidate: AISpeechToTextCandidate) -> str:
    """The model this attempt uses."""
    if candidate.model and candidate.model.strip():
        # Early return with the caller's model.
        return candidate.model.strip()
    if str_engine == STT_ENGINE_OPENAI:
        # Early return with the OpenAI default.
        return DEFAULT_OPENAI_STT_MODEL
    if candidate.api_key is None and _google_auth_method() != "api_key":
        # Early return: a service account with no key uses Cloud STT.
        return GOOGLE_CLOUD_STT_MODEL
    # Normal return with the Gemini default.
    return DEFAULT_GEMINI_STT_MODEL


def _google_auth_method() -> str:
    """GOOGLE_AUTH_METHOD, lowercased, defaulting to api_key."""
    object_value: object = EnvSettings().get_setting("GOOGLE_AUTH_METHOD", "api_key")
    # Normal return with the normalized auth method.
    return str(object_value or "api_key").strip().lower()


def _resolve_key(candidate: AISpeechToTextCandidate, str_setting: str) -> str:
    """The call's key, else the environment's; raises when neither is set."""
    if candidate.api_key is not None:
        if not candidate.api_key.strip():
            raise AiProviderConfigurationError(
                f"The api_key passed for {candidate.engine!r} is blank."
            )
        # Early return with the per-call key.
        return candidate.api_key.strip()
    str_key: str = str(EnvSettings().get_setting(str_setting, "") or "").strip()
    if not str_key:
        raise AiProviderConfigurationError(
            f"No key for {candidate.engine!r}: pass api_key or set {str_setting}."
        )
    # Normal return with the environment key.
    return str_key


def _transcribe_once(
    str_engine: str,
    str_model: str,
    candidate: AISpeechToTextCandidate,
    audio_bytes: bytes,
    str_mime: str,
    language: str | None,
) -> AISpeechToTextResult:
    """One attempt on one engine; SDK failures come back typed."""
    # A retired model fails here, and the chain moves to the next engine.
    enforce_model_lifecycle(_provider_for(str_engine), str_model)
    callable_attempt: Callable[[], AISpeechToTextResult]
    if str_engine == STT_ENGINE_OPENAI:
        callable_attempt = lambda: _openai_transcribe(  # noqa: E731
            str_model, candidate, audio_bytes, str_mime, language
        )
    elif str_model == GOOGLE_CLOUD_STT_MODEL:
        callable_attempt = lambda: _google_cloud_transcribe(  # noqa: E731
            audio_bytes, language
        )
    else:
        callable_attempt = lambda: _gemini_transcribe(  # noqa: E731
            str_model, candidate, audio_bytes, str_mime, language
        )
    # Normal return with the engine's transcript.
    return _with_typed_errors(str_engine, callable_attempt)


def _with_typed_errors(
    str_engine: str, callable_run: Callable[[], TypedCallReturnType]
) -> TypedCallReturnType:
    """Runs a call so an SDK failure raises AiProviderRequestError."""
    from ai_api_unified.ai_provider_error_mapping import map_provider_exception

    try:
        # Normal return with the call's result.
        return callable_run()
    except (AiProviderRequestError, AiProviderConfigurationError):
        raise
    except Exception as exception:
        typed: AiProviderRequestError | None = map_provider_exception(
            exception, provider_engine=str_engine
        )
        if typed is None:
            raise
        raise typed from exception


def _record_call(
    str_engine: str,
    str_model: str,
    audio_bytes: bytes,
    callable_send: Callable[[], _Transcription],
) -> AISpeechToTextResult:
    """
    Sends one transcription request and records it on the request's cost
    record and the observability events. Neither holds the transcript.
    """
    transcription: _Transcription = execute_observed_call(
        observability_middleware=get_observability_middleware(),
        callable_build_call_context=lambda: _build_call_context(
            str_engine, str_model, audio_bytes
        ),
        # Typed here so the failed call's record has its fallback reason.
        callable_execute=lambda: _with_typed_errors(str_engine, callable_send),
        callable_build_result_summary=_build_result_summary,
    )
    # Normal return with the engine's transcript.
    return transcription.result


def _build_call_context(
    str_engine: str, str_model: str, audio_bytes: bytes
) -> AiApiCallContextModel:
    """The call's identity. Of the audio, only its size is recorded."""
    context = get_observability_context()
    str_caller, str_caller_source = resolve_originating_caller()
    dict_metadata: dict[str, ObservabilityMetadataValue] = {
        "input_audio_byte_count": len(audio_bytes)
    }
    if context.session_id is not None:
        dict_metadata["session_id"] = context.session_id
    if context.workflow_id is not None:
        dict_metadata["workflow_id"] = context.workflow_id
    # Normal return with the call's context.
    return AiApiCallContextModel(
        call_id=str(uuid.uuid4()),
        event_time_utc=datetime.now(timezone.utc),
        capability=CAPABILITY_SPEECH_TO_TEXT,
        operation=OPERATION_SPEECH_TO_TEXT,
        provider_vendor=_provider_for(str_engine),
        provider_engine=str_engine,
        model_name=str_model,
        model_version=str_model,
        direction=OBSERVABILITY_DIRECTION_INPUT,
        originating_caller_id=str_caller,
        originating_caller_id_source=str_caller_source,
        dict_metadata=dict_metadata,
        dict_tags=context.tags,
    )


def _build_result_summary(
    transcription: _Transcription, provider_elapsed_ms: float
) -> AiApiCallResultSummaryModel:
    """The call's usage. Of the transcript, only its length is recorded."""
    result: AISpeechToTextResult = transcription.result
    int_input: int | None = result.input_tokens
    int_output: int | None = result.output_tokens
    usd_cost: Decimal | None = None
    pricing: AIModelPricing | None = get_model_pricing(
        _provider_for(result.engine), result.model
    )
    if pricing is not None and result.audio_seconds is not None:
        usd_cost = pricing.compute_audio_cost(result.audio_seconds)
    # Normal return with whatever usage the provider reported.
    return AiApiCallResultSummaryModel(
        provider_elapsed_ms=provider_elapsed_ms,
        input_token_count=int_input,
        input_token_count_source=_count_source(int_input),
        output_token_count=int_output,
        output_token_count_source=_count_source(int_output),
        provider_prompt_tokens=int_input,
        provider_completion_tokens=int_output,
        provider_cached_input_tokens=transcription.cached_input_tokens,
        provider_total_tokens=(
            int_input + int_output
            if int_input is not None and int_output is not None
            else None
        ),
        dict_metadata={"output_char_count": len(result.text)},
        provider_reasoning_tokens=transcription.reasoning_tokens,
        provider_audio_input_tokens=result.audio_input_tokens,
        provider_cached_audio_input_tokens=transcription.cached_audio_input_tokens,
        provider_reported_usd_cost=usd_cost,
        provider_reported_cost_source=(
            pricing.source if pricing is not None and usd_cost is not None else None
        ),
        **transcription.reported,
    )


def _count_source(int_tokens: int | None) -> str:
    """Where a token count came from."""
    # Normal return: this module reports only what the provider counted.
    return (
        TOKEN_COUNT_SOURCE_NONE if int_tokens is None else TOKEN_COUNT_SOURCE_PROVIDER
    )


def _provider_for(str_engine: str) -> str:
    """The provider an engine's models are cataloged under."""
    # Normal return with the registry's provider name.
    return PROVIDER_OPENAI if str_engine == STT_ENGINE_OPENAI else PROVIDER_GOOGLE


def _openai_transcribe(
    str_model: str,
    candidate: AISpeechToTextCandidate,
    audio_bytes: bytes,
    str_mime: str,
    language: str | None,
) -> AISpeechToTextResult:
    """One OpenAI transcription call."""
    str_key: str = _resolve_key(candidate, "OPENAI_API_KEY")
    try:
        from openai import OpenAI
    except ImportError as exception:
        raise AiProviderDependencyUnavailableError(
            "The openai package is not installed; install the openai extra."
        ) from exception
    client: Any = OpenAI(
        api_key=str_key,
        base_url=OPENAI_STT_BASE_URL,
        timeout=STT_TIMEOUT_SECONDS,
    )
    dict_kwargs: dict[str, Any] = {
        "model": str_model,
        "file": (
            f"audio.{DICT_STT_MIME_EXTENSIONS[str_mime]}",
            audio_bytes,
            str_mime,
        ),
        "response_format": "json",
    }
    if language:
        # OpenAI takes ISO 639-1 only.
        dict_kwargs["language"] = language.split("-", 1)[0].strip().lower()

    def _send() -> _Transcription:
        response: Any = client.audio.transcriptions.create(**dict_kwargs)
        usage: Any = getattr(response, "usage", None)
        str_usage_type: str | None = getattr(usage, "type", None)
        float_seconds: float | None = None
        int_input: int | None = None
        int_output: int | None = None
        if str_usage_type == "duration":
            float_seconds = _as_float(getattr(usage, "seconds", None))
        elif str_usage_type == "tokens":
            int_input = _as_int(getattr(usage, "input_tokens", None))
            int_output = _as_int(getattr(usage, "output_tokens", None))
        # Normal return with the OpenAI transcript. OpenAI names neither the
        # model nor an answer id on a transcription.
        return _Transcription(
            AISpeechToTextResult(
                text=str(getattr(response, "text", response) or "").strip(),
                engine=STT_ENGINE_OPENAI,
                model=str_model,
                audio_seconds=float_seconds,
                input_tokens=int_input,
                output_tokens=int_output,
            )
        )

    # Normal return with the recorded call's transcript.
    return _record_call(STT_ENGINE_OPENAI, str_model, audio_bytes, _send)


def _gemini_transcribe(
    str_model: str,
    candidate: AISpeechToTextCandidate,
    audio_bytes: bytes,
    str_mime: str,
    language: str | None,
) -> AISpeechToTextResult:
    """One Gemini generateContent call with the audio inline."""
    str_key: str = _resolve_key(candidate, "GOOGLE_GEMINI_API_KEY")
    try:
        from google import genai
        from google.genai import types as genai_types
    except ImportError as exception:
        raise AiProviderDependencyUnavailableError(
            "The google-genai package is not installed; install the gemini extra."
        ) from exception
    from ai_api_unified.ai_google_base import (
        GEMINI_DEVELOPER_API_VERSION,
        GEMINI_DEVELOPER_BASE_URL,
        gemini_audio_input_tokens,
    )

    # The host is explicit so the key never goes to a host from the
    # environment that nothing validated.
    client: Any = genai.Client(
        api_key=str_key,
        http_options=genai_types.HttpOptions(
            base_url=GEMINI_DEVELOPER_BASE_URL,
            api_version=GEMINI_DEVELOPER_API_VERSION,
            timeout=int(STT_TIMEOUT_SECONDS * 1000),
        ),
    )
    str_instruction: str = GEMINI_STT_INSTRUCTION
    if language:
        str_instruction += f" The speech is in language {language.strip()}."

    def _send() -> _Transcription:
        response: Any = client.models.generate_content(
            model=str_model,
            contents=[
                genai_types.Part.from_bytes(data=audio_bytes, mime_type=str_mime),
                str_instruction,
            ],
            config=genai_types.GenerateContentConfig(temperature=0.0),
        )
        usage: Any = getattr(response, "usage_metadata", None)
        # Gemini reports thinking apart from the answer and bills both as
        # output.
        int_output: int | None = _as_int(getattr(usage, "candidates_token_count", None))
        int_thinking: int | None = _as_int(getattr(usage, "thoughts_token_count", None))
        if int_thinking is not None:
            int_output = (int_output or 0) + int_thinking
        # Normal return with the Gemini transcript.
        return _Transcription(
            AISpeechToTextResult(
                text=str(getattr(response, "text", None) or "").strip(),
                engine=STT_ENGINE_GOOGLE,
                model=str_model,
                audio_input_tokens=gemini_audio_input_tokens(response),
                input_tokens=_as_int(getattr(usage, "prompt_token_count", None)),
                output_tokens=int_output,
            ),
            reasoning_tokens=int_thinking,
            cached_input_tokens=_as_int(
                getattr(usage, "cached_content_token_count", None)
            ),
            cached_audio_input_tokens=gemini_audio_input_tokens(response, cached=True),
            reported=provider_reported_kwargs(
                response, str_model_field="model_version", str_id_field="response_id"
            ),
        )

    # Normal return with the recorded call's transcript.
    return _record_call(STT_ENGINE_GOOGLE, str_model, audio_bytes, _send)


def _google_cloud_transcribe(
    audio_bytes: bytes, language: str | None
) -> AISpeechToTextResult:
    """Cloud Speech-to-Text with the environment's service account."""
    from ai_api_unified.voice.ai_voice_factory import AIVoiceFactory

    voice: Any = AIVoiceFactory.create(STT_ENGINE_GOOGLE)
    str_text: str = voice.speech_to_text(audio_bytes, language)
    # Normal return with the Cloud STT transcript.
    return AISpeechToTextResult(
        text=str(str_text or "").strip(),
        engine=STT_ENGINE_GOOGLE,
        model=GOOGLE_CLOUD_STT_MODEL,
    )


def _moves_on(
    exception: BaseException, fallback_reasons: frozenset[AiFallbackReason]
) -> bool:
    """True when the next engine should be tried after this failure."""
    if isinstance(exception, AiSpeechToTextInputError):
        # Early return: bad input fails on every engine.
        return False
    if isinstance(
        exception,
        (AiProviderConfigurationError, AiProviderDependencyUnavailableError),
    ):
        # Early return: this engine has no key, no SDK, or a retired model;
        # another may work.
        return True
    if isinstance(exception, AiProviderRequestError):
        # Early return with the reason check.
        return exception.fallback_reason in fallback_reasons
    # Normal return: an untyped failure stops the chain.
    return False


def _attempt_from(
    str_engine: str, str_model: str, exception: BaseException
) -> AISpeechToTextAttempt:
    """The attempt record for one failure."""
    reason: AiFallbackReason | None = getattr(exception, "fallback_reason", None)
    # Normal return with the attempt record.
    return AISpeechToTextAttempt(
        engine=str_engine,
        model=str_model,
        error_type=type(exception).__name__,
        # This library's own messages are safe to show; a provider's may echo
        # request content, so it is described by class, status, and code.
        message=(
            str(exception)
            if isinstance(
                exception,
                (AiProviderConfigurationError, AiProviderDependencyUnavailableError),
            )
            else describe_exception(exception)
        ),
        status_code=getattr(exception, "status_code", None),
        fallback_reason=reason.value if reason is not None else None,
    )


def _as_int(value: Any) -> int | None:
    """An int, or None for anything that is not a number."""
    # Normal return with the coerced value.
    return int(value) if isinstance(value, (int, float)) else None


def _as_float(value: Any) -> float | None:
    """A float, or None for anything that is not a number."""
    # Normal return with the coerced value.
    return float(value) if isinstance(value, (int, float)) else None
