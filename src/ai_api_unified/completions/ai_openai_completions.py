# ai_openai_completions.py

import base64
import hashlib
import json
import logging
import re
import time
import urllib.parse
from collections.abc import Iterator
from datetime import date
from typing import Any, ClassVar, Type

from openai import APIConnectionError, APIError, APIStatusError, APITimeoutError
from pydantic import ValidationError, model_validator

from ai_api_unified.ai_completions_exceptions import (
    StructuredResponseTokenLimitError,
)
from ai_api_unified.ai_openai_base import AIOpenAIBase

from ..ai_base import (
    TEMPERATURE_REASON_MODEL_REJECTS,
    AI_TOOL_CHOICE_ANY,
    AIBaseCompletions,
    AiApiObservedCompletionsResultModel,
    AIFinishReason,
    AIStructuredOutputResult,
    AIStructuredPrompt,
    AICompletionsCapabilitiesBase,
    AICompletionsPromptParamsBase,
    AIConversationStreamEvent,
    AIPromptCacheHint,
    AIPromptCacheRetention,
    AITokenUsage,
    AITool,
    AIToolCall,
    AITurnResult,
    RETRY_POLICY_NONE,
    StreamInterrupter,
    SupportedDataType,
    register_stream_closer,
    stream_interrupter,
)
from ..thinking import (
    DICT_OPENAI_EFFORT,
    AIThinkingLevel,
    openai_thinking_capabilities,
)
from ..ai_provider_exceptions import (
    FROZENSET_TRANSIENT_FALLBACK_REASONS,
    AiFallbackReason,
    AiProviderRequestError,
    classify_fallback_reason_by_status,
    classify_transport_fallback_reason,
)
from ..middleware.observability_runtime import (
    AiApiCallResultSummaryModel,
    AiApiProviderRequestUsage,
    ObservabilityMetadataValue,
)
from ..middleware.stream_usage_estimate import request_char_count
from ..pricing.pricing_registry import (
    PROVIDER_OPENAI,
    enforce_model_lifecycle,
    get_model_pricing,
)
from ..util.log_safety import describe_exception
from ..util.sdk_http import TUPLE_HTTP_TIMEOUT_ERRORS, TUPLE_HTTP_TRANSPORT_ERRORS
from .ai_conversation_stream import OpenTurnStream, stream_conversation_turn
from .ai_openai_streams import ChatTurnRebuilder


_LOGGER: logging.Logger = logging.getLogger(__name__)

# Error codes OpenAI sends when the account cannot pay for the request: an
# exhausted quota, exhausted prepaid credits (a 429 whose `type` is also
# insufficient_quota), and a reached billing hard limit (a 400).
FROZENSET_OPENAI_QUOTA_CODES: frozenset[str] = frozenset(
    {"insufficient_quota", "credit_balance_exhausted", "billing_hard_limit_reached"}
)

# Codes and types of an error event that mean OpenAI could not serve the
# request right now. A stream's error event carries no HTTP status.
FROZENSET_OPENAI_SERVER_ERROR_CODES: frozenset[str] = frozenset(
    {"server_error", "server_is_overloaded", "service_unavailable", "internal_error"}
)


class AICompletionsCapabilitiesOpenAI(AICompletionsCapabilitiesBase):
    """OpenAI-specific completions capabilities.

    Based on https://platform.openai.com/docs/models and public announcements.
    """

    _DEFAULT_CAPABILITIES: ClassVar[dict[str, Any]] = {
        "context_window_length": 128_000,
        "knowledge_cutoff_date": None,
        "reasoning": False,
        "supported_data_types": [
            SupportedDataType.TEXT,
            SupportedDataType.IMAGE,
            SupportedDataType.AUDIO,
        ],
        "supports_data_residency_constraint": True,
        # All supported chat models stream via chat.completions stream=True.
        "supports_streaming": True,
        # All cataloged chat models accept tools/tool_choice and the
        # json_schema response_format, and the SDK ships AsyncOpenAI.
        "supports_tool_use": True,
        "supports_structured_output": True,
        "supports_async": True,
        # OpenAI caches prompt prefixes of 1,024+ tokens automatically; the
        # hint adds prompt_cache_key routing and extended retention.
        "implicit_prompt_caching": True,
        "supports_prompt_cache_hint": True,
    }

    # Context window sizes (max tokens each model can handle)
    DICT_OPENAI_CONTEXT_WINDOWS: ClassVar[dict[str, int]] = {
        # --- GPT-6 family (API, Sep-Dec 2026; 922K max input of the 1.05M) ---
        "gpt-6.3-astra": 1_050_000,
        "gpt-6.2-astra": 1_050_000,
        "gpt-6.2-sol": 1_050_000,
        "gpt-6.1-sol": 1_050_000,
        "gpt-6.1-terra": 1_050_000,
        "gpt-6-astra": 1_050_000,
        "gpt-6-sol": 1_050_000,
        "gpt-6-luna": 1_050_000,
        # --- GPT-5.6 family (API) ---
        "gpt-5.6-sol": 1_050_000,
        "gpt-5.6-terra": 1_050_000,
        "gpt-5.6-luna": 1_050_000,
        # --- GPT-5.x earlier family (API) ---
        "gpt-5.5": 400_000,
        "gpt-5.4": 400_000,
        "gpt-5.4-mini": 400_000,
        "gpt-5.4-nano": 400_000,
        "gpt-5.2": 400_000,
        # --- GPT-5 Family (API) ---
        "gpt-5": 400_000,
        "gpt-5-mini": 400_000,
        "gpt-5-nano": 400_000,
        # --- GPT-4.1 Family (API) ---
        "gpt-4.1": 1_000_000,
        "gpt-4.1-mini": 1_000_000,
        # --- GPT-4o Omni Series (launch blog) ---
        "gpt-4o": 128_000,
        "gpt-4o-mini": 128_000,
    }

    _OPENAI_FAMILY_PROPERTIES: ClassVar[dict[str, dict[str, Any]]] = {
        # Reasoning models; cutoffs from each model's page. The first prefix
        # that matches wins, so these come before the family.
        "gpt-6.3": {
            "reasoning": True,
            "knowledge_cutoff_date": date(2026, 5, 18),
        },
        "gpt-6.2-astra": {
            "reasoning": True,
            "knowledge_cutoff_date": date(2026, 5, 18),
        },
        "gpt-6.2": {
            "reasoning": True,
            "knowledge_cutoff_date": date(2026, 6, 1),
        },
        # Reasoning models; the gpt-6-astra model page states an
        # April 30, 2026 cutoff for the family.
        "gpt-6": {
            "reasoning": True,
            "knowledge_cutoff_date": date(2026, 4, 30),
        },
        # Reasoning models; the gpt-5.6-terra model page states a
        # February 16, 2026 cutoff.
        "gpt-5.6": {
            "reasoning": True,
            "knowledge_cutoff_date": date(2026, 2, 16),
        },
        # Reasoning models with documented 400k total context; cutoff explicitly published.
        "gpt-5": {
            "reasoning": True,
            "knowledge_cutoff_date": date(2024, 9, 30),
        },
        # Non-reasoning models; cutoff stated as June 2024.
        "gpt-4.1": {
            "reasoning": False,
            "knowledge_cutoff_date": date(2024, 6, 1),
        },
        # Reasoning o-series; OpenAI docs discuss o4 as reasoning models. Cutoff date not explicitly
        # published in every source; we align with 2024-06 for consistency with adjacent releases.
        "o4": {
            "reasoning": True,
            "knowledge_cutoff_date": date(2024, 6, 1),
        },
        # Non-reasoning GPT-4o family; launch material cites October 2023 knowledge.
        "gpt-4o": {
            "reasoning": False,
            "knowledge_cutoff_date": date(2023, 10, 1),
        },
    }

    # Pricing now lives in the pricing registry (single source of truth), keyed
    # by (provider, model) with split input/output/cached rates and provenance.

    @classmethod
    def for_model(cls, model_name: str) -> "AICompletionsCapabilitiesOpenAI":
        """Create capabilities instance for the requested OpenAI model.

        Looks up the context window from DICT_OPENAI_CONTEXT_WINDOWS and applies
        family-level defaults (reasoning + knowledge cutoff) without duplicating logic.
        """
        normalized_name: str = model_name.strip().lower()
        capabilities: dict[str, Any] = dict(cls._DEFAULT_CAPABILITIES)

        # 1) Context window: direct lookup with safe fallback to default
        ctx_len: int | None = cls.DICT_OPENAI_CONTEXT_WINDOWS.get(normalized_name)
        if ctx_len is not None:
            capabilities["context_window_length"] = ctx_len

        # 2) Pricing from the central registry (single source of truth)
        capabilities["pricing"] = get_model_pricing(PROVIDER_OPENAI, normalized_name)
        capabilities["thinking"] = openai_thinking_capabilities(normalized_name)

        # 3) Family properties: map by prefix to avoid duplicating per-model conditionals
        # The first prefix that matches wins.
        for str_prefix, dict_family in cls._OPENAI_FAMILY_PROPERTIES.items():
            if normalized_name.startswith(str_prefix):
                capabilities.update(dict_family)
                break
        # else: keep _DEFAULT_CAPABILITIES

        return cls(**capabilities)


class AICompletionsPromptParamsOpenAI(AICompletionsPromptParamsBase):
    """OpenAI-specific prompt parameters."""

    # this is an OpenAI-specific hint for image inputs, allowing for control of
    # the level of detail in the model's analysis of the image
    DETAIL_VALUE_AUTO: ClassVar[str] = "auto"
    DETAIL_VALUE_LOW: ClassVar[str] = "low"
    DETAIL_VALUE_HIGH: ClassVar[str] = "high"
    DETAIL_ALLOWED_VALUES: ClassVar[set[str]] = {
        DETAIL_VALUE_AUTO,
        DETAIL_VALUE_LOW,
        DETAIL_VALUE_HIGH,
    }

    detail_hints: list[str] | None = None

    @model_validator(mode="after")
    def _validate_detail_hints(self) -> "AICompletionsPromptParamsOpenAI":
        list_types: list[SupportedDataType] = list(self.included_types or [])

        if not list_types:
            if self.detail_hints not in (None, []):
                raise ValueError(
                    "detail_hints cannot be provided without included media items."
                )
            return self.model_copy(update={"detail_hints": None})

        detail_hints: list[str] = list(self.detail_hints or [])

        # If no hints provided, default all to 'auto'
        if not detail_hints:
            return self.model_copy(
                update={
                    "detail_hints": [
                        self.DETAIL_VALUE_AUTO for _ in range(len(list_types))
                    ]
                }
            )

        if len(detail_hints) != len(list_types):
            raise ValueError(
                "detail_hints must have the same length as included media attachments."
            )

        normalized_hints: list[str] = []
        for index, hint in enumerate(detail_hints):
            normalized_hint = hint.lower()
            if normalized_hint not in self.DETAIL_ALLOWED_VALUES:
                raise ValueError(
                    f"detail_hints[{index}] must be one of {sorted(self.DETAIL_ALLOWED_VALUES)}."
                )
            normalized_hints.append(normalized_hint)

        return self.model_copy(update={"detail_hints": normalized_hints})

    def get_detail_hint(self, index: int) -> str:
        """
        Return the OpenAI-specific detail hint for the given media index, falling
        back to 'auto' when unspecified.
        """

        if not self.detail_hints or index >= len(self.detail_hints):
            return self.DETAIL_VALUE_AUTO
        return self.detail_hints[index]


_RE_OPENAI_REASONING_MODEL: re.Pattern[str] = re.compile(r"(^|[/:_-])(o\d|gpt-5|gpt-6)")


def apply_openai_temperature(client: Any, dict_request_kwargs: dict[str, Any]) -> None:
    """
    Applies a call's temperature to a merged OpenAI request (Chat
    Completions or Responses), or records why it was dropped.

    OpenAI reasoning models take only their default temperature. A request
    counts as one when it carries a reasoning control (the library's or the
    caller's own `reasoning_effort` / `reasoning`) or names a reasoning
    model family (o-series, gpt-5, gpt-6). An Azure deployment is judged by
    the model it is mapped to (providers.azure_openai.deployments), since
    its name (`prod-gpt`) need not name the model. A caller's own
    `temperature` wins.
    """
    list_names: list[str] = [str(getattr(client, "model_name", "") or "").lower()]
    target: Any = getattr(client, "_pricing_target", None)
    if isinstance(target, tuple) and len(target) == 2:
        list_names.append(str(target[1] or "").lower())
    bool_reasoning: bool = (
        "reasoning_effort" in dict_request_kwargs
        or "reasoning" in dict_request_kwargs
        or any(_RE_OPENAI_REASONING_MODEL.search(name) for name in list_names)
    )
    dict_request_kwargs.update(
        client._temperature_request_kwargs(
            str_reject_reason=(
                TEMPERATURE_REASON_MODEL_REJECTS if bool_reasoning else None
            ),
            bool_caller_set="temperature" in dict_request_kwargs,
            caller_value=dict_request_kwargs.get("temperature"),
        )
    )


class AiOpenAICompletions(AIOpenAIBase, AIBaseCompletions):
    # One generation behind the newest cataloged family (GPT-6).
    DEFAULT_COMPLETIONS_MODEL: ClassVar[str] = "gpt-5.6-luna"
    # Pricing and lifecycle registry label for this engine's models.
    PROVIDER_REGISTRY_LABEL: ClassVar[str] = PROVIDER_OPENAI
    # Vendor name used in error messages.
    PROVIDER_DISPLAY_NAME: ClassVar[str] = "OpenAI"
    # Chat Completions field carrying the response token budget. OpenAI
    # reasoning models require max_completion_tokens; many OpenAI-compatible
    # servers accept only the older max_tokens.
    MAX_TOKENS_REQUEST_FIELD: ClassVar[str] = "max_completion_tokens"
    # The request field that carries the thinking level; the Responses
    # engine nests it instead.
    THINKING_REQUEST_FIELD: ClassVar[str] = "reasoning_effort"
    TUPLE_NATIVE_THINKING_OPTION_PATHS: ClassVar[tuple[tuple[str, ...], ...]] = (
        ("reasoning_effort",),
    )

    def _thinking_request_kwargs(
        self, other_params: AICompletionsPromptParamsBase | None = None
    ) -> dict[str, Any]:
        """
        The `reasoning_effort` field that applies this call's thinking level,
        or nothing on a model without a reasoning control. Merged before
        provider_options, so a caller's own value wins.
        """
        level: AIThinkingLevel | None = self._thinking_for_call(other_params).applied
        if level is None:
            # Early return: no reasoning control on this model.
            return {}
        # Normal return with the provider's effort value.
        return {self.THINKING_REQUEST_FIELD: DICT_OPENAI_EFFORT[level]}

    def __init__(self, model: str = "", **kwargs: Any):
        """
        Initializes the AiOpenAICompletions class, setting the model and related configuration.

        Args:
            model (str): The embedding model to use.
        """
        AIOpenAIBase.__init__(self, **kwargs)
        explicit_model: str = model.strip() if model else ""
        self.completions_model = explicit_model or self.env.get_setting(
            "COMPLETIONS_MODEL_NAME", self.DEFAULT_COMPLETIONS_MODEL
        )
        AIBaseCompletions.__init__(self, model=self.completions_model, **kwargs)
        self.model = self.completions_model
        enforce_model_lifecycle(self.PROVIDER_REGISTRY_LABEL, self.completions_model)
        self._capabilities: AICompletionsCapabilitiesBase = self._build_capabilities()

    def _build_capabilities(self) -> AICompletionsCapabilitiesBase:
        """Resolves capabilities for the configured model."""
        capabilities: AICompletionsCapabilitiesOpenAI = (
            AICompletionsCapabilitiesOpenAI.for_model(self.completions_model)
        )
        if not self._targets_openai_api():
            # Early return: a base_url gateway may reject the cache fields,
            # so the hint is reported, and treated, as unsupported there.
            return capabilities.model_copy(update={"supports_prompt_cache_hint": False})
        # Normal return with the OpenAI per-model capabilities.
        return capabilities

    @property
    def capabilities(self) -> AICompletionsCapabilitiesBase:
        """Return the resolved capabilities for the current model."""

        return self._capabilities

    @property
    def list_model_names(self) -> list[str]:
        # Verified against the live models.list catalog on 2026-12-14.
        return [
            # --- GPT-6 family (Sep-Dec 2026) ---
            "gpt-6.3-astra",  # flagship, most capable
            "gpt-6.2-astra",  # previous flagship
            "gpt-6.2-sol",  # coding and agent workhorse
            "gpt-6.1-sol",  # previous coding and agent workhorse
            "gpt-6.1-terra",  # mid tier
            "gpt-6-astra",  # first GPT-6 flagship
            "gpt-6-sol",  # first GPT-6 workhorse
            "gpt-6-luna",  # high-volume, lowest cost
            # --- GPT-5.6 family ---
            "gpt-5.6-sol",  # previous-generation flagship
            "gpt-5.6-terra",  # previous-generation mid tier
            "gpt-5.6-luna",  # previous-generation small tier (default)
            # --- GPT-5.x earlier family ---
            "gpt-5.5",  # Apr 2026 flagship
            "gpt-5.4",  # earlier workhorse
            "gpt-5.4-mini",  # smaller, cheaper 5.4 variant
            "gpt-5.4-nano",  # lowest-cost 5.4 variant
            "gpt-5.2",  # older 5.x generation, still served
            # --- GPT-4.1 Family (still supported, introduced Apr 2025) ---
            "gpt-4.1",  # high context (1M tokens), not deprecated yet
            "gpt-4.1-mini",  # lower-cost variant
            # --- GPT-4o Omni Series (superseded by GPT-5 but still available) ---
            "gpt-4o",  # multimodal model (text, vision, audio)
            "gpt-4o-mini",  # cheaper multimodal variant
            # Note: OpenAI has not yet announced deprecation, but GPT-5 is the successor.
        ]

    @property
    def max_context_tokens(self) -> int:
        """
        Look up the OpenAI context window for the current model_name.
        Falls back to 0 if unknown (i.e. no guard will occur).
        """
        return AICompletionsCapabilitiesOpenAI.DICT_OPENAI_CONTEXT_WINDOWS.get(
            self.completions_model, 0
        )

    # ── Conversation, structured output, async, retries (2.15.0) ────────────

    # Engine token carried on typed request errors.
    PROVIDER_ENGINE_TOKEN: ClassVar[str] = "openai"

    DICT_FINISH_REASON_MAP: ClassVar[dict[str, AIFinishReason]] = {
        "stop": AIFinishReason.COMPLETE,
        "length": AIFinishReason.LENGTH,
        "tool_calls": AIFinishReason.TOOL_USE,
        "function_call": AIFinishReason.TOOL_USE,
        "content_filter": AIFinishReason.REFUSAL,
    }

    def _client_for_call(
        self,
        *,
        request_timeout_seconds: float | None = None,
        retry_policy_override: str | None = None,
    ) -> Any:
        """
        Returns the sync client, applying per-call timeout and retry options.
        """
        dict_options: dict[str, Any] = {}
        if request_timeout_seconds is not None:
            dict_options["timeout"] = request_timeout_seconds
        if retry_policy_override is not None:
            if retry_policy_override.strip().lower() == RETRY_POLICY_NONE:
                dict_options["max_retries"] = 0
        if not dict_options:
            # Early return with the shared client when no per-call options apply.
            return self.client
        # Normal return with a per-call options view of the shared client.
        return self.client.with_options(**dict_options)

    def _async_client_for_call(
        self,
        *,
        request_timeout_seconds: float | None = None,
        retry_policy_override: str | None = None,
    ) -> Any:
        """
        Async twin of _client_for_call.
        """
        dict_options: dict[str, Any] = {}
        if request_timeout_seconds is not None:
            dict_options["timeout"] = request_timeout_seconds
        if retry_policy_override is not None:
            if retry_policy_override.strip().lower() == RETRY_POLICY_NONE:
                dict_options["max_retries"] = 0
        if not dict_options:
            # Early return with the shared async client when no per-call options apply.
            return self.async_client
        # Normal return with a per-call options view of the shared async client.
        return self.async_client.with_options(**dict_options)

    def _raise_request_error(self, exception: Exception) -> None:
        """
        Re-raises one OpenAI SDK transport error as the typed request error.

        Carries the HTTP status code (when available) so caller-owned backoff
        can classify 429/5xx uniformly across engines. Non-transport
        exceptions propagate unchanged.
        """
        if isinstance(exception, APIStatusError):
            raise AiProviderRequestError(
                f"{self.PROVIDER_DISPLAY_NAME} request failed with status "
                f"{exception.status_code}: {exception.message}",
                status_code=exception.status_code,
                provider_engine=self.PROVIDER_ENGINE_TOKEN,
                fallback_reason=self._classify_fallback_reason(exception),
            ) from exception
        if isinstance(exception, (APITimeoutError, APIConnectionError)):
            raise AiProviderRequestError(
                f"{self.PROVIDER_DISPLAY_NAME} request failed before a status "
                f"was available: {exception}",
                status_code=None,
                provider_engine=self.PROVIDER_ENGINE_TOKEN,
                fallback_reason=classify_transport_fallback_reason(
                    isinstance(exception, APITimeoutError)
                ),
            ) from exception
        # Normal return so non-transport exceptions propagate unchanged.
        return None

    @staticmethod
    def _classify_fallback_reason(
        exception: APIStatusError,
    ) -> AiFallbackReason | None:
        """
        Maps one OpenAI status error to a fallback reason.

        Reads the error code, because OpenAI returns 429 both for a rate
        limit and for an exhausted quota (`insufficient_quota`, or
        `credit_balance_exhausted` when prepaid credits run out), and a 400
        when the account's billing hard limit is reached.

        Args:
            exception: OpenAI SDK status error.

        Returns:
            The fallback reason, or None when another model would not help.
        """
        reason: AiFallbackReason | None = AiOpenAICompletions._fallback_reason_by_code(
            str(getattr(exception, "code", None) or "")
        )
        # Normal return with the code's reason, else the status's.
        return reason or classify_fallback_reason_by_status(exception.status_code)

    @staticmethod
    def _fallback_reason_by_code(str_code: str) -> AiFallbackReason | None:
        """The fallback reason an OpenAI error code names, or None."""
        if str_code in FROZENSET_OPENAI_QUOTA_CODES:
            # Early return: the account cannot pay for the request.
            return AiFallbackReason.QUOTA_EXHAUSTED
        if str_code == "model_not_found":
            # Early return for an unknown model.
            return AiFallbackReason.MODEL_UNAVAILABLE
        if str_code == "rate_limit_exceeded":
            # Early return for a rate limit.
            return AiFallbackReason.RATE_LIMITED
        # Normal return: the code alone does not say.
        return None

    @classmethod
    def _is_worth_retrying(cls, exception: Exception) -> bool:
        """
        Reports whether the same model might clear this error on retry.

        Args:
            exception: Exception raised by an SDK call.

        Returns:
            False for a status error whose fallback reason is not transient
            (quota exhausted, unknown model); True otherwise.
        """
        if not isinstance(exception, APIStatusError):
            # Early return: non-status errors keep the historical retry.
            return True
        reason: AiFallbackReason | None = cls._classify_fallback_reason(exception)
        # Normal return: retry unless the reason says the model cannot recover.
        return reason is None or reason in FROZENSET_TRANSIENT_FALLBACK_REASONS

    @staticmethod
    def _build_chat_provider_tools(list_tools: list[AITool]) -> list[dict[str, Any]]:
        """
        Maps provider-neutral AITool definitions onto Chat Completions tools.
        """
        list_provider_tools: list[dict[str, Any]] = []
        # Loop over tool definitions so each maps to the chat function shape.
        for ai_tool in list_tools:
            dict_function: dict[str, Any] = {
                "name": ai_tool.name,
                "description": ai_tool.description,
                "parameters": ai_tool.input_schema,
            }
            if ai_tool.strict:
                dict_function["strict"] = True
            list_provider_tools.append({"type": "function", "function": dict_function})
        # Normal return with the chat-shaped tool list.
        return list_provider_tools

    def _usage_from_chat_response(self, response: Any) -> AITokenUsage:
        """
        Builds the provider-neutral usage model from one chat completion.
        """
        # Normal return with the provider-neutral token usage model.
        return AITokenUsage(
            input_tokens=self._extract_openai_prompt_tokens(response),
            output_tokens=self._extract_openai_completion_tokens(response),
            cached_input_tokens=self._extract_openai_cached_tokens(response),
            cache_write_30m_tokens=self._extract_openai_cache_write_tokens(response),
            total_tokens=self._extract_openai_total_tokens(response),
        )

    @staticmethod
    def _serialize_chat_assistant_message(message: Any) -> dict[str, Any]:
        """
        Serializes one chat assistant message into a replayable dictionary.

        Uses the SDK model_dump when available; otherwise reconstructs the
        message from typed attributes so raw_content stays replayable as the
        next assistant message.
        """
        model_dump = getattr(message, "model_dump", None)
        if callable(model_dump):
            try:
                dict_message: Any = model_dump(exclude_none=True)
                if isinstance(dict_message, dict):
                    # Early return with the SDK-serialized assistant message,
                    # minus fields the SDK sets to an empty value (for
                    # example annotations=[]). A text-only turn then replays
                    # as plain {"role", "content"}, which other providers
                    # accept; Anthropic rejects unknown keys with a 400.
                    return {
                        str_key: value
                        for str_key, value in dict_message.items()
                        if value not in (None, [], {})
                    }
            except TypeError:
                # Fall through to attribute-based reconstruction (test doubles).
                pass
        dict_rebuilt: dict[str, Any] = {"role": "assistant"}
        str_content: Any = getattr(message, "content", None)
        if str_content is not None:
            dict_rebuilt["content"] = str_content
        list_tool_calls: list[dict[str, Any]] = []
        # Loop over tool calls so replayed messages carry the full call shape.
        for tool_call in getattr(message, "tool_calls", None) or []:
            function = getattr(tool_call, "function", None)
            list_tool_calls.append(
                {
                    "id": str(getattr(tool_call, "id", "") or ""),
                    "type": "function",
                    "function": {
                        "name": str(getattr(function, "name", "") or ""),
                        "arguments": str(getattr(function, "arguments", "") or "{}"),
                    },
                }
            )
        if list_tool_calls:
            dict_rebuilt["tool_calls"] = list_tool_calls
        # Normal return with the reconstructed assistant message.
        return dict_rebuilt

    def _build_turn_result_from_chat(self, response: Any) -> AITurnResult:
        """
        Maps one Chat Completions response onto the provider-neutral turn.
        """
        choice = response.choices[0]
        message = choice.message
        list_tool_calls: list[AIToolCall] = []
        # Loop over tool calls so callers receive parsed inputs per call.
        for tool_call in getattr(message, "tool_calls", None) or []:
            function = getattr(tool_call, "function", None)
            str_arguments: str = str(getattr(function, "arguments", "") or "{}")
            try:
                dict_input: dict[str, Any] = json.loads(str_arguments)
            except json.JSONDecodeError as json_error:
                raise ValueError(
                    f"Tool call arguments were not valid JSON: {json_error}"
                ) from json_error
            list_tool_calls.append(
                AIToolCall(
                    id=str(getattr(tool_call, "id", "") or ""),
                    name=str(getattr(function, "name", "") or ""),
                    input=dict_input,
                )
            )
        str_finish_reason: str | None = getattr(choice, "finish_reason", None)
        finish_reason: AIFinishReason = self._normalize_finish_reason(
            str(str_finish_reason) if str_finish_reason is not None else None,
            self.DICT_FINISH_REASON_MAP,
        )
        # Present tool calls are authoritative: a forced tool_choice reports
        # finish_reason "stop" even though the message carries tool_calls.
        if list_tool_calls:
            finish_reason = AIFinishReason.TOOL_USE
        # The refusal field is authoritative even when finish_reason is stop.
        if getattr(message, "refusal", None):
            finish_reason = AIFinishReason.REFUSAL
        str_text: str | None = getattr(message, "content", None) or None
        # OpenAI itself returns no reasoning text on Chat Completions;
        # OpenAI-compatible servers (vLLM, DeepSeek, Ollama) send it in
        # reasoning_content or reasoning.
        str_thinking: str | None = None
        for str_field in ("reasoning_content", "reasoning"):
            value: Any = getattr(message, str_field, None)
            if isinstance(value, str) and value:
                str_thinking = value
                break
        # Normal return with the provider-neutral turn result.
        return AITurnResult(
            text=str_text,
            thinking_text=str_thinking,
            tool_calls=list_tool_calls,
            finish_reason=finish_reason,
            raw_content=self._serialize_chat_assistant_message(message),
            usage=self._usage_from_chat_response(response),
        )

    def _observed_chat_turn_result(
        self, response: Any
    ) -> AiApiObservedCompletionsResultModel[AITurnResult]:
        """
        Wraps one chat response as an observed conversation-turn result.
        """
        turn_result: AITurnResult = self._build_turn_result_from_chat(response)
        str_finish_reason: Any = getattr(response.choices[0], "finish_reason", None)
        # Normal return with the observed turn result and usage metadata.
        return AiApiObservedCompletionsResultModel(
            return_value=turn_result,
            raw_output_text=turn_result.text or "",
            finish_reason=str(str_finish_reason) if str_finish_reason else None,
            provider_prompt_tokens=turn_result.usage.input_tokens,
            provider_completion_tokens=turn_result.usage.output_tokens,
            provider_reasoning_tokens=turn_result.usage.reasoning_tokens,
            provider_cached_input_tokens=turn_result.usage.cached_input_tokens,
            provider_cache_write_30m_tokens=turn_result.usage.cache_write_30m_tokens,
            provider_cache_write_12h_tokens=turn_result.usage.cache_write_12h_tokens,
            provider_total_tokens=turn_result.usage.total_tokens,
            dict_metadata={"tool_call_count": len(turn_result.tool_calls)},
        )

    def _build_chat_conversation_request_kwargs(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[AITool],
        tool_choice: str | None,
        max_response_tokens: int | None,
        dict_merge_options: dict[str, Any],
        prompt_cache: AIPromptCacheHint | None = None,
    ) -> dict[str, Any]:
        """
        Builds the Chat Completions request kwargs for one conversation turn.
        """
        dict_request_kwargs: dict[str, Any] = {
            "model": self.completions_model,
            "messages": [{"role": "system", "content": system_prompt}, *messages],
            **self._storage_request_kwargs(),
            **self._build_prompt_cache_kwargs(prompt_cache),
        }
        if max_response_tokens is not None:
            dict_request_kwargs[self.MAX_TOKENS_REQUEST_FIELD] = max_response_tokens
        if tools:
            if (
                self.completions_model.strip()
                .lower()
                .startswith(self.TUPLE_CHAT_NO_TOOLS_MODEL_PREFIXES)
            ):
                # Raise before the request: the API answers 400.
                raise ValueError(
                    f"{self.completions_model} accepts tool calls only on the "
                    "Responses API; use the openai-responses engine."
                )
            dict_request_kwargs["tools"] = self._build_chat_provider_tools(tools)
        if tool_choice == AI_TOOL_CHOICE_ANY:
            dict_request_kwargs["tool_choice"] = "required"
        elif tool_choice is not None:
            dict_request_kwargs["tool_choice"] = {
                "type": "function",
                "function": {"name": tool_choice},
            }
        dict_request_kwargs.update(self._thinking_request_kwargs())
        # provider_options merge last so callers can extend the raw request.
        dict_request_kwargs.update(dict_merge_options)
        apply_openai_temperature(self, dict_request_kwargs)
        # Normal return with the chat-shaped conversation request.
        return dict_request_kwargs

    def _build_conversation_observability_metadata(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[AITool],
        tool_choice: str | None,
        max_response_tokens: int | None,
    ) -> dict[str, ObservabilityMetadataValue]:
        """
        Builds metadata-only observability fields for one conversation turn.
        """
        dict_metadata: dict[str, ObservabilityMetadataValue] = {
            "response_mode": self.RESPONSE_MODE_TEXT,
            "message_count": len(messages),
            "tool_count": len(tools),
            "system_prompt_char_count": len(system_prompt),
        }
        if tool_choice is not None:
            dict_metadata["forced_tool"] = tool_choice
        if max_response_tokens is not None:
            dict_metadata["max_response_tokens"] = max_response_tokens
        # Normal return with scalar conversation metadata.
        return dict_metadata

    def _sdk_option_method(self) -> tuple[Any, str] | None:
        """
        Names openai chat.completions.create, whose keyword arguments are the accepted options.

        That method declares no **kwargs, so an unrecognized provider_options
        key raises TypeError inside the caller's process before any request
        is sent.

        Returns:
            Tuple of (unbound method, label), or None when the SDK layout
            moved and keys must be forwarded unchanged.
        """
        try:
            from openai.resources.chat.completions import Completions
        except Exception as exception:
            _LOGGER.warning(
                "Could not import %s (%s); forwarding provider_options "
                "unfiltered, so an unknown key will surface as the SDK's own "
                "error.",
                "openai chat.completions.create",
                exception,
            )
            # Early return: forwarding beats dropping on a guess.
            return None
        # Normal return with the unbound SDK method and its log label.
        return Completions.create, "openai chat.completions.create"

    def _send_conversation_provider(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[AITool],
        tool_choice: str | None,
        max_response_tokens: int | None,
        request_timeout_seconds: float | None,
        provider_options: dict[str, Any] | None,
        prompt_cache: AIPromptCacheHint | None = None,
    ) -> AITurnResult:
        """
        Sends one conversation turn to the Chat Completions API.
        """
        dict_merge_options, str_retry_override = self._split_provider_options(
            provider_options
        )
        call_client: Any = self._client_for_call(
            request_timeout_seconds=request_timeout_seconds,
            retry_policy_override=str_retry_override,
        )
        dict_request_kwargs: dict[str, Any] = (
            self._build_chat_conversation_request_kwargs(
                system_prompt=system_prompt,
                messages=messages,
                tools=tools,
                tool_choice=tool_choice,
                max_response_tokens=max_response_tokens,
                dict_merge_options=dict_merge_options,
                **self._prompt_cache_hook_kwargs(prompt_cache),
            )
        )
        dict_input_metadata: dict[str, ObservabilityMetadataValue] = (
            self._build_conversation_observability_metadata(
                system_prompt=system_prompt,
                messages=messages,
                tools=tools,
                tool_choice=tool_choice,
                max_response_tokens=max_response_tokens,
            )
        )

        def _execute_turn() -> AiApiObservedCompletionsResultModel[AITurnResult]:
            try:
                response = call_client.chat.completions.create(**dict_request_kwargs)
            except Exception as exception:
                self._raise_request_error(exception)
                raise
            # Normal return with the observed conversation turn.
            return self._observed_chat_turn_result(response)

        observed_result: AiApiObservedCompletionsResultModel[AITurnResult] = (
            self._execute_provider_call_with_observability(
                capability=self.CLIENT_TYPE_COMPLETIONS,
                operation="send_conversation",
                dict_input_metadata=dict_input_metadata,
                callable_execute=_execute_turn,
                callable_build_result_summary=lambda result, provider_elapsed_ms: self._build_completions_observability_result_summary(
                    observed_result=result,
                    provider_elapsed_ms=provider_elapsed_ms,
                ),
                legacy_caller_id=self.user,
            )
        )
        # Normal return with the caller-facing conversation turn.
        return observed_result.return_value

    def _send_conversation_streaming_provider(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[AITool],
        tool_choice: str | None,
        max_response_tokens: int | None,
        request_timeout_seconds: float | None,
        provider_options: dict[str, Any] | None,
        prompt_cache: AIPromptCacheHint | None = None,
    ) -> Iterator[AIConversationStreamEvent]:
        """
        Streams one conversation turn from the Chat Completions API.
        """
        dict_merge_options, str_retry_override = self._split_provider_options(
            provider_options
        )
        call_client: Any = self._client_for_call(
            request_timeout_seconds=request_timeout_seconds,
            retry_policy_override=str_retry_override,
        )
        dict_request_kwargs: dict[str, Any] = (
            self._build_chat_conversation_request_kwargs(
                system_prompt=system_prompt,
                messages=messages,
                tools=tools,
                tool_choice=tool_choice,
                max_response_tokens=max_response_tokens,
                dict_merge_options=dict_merge_options,
                **self._prompt_cache_hook_kwargs(prompt_cache),
            )
        )
        dict_request_kwargs["stream"] = True
        # Without include_usage a stream reports no token counts. A caller
        # whose server refuses the field sends None to leave it out.
        dict_stream_options: Any = dict_request_kwargs.pop("stream_options", {})
        if dict_stream_options is not None:
            dict_request_kwargs["stream_options"] = {
                "include_usage": True,
                **dict_stream_options,
            }
        # Normal return with the event stream.
        return stream_conversation_turn(
            self,
            rebuilder=ChatTurnRebuilder(
                self.PROVIDER_DISPLAY_NAME, self.PROVIDER_ENGINE_TOKEN
            ),
            callable_open=lambda: self._opened_stream(
                call_client.chat.completions.create(**dict_request_kwargs)
            ),
            callable_observe=self._observed_chat_turn_result,
            callable_raise_error=self._raise_stream_error,
            dict_input_metadata=self._build_conversation_observability_metadata(
                system_prompt=system_prompt,
                messages=messages,
                tools=tools,
                tool_choice=tool_choice,
                max_response_tokens=max_response_tokens,
            ),
            callable_request_chars=lambda: request_char_count(
                system_prompt, messages, tools
            ),
            legacy_caller_id=self.user,
        )

    @staticmethod
    def _opened_stream(sdk_stream: Any) -> OpenTurnStream:
        """
        Wraps an open SDK stream, and lets a cancelled async caller wake the
        thread that reads it. The SDK has already retried opening it.
        """
        interrupter: StreamInterrupter | None = stream_interrupter(sdk_stream)
        if interrupter is not None:
            register_stream_closer(interrupter)
        # Normal return with the stream, ready to read.
        return OpenTurnStream(
            events=sdk_stream,
            close=getattr(sdk_stream, "close", None),
            interrupter=interrupter,
        )

    def _raise_stream_error(self, exception: Exception) -> None:
        """
        Types an error met while opening or reading a stream. A stream can
        fail after it opened with status 200, so beside the errors of a
        blocking call it can raise the HTTP package's own transport error,
        or the SDK's plain APIError for an error event.
        """
        self._raise_request_error(exception)
        if isinstance(exception, TUPLE_HTTP_TRANSPORT_ERRORS):
            raise AiProviderRequestError(
                f"{self.PROVIDER_DISPLAY_NAME}'s stream was interrupted: "
                f"{type(exception).__name__}: {exception}",
                status_code=None,
                provider_engine=self.PROVIDER_ENGINE_TOKEN,
                fallback_reason=classify_transport_fallback_reason(
                    isinstance(exception, TUPLE_HTTP_TIMEOUT_ERRORS)
                ),
            ) from exception
        if isinstance(exception, APIError):
            raise self._stream_failure(
                str(getattr(exception, "code", None) or ""),
                exception.message,
                str_type=str(getattr(exception, "type", None) or ""),
            ) from exception
        # Normal return so other exceptions propagate unchanged.
        return None

    def _stream_failure(
        self,
        str_code: str,
        str_message: str,
        *,
        str_type: str = "",
        usage: AITokenUsage | None = None,
    ) -> AiProviderRequestError:
        """
        The typed error for a failure the provider reported inside a stream.

        Args:
            str_code: The provider's error code; some compatible servers
                send the HTTP status here, others a number of their own.
            str_message: The provider's message.
            str_type: The provider's error type, which stands in for a
                missing code.
            usage: The tokens the failed call was billed for, if reported.
        """
        int_status: int | None = (
            int(str_code) if re.fullmatch(r"[45]\d\d", str_code) else None
        )
        reason: AiFallbackReason | None = None
        # Loop over the code, then the type, for the first one that says why.
        for str_token in (str_code, str_type):
            reason = reason or self._fallback_reason_by_code(str_token)
            if reason is None and str_token in FROZENSET_OPENAI_SERVER_ERROR_CODES:
                reason = AiFallbackReason.UNAVAILABLE
        # Normal return with the error to raise.
        return AiProviderRequestError(
            f"{self.PROVIDER_DISPLAY_NAME} failed while streaming "
            f"({str_code or str_type or 'no error code'}): {str_message}",
            status_code=int_status,
            provider_engine=self.PROVIDER_ENGINE_TOKEN,
            fallback_reason=reason or classify_fallback_reason_by_status(int_status),
            usage=usage,
        )

    async def _asend_conversation_provider(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[AITool],
        tool_choice: str | None,
        max_response_tokens: int | None,
        request_timeout_seconds: float | None,
        provider_options: dict[str, Any] | None,
        prompt_cache: AIPromptCacheHint | None = None,
    ) -> AITurnResult:
        """
        Async twin of _send_conversation_provider using AsyncOpenAI.
        """
        dict_merge_options, str_retry_override = self._split_provider_options(
            provider_options
        )
        call_client: Any = self._async_client_for_call(
            request_timeout_seconds=request_timeout_seconds,
            retry_policy_override=str_retry_override,
        )
        dict_request_kwargs: dict[str, Any] = (
            self._build_chat_conversation_request_kwargs(
                system_prompt=system_prompt,
                messages=messages,
                tools=tools,
                tool_choice=tool_choice,
                max_response_tokens=max_response_tokens,
                dict_merge_options=dict_merge_options,
                **self._prompt_cache_hook_kwargs(prompt_cache),
            )
        )
        dict_input_metadata: dict[str, ObservabilityMetadataValue] = (
            self._build_conversation_observability_metadata(
                system_prompt=system_prompt,
                messages=messages,
                tools=tools,
                tool_choice=tool_choice,
                max_response_tokens=max_response_tokens,
            )
        )

        async def _execute_turn() -> AiApiObservedCompletionsResultModel[AITurnResult]:
            try:
                response = await call_client.chat.completions.create(
                    **dict_request_kwargs
                )
            except Exception as exception:
                self._raise_request_error(exception)
                raise
            # Normal return with the observed conversation turn.
            return self._observed_chat_turn_result(response)

        observed_result: AiApiObservedCompletionsResultModel[AITurnResult] = (
            await self._execute_provider_acall_with_observability(
                capability=self.CLIENT_TYPE_COMPLETIONS,
                operation="asend_conversation",
                dict_input_metadata=dict_input_metadata,
                callable_execute=_execute_turn,
                callable_build_result_summary=lambda result, provider_elapsed_ms: self._build_completions_observability_result_summary(
                    observed_result=result,
                    provider_elapsed_ms=provider_elapsed_ms,
                ),
                legacy_caller_id=self.user,
            )
        )
        # Normal return with the caller-facing conversation turn.
        return observed_result.return_value

    def _neutral_media_content(self, list_parts: list[Any]) -> Any:
        """
        Chat Completions content parts: `text`, `image_url` with a data URL,
        and `file` with a data URL for a PDF.
        """
        from ..conversation_media import MEDIA_KIND_IMAGE, MEDIA_KIND_PDF

        list_content: list[dict[str, Any]] = []
        # Loop over the parts in order.
        for part in list_parts:
            if part.kind == MEDIA_KIND_IMAGE:
                list_content.append(
                    {"type": "image_url", "image_url": {"url": part.data_url}}
                )
            elif part.kind == MEDIA_KIND_PDF:
                list_content.append(
                    {
                        "type": "file",
                        "file": {
                            "filename": part.filename or "document.pdf",
                            "file_data": part.data_url,
                        },
                    }
                )
            else:
                list_content.append({"type": "text", "text": part.text})
        # Normal return with the content parts.
        return list_content

    def _build_tool_result_message_provider(
        self,
        *,
        tool_call_id: str,
        result: dict[str, Any],
        is_error: bool,
    ) -> dict[str, Any]:
        """
        Builds one Chat Completions tool-role result message.

        The chat wire format has no error flag on tool messages, so failures
        are encoded inside the JSON payload under an "error" key.
        """
        dict_payload: dict[str, Any] = {"error": result} if is_error else result
        # Normal return with the chat-shaped tool-result entry.
        return {
            "role": "tool",
            "tool_call_id": tool_call_id,
            "content": json.dumps(dict_payload),
        }

    def _extend_messages_with_turn_provider(
        self,
        *,
        messages: list[dict[str, Any]],
        turn: AITurnResult,
    ) -> None:
        """
        Appends one chat assistant message; raw_content is the full message.
        """
        messages.append(turn.raw_content)
        # Normal return after appending the assistant turn.
        return None

    def _build_structured_observability_metadata(
        self,
        *,
        prompt: str | None,
        messages: list[dict[str, Any]] | None,
        max_response_tokens: int,
    ) -> dict[str, ObservabilityMetadataValue]:
        """
        Builds metadata-only observability fields for one structured call.
        """
        # Normal return with scalar structured-call metadata.
        return {
            "response_mode": self.RESPONSE_MODE_STRUCTURED,
            "prompt_char_count": len(prompt) if prompt else 0,
            "message_count": len(messages) if messages else 0,
            "max_response_tokens": max_response_tokens,
        }

    def _build_structured_output_result_from_parts(
        self,
        *,
        raw_output_text: str,
        finish_reason: AIFinishReason,
        usage: AITokenUsage,
    ) -> AIStructuredOutputResult:
        """
        Maps structured response parts onto the provider-neutral result model.
        """
        # Normal return with the parsed result, or a billed failure raised.
        return self._parse_structured_output_json(
            raw_output_text=raw_output_text,
            finish_reason=finish_reason,
            usage=usage,
            provider_label="OpenAI API",
        )

    def _send_structured_output_provider(
        self,
        *,
        response_schema: dict[str, Any],
        system_prompt: str | None,
        prompt: str | None,
        messages: list[dict[str, Any]] | None,
        max_response_tokens: int,
        request_timeout_seconds: float | None,
        provider_options: dict[str, Any] | None,
        prompt_cache: AIPromptCacheHint | None = None,
    ) -> AIStructuredOutputResult:
        """
        Generates structured output via the chat json_schema response format.

        Runs in schema-guided mode (strict: false), matching the engine's
        existing strict_schema_prompt behavior; parsed output is validated
        client-side by the base template.
        """
        dict_merge_options, str_retry_override = self._split_provider_options(
            provider_options
        )
        call_client: Any = self._client_for_call(
            request_timeout_seconds=request_timeout_seconds,
            retry_policy_override=str_retry_override,
        )
        dict_request_kwargs: dict[str, Any] = (
            self._build_chat_structured_request_kwargs(
                response_schema=response_schema,
                system_prompt=system_prompt,
                prompt=prompt,
                messages=messages,
                max_response_tokens=max_response_tokens,
                dict_merge_options=dict_merge_options,
                **self._prompt_cache_hook_kwargs(prompt_cache),
            )
        )
        dict_input_metadata: dict[str, ObservabilityMetadataValue] = (
            self._build_structured_observability_metadata(
                prompt=prompt,
                messages=messages,
                max_response_tokens=max_response_tokens,
            )
        )

        def _execute_structured() -> (
            AiApiObservedCompletionsResultModel[AIStructuredOutputResult]
        ):
            try:
                response = call_client.chat.completions.create(**dict_request_kwargs)
            except Exception as exception:
                self._raise_request_error(exception)
                raise
            # Normal return with the observed structured output result.
            return self._observed_chat_structured_result(response)

        observed_result: AiApiObservedCompletionsResultModel[
            AIStructuredOutputResult
        ] = self._execute_provider_call_with_observability(
            capability=self.CLIENT_TYPE_COMPLETIONS,
            operation="send_structured_output",
            dict_input_metadata=dict_input_metadata,
            callable_execute=_execute_structured,
            callable_build_result_summary=lambda result, provider_elapsed_ms: self._build_completions_observability_result_summary(
                observed_result=result,
                provider_elapsed_ms=provider_elapsed_ms,
            ),
            legacy_caller_id=self.user,
        )
        # Normal return with the caller-facing structured output result.
        return observed_result.return_value

    async def _asend_structured_output_provider(
        self,
        *,
        response_schema: dict[str, Any],
        system_prompt: str | None,
        prompt: str | None,
        messages: list[dict[str, Any]] | None,
        max_response_tokens: int,
        request_timeout_seconds: float | None,
        provider_options: dict[str, Any] | None,
        prompt_cache: AIPromptCacheHint | None = None,
    ) -> AIStructuredOutputResult:
        """
        Async twin of _send_structured_output_provider.
        """
        dict_merge_options, str_retry_override = self._split_provider_options(
            provider_options
        )
        call_client: Any = self._async_client_for_call(
            request_timeout_seconds=request_timeout_seconds,
            retry_policy_override=str_retry_override,
        )
        dict_request_kwargs: dict[str, Any] = (
            self._build_chat_structured_request_kwargs(
                response_schema=response_schema,
                system_prompt=system_prompt,
                prompt=prompt,
                messages=messages,
                max_response_tokens=max_response_tokens,
                dict_merge_options=dict_merge_options,
                **self._prompt_cache_hook_kwargs(prompt_cache),
            )
        )
        dict_input_metadata: dict[str, ObservabilityMetadataValue] = (
            self._build_structured_observability_metadata(
                prompt=prompt,
                messages=messages,
                max_response_tokens=max_response_tokens,
            )
        )

        async def _execute_structured() -> (
            AiApiObservedCompletionsResultModel[AIStructuredOutputResult]
        ):
            try:
                response = await call_client.chat.completions.create(
                    **dict_request_kwargs
                )
            except Exception as exception:
                self._raise_request_error(exception)
                raise
            # Normal return with the observed structured output result.
            return self._observed_chat_structured_result(response)

        observed_result: AiApiObservedCompletionsResultModel[
            AIStructuredOutputResult
        ] = await self._execute_provider_acall_with_observability(
            capability=self.CLIENT_TYPE_COMPLETIONS,
            operation="asend_structured_output",
            dict_input_metadata=dict_input_metadata,
            callable_execute=_execute_structured,
            callable_build_result_summary=lambda result, provider_elapsed_ms: self._build_completions_observability_result_summary(
                observed_result=result,
                provider_elapsed_ms=provider_elapsed_ms,
            ),
            legacy_caller_id=self.user,
        )
        # Normal return with the caller-facing structured output result.
        return observed_result.return_value

    def _build_chat_structured_request_kwargs(
        self,
        *,
        response_schema: dict[str, Any],
        system_prompt: str | None,
        prompt: str | None,
        messages: list[dict[str, Any]] | None,
        max_response_tokens: int,
        dict_merge_options: dict[str, Any],
        prompt_cache: AIPromptCacheHint | None = None,
    ) -> dict[str, Any]:
        """
        Builds the Chat Completions request kwargs for one structured call.
        """
        str_system_prompt: str = self._resolve_system_prompt(
            system_prompt,
            None,
            AICompletionsPromptParamsBase.DEFAULT_STRICT_SCHEMA_SYSTEM_PROMPT,
        )
        list_messages: list[dict[str, Any]] = [
            {"role": "system", "content": str_system_prompt},
            *(messages or []),
        ]
        if prompt is not None and prompt.strip():
            str_redacted_prompt: str = self.pii_middleware.process_input(prompt)
            list_messages.append({"role": "user", "content": str_redacted_prompt})
        dict_request_kwargs: dict[str, Any] = {
            "model": self.completions_model,
            "messages": list_messages,
            self.MAX_TOKENS_REQUEST_FIELD: max_response_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "structured_output",
                    "schema": response_schema,
                    "strict": False,
                },
            },
        }
        dict_request_kwargs.update(self._storage_request_kwargs())
        dict_request_kwargs.update(self._build_prompt_cache_kwargs(prompt_cache))
        dict_request_kwargs.update(self._thinking_request_kwargs())
        dict_request_kwargs.update(dict_merge_options)
        apply_openai_temperature(self, dict_request_kwargs)
        # Normal return with the chat-shaped structured request.
        return dict_request_kwargs

    def _observed_chat_structured_result(
        self, response: Any
    ) -> AiApiObservedCompletionsResultModel[AIStructuredOutputResult]:
        """
        Wraps one chat structured response as an observed result.
        """
        choice = response.choices[0]
        str_finish_reason: Any = getattr(choice, "finish_reason", None)
        finish_reason: AIFinishReason = self._normalize_finish_reason(
            str(str_finish_reason) if str_finish_reason is not None else None,
            self.DICT_FINISH_REASON_MAP,
        )
        if getattr(choice.message, "refusal", None):
            finish_reason = AIFinishReason.REFUSAL
        structured_result: AIStructuredOutputResult = (
            self._build_structured_output_result_from_parts(
                raw_output_text=getattr(choice.message, "content", None) or "",
                finish_reason=finish_reason,
                usage=self._usage_from_chat_response(response),
            )
        )
        # Normal return with the observed structured output result.
        return AiApiObservedCompletionsResultModel(
            return_value=structured_result,
            raw_output_text=structured_result.raw_text,
            finish_reason=str(str_finish_reason) if str_finish_reason else None,
            provider_prompt_tokens=structured_result.usage.input_tokens,
            provider_completion_tokens=structured_result.usage.output_tokens,
            provider_reasoning_tokens=structured_result.usage.reasoning_tokens,
            provider_cached_input_tokens=structured_result.usage.cached_input_tokens,
            provider_cache_write_30m_tokens=structured_result.usage.cache_write_30m_tokens,
            provider_cache_write_12h_tokens=structured_result.usage.cache_write_12h_tokens,
            provider_total_tokens=structured_result.usage.total_tokens,
        )

    async def _asend_prompt_provider(
        self,
        prompt: str,
        *,
        system_prompt: str | None,
        max_response_tokens: int | None,
        request_timeout_seconds: float | None,
        other_params: AICompletionsPromptParamsBase | None,
    ) -> str:
        """
        Async twin of send_prompt using AsyncOpenAI (single-shot, no
        auto-continue loop).
        """
        str_redacted_prompt: str = self.pii_middleware.process_input(prompt)
        str_system_prompt: str = self._resolve_system_prompt(
            system_prompt,
            other_params,
            AICompletionsPromptParamsBase.DEFAULT_SYSTEM_PROMPT,
        )
        call_client: Any = self._async_client_for_call(
            request_timeout_seconds=request_timeout_seconds
        )
        user_content = self._build_user_message_content(
            str_redacted_prompt, other_params
        )
        dict_request_kwargs: dict[str, Any] = {
            "model": self.completions_model,
            "messages": [
                {"role": "system", "content": str_system_prompt},
                {"role": "user", "content": user_content},
            ],
            **self._storage_request_kwargs(),
            **self._build_prompt_cache_kwargs(
                self._resolve_prompt_cache_hint(other_params)
            ),
        }
        if max_response_tokens is not None:
            dict_request_kwargs[self.MAX_TOKENS_REQUEST_FIELD] = max_response_tokens
        dict_request_kwargs.update(self._thinking_request_kwargs(other_params))
        dict_input_metadata: dict[str, ObservabilityMetadataValue] = (
            self._build_completions_observability_input_metadata(
                prompt=str_redacted_prompt,
                system_prompt=str_system_prompt,
                other_params=other_params,
                response_mode=self.RESPONSE_MODE_TEXT,
                max_response_tokens=max_response_tokens,
            )
        )

        async def _execute_text_prompt() -> AiApiObservedCompletionsResultModel[str]:
            try:
                response = await call_client.chat.completions.create(
                    **dict_request_kwargs
                )
            except Exception as exception:
                self._raise_request_error(exception)
                raise
            raw_output_text: str = response.choices[0].message.content or ""
            # Normal return with the chat text output and usage metadata.
            return AiApiObservedCompletionsResultModel(
                return_value=raw_output_text,
                raw_output_text=raw_output_text,
                finish_reason=str(response.choices[0].finish_reason or ""),
                provider_prompt_tokens=self._extract_openai_prompt_tokens(response),
                provider_completion_tokens=self._extract_openai_completion_tokens(
                    response
                ),
                provider_cached_input_tokens=self._extract_openai_cached_tokens(
                    response
                ),
                provider_cache_write_30m_tokens=(
                    self._extract_openai_cache_write_tokens(response)
                ),
                provider_total_tokens=self._extract_openai_total_tokens(response),
            )

        observed_result: AiApiObservedCompletionsResultModel[str] = (
            await self._execute_provider_acall_with_observability(
                capability=self.CLIENT_TYPE_COMPLETIONS,
                operation="asend_prompt",
                dict_input_metadata=dict_input_metadata,
                callable_execute=_execute_text_prompt,
                callable_build_result_summary=lambda result, provider_elapsed_ms: self._build_completions_observability_result_summary(
                    observed_result=result,
                    provider_elapsed_ms=provider_elapsed_ms,
                ),
                legacy_caller_id=self.user,
            )
        )
        # Normal return with sanitized chat text after observability wrapping.
        return self.pii_middleware.process_output(observed_result.return_value)

    def _build_user_message_content(
        self,
        prompt: str,
        other_params: AICompletionsPromptParamsBase | None,
    ) -> str | list[dict[str, Any]]:
        """
        Construct OpenAI message content that supports multimodal inputs.
        Returns a plain string for text-only prompts to preserve backwards
        compatibility with earlier provider implementations.
        """

        if other_params is None or not other_params.has_included_media:
            return prompt

        content_parts: list[dict[str, Any]] = [
            {"type": "text", "text": prompt},
        ]

        for (
            index,
            media_type,
            media_bytes,
            mime_type,
        ) in other_params.iter_included_media():
            if media_type is not SupportedDataType.IMAGE:
                continue

            if len(media_bytes) > AICompletionsPromptParamsBase.MAX_IMAGE_BYTES:
                raise ValueError(
                    f"Image attachment {index} exceeds the maximum allowed size of "
                    f"{AICompletionsPromptParamsBase.MAX_IMAGE_BYTES} bytes."
                )

            encoded_bytes: str = base64.b64encode(media_bytes).decode("ascii")
            image_payload: dict[str, Any] = {
                "type": "image_url",
                "image_url": {
                    "url": f"data:{mime_type};base64,{encoded_bytes}",
                },
            }

            if isinstance(other_params, AICompletionsPromptParamsOpenAI):
                detail_hint: str = other_params.get_detail_hint(index)
                if detail_hint != AICompletionsPromptParamsOpenAI.DETAIL_VALUE_AUTO:
                    image_payload["image_url"]["detail"] = detail_hint

            content_parts.append(image_payload)

        if len(content_parts) == 1:
            return prompt

        return content_parts

    def strict_schema_prompt(
        self,
        prompt: str,
        response_model: Type[AIStructuredPrompt],
        max_response_tokens: int = AIBaseCompletions.STRUCTURED_DEFAULT_MAX_RESPONSE_TOKENS,
        *,
        other_params: AICompletionsPromptParamsBase | None = None,
    ) -> AIStructuredPrompt:
        """
        Sends a prompt to the OpenAI API using function calling to enforce a JSON schema
        and parses the response into the specified Pydantic model.

        Args:
            prompt (str): The prompt string to send.
            response_model (Type[PromptResult]): The Pydantic model to parse the response into.
            max_response_tokens (int): The maximum number of response tokens requested.
            other_params: Optional provider-specific parameters, including custom system prompt.

        Returns:
            PromptResult: An instance of the specified Pydantic model containing the parsed response.
        """
        prompt = self.pii_middleware.process_input(prompt)
        self._validate_structured_max_response_tokens(
            provider_name=self.PROVIDER_VENDOR_OPENAI,
            model_name=self.completions_model,
            max_response_tokens=max_response_tokens,
        )

        # Include a brief system instruction to nudge the model toward JSON-only output
        system_prompt: str = (
            AICompletionsPromptParamsBase.DEFAULT_STRICT_SCHEMA_SYSTEM_PROMPT
        )
        if other_params is not None and other_params.system_prompt is not None:
            system_prompt = other_params.system_prompt
        user_content = self._build_user_message_content(prompt, other_params)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

        # Define a dummy “function” whose parameters are your JSON schema
        functions = [
            {
                "name": "strict_schema_response",
                "description": "Enforce the given JSON schema in the response.",
                "parameters": response_model.model_json_schema(),
            }
        ]

        max_retries = 3
        retry_delay = 2
        dict_input_metadata: dict[str, ObservabilityMetadataValue] = (
            self._build_completions_observability_input_metadata(
                prompt=prompt,
                system_prompt=system_prompt,
                other_params=other_params,
                response_mode=self.RESPONSE_MODE_STRUCTURED,
                max_response_tokens=max_response_tokens,
            )
        )

        def _execute_structured_prompt() -> (
            AiApiObservedCompletionsResultModel[AIStructuredPrompt]
        ):
            current_retry_delay: int = retry_delay
            # Loop through structured-prompt retry attempts while preserving existing backoff behavior.
            for attempt in range(max_retries):
                try:
                    completion = self.client.chat.completions.create(
                        model=self.completions_model,
                        messages=messages,
                        functions=functions,
                        function_call={"name": "strict_schema_response"},
                        **{self.MAX_TOKENS_REQUEST_FIELD: max_response_tokens},
                        **self._storage_request_kwargs(),
                        **self._build_prompt_cache_kwargs(
                            self._resolve_prompt_cache_hint(other_params)
                        ),
                        **self._thinking_request_kwargs(other_params),
                    )
                    str_finish_reason: str = str(completion.choices[0].finish_reason)
                    choice_msg = completion.choices[0].message

                    if choice_msg.function_call and choice_msg.function_call.arguments:
                        raw_output_text: str = choice_msg.function_call.arguments
                    else:
                        raw_output_text = choice_msg.content or ""

                    if str_finish_reason == "length":
                        self._raise_structured_token_limit_error(
                            provider_name=self.PROVIDER_VENDOR_OPENAI,
                            model_name=self.completions_model,
                            max_response_tokens=max_response_tokens,
                            finish_reason=str_finish_reason,
                            raw_output_text=raw_output_text,
                        )

                    content_str: str = self.pii_middleware.process_output(
                        raw_output_text
                    )
                    parsed_json: dict[str, Any] = json.loads(content_str)
                    validated_response: AIStructuredPrompt = (
                        response_model.model_validate(parsed_json)
                    )
                    observed_result: AiApiObservedCompletionsResultModel[
                        AIStructuredPrompt
                    ] = AiApiObservedCompletionsResultModel(
                        return_value=validated_response,
                        raw_output_text=raw_output_text,
                        finish_reason=str_finish_reason,
                        provider_prompt_tokens=self._extract_openai_prompt_tokens(
                            completion
                        ),
                        provider_completion_tokens=self._extract_openai_completion_tokens(
                            completion
                        ),
                        provider_cached_input_tokens=self._extract_openai_cached_tokens(
                            completion
                        ),
                        provider_cache_write_30m_tokens=(
                            self._extract_openai_cache_write_tokens(completion)
                        ),
                        provider_total_tokens=self._extract_openai_total_tokens(
                            completion
                        ),
                    )
                    # Normal return with validated structured output and raw provider metadata.
                    return observed_result

                except ValidationError as validation_error:
                    _LOGGER.error(
                        "Validation error in strict_schema_prompt: error_count=%s %s",
                        validation_error.error_count(),
                        describe_exception(validation_error),
                    )
                    raise

                except StructuredResponseTokenLimitError:
                    raise

                except Exception as exception:
                    if "MAX_TOKENS" in str(exception).upper():
                        _LOGGER.error(
                            "OpenAI structured prompt failed due to MAX_TOKENS for model=%s with max_response_tokens=%s.",
                            self.completions_model,
                            max_response_tokens,
                        )
                    bool_last_attempt: bool = attempt >= max_retries - 1
                    if bool_last_attempt or not self._is_worth_retrying(exception):
                        # Exhausted, or the same model cannot clear this
                        # error (quota, unknown model): raise the typed error
                        # rather than sleeping through the schedule.
                        self._raise_request_error(exception)
                    if not bool_last_attempt:
                        time.sleep(current_retry_delay)
                        current_retry_delay *= 2
                        continue
                    raise RuntimeError(
                        f"strict_schema_prompt failed after {max_retries} attempts: {exception}"
                    ) from exception

            raise RuntimeError("strict_schema_prompt exhausted retries unexpectedly.")

        observed_result: AiApiObservedCompletionsResultModel[AIStructuredPrompt] = (
            self._execute_provider_call_with_observability(
                capability=self.CLIENT_TYPE_COMPLETIONS,
                operation="strict_schema_prompt",
                dict_input_metadata=dict_input_metadata,
                callable_execute=_execute_structured_prompt,
                callable_build_result_summary=lambda result, provider_elapsed_ms: self._build_completions_observability_result_summary(
                    observed_result=result,
                    provider_elapsed_ms=provider_elapsed_ms,
                ),
                legacy_caller_id=self.user,
            )
        )
        # Normal return with validated structured output after observability wrapping.
        return observed_result.return_value

    def send_prompt(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        max_response_tokens: int | None = None,
        request_timeout_seconds: float | None = None,
        other_params: AICompletionsPromptParamsBase | None = None,
    ) -> str:
        """
        Sends a prompt to the latest version of the OpenAI API for chat and returns the completion result.

        Args:
            prompt (str): The prompt string to send.
            system_prompt: Optional persistent instructions; overrides
                other_params.system_prompt when both are supplied.
            max_response_tokens: Optional response token budget; maps to the
                chat max_completion_tokens field. Supplying it also disables
                the legacy auto-continue-on-length loop so the budget holds.
            request_timeout_seconds: Optional per-call timeout; maps to the
                OpenAI SDK request timeout.
            other_params: Optional provider-specific parameters (not used for OpenAI currently)

        Returns:
            str: The completion result as a string.
        """
        call_client: Any = self._client_for_call(
            request_timeout_seconds=request_timeout_seconds
        )
        dict_token_kwargs: dict[str, Any] = (
            {self.MAX_TOKENS_REQUEST_FIELD: max_response_tokens}
            if max_response_tokens is not None
            else {}
        )
        try:
            prompt = self.pii_middleware.process_input(prompt)

            system_prompt = self._resolve_system_prompt(
                system_prompt,
                other_params,
                AICompletionsPromptParamsBase.DEFAULT_SYSTEM_PROMPT,
            )

            user_content = self._build_user_message_content(prompt, other_params)
            dict_input_metadata: dict[str, ObservabilityMetadataValue] = (
                self._build_completions_observability_input_metadata(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    other_params=other_params,
                    response_mode=self.RESPONSE_MODE_TEXT,
                    max_response_tokens=max_response_tokens,
                )
            )

            def _execute_text_prompt() -> AiApiObservedCompletionsResultModel[str]:
                try:
                    response = call_client.chat.completions.create(
                        model=self.completions_model,
                        messages=[
                            {
                                "role": "system",
                                "content": system_prompt,
                            },
                            {"role": "user", "content": user_content},
                        ],
                        **dict_token_kwargs,
                        **self._storage_request_kwargs(),
                        **self._build_prompt_cache_kwargs(
                            self._resolve_prompt_cache_hint(other_params)
                        ),
                        **self._thinking_request_kwargs(other_params),
                    )
                except Exception as exception:
                    self._raise_request_error(exception)
                    raise

                raw_output_text: str = response.choices[0].message.content or ""
                int_provider_prompt_tokens: int | None = (
                    self._extract_openai_prompt_tokens(response)
                )
                int_provider_completion_tokens: int | None = (
                    self._extract_openai_completion_tokens(response)
                )
                int_provider_total_tokens: int | None = (
                    self._extract_openai_total_tokens(response)
                )
                int_provider_cached_tokens: int | None = (
                    self._extract_openai_cached_tokens(response)
                )
                int_provider_cache_writes: int | None = (
                    self._extract_openai_cache_write_tokens(response)
                )
                bool_continued_response: bool = False
                # Each request is priced alone: a long prompt raises the rate
                # of its own request, never of a continuation.
                list_request_usages: list[AiApiProviderRequestUsage] = [
                    self._request_usage(response)
                ]

                # An explicit caller budget disables the legacy auto-continue
                # loop; continuing past "length" would defeat the budget.
                while (
                    max_response_tokens is None
                    and response.choices[0].finish_reason == "length"
                ):
                    bool_continued_response = True
                    response = call_client.chat.completions.create(
                        model=self.completions_model,
                        messages=[
                            {"role": "system", "content": "Continue."},
                        ],
                        **self._storage_request_kwargs(),
                    )
                    raw_output_text += response.choices[0].message.content or ""
                    list_request_usages.append(self._request_usage(response))
                    int_provider_prompt_tokens = self._sum_optional_ints(
                        int_provider_prompt_tokens,
                        self._extract_openai_prompt_tokens(response),
                    )
                    int_provider_completion_tokens = self._sum_optional_ints(
                        int_provider_completion_tokens,
                        self._extract_openai_completion_tokens(response),
                    )
                    int_provider_total_tokens = self._sum_optional_ints(
                        int_provider_total_tokens,
                        self._extract_openai_total_tokens(response),
                    )
                    int_provider_cached_tokens = self._sum_optional_ints(
                        int_provider_cached_tokens,
                        self._extract_openai_cached_tokens(response),
                    )
                    int_provider_cache_writes = self._sum_optional_ints(
                        int_provider_cache_writes,
                        self._extract_openai_cache_write_tokens(response),
                    )

                observed_result: AiApiObservedCompletionsResultModel[str] = (
                    AiApiObservedCompletionsResultModel(
                        return_value=raw_output_text,
                        raw_output_text=raw_output_text,
                        finish_reason=str(response.choices[0].finish_reason),
                        provider_prompt_tokens=int_provider_prompt_tokens,
                        provider_completion_tokens=int_provider_completion_tokens,
                        provider_cached_input_tokens=int_provider_cached_tokens,
                        provider_cache_write_30m_tokens=int_provider_cache_writes,
                        provider_total_tokens=int_provider_total_tokens,
                        dict_metadata={"continued_response": bool_continued_response},
                        provider_request_usages=(
                            tuple(list_request_usages)
                            if bool_continued_response
                            else ()
                        ),
                    )
                )
                # Normal return with raw completion text and aggregated provider usage metadata.
                return observed_result

            observed_result: AiApiObservedCompletionsResultModel[str] = (
                self._execute_provider_call_with_observability(
                    capability=self.CLIENT_TYPE_COMPLETIONS,
                    operation="send_prompt",
                    dict_input_metadata=dict_input_metadata,
                    callable_execute=_execute_text_prompt,
                    callable_build_result_summary=lambda result, provider_elapsed_ms: self._build_completions_observability_result_summary(
                        observed_result=result,
                        provider_elapsed_ms=provider_elapsed_ms,
                    ),
                    legacy_caller_id=self.user,
                )
            )
            completion: str = self.pii_middleware.process_output(
                observed_result.return_value
            )
            # Normal return with sanitized completion text after observability wrapping.
            return completion

        except Exception as e:
            _LOGGER.error(
                "An error occurred while sending the prompt: %s",
                describe_exception(e),
            )
            raise

    def _send_prompt_streaming_provider(
        self,
        prompt: str,
        *,
        other_params: AICompletionsPromptParamsBase | None = None,
    ) -> Iterator[str]:
        """
        Stream a chat completion response from OpenAI chunk by chunk.

        Capability and PII gating already ran in the base template method.
        Unlike send_prompt, streaming does not auto-continue on a `length`
        finish reason: the caller sees exactly one provider stream. There is
        no retry wrapper: retrying a partially consumed stream would duplicate
        output.

        Args:
            prompt: Validated text prompt to send.
            other_params: Optional provider-specific parameters.

        Returns:
            Iterator of response text chunks in provider order.
        """
        system_prompt: str = (
            other_params.system_prompt
            if other_params is not None and other_params.system_prompt is not None
            else AICompletionsPromptParamsBase.DEFAULT_SYSTEM_PROMPT
        )
        user_content = self._build_user_message_content(prompt, other_params)
        dict_input_metadata: dict[str, ObservabilityMetadataValue] = (
            self._build_completions_observability_input_metadata(
                prompt=prompt,
                system_prompt=system_prompt,
                other_params=other_params,
                response_mode=self.RESPONSE_MODE_TEXT,
            )
        )
        dict_input_metadata["response_streaming"] = True

        dict_stream_state: dict[str, Any] = {
            "list_text_parts": [],
            "int_chunk_count": 0,
            "finish_reason": None,
            "usage_chunk": None,
            "bool_completed": False,
        }

        def _open_stream() -> Iterator[str]:
            stream = self.client.chat.completions.create(
                model=self.completions_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                stream=True,
                stream_options={"include_usage": True},
                **self._storage_request_kwargs(),
                **self._build_prompt_cache_kwargs(
                    self._resolve_prompt_cache_hint(other_params)
                ),
                **self._thinking_request_kwargs(other_params),
            )
            # Loop through provider chunks so callers see text as it arrives.
            for chunk in stream:
                if chunk.usage is not None:
                    dict_stream_state["usage_chunk"] = chunk
                if not chunk.choices:
                    # Usage-only terminal chunk carries no delta content.
                    continue
                choice = chunk.choices[0]
                if choice.finish_reason is not None:
                    dict_stream_state["finish_reason"] = str(choice.finish_reason)
                str_chunk_text: str | None = choice.delta.content
                if str_chunk_text:
                    dict_stream_state["int_chunk_count"] += 1
                    dict_stream_state["list_text_parts"].append(str_chunk_text)
                    yield str_chunk_text
            dict_stream_state["bool_completed"] = True

        def _build_summary(provider_elapsed_ms: float) -> AiApiCallResultSummaryModel:
            usage_chunk = dict_stream_state["usage_chunk"]
            str_full_text: str = "".join(dict_stream_state["list_text_parts"])
            observed_result: AiApiObservedCompletionsResultModel[str] = (
                AiApiObservedCompletionsResultModel(
                    return_value=str_full_text,
                    raw_output_text=str_full_text,
                    finish_reason=dict_stream_state["finish_reason"],
                    provider_prompt_tokens=(
                        self._extract_openai_prompt_tokens(usage_chunk)
                        if usage_chunk is not None
                        else None
                    ),
                    provider_completion_tokens=(
                        self._extract_openai_completion_tokens(usage_chunk)
                        if usage_chunk is not None
                        else None
                    ),
                    provider_cached_input_tokens=(
                        self._extract_openai_cached_tokens(usage_chunk)
                        if usage_chunk is not None
                        else None
                    ),
                    provider_cache_write_30m_tokens=(
                        self._extract_openai_cache_write_tokens(usage_chunk)
                        if usage_chunk is not None
                        else None
                    ),
                    provider_total_tokens=(
                        self._extract_openai_total_tokens(usage_chunk)
                        if usage_chunk is not None
                        else None
                    ),
                )
            )
            # Normal return with the streaming summary built from accumulated chunks.
            return self._build_streaming_completions_observability_result_summary(
                observed_result=observed_result,
                provider_elapsed_ms=provider_elapsed_ms,
                int_chunk_count=dict_stream_state["int_chunk_count"],
                bool_stream_completed=dict_stream_state["bool_completed"],
            )

        # Normal return with the observability-wrapped OpenAI stream.
        return self._execute_streaming_provider_call_with_observability(
            operation="send_prompt_streaming",
            dict_input_metadata=dict_input_metadata,
            callable_open_stream=_open_stream,
            callable_build_result_summary=_build_summary,
            legacy_caller_id=self.user,
        )

    @staticmethod
    def _extract_openai_prompt_tokens(completion: Any) -> int | None:
        """
        Returns provider-reported prompt token counts from one OpenAI completion response.

        Args:
            completion: OpenAI SDK response object returned by `chat.completions.create`.

        Returns:
            Provider-reported prompt token count when available, otherwise None.
        """
        try:
            if completion.usage is None:
                # Early return because the provider response did not include usage metadata.
                return None
            # Normal return with provider-reported prompt token usage.
            return completion.usage.prompt_tokens
        except AttributeError:
            # Early return because the SDK response did not expose usage metadata as expected.
            return None

    @staticmethod
    def _extract_openai_completion_tokens(completion: Any) -> int | None:
        """
        Returns provider-reported completion token counts from one OpenAI completion response.

        Args:
            completion: OpenAI SDK response object returned by `chat.completions.create`.

        Returns:
            Provider-reported completion token count when available, otherwise None.
        """
        try:
            if completion.usage is None:
                # Early return because the provider response did not include usage metadata.
                return None
            # Normal return with provider-reported completion token usage.
            return completion.usage.completion_tokens
        except AttributeError:
            # Early return because the SDK response did not expose usage metadata as expected.
            return None

    @staticmethod
    def _extract_openai_total_tokens(completion: Any) -> int | None:
        """
        Returns provider-reported total token counts from one OpenAI completion response.

        Args:
            completion: OpenAI SDK response object returned by `chat.completions.create`.

        Returns:
            Provider-reported total token count when available, otherwise None.
        """
        try:
            if completion.usage is None:
                # Early return because the provider response did not include usage metadata.
                return None
            # Normal return with provider-reported total token usage.
            return completion.usage.total_tokens
        except AttributeError:
            # Early return because the SDK response did not expose usage metadata as expected.
            return None

    # Models that serve Chat Completions but accept tool calls only on the
    # Responses API; see
    # https://developers.openai.com/api/docs/guides/latest-model
    TUPLE_CHAT_NO_TOOLS_MODEL_PREFIXES: ClassVar[tuple[str, ...]] = (
        "gpt-6-astra",
        "gpt-6.1-",
        "gpt-6.2-",
        "gpt-6.3-",
    )

    # Models that accept prompt_cache_retention="24h"; see
    # https://developers.openai.com/api/docs/guides/prompt-caching
    SET_PROMPT_CACHE_24H_MODELS: ClassVar[frozenset[str]] = frozenset(
        {
            "gpt-5.5",
            "gpt-5.5-pro",
            "gpt-5.4",
            "gpt-5.2",
            "gpt-5.1",
            "gpt-5.1-chat-latest",
            "gpt-5.1-codex",
            "gpt-5.1-codex-mini",
            "gpt-5",
            "gpt-5-codex",
            "gpt-4.1",
        }
    )

    def _targets_openai_api(self) -> bool:
        """
        Reports whether requests go to OpenAI's own API host.

        A base_url override can point this engine at a gateway or proxy
        (Azure OpenAI, LiteLLM, a corporate gateway) that rejects fields it
        does not know, so the cache hint only adds fields for OpenAI hosts.

        Returns:
            True for api.openai.com and its regional subdomains.
        """
        str_host: str = (
            urllib.parse.urlparse(getattr(self, "base_url", "") or "").hostname or ""
        ).lower()
        # Normal return with the host check.
        return str_host == "api.openai.com" or str_host.endswith(".api.openai.com")

    def _storage_request_kwargs(self) -> dict[str, Any]:
        """
        Asks OpenAI not to keep the request and its answer.

        OpenAI stores Responses API calls for 30 days unless told otherwise,
        and Chat Completions calls on newer accounts. The library replays
        each turn in full and never reads a stored one back, so nothing needs
        the copy. A caller's `store` in provider_options wins.

        Returns:
            Request kwargs to merge; empty when a base_url override points at
            a server that may reject the field.
        """
        # Normal return with the storage opt-out for OpenAI's own API.
        return {"store": False} if self._targets_openai_api() else {}

    # OpenAI rejects a longer prompt_cache_key with a 400.
    MAX_PROMPT_CACHE_KEY_CHARS: ClassVar[int] = 64

    @classmethod
    def _fit_prompt_cache_key(cls, str_key: str) -> str:
        """
        Fits a caller's cache key within OpenAI's 64-character limit.

        A longer key is replaced by its SHA-256 hex digest, which is exactly
        64 characters and deterministic, so requests sharing a long key still
        share a cache route.

        Args:
            str_key: The caller's AIPromptCacheHint.key.

        Returns:
            The key unchanged when it fits, otherwise its SHA-256 hex digest.
        """
        if len(str_key) <= cls.MAX_PROMPT_CACHE_KEY_CHARS:
            # Early return with a key that already fits.
            return str_key
        # Normal return with the fixed-length digest.
        return hashlib.sha256(str_key.encode("utf-8")).hexdigest()

    def _build_prompt_cache_kwargs(
        self, prompt_cache: AIPromptCacheHint | None
    ) -> dict[str, Any]:
        """
        Maps a prompt cache hint to OpenAI request fields.

        OpenAI caches long prefixes on its own, so the hint only adds
        prompt_cache_key (routes requests sharing a prefix to the same cache)
        and, for EXTENDED retention on models that offer it, 24-hour
        retention. Engines whose capabilities do not declare hint support
        (OpenAI-compatible vendors) send nothing, since those servers may
        reject the fields. Fields the installed SDK does not accept are
        dropped as well.

        Args:
            prompt_cache: Optional caller cache hint.

        Returns:
            Request kwargs to merge; empty when there is nothing to send.
        """
        if (
            prompt_cache is None
            or not self.capabilities.supports_prompt_cache_hint
            or not self._targets_openai_api()
        ):
            # Early return because caching was not requested, is not
            # supported, or a base_url override points at a gateway that may
            # reject the fields.
            return {}
        dict_kwargs: dict[str, Any] = {}
        if prompt_cache.key:
            dict_kwargs["prompt_cache_key"] = self._fit_prompt_cache_key(
                prompt_cache.key
            )
        # Dated snapshots (gpt-4.1-2025-04-14) share their family's retention.
        str_base_model: str = re.sub(
            r"-\d{4}-\d{2}-\d{2}$", "", self.completions_model.strip().lower()
        )
        if (
            prompt_cache.retention is AIPromptCacheRetention.EXTENDED
            and str_base_model in self.SET_PROMPT_CACHE_24H_MODELS
        ):
            dict_kwargs["prompt_cache_retention"] = "24h"
        set_known: frozenset[str] | None = self._known_provider_option_keys()
        if set_known is not None:
            # An older SDK raises TypeError on keyword arguments it predates,
            # which would turn a cost-only hint into a failed request.
            dict_kwargs = {
                str_key: value
                for str_key, value in dict_kwargs.items()
                if str_key in set_known
            }
        # Normal return with the cache fields this model and SDK accept.
        return dict_kwargs

    @staticmethod
    def _extract_openai_cached_tokens(completion: Any) -> int | None:
        """
        Returns provider-reported cached prompt token counts from one OpenAI response.

        OpenAI reports prompt-cache reads in `usage.prompt_tokens_details.cached_tokens`;
        they are a subset of `usage.prompt_tokens`.

        Args:
            completion: OpenAI SDK response object returned by `chat.completions.create`.

        Returns:
            Provider-reported cached prompt token count when available, otherwise None.
        """
        try:
            if completion.usage is None:
                # Early return because the provider response did not include usage metadata.
                return None
            details: Any = getattr(completion.usage, "prompt_tokens_details", None)
            if details is None:
                # Early return because the SDK response did not include cache details.
                return None
            # Normal return with provider-reported cached prompt token usage.
            return getattr(details, "cached_tokens", None)
        except AttributeError:
            # Early return because the SDK response did not expose usage metadata as expected.
            return None

    def _request_usage(self, response: Any) -> AiApiProviderRequestUsage:
        """The tokens one response reported, for pricing that request alone."""
        # Normal return with the response's own counts.
        return AiApiProviderRequestUsage(
            provider_prompt_tokens=self._extract_openai_prompt_tokens(response),
            provider_completion_tokens=self._extract_openai_completion_tokens(response),
            provider_cached_input_tokens=self._extract_openai_cached_tokens(response),
            provider_cache_write_30m_tokens=self._extract_openai_cache_write_tokens(
                response
            ),
        )

    @staticmethod
    def _extract_openai_cache_write_tokens(completion: Any) -> int | None:
        """
        Returns how many prompt tokens one OpenAI response wrote to the cache.

        Models from GPT-5.6 on bill these above the input rate and report them
        in `usage.prompt_tokens_details.cache_write_tokens`, a subset of
        `usage.prompt_tokens`. Chat Completions offers the 30-minute lifetime
        only.

        Args:
            completion: OpenAI SDK response object or final stream chunk.

        Returns:
            The cache-write token count, or None when it was not reported.
        """
        details: Any = getattr(
            getattr(completion, "usage", None), "prompt_tokens_details", None
        )
        value: Any = getattr(details, "cache_write_tokens", None)
        # Normal return: earlier models and compatible servers report none.
        return value if isinstance(value, int) else None

    @staticmethod
    def _sum_optional_ints(
        int_left: int | None,
        int_right: int | None,
    ) -> int | None:
        """
        Sums two optional integers while preserving None when both values are absent.

        Args:
            int_left: Existing optional integer accumulator.
            int_right: Optional integer value to add.

        Returns:
            Summed integer when either value is present, otherwise None.
        """
        if int_left is None and int_right is None:
            # Early return because neither side supplied a value to sum.
            return None
        # Normal return with the summed optional integer value.
        return (int_left or 0) + (int_right or 0)
