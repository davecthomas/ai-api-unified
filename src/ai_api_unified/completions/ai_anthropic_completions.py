# ai_anthropic_completions.py

"""
Anthropic Claude completions via the native Anthropic API (api.anthropic.com).

This engine targets the Messages API (`client.messages`) using the official
`anthropic` SDK and ANTHROPIC_API_KEY authentication. It is registered as the
`claude` completions engine. Claude models remain reachable through Amazon
Bedrock via the `anthropic` engine; the two differ only in configuration
(native API key vs AWS credentials) and expose the same caller-facing API.

Structured output uses the Messages API `output_config` JSON-schema format,
which constrains the response to the supplied schema on all current Claude
models (including models whose always-on thinking is incompatible with forced
tool choice). Token counting uses the provider-side
`client.messages.count_tokens` endpoint.
"""

from __future__ import annotations

import base64
import json
import logging
from collections.abc import Callable, Iterator
from decimal import Decimal
from types import SimpleNamespace
from typing import Any, ClassVar, Type

from anthropic import APIConnectionError, APIStatusError, APITimeoutError
from pydantic import ValidationError

from ..ai_anthropic_base import AIAnthropicBase
from ..ai_completions_exceptions import StructuredOutputValidationError
from ..ai_base import (
    register_stream_closer,
    stream_caller_left,
    stream_interrupter,
    AI_TOOL_CHOICE_ANY,
    AIBaseCompletions,
    AiApiObservedCompletionsResultModel,
    provider_reported_kwargs,
    AIBatchItemStatus,
    AIBatchJob,
    AIBatchRequestItem,
    AIBatchResultItem,
    AIBatchStatus,
    AIConversationStreamEvent,
    AIFinishReason,
    TEMPERATURE_REASON_API_VERSION,
    AIStructuredOutputResult,
    AIStructuredPrompt,
    AICompletionsCapabilitiesBase,
    AICompletionsPromptParamsBase,
    AIPromptCacheHint,
    AIPromptCacheRetention,
    AITokenUsage,
    AITool,
    AIToolCall,
    AITurnResult,
    RETRY_POLICY_NONE,
    SupportedDataType,
)
from ..builtin_tools import (
    AIBuiltinToolKind,
    AIBuiltinToolReport,
    builtin_tools_for_call,
    uses_metadata,
)
from .ai_anthropic_tools import AIToolAdapterAnthropic
from .ai_tool_adapter import AIToolRequest
from .claude_refusals import (
    has_output,
    is_unbilled_refusal,
    stream_event_has_output,
)
from ..thinking import (
    CLAUDE_CLASS_ALWAYS_ON,
    THINKING_REASON_FORCED_TOOL_CHOICE,
    THINKING_TEXT_REQUESTED,
    THINKING_REASON_NO_CONTROL,
    AIThinkingLevel,
    claude_thinking_capabilities,
    claude_thinking_class,
    claude_thinking_request_fields,
)
from ..ai_provider_exceptions import (
    AiFallbackReason,
    AiProviderRefusalError,
    AiProviderRequestError,
    classify_fallback_reason_by_status,
    classify_transport_fallback_reason,
)
from ..util.claude_output_schema import build_claude_output_schema
from ..util.sdk_http import TUPLE_HTTP_TIMEOUT_ERRORS, TUPLE_HTTP_TRANSPORT_ERRORS
from ..middleware.request_cost import note_billed_answers, resumed_turn_scope
from ..middleware.observability_runtime import (
    AiApiCallResultSummaryModel,
    ObservabilityMetadataValue,
)
from ..middleware.stream_usage_estimate import StreamCharCounts, request_char_count
from ..engine_models import (
    DEFAULT_CLAUDE_COMPLETIONS_MODEL,
    TUPLE_CLAUDE_COMPLETIONS_MODELS,
)
from ..pricing.pricing_registry import (
    PROVIDER_ANTHROPIC,
    enforce_model_lifecycle,
    get_model_pricing,
)

_LOGGER: logging.Logger = logging.getLogger(__name__)

# Lowercase fragments of the 400 invalid_request_error messages Anthropic
# sends when the account cannot pay: a low credit balance, and a reached
# workspace or organization spend cap ("You have reached your specified
# workspace API usage limits. You will regain access on ...").
TUPLE_ANTHROPIC_QUOTA_HINTS: tuple[str, ...] = (
    "credit balance",
    "usage limits",
)


class AICompletionsCapabilitiesAnthropic(AICompletionsCapabilitiesBase):
    """Anthropic-specific completions capabilities.

    Based on https://platform.claude.com/docs/en/about-claude/models/overview
    (current model lineup, context windows, and feature support).
    """

    # Context window sizes (max input tokens each model can handle).
    DICT_ANTHROPIC_CONTEXT_WINDOWS: ClassVar[dict[str, int]] = {
        "claude-opus-5-6": 1_000_000,
        "claude-sonnet-5-6": 1_000_000,
        "claude-fable-5-2": 1_000_000,
        "claude-sonnet-5-5": 1_000_000,
        "claude-haiku-5-5": 1_000_000,
        "claude-fable-5-1": 1_000_000,
        "claude-opus-5-5": 1_000_000,
        "claude-fable-5": 1_000_000,
        "claude-opus-5": 1_000_000,
        "claude-sonnet-5": 1_000_000,
        "claude-opus-4-8": 1_000_000,
        "claude-opus-4-7": 1_000_000,
        "claude-opus-4-6": 1_000_000,
        "claude-sonnet-4-6": 1_000_000,
        "claude-haiku-4-5": 200_000,
    }

    # Conservative context window for models absent from the lookup table.
    DEFAULT_CONTEXT_WINDOW_LENGTH: ClassVar[int] = 200_000

    @classmethod
    def for_model(cls, model_name: str) -> "AICompletionsCapabilitiesAnthropic":
        """Create capabilities instance for the requested Claude model.

        Every current Claude model streams via the Messages API, counts input
        tokens via the provider-side count_tokens endpoint, accepts image
        inputs, and supports reasoning (adaptive or extended thinking).
        """
        normalized_name: str = model_name.strip().lower()
        # Normal return with per-model context window and registry pricing.
        return cls(
            context_window_length=cls.DICT_ANTHROPIC_CONTEXT_WINDOWS.get(
                normalized_name, cls.DEFAULT_CONTEXT_WINDOW_LENGTH
            ),
            reasoning=True,
            supported_data_types=[SupportedDataType.TEXT, SupportedDataType.IMAGE],
            supports_streaming=True,
            supports_token_counting=True,
            supports_batch=True,
            supports_tool_use=True,
            # The built-in tools of the Messages API; see
            # ai_anthropic_tools.py.
            **AIToolAdapterAnthropic.capability_fields(normalized_name),
            supports_structured_output=True,
            supports_async=True,
            supports_prompt_cache_hint=True,
            pricing=get_model_pricing(PROVIDER_ANTHROPIC, normalized_name),
            thinking=claude_thinking_capabilities(normalized_name),
        )


class AiAnthropicCompletions(AIAnthropicBase, AIBaseCompletions):
    """
    Completion client for the native Anthropic API via the Messages API,
    with structured-output prompts, streaming, and token counting.
    """

    DEFAULT_COMPLETIONS_MODEL: ClassVar[str] = DEFAULT_CLAUDE_COMPLETIONS_MODEL
    # Models that reject a forced tool_choice ({"type": "tool"} or "any")
    # with a 400; tool use must run with tool_choice auto on these.
    SET_MODELS_WITHOUT_FORCED_TOOL_CHOICE: ClassVar[frozenset[str]] = frozenset(
        {
            "claude-fable-5-2",
            "claude-fable-5-1",
            "claude-opus-5-6",
            "claude-opus-5-5",
            "claude-sonnet-5-6",
            "claude-sonnet-5-5",
        }
    )
    # The Messages API requires max_tokens on every request. Non-streaming
    # requests stay under SDK HTTP-timeout guards at this size.
    SEND_PROMPT_MAX_TOKENS: ClassVar[int] = 16_000
    # Streaming has no timeout concern; give the model room.
    STREAMING_MAX_TOKENS: ClassVar[int] = 64_000
    TUPLE_NATIVE_THINKING_OPTION_PATHS: ClassVar[tuple[tuple[str, ...], ...]] = (
        ("thinking",),
        ("output_config", "effort"),
    )

    def _thinking_request_kwargs(
        self,
        other_params: AICompletionsPromptParamsBase | None = None,
        *,
        max_tokens: int,
        tool_choice: str | None = None,
    ) -> dict[str, Any]:
        """
        The Messages API fields (`thinking`, `output_config.effort`) that
        apply this call's thinking level on the configured model.

        A forced tool_choice turns thinking off on models that allow it,
        since the API rejects the pair; the override is recorded. Merged
        before provider_options, so a caller's native `thinking` wins.

        Args:
            other_params: The call's prompt parameters, if any.
            max_tokens: The request's max_tokens, bounding a budget.
            tool_choice: A forced tool name, if any.

        Returns:
            Fields to merge into the request; empty when nothing applies.
        """
        resolution = self._thinking_for_call(other_params)
        level: AIThinkingLevel | None = resolution.applied
        if level is None:
            # Early return: the model exposes no thinking control.
            return {}
        thinking_caps = getattr(self.capabilities, "thinking", None)
        if (
            tool_choice is not None
            and level is not AIThinkingLevel.OFF
            and thinking_caps is not None
            and not thinking_caps.always_on
        ):
            level = AIThinkingLevel.OFF
            self._thinking_applied_override(level, THINKING_REASON_FORCED_TOOL_CHOICE)
        dict_fields, str_reason = claude_thinking_request_fields(
            self.completions_model, level, max_tokens=max_tokens
        )
        if str_reason is not None:
            self._thinking_applied_override(
                (
                    None
                    if str_reason == THINKING_REASON_NO_CONTROL
                    else AIThinkingLevel.OFF
                ),
                str_reason,
            )
        # Normal return with the provider fields for the level.
        return dict_fields

    # Anthropic rejects images above 5MB per image, below the library-wide
    # 20MB attachment cap, so this engine enforces the tighter limit locally.
    # The limit applies to the base64-encoded image, a third larger than its
    # bytes, so a raw image over about 3.75MB is refused.
    MAX_IMAGE_BYTES_ANTHROPIC: ClassVar[int] = 5_000_000
    STOP_REASON_REFUSAL: ClassVar[str] = "refusal"

    @staticmethod
    def _base64_length(int_bytes: int) -> int:
        """The length of `int_bytes` bytes once base64-encoded."""
        # Normal return with the padded encoded length.
        return 4 * ((int_bytes + 2) // 3)

    # Claude Opus 5.6 and Sonnet 5.6 stop here, on a 200, when the output never
    # matched the call's schema (structured output or a strict tool).
    STOP_REASON_SCHEMA_FAILED: ClassVar[str] = "schema_enforcement_failed"
    STOP_REASON_MAX_TOKENS: ClassVar[str] = "max_tokens"
    STOP_REASON_TOOL_USE: ClassVar[str] = "tool_use"
    # Above this response budget, non-streaming Messages requests risk the
    # SDK's long-request guard, so structured calls stream and accumulate
    # internally; the caller still sees one blocking call.
    NONSTREAMING_MAX_TOKENS_THRESHOLD: ClassVar[int] = 16_000
    DICT_FINISH_REASON_MAP: ClassVar[dict[str, AIFinishReason]] = {
        "end_turn": AIFinishReason.COMPLETE,
        "stop_sequence": AIFinishReason.COMPLETE,
        # A long built-in tool turn the API paused; the engine resumes it
        # (see _resume_request_kwargs) and reports PAUSED only when its
        # resumes run out.
        "pause_turn": AIFinishReason.PAUSED,
        "max_tokens": AIFinishReason.LENGTH,
        # The turn ran out of context window: cut off, as on max_tokens.
        "model_context_window_exceeded": AIFinishReason.LENGTH,
        "tool_use": AIFinishReason.TOOL_USE,
        "refusal": AIFinishReason.REFUSAL,
    }
    # Stop reasons that cut a turn off mid-output.
    FROZENSET_CUT_OFF_STOP_REASONS: ClassVar[frozenset[str]] = frozenset(
        {"max_tokens", "model_context_window_exceeded"}
    )
    # The Messages API's tool shapes and its catalog of built-in tools.
    TOOL_ADAPTER: ClassVar[type[AIToolAdapterAnthropic]] = AIToolAdapterAnthropic
    # Where a replayed assistant turn keeps the sandbox it ran code in. The
    # library takes it off before the request; see _split_container.
    MESSAGE_KEY_CONTAINER: ClassVar[str] = "container_id"
    # True when requests go to Anthropic's own API host; set in __init__.
    _bool_anthropic_host: bool = False
    # Most times one turn is resumed after the API pauses it (pause_turn).
    INT_MAX_PAUSE_RESUMES: ClassVar[int] = 5

    def __init__(self, model: str = "", **kwargs: Any):
        """
        Initializes the AiAnthropicCompletions class, setting the model and
        related configuration.

        Args:
            model: The Claude model to use; falls back to COMPLETIONS_MODEL_NAME.
        """
        AIAnthropicBase.__init__(self, **kwargs)
        raw_model: str = model or self.env.get_setting(
            "COMPLETIONS_MODEL_NAME", self.DEFAULT_COMPLETIONS_MODEL
        )
        # Normalize once so lifecycle, context, and pricing lookups agree.
        self.completions_model: str = raw_model.strip().lower()
        AIBaseCompletions.__init__(self, model=self.completions_model, **kwargs)
        self.model = self.completions_model
        enforce_model_lifecycle(PROVIDER_ANTHROPIC, self.completions_model)
        self._capabilities: AICompletionsCapabilitiesAnthropic = (
            AICompletionsCapabilitiesAnthropic.for_model(self.completions_model)
        )
        self._bool_anthropic_host = self._targets_anthropic_api()
        if not self._bool_anthropic_host:
            # A gateway or proxy may reject cache_control fields it does not
            # know, so the hint is off for any host but Anthropic's own. The
            # built-in tools are Anthropic's API's, so they are too.
            self._capabilities = self._capabilities.model_copy(
                update={
                    "supports_prompt_cache_hint": False,
                    "builtin_tools": (),
                    "builtin_tool_specs": {},
                    "supports_native_builtin_tools": False,
                }
            )

    def _targets_anthropic_api(self) -> bool:
        """
        Reports whether requests go to Anthropic's own API host.

        A base_url override can point this engine at a gateway or proxy that
        rejects request fields it does not know, such as cache_control.

        Returns:
            True when base_url's host is api.anthropic.com.
        """
        # Normal return with the host check.
        return AIToolAdapterAnthropic.runs_on_host(getattr(self, "base_url", None))

    def _usable_prompt_cache(
        self, prompt_cache: AIPromptCacheHint | None
    ) -> AIPromptCacheHint | None:
        """
        Returns the hint when this engine can honor it, otherwise None.

        Args:
            prompt_cache: Optional caller cache hint.

        Returns:
            The hint, or None when capabilities do not support it (for
            example behind a base_url gateway).
        """
        if not self.capabilities.supports_prompt_cache_hint:
            # Early return: the hint is ignored here.
            return None
        # Normal return with the caller's hint.
        return prompt_cache

    def _resolve_prompt_cache_hint(  # type: ignore[override]
        self, other_params: AICompletionsPromptParamsBase | None
    ) -> AIPromptCacheHint | None:
        """Resolves other_params.prompt_cache, dropped when unusable here."""
        # Normal return with the gated hint.
        return self._usable_prompt_cache(
            AIBaseCompletions._resolve_prompt_cache_hint(other_params)
        )

    @property
    def capabilities(self) -> AICompletionsCapabilitiesAnthropic:
        """
        Return the resolved capabilities for the current Claude model, less
        the built-in tools the client's policy denies.
        """
        if not self._bool_anthropic_host:
            # Early return: no built-in tools off Anthropic's own host.
            return self._capabilities
        # Normal return, filtered on each read: the factory can set the
        # policy after the client is built.
        return self._capabilities.model_copy(update=self._builtin_tool_capabilities())

    @property
    def list_model_names(self) -> list[str]:
        # Normal return with the engine's catalog.
        return list(TUPLE_CLAUDE_COMPLETIONS_MODELS)

    @property
    def max_context_tokens(self) -> int:
        """
        Look up the Claude context window for the current model_name.
        Falls back to 0 if unknown (i.e. no guard will occur).
        """
        return AICompletionsCapabilitiesAnthropic.DICT_ANTHROPIC_CONTEXT_WINDOWS.get(
            self.completions_model, 0
        )

    @staticmethod
    def _build_cache_control(prompt_cache: AIPromptCacheHint) -> dict[str, str]:
        """
        Maps a prompt cache hint to a Messages API cache_control object.

        Args:
            prompt_cache: The caller's cache hint.

        Returns:
            An ephemeral cache_control dict; EXTENDED retention adds the 1-hour TTL.
        """
        dict_cache_control: dict[str, str] = {"type": "ephemeral"}
        if prompt_cache.retention is AIPromptCacheRetention.EXTENDED:
            dict_cache_control["ttl"] = "1h"
        # Normal return with the provider cache_control object.
        return dict_cache_control

    @classmethod
    def _defer_to_caller_breakpoints(
        cls,
        prompt_cache: AIPromptCacheHint | None,
        messages: list[Any] | None,
        dict_merge_options: dict[str, Any],
    ) -> AIPromptCacheHint | None:
        """
        Drops the hint when the caller already placed cache breakpoints.

        A caller who marks cache_control in messages or provider_options is
        managing caching directly. Adding the hint's breakpoints on top can
        exceed the API's limit of 4 per request, or put a 5-minute breakpoint
        before a 1-hour one (longer TTLs must come first). Either returns a
        400, which a cost-only hint must never cause.

        Args:
            prompt_cache: Optional caller cache hint.
            messages: Caller-supplied message history.
            dict_merge_options: Caller provider_options.

        Returns:
            The hint unchanged, or None when caller breakpoints are present.
        """
        if (
            prompt_cache is None
            or cls._count_cache_breakpoints(messages or [], dict_merge_options) == 0
        ):
            # Early return: nothing to defer to.
            return prompt_cache
        # Normal return: the caller's own breakpoints take precedence.
        return None

    @staticmethod
    def _has_cache_control(block: Any) -> bool:
        """
        Reports whether one request block carries a cache_control marker.

        Args:
            block: A dict (caller-built) or SDK object (replayed raw_content).

        Returns:
            True for a dict with a truthy cache_control, or an SDK object whose
            cache_control is a dict or an ephemeral CacheControl model.
        """
        if isinstance(block, dict):
            # Early return for caller-built blocks.
            return bool(block.get("cache_control"))
        marker: Any = getattr(block, "cache_control", None)
        # Normal return for SDK objects.
        return isinstance(marker, dict) or getattr(marker, "type", None) == "ephemeral"

    @staticmethod
    def _block_field(block: Any, str_field: str) -> Any:
        """Reads one field from a dict block or an SDK object block."""
        if isinstance(block, dict):
            # Early return for caller-built blocks.
            return block.get(str_field)
        # Normal return for SDK objects.
        return getattr(block, str_field, None)

    @classmethod
    def _content_blocks(cls, container: Any) -> list[Any]:
        """Returns a message's or tool_result's content as a block list."""
        content: Any = cls._block_field(container, "content")
        # Normal return: string content holds no blocks.
        return content if isinstance(content, list) else []

    @classmethod
    def _count_cache_breakpoints(
        cls,
        messages: list[Any],
        dict_merge_options: dict[str, Any],
    ) -> int:
        """
        Counts cache_control markers where the Messages API accepts them.

        Looks only at the positions a breakpoint can occupy: each message, its
        content blocks, and the content blocks nested in a tool_result; plus
        the system and tools blocks, a messages override, and top-level
        cache_control in provider_options. It never descends into tool_use
        inputs, where a key named cache_control is user data rather than a
        breakpoint, so the scan stays linear in the number of blocks.

        Args:
            messages: Caller-supplied message history.
            dict_merge_options: Caller provider_options merged into the request.

        Returns:
            Number of breakpoints found.
        """
        int_count: int = 0
        list_messages: list[Any] = list(messages)
        if isinstance(dict_merge_options.get("messages"), list):
            list_messages += dict_merge_options["messages"]
        # Loop over each message, its content blocks, and tool_result content.
        for message in list_messages:
            int_count += int(cls._has_cache_control(message))
            for block in cls._content_blocks(message):
                int_count += int(cls._has_cache_control(block))
                if cls._block_field(block, "type") == "tool_result":
                    int_count += sum(
                        int(cls._has_cache_control(inner))
                        for inner in cls._content_blocks(block)
                    )
        int_count += int(bool(dict_merge_options.get("cache_control")))
        # Loop over the provider_options fields that hold block lists.
        for str_key in ("system", "tools"):
            value: Any = dict_merge_options.get(str_key)
            if isinstance(value, list):
                int_count += sum(int(cls._has_cache_control(block)) for block in value)
        # Normal return with the total breakpoint count.
        return int_count

    @classmethod
    def _build_system_param(
        cls,
        system_prompt: str,
        prompt_cache: AIPromptCacheHint | None,
    ) -> str | list[dict[str, Any]]:
        """
        Builds the Messages API system field, with a cache breakpoint when asked.

        Tools render before system, so a breakpoint on the system block caches
        the tool definitions too.

        Args:
            system_prompt: Effective system prompt for the request.
            prompt_cache: Optional caller cache hint.

        Returns:
            The plain system string when no hint is set (the historical shape)
            or the prompt is blank, otherwise one text block carrying
            cache_control. The Messages API rejects an empty text block, so a
            blank prompt stays a string rather than turning a cost-only hint
            into a 400.
        """
        if prompt_cache is None or not system_prompt.strip():
            # Early return with the unchanged string form.
            return system_prompt
        # Normal return with a cacheable system text block.
        return [
            {
                "type": "text",
                "text": system_prompt,
                "cache_control": cls._build_cache_control(prompt_cache),
            }
        ]

    def _build_user_message_content(
        self,
        prompt: str,
        other_params: AICompletionsPromptParamsBase | None,
    ) -> str | list[dict[str, Any]]:
        """
        Construct Messages API user content that supports image inputs.
        Returns a plain string for text-only prompts.
        """
        if other_params is None or not other_params.has_included_media:
            return prompt

        # Anthropic recommends placing media blocks before the text block.
        content_parts: list[dict[str, Any]] = []
        for (
            index,
            media_type,
            media_bytes,
            mime_type,
        ) in other_params.iter_included_media():
            if media_type is not SupportedDataType.IMAGE:
                continue
            if self._base64_length(len(media_bytes)) > self.MAX_IMAGE_BYTES_ANTHROPIC:
                raise ValueError(
                    f"Image attachment {index} exceeds Anthropic's per-image "
                    f"limit of {self.MAX_IMAGE_BYTES_ANTHROPIC} bytes, which "
                    "applies to the base64-encoded image."
                )
            encoded_bytes: str = base64.b64encode(media_bytes).decode("ascii")
            content_parts.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": mime_type,
                        "data": encoded_bytes,
                    },
                }
            )

        if not content_parts:
            return prompt
        content_parts.append({"type": "text", "text": prompt})
        return content_parts

    @staticmethod
    def _extract_response_text(response: Any) -> str:
        """Join the text blocks of a Messages API response, skipping thinking."""
        list_text_parts: list[str] = []
        for block in getattr(response, "content", None) or []:
            if getattr(block, "type", "") == "text":
                list_text_parts.append(getattr(block, "text", "") or "")
        return "".join(list_text_parts)

    @staticmethod
    def _fold_anthropic_prompt_tokens(
        int_input_tokens: int | None,
        int_cached_tokens: int | None,
    ) -> tuple[int | None, int | None, int | None]:
        """Normalize Anthropic input/cache counts to the library's convention.

        Anthropic reports `input_tokens` exclusive of cache reads, with
        `cache_read_input_tokens` billed separately. The library convention is
        that prompt tokens include the cached subset, so this folds cache reads
        into the prompt count and returns (prompt, total_prompt_component,
        cached) where prompt is the combined billable input.
        """
        if int_input_tokens is None and int_cached_tokens is None:
            return None, None, None
        int_prompt_tokens: int = (int_input_tokens or 0) + (int_cached_tokens or 0)
        return int_prompt_tokens, int_prompt_tokens, int_cached_tokens

    @staticmethod
    def _cache_write_kwargs(response: Any) -> dict[str, int | None]:
        """Return the cache-write result-summary kwargs for one Messages result.

        Keeps the per-call-site wiring to a single splat so every observability
        result model reports cache writes the same way.
        """
        int_5m, int_1h = AiAnthropicCompletions._extract_anthropic_cache_write_tokens(
            response
        )
        # Normal return with the result-summary cache-write fields.
        return {
            "provider_cache_write_5m_tokens": int_5m,
            "provider_cache_write_1h_tokens": int_1h,
        }

    @staticmethod
    def _extract_anthropic_cache_write_tokens(
        response: Any,
    ) -> tuple[int | None, int | None]:
        """Return (5m, 1h) cache-write token counts from a Messages result.

        Anthropic bills cache writes at a premium over base input, priced per
        cache lifetime, and reports the per-TTL split on `usage.cache_creation`.
        Cache writes are counted separately from `input_tokens`, so unlike cache
        reads these are NOT a subset of the prompt count.

        Falls back to attributing the aggregate `cache_creation_input_tokens` to
        the 5-minute tier when the per-TTL breakdown is absent, since that is the
        default TTL and the older SDK shape reported only the aggregate.
        """
        usage = getattr(response, "usage", None)
        if usage is None:
            # Early return because the response carried no usage block.
            return None, None

        def _as_count(value: Any) -> int | None:
            # Non-integer values (absent fields, SDK sentinels, test doubles)
            # are treated as unreported rather than fed into arithmetic.
            return value if isinstance(value, int) else None

        int_aggregate: int | None = _as_count(
            getattr(usage, "cache_creation_input_tokens", None)
        )
        cache_creation = getattr(usage, "cache_creation", None)
        if cache_creation is not None:
            int_5m: int | None = _as_count(
                getattr(cache_creation, "ephemeral_5m_input_tokens", None)
            )
            int_1h: int | None = _as_count(
                getattr(cache_creation, "ephemeral_1h_input_tokens", None)
            )
            if int_5m is not None or int_1h is not None:
                # Reconcile against the aggregate: if the provider adds a TTL
                # tier this code does not know, its tokens appear in the
                # aggregate but not the split and would otherwise bill as free.
                # Attribute any remainder to the 5-minute tier — the lowest
                # write premium — so unknown-tier writes under-report rather
                # than vanish.
                int_split_sum: int = (int_5m or 0) + (int_1h or 0)
                if int_aggregate is not None and int_aggregate > int_split_sum:
                    int_5m = (int_5m or 0) + (int_aggregate - int_split_sum)
                # Normal return with the provider's per-TTL breakdown.
                return int_5m, int_1h
        if int_aggregate is None:
            # Early return because no cache-write usage was reported.
            return None, None
        # Normal return attributing the aggregate to the default 5-minute TTL.
        return int_aggregate, None

    @staticmethod
    def _extract_anthropic_usage(
        response: Any,
    ) -> tuple[int | None, int | None, int | None, int | None]:
        """Return (prompt, output, total, cached) token counts from a Messages result.

        `prompt` folds any cache reads into the input count so cached is a
        subset of it, matching the library-wide convention.
        """
        usage = getattr(response, "usage", None)
        if usage is None:
            return None, None, None, None
        int_input_tokens: int | None = getattr(usage, "input_tokens", None)
        int_output_tokens: int | None = getattr(usage, "output_tokens", None)
        int_cached_tokens: int | None = getattr(usage, "cache_read_input_tokens", None)
        int_prompt_tokens, _, _ = AiAnthropicCompletions._fold_anthropic_prompt_tokens(
            int_input_tokens, int_cached_tokens
        )
        int_total_tokens: int | None = None
        if int_prompt_tokens is not None or int_output_tokens is not None:
            int_total_tokens = (int_prompt_tokens or 0) + (int_output_tokens or 0)
        return int_prompt_tokens, int_output_tokens, int_total_tokens, int_cached_tokens

    @staticmethod
    def _build_output_config_schema(
        response_model: Type[AIStructuredPrompt],
    ) -> dict[str, Any]:
        """
        Build a Messages API output_config JSON schema from a Pydantic model.
        """
        # Normal return with the schema in the form Claude accepts.
        return build_claude_output_schema(response_model.model_json_schema())

    # ── Shared helpers for conversation, structured output, and async ───────
    # provider_options splitting (reserved "retry_policy" key) lives on
    # AIBaseCompletions._split_provider_options, shared across engines.

    def _client_for_call(
        self,
        *,
        request_timeout_seconds: float | None = None,
        retry_policy_override: str | None = None,
    ) -> Any:
        """
        Returns the sync client, applying per-call timeout and retry options.

        Args:
            request_timeout_seconds: Optional per-call provider timeout.
            retry_policy_override: Optional per-call retry policy token.

        Returns:
            Anthropic client (possibly a with_options view of it).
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

    def _create_message(
        self, call_client: Any, dict_request_kwargs: dict[str, Any]
    ) -> Any:
        """Sends one Messages request and returns its Message, as messages.create does.

        Above NONSTREAMING_MAX_TOKENS_THRESHOLD the request streams and returns the final
        message: the SDK refuses a request without streaming whose output budget could take
        longer than 10 minutes, and the caller still sees one blocking call.
        """
        int_max_tokens: int = int(dict_request_kwargs.get("max_tokens") or 0)
        if int_max_tokens > self.NONSTREAMING_MAX_TOKENS_THRESHOLD:
            with call_client.messages.stream(**dict_request_kwargs) as stream:
                # Normal return with the streamed response's final message.
                return stream.get_final_message()
        # Normal return with the response of a request that needs no streaming.
        return call_client.messages.create(**dict_request_kwargs)

    async def _acreate_message(
        self, call_client: Any, dict_request_kwargs: dict[str, Any]
    ) -> Any:
        """The async form of _create_message, for an AsyncAnthropic client."""
        int_max_tokens: int = int(dict_request_kwargs.get("max_tokens") or 0)
        if int_max_tokens > self.NONSTREAMING_MAX_TOKENS_THRESHOLD:
            async with call_client.messages.stream(**dict_request_kwargs) as stream:
                # Normal return with the streamed response's final message.
                return await stream.get_final_message()
        # Normal return with the response of a request that needs no streaming.
        return await call_client.messages.create(**dict_request_kwargs)

    def _raise_request_error(self, exception: Exception) -> None:
        """
        Re-raises one Anthropic SDK transport error as the typed request error.

        Carries the HTTP status code (when available) so caller-owned backoff
        can classify 429/5xx/529 uniformly across engines. Non-transport
        exceptions propagate unchanged.

        Args:
            exception: Exception raised by the Anthropic SDK call.

        Raises:
            AiProviderRequestError: For SDK status, timeout, and connection errors.
        """
        if isinstance(exception, APIStatusError):
            raise AiProviderRequestError(
                f"Anthropic request failed with status "
                f"{exception.status_code}: {exception.message}",
                status_code=exception.status_code,
                provider_engine=self.PROVIDER_ENGINE_CLAUDE,
                fallback_reason=self._classify_fallback_reason(exception),
            ) from exception
        # The SDK wraps a transport error met while opening a request, but a
        # stream re-raises the HTTP package's own error met while reading
        # the body; both are the same transport failure.
        bool_timeout: bool = isinstance(
            exception, (APITimeoutError, *TUPLE_HTTP_TIMEOUT_ERRORS)
        )
        if bool_timeout or isinstance(
            exception, (APIConnectionError, *TUPLE_HTTP_TRANSPORT_ERRORS)
        ):
            raise AiProviderRequestError(
                f"Anthropic request failed before a status was available: "
                f"{type(exception).__name__}: {exception}",
                status_code=None,
                provider_engine=self.PROVIDER_ENGINE_CLAUDE,
                fallback_reason=classify_transport_fallback_reason(bool_timeout),
            ) from exception
        # Normal return so non-transport exceptions propagate unchanged.
        return None

    @staticmethod
    def _classify_fallback_reason(
        exception: APIStatusError,
    ) -> AiFallbackReason | None:
        """
        Maps one Anthropic status error to a fallback reason.

        Reads the error type and message from the response body, because
        Anthropic reports an exhausted credit balance and a reached workspace
        spend cap as a 400 invalid_request_error, which the status alone
        would read as a malformed request.

        Args:
            exception: Anthropic SDK status error.

        Returns:
            The fallback reason, or None when another model would not help.
        """
        dict_body: Any = getattr(exception, "body", None)
        dict_error: dict[str, Any] = (
            dict_body.get("error") or {} if isinstance(dict_body, dict) else {}
        )
        str_type: str = str(dict_error.get("type") or "")
        str_message: str = str(
            dict_error.get("message") or getattr(exception, "message", "") or ""
        ).lower()
        if str_type == "overloaded_error":
            # Early return: 529, the model is overloaded.
            return AiFallbackReason.UNAVAILABLE
        if str_type == "rate_limit_error":
            # Early return for a rate limit.
            return AiFallbackReason.RATE_LIMITED
        if str_type == "not_found_error":
            # Early return for an unknown model.
            return AiFallbackReason.MODEL_UNAVAILABLE
        if (
            exception.status_code == 400
            and str_type == "invalid_request_error"
            and any(hint in str_message for hint in TUPLE_ANTHROPIC_QUOTA_HINTS)
        ):
            # Early return: the low-credit or spend-cap 400. Anthropic's own
            # backoff cannot clear it, but another provider can serve.
            return AiFallbackReason.QUOTA_EXHAUSTED
        if str_type in ("authentication_error", "permission_error"):
            # Early return: a rejected key or a disabled organization.
            return AiFallbackReason.AUTH_REJECTED
        # Normal return with the status-only classification.
        return classify_fallback_reason_by_status(exception.status_code)

    @staticmethod
    def _serialize_content_block(block: Any) -> dict[str, Any]:
        """
        Serializes one Messages content block into a replayable dictionary.

        Uses the SDK model_dump when available; otherwise reconstructs the
        block from its typed attributes so raw_content stays replayable as the
        next assistant turn. Only the fields the API sent are kept: the SDK
        parses a block type it does not know (mcp_tool_use,
        advisor_tool_result) as a text block and adds that block's empty
        fields, which the API rejects when the turn is replayed.
        """
        model_dump = getattr(block, "model_dump", None)
        if callable(model_dump):
            try:
                dict_block: Any = model_dump(exclude_unset=True)
                if isinstance(dict_block, dict):
                    # Early return with the SDK-serialized block.
                    return dict_block
            except TypeError:
                # Fall through to attribute-based reconstruction (test doubles).
                pass
        str_block_type: str = str(getattr(block, "type", "") or "")
        if str_block_type == "text":
            return {"type": "text", "text": getattr(block, "text", "") or ""}
        if str_block_type == "tool_use":
            return {
                "type": "tool_use",
                "id": str(getattr(block, "id", "") or ""),
                "name": str(getattr(block, "name", "") or ""),
                "input": dict(getattr(block, "input", None) or {}),
            }
        if str_block_type == "thinking":
            return {
                "type": "thinking",
                "thinking": getattr(block, "thinking", "") or "",
                "signature": getattr(block, "signature", "") or "",
            }
        # Normal return with a minimal typed placeholder for unknown blocks.
        return {"type": str_block_type}

    @staticmethod
    def _build_provider_tools(list_tools: list[AITool]) -> list[dict[str, Any]]:
        """
        Maps provider-neutral AITool definitions onto Messages API tool dicts.
        """
        # Normal return with the Messages-shaped tool list.
        return AIToolAdapterAnthropic.caller_tools(list_tools)

    @staticmethod
    def _apply_tool_request(
        dict_request_kwargs: dict[str, Any], request: AIToolRequest
    ) -> None:
        """
        Adds what a call's built-in tools need beside their definitions: a
        request field the SDK method has no parameter for goes in
        `extra_body`, and beta flags join the `anthropic-beta` header.
        """
        if request.request_fields:
            dict_request_kwargs["extra_body"] = {
                **(dict_request_kwargs.get("extra_body") or {}),
                **request.request_fields,
            }
        if request.betas:
            dict_headers: dict[str, Any] = {}
            list_betas: list[str] = []
            # Loop over the caller's headers, taking out its beta flags;
            # header names are case-insensitive.
            for str_name, value in (
                dict_request_kwargs.get("extra_headers") or {}
            ).items():
                if str(str_name).lower() != "anthropic-beta":
                    dict_headers[str_name] = value
                    continue
                list_betas.extend(
                    str_flag.strip()
                    for str_flag in str(value or "").split(",")
                    if str_flag.strip()
                )
            # Loop over the tools' flags, adding each the caller did not set.
            for str_beta in request.betas:
                if str_beta not in list_betas:
                    list_betas.append(str_beta)
            dict_headers["anthropic-beta"] = ",".join(list_betas)
            dict_request_kwargs["extra_headers"] = dict_headers
        # Normal return after adding the fields.
        return None

    def _usage_from_tuple(
        self,
        tuple_usage: tuple[int | None, int | None, int | None, int | None],
        dict_cache_write: dict[str, int | None] | None = None,
    ) -> AITokenUsage:
        """
        Builds the provider-neutral usage model from the engine usage tuple.

        Args:
            tuple_usage: (prompt, output, total, cached) token counts.
            dict_cache_write: Optional result-summary-shaped cache-write kwargs
                (from _cache_write_kwargs) so turn results expose the same
                write counts the cost stream bills.
        """
        int_prompt_tokens, int_output_tokens, int_total_tokens, int_cached_tokens = (
            tuple_usage
        )
        dict_writes: dict[str, int | None] = dict_cache_write or {}
        # Normal return with the provider-neutral token usage model.
        return AITokenUsage(
            input_tokens=int_prompt_tokens,
            output_tokens=int_output_tokens,
            cached_input_tokens=int_cached_tokens,
            total_tokens=int_total_tokens,
            cache_write_5m_tokens=dict_writes.get("provider_cache_write_5m_tokens"),
            cache_write_1h_tokens=dict_writes.get("provider_cache_write_1h_tokens"),
        )

    def _build_turn_result(self, response: Any) -> AITurnResult:
        """
        Maps one Messages API response onto the provider-neutral AITurnResult.
        """
        list_text_parts: list[str] = []
        list_thinking_parts: list[str] = []
        list_tool_calls: list[AIToolCall] = []
        list_raw_blocks: list[dict[str, Any]] = []
        # A tool call for a built-in tool the caller runs is marked with its
        # kind, when the call offered that kind.
        set_offered_kinds: frozenset[str] = AIToolAdapterAnthropic.offered_kinds(
            builtin_tools_for_call()
        )
        # Loop over response blocks so text, tool calls, and raw replay content align.
        for block in getattr(response, "content", None) or []:
            list_raw_blocks.append(self._serialize_content_block(block))
            str_block_type: str = str(getattr(block, "type", "") or "")
            if str_block_type == "text":
                list_text_parts.append(getattr(block, "text", "") or "")
            elif str_block_type == "thinking":
                str_thinking: Any = getattr(block, "thinking", None)
                if isinstance(str_thinking, str) and str_thinking:
                    list_thinking_parts.append(str_thinking)
            elif str_block_type == "tool_use":
                str_tool_name: str = str(getattr(block, "name", "") or "")
                str_builtin_kind: str | None = (
                    AIToolAdapterAnthropic.builtin_kind_of_call(str_tool_name)
                )
                list_tool_calls.append(
                    AIToolCall(
                        id=str(getattr(block, "id", "") or ""),
                        name=str_tool_name,
                        input=dict(getattr(block, "input", None) or {}),
                        builtin_tool=(
                            str_builtin_kind
                            if str_builtin_kind in set_offered_kinds
                            else None
                        ),
                    )
                )
        str_stop_reason: str | None = getattr(response, "stop_reason", None)
        finish_reason: AIFinishReason = self._normalize_finish_reason(
            str(str_stop_reason) if str_stop_reason is not None else None,
            self.DICT_FINISH_REASON_MAP,
        )
        str_text: str = "".join(list_text_parts)
        str_thinking_text: str = "\n\n".join(list_thinking_parts)
        report: AIBuiltinToolReport = AIToolAdapterAnthropic.report(
            list_raw_blocks, offered_kinds=set_offered_kinds
        )
        turn: AITurnResult = AITurnResult(
            text=str_text if str_text else None,
            thinking_text=str_thinking_text or None,
            tool_calls=list_tool_calls,
            finish_reason=finish_reason,
            raw_content=list_raw_blocks,
            usage=self._usage_from_tuple(
                self._extract_anthropic_usage(response),
                dict_cache_write=self._cache_write_kwargs(response),
            ),
            builtin_tool_uses=report.uses,
            sources=report.sources,
            builtin_tool_calls=report.calls,
            container_id=self._container_id(response),
        )
        if self._is_unbilled_response(response):
            turn._billed_usage = AITokenUsage()
        # Normal return with the provider-neutral turn result.
        return turn

    @staticmethod
    def _container_id(response: Any) -> str | None:
        """The code execution sandbox a response ran in, when it used one."""
        str_id: Any = getattr(getattr(response, "container", None), "id", None)
        # Normal return with the id, or None.
        return str_id if isinstance(str_id, str) and str_id else None

    @classmethod
    def _split_container(
        cls, messages: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], str | None]:
        """
        Takes the sandbox id off a history's assistant turns; the API has no
        such message field.

        Returns:
            (the messages without it, the last assistant turn's id or None).
        """
        str_container_id: str | None = None
        list_messages: list[dict[str, Any]] = []
        # Loop over the history; a later assistant turn replaces the answer.
        for message in messages:
            if not isinstance(message, dict):
                list_messages.append(message)
                continue
            if message.get("role") == "assistant":
                str_container_id = message.get(cls.MESSAGE_KEY_CONTAINER)
            if cls.MESSAGE_KEY_CONTAINER in message:
                message = {
                    str_key: value
                    for str_key, value in message.items()
                    if str_key != cls.MESSAGE_KEY_CONTAINER
                }
            list_messages.append(message)
        # Normal return with the clean history and the sandbox to reuse.
        return list_messages, str_container_id

    @staticmethod
    def _resume_request_kwargs(
        dict_request_kwargs: dict[str, Any],
        turn: AITurnResult,
        str_container_id: str | None = None,
    ) -> dict[str, Any]:
        """
        The request that resumes a turn the API paused (pause_turn): the
        same request with the paused turn appended, unchanged, as an
        assistant message. The API continues from its last block.

        Args:
            dict_request_kwargs: The request the API paused.
            turn: The paused turn.
            str_container_id: The sandbox the turn ran code in. Sent back,
                because a resume without it starts in an empty one.
        """
        dict_resumed: dict[str, Any] = {
            **dict_request_kwargs,
            "messages": [
                *dict_request_kwargs["messages"],
                {"role": "assistant", "content": turn.raw_content},
            ],
        }
        if str_container_id is not None:
            dict_resumed["container"] = str_container_id
        # Normal return with the resuming request.
        return dict_resumed

    @classmethod
    def _should_resume(cls, list_turns: list[AITurnResult]) -> bool:
        """True while the last turn is paused and a resume is left."""
        # Normal return with the decision.
        return (
            list_turns[-1].finish_reason == AIFinishReason.PAUSED
            and len(list_turns) <= cls.INT_MAX_PAUSE_RESUMES
        )

    @staticmethod
    def _sum_usages(list_usages: list[AITokenUsage]) -> AITokenUsage:
        """Adds up usages; a count that none of them reports stays None."""
        dict_usage: dict[str, int] = {}
        # Loop over the counts each usage reports.
        for usage in list_usages:
            for str_field, value in usage.model_dump().items():
                if isinstance(value, int):
                    dict_usage[str_field] = dict_usage.get(str_field, 0) + value
        # Normal return with the total.
        return AITokenUsage(**dict_usage)

    @classmethod
    def _merge_resumed_turns(cls, list_turns: list[AITurnResult]) -> AITurnResult:
        """
        One turn from a paused turn and its resumes: their blocks in order,
        so the caller replays one assistant turn, with their text, tool
        calls, usage, built-in tool uses, and sources added up. The finish
        reason is the last one's.
        """
        if len(list_turns) == 1:
            # Early return: the turn was never paused.
            return list_turns[0]
        list_raw_blocks: list[Any] = []
        list_tool_calls: list[AIToolCall] = []
        # Loop over the turns, adding each to the whole.
        for turn in list_turns:
            list_raw_blocks.extend(turn.raw_content or [])
            list_tool_calls.extend(turn.tool_calls)
        # Read from all the blocks together: a pause can fall between a
        # tool's request and its result, which are one call.
        report: AIBuiltinToolReport = AIToolAdapterAnthropic.report(
            list_raw_blocks,
            offered_kinds=AIToolAdapterAnthropic.offered_kinds(
                builtin_tools_for_call()
            ),
        )
        str_text: str = "".join(turn.text or "" for turn in list_turns)
        str_thinking_text: str = "\n\n".join(
            turn.thinking_text for turn in list_turns if turn.thinking_text
        )
        merged: AITurnResult = list_turns[-1].model_copy(
            update={
                "text": str_text or None,
                "thinking_text": str_thinking_text or None,
                "tool_calls": list_tool_calls,
                "raw_content": list_raw_blocks,
                "usage": cls._sum_usages([turn.usage for turn in list_turns]),
                "builtin_tool_uses": report.uses,
                "sources": report.sources,
                "builtin_tool_calls": report.calls,
                "container_id": next(
                    (
                        turn.container_id
                        for turn in reversed(list_turns)
                        if turn.container_id
                    ),
                    None,
                ),
            }
        )
        # The paused calls are billed even when the last one is an unbilled
        # refusal.
        merged._billed_usage = cls._sum_usages(
            [turn._usage_to_bill() for turn in list_turns]
        )
        # Normal return with the merged turn.
        return merged

    def _build_structured_messages(
        self,
        *,
        prompt: str | None,
        messages: list[dict[str, Any]] | None,
    ) -> list[dict[str, Any]]:
        """
        Builds the Messages list for one structured-output call.

        Caller-managed messages are replayed first (for example a prior model
        output plus correction feedback); a supplied prompt is appended as the
        final user turn.
        """
        list_messages, _ = self._split_container(list(messages or []))
        if prompt is not None and prompt.strip():
            str_redacted_prompt: str = self.pii_middleware.process_input(prompt)
            list_messages.append({"role": "user", "content": str_redacted_prompt})
        # Normal return with the combined message list.
        return list_messages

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
        Sends a prompt to the Anthropic Messages API and returns the text result.

        Args:
            prompt: The prompt string to send.
            system_prompt: Optional persistent instructions; maps to the
                Messages API system field and overrides
                other_params.system_prompt when both are supplied.
            max_response_tokens: Optional response token budget; maps to the
                Messages API max_tokens field (default SEND_PROMPT_MAX_TOKENS).
            request_timeout_seconds: Optional per-call timeout; maps to the
                Anthropic SDK request timeout.
            other_params: Optional provider-specific parameters (system prompt,
                image attachments).

        Returns:
            The completion result as a string.
        """
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty or None")
        prompt = self.pii_middleware.process_input(prompt)
        str_system_prompt: str = self._resolve_system_prompt(
            system_prompt,
            other_params,
            AICompletionsPromptParamsBase.DEFAULT_SYSTEM_PROMPT,
        )
        int_max_tokens: int = max_response_tokens or self.SEND_PROMPT_MAX_TOKENS
        call_client: Any = self._client_for_call(
            request_timeout_seconds=request_timeout_seconds
        )
        user_content = self._build_user_message_content(prompt, other_params)
        dict_input_metadata: dict[str, ObservabilityMetadataValue] = (
            self._build_completions_observability_input_metadata(
                prompt=prompt,
                system_prompt=str_system_prompt,
                other_params=other_params,
                response_mode=self.RESPONSE_MODE_TEXT,
                max_response_tokens=max_response_tokens,
            )
        )

        def _execute_text_prompt() -> AiApiObservedCompletionsResultModel[str]:
            try:
                response = self._create_message(
                    call_client,
                    dict(
                        model=self.completions_model,
                        max_tokens=int_max_tokens,
                        system=self._build_system_param(
                            str_system_prompt,
                            self._resolve_prompt_cache_hint(other_params),
                        ),
                        messages=[{"role": "user", "content": user_content}],
                        **self._thinking_request_kwargs(
                            other_params, max_tokens=int_max_tokens
                        ),
                    ),
                )
            except Exception as exception:
                self._raise_request_error(exception)
                raise
            str_stop_reason: str = str(getattr(response, "stop_reason", "") or "")
            if str_stop_reason == self.STOP_REASON_REFUSAL:
                # Safety classifiers return HTTP 200 with an empty or partial
                # body; surfacing that as a successful completion would be
                # indistinguishable from a real answer.
                raise self._refusal_error(response)
            raw_output_text: str = self._extract_response_text(response)
            if str_stop_reason == self.STOP_REASON_MAX_TOKENS:
                _LOGGER.warning(
                    "Anthropic response for model '%s' was truncated at the "
                    "%s-token max_tokens cap.",
                    self.completions_model,
                    int_max_tokens,
                )
            prompt_tokens, completion_tokens, total_tokens, cached_tokens = (
                self._extract_anthropic_usage(response)
            )
            # Normal return with the Messages text output and usage metadata.
            return AiApiObservedCompletionsResultModel(
                return_value=raw_output_text,
                raw_output_text=raw_output_text,
                finish_reason=str_stop_reason,
                provider_prompt_tokens=prompt_tokens,
                provider_completion_tokens=completion_tokens,
                provider_cached_input_tokens=cached_tokens,
                **self._cache_write_kwargs(response),
                provider_total_tokens=total_tokens,
                **provider_reported_kwargs(response),
            )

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
        # Normal return with sanitized Messages text after observability wrapping.
        return self.pii_middleware.process_output(observed_result.return_value)

    def strict_schema_prompt(
        self,
        prompt: str,
        response_model: Type[AIStructuredPrompt],
        max_response_tokens: int = AIBaseCompletions.STRUCTURED_DEFAULT_MAX_RESPONSE_TOKENS,
        *,
        other_params: AICompletionsPromptParamsBase | None = None,
    ) -> AIStructuredPrompt:
        """
        Generate structured output via the Messages API output_config JSON-schema
        format and parse the response into the specified Pydantic model.

        On models with always-on thinking (claude-fable-5, claude-fable-5-1,
        claude-fable-5-2, claude-opus-5-5), thinking tokens
        count against max_tokens; pass a max_response_tokens well above the
        2048 shared default there so the budget covers thinking plus the JSON
        body.

        Args:
            prompt: The prompt string to send.
            response_model: Pydantic model class the response is validated into.
            max_response_tokens: Maximum tokens for the response.
            other_params: Optional provider-specific parameters (system prompt,
                image attachments).

        Returns:
            Structured response as an instance of response_model.
        """
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty or None")
        if not issubclass(response_model, AIStructuredPrompt):
            raise ValueError("response_model must be a subclass of AIStructuredPrompt")
        self._validate_structured_max_response_tokens(
            provider_name=self.PROVIDER_VENDOR_ANTHROPIC,
            model_name=self.completions_model,
            max_response_tokens=max_response_tokens,
        )
        prompt = self.pii_middleware.process_input(prompt)
        system_prompt: str = (
            other_params.system_prompt
            if other_params is not None and other_params.system_prompt is not None
            else AICompletionsPromptParamsBase.DEFAULT_STRICT_SCHEMA_SYSTEM_PROMPT
        )
        user_content = self._build_user_message_content(prompt, other_params)
        dict_input_metadata: dict[str, ObservabilityMetadataValue] = (
            self._build_completions_observability_input_metadata(
                prompt=prompt,
                system_prompt=system_prompt,
                other_params=other_params,
                response_mode=self.RESPONSE_MODE_STRUCTURED,
                max_response_tokens=max_response_tokens,
            )
        )
        dict_output_config: dict[str, Any] = {
            "format": {
                "type": "json_schema",
                "schema": self._build_output_config_schema(response_model),
            }
        }
        dict_thinking_kwargs: dict[str, Any] = self._thinking_request_kwargs(
            other_params, max_tokens=max_response_tokens
        )
        dict_output_config.update(dict_thinking_kwargs.pop("output_config", {}))

        list_answers: list[Any] = []

        def _usage_of(response: Any) -> AITokenUsage:
            # Normal return with one response's usage, cache writes included.
            return self._usage_from_tuple(
                self._extract_anthropic_usage(response),
                dict_cache_write=self._cache_write_kwargs(response),
            )

        def _generate_structured() -> (
            AiApiObservedCompletionsResultModel[AIStructuredPrompt]
        ):
            response = self._create_message(
                self.client,
                dict(
                    model=self.completions_model,
                    max_tokens=max_response_tokens,
                    system=self._build_system_param(
                        system_prompt,
                        self._resolve_prompt_cache_hint(other_params),
                    ),
                    messages=[{"role": "user", "content": user_content}],
                    output_config=dict_output_config,
                    **dict_thinking_kwargs,
                ),
            )
            str_finish_reason: str = str(getattr(response, "stop_reason", "") or "")
            if not self._is_unbilled_response(response):
                list_answers.append(response)
            if str_finish_reason == self.STOP_REASON_REFUSAL:
                raise self._refusal_error(response)
            self._raise_if_schema_failed(str_finish_reason, _usage_of(response))
            raw_output_text: str = self._extract_response_text(response)
            if str_finish_reason == self.STOP_REASON_MAX_TOKENS:
                self._raise_structured_token_limit_error(
                    provider_name=self.PROVIDER_VENDOR_ANTHROPIC,
                    model_name=self.completions_model,
                    max_response_tokens=max_response_tokens,
                    finish_reason=str_finish_reason,
                    raw_output_text=raw_output_text,
                )
            if not raw_output_text:
                raise ValueError("Empty response from Anthropic Messages API")
            prompt_tokens, completion_tokens, total_tokens, cached_tokens = (
                self._extract_anthropic_usage(response)
            )
            try:
                content_str: str = self.pii_middleware.process_output(raw_output_text)
                response_data: dict[str, Any] = json.loads(content_str)
                validated_response: AIStructuredPrompt = response_model.model_validate(
                    response_data
                )
            except json.JSONDecodeError as json_error:
                raise ValueError(f"Invalid JSON response: {json_error}") from json_error
            except ValidationError as validation_error:
                raise ValueError(
                    "Response validation failed with "
                    f"{len(validation_error.errors())} validation errors."
                ) from None
            # Normal return with the validated structured response and usage metadata.
            return AiApiObservedCompletionsResultModel(
                return_value=validated_response,
                raw_output_text=raw_output_text,
                finish_reason=str_finish_reason,
                provider_prompt_tokens=prompt_tokens,
                provider_completion_tokens=completion_tokens,
                provider_cached_input_tokens=cached_tokens,
                **self._cache_write_kwargs(response),
                provider_total_tokens=total_tokens,
                **provider_reported_kwargs(response),
            )

        observed_result: AiApiObservedCompletionsResultModel[AIStructuredPrompt] = (
            self._execute_provider_call_with_observability(
                capability=self.CLIENT_TYPE_COMPLETIONS,
                operation="strict_schema_prompt",
                dict_input_metadata=dict_input_metadata,
                callable_execute=lambda: self._bill_every_answer(
                    list_answers, _usage_of, _generate_structured
                ),
                callable_build_result_summary=lambda result, provider_elapsed_ms: self._build_completions_observability_result_summary(
                    observed_result=result,
                    provider_elapsed_ms=provider_elapsed_ms,
                ),
                legacy_caller_id=self.user,
            )
        )
        # Normal return with the caller-facing structured response.
        return observed_result.return_value

    # ── Conversation turns and tool use ─────────────────────────────────────

    # Models whose thinking text is omitted unless the request asks for
    # display: "summarized" (Claude Opus 4.7 and later, the 5.x family).
    TUPLE_THINKING_OMITTED_MODEL_MARKERS: ClassVar[tuple[str, ...]] = (
        "claude-opus-4-7",
        "claude-opus-4-8",
        "claude-opus-5",
        "claude-sonnet-5",
        "claude-haiku-5",
        "claude-fable-5",
        "claude-mythos",
    )

    def _apply_call_options(self, dict_request_kwargs: dict[str, Any]) -> None:
        """
        Applies the call's thinking-text request and records its temperature,
        after provider_options are merged so a caller's own `thinking` or
        `extra_body` is taken into account.

        The anthropic SDK 2.x sends API version 2026-10-21, which rejects
        sampling fields on every model, so a temperature is never sent.
        """
        self._apply_thinking_display(dict_request_kwargs)
        dict_extra: Any = dict_request_kwargs.get("extra_body")
        bool_caller_set: bool = isinstance(dict_extra, dict) and (
            "temperature" in dict_extra
        )
        self._temperature_request_kwargs(
            str_reject_reason=TEMPERATURE_REASON_API_VERSION,
            bool_caller_set=bool_caller_set,
            caller_value=dict_extra.get("temperature") if bool_caller_set else None,
        )

    def _apply_thinking_display(self, dict_request_kwargs: dict[str, Any]) -> None:
        """
        Asks for summarized thinking text when the call set
        include_thinking and the model omits it by default.
        """
        if not THINKING_TEXT_REQUESTED.get():
            # Early return: the call did not ask for thinking text.
            return
        str_model: str = str(self.completions_model or "").lower()
        if not any(
            marker in str_model for marker in self.TUPLE_THINKING_OMITTED_MODEL_MARKERS
        ):
            # Early return: this model returns thinking text by default.
            return
        dict_thinking: Any = dict_request_kwargs.get("thinking")
        if dict_thinking is None and (
            claude_thinking_class(str(self.completions_model or ""))
            == CLAUDE_CLASS_ALWAYS_ON
        ):
            # Always-on models get no `thinking` field from the level, so
            # the display request brings its own (accepted live, 2026-12).
            dict_request_kwargs["thinking"] = {
                "type": "adaptive",
                "display": "summarized",
            }
        elif (
            isinstance(dict_thinking, dict)
            and dict_thinking.get("type") in ("adaptive", "enabled")
            and "display" not in dict_thinking
        ):
            dict_request_kwargs["thinking"] = {**dict_thinking, "display": "summarized"}

    def _build_conversation_request_kwargs(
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
        Builds the Messages API request kwargs for one conversation turn.

        With a prompt cache hint, the system block gets an explicit breakpoint
        (caching tools and system) and the top-level cache_control turns on
        automatic caching, which moves a second breakpoint forward over the
        growing history each turn. Both use the same TTL, which the API
        requires when the automatic breakpoint lands on a marked block.

        When the caller already placed breakpoints in messages or
        provider_options, the hint adds none; see _defer_to_caller_breakpoints.
        """
        prompt_cache = self._defer_to_caller_breakpoints(
            self._usable_prompt_cache(prompt_cache), messages, dict_merge_options
        )
        messages, str_container_id = self._split_container(messages)
        dict_request_kwargs: dict[str, Any] = {
            "model": self.completions_model,
            "max_tokens": max_response_tokens or self.SEND_PROMPT_MAX_TOKENS,
            "system": self._build_system_param(system_prompt, prompt_cache),
            "messages": messages,
        }
        if prompt_cache is not None:
            dict_request_kwargs["cache_control"] = self._build_cache_control(
                prompt_cache
            )
        tool_request: AIToolRequest = AIToolAdapterAnthropic.builtin_request(
            builtin_tools_for_call(), self.completions_model
        )
        list_provider_tools: list[dict[str, Any]] = [
            *self._build_provider_tools(tools),
            *tool_request.tools,
        ]
        if list_provider_tools:
            dict_request_kwargs["tools"] = list_provider_tools
        if str_container_id is not None and AIToolAdapterAnthropic.uses_sandbox(
            tool_request.tools
        ):
            dict_request_kwargs["container"] = str_container_id
        if tool_choice is not None:
            if self.completions_model in self.SET_MODELS_WITHOUT_FORCED_TOOL_CHOICE:
                # Early exit: the provider 400s on any forced tool choice for
                # these models, so fail before the network call.
                raise ValueError(
                    f"{self.completions_model} does not accept a forced "
                    "tool_choice. Pass tool_choice=None and name the tool in "
                    "the prompt instead."
                )
            dict_request_kwargs["tool_choice"] = (
                {"type": "any"}
                if tool_choice == AI_TOOL_CHOICE_ANY
                else {"type": "tool", "name": tool_choice}
            )
        dict_request_kwargs.update(
            self._thinking_request_kwargs(
                max_tokens=int(dict_request_kwargs["max_tokens"]),
                tool_choice=tool_choice,
            )
        )
        # provider_options merge last so callers can extend the raw request;
        # unknown keys are the provider's to accept or reject.
        dict_request_kwargs.update(dict_merge_options)
        if self._bool_anthropic_host:
            # Loop over the beta flags the history needs: the API rejects an
            # earlier turn's beta tool blocks without them, whether or not
            # this call offers the tool.
            for str_beta in AIToolAdapterAnthropic.history_betas(messages):
                tool_request.add_beta(str_beta)
        self._apply_tool_request(dict_request_kwargs, tool_request)
        self._apply_call_options(dict_request_kwargs)
        # Normal return with the Messages-shaped conversation request.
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

    @classmethod
    def _raise_if_schema_failed(
        cls,
        str_stop_reason: str | None,
        usage: AITokenUsage | None = None,
        builtin_tool_uses: dict[str, int] | None = None,
    ) -> None:
        """
        Refuses an answer the API stopped because it never matched the schema.

        Its text and tool calls may be cut off, so none of it is handed over.

        Args:
            str_stop_reason: The provider's stop reason.
            usage: Tokens the call was billed for.
            builtin_tool_uses: Built-in tools that ran, which are billed too.

        Raises:
            StructuredOutputValidationError: The schema was not met.
        """
        if str_stop_reason != cls.STOP_REASON_SCHEMA_FAILED:
            # Early return: the turn stopped for another reason.
            return
        raise StructuredOutputValidationError(
            "Claude's output did not match the request's schema (stop_reason "
            f"{str_stop_reason}). Discard it and retry.",
            usage=usage,
            provider_engine="claude",
            builtin_tool_uses=builtin_tool_uses,
        )

    def _raise_if_turn_schema_failed(self, response: Any) -> None:
        """
        _raise_if_schema_failed for a conversation turn, with what it billed.

        Runs before the turn is built, since a rejected tool call's input may
        not be an object. Those calls bill nothing, so they are left out.

        Args:
            response: The Messages response, or a stream's rebuilt one.

        Raises:
            StructuredOutputValidationError: The schema was not met.
        """
        str_stop_reason: str | None = getattr(response, "stop_reason", None)
        if str_stop_reason != self.STOP_REASON_SCHEMA_FAILED:
            # Early return: the turn stopped for another reason.
            return
        report: AIBuiltinToolReport = AIToolAdapterAnthropic.report(
            [
                self._serialize_content_block(block)
                for block in getattr(response, "content", None) or []
                if getattr(block, "type", None) != "tool_use"
            ],
            offered_kinds=AIToolAdapterAnthropic.offered_kinds(
                builtin_tools_for_call()
            ),
        )
        self._raise_if_schema_failed(
            str_stop_reason,
            self._usage_from_tuple(
                self._extract_anthropic_usage(response),
                dict_cache_write=self._cache_write_kwargs(response),
            ),
            report.uses,
        )

    @staticmethod
    def _raise_if_tool_call_cut_off(turn: AITurnResult) -> None:
        """
        Refuses a turn that was cut off while writing a tool call.

        The Messages API returns such a call with whatever input it parsed
        before the cut (required fields missing, a string stopped mid-word),
        so handing it over would let a caller run the tool on input the model
        never finished. A tool call is cut off when the turn stopped on
        max_tokens or model_context_window_exceeded (both LENGTH) and the
        call is the turn's last content block. One with no input is also cut
        off when Claude refused at that point.

        Raises:
            AiProviderRequestError: The last tool call is incomplete.
        """
        if (
            turn.finish_reason not in (AIFinishReason.LENGTH, AIFinishReason.REFUSAL)
            or not turn.raw_content
        ):
            # Early return: the turn ended on its own.
            return
        bool_refused: bool = turn.finish_reason == AIFinishReason.REFUSAL
        dict_last: Any = turn.raw_content[-1]
        if not isinstance(dict_last, dict) or dict_last.get("type") != "tool_use":
            # Early return: the cut fell in text or thinking, not a tool call.
            return
        if bool_refused and dict_last.get("input"):
            # Early return: the call was written before Claude refused.
            return
        str_reason: str = (
            "Claude refused before it wrote any."
            if bool_refused
            else "The turn hit max_response_tokens or the context window; raise "
            "max_response_tokens or shorten the history, and retry."
        )
        raise AiProviderRequestError(
            "Claude's tool call input is incomplete for "
            f"{dict_last.get('name') or ''} ({dict_last.get('id') or ''}). "
            f"{str_reason}",
            provider_engine="claude",
            fallback_reason=None,
        )

    @classmethod
    def _is_unbilled_stop(
        cls, stop_reason: Any, stop_details: Any, *, bool_had_output: bool
    ) -> bool:
        """Whether a message that stopped this way is a refusal nobody bills."""
        # Normal return: only a refusal can be unbilled.
        return stop_reason == cls.STOP_REASON_REFUSAL and is_unbilled_refusal(
            stop_details, bool_had_output=bool_had_output
        )

    @classmethod
    def _is_unbilled_response(cls, response: Any) -> bool:
        """_is_unbilled_stop for a whole Messages response."""
        # Normal return: a refusal before any output has no content, or only
        # an empty text block.
        return cls._is_unbilled_stop(
            getattr(response, "stop_reason", None),
            getattr(response, "stop_details", None),
            bool_had_output=has_output(getattr(response, "content", None)),
        )

    def _refusal_error(self, response: Any) -> AiProviderRefusalError:
        """
        The error for a prompt Claude declined, with the usage on it when
        Anthropic bills the refusal, so the failed call is costed.
        """
        error: AiProviderRefusalError = AiProviderRefusalError(
            f"Anthropic declined the request for model "
            f"'{self.completions_model}' (stop_reason=refusal)."
        )
        if not self._is_unbilled_response(response):
            note_billed_answers(
                error,
                [
                    self._usage_from_tuple(
                        self._extract_anthropic_usage(response),
                        dict_cache_write=self._cache_write_kwargs(response),
                    )
                ],
            )
        # Normal return with the error to raise.
        return error

    def _observed_turn_result(
        self, response: Any
    ) -> AiApiObservedCompletionsResultModel[AITurnResult]:
        """
        Wraps one Messages response as an observed conversation-turn result.
        """
        turn_result: AITurnResult = self._build_turn_result(response)
        tuple_usage = self._extract_anthropic_usage(response)
        str_stop_reason: str | None = getattr(response, "stop_reason", None)
        # Normal return with the observed turn result and usage metadata.
        return AiApiObservedCompletionsResultModel(
            return_value=turn_result,
            raw_output_text=turn_result.text or "",
            finish_reason=str(str_stop_reason) if str_stop_reason else None,
            provider_prompt_tokens=tuple_usage[0],
            provider_completion_tokens=tuple_usage[1],
            provider_cached_input_tokens=tuple_usage[3],
            **self._cache_write_kwargs(response),
            provider_total_tokens=tuple_usage[2],
            dict_metadata={
                "tool_call_count": len(turn_result.tool_calls),
                **uses_metadata(turn_result.builtin_tool_uses),
            },
            **provider_reported_kwargs(response),
            uncharged=self._is_unbilled_response(response),
        )

    def _sdk_option_method(self) -> tuple[Any, str] | None:
        """
        Names anthropic messages.create, whose keyword arguments are the accepted options.

        That method declares no **kwargs, so an unrecognized provider_options
        key raises TypeError inside the caller's process before any request
        is sent.

        Returns:
            Tuple of (unbound method, label), or None when the SDK layout
            moved and keys must be forwarded unchanged.
        """
        try:
            from anthropic.resources.messages import Messages
        except Exception as exception:
            _LOGGER.warning(
                "Could not import %s (%s); forwarding provider_options "
                "unfiltered, so an unknown key will surface as the SDK's own "
                "error.",
                "anthropic messages.create",
                exception,
            )
            # Early return: forwarding beats dropping on a guess.
            return None
        # Normal return with the unbound SDK method and its log label.
        return Messages.create, "anthropic messages.create"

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
        Sends one conversation turn to the Messages API.
        """
        dict_merge_options, str_retry_override = self._split_provider_options(
            provider_options
        )
        call_client: Any = self._client_for_call(
            request_timeout_seconds=request_timeout_seconds,
            retry_policy_override=str_retry_override,
        )
        dict_request_kwargs: dict[str, Any] = self._build_conversation_request_kwargs(
            system_prompt=system_prompt,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            max_response_tokens=max_response_tokens,
            dict_merge_options=dict_merge_options,
            **self._prompt_cache_hook_kwargs(prompt_cache),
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

        dict_state: dict[str, Any] = {"request": dict_request_kwargs}

        def _execute_turn() -> AiApiObservedCompletionsResultModel[AITurnResult]:
            try:
                response = self._create_message(call_client, dict_state["request"])
            except Exception as exception:
                self._raise_request_error(exception)
                raise
            dict_state["container"] = self._container_id(response)
            self._raise_if_turn_schema_failed(response)
            # Normal return with the observed conversation turn.
            return self._observed_turn_result(response)

        def _run_turns() -> list[AITurnResult]:
            list_parts: list[AITurnResult] = []
            # Loop: the request, then one more each time the API pauses the
            # turn (a long built-in tool run). Each is metered as its own call.
            while True:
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
                list_parts.append(observed_result.return_value)
                if not self._should_resume(list_parts):
                    break
                dict_state["request"] = self._resume_request_kwargs(
                    dict_state["request"], list_parts[-1], dict_state.get("container")
                )
            # Normal return with the turn's parts, in order.
            return list_parts

        # One request and one answer, however many times the API pauses it:
        # the calls share a cost report and a turn id.
        with resumed_turn_scope():
            list_turns: list[AITurnResult] = self._with_request_cost_scope(
                "send_conversation", _run_turns
            )
        turn_result: AITurnResult = self._merge_resumed_turns(list_turns)
        # Refused after metering, so the tokens are still counted.
        self._raise_if_tool_call_cut_off(turn_result)
        # Normal return with the caller-facing conversation turn.
        return turn_result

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
        Async twin of _send_conversation_provider using the AsyncAnthropic client.
        """
        dict_merge_options, str_retry_override = self._split_provider_options(
            provider_options
        )
        call_client: Any = self._async_client_for_call(
            request_timeout_seconds=request_timeout_seconds,
            retry_policy_override=str_retry_override,
        )
        dict_request_kwargs: dict[str, Any] = self._build_conversation_request_kwargs(
            system_prompt=system_prompt,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            max_response_tokens=max_response_tokens,
            dict_merge_options=dict_merge_options,
            **self._prompt_cache_hook_kwargs(prompt_cache),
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

        dict_state: dict[str, Any] = {"request": dict_request_kwargs}

        async def _execute_turn() -> AiApiObservedCompletionsResultModel[AITurnResult]:
            try:
                response = await self._acreate_message(
                    call_client, dict_state["request"]
                )
            except Exception as exception:
                self._raise_request_error(exception)
                raise
            dict_state["container"] = self._container_id(response)
            self._raise_if_turn_schema_failed(response)
            # Normal return with the observed conversation turn.
            return self._observed_turn_result(response)

        async def _run_turns() -> list[AITurnResult]:
            list_parts: list[AITurnResult] = []
            # Loop: the request, then one more each time the API pauses the
            # turn (a long built-in tool run). Each is metered as its own call.
            while True:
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
                list_parts.append(observed_result.return_value)
                if not self._should_resume(list_parts):
                    break
                dict_state["request"] = self._resume_request_kwargs(
                    dict_state["request"], list_parts[-1], dict_state.get("container")
                )
            # Normal return with the turn's parts, in order.
            return list_parts

        # One request and one answer, however many times the API pauses it:
        # the calls share a cost report and a turn id.
        with resumed_turn_scope():
            list_turns: list[AITurnResult] = await self._awith_request_cost_scope(
                "asend_conversation", _run_turns
            )
        turn_result: AITurnResult = self._merge_resumed_turns(list_turns)
        # Refused after metering, so the tokens are still counted.
        self._raise_if_tool_call_cut_off(turn_result)
        # Normal return with the caller-facing conversation turn.
        return turn_result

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
        Streams one conversation turn from the Messages API.

        Yields text and thinking deltas as they arrive, rebuilds the content
        blocks (tool calls and thinking signatures included) from the stream,
        and yields the finished turn last, after the call is metered. No
        retry wrapper: retrying a partly consumed stream would repeat output.
        """
        dict_merge_options, str_retry_override = self._split_provider_options(
            provider_options
        )
        call_client: Any = self._client_for_call(
            request_timeout_seconds=request_timeout_seconds,
            retry_policy_override=str_retry_override,
        )
        dict_request_kwargs: dict[str, Any] = self._build_conversation_request_kwargs(
            system_prompt=system_prompt,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            max_response_tokens=max_response_tokens,
            dict_merge_options=dict_merge_options,
            **self._prompt_cache_hook_kwargs(prompt_cache),
        )
        dict_request_kwargs.pop("stream", None)
        dict_input_metadata: dict[str, ObservabilityMetadataValue] = (
            self._build_conversation_observability_metadata(
                system_prompt=system_prompt,
                messages=messages,
                tools=tools,
                tool_choice=tool_choice,
                max_response_tokens=max_response_tokens,
            )
        )
        dict_input_metadata["response_streaming"] = True
        # The request now streaming and the accumulator rebuilding it; both
        # are replaced when the API pauses the turn and it is resumed.
        dict_state: dict[str, Any] = {
            "request": dict_request_kwargs,
            "accumulator": _MessageStreamAccumulator(),
        }

        def _open_stream() -> Iterator[AIConversationStreamEvent]:
            accumulator: _MessageStreamAccumulator = dict_state["accumulator"]
            try:
                stream: Any = call_client.messages.create(
                    stream=True, **dict_state["request"]
                )
            except Exception as exception:
                self._raise_request_error(exception)
                raise
            interrupt: Any = stream_interrupter(stream)
            if interrupt is not None:
                # A cancelled async consumer wakes this thread's blocked read;
                # the finally below then closes the stream on this thread.
                register_stream_closer(interrupt)
            try:
                # Loop over Messages stream events so callers see each piece as it arrives.
                for event in stream:
                    event_out: AIConversationStreamEvent | None = accumulator.add(event)
                    if interrupt is not None and accumulator.bool_message_stop:
                        # Disarmed at the terminal event, before the SDK closes
                        # the response on its own when this loop asks for the
                        # next event: from that close on, the connection is
                        # back in the pool and may carry another request.
                        interrupt.mark_closed()
                    if event_out is not None:
                        yield event_out
            except Exception as exception:
                if stream_caller_left():
                    # Not a failure: the read was interrupted because the
                    # caller left. Ends the way a closed stream does.
                    raise GeneratorExit from exception
                self._raise_request_error(exception)
                raise
            finally:
                if interrupt is not None:
                    # Disarmed first: once closed, the connection is back in
                    # the pool and may carry another request.
                    interrupt.mark_closed()
                # Release the HTTP connection, also when the caller stops early.
                close: Any = getattr(stream, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass
            if not accumulator.bool_message_stop:
                if stream_caller_left():
                    # An interrupted read can also look like the end.
                    raise GeneratorExit
                # The connection ended early: without message_stop the turn
                # (its stop reason, its last blocks) cannot be trusted.
                raise AiProviderRequestError(
                    "Claude's stream ended before message_stop (stop_reason "
                    f"{accumulator.stop_reason!r}); the turn is incomplete.",
                    provider_engine="claude",
                    fallback_reason=None,
                )
            self._raise_if_turn_schema_failed(accumulator.response())
            accumulator.bool_completed = True

        def _build_summary(provider_elapsed_ms: float) -> AiApiCallResultSummaryModel:
            accumulator: _MessageStreamAccumulator = dict_state["accumulator"]
            observed: AiApiObservedCompletionsResultModel[AITurnResult] = (
                self._observed_turn_result(accumulator.response())
            )
            # Normal return with the streaming summary built from the rebuilt message.
            return self._build_streaming_completions_observability_result_summary(
                observed_result=observed,
                provider_elapsed_ms=provider_elapsed_ms,
                int_chunk_count=accumulator.int_chunk_count,
                bool_stream_completed=accumulator.bool_completed,
            )

        def _events() -> Iterator[AIConversationStreamEvent]:
            list_turns: list[AITurnResult] = []
            # Loop: the stream, then one more each time the API pauses the
            # turn (a long built-in tool run). Each is metered as its own call.
            while True:
                yield from self._execute_streaming_provider_call_with_observability(
                    operation="send_conversation_streaming",
                    dict_input_metadata=dict_input_metadata,
                    callable_open_stream=_open_stream,
                    callable_build_result_summary=_build_summary,
                    legacy_caller_id=self.user,
                    callable_char_counts=lambda: StreamCharCounts(
                        int_request=request_char_count(
                            system_prompt, dict_state["request"]["messages"], tools
                        ),
                        int_received=dict_state["accumulator"].int_received_chars,
                    ),
                )
                accumulator: _MessageStreamAccumulator = dict_state["accumulator"]
                # A tool call cut off mid-input is refused after metering, so
                # the tokens are still counted.
                accumulator.raise_if_incomplete()
                list_turns.append(self._build_turn_result(accumulator.response()))
                if not self._should_resume(list_turns):
                    break
                dict_state["request"] = self._resume_request_kwargs(
                    dict_state["request"],
                    list_turns[-1],
                    self._container_id(accumulator),
                )
                dict_state["accumulator"] = _MessageStreamAccumulator()
            # The turn comes last, once the calls above have been metered.
            yield AIConversationStreamEvent(turn=self._merge_resumed_turns(list_turns))

        def _one_answer() -> Iterator[AIConversationStreamEvent]:
            # One request and one answer, however many times the API pauses
            # it: the calls share a cost report and a turn id.
            with resumed_turn_scope():
                yield from self._stream_with_request_cost_scope(
                    "send_conversation_streaming", _events
                )

        # Normal return with the event stream.
        return _one_answer()

    def _neutral_media_content(self, list_parts: list[Any]) -> Any:
        """
        Messages API content blocks: `text`, `image` with a base64 source,
        and `document` with a base64 PDF source (titled with the file name).
        """
        from ..conversation_media import MEDIA_KIND_IMAGE, MEDIA_KIND_PDF

        list_content: list[dict[str, Any]] = []
        # Loop over the parts in order.
        for part in list_parts:
            if (
                part.kind == MEDIA_KIND_IMAGE
                and self._base64_length(len(part.data)) > self.MAX_IMAGE_BYTES_ANTHROPIC
            ):
                # Refused here, as on the prompt path, not by the API.
                raise ValueError(
                    f"An image of {len(part.data)} bytes exceeds Anthropic's "
                    f"limit of {self.MAX_IMAGE_BYTES_ANTHROPIC} bytes, which "
                    "applies to the base64-encoded image."
                )
            if part.kind in (MEDIA_KIND_IMAGE, MEDIA_KIND_PDF):
                dict_block: dict[str, Any] = {
                    "type": "image" if part.kind == MEDIA_KIND_IMAGE else "document",
                    "source": {
                        "type": "base64",
                        "media_type": part.mime_type,
                        "data": part.base64_data,
                    },
                }
                if part.kind == MEDIA_KIND_PDF and part.filename:
                    dict_block["title"] = part.filename
                list_content.append(dict_block)
            else:
                list_content.append({"type": "text", "text": part.text})
        # Normal return with the content blocks.
        return list_content

    def _build_tool_result_message_provider(
        self,
        *,
        tool_call_id: str,
        result: dict[str, Any],
        is_error: bool,
    ) -> dict[str, Any]:
        """
        Builds one Messages API tool_result user message.
        """
        # Normal return with the Messages-shaped tool-result entry.
        return {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": tool_call_id,
                    "content": json.dumps(result),
                    "is_error": is_error,
                }
            ],
        }

    def _extend_messages_with_turn_provider(
        self,
        *,
        messages: list[dict[str, Any]],
        turn: AITurnResult,
    ) -> None:
        """
        Appends one Messages API assistant turn wrapping the raw content blocks.

        A turn that is not finished (paused, or waiting for a tool result)
        also carries the sandbox it ran code in, which the next request sends
        back. A finished turn does not: a sandbox expires, and the API rejects
        a later request that names an expired one.
        """
        dict_message: dict[str, Any] = {
            "role": "assistant",
            "content": turn.raw_content,
        }
        if turn.container_id and turn.finish_reason in (
            AIFinishReason.PAUSED,
            AIFinishReason.TOOL_USE,
        ):
            dict_message[self.MESSAGE_KEY_CONTAINER] = turn.container_id
        messages.append(dict_message)
        # Normal return after appending the assistant turn.
        return None

    # ── Structured output (send_structured_output) ──────────────────────────

    def _build_structured_request_kwargs(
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
        Builds the Messages API request kwargs for one structured-output call.
        """
        prompt_cache = self._defer_to_caller_breakpoints(
            self._usable_prompt_cache(prompt_cache), messages, dict_merge_options
        )
        str_system_prompt: str = self._resolve_system_prompt(
            system_prompt,
            None,
            AICompletionsPromptParamsBase.DEFAULT_STRICT_SCHEMA_SYSTEM_PROMPT,
        )
        dict_schema: dict[str, Any] = build_claude_output_schema(response_schema)
        dict_request_kwargs: dict[str, Any] = {
            "model": self.completions_model,
            "max_tokens": max_response_tokens,
            "system": self._build_system_param(str_system_prompt, prompt_cache),
            "messages": self._build_structured_messages(
                prompt=prompt, messages=messages
            ),
            "output_config": {"format": {"type": "json_schema", "schema": dict_schema}},
        }
        dict_thinking_kwargs: dict[str, Any] = self._thinking_request_kwargs(
            max_tokens=max_response_tokens
        )
        dict_request_kwargs["output_config"].update(
            dict_thinking_kwargs.pop("output_config", {})
        )
        dict_request_kwargs.update(dict_thinking_kwargs)
        dict_request_kwargs.update(dict_merge_options)
        self._apply_call_options(dict_request_kwargs)
        # Normal return with the Messages-shaped structured request.
        return dict_request_kwargs

    def _execute_structured_request(
        self,
        call_client: Any,
        dict_request_kwargs: dict[str, Any],
        *,
        bool_stream: bool,
    ) -> tuple[
        str,
        str | None,
        tuple[int | None, int | None, int | None, int | None],
        dict[str, int | None],
        dict[str, Any],
    ]:
        """
        Executes one structured request, streaming and accumulating when asked.

        Large response budgets trip the SDK's non-streaming long-request guard,
        so calls above NONSTREAMING_MAX_TOKENS_THRESHOLD stream internally and
        accumulate; the caller still sees one blocking call.

        Returns:
            Tuple of (raw output text, provider stop reason, usage tuple,
            cache-write counts, keyword arguments naming the answer's id and
            model and whether it is uncharged).
        """
        if not bool_stream:
            try:
                response = self._create_message(call_client, dict_request_kwargs)
            except Exception as exception:
                self._raise_request_error(exception)
                raise
            # Normal return with the non-streaming structured response parts.
            return (
                self._extract_response_text(response),
                getattr(response, "stop_reason", None),
                self._extract_anthropic_usage(response),
                self._cache_write_kwargs(response),
                {
                    **provider_reported_kwargs(response),
                    "uncharged": self._is_unbilled_response(response),
                },
            )

        list_text_parts: list[str] = []
        str_stop_reason: str | None = None
        int_input_tokens: int | None = None
        int_cached_tokens: int | None = None
        int_output_tokens: int | None = None
        dict_cache_write: dict[str, int | None] = {
            "provider_cache_write_5m_tokens": None,
            "provider_cache_write_1h_tokens": None,
        }
        dict_reported: dict[str, str | None] = provider_reported_kwargs(None)
        stop_details: Any = None
        bool_had_output: bool = False
        # The engine owns the transport choice: assignment (not a keyword
        # argument) deliberately wins over any caller-merged "stream" key.
        dict_request_kwargs["stream"] = True
        try:
            stream = call_client.messages.create(**dict_request_kwargs)
            # Loop through stream events so long structured responses accumulate.
            for event in stream:
                str_event_type: str = getattr(event, "type", "")
                if stream_event_has_output(event):
                    bool_had_output = True
                if str_event_type == "content_block_delta":
                    delta = getattr(event, "delta", None)
                    if getattr(delta, "type", "") == "text_delta":
                        list_text_parts.append(getattr(delta, "text", "") or "")
                elif str_event_type == "message_start":
                    message_obj = getattr(event, "message", None)
                    usage = getattr(message_obj, "usage", None)
                    int_input_tokens = getattr(usage, "input_tokens", None)
                    int_cached_tokens = getattr(usage, "cache_read_input_tokens", None)
                    # Cache writes are reported on the opening message usage.
                    dict_cache_write = self._cache_write_kwargs(message_obj)
                    # The opening message names the answer's id and model.
                    dict_reported = provider_reported_kwargs(message_obj)
                elif str_event_type == "message_delta":
                    delta = getattr(event, "delta", None)
                    raw_stop_reason = getattr(delta, "stop_reason", None)
                    if raw_stop_reason is not None:
                        str_stop_reason = str(raw_stop_reason)
                        stop_details = getattr(delta, "stop_details", None)
                    usage = getattr(event, "usage", None)
                    raw_output_tokens = getattr(usage, "output_tokens", None)
                    if raw_output_tokens is not None:
                        int_output_tokens = raw_output_tokens
        except Exception as exception:
            self._raise_request_error(exception)
            raise
        int_prompt_tokens, _, _ = self._fold_anthropic_prompt_tokens(
            int_input_tokens, int_cached_tokens
        )
        int_total_tokens: int | None = None
        if int_prompt_tokens is not None or int_output_tokens is not None:
            int_total_tokens = (int_prompt_tokens or 0) + (int_output_tokens or 0)
        # Normal return with the accumulated structured response parts.
        return (
            "".join(list_text_parts),
            str_stop_reason,
            (int_prompt_tokens, int_output_tokens, int_total_tokens, int_cached_tokens),
            dict_cache_write,
            {
                **dict_reported,
                "uncharged": self._is_unbilled_stop(
                    str_stop_reason, stop_details, bool_had_output=bool_had_output
                ),
            },
        )

    async def _aexecute_structured_request(
        self,
        call_client: Any,
        dict_request_kwargs: dict[str, Any],
        *,
        bool_stream: bool,
    ) -> tuple[
        str,
        str | None,
        tuple[int | None, int | None, int | None, int | None],
        dict[str, int | None],
        dict[str, Any],
    ]:
        """
        Async twin of _execute_structured_request.
        """
        if not bool_stream:
            try:
                response = await self._acreate_message(call_client, dict_request_kwargs)
            except Exception as exception:
                self._raise_request_error(exception)
                raise
            # Normal return with the non-streaming structured response parts.
            return (
                self._extract_response_text(response),
                getattr(response, "stop_reason", None),
                self._extract_anthropic_usage(response),
                self._cache_write_kwargs(response),
                {
                    **provider_reported_kwargs(response),
                    "uncharged": self._is_unbilled_response(response),
                },
            )

        list_text_parts: list[str] = []
        str_stop_reason: str | None = None
        int_input_tokens: int | None = None
        int_cached_tokens: int | None = None
        int_output_tokens: int | None = None
        dict_cache_write: dict[str, int | None] = {
            "provider_cache_write_5m_tokens": None,
            "provider_cache_write_1h_tokens": None,
        }
        dict_reported: dict[str, str | None] = provider_reported_kwargs(None)
        stop_details: Any = None
        bool_had_output: bool = False
        # The engine owns the transport choice: assignment (not a keyword
        # argument) deliberately wins over any caller-merged "stream" key.
        dict_request_kwargs["stream"] = True
        try:
            stream = await call_client.messages.create(**dict_request_kwargs)
            # Loop through stream events so long structured responses accumulate.
            async for event in stream:
                str_event_type: str = getattr(event, "type", "")
                if stream_event_has_output(event):
                    bool_had_output = True
                if str_event_type == "content_block_delta":
                    delta = getattr(event, "delta", None)
                    if getattr(delta, "type", "") == "text_delta":
                        list_text_parts.append(getattr(delta, "text", "") or "")
                elif str_event_type == "message_start":
                    message_obj = getattr(event, "message", None)
                    usage = getattr(message_obj, "usage", None)
                    int_input_tokens = getattr(usage, "input_tokens", None)
                    int_cached_tokens = getattr(usage, "cache_read_input_tokens", None)
                    # Cache writes are reported on the opening message usage.
                    dict_cache_write = self._cache_write_kwargs(message_obj)
                    # The opening message names the answer's id and model.
                    dict_reported = provider_reported_kwargs(message_obj)
                elif str_event_type == "message_delta":
                    delta = getattr(event, "delta", None)
                    raw_stop_reason = getattr(delta, "stop_reason", None)
                    if raw_stop_reason is not None:
                        str_stop_reason = str(raw_stop_reason)
                        stop_details = getattr(delta, "stop_details", None)
                    usage = getattr(event, "usage", None)
                    raw_output_tokens = getattr(usage, "output_tokens", None)
                    if raw_output_tokens is not None:
                        int_output_tokens = raw_output_tokens
        except Exception as exception:
            self._raise_request_error(exception)
            raise
        int_prompt_tokens, _, _ = self._fold_anthropic_prompt_tokens(
            int_input_tokens, int_cached_tokens
        )
        int_total_tokens: int | None = None
        if int_prompt_tokens is not None or int_output_tokens is not None:
            int_total_tokens = (int_prompt_tokens or 0) + (int_output_tokens or 0)
        # Normal return with the accumulated structured response parts.
        return (
            "".join(list_text_parts),
            str_stop_reason,
            (int_prompt_tokens, int_output_tokens, int_total_tokens, int_cached_tokens),
            dict_cache_write,
            {
                **dict_reported,
                "uncharged": self._is_unbilled_stop(
                    str_stop_reason, stop_details, bool_had_output=bool_had_output
                ),
            },
        )

    def _build_structured_output_result(
        self,
        *,
        raw_output_text: str,
        str_stop_reason: str | None,
        tuple_usage: tuple[int | None, int | None, int | None, int | None],
        dict_cache_write: dict[str, int | None] | None = None,
    ) -> AIStructuredOutputResult:
        """
        Maps one structured response onto the provider-neutral result model.

        LENGTH and REFUSAL turns return data=None with the normalized finish
        reason so the caller distinguishes retryable truncation from an abort
        in code; COMPLETE turns parse the JSON body.
        """
        finish_reason: AIFinishReason = self._normalize_finish_reason(
            str_stop_reason, self.DICT_FINISH_REASON_MAP
        )
        usage: AITokenUsage = self._usage_from_tuple(
            tuple_usage, dict_cache_write=dict_cache_write
        )
        self._raise_if_schema_failed(str_stop_reason, usage)
        # Normal return with the parsed result, or a billed failure raised.
        return self._parse_structured_output_json(
            raw_output_text=raw_output_text,
            finish_reason=finish_reason,
            usage=usage,
            provider_label="Anthropic Messages API",
        )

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
        Generates structured output via the Messages API output_config format.
        """
        dict_merge_options, str_retry_override = self._split_provider_options(
            provider_options
        )
        call_client: Any = self._client_for_call(
            request_timeout_seconds=request_timeout_seconds,
            retry_policy_override=str_retry_override,
        )
        dict_request_kwargs: dict[str, Any] = self._build_structured_request_kwargs(
            response_schema=response_schema,
            system_prompt=system_prompt,
            prompt=prompt,
            messages=messages,
            max_response_tokens=max_response_tokens,
            dict_merge_options=dict_merge_options,
            **self._prompt_cache_hook_kwargs(prompt_cache),
        )
        bool_stream: bool = max_response_tokens > self.NONSTREAMING_MAX_TOKENS_THRESHOLD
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
            (
                raw_output_text,
                str_stop_reason,
                tuple_usage,
                dict_cache_write,
                dict_reported,
            ) = self._execute_structured_request(
                call_client, dict_request_kwargs, bool_stream=bool_stream
            )
            structured_result: AIStructuredOutputResult = (
                self._build_structured_output_result(
                    raw_output_text=raw_output_text,
                    str_stop_reason=(
                        str(str_stop_reason) if str_stop_reason is not None else None
                    ),
                    tuple_usage=tuple_usage,
                    dict_cache_write=dict_cache_write,
                )
            )
            # Normal return with the observed structured output result.
            return AiApiObservedCompletionsResultModel(
                return_value=structured_result,
                raw_output_text=structured_result.raw_text,
                finish_reason=(
                    str(str_stop_reason) if str_stop_reason is not None else None
                ),
                provider_prompt_tokens=tuple_usage[0],
                provider_completion_tokens=tuple_usage[1],
                provider_cached_input_tokens=tuple_usage[3],
                **dict_cache_write,
                provider_total_tokens=tuple_usage[2],
                **dict_reported,
            )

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
        dict_request_kwargs: dict[str, Any] = self._build_structured_request_kwargs(
            response_schema=response_schema,
            system_prompt=system_prompt,
            prompt=prompt,
            messages=messages,
            max_response_tokens=max_response_tokens,
            dict_merge_options=dict_merge_options,
            **self._prompt_cache_hook_kwargs(prompt_cache),
        )
        bool_stream: bool = max_response_tokens > self.NONSTREAMING_MAX_TOKENS_THRESHOLD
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
            (
                raw_output_text,
                str_stop_reason,
                tuple_usage,
                dict_cache_write,
                dict_reported,
            ) = await self._aexecute_structured_request(
                call_client, dict_request_kwargs, bool_stream=bool_stream
            )
            structured_result: AIStructuredOutputResult = (
                self._build_structured_output_result(
                    raw_output_text=raw_output_text,
                    str_stop_reason=(
                        str(str_stop_reason) if str_stop_reason is not None else None
                    ),
                    tuple_usage=tuple_usage,
                    dict_cache_write=dict_cache_write,
                )
            )
            # Normal return with the observed structured output result.
            return AiApiObservedCompletionsResultModel(
                return_value=structured_result,
                raw_output_text=structured_result.raw_text,
                finish_reason=(
                    str(str_stop_reason) if str_stop_reason is not None else None
                ),
                provider_prompt_tokens=tuple_usage[0],
                provider_completion_tokens=tuple_usage[1],
                provider_cached_input_tokens=tuple_usage[3],
                **dict_cache_write,
                provider_total_tokens=tuple_usage[2],
                **dict_reported,
            )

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
        Async twin of send_prompt using the AsyncAnthropic client.
        """
        str_redacted_prompt: str = self.pii_middleware.process_input(prompt)
        str_system_prompt: str = self._resolve_system_prompt(
            system_prompt,
            other_params,
            AICompletionsPromptParamsBase.DEFAULT_SYSTEM_PROMPT,
        )
        int_max_tokens: int = max_response_tokens or self.SEND_PROMPT_MAX_TOKENS
        call_client: Any = self._async_client_for_call(
            request_timeout_seconds=request_timeout_seconds
        )
        user_content = self._build_user_message_content(
            str_redacted_prompt, other_params
        )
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
                response = await self._acreate_message(
                    call_client,
                    dict(
                        model=self.completions_model,
                        max_tokens=int_max_tokens,
                        system=self._build_system_param(
                            str_system_prompt,
                            self._resolve_prompt_cache_hint(other_params),
                        ),
                        messages=[{"role": "user", "content": user_content}],
                        **self._thinking_request_kwargs(
                            other_params, max_tokens=int_max_tokens
                        ),
                    ),
                )
            except Exception as exception:
                self._raise_request_error(exception)
                raise
            str_stop_reason: str = str(getattr(response, "stop_reason", "") or "")
            if str_stop_reason == self.STOP_REASON_REFUSAL:
                raise self._refusal_error(response)
            raw_output_text: str = self._extract_response_text(response)
            prompt_tokens, completion_tokens, total_tokens, cached_tokens = (
                self._extract_anthropic_usage(response)
            )
            # Normal return with the Messages text output and usage metadata.
            return AiApiObservedCompletionsResultModel(
                return_value=raw_output_text,
                raw_output_text=raw_output_text,
                finish_reason=str_stop_reason,
                provider_prompt_tokens=prompt_tokens,
                provider_completion_tokens=completion_tokens,
                provider_cached_input_tokens=cached_tokens,
                **self._cache_write_kwargs(response),
                provider_total_tokens=total_tokens,
                **provider_reported_kwargs(response),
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
        # Normal return with sanitized Messages text after observability wrapping.
        return self.pii_middleware.process_output(observed_result.return_value)

    def _send_prompt_streaming_provider(
        self,
        prompt: str,
        *,
        other_params: AICompletionsPromptParamsBase | None = None,
    ) -> Iterator[str]:
        """
        Stream a Messages API text response chunk by chunk.

        Capability and PII gating already ran in the base template method. No
        retry wrapper: retrying a partially consumed stream would duplicate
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
            "stop_details": None,
            "bool_had_output": False,
            "int_input_tokens": None,
            "int_cached_input_tokens": None,
            "dict_cache_write": {
                "provider_cache_write_5m_tokens": None,
                "provider_cache_write_1h_tokens": None,
            },
            "dict_reported": provider_reported_kwargs(None),
            "int_output_tokens": None,
            "bool_completed": False,
        }

        def _open_stream() -> Iterator[str]:
            stream = self.client.messages.create(
                model=self.completions_model,
                max_tokens=self.STREAMING_MAX_TOKENS,
                system=self._build_system_param(
                    system_prompt,
                    self._resolve_prompt_cache_hint(other_params),
                ),
                messages=[{"role": "user", "content": user_content}],
                stream=True,
                **self._thinking_request_kwargs(
                    other_params, max_tokens=self.STREAMING_MAX_TOKENS
                ),
            )
            # Loop through Messages stream events so callers see text as it arrives.
            for event in stream:
                str_event_type: str = getattr(event, "type", "")
                if stream_event_has_output(event):
                    dict_stream_state["bool_had_output"] = True
                if str_event_type == "content_block_delta":
                    delta = getattr(event, "delta", None)
                    if getattr(delta, "type", "") == "text_delta":
                        str_chunk_text: str = getattr(delta, "text", "") or ""
                        if str_chunk_text:
                            dict_stream_state["int_chunk_count"] += 1
                            dict_stream_state["list_text_parts"].append(str_chunk_text)
                            yield str_chunk_text
                elif str_event_type == "message_start":
                    message_obj = getattr(event, "message", None)
                    usage = getattr(message_obj, "usage", None)
                    int_input_tokens: int | None = getattr(usage, "input_tokens", None)
                    if int_input_tokens is not None:
                        dict_stream_state["int_input_tokens"] = int_input_tokens
                    int_cached_tokens: int | None = getattr(
                        usage, "cache_read_input_tokens", None
                    )
                    if int_cached_tokens is not None:
                        dict_stream_state["int_cached_input_tokens"] = int_cached_tokens
                    # Cache writes are reported on the opening message usage.
                    dict_stream_state["dict_cache_write"] = self._cache_write_kwargs(
                        message_obj
                    )
                    # The opening message names the answer's id and model.
                    dict_stream_state["dict_reported"] = provider_reported_kwargs(
                        message_obj
                    )
                elif str_event_type == "message_delta":
                    delta = getattr(event, "delta", None)
                    str_stop_reason: str | None = getattr(delta, "stop_reason", None)
                    if str_stop_reason is not None:
                        dict_stream_state["finish_reason"] = str(str_stop_reason)
                        dict_stream_state["stop_details"] = getattr(
                            delta, "stop_details", None
                        )
                        if str(str_stop_reason) == self.STOP_REASON_REFUSAL:
                            _LOGGER.warning(
                                "Anthropic declined mid-stream for model '%s' "
                                "(stop_reason=refusal); streamed text is partial.",
                                self.completions_model,
                            )
                    usage = getattr(event, "usage", None)
                    int_output_tokens: int | None = getattr(
                        usage, "output_tokens", None
                    )
                    if int_output_tokens is not None:
                        dict_stream_state["int_output_tokens"] = int_output_tokens
            dict_stream_state["bool_completed"] = True

        def _build_summary(provider_elapsed_ms: float) -> AiApiCallResultSummaryModel:
            int_input_tokens: int | None = dict_stream_state["int_input_tokens"]
            int_cached_tokens: int | None = dict_stream_state["int_cached_input_tokens"]
            int_output_tokens: int | None = dict_stream_state["int_output_tokens"]
            # Fold cache reads into the prompt count so cached is a subset of it.
            int_prompt_tokens, _, _ = self._fold_anthropic_prompt_tokens(
                int_input_tokens, int_cached_tokens
            )
            int_total_tokens: int | None = None
            if int_prompt_tokens is not None or int_output_tokens is not None:
                int_total_tokens = (int_prompt_tokens or 0) + (int_output_tokens or 0)
            str_full_text: str = "".join(dict_stream_state["list_text_parts"])
            observed_result: AiApiObservedCompletionsResultModel[str] = (
                AiApiObservedCompletionsResultModel(
                    return_value=str_full_text,
                    raw_output_text=str_full_text,
                    finish_reason=dict_stream_state["finish_reason"],
                    provider_prompt_tokens=int_prompt_tokens,
                    provider_completion_tokens=int_output_tokens,
                    provider_cached_input_tokens=int_cached_tokens,
                    **dict_stream_state["dict_cache_write"],
                    provider_total_tokens=int_total_tokens,
                    **dict_stream_state["dict_reported"],
                    uncharged=self._is_unbilled_stop(
                        dict_stream_state["finish_reason"],
                        dict_stream_state["stop_details"],
                        bool_had_output=dict_stream_state["bool_had_output"],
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

        # Normal return with the observability-wrapped Messages stream.
        return self._execute_streaming_provider_call_with_observability(
            operation="send_prompt_streaming",
            dict_input_metadata=dict_input_metadata,
            callable_open_stream=_open_stream,
            callable_build_result_summary=_build_summary,
            legacy_caller_id=self.user,
        )

    def _count_tokens_provider(
        self,
        prompt: str,
        *,
        other_params: AICompletionsPromptParamsBase | None = None,
    ) -> int:
        """
        Count input tokens via the Messages API count_tokens endpoint.

        Builds the same request shape send_prompt would submit and asks the
        provider to count its input tokens without running inference.

        Args:
            prompt: Validated text prompt to measure.
            other_params: Optional provider-specific parameters.

        Returns:
            Provider-reported input token count.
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

        def _execute_count_tokens() -> AiApiObservedCompletionsResultModel[int]:
            response = self.client.messages.count_tokens(
                model=self.completions_model,
                system=system_prompt,
                messages=[{"role": "user", "content": user_content}],
            )
            int_input_tokens: int = int(getattr(response, "input_tokens", 0))
            # Normal return with the provider-counted input token total.
            return AiApiObservedCompletionsResultModel(
                return_value=int_input_tokens,
                raw_output_text="",
                provider_prompt_tokens=int_input_tokens,
                provider_total_tokens=int_input_tokens,
                dict_metadata={"operation": "count_tokens"},
            )

        observed_result: AiApiObservedCompletionsResultModel[int] = (
            self._execute_provider_call_with_observability(
                capability=self.CLIENT_TYPE_COMPLETIONS,
                operation="count_tokens",
                dict_input_metadata=dict_input_metadata,
                callable_execute=_execute_count_tokens,
                callable_build_result_summary=lambda result, provider_elapsed_ms: self._build_completions_observability_result_summary(
                    observed_result=result,
                    provider_elapsed_ms=provider_elapsed_ms,
                ),
                legacy_caller_id=self.user,
            )
        )
        # Normal return with the caller-facing input token count.
        return observed_result.return_value

    # ── Batch completions (Message Batches API) ─────────────────────────────

    BATCH_ID_PREFIX: ClassVar[str] = "claude:"
    # "All usage is charged at 50 percent of the standard API prices."
    # https://platform.claude.com/docs/en/build-with-claude/batch-processing
    # (read 2026-12-26). Cache read and write multipliers stack with it.
    BATCH_PRICE_MULTIPLIER: ClassVar[Decimal | None] = Decimal("0.5")

    DICT_BATCH_PROCESSING_STATUS: ClassVar[dict[str, AIBatchStatus]] = {
        "in_progress": AIBatchStatus.IN_PROGRESS,
        "canceling": AIBatchStatus.CANCELING,
        "ended": AIBatchStatus.ENDED,
    }

    DICT_BATCH_RESULT_TYPE: ClassVar[dict[str, AIBatchItemStatus]] = {
        "succeeded": AIBatchItemStatus.SUCCEEDED,
        "errored": AIBatchItemStatus.ERRORED,
        "canceled": AIBatchItemStatus.CANCELED,
        "expired": AIBatchItemStatus.EXPIRED,
    }

    def _to_provider_batch_id(self, batch_id: str) -> str:
        """Strip the engine namespace to recover the raw provider batch id."""
        if batch_id.startswith(self.BATCH_ID_PREFIX):
            return batch_id[len(self.BATCH_ID_PREFIX) :]
        return batch_id

    def _canonical_batch_id(self, batch_id: str) -> str:
        """The namespaced batch id, whether the caller passed it or the raw one."""
        # Normal return with the id an AIBatchJob carries.
        return f"{self.BATCH_ID_PREFIX}{self._to_provider_batch_id(batch_id)}"

    def _normalize_batch_job(self, batch: Any) -> AIBatchJob:
        """Map an Anthropic batch object to the provider-agnostic AIBatchJob."""
        counts = getattr(batch, "request_counts", None)
        int_processing: int | None = getattr(counts, "processing", None)
        int_succeeded: int | None = getattr(counts, "succeeded", None)
        int_errored: int | None = getattr(counts, "errored", None)
        int_canceled: int | None = getattr(counts, "canceled", None)
        int_expired: int | None = getattr(counts, "expired", None)
        list_counts: list[int | None] = [
            int_processing,
            int_succeeded,
            int_errored,
            int_canceled,
            int_expired,
        ]
        int_request_count: int | None = None
        if any(value is not None for value in list_counts):
            int_request_count = sum(value or 0 for value in list_counts)
        str_provider_batch_id: str = str(getattr(batch, "id", "") or "")
        str_processing_status: str = str(getattr(batch, "processing_status", "") or "")
        batch_status: AIBatchStatus | None = self.DICT_BATCH_PROCESSING_STATUS.get(
            str_processing_status
        )
        if batch_status is None:
            # An unmapped status is treated as still in progress (so results are
            # not fetched prematurely); log it since it can otherwise poll until
            # the run_batch timeout.
            _LOGGER.warning(
                "Unmapped Anthropic batch processing_status %r for batch %s; "
                "treating as in_progress.",
                str_processing_status,
                str_provider_batch_id,
            )
            batch_status = AIBatchStatus.IN_PROGRESS
        # Normal return with the normalized batch job handle.
        return AIBatchJob(
            batch_id=f"{self.BATCH_ID_PREFIX}{str_provider_batch_id}",
            provider_batch_id=str_provider_batch_id,
            status=batch_status,
            request_count=int_request_count,
            succeeded_count=int_succeeded,
            errored_count=int_errored,
            canceled_count=int_canceled,
            expired_count=int_expired,
            processing_count=int_processing,
            submitted_at_utc=getattr(batch, "created_at", None),
            ended_at_utc=getattr(batch, "ended_at", None),
            provider_engine=self.PROVIDER_ENGINE_CLAUDE,
            provider_model_name=self.completions_model,
        )

    def _normalize_batch_result_item(self, result: Any) -> AIBatchResultItem:
        """Map one Anthropic batch result entry to AIBatchResultItem."""
        str_custom_id: str = str(getattr(result, "custom_id", "") or "")
        inner = getattr(result, "result", None)
        str_result_type: str = str(getattr(inner, "type", "") or "")
        item_status: AIBatchItemStatus = self.DICT_BATCH_RESULT_TYPE.get(
            str_result_type, AIBatchItemStatus.ERRORED
        )
        str_text: str | None = None
        str_error: str | None = None
        int_prompt_tokens: int | None = None
        int_completion_tokens: int | None = None
        int_cached_tokens: int | None = None
        dict_cache_write: dict[str, int | None] = {}
        str_reported_model: str | None = None
        dict_tool_uses: dict[str, int] = {}
        bool_uncharged: bool = False
        if item_status is AIBatchItemStatus.SUCCEEDED:
            message = getattr(inner, "message", None)
            # A refused request is a succeeded result with a stop reason.
            bool_uncharged = self._is_unbilled_response(message)
            dict_tool_uses = self._batch_tool_uses(message)
            # A batch id can be fetched by a client set to another model, so
            # the request is priced as the model its answer names.
            str_reported_model = provider_reported_kwargs(message)[
                "provider_reported_model"
            ]
            str_text = self.pii_middleware.process_output(
                self._extract_response_text(message) if message is not None else ""
            )
            # Index rather than unpack so this survives the usage tuple gaining
            # a cached-token element (finops cached-token work); the first two
            # positions are always (prompt, completion).
            tuple_usage = self._extract_anthropic_usage(message)
            int_prompt_tokens = tuple_usage[0]
            int_completion_tokens = tuple_usage[1]
            int_cached_tokens = tuple_usage[3]
            dict_cache_write = self._cache_write_kwargs(message)
        else:
            error = getattr(inner, "error", None)
            if error is not None:
                str_error = str(getattr(error, "type", "") or "") or str(error)
        # Normal return with the normalized per-request result.
        return AIBatchResultItem(
            custom_id=str_custom_id,
            status=item_status,
            text=str_text,
            error_message=str_error,
            provider_prompt_tokens=int_prompt_tokens,
            provider_completion_tokens=int_completion_tokens,
            provider_cached_input_tokens=int_cached_tokens,
            provider_reported_model=str_reported_model,
            builtin_tool_uses=dict_tool_uses,
            uncharged=bool_uncharged,
            **dict_cache_write,
        )

    def _batch_tool_uses(self, message: Any) -> dict[str, int]:
        """
        The built-in tool uses in one batched answer, by kind name.

        Counted from the content blocks. The search count comes from the usage
        when it is there: a request can ask for its search blocks to be left
        out of the answer (`response_inclusion`).
        """
        dict_uses: dict[str, int] = dict(
            AIToolAdapterAnthropic.report(
                [
                    self._serialize_content_block(block)
                    for block in getattr(message, "content", None) or []
                ]
            ).uses
        )
        int_searches: Any = getattr(
            getattr(getattr(message, "usage", None), "server_tool_use", None),
            "web_search_requests",
            None,
        )
        if isinstance(int_searches, int) and int_searches > 0:
            dict_uses[AIBuiltinToolKind.WEB_SEARCH.value] = int_searches
        # Normal return with the counts; empty when the request ran no tool.
        return dict_uses

    def _submit_batch_provider(self, requests: list[AIBatchRequestItem]) -> AIBatchJob:
        """Create an Anthropic message batch from the request items."""
        list_batch_requests: list[dict[str, Any]] = []
        dict_thinking: dict[str, Any] = {}
        # Loop through request items so each prompt is redacted and shaped for the API.
        for item in requests:
            str_prompt: str = self.pii_middleware.process_input(item.prompt)
            str_system_prompt: str = self._redacted_system_prompt(
                item.system_prompt
                if item.system_prompt is not None
                else AICompletionsPromptParamsBase.DEFAULT_SYSTEM_PROMPT
            )
            dict_params: dict[str, Any] = {
                "model": self.completions_model,
                "max_tokens": item.max_response_tokens or self.SEND_PROMPT_MAX_TOKENS,
                "system": self._build_system_param(
                    str_system_prompt, self._usable_prompt_cache(item.prompt_cache)
                ),
                "messages": [{"role": "user", "content": str_prompt}],
            }
            # The same mapping a single call gets, at the item's level.
            dict_thinking_fields: dict[str, Any] = self._thinking_request_kwargs(
                (
                    AICompletionsPromptParamsBase(thinking=item.thinking)
                    if item.thinking is not None
                    else None
                ),
                max_tokens=int(dict_params["max_tokens"]),
            )
            dict_params.update(dict_thinking_fields)
            if self._last_thinking is not None:
                dict_thinking[item.custom_id] = self._last_thinking
            list_batch_requests.append(
                {"custom_id": item.custom_id, "params": dict_params}
            )
        batch = self._mapped_batch_call(
            lambda: self.client.messages.batches.create(requests=list_batch_requests)
        )
        # Normal return with the submitted job and each request's thinking.
        return self._normalize_batch_job(batch).model_copy(
            update={"thinking": dict_thinking}
        )

    def _get_batch_provider(self, batch_id: str) -> AIBatchJob:
        """Retrieve current status for an Anthropic message batch."""
        str_provider_id: str = self._to_provider_batch_id(batch_id)
        batch = self._mapped_batch_call(
            lambda: self.client.messages.batches.retrieve(str_provider_id)
        )
        # Normal return with the refreshed batch job.
        return self._normalize_batch_job(batch)

    def _cancel_batch_provider(self, batch_id: str) -> AIBatchJob:
        """Request cancellation of an Anthropic message batch."""
        str_provider_id: str = self._to_provider_batch_id(batch_id)
        batch = self._mapped_batch_call(
            lambda: self.client.messages.batches.cancel(str_provider_id)
        )
        # Normal return with the batch job after requesting cancellation.
        return self._normalize_batch_job(batch)

    def _get_batch_results_provider(self, batch_id: str) -> list[AIBatchResultItem]:
        """Stream and normalize results for an ended Anthropic message batch."""
        str_provider_id: str = self._to_provider_batch_id(batch_id)
        # Normal return with the per-request batch results, read in full
        # inside the mapped call, since the stream can fail mid-read.
        return self._mapped_batch_call(
            lambda: [
                self._normalize_batch_result_item(result)
                for result in self.client.messages.batches.results(str_provider_id)
            ]
        )

    def _mapped_batch_call(self, callable_call: Callable[[], Any]) -> Any:
        """
        Runs one Message Batches SDK call, so a status, timeout, or
        connection failure raises AiProviderRequestError as every other
        Claude call does.

        Raises:
            AiProviderRequestError: The SDK reported the failure.
        """
        try:
            # Normal return with the SDK's result.
            return callable_call()
        except Exception as exception:
            self._raise_request_error(exception)
            raise


class _StreamedBlock(SimpleNamespace):
    """A content block rebuilt from a Messages stream; dumps as its dict."""

    def model_dump(self, **_: Any) -> dict[str, Any]:
        """The block as a replayable dictionary; takes the SDK's options."""
        # Normal return with a copy of the block's fields.
        return dict(vars(self))


class _MessageStreamAccumulator:
    """
    Rebuilds a Messages response from its stream events: the content blocks
    (text, thinking with its signature, tool calls with their JSON input),
    the stop reason, and usage. Turns each text or thinking delta into a
    stream event for the caller.
    """

    def __init__(self) -> None:
        self.list_blocks: list[dict[str, Any]] = []
        self.dict_partial_json: dict[int, list[str]] = {}
        self.stop_reason: str | None = None
        # On a refusal, its category: part of what decides if it is billed.
        self.stop_details: Any = None
        self.start_usage: Any = None
        # Usage from message_delta: the turn's final counts. A turn that ran
        # built-in tools reads their results as input after message_start.
        self.final_usage: Any = None
        # The code execution sandbox the turn ran in, when it used one.
        self.container: Any = None
        self.dict_reported: dict[str, str | None] = provider_reported_kwargs(None)
        self.output_tokens: int | None = None
        self.int_chunk_count: int = 0
        # Characters the model wrote: text, thinking, and tool call input.
        self.int_received_chars: int = 0
        self.bool_completed: bool = False
        # True once the provider's terminal event (message_stop) arrived.
        self.bool_message_stop: bool = False
        # Tool calls whose streamed input did not parse as a JSON object,
        # as (name, id). A turn with any is refused, never handed over with
        # empty arguments.
        self.list_incomplete_tool_calls: list[tuple[str, str]] = []

    @staticmethod
    def _start_block(content_block: Any) -> dict[str, Any]:
        """The opening dictionary for one content_block_start."""
        model_dump: Any = getattr(content_block, "model_dump", None)
        if callable(model_dump):
            try:
                # Only the fields sent; see _serialize_content_block.
                dict_block: Any = model_dump(exclude_unset=True)
                if isinstance(dict_block, dict):
                    # Early return with the SDK's own block shape.
                    return dict_block
            except TypeError:
                pass
        str_type: str = str(getattr(content_block, "type", "") or "")
        if str_type == "tool_use":
            # Early return with an empty tool call to fill from JSON deltas.
            return {
                "type": "tool_use",
                "id": str(getattr(content_block, "id", "") or ""),
                "name": str(getattr(content_block, "name", "") or ""),
                "input": {},
            }
        if str_type == "thinking":
            # Early return with an empty thinking block to fill.
            return {"type": "thinking", "thinking": "", "signature": ""}
        if str_type == "redacted_thinking":
            # Early return with the opaque redacted block as sent.
            return {
                "type": "redacted_thinking",
                "data": str(getattr(content_block, "data", "") or ""),
            }
        # Normal return with a text block (or an unknown type) to fill.
        return {"type": str_type or "text", "text": ""}

    def _block_at(self, int_index: int) -> dict[str, Any]:
        """The block at a stream index, opening a text block if none came."""
        while len(self.list_blocks) <= int_index:
            self.list_blocks.append({"type": "text", "text": ""})
        # Normal return with the block.
        return self.list_blocks[int_index]

    def add(self, event: Any) -> AIConversationStreamEvent | None:
        """Takes one stream event; returns the caller's event for a delta."""
        str_type: str = str(getattr(event, "type", "") or "")
        int_index: Any = getattr(event, "index", None)
        int_at: int = int_index if isinstance(int_index, int) else 0
        if str_type == "message_start":
            message: Any = getattr(event, "message", None)
            self.start_usage = getattr(message, "usage", None)
            self.container = getattr(message, "container", None)
            # The opening message names the answer's id and model.
            self.dict_reported = provider_reported_kwargs(message)
        elif str_type == "content_block_start":
            dict_block: dict[str, Any] = self._start_block(
                getattr(event, "content_block", None)
            )
            if dict_block.get("type") == "tool_use":
                dict_block["input"] = {}
            self._block_at(int_at)
            self.list_blocks[int_at] = dict_block
        elif str_type == "content_block_delta":
            delta: Any = getattr(event, "delta", None)
            str_delta_type: str = str(getattr(delta, "type", "") or "")
            dict_block = self._block_at(int_at)
            if str_delta_type == "text_delta":
                str_text: str = getattr(delta, "text", "") or ""
                dict_block["text"] = (dict_block.get("text") or "") + str_text
                self.int_received_chars += len(str_text)
                if str_text:
                    self.int_chunk_count += 1
                    # Early return with the text piece.
                    return AIConversationStreamEvent(text=str_text)
            elif str_delta_type == "thinking_delta":
                str_thought: str = getattr(delta, "thinking", "") or ""
                dict_block["thinking"] = (
                    dict_block.get("thinking") or ""
                ) + str_thought
                self.int_received_chars += len(str_thought)
                if str_thought:
                    # Early return with the thinking piece.
                    return AIConversationStreamEvent(thinking=str_thought)
            elif str_delta_type == "signature_delta":
                dict_block["signature"] = (dict_block.get("signature") or "") + (
                    getattr(delta, "signature", "") or ""
                )
            elif str_delta_type == "input_json_delta":
                str_piece: str = getattr(delta, "partial_json", "") or ""
                self.dict_partial_json.setdefault(int_at, []).append(str_piece)
                self.int_received_chars += len(str_piece)
            elif str_delta_type == "citations_delta":
                # A page the text cites (built-in web tools); kept on the
                # block so the turn replays and reports its sources.
                citation: Any = getattr(delta, "citation", None)
                model_dump: Any = getattr(citation, "model_dump", None)
                dict_citation: Any = model_dump() if callable(model_dump) else citation
                if isinstance(dict_citation, dict):
                    list_citations: list[Any] = list(dict_block.get("citations") or [])
                    list_citations.append(dict_citation)
                    dict_block["citations"] = list_citations
        elif str_type == "content_block_stop":
            self._close_tool_input(int_at)
        elif str_type == "message_delta":
            delta = getattr(event, "delta", None)
            str_stop: Any = getattr(delta, "stop_reason", None)
            if str_stop is not None:
                self.stop_reason = str(str_stop)
                self.stop_details = getattr(delta, "stop_details", None)
            self.container = getattr(delta, "container", None) or self.container
            self.final_usage = getattr(event, "usage", None)
            int_output: Any = getattr(self.final_usage, "output_tokens", None)
            if isinstance(int_output, int):
                self.output_tokens = int_output
        elif str_type == "message_stop":
            self.bool_message_stop = True
        # Normal return: this event carries nothing for the caller.
        return None

    def _close_tool_input(self, int_index: int) -> None:
        """Parses a finished tool call's streamed JSON input."""
        list_parts: list[str] | None = self.dict_partial_json.pop(int_index, None)
        if list_parts is None or int_index >= len(self.list_blocks):
            # Early return: not a tool call with streamed input.
            return
        str_json: str = "".join(list_parts).strip()
        parsed: Any
        try:
            parsed = json.loads(str_json) if str_json else {}
        except json.JSONDecodeError:
            parsed = None
        dict_block: dict[str, Any] = self.list_blocks[int_index]
        if not isinstance(parsed, dict):
            # Cut off (max_tokens) or malformed: the arguments are unknown.
            if dict_block.get("type") == "tool_use":
                # Only a call the caller runs is refused for it; a blocking
                # turn also returns when a provider-run tool was cut off.
                self.list_incomplete_tool_calls.append(
                    (str(dict_block.get("name") or ""), str(dict_block.get("id") or ""))
                )
            parsed = {}
        dict_block["input"] = parsed

    def raise_if_incomplete(self) -> None:
        """
        Refuses a finished stream whose tool call input was cut off or not
        valid JSON. Handing it over with empty arguments would let a caller
        run the tool on input the model never wrote.

        Raises:
            AiProviderRequestError: A tool call's input is incomplete.
        """
        # Loop over tool calls the stream never closed; each is judged too.
        for int_index in list(self.dict_partial_json):
            self._close_tool_input(int_index)
        bool_cut_off: bool = (
            self.stop_reason in AiAnthropicCompletions.FROZENSET_CUT_OFF_STOP_REASONS
        )
        bool_refused: bool = (
            self.stop_reason == AiAnthropicCompletions.STOP_REASON_REFUSAL
        )
        if (bool_cut_off or bool_refused) and self.list_blocks:
            dict_last: dict[str, Any] = self.list_blocks[-1]
            tuple_last: tuple[str, str] = (
                str(dict_last.get("name") or ""),
                str(dict_last.get("id") or ""),
            )
            if (
                dict_last.get("type") == "tool_use"
                and tuple_last not in self.list_incomplete_tool_calls
                and (bool_cut_off or not dict_last.get("input"))
            ):
                # The turn was cut off while writing this call. Its input
                # may parse (an empty first delta parses as {}) and still not
                # be what the model meant: the same rule as a blocking turn.
                # A refusal leaves a call with input whole.
                self.list_incomplete_tool_calls.append(tuple_last)
        if not self.list_incomplete_tool_calls:
            # Early return: every tool call parsed and none was cut off.
            return
        str_calls: str = ", ".join(
            f"{str_name} ({str_id})"
            for str_name, str_id in self.list_incomplete_tool_calls
        )
        str_hint: str = (
            " The turn hit max_response_tokens or the context window; raise "
            "max_response_tokens or shorten the history, and retry."
            if bool_cut_off
            else ""
        )
        raise AiProviderRequestError(
            f"Claude's streamed tool call input is incomplete for {str_calls} "
            f"(stop_reason {self.stop_reason!r}).{str_hint}",
            provider_engine="claude",
            fallback_reason=None,
        )

    def response(self) -> Any:
        """The rebuilt Messages response, complete or as far as it got."""
        # Loop over tool calls the stream left open (an abandoned stream).
        for int_index in list(self.dict_partial_json):
            self._close_tool_input(int_index)

        def _count(name: str) -> int | None:
            # Loop over the final counts first, then the opening ones.
            for usage_source in (self.final_usage, self.start_usage):
                value: Any = getattr(usage_source, name, None)
                if isinstance(value, int):
                    # Early return with the latest count.
                    return value
            # Normal return: the stream reported none.
            return None

        usage: SimpleNamespace = SimpleNamespace(
            input_tokens=_count("input_tokens"),
            cache_read_input_tokens=_count("cache_read_input_tokens"),
            cache_creation_input_tokens=_count("cache_creation_input_tokens"),
            cache_creation=getattr(self.start_usage, "cache_creation", None),
            output_tokens=self.output_tokens,
        )
        # Normal return with a response-shaped namespace.
        return SimpleNamespace(
            content=[_StreamedBlock(**dict_block) for dict_block in self.list_blocks],
            stop_reason=self.stop_reason,
            stop_details=self.stop_details,
            usage=usage,
            container=self.container,
            id=self.dict_reported["provider_response_id"],
            model=self.dict_reported["provider_reported_model"],
        )
