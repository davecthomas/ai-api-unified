# ai_bedrock_completions.py

import asyncio
import itertools
import json
import logging
import re
import threading
from collections import OrderedDict
from collections.abc import Iterator
from datetime import date
from typing import Any, ClassVar, Type

from pydantic import ValidationError

from ..ai_completions_exceptions import StructuredResponseTokenLimitError
from ..thinking import (
    CLAUDE_CLASS_ALWAYS_ON,
    CLAUDE_CLASS_BUDGET,
    THINKING_REASON_FORCED_TOOL_CHOICE,
    THINKING_TEXT_REQUESTED,
    THINKING_REASON_NO_CONTROL,
    AIThinkingLevel,
    claude_thinking_capabilities,
    claude_thinking_class,
    claude_thinking_request_fields,
    nova_thinking_capabilities,
    nova_thinking_request_fields,
)
from .ai_bedrock_streams import (
    ConverseTurnRebuilder,
    bedrock_stream_interrupter,
    delta_has_content,
)
from .ai_bedrock_tools import SERVER_TOOL_USE_TYPE, AIToolAdapterBedrock
from .ai_conversation_stream import OpenTurnStream, stream_conversation_turn
from .ai_tool_adapter import AIToolRequest
from .claude_refusals import has_output, is_unbilled_refusal
from ..builtin_tools import (
    AIBuiltinToolReport,
    builtin_tools_for_call,
    uses_metadata,
)
from ..conversation_media import (
    MEDIA_KIND_IMAGE,
    MEDIA_KIND_PDF,
    is_neutral_content,
    neutral_parts,
)
from ..ai_base import (
    TEMPERATURE_REASON_MODEL_REJECTS,
    TEMPERATURE_REASON_THINKING_ON,
    AI_TOOL_CHOICE_ANY,
    AIBaseCompletions,
    AiApiObservedCompletionsResultModel,
    provider_reported_kwargs,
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
    RETRY_POLICY_DEFAULT,
    RETRY_POLICY_NONE,
    StreamInterrupter,
    SupportedDataType,
    normalize_retry_policy,
    register_stream_closer,
    resolve_retry_policy,
)
from botocore.config import Config
from botocore.eventstream import ParserError as EventStreamParserError
from botocore.exceptions import ReadTimeoutError
from urllib3.exceptions import HTTPError as Urllib3Error
from urllib3.exceptions import TimeoutError as Urllib3TimeoutError

from ..ai_bedrock_base import AIBedrockBase, BotoCoreError, ClientError
from ..ai_provider_exceptions import (
    AiFallbackReason,
    classify_fallback_reason_by_status,
    classify_transport_fallback_reason,
    AiProviderCapabilityUnsupportedError,
    AiProviderRequestError,
)
from ..middleware.observability_runtime import (
    AiApiCallResultSummaryModel,
    ObservabilityMetadataValue,
)
from ..middleware.stream_usage_estimate import request_char_count
from ..engine_models import (
    DEFAULT_BEDROCK_COMPLETIONS_MODEL,
    TUPLE_BEDROCK_COMPLETIONS_MODELS,
    TUPLE_BEDROCK_STRUCTURED_OUTPUT_MODEL_MARKERS,
)
from ..pricing.pricing_registry import (
    PROVIDER_BEDROCK,
    enforce_model_lifecycle,
    get_model_pricing,
)
from ..util.claude_output_schema import build_claude_output_schema
from ..util.env_settings import EnvSettings

_LOGGER: logging.Logger = logging.getLogger(__name__)

# Converse's inline limits per image and per document (AWS Bedrock docs).
INT_CONVERSE_MAX_IMAGE_BYTES: int = 3_750_000
INT_CONVERSE_MAX_DOCUMENT_BYTES: int = 4_500_000
# How Converse reports a Claude refusal, and the path of its details (AWS
# "Fallback credit for refused requests").
STOP_REASON_CONTENT_FILTERED: str = "content_filtered"
REFUSAL_DETAILS_PATH: str = "/stop_details"
# Converse refuses a request with more response field paths than this.
INT_CONVERSE_MAX_RESPONSE_FIELD_PATHS: int = 10


class AICompletionsCapabilitiesBedrock(AICompletionsCapabilitiesBase):
    """
    Bedrock-specific completions capabilities.

    Based on https://docs.aws.amazon.com/bedrock/latest/userguide/conversation-inference.html

    supports_prompt_cache_1h_ttl is True when the model's cachePoint accepts
    the 1-hour TTL.
    """

    supports_prompt_cache_1h_ttl: bool = False

    # Model families with Converse toolConfig support that this engine maps.
    # DeepSeek V3.x, Qwen3, and GLM tool calling was verified live on
    # 2026-09-25; DeepSeek R1 rejects toolConfig, so only "deepseek.v3" matches.
    # Amazon Ergo lists client-side tool use on its model card.
    TUPLE_TOOL_USE_MODEL_MARKERS: ClassVar[tuple[str, ...]] = (
        "nova",
        "amazon.ergo",
        "anthropic.claude",
        "deepseek.v3",
        "qwen.qwen3",
        "zai.glm",
    )
    TUPLE_STRUCTURED_OUTPUT_MODEL_MARKERS: ClassVar[tuple[str, ...]] = (
        TUPLE_BEDROCK_STRUCTURED_OUTPUT_MODEL_MARKERS
    )
    # Open-weight families served on Bedrock: text-only input, and no
    # CountTokens support (both per the Bedrock model cards, and CountTokens
    # verified live on 2026-09-25). Amazon Ergo is open-weight too: its card
    # lists text input only and no CountTokens.
    TUPLE_OPEN_WEIGHT_MODEL_MARKERS: ClassVar[tuple[str, ...]] = (
        "deepseek.",
        "qwen.",
        "zai.glm",
        "amazon.ergo",
    )
    # Models whose strict_schema_prompt goes through native structured output,
    # when they have it. The Claude 5 models have it too but keep the plain
    # request, because this route takes no images, drops the call's thinking
    # level, and holds the schema to AWS's limits.
    TUPLE_NATIVE_STRICT_SCHEMA_MODEL_MARKERS: ClassVar[tuple[str, ...]] = (
        *TUPLE_OPEN_WEIGHT_MODEL_MARKERS,
        "claude-opus-4-6",
    )
    # Models that reject an assistant prefill (the last turn must be the
    # user's). "claude-opus-5" also matches opus-5-5 and 5-6,
    # "claude-sonnet-5" sonnet-5-5 and 5-6, and "claude-fable-5" fable-5-1
    # and fable-5-2.
    TUPLE_NO_PREFILL_MODEL_MARKERS: ClassVar[tuple[str, ...]] = (
        "claude-opus-4-6",
        "claude-sonnet-4-6",
        "claude-opus-4-7",
        "claude-opus-4-8",
        "claude-opus-5",
        "claude-sonnet-5",
        "claude-haiku-5",
        "claude-fable-5",
        "deepseek.r1",
    )
    # Models that reject non-default sampling parameters (temperature, top_p).
    # Amazon Ergo rejects either field at any value (verified live on
    # 2026-12-09).
    TUPLE_NO_SAMPLING_PARAMS_MODEL_MARKERS: ClassVar[tuple[str, ...]] = (
        "claude-opus-4-7",
        "claude-opus-4-8",
        "claude-opus-5",
        "claude-sonnet-5",
        "claude-haiku-5",
        "claude-fable-5",
        "amazon.ergo",
    )
    # Models that reason before answering (Bedrock model cards).
    TUPLE_REASONING_MODEL_MARKERS: ClassVar[tuple[str, ...]] = (
        "deepseek.r1",
        "qwen.qwen3-next",
        "qwen.qwen3-32b",
        "qwen.qwen3-235b",
        "zai.glm-5.3",
        "zai.glm-5.4",
        "amazon.ergo",
    )
    # Models that reject a forced toolChoice; they run tool use on auto only.
    TUPLE_NO_FORCED_TOOL_CHOICE_MODEL_MARKERS: ClassVar[tuple[str, ...]] = (
        "claude-fable-5-2",
        "claude-fable-5-1",
        "claude-opus-5-6",
        "claude-opus-5-5",
        "claude-sonnet-5-6",
        "claude-sonnet-5-5",
    )
    # Models that also accept the 1-hour cachePoint TTL; see
    # https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html
    # "claude-opus-5" also matches opus-5-5 and 5-6, "claude-sonnet-5"
    # sonnet-5-5 and 5-6, and "claude-fable-5" fable-5-1 and fable-5-2.
    TUPLE_PROMPT_CACHE_1H_TTL_MODEL_MARKERS: ClassVar[tuple[str, ...]] = (
        "claude-haiku-4-5",
        "claude-sonnet-4-5",
        "claude-sonnet-4-6",
        "claude-opus-4-5",
        "claude-opus-4-6",
        "claude-opus-4-7",
        "claude-opus-4-8",
        "claude-opus-5",
        "claude-sonnet-5",
        "claude-haiku-5",
        "claude-fable-5",
        "claude-mythos-5",
    )
    # Models that accept Converse cachePoint blocks (explicit prompt caching;
    # same AWS page). Nova's checkpoints take the default 5-minute TTL only;
    # Amazon Ergo's card lists implicit and explicit caching with a 30-minute
    # cache-write TTL.
    TUPLE_PROMPT_CACHE_MODEL_MARKERS: ClassVar[tuple[str, ...]] = (
        TUPLE_PROMPT_CACHE_1H_TTL_MODEL_MARKERS
        + (
            "claude-3-7-sonnet",
            "claude-3-5-sonnet-20241022-v2",
            "nova",
            "amazon.ergo",
        )
    )
    # Models with Amazon's web search system tool (nova_grounding): Nova 2,
    # through a US cross-region inference profile. Nova 1 rejects the tool
    # (verified live on 2026-12-13), and AWS runs it in US regions only.
    TUPLE_WEB_GROUNDING_MODEL_MARKERS: ClassVar[tuple[str, ...]] = ("nova-2",)
    STR_US_INFERENCE_PROFILE_PREFIX: ClassVar[str] = "us."
    # Training-data cutoffs the Bedrock model cards state.
    DICT_KNOWLEDGE_CUTOFF_MODEL_MARKERS: ClassVar[dict[str, date]] = {
        "amazon.ergo": date(2026, 5, 1),
    }

    @classmethod
    def for_model(
        cls,
        model_name: str,
        *,
        context_window_length: int,
    ) -> "AICompletionsCapabilitiesBedrock":
        """Create capabilities instance for the requested Bedrock model."""
        normalized_name: str = model_name.strip().lower()
        # Tool use and structured output are per-model on Bedrock: toolConfig
        # is mapped for Nova and Claude families; outputConfig structured
        # output only for the models AWS supports. boto3 has no async client,
        # so the async variants run the synchronous call on a worker thread.
        bool_supports_tool_use: bool = any(
            marker in normalized_name for marker in cls.TUPLE_TOOL_USE_MODEL_MARKERS
        )
        bool_supports_structured_output: bool = any(
            marker in normalized_name
            for marker in cls.TUPLE_STRUCTURED_OUTPUT_MODEL_MARKERS
        )
        bool_open_weight: bool = any(
            marker in normalized_name for marker in cls.TUPLE_OPEN_WEIGHT_MODEL_MARKERS
        )
        bool_prompt_cache: bool = any(
            marker in normalized_name for marker in cls.TUPLE_PROMPT_CACHE_MODEL_MARKERS
        )
        list_data_types: list[SupportedDataType] = (
            [SupportedDataType.TEXT]
            if bool_open_weight
            else [SupportedDataType.TEXT, SupportedDataType.IMAGE]
        )
        # Normal return with Bedrock capabilities; every chat model this client
        # targets streams via the ConverseStream API, and all but the
        # open-weight families support the provider-side CountTokens operation.
        return cls(
            context_window_length=context_window_length,
            knowledge_cutoff_date=next(
                (
                    date_cutoff
                    for str_marker, date_cutoff in cls.DICT_KNOWLEDGE_CUTOFF_MODEL_MARKERS.items()
                    if str_marker in normalized_name
                ),
                None,
            ),
            reasoning=any(
                marker in normalized_name
                for marker in cls.TUPLE_REASONING_MODEL_MARKERS
            ),
            supported_data_types=list_data_types,
            # Open-weight families (DeepSeek, Qwen, GLM, Ergo) read text only.
            accepts_conversation_images=not bool_open_weight,
            supports_streaming=True,
            supports_async=True,
            supports_token_counting=not bool_open_weight,
            supports_tool_use=bool_supports_tool_use,
            # Converse's system tools; see ai_bedrock_tools.py. A native
            # tool needs a model that takes tools at all.
            **{
                **AIToolAdapterBedrock.capability_fields(normalized_name),
                "supports_native_builtin_tools": bool_supports_tool_use,
            },
            supports_structured_output=bool_supports_structured_output,
            # AWS documents implicit caching for Nova, Ergo, and the Claude models
            # that support prompt caching, which is the same set that accepts
            # cachePoint blocks.
            implicit_prompt_caching=bool_prompt_cache,
            supports_prompt_cache_hint=bool_prompt_cache,
            supports_prompt_cache_1h_ttl=any(
                marker in normalized_name
                for marker in cls.TUPLE_PROMPT_CACHE_1H_TTL_MODEL_MARKERS
            ),
            pricing=get_model_pricing(PROVIDER_BEDROCK, model_name),
            # Thinking levels map to Claude's and Nova 2's own controls through
            # additionalModelRequestFields; AWS documents no comparable
            # control for the other families on Converse. Amazon Ergo always
            # reasons, and Converse ignores its Chat Completions
            # reasoning_effort field (even an invalid value; verified live on
            # 2026-12-09), so it reports reasoning with no thinking control.
            thinking=(
                claude_thinking_capabilities(normalized_name)
                if "claude" in normalized_name
                else nova_thinking_capabilities(normalized_name)
            ),
        )


class AiBedrockCompletions(AIBedrockBase, AIBaseCompletions):
    """
    Completion client for Amazon Bedrock via the Converse API, with
    structured-output prompts.
    """

    DEFAULT_COMPLETIONS_MODEL: ClassVar[str] = DEFAULT_BEDROCK_COMPLETIONS_MODEL
    # The Claude thinking fields (and other families' reasoning switches)
    # ride in additionalModelRequestFields on Converse.
    TUPLE_NATIVE_THINKING_OPTION_PATHS: ClassVar[tuple[tuple[str, ...], ...]] = (
        ("additionalModelRequestFields", "thinking"),
        ("additionalModelRequestFields", "output_config"),
        ("additionalModelRequestFields", "reasoning_config"),
        ("additionalModelRequestFields", "reasoningConfig"),
    )

    def __init__(
        self, model: str = "", *, retry_policy: str | None = None, **kwargs: Any
    ):
        settings = EnvSettings()
        resolved_model: str = (
            model
            if model
            else settings.get("COMPLETIONS_MODEL_NAME", self.DEFAULT_COMPLETIONS_MODEL)
        )
        self.completions_model: str = resolved_model
        enforce_model_lifecycle(PROVIDER_BEDROCK, resolved_model)
        self.retry_policy: str = resolve_retry_policy(
            str_explicit=retry_policy,
            object_configured=settings.get(
                "COMPLETIONS_RETRY_POLICY", RETRY_POLICY_DEFAULT
            ),
        )
        AIBedrockBase.__init__(self, model=resolved_model, **kwargs)
        AIBaseCompletions.__init__(self, model=resolved_model, **kwargs)
        # A caller-supplied client cannot be rebuilt with another timeout.
        self._bool_injected_client: bool = kwargs.get("bedrock_client") is not None
        # Runtime clients per per-call timeout; see _client_for_call.
        self._dict_timeout_clients: OrderedDict[float, Any] = OrderedDict()
        self._lock_timeout_clients: threading.Lock = threading.Lock()
        # Reuse the existing retry schedule from the base but allow overrides via kwargs
        custom_backoff: list[float] | None = kwargs.get("backoff_delays")
        if custom_backoff is not None:
            self.backoff_delays = custom_backoff
        if self.retry_policy == RETRY_POLICY_NONE:
            # A single-entry schedule collapses every engine retry loop to one
            # attempt. botocore's own retry config is client-level; set the
            # standard AWS_MAX_ATTEMPTS=1 environment variable to disable it.
            self.backoff_delays = [0.0]

    @property
    def max_context_tokens(self) -> int:
        """
        Look up the Bedrock model context window for the current model_name.
        Falls back to 0 if unknown (i.e. no guard will occur).
        """
        return self.DICT_CONTEXT_WINDOWS.get(self.completions_model, 0)

    # Context windows in tokens, from the Bedrock model cards. Nova 2 and
    # the Claude 5.x models accept on-demand traffic only through a geo or
    # global inference profile, so the us. profile IDs are cataloged. Amazon
    # Ergo has no in-Region inference either: the us. profile serves US
    # Regions and global. every other enabled Region, at a lower price.
    DICT_CONTEXT_WINDOWS: dict[str, int] = {
        "us.amazon.ergo-1.0": 1_000_000,
        "global.amazon.ergo-1.0": 1_000_000,
        "deepseek.v3.2": 164_000,
        "us.deepseek.r1-v1:0": 128_000,
        "qwen.qwen3-next-80b-a3b": 256_000,
        "qwen.qwen3-235b-a22b-2507-v1:0": 256_000,
        "qwen.qwen3-coder-next": 256_000,
        "qwen.qwen3-32b-v1:0": 32_000,
        "us.zai.glm-5.4": 1_000_000,
        "global.zai.glm-5.4": 1_000_000,
        "us.zai.glm-5.3": 1_000_000,
        "global.zai.glm-5.3": 1_000_000,
        "zai.glm-5": 200_000,
        "zai.glm-4.7": 203_000,
        "zai.glm-4.7-flash": 203_000,
        "us.amazon.nova-2-lite-v1:0": 1_000_000,
        "amazon.nova-micro-v1:0": 128_000,
        "amazon.nova-lite-v1:0": 300_000,
        "amazon.nova-pro-v1:0": 300_000,
        "amazon.nova-premier-v1:0": 1_000_000,
        "us.anthropic.claude-fable-5-2": 1_000_000,
        "us.anthropic.claude-fable-5-1": 1_000_000,
        "us.anthropic.claude-opus-5-6": 1_000_000,
        "us.anthropic.claude-sonnet-5-6": 1_000_000,
        "us.anthropic.claude-opus-5-5": 1_000_000,
        "us.anthropic.claude-sonnet-5-5": 1_000_000,
        "us.anthropic.claude-haiku-5-5": 1_000_000,
        "us.anthropic.claude-opus-5": 1_000_000,
        "us.anthropic.claude-sonnet-5": 1_000_000,
        "us.anthropic.claude-3-5-haiku-20241022-v1:0": 200_000,
    }

    @property
    def list_model_names(self) -> list[str]:
        # Normal return with the engine's catalog.
        return list(TUPLE_BEDROCK_COMPLETIONS_MODELS)

    # Converse's tool shapes and its catalog of built-in tools.
    TOOL_ADAPTER: ClassVar[type[AIToolAdapterBedrock]] = AIToolAdapterBedrock

    @property
    def capabilities(self) -> AICompletionsCapabilitiesBedrock:
        """
        Return model capabilities for the current Bedrock model, less the
        built-in tools models.json denies.
        """
        capabilities: AICompletionsCapabilitiesBedrock = (
            AICompletionsCapabilitiesBedrock.for_model(
                self.completions_model,
                context_window_length=self.max_context_tokens,
            )
        )
        dict_builtin: dict[str, Any] = self._builtin_tool_capabilities()
        dict_builtin["supports_native_builtin_tools"] = (
            capabilities.supports_native_builtin_tools
        )
        # Normal return with the policy applied.
        return capabilities.model_copy(update=dict_builtin)

    @staticmethod
    def _join_converse_text(list_content: list[dict[str, Any]] | None) -> str | None:
        """
        Joins every text block of a Converse message, skipping reasoning and
        tool blocks. Returns None when the message has no text block, since
        reasoning models may put a reasoningContent block before the answer.
        """
        list_text_parts: list[str] = [
            str(dict_block.get("text") or "")
            for dict_block in list_content or []
            if "text" in dict_block
        ]
        if not list_text_parts:
            # Early return because the message carries no text.
            return None
        # Normal return with the concatenated answer text.
        return "".join(list_text_parts)

    def _extract_json_text_from_converse_response(self, resp: dict[str, Any]) -> str:
        content = resp.get("output", {}).get("message", {}).get("content", [])
        str_text: str | None = self._join_converse_text(content)
        if str_text is None:
            raise RuntimeError("No text in response")
        return str_text

    @staticmethod
    def _extract_json_payload(str_text: str) -> str:
        """
        Pulls the JSON value out of a reply produced without a prefill, which
        may wrap it in a code fence or surround it with prose.
        """
        str_stripped: str = str_text.strip()
        if str_stripped.startswith("```"):
            str_stripped = (
                str_stripped.split("\n", 1)[1] if "\n" in str_stripped else ""
            )
            str_stripped = str_stripped.rsplit("```", 1)[0].strip()
        if str_stripped[:1] in ("{", "["):
            # Early return: the reply is already bare JSON.
            return str_stripped
        int_start: int = str_stripped.find("{")
        int_end: int = str_stripped.rfind("}")
        if int_start == -1 or int_end <= int_start:
            # Early return: no object found; let json.loads report it.
            return str_stripped
        # Normal return with the outermost object.
        return str_stripped[int_start : int_end + 1]

    def _strict_schema_via_structured_output(
        self,
        prompt: str,
        response_model: Type[AIStructuredPrompt],
        max_response_tokens: int,
        *,
        other_params: AICompletionsPromptParamsBase | None,
    ) -> AIStructuredPrompt:
        """
        strict_schema_prompt for models that need Converse outputConfig
        instead of the prefill and stop-sequence path.

        Raises:
            AiProviderCapabilityUnsupportedError: When the model has no native
                structured output either.
            ValueError: When images are attached or no JSON came back.
            StructuredResponseTokenLimitError: When the output was truncated.
        """
        if not self.capabilities.supports_structured_output:
            raise AiProviderCapabilityUnsupportedError(
                f"{type(self).__name__} model '{self.model_name}' does not support "
                "strict_schema_prompt: it rejects the assistant prefill and stop "
                "sequence that method relies on and has no native structured "
                "output. Use send_prompt and parse the JSON yourself."
            )
        if other_params is not None and other_params.has_included_media:
            raise ValueError(
                f"Model '{self.model_name}' accepts text only; remove the image "
                "attachments."
            )
        structured_result: AIStructuredOutputResult = self.send_structured_output(
            prompt,
            response_model=response_model,
            system_prompt=(
                other_params.system_prompt if other_params is not None else None
            ),
            max_response_tokens=max_response_tokens,
            prompt_cache=self._resolve_prompt_cache_hint(other_params),
        )
        if structured_result.data is None:
            if structured_result.finish_reason is AIFinishReason.LENGTH:
                self._raise_structured_token_limit_error(
                    provider_name=self.PROVIDER_VENDOR_BEDROCK,
                    model_name=self.completions_model,
                    max_response_tokens=max_response_tokens,
                    finish_reason=structured_result.finish_reason.value,
                    raw_output_text=structured_result.raw_text,
                )
            raise ValueError(
                f"Bedrock model '{self.model_name}' returned no structured output "
                f"(finish_reason={structured_result.finish_reason.value})."
            )
        # Normal return with the validated response model.
        return response_model.model_validate(structured_result.data)

    # maxTokens for a text call with no caller cap on a budget-era Claude
    # model: room for the smallest budget (1024) plus the answer reserve.
    BUDGET_DEFAULT_MAX_TOKENS: ClassVar[int] = 4096

    # The smallest maxTokens a call with no caller cap sends, per model. Amazon
    # Ergo's card says to keep it at 8192 or more, since its reasoning is
    # drawn from the same budget; a smaller default returns no answer.
    DICT_DEFAULT_MAX_TOKENS_FLOOR_MODEL_MARKERS: ClassVar[dict[str, int]] = {
        "amazon.ergo": 8192,
    }

    # maxTokens for a turn with a Converse system tool and no caller cap.
    # Nova 2 reasons before and after the tool runs, within the same limit;
    # the engine's 1024 often ended the turn before any answer. Most web
    # searches measured live finished within this; about one in six reasoned
    # for longer (up to 7213 tokens), and needs a cap from the caller.
    SYSTEM_TOOL_DEFAULT_MAX_TOKENS: ClassVar[int] = 4096

    def _default_max_tokens(self, int_engine_default: int) -> int:
        """The maxTokens for a call with no caller cap on this model."""
        str_lower: str = self.model.lower()
        int_floor: int = max(
            (
                int_value
                for str_marker, int_value in self.DICT_DEFAULT_MAX_TOKENS_FLOOR_MODEL_MARKERS.items()
                if str_marker in str_lower
            ),
            default=0,
        )
        # Normal return with the engine default, raised to the model's floor.
        return max(int_engine_default, int_floor)

    def _default_sampling_config(self) -> dict[str, float]:
        """
        The engine's default temperature and topP for a text prompt: the
        temperature alone on Claude, and nothing on a model that rejects
        sampling parameters.
        """
        str_lower: str = self.model.lower()
        if any(
            marker in str_lower
            for marker in AICompletionsCapabilitiesBedrock.TUPLE_NO_SAMPLING_PARAMS_MODEL_MARKERS
        ):
            # Early return: the model takes only its own defaults.
            return {}
        if "claude" in str_lower:
            # Early return: Claude 4.5 and 4.6 reject the two together
            # (checked live).
            return {"temperature": 0.2}
        # Normal return with the engine's low-randomness defaults.
        return {"temperature": 0.2, "topP": 0.85}

    def _thinking_converse_kwargs(
        self,
        other_params: AICompletionsPromptParamsBase | None = None,
        *,
        max_tokens: int,
        tool_choice: str | None = None,
        inference_config: dict[str, Any] | None = None,
        str_force_off_reason: str | None = None,
        bool_default_max_tokens: bool = False,
        caller_max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """
        The Converse `additionalModelRequestFields` that apply this call's
        thinking level on a Claude or Nova 2 model, or nothing elsewhere.

        A forced tool_choice, or an assistant prefill, turns thinking off on
        models that allow it, since the API rejects either pair. With
        thinking on, the sampling parameters are removed from
        `inference_config` in place, since Claude rejects the engine's
        temperature and topP alongside thinking.

        Args:
            other_params: The call's prompt parameters, if any.
            max_tokens: The request's maxTokens, bounding a budget.
            tool_choice: A forced tool name, if any.
            inference_config: The request's inferenceConfig, edited in place.
            str_force_off_reason: When set, the request shape (an assistant
                prefill) is incompatible with thinking; off is applied and
                recorded with this reason.
            bool_default_max_tokens: True when the caller gave no
                max_response_tokens and `max_tokens` is the engine's small
                default. A budget-era model then gets
                BUDGET_DEFAULT_MAX_TOKENS (raised in `inference_config` in
                place) so the configured level is applied rather than
                silently dropped as too small.
            caller_max_tokens: The output limit the caller set, if any, so
                that a warning is logged when the model cannot take it.

        Returns:
            `{"additionalModelRequestFields": {...}}`, or an empty dict.
        """
        resolution = self._thinking_for_call(other_params)
        level: AIThinkingLevel | None = resolution.applied
        if level is None:
            # Early return: no thinking control on this model.
            return {}
        if nova_thinking_capabilities(self.model) is not None:
            if level is not AIThinkingLevel.OFF and str_force_off_reason is not None:
                # Nova 2 rejects an assistant prefill with reasoning on.
                level = AIThinkingLevel.OFF
                self._thinking_applied_override(level, str_force_off_reason)
            dict_nova_fields: dict[str, Any] = nova_thinking_request_fields(level)
            if inference_config is not None and self._is_nova_high(dict_nova_fields):
                # High effort rejects the sampling parameters as well.
                for str_key in ("temperature", "topP", "topK"):
                    inference_config.pop(str_key, None)
                self._drop_nova_max_tokens(inference_config, caller_max_tokens)
            # Early return with Nova 2's reasoningConfig.
            return {"additionalModelRequestFields": dict_nova_fields}
        thinking_caps = getattr(self.capabilities, "thinking", None)
        bool_can_turn_off: bool = (
            thinking_caps is not None and not thinking_caps.always_on
        )
        if level is not AIThinkingLevel.OFF and bool_can_turn_off:
            if tool_choice is not None:
                level = AIThinkingLevel.OFF
                self._thinking_applied_override(
                    level, THINKING_REASON_FORCED_TOOL_CHOICE
                )
            elif str_force_off_reason is not None:
                level = AIThinkingLevel.OFF
                self._thinking_applied_override(level, str_force_off_reason)
        if (
            bool_default_max_tokens
            and inference_config is not None
            and level is not AIThinkingLevel.OFF
            and claude_thinking_class(self.model) == CLAUDE_CLASS_BUDGET
            and max_tokens < self.BUDGET_DEFAULT_MAX_TOKENS
        ):
            max_tokens = self.BUDGET_DEFAULT_MAX_TOKENS
            inference_config["maxTokens"] = max_tokens
        dict_fields, str_reason = claude_thinking_request_fields(
            self.model, level, max_tokens=max_tokens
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
        if not dict_fields:
            # Early return: off by omission.
            return {}
        if inference_config is not None and dict_fields.get("thinking", {}).get(
            "type"
        ) in ("enabled", "adaptive"):
            # With thinking on, Claude takes only temperature 1 and a topP of
            # at least 0.95 (checked live on Opus 4.6 and Sonnet 4.6).
            inference_config.pop("temperature", None)
            inference_config.pop("topP", None)
        # Normal return with the Claude fields under Converse's escape hatch.
        return {"additionalModelRequestFields": dict_fields}

    # AWS recommends at least this read timeout for Nova calls. The SDK waits
    # 60 seconds, and one answer at high effort can take longer.
    FLOAT_NOVA_HIGH_READ_TIMEOUT_SECONDS: ClassVar[float] = 3600.0

    @staticmethod
    def _is_nova_high(dict_fields: Any) -> bool:
        """Whether these additionalModelRequestFields ask Nova 2 for high effort."""
        dict_reasoning: Any = (
            dict_fields.get("reasoningConfig")
            if isinstance(dict_fields, dict)
            else None
        )
        # Normal return with the answer.
        return (
            isinstance(dict_reasoning, dict)
            and str(dict_reasoning.get("type") or "").lower() != "disabled"
            and str(dict_reasoning.get("maxReasoningEffort") or "").lower() == "high"
        )

    _bool_warned_nova_max_tokens: bool = False

    def _drop_nova_max_tokens(
        self, inference_config: dict[str, Any], caller_max_tokens: int | None
    ) -> None:
        """
        Removes maxTokens in place, which Nova 2 rejects at high effort: the
        model sets its own output length. Warns once per client when that
        drops a limit the caller set.
        """
        inference_config.pop("maxTokens", None)
        if caller_max_tokens is None or self._bool_warned_nova_max_tokens:
            # Early return: nothing the caller asked for was dropped, or the
            # client has already said so.
            return
        self._bool_warned_nova_max_tokens = True
        _LOGGER.warning(
            "%s takes no output limit at high thinking, so the limit of %s "
            "tokens was not sent. Use medium thinking to keep a limit.",
            self.model,
            caller_max_tokens,
        )

    @staticmethod
    def _max_tokens_option(dict_merge_options: dict[str, Any]) -> int | None:
        """The output limit the caller's own inferenceConfig sets, if any."""
        dict_inference: Any = dict_merge_options.get("inferenceConfig")
        # Normal return with the limit, or None.
        return (
            dict_inference.get("maxTokens")
            if isinstance(dict_inference, dict)
            else None
        )

    def _client_for_thinking(self, call_client: Any, dict_request: Any) -> Any:
        """
        The client for a request whose answer may outlast the SDK's 60-second
        read timeout: Nova 2 at high effort, when the caller set no timeout of
        their own. Every other request keeps `call_client`.
        """
        if (
            call_client is not self.client
            or getattr(self, "_bool_injected_client", False)
            or not self._is_nova_high(dict_request.get("additionalModelRequestFields"))
        ):
            # Early return: the request keeps the client it has.
            return call_client
        # Normal return with a client that waits for a long answer.
        return self._client_for_call(self.FLOAT_NOVA_HIGH_READ_TIMEOUT_SECONDS)

    # AWS can take about 90 seconds to prepare a schema it has not seen, and
    # recommends a read timeout of at least 120. This leaves the answer the 60
    # seconds the SDK allows by default.
    FLOAT_STRUCTURED_OUTPUT_READ_TIMEOUT_SECONDS: ClassVar[float] = 150.0

    def _client_for_structured_output(
        self, request_timeout_seconds: float | None
    ) -> Any:
        """
        The client for a native structured output request, which waits long
        enough for a new schema unless the caller set a timeout or supplied
        the client.
        """
        if request_timeout_seconds is None and not getattr(
            self, "_bool_injected_client", False
        ):
            # Early return with a client that waits for a new schema.
            return self._client_for_call(
                self.FLOAT_STRUCTURED_OUTPUT_READ_TIMEOUT_SECONDS
            )
        # Normal return with the caller's timeout or client.
        return self._client_for_call(request_timeout_seconds)

    def strict_schema_prompt(
        self,
        prompt: str,
        response_model: Type[AIStructuredPrompt],
        max_response_tokens: int = AIBaseCompletions.STRUCTURED_DEFAULT_MAX_RESPONSE_TOKENS,
        *,
        other_params: AICompletionsPromptParamsBase | None = None,
    ) -> AIStructuredPrompt:
        """
        Free-form JSON generation with Pydantic v2 post-validation.
        Guarantees variety by using sampling instead of tool-locking.

        The default request prefills the assistant turn with a JSON fence
        and stops at the closing fence. Models that reject that shape route
        elsewhere:
        - the open-weight families (DeepSeek, Qwen, GLM, Ergo) reject the stop
          sequence, and Claude Opus 4.6 rejects the prefill. They use Converse
          outputConfig;
        - the rest (DeepSeek R1, Claude Sonnet 4.6, and Claude 4.7 and later)
          send a plain request with no prefill and no stop sequence, and the
          JSON is extracted from the reply. That request takes images, the
          call's thinking level, and schemas past AWS's limits for structured
          output. Use send_structured_output to have Claude 5 held to the
          schema.
        Claude 4.7 and later also reject a non-default temperature, so it is
        omitted for them.
        """
        self._validate_structured_max_response_tokens(
            provider_name=self.PROVIDER_VENDOR_BEDROCK,
            model_name=self.completions_model,
            max_response_tokens=max_response_tokens,
        )
        str_model_lower: str = self.completions_model.lower()
        bool_open_weight: bool = any(
            marker in str_model_lower
            for marker in AICompletionsCapabilitiesBedrock.TUPLE_OPEN_WEIGHT_MODEL_MARKERS
        )
        bool_prefill: bool = not bool_open_weight and not any(
            marker in str_model_lower
            for marker in AICompletionsCapabilitiesBedrock.TUPLE_NO_PREFILL_MODEL_MARKERS
        )
        bool_native_route: bool = any(
            marker in str_model_lower
            for marker in AICompletionsCapabilitiesBedrock.TUPLE_NATIVE_STRICT_SCHEMA_MODEL_MARKERS
        )
        if bool_native_route and self.capabilities.supports_structured_output:
            # Early return through native structured output.
            return self._strict_schema_via_structured_output(
                prompt,
                response_model,
                max_response_tokens,
                other_params=other_params,
            )
        bool_sampling_params: bool = not any(
            marker in str_model_lower
            for marker in AICompletionsCapabilitiesBedrock.TUPLE_NO_SAMPLING_PARAMS_MODEL_MARKERS
        )

        prompt += self.generate_prompt_entropy_tag()

        # 1) Auto-append the generic JSON-schema instruction—no assumptions
        prompt_addendum: str = self.generate_prompt_addendum_json_schema_instruction(
            response_model, code_fence=False
        )
        full_prompt = f"{prompt}\n\n{prompt_addendum}"
        full_prompt = self.pii_middleware.process_input(full_prompt)

        system_prompt: str = (
            other_params.system_prompt
            if other_params is not None and other_params.system_prompt is not None
            else AICompletionsPromptParamsBase.DEFAULT_STRICT_SCHEMA_SYSTEM_PROMPT
        )

        # 2. Build plain messages
        user_content: list[dict[str, Any]] = self._build_user_content(
            full_prompt, other_params
        )
        messages: list[dict[str, Any]] = [{"role": "user", "content": user_content}]
        # 3. Sampling settings for maximum variety
        inference_config: dict[str, Any] = {"maxTokens": max_response_tokens}
        if bool_sampling_params:
            inference_config["temperature"] = 0.9  # high randomness
        if bool_prefill:
            # Prefill an opening fence and stop at the closing one, so the
            # reply is bare JSON.
            messages.append({"role": "assistant", "content": [{"text": "```json"}]})
            inference_config["stopSequences"] = ["```"]
        dict_input_metadata: dict[str, ObservabilityMetadataValue] = (
            self._build_completions_observability_input_metadata(
                prompt=full_prompt,
                system_prompt=system_prompt,
                other_params=other_params,
                response_mode=self.RESPONSE_MODE_STRUCTURED,
                max_response_tokens=max_response_tokens,
            )
        )
        dict_thinking_kwargs: dict[str, Any] = self._thinking_converse_kwargs(
            other_params,
            max_tokens=max_response_tokens,
            inference_config=inference_config,
            # Claude and Nova 2 reject thinking alongside an assistant prefill.
            str_force_off_reason="assistant_prefill" if bool_prefill else None,
        )

        list_answers: list[Any] = []

        def _execute_structured_prompt() -> (
            AiApiObservedCompletionsResultModel[AIStructuredPrompt]
        ):
            raw_json: str = ""
            parsed: dict[str, Any] | list[Any] | None = None
            # Loop through Bedrock retries while preserving existing JSON repair and validation behavior.
            for attempt, delay in enumerate(self.backoff_delays, start=1):
                try:
                    resp = self.client.converse(
                        modelId=self.model,
                        messages=messages,
                        system=self._build_converse_system(
                            system_prompt,
                            self._resolve_prompt_cache_hint(other_params),
                        ),
                        inferenceConfig=inference_config,
                        **dict_thinking_kwargs,
                        **self._refusal_detail_kwargs(),
                    )
                    if not self._is_unbilled_converse_response(resp):
                        list_answers.append(resp)
                    str_stop_reason: str = (
                        str(resp.get("stopReason", "")).strip().lower()
                    )
                    try:
                        raw_json = self._extract_json_text_from_converse_response(resp)
                    except RuntimeError:
                        raw_json = ""
                        if str_stop_reason == "max_tokens":
                            self._raise_structured_token_limit_error(
                                provider_name=self.PROVIDER_VENDOR_BEDROCK,
                                model_name=self.completions_model,
                                max_response_tokens=max_response_tokens,
                                finish_reason=str_stop_reason,
                                raw_output_text=raw_json,
                            )
                        raise
                    raw_json = (
                        raw_json.rstrip("```").strip()
                        if bool_prefill
                        else self._extract_json_payload(raw_json)
                    )
                    if str_stop_reason == "max_tokens":
                        self._raise_structured_token_limit_error(
                            provider_name=self.PROVIDER_VENDOR_BEDROCK,
                            model_name=self.completions_model,
                            max_response_tokens=max_response_tokens,
                            finish_reason=str_stop_reason,
                            raw_output_text=raw_json,
                        )
                    sanitized_json: str = self.pii_middleware.process_output(raw_json)
                    parsed = json.loads(sanitized_json)
                    if isinstance(parsed, dict) and "properties" in parsed:
                        parsed = parsed["properties"]
                    validated_response: AIStructuredPrompt = (
                        response_model.model_validate(parsed)
                    )
                    observed_result: AiApiObservedCompletionsResultModel[
                        AIStructuredPrompt
                    ] = AiApiObservedCompletionsResultModel(
                        return_value=validated_response,
                        raw_output_text=raw_json,
                        finish_reason=str_stop_reason,
                        provider_prompt_tokens=self._extract_bedrock_prompt_tokens(
                            resp
                        ),
                        provider_completion_tokens=self._extract_bedrock_completion_tokens(
                            resp
                        ),
                        provider_cached_input_tokens=self._extract_bedrock_cached_tokens(
                            resp
                        ),
                        **self._cache_write_kwargs(resp),
                        provider_total_tokens=self._extract_bedrock_total_tokens(resp),
                        **self._bedrock_reported_kwargs(resp),
                    )
                    # Normal return with validated Bedrock structured output and raw provider metadata.
                    return observed_result

                except json.JSONDecodeError as json_decode_error:
                    fixed: str = self._repair_json(raw_json)
                    try:
                        fixed_sanitized: str = self.pii_middleware.process_output(fixed)
                        parsed = json.loads(fixed_sanitized)
                        validated_response = response_model.model_validate(parsed)
                        return AiApiObservedCompletionsResultModel(
                            return_value=validated_response,
                            raw_output_text=raw_json,
                            finish_reason=str_stop_reason,
                            provider_prompt_tokens=self._extract_bedrock_prompt_tokens(
                                resp
                            ),
                            provider_completion_tokens=self._extract_bedrock_completion_tokens(
                                resp
                            ),
                            provider_cached_input_tokens=self._extract_bedrock_cached_tokens(
                                resp
                            ),
                            **self._cache_write_kwargs(resp),
                            provider_total_tokens=self._extract_bedrock_total_tokens(
                                resp
                            ),
                            **self._bedrock_reported_kwargs(resp),
                        )
                    except json.JSONDecodeError:
                        if attempt < len(self.backoff_delays):
                            self._sleep_with_backoff(delay)
                            continue
                        raise RuntimeError(
                            "JSON parse (even after repair) failed after "
                            f"{attempt} tries: {json_decode_error}. "
                            f"raw_json_char_count={len(raw_json)}"
                        ) from json_decode_error

                except ValidationError as validation_error:
                    errors: list[dict[str, Any]] = validation_error.errors()
                    _LOGGER.error(
                        "Bedrock validation failed: model=%s raw_json_char_count=%s parsed_type=%s error_count=%s",
                        self.completions_model,
                        len(raw_json),
                        type(parsed).__name__,
                        len(errors),
                    )
                    raise RuntimeError(
                        f"{response_model.__name__}.model_validate() failed with "
                        f"{len(errors)} validation errors. "
                        f"parsed_type={type(parsed).__name__} "
                        f"raw_json_char_count={len(raw_json)}"
                    ) from None

                except StructuredResponseTokenLimitError:
                    raise

                except (ClientError, BotoCoreError) as transport_error:
                    # ModelErrorException is a ClientError in the non-retryable
                    # set, so it exits on the first attempt rather than
                    # sleeping through the schedule.
                    if attempt < len(
                        self.backoff_delays
                    ) and self._is_retryable_client_error(transport_error):
                        self._sleep_with_backoff(delay)
                        continue
                    # Exhausted, or the same model cannot clear this error;
                    # the helper always raises for these two types.
                    self._raise_bedrock_request_error(transport_error)

                except Exception as exception:
                    if "MAX_TOKENS" in str(exception).upper():
                        _LOGGER.error(
                            "Bedrock structured prompt failed due to MAX_TOKENS for model=%s with max_response_tokens=%s.",
                            self.completions_model,
                            max_response_tokens,
                        )
                    if attempt < len(self.backoff_delays):
                        self._sleep_with_backoff(delay)
                        continue
                    raise RuntimeError(
                        f"Unexpected failure after {attempt} tries: {exception}"
                    ) from exception

            raise RuntimeError(
                "Bedrock structured prompt exhausted retries unexpectedly."
            )

        observed_result: AiApiObservedCompletionsResultModel[AIStructuredPrompt] = (
            self._execute_provider_call_with_observability(
                capability=self.CLIENT_TYPE_COMPLETIONS,
                operation="strict_schema_prompt",
                dict_input_metadata=dict_input_metadata,
                callable_execute=lambda: self._bill_every_answer(
                    list_answers, self._usage_from_converse, _execute_structured_prompt
                ),
                callable_build_result_summary=lambda result, provider_elapsed_ms: self._build_completions_observability_result_summary(
                    observed_result=result,
                    provider_elapsed_ms=provider_elapsed_ms,
                ),
            )
        )
        # Normal return with validated Bedrock structured output after observability wrapping.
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
        call_client: Any = self._client_for_call(request_timeout_seconds)
        prompt = self.pii_middleware.process_input(prompt)
        # AWS Bedrock expects messages in this format for the Converse API
        user_content: list[dict[str, Any]] = self._build_user_content(
            prompt, other_params
        )
        messages = [{"role": "user", "content": user_content}]

        system_prompt = self._resolve_system_prompt(
            system_prompt,
            other_params,
            AICompletionsPromptParamsBase.DEFAULT_SYSTEM_PROMPT,
        )

        inference_config = {
            **self._default_sampling_config(),
            "maxTokens": max_response_tokens or self._default_max_tokens(256),
        }
        dict_input_metadata: dict[str, ObservabilityMetadataValue] = (
            self._build_completions_observability_input_metadata(
                prompt=prompt,
                system_prompt=system_prompt,
                other_params=other_params,
                response_mode=self.RESPONSE_MODE_TEXT,
                max_response_tokens=max_response_tokens,
            )
        )
        dict_thinking_kwargs: dict[str, Any] = self._thinking_converse_kwargs(
            other_params,
            max_tokens=int(inference_config["maxTokens"]),
            inference_config=inference_config,
            bool_default_max_tokens=max_response_tokens is None,
            caller_max_tokens=max_response_tokens,
        )
        call_client = self._client_for_thinking(call_client, dict_thinking_kwargs)

        def _execute_text_prompt() -> AiApiObservedCompletionsResultModel[str]:
            # Loop through Bedrock text retries while preserving existing backoff behavior.
            for attempt, delay in enumerate(self.backoff_delays, start=1):
                try:
                    response = call_client.converse(
                        modelId=self.model,
                        messages=messages,
                        system=self._build_converse_system(
                            system_prompt,
                            self._resolve_prompt_cache_hint(other_params),
                        ),
                        inferenceConfig=inference_config,
                        **dict_thinking_kwargs,
                        **self._refusal_detail_kwargs(),
                    )
                    content = (
                        response.get("output", {}).get("message", {}).get("content", [])
                    )
                    raw_output_text: str = self._join_converse_text(content) or ""
                    observed_result: AiApiObservedCompletionsResultModel[str] = (
                        AiApiObservedCompletionsResultModel(
                            return_value=raw_output_text,
                            raw_output_text=raw_output_text,
                            finish_reason=str(response.get("stopReason", "")),
                            provider_prompt_tokens=self._extract_bedrock_prompt_tokens(
                                response
                            ),
                            provider_completion_tokens=self._extract_bedrock_completion_tokens(
                                response
                            ),
                            provider_cached_input_tokens=self._extract_bedrock_cached_tokens(
                                response
                            ),
                            **self._cache_write_kwargs(response),
                            provider_total_tokens=self._extract_bedrock_total_tokens(
                                response
                            ),
                            **self._bedrock_reported_kwargs(response),
                            uncharged=self._is_unbilled_converse_response(response),
                        )
                    )
                    # Normal return with raw Bedrock text output and provider usage metadata.
                    return observed_result
                except Exception as exception:
                    if attempt == len(self.backoff_delays) or (
                        isinstance(exception, ClientError)
                        and not self._is_retryable_client_error(exception)
                    ):
                        # Exhausted, or the same model cannot clear this
                        # error: raise the typed error without sleeping
                        # through the rest of the schedule. The helper
                        # returns only for non-transport exceptions, which
                        # keep the historical RuntimeError below.
                        self._raise_bedrock_request_error(exception)
                        raise RuntimeError(
                            f"Bedrock converse failed: {exception}"
                            f"{self._region_hint(exception)}"
                        ) from exception
                    self._sleep_with_backoff(delay)

            raise RuntimeError("Bedrock text prompt exhausted retries unexpectedly.")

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
            )
        )
        sanitized_output: str = self.pii_middleware.process_output(
            observed_result.return_value
        )
        # Normal return with sanitized Bedrock text output after observability wrapping.
        return sanitized_output

    def _send_prompt_streaming_provider(
        self,
        prompt: str,
        *,
        other_params: AICompletionsPromptParamsBase | None = None,
    ) -> Iterator[str]:
        """
        Stream a text prompt response from Bedrock's ConverseStream API chunk by chunk.

        Capability and PII gating already ran in the base template method.
        There is no retry wrapper: retrying a partially consumed stream would
        duplicate output.

        Args:
            prompt: Validated text prompt to send.
            other_params: Optional provider-specific parameters.

        Returns:
            Iterator of response text chunks in provider order.
        """
        user_content: list[dict[str, Any]] = self._build_user_content(
            prompt, other_params
        )
        messages = [{"role": "user", "content": user_content}]
        system_prompt: str = (
            other_params.system_prompt
            if other_params is not None and other_params.system_prompt is not None
            else AICompletionsPromptParamsBase.DEFAULT_SYSTEM_PROMPT
        )
        int_stream_max_tokens: int = self._default_max_tokens(256)
        inference_config = {
            **self._default_sampling_config(),
            "maxTokens": int_stream_max_tokens,
        }
        dict_input_metadata: dict[str, ObservabilityMetadataValue] = (
            self._build_completions_observability_input_metadata(
                prompt=prompt,
                system_prompt=system_prompt,
                other_params=other_params,
                response_mode=self.RESPONSE_MODE_TEXT,
            )
        )
        dict_thinking_kwargs: dict[str, Any] = self._thinking_converse_kwargs(
            other_params,
            max_tokens=int_stream_max_tokens,
            inference_config=inference_config,
            bool_default_max_tokens=True,
        )
        dict_input_metadata["response_streaming"] = True

        dict_stream_state: dict[str, Any] = {
            "list_text_parts": [],
            "int_chunk_count": 0,
            "finish_reason": None,
            "dict_model_fields": None,
            "bool_had_output": False,
            "metadata_event": None,
            # What converse_stream returned: it holds the AWS request id.
            "dict_open_response": {},
            "bool_completed": False,
        }

        def _open_stream() -> Iterator[str]:
            response = self._client_for_thinking(
                self.client, dict_thinking_kwargs
            ).converse_stream(
                modelId=self.model,
                messages=messages,
                system=self._build_converse_system(
                    system_prompt,
                    self._resolve_prompt_cache_hint(other_params),
                ),
                inferenceConfig=inference_config,
                **dict_thinking_kwargs,
                **self._refusal_detail_kwargs(),
            )
            dict_stream_state["dict_open_response"] = response
            # Loop through ConverseStream events so callers see text as it arrives.
            for event in response.get("stream", []):
                if "contentBlockDelta" in event:
                    dict_delta: dict[str, Any] = (
                        event["contentBlockDelta"].get("delta") or {}
                    )
                    if delta_has_content(dict_delta):
                        dict_stream_state["bool_had_output"] = True
                    str_chunk_text: str = dict_delta.get("text", "")
                    if str_chunk_text:
                        dict_stream_state["int_chunk_count"] += 1
                        dict_stream_state["list_text_parts"].append(str_chunk_text)
                        yield str_chunk_text
                elif "messageStop" in event:
                    dict_stream_state["finish_reason"] = str(
                        event["messageStop"].get("stopReason", "")
                    )
                    dict_stream_state["dict_model_fields"] = event["messageStop"].get(
                        "additionalModelResponseFields"
                    )
                elif "metadata" in event:
                    dict_stream_state["metadata_event"] = event["metadata"]
            dict_stream_state["bool_completed"] = True

        def _build_summary(provider_elapsed_ms: float) -> AiApiCallResultSummaryModel:
            # ConverseStream reports usage in the terminal metadata event using the
            # same shape as the synchronous converse response.
            dict_usage_response: dict[str, Any] = (
                dict_stream_state["metadata_event"] or {}
            )
            str_full_text: str = "".join(dict_stream_state["list_text_parts"])
            observed_result: AiApiObservedCompletionsResultModel[str] = (
                AiApiObservedCompletionsResultModel(
                    return_value=str_full_text,
                    raw_output_text=str_full_text,
                    finish_reason=dict_stream_state["finish_reason"],
                    provider_prompt_tokens=self._extract_bedrock_prompt_tokens(
                        dict_usage_response
                    ),
                    provider_completion_tokens=self._extract_bedrock_completion_tokens(
                        dict_usage_response
                    ),
                    provider_cached_input_tokens=self._extract_bedrock_cached_tokens(
                        dict_usage_response
                    ),
                    **self._cache_write_kwargs(dict_usage_response),
                    provider_total_tokens=self._extract_bedrock_total_tokens(
                        dict_usage_response
                    ),
                    **self._bedrock_reported_kwargs(
                        dict_stream_state["dict_open_response"]
                    ),
                    uncharged=self._is_unbilled_converse_stop(
                        dict_stream_state["finish_reason"],
                        dict_stream_state["dict_model_fields"],
                        bool_had_output=dict_stream_state["bool_had_output"],
                    ),
                )
            )
            # Normal return with the streaming summary built from accumulated events.
            return self._build_streaming_completions_observability_result_summary(
                observed_result=observed_result,
                provider_elapsed_ms=provider_elapsed_ms,
                int_chunk_count=dict_stream_state["int_chunk_count"],
                bool_stream_completed=dict_stream_state["bool_completed"],
            )

        # Normal return with the observability-wrapped Bedrock stream.
        return self._execute_streaming_provider_call_with_observability(
            operation="send_prompt_streaming",
            dict_input_metadata=dict_input_metadata,
            callable_open_stream=_open_stream,
            callable_build_result_summary=_build_summary,
        )

    def _count_tokens_provider(
        self,
        prompt: str,
        *,
        other_params: AICompletionsPromptParamsBase | None = None,
    ) -> int:
        """
        Count input tokens via the Bedrock CountTokens operation.

        Builds the same Converse-shaped request send_prompt would submit and
        asks Bedrock to count its input tokens without running inference.

        Args:
            prompt: Validated text prompt to measure.
            other_params: Optional provider-specific parameters.

        Returns:
            Provider-reported input token count.
        """
        user_content: list[dict[str, Any]] = self._build_user_content(
            prompt, other_params
        )
        system_prompt: str = (
            other_params.system_prompt
            if other_params is not None and other_params.system_prompt is not None
            else AICompletionsPromptParamsBase.DEFAULT_SYSTEM_PROMPT
        )
        dict_converse_input: dict[str, Any] = {
            "messages": [{"role": "user", "content": user_content}],
            "system": self._build_converse_system(system_prompt, None),
        }
        dict_input_metadata: dict[str, ObservabilityMetadataValue] = (
            self._build_completions_observability_input_metadata(
                prompt=prompt,
                system_prompt=system_prompt,
                other_params=other_params,
                response_mode=self.RESPONSE_MODE_TEXT,
            )
        )

        def _execute_count_tokens() -> AiApiObservedCompletionsResultModel[int]:
            response = self.client.count_tokens(
                modelId=self.model,
                input={"converse": dict_converse_input},
            )
            int_input_tokens: int = int(response.get("inputTokens", 0))
            observed_result: AiApiObservedCompletionsResultModel[int] = (
                AiApiObservedCompletionsResultModel(
                    return_value=int_input_tokens,
                    raw_output_text="",
                    provider_prompt_tokens=int_input_tokens,
                    provider_total_tokens=int_input_tokens,
                    dict_metadata={"operation": "count_tokens"},
                )
            )
            # Normal return with the provider-counted input token total.
            return observed_result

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
            )
        )
        # Normal return with the caller-facing input token count.
        return observed_result.return_value

    @staticmethod
    def _extract_bedrock_prompt_tokens(response: dict[str, Any]) -> int | None:
        """
        Returns provider-reported prompt token counts from one Bedrock converse response.

        Converse reports `inputTokens` exclusive of prompt-cache reads
        (`cacheReadInputTokens`); folds cache reads into the prompt count so the
        library-wide convention holds (cached is a subset of prompt tokens).

        Args:
            response: Bedrock converse response dictionary.

        Returns:
            Provider-reported prompt token count when available, otherwise None.
        """
        usage: dict[str, Any] = response.get("usage", {})
        input_tokens: int | None = usage.get("inputTokens")
        cached_tokens: int | None = usage.get("cacheReadInputTokens")
        if input_tokens is None and cached_tokens is None:
            # Early return because the response carried no input token usage.
            return None
        # Normal return with prompt tokens including any cached-read subset.
        return (input_tokens or 0) + (cached_tokens or 0)

    @staticmethod
    def _extract_bedrock_cached_tokens(response: dict[str, Any]) -> int | None:
        """
        Returns provider-reported cached prompt token counts from a Bedrock response.

        Args:
            response: Bedrock converse response dictionary.

        Returns:
            Provider-reported cache-read token count when available, otherwise None.
        """
        usage: dict[str, Any] = response.get("usage", {})
        # Normal return with provider cache-read token usage when present.
        return usage.get("cacheReadInputTokens")

    @staticmethod
    def _bedrock_reported_kwargs(response: dict[str, Any]) -> dict[str, str | None]:
        """
        The answer id for one Converse response, as keyword arguments for an
        observed result. Converse names no model in its response, so the
        reported model stays None; the id is the AWS request id, the value
        AWS uses to trace the call.

        Args:
            response: Bedrock converse response dictionary, or the dictionary
                converse_stream returned when it opened the stream.

        Returns:
            `provider_reported_model` (always None) and `provider_response_id`.
        """
        # Normal return with the request id when AWS sent one.
        return provider_reported_kwargs(
            response.get("ResponseMetadata"),
            str_model_field=None,
            str_id_field="RequestId",
        )

    @staticmethod
    def _cache_write_kwargs(response: dict[str, Any]) -> dict[str, int | None]:
        """
        Returns the cache-write result-summary kwargs for one Bedrock response.

        Converse reports the per-TTL split in `usage.cacheDetails` (entries of
        `{"ttl": "5m" | "1h", "inputTokens": n}`), which matters once a request
        asks for the 1-hour cachePoint TTL: those writes bill at a higher rate.
        When the split is absent, the aggregate `cacheWriteInputTokens` is
        attributed to the 5-minute tier, the default cache lifetime; so is
        any part of the aggregate the split does not cover.

        Args:
            response: Bedrock converse response dictionary.

        Returns:
            Result-summary cache-write fields; both None when unreported.
        """
        usage: dict[str, Any] = response.get("usage", {})
        list_details: list[dict[str, Any]] = usage.get("cacheDetails") or []
        if list_details:
            int_5m: int = 0
            int_1h: int = 0
            # Loop over the per-TTL entries so each write bills at its own rate.
            for dict_detail in list_details:
                int_tokens: int = int(dict_detail.get("inputTokens") or 0)
                if dict_detail.get("ttl") == "1h":
                    int_1h += int_tokens
                else:
                    int_5m += int_tokens
            # Any aggregate the split does not cover bills at the default
            # 5-minute rate, as the Anthropic engine does, so no write tokens
            # drop out of cost tracking.
            int_aggregate: int = int(usage.get("cacheWriteInputTokens") or 0)
            int_5m += max(int_aggregate - int_5m - int_1h, 0)
            # Early return with the provider-reported per-TTL split.
            return {
                "provider_cache_write_5m_tokens": int_5m or None,
                "provider_cache_write_1h_tokens": int_1h or None,
            }
        # Normal return with cache-write usage attributed to the 5-minute tier.
        return {
            "provider_cache_write_5m_tokens": usage.get("cacheWriteInputTokens"),
            "provider_cache_write_1h_tokens": None,
        }

    @staticmethod
    def _extract_bedrock_completion_tokens(response: dict[str, Any]) -> int | None:
        """
        Returns provider-reported completion token counts from one Bedrock converse response.

        Args:
            response: Bedrock converse response dictionary.

        Returns:
            Provider-reported completion token count when available, otherwise None.
        """
        usage: dict[str, Any] = response.get("usage", {})
        completion_tokens: int | None = usage.get("outputTokens")
        # Normal return with provider completion token usage when present.
        return completion_tokens

    @staticmethod
    def _extract_bedrock_total_tokens(response: dict[str, Any]) -> int | None:
        """
        Returns the total token count for one Bedrock converse response.

        AWS reports `totalTokens` as `inputTokens + outputTokens`, both exclusive
        of cache reads. Because `_extract_bedrock_prompt_tokens` folds cache reads
        into the prompt count, the total is recomputed from the folded prompt plus
        output so the emitted triple stays consistent (prompt + completion =
        total). With no cache reads this equals the provider `totalTokens`.

        Args:
            response: Bedrock converse response dictionary.

        Returns:
            Total token count when available, otherwise None.
        """
        prompt_tokens: int | None = AiBedrockCompletions._extract_bedrock_prompt_tokens(
            response
        )
        completion_tokens: int | None = (
            AiBedrockCompletions._extract_bedrock_completion_tokens(response)
        )
        if prompt_tokens is None and completion_tokens is None:
            # Early return because the response carried no token usage to total.
            return None
        # Normal return with the folded prompt plus output token total.
        return (prompt_tokens or 0) + (completion_tokens or 0)

    @staticmethod
    def _has_cache_points(
        messages: list[dict[str, Any]] | None,
        dict_merge_options: dict[str, Any] | None = None,
    ) -> bool:
        """
        Reports whether the caller already placed Converse cachePoint blocks.

        Checks message content blocks, including a messages override in
        provider_options, and the provider_options fields that accept
        checkpoints (system blocks and toolConfig.tools).

        Args:
            messages: Optional Converse messages.
            dict_merge_options: Optional caller provider_options.

        Returns:
            True when any of those blocks is a cachePoint.
        """
        dict_options: dict[str, Any] = dict_merge_options or {}
        dict_tool_config: Any = dict_options.get("toolConfig")
        list_override: Any = dict_options.get("messages")
        iter_messages: Iterator[Any] = itertools.chain(
            messages or [], list_override if isinstance(list_override, list) else []
        )
        iter_blocks: Iterator[Any] = itertools.chain(
            (
                block
                for message in iter_messages
                if isinstance(message, dict)
                for block in (message.get("content") or [])
            ),
            dict_options.get("system") or [],
            (
                dict_tool_config.get("tools") or []
                if isinstance(dict_tool_config, dict)
                else []
            ),
        )
        # Normal return; any() stops at the first cachePoint found.
        return any(
            isinstance(block, dict) and "cachePoint" in block for block in iter_blocks
        )

    def _build_converse_system(
        self,
        system_prompt: str,
        prompt_cache: AIPromptCacheHint | None,
        messages: list[dict[str, Any]] | None = None,
        dict_merge_options: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Builds the Converse system field, with a cachePoint when asked.

        Converse renders tools before system, so a checkpoint after the system
        text caches the tool definitions too. Models without explicit prompt
        caching get no checkpoint, since Converse rejects the block there;
        models without the 1-hour TTL get the default 5-minute checkpoint.
        When the caller already placed cachePoint blocks (in messages or in
        provider_options), the caller
        is managing caching and the hint adds none: one more could exceed the
        limit of 4 checkpoints per request or break TTL ordering.

        Args:
            system_prompt: Effective system prompt for the request.
            prompt_cache: Optional caller cache hint.
            messages: Optional caller-supplied Converse messages to inspect.
            dict_merge_options: Optional caller provider_options to inspect.

        Returns:
            Converse SystemContentBlock list, empty for a blank prompt.
        """
        if not system_prompt.strip():
            # Early return because Converse refuses an empty text block.
            return []
        list_system: list[dict[str, Any]] = [{"text": system_prompt}]
        if (
            prompt_cache is None
            or not self.capabilities.supports_prompt_cache_hint
            or self._has_cache_points(messages, dict_merge_options)
        ):
            # Early return because caching was not requested, the model does
            # not accept checkpoints, or the caller placed its own.
            return list_system
        bool_cache_point, bool_ttl = self._converse_cache_point_support()
        if not bool_cache_point:
            # Early return because the installed botocore predates cachePoint.
            return list_system
        dict_cache_point: dict[str, str] = {"type": "default"}
        if (
            bool_ttl
            and prompt_cache.retention is AIPromptCacheRetention.EXTENDED
            and self.capabilities.supports_prompt_cache_1h_ttl
        ):
            dict_cache_point["ttl"] = "1h"
        list_system.append({"cachePoint": dict_cache_point})
        # Normal return with the system text followed by its checkpoint.
        return list_system

    def _build_user_content(
        self,
        prompt: str,
        other_params: AICompletionsPromptParamsBase | None,
    ) -> list[dict[str, Any]]:
        """
        Build AWS Bedrock message content supporting optional image attachments.
        """

        content_parts: list[dict[str, Any]] = [{"text": prompt}]
        if other_params is None or not other_params.has_included_media:
            return content_parts

        for (
            _,
            media_type,
            media_bytes,
            mime_type,
        ) in other_params.iter_included_media():
            if media_type is not SupportedDataType.IMAGE:
                continue

            if len(media_bytes) > AICompletionsPromptParamsBase.MAX_IMAGE_BYTES:
                raise ValueError(
                    "Image attachment exceeds the maximum allowed size of "
                    f"{AICompletionsPromptParamsBase.MAX_IMAGE_BYTES} bytes."
                )

            content_parts.append(
                {
                    "image": {
                        "format": self._derive_image_format(mime_type),
                        "source": {"bytes": media_bytes},
                    }
                }
            )

        return content_parts

    @staticmethod
    def _derive_image_format(mime_type: str) -> str:
        """
        Extract the provider-specific image format token from a MIME type.
        """

        return mime_type.split("/", maxsplit=1)[-1]

    @staticmethod
    def _repair_json(raw_json: str) -> str:
        """
        Attempt a minimal repair of malformed JSON returned by the model.

        The current implementation simply returns the original string, acting as a
        placeholder hook for more advanced repair strategies if needed later.
        """

        return raw_json

    # ── Conversation and structured output (Converse API, 2.15.0) ───────────
    # boto3 has no async client and no per-call timeout override. The async
    # variants run the synchronous call on a worker thread, and a per-call
    # timeout uses a runtime client built with that read timeout.

    DICT_FINISH_REASON_MAP: ClassVar[dict[str, AIFinishReason]] = {
        "end_turn": AIFinishReason.COMPLETE,
        "stop_sequence": AIFinishReason.COMPLETE,
        "max_tokens": AIFinishReason.LENGTH,
        "tool_use": AIFinishReason.TOOL_USE,
        "guardrail_intervened": AIFinishReason.REFUSAL,
        "content_filtered": AIFinishReason.REFUSAL,
    }

    PROVIDER_ENGINE_TOKEN: ClassVar[str] = "bedrock"

    # Distinct per-call timeouts whose clients are kept; the oldest is dropped.
    INT_MAX_TIMEOUT_CLIENTS: ClassVar[int] = 8

    def _client_for_call(self, request_timeout_seconds: float | None) -> Any:
        """
        The runtime client for one call: the engine's own client, or one
        built with the call's timeout as its botocore read timeout.

        boto3 has no per-call timeout, so each distinct timeout gets its own
        client, kept for reuse (at most INT_MAX_TIMEOUT_CLIENTS of them).

        Raises:
            ValueError: The timeout is not positive.
            AiProviderCapabilityUnsupportedError: The engine was built with a
                caller-supplied bedrock_client, which cannot be rebuilt with
                another timeout.
        """
        if request_timeout_seconds is None:
            # Normal return with the engine's own client.
            return self.client
        float_timeout: float = float(request_timeout_seconds)
        if float_timeout <= 0:
            raise ValueError("request_timeout_seconds must be positive.")
        if getattr(self, "_bool_injected_client", False):
            raise AiProviderCapabilityUnsupportedError(
                f"{type(self).__name__} model '{self.model_name}' was built with "
                "a caller-supplied bedrock_client, which cannot take a per-call "
                "timeout. Configure botocore read_timeout on that client, or "
                "build the engine without bedrock_client."
            )
        dict_clients: OrderedDict[float, Any] | None = getattr(
            self, "_dict_timeout_clients", None
        )
        if dict_clients is None:
            # An instance built without __init__ (tests) starts its cache here.
            dict_clients = self._dict_timeout_clients = OrderedDict()
            self._lock_timeout_clients = threading.Lock()
        with self._lock_timeout_clients:
            client: Any = dict_clients.get(float_timeout)
            if client is None:
                client = self._create_runtime_client(
                    config=Config(
                        read_timeout=float_timeout,
                        connect_timeout=min(float_timeout, 60.0),
                    )
                )
                dict_clients[float_timeout] = client
                while len(dict_clients) > self.INT_MAX_TIMEOUT_CLIENTS:
                    dict_clients.popitem(last=False)
            else:
                dict_clients.move_to_end(float_timeout)
        # Normal return with the timeout's client.
        return client

    async def _asend_prompt_provider(
        self,
        prompt: str,
        *,
        system_prompt: str | None,
        max_response_tokens: int | None,
        request_timeout_seconds: float | None,
        other_params: AICompletionsPromptParamsBase | None,
    ) -> str:
        """Async twin of send_prompt; runs the boto3 call on a worker thread."""
        # Normal return with the response text.
        return await asyncio.to_thread(
            self.send_prompt,
            prompt,
            system_prompt=system_prompt,
            max_response_tokens=max_response_tokens,
            request_timeout_seconds=request_timeout_seconds,
            other_params=other_params,
        )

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
        """Async twin of the structured-output hook, on a worker thread."""
        # Normal return with the structured result.
        return await asyncio.to_thread(
            self._send_structured_output_provider,
            response_schema=response_schema,
            system_prompt=system_prompt,
            prompt=prompt,
            messages=messages,
            max_response_tokens=max_response_tokens,
            request_timeout_seconds=request_timeout_seconds,
            provider_options=provider_options,
            prompt_cache=prompt_cache,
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
        """Async twin of the conversation hook, on a worker thread."""
        # Normal return with the turn.
        return await asyncio.to_thread(
            self._send_conversation_provider,
            system_prompt=system_prompt,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            max_response_tokens=max_response_tokens,
            request_timeout_seconds=request_timeout_seconds,
            provider_options=provider_options,
            prompt_cache=prompt_cache,
        )

    def _raise_request_error(self, exception: Exception) -> None:
        """Base hook; see _raise_bedrock_request_error."""
        self._raise_bedrock_request_error(exception)

    def _raise_bedrock_request_error(self, exception: Exception) -> None:
        """
        Re-raises one botocore transport error as the typed request error.

        Carries the HTTP status code from ClientError response metadata so
        caller-owned backoff can classify 429/5xx uniformly across engines.
        Non-transport exceptions propagate unchanged.
        """
        if isinstance(exception, ClientError):
            dict_response: dict[str, Any] = getattr(exception, "response", None) or {}
            raw_status = dict_response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            int_status: int | None = raw_status if isinstance(raw_status, int) else None
            str_code, _ = self._client_error_code_and_message(exception)
            if int_status is None:
                # An error inside a stream that opened with 200 has no status
                # of its own.
                int_status = self.DICT_STREAM_ERROR_STATUS.get(str_code)
            raise AiProviderRequestError(
                f"Bedrock request failed: {exception}{self._region_hint(exception)}",
                status_code=int_status,
                provider_engine=self.PROVIDER_ENGINE_TOKEN,
                fallback_reason=self._classify_fallback_reason(exception, int_status),
                # Bedrock service quotas and model access are granted per
                # model, so another Bedrock model on the account can serve.
                account_wide=(
                    False if str_code in self.FROZENSET_PER_MODEL_ERROR_CODES else None
                ),
            ) from exception
        if isinstance(exception, BotoCoreError):
            raise AiProviderRequestError(
                f"Bedrock request failed before a status was available: "
                f"{exception}",
                status_code=None,
                provider_engine=self.PROVIDER_ENGINE_TOKEN,
                fallback_reason=classify_transport_fallback_reason(
                    isinstance(exception, ReadTimeoutError)
                ),
            ) from exception
        # Normal return so non-transport exceptions propagate unchanged.
        return None

    # Converse error codes by fallback reason; see
    # https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html#API_runtime_Converse_Errors
    DICT_FALLBACK_REASON_BY_ERROR_CODE: ClassVar[dict[str, AiFallbackReason]] = {
        "ThrottlingException": AiFallbackReason.RATE_LIMITED,
        "ServiceUnavailableException": AiFallbackReason.UNAVAILABLE,
        "InternalServerException": AiFallbackReason.UNAVAILABLE,
        "ModelNotReadyException": AiFallbackReason.UNAVAILABLE,
        "ModelErrorException": AiFallbackReason.UNAVAILABLE,
        "ModelStreamErrorException": AiFallbackReason.UNAVAILABLE,
        "ModelTimeoutException": AiFallbackReason.UNAVAILABLE,
        "ServiceQuotaExceededException": AiFallbackReason.QUOTA_EXHAUSTED,
        "ResourceNotFoundException": AiFallbackReason.MODEL_UNAVAILABLE,
        # Credential and account failures; another provider can still serve.
        "AccessDeniedException": AiFallbackReason.AUTH_REJECTED,
        "UnrecognizedClientException": AiFallbackReason.AUTH_REJECTED,
        "InvalidSignatureException": AiFallbackReason.AUTH_REJECTED,
        "ExpiredTokenException": AiFallbackReason.AUTH_REJECTED,
    }

    # The HTTP status Converse documents for each error a stream can carry.
    DICT_STREAM_ERROR_STATUS: ClassVar[dict[str, int]] = {
        "InternalServerException": 500,
        "ModelStreamErrorException": 424,
        "ServiceUnavailableException": 503,
        "ThrottlingException": 429,
        "ValidationException": 400,
    }

    # Error codes whose quota or access is scoped to one model, so a fallback
    # layer must not skip the account's other models after one of them.
    FROZENSET_PER_MODEL_ERROR_CODES: ClassVar[frozenset[str]] = frozenset(
        {"ServiceQuotaExceededException", "AccessDeniedException"}
    )

    @classmethod
    def _classify_fallback_reason(
        cls, exception: ClientError, status_code: int | None
    ) -> AiFallbackReason | None:
        """
        Maps one botocore ClientError to a fallback reason.

        Reads the Converse error code, because Bedrock reports throttling,
        quota, and model availability under distinct codes that share HTTP
        statuses. A ValidationException that names an invalid model id is a
        configuration error and maps to MODEL_UNAVAILABLE.

        Args:
            exception: botocore ClientError.
            status_code: HTTP status from the response metadata, if any.

        Returns:
            The fallback reason, or None when another model would not help.
        """
        str_code, str_message = cls._client_error_code_and_message(exception)
        if str_code in cls.DICT_FALLBACK_REASON_BY_ERROR_CODE:
            # Early return with the code-specific reason.
            return cls.DICT_FALLBACK_REASON_BY_ERROR_CODE[str_code]
        if str_code == "ValidationException":
            # Early return: an invalid model id (often the region) is the one
            # validation failure another model could serve.
            return (
                AiFallbackReason.MODEL_UNAVAILABLE
                if "model identifier is invalid" in str_message.lower()
                else None
            )
        if str_code in cls.NON_RETRYABLE_ERROR_CODES:
            # Early return: a request problem (bad input, unsupported media)
            # that no model will fix.
            return None
        # Normal return: an unlisted code (regional throttle spellings such
        # as "Throttling" or "TooManyRequestsException") classifies by status.
        return classify_fallback_reason_by_status(status_code)

    @staticmethod
    def _client_error_code_and_message(exception: ClientError) -> tuple[str, str]:
        """
        Reads the Converse error code and message from one ClientError.

        Args:
            exception: botocore ClientError.

        Returns:
            (code, message), each "" when absent.
        """
        dict_error: dict[str, Any] = (getattr(exception, "response", None) or {}).get(
            "Error"
        ) or {}
        # An error inside a ConverseStream body spells its code with a small
        # first letter (throttlingException); raise it to match the others.
        str_code: str = str(dict_error.get("Code") or "")
        # Normal return with the two fields as strings.
        return str_code[:1].upper() + str_code[1:], str(dict_error.get("Message") or "")

    def _region_hint(self, exception: Exception) -> str:
        """
        Returns a hint when Bedrock rejects the model id, which most often
        means the model is not offered in the configured region.
        """
        if "model identifier is invalid" not in str(exception):
            # Early return: not a model-availability failure.
            return ""
        # Normal return with the region the client used.
        return (
            f" Model '{self.model}' may not be offered in region "
            f"'{self.region}'; check the model's Bedrock regions and set "
            "AWS_REGION (or pass region=) accordingly."
        )

    def _is_retryable_client_error(self, exception: Exception) -> bool:
        """
        Classifies one exception as retryable per the base error-code policy.
        """
        if isinstance(exception, ClientError):
            str_error_code, _ = self._client_error_code_and_message(exception)
            # Normal return based on the shared non-retryable code set.
            return str_error_code not in self.NON_RETRYABLE_ERROR_CODES
        # Normal return treating other transport errors as retryable.
        return isinstance(exception, BotoCoreError)

    def _execute_converse_with_retries(
        self,
        callable_converse: Any,
        *,
        retry_override: str | None = None,
    ) -> dict[str, Any]:
        """
        Runs one Converse call through the engine retry schedule.

        retry_override "none" (from provider_options) collapses the schedule
        to a single attempt for that call. Exhausted or non-retryable
        transport failures surface as typed AiProviderRequestError.
        """
        list_delays: list[float] = list(self.backoff_delays)
        if retry_override is not None:
            if normalize_retry_policy(retry_override) == RETRY_POLICY_NONE:
                list_delays = [0.0]
        # Loop through the retry schedule while preserving backoff behavior.
        for attempt, delay in enumerate(list_delays, start=1):
            try:
                # Normal return with the raw Converse response dictionary.
                return callable_converse()
            except Exception as exception:
                bool_last_attempt: bool = attempt == len(list_delays)
                if bool_last_attempt or not self._is_retryable_client_error(exception):
                    self._raise_bedrock_request_error(exception)
                    raise
                self._sleep_with_backoff(delay)
        raise RuntimeError("Unreachable: converse retry schedule was empty.")

    @staticmethod
    def _build_converse_tool_config(
        tools: list[AITool],
        tool_choice: str | None,
        list_builtin_tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """
        Maps provider-neutral tools onto the Converse toolConfig shape.

        Args:
            tools: The caller's own tools.
            tool_choice: The forced tool choice, or None.
            list_builtin_tools: The call's built-in tools as Converse
                system tool entries, from the tool adapter.
        """
        list_provider_tools: list[dict[str, Any]] = [
            *AIToolAdapterBedrock.caller_tools(tools),
            *(list_builtin_tools or []),
        ]
        dict_tool_config: dict[str, Any] = {"tools": list_provider_tools}
        if tool_choice == AI_TOOL_CHOICE_ANY:
            dict_tool_config["toolChoice"] = {"any": {}}
        elif tool_choice is not None:
            dict_tool_config["toolChoice"] = {"tool": {"name": tool_choice}}
        # Normal return with the Converse-shaped tool configuration.
        return dict_tool_config

    def _usage_from_converse(self, dict_response: dict[str, Any]) -> AITokenUsage:
        """
        Builds the provider-neutral usage model from one Converse response.
        """
        dict_writes: dict[str, int | None] = self._cache_write_kwargs(dict_response)
        # Normal return with the provider-neutral token usage model.
        return AITokenUsage(
            input_tokens=self._extract_bedrock_prompt_tokens(dict_response),
            output_tokens=self._extract_bedrock_completion_tokens(dict_response),
            cached_input_tokens=self._extract_bedrock_cached_tokens(dict_response),
            total_tokens=self._extract_bedrock_total_tokens(dict_response),
            cache_write_5m_tokens=dict_writes.get("provider_cache_write_5m_tokens"),
            cache_write_1h_tokens=dict_writes.get("provider_cache_write_1h_tokens"),
        )

    # Converse caps temperature at 1.0 on Claude, Nova, Llama and Mistral.
    PROVIDER_TEMPERATURE_MAX: ClassVar[float] = 1.0
    # Claude models whose thinking text is omitted unless asked for.
    TUPLE_THINKING_OMITTED_MODEL_MARKERS: ClassVar[tuple[str, ...]] = (
        "claude-opus-4-7",
        "claude-opus-4-8",
        "claude-opus-5",
        "claude-sonnet-5",
        "claude-haiku-5",
        "claude-fable-5",
        "claude-mythos",
    )

    def _apply_converse_call_options(
        self,
        dict_request_kwargs: dict[str, Any],
        caller_max_tokens: int | None = None,
    ) -> None:
        """
        Applies the call's thinking-text request and temperature to a built
        Converse request, after provider_options are merged so a caller's
        own inferenceConfig or thinking fields are taken into account. An
        output limit Nova 2 rejects at high effort is removed here too, since
        provider_options can set either one.

        Args:
            dict_request_kwargs: The built request, edited in place.
            caller_max_tokens: The call's max_response_tokens, if set.
        """
        dict_fields: Any = dict_request_kwargs.get("additionalModelRequestFields")
        dict_thinking: Any = (
            dict_fields.get("thinking") if isinstance(dict_fields, dict) else None
        )
        str_model: str = str(self.model or "").lower()
        bool_omitted: bool = THINKING_TEXT_REQUESTED.get() and any(
            m in str_model for m in self.TUPLE_THINKING_OMITTED_MODEL_MARKERS
        )
        dict_display: dict[str, Any] | None = None
        if (
            bool_omitted
            and dict_thinking is None
            and claude_thinking_class(str(self.model or "")) == CLAUDE_CLASS_ALWAYS_ON
        ):
            # Always-on models get no `thinking` field from the level, so the
            # display request brings its own, as on the Messages API.
            dict_display = {"type": "adaptive", "display": "summarized"}
        elif (
            bool_omitted
            and isinstance(dict_thinking, dict)
            and dict_thinking.get("type") in ("adaptive", "enabled")
            and "display" not in dict_thinking
        ):
            dict_display = {**dict_thinking, "display": "summarized"}
        if dict_display is not None:
            # Copies, so a caller's own provider_options dicts stay unchanged.
            dict_request_kwargs["additionalModelRequestFields"] = {
                **(dict_fields if isinstance(dict_fields, dict) else {}),
                "thinking": dict_display,
            }
        raw_inference: Any = dict_request_kwargs.get("inferenceConfig")
        inference_config: dict[str, Any] = (
            dict(raw_inference) if isinstance(raw_inference, dict) else {}
        )
        dict_request_kwargs["inferenceConfig"] = inference_config
        if self._is_nova_high(dict_request_kwargs.get("additionalModelRequestFields")):
            self._drop_nova_max_tokens(inference_config, caller_max_tokens)
        inference_config.update(
            self._temperature_request_kwargs(
                str_reject_reason=self._converse_temperature_reject_reason(
                    dict_request_kwargs
                ),
                bool_caller_set="temperature" in inference_config,
                caller_value=inference_config.get("temperature"),
            )
        )
        dict_request_kwargs.update(
            self._refusal_detail_kwargs(
                dict_request_kwargs.get("additionalModelResponseFieldPaths")
            )
        )

    @property
    def _is_claude_model(self) -> bool:
        """Whether the model id names an Anthropic Claude model."""
        # Normal return; an application inference profile's id names no model.
        return "anthropic.claude" in str(self.model or "").lower()

    def _refusal_detail_kwargs(self, caller_paths: Any = None) -> dict[str, Any]:
        """
        Asks Converse for a Claude refusal's `stop_details`, which it leaves
        out by default: the category in it decides whether AWS bills the
        refusal. AWS ignores the path on an answer that has none.

        Args:
            caller_paths: The response field paths the caller asked for,
                kept ahead of this one. A full list is sent as it is.

        Returns:
            The request's `additionalModelResponseFieldPaths`, or nothing for
            another vendor's model.
        """
        if not self._is_claude_model:
            # Early return: only Claude has the field.
            return {}
        list_paths: list[str] = list(caller_paths or [])
        if (
            REFUSAL_DETAILS_PATH not in list_paths
            and len(list_paths) < INT_CONVERSE_MAX_RESPONSE_FIELD_PATHS
        ):
            list_paths.append(REFUSAL_DETAILS_PATH)
        # Normal return with a new list, so the caller's own stays unchanged.
        return {"additionalModelResponseFieldPaths": list_paths}

    def _is_unbilled_converse_stop(
        self,
        str_stop_reason: str | None,
        dict_model_fields: dict[str, Any] | None,
        *,
        bool_had_output: bool,
    ) -> bool:
        """
        Whether AWS bills nothing for an answer that stopped this way: Claude
        declined before any output, in a category AWS does not bill. Converse
        reports a refusal as `content_filtered`.

        Args:
            str_stop_reason: The Converse stop reason.
            dict_model_fields: The answer's `additionalModelResponseFields`,
                which hold the refusal's `stop_details`.
            bool_had_output: Whether the answer had any content.
        """
        dict_fields: dict[str, Any] = dict_model_fields or {}
        # Normal return: only a Claude refusal can be unbilled. Without the
        # field, the category is unknown, so the refusal counts as billed.
        return (
            self._is_claude_model
            and (str_stop_reason or "").strip().lower() == STOP_REASON_CONTENT_FILTERED
            and "stop_details" in dict_fields
            and is_unbilled_refusal(
                dict_fields["stop_details"], bool_had_output=bool_had_output
            )
        )

    def _is_unbilled_converse_response(self, dict_response: dict[str, Any]) -> bool:
        """_is_unbilled_converse_stop for a whole Converse response."""
        dict_message: dict[str, Any] = (dict_response.get("output") or {}).get(
            "message"
        ) or {}
        # Normal return: a refusal before any output has no content, or only
        # an empty text block.
        return self._is_unbilled_converse_stop(
            dict_response.get("stopReason"),
            dict_response.get("additionalModelResponseFields"),
            bool_had_output=has_output(dict_message.get("content")),
        )

    def _converse_temperature_reject_reason(
        self, dict_request_kwargs: dict[str, Any]
    ) -> str | None:
        """
        Why this Converse request cannot carry a temperature, or None: the
        model takes only its default sampling parameters, or Claude's
        extended thinking is on.
        """
        str_model: str = str(self.model or "").lower()
        if any(
            marker in str_model
            for marker in AICompletionsCapabilitiesBedrock.TUPLE_NO_SAMPLING_PARAMS_MODEL_MARKERS
        ):
            # Early return: the model takes only its default.
            return TEMPERATURE_REASON_MODEL_REJECTS
        if claude_thinking_class(str(self.model or "")) == CLAUDE_CLASS_ALWAYS_ON:
            # Early return: an always-on Claude (Fable, Mythos) always thinks,
            # with or without a thinking field, so it takes only the default.
            return TEMPERATURE_REASON_THINKING_ON
        dict_fields: Any = dict_request_kwargs.get("additionalModelRequestFields")
        dict_thinking: Any = (
            dict_fields.get("thinking") if isinstance(dict_fields, dict) else None
        )
        if isinstance(dict_thinking, dict) and dict_thinking.get("type") not in (
            None,
            "disabled",
        ):
            # Early return: Claude thinking requires the default temperature.
            return TEMPERATURE_REASON_THINKING_ON
        if self._is_nova_high(dict_fields):
            # Early return: Nova 2 at high effort rejects sampling parameters.
            return TEMPERATURE_REASON_THINKING_ON
        # Normal return: the request can carry a temperature.
        return None

    def _build_turn_result_from_converse(
        self, dict_response: dict[str, Any]
    ) -> AITurnResult:
        """
        Maps one Converse response onto the provider-neutral turn.

        Converse content blocks are already plain dictionaries, so raw_content
        is the output message content list, replayable verbatim inside the
        next assistant message.
        """
        list_content: list[dict[str, Any]] = (
            dict_response.get("output", {}).get("message", {}).get("content", []) or []
        )
        list_text_parts: list[str] = []
        list_thinking_parts: list[str] = []
        list_tool_calls: list[AIToolCall] = []
        # A tool call for a built-in tool the caller runs is marked with its
        # kind, when the call offered that kind.
        set_offered_kinds: frozenset[str] = AIToolAdapterBedrock.offered_kinds(
            builtin_tools_for_call()
        )
        # Loop over content blocks so text and tool calls align with replay.
        for dict_block in list_content:
            if "text" in dict_block:
                list_text_parts.append(str(dict_block.get("text") or ""))
            elif "citationsContent" in dict_block:
                # Text the model wrote together with the sources it cites.
                list_text_parts.extend(
                    str(dict_cited.get("text") or "")
                    for dict_cited in dict_block["citationsContent"].get("content")
                    or []
                )
            elif "reasoningContent" in dict_block:
                dict_reasoning: Any = dict_block.get("reasoningContent") or {}
                dict_reasoning_text: Any = (
                    dict_reasoning.get("reasoningText")
                    if isinstance(dict_reasoning, dict)
                    else None
                ) or {}
                str_reasoning: Any = (
                    dict_reasoning_text.get("text")
                    if isinstance(dict_reasoning_text, dict)
                    else None
                )
                if isinstance(str_reasoning, str) and str_reasoning:
                    list_thinking_parts.append(str_reasoning)
            elif "toolUse" in dict_block:
                dict_tool_use: dict[str, Any] = dict_block.get("toolUse") or {}
                if dict_tool_use.get("type") == SERVER_TOOL_USE_TYPE:
                    # A system tool AWS ran (web search); its result is the
                    # next block, and the caller has nothing to run.
                    continue
                str_tool_name: str = str(dict_tool_use.get("name") or "")
                str_builtin_kind: str | None = (
                    AIToolAdapterBedrock.builtin_kind_of_call(str_tool_name)
                )
                list_tool_calls.append(
                    AIToolCall(
                        id=str(dict_tool_use.get("toolUseId") or ""),
                        name=str_tool_name,
                        input=dict(dict_tool_use.get("input") or {}),
                        builtin_tool=(
                            str_builtin_kind
                            if str_builtin_kind in set_offered_kinds
                            else None
                        ),
                    )
                )
        str_stop_reason: str = str(dict_response.get("stopReason", "") or "").lower()
        finish_reason: AIFinishReason = self._normalize_finish_reason(
            str_stop_reason if str_stop_reason else None,
            self.DICT_FINISH_REASON_MAP,
        )
        str_text: str = "".join(list_text_parts)
        report: AIBuiltinToolReport = AIToolAdapterBedrock.report(list_content)
        turn: AITurnResult = AITurnResult(
            text=str_text if str_text else None,
            thinking_text="\n\n".join(list_thinking_parts) or None,
            tool_calls=list_tool_calls,
            finish_reason=finish_reason,
            raw_content=list_content,
            usage=self._usage_from_converse(dict_response),
            builtin_tool_uses=report.uses,
            sources=report.sources,
            builtin_tool_calls=report.calls,
        )
        if self._is_unbilled_converse_response(dict_response):
            turn._billed_usage = AITokenUsage()
        # Normal return with the provider-neutral turn result.
        return turn

    def _observed_converse_turn_result(
        self, dict_response: dict[str, Any]
    ) -> AiApiObservedCompletionsResultModel[AITurnResult]:
        """
        Wraps one Converse response as an observed conversation-turn result.
        """
        turn_result: AITurnResult = self._build_turn_result_from_converse(dict_response)
        # Normal return with the observed turn result and usage metadata.
        return AiApiObservedCompletionsResultModel(
            return_value=turn_result,
            raw_output_text=turn_result.text or "",
            finish_reason=str(dict_response.get("stopReason", "") or "") or None,
            provider_prompt_tokens=turn_result.usage.input_tokens,
            provider_completion_tokens=turn_result.usage.output_tokens,
            provider_reasoning_tokens=turn_result.usage.reasoning_tokens,
            provider_cached_input_tokens=turn_result.usage.cached_input_tokens,
            **self._cache_write_kwargs(dict_response),
            provider_total_tokens=turn_result.usage.total_tokens,
            dict_metadata={
                "tool_call_count": len(turn_result.tool_calls),
                **uses_metadata(turn_result.builtin_tool_uses),
            },
            **self._bedrock_reported_kwargs(dict_response),
            uncharged=self._is_unbilled_converse_response(dict_response),
        )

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

    def _build_converse_conversation_request(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[AITool],
        tool_choice: str | None,
        max_response_tokens: int | None,
        dict_merge_options: dict[str, Any],
        prompt_cache: AIPromptCacheHint | None,
    ) -> dict[str, Any]:
        """
        Builds the request for one conversation turn, which Converse and
        ConverseStream both take.

        Raises:
            ValueError: The model accepts no forced tool choice.
        """
        if tool_choice is not None and any(
            marker in self.model.lower()
            for marker in AICompletionsCapabilitiesBedrock.TUPLE_NO_FORCED_TOOL_CHOICE_MODEL_MARKERS
        ):
            # Early exit: the provider rejects any forced tool choice for
            # these models, so fail before the network call.
            raise ValueError(
                f"{self.model} does not accept a forced tool_choice. Pass "
                "tool_choice=None and name the tool in the prompt instead."
            )
        dict_request_kwargs: dict[str, Any] = {
            "modelId": self.model,
            "messages": messages,
            "system": self._build_converse_system(
                system_prompt, prompt_cache, messages, dict_merge_options
            ),
            "inferenceConfig": {
                "maxTokens": max_response_tokens or self._default_max_tokens(1024)
            },
        }
        tool_request: AIToolRequest = AIToolAdapterBedrock.builtin_request(
            builtin_tools_for_call(), self.completions_model
        )
        if tool_request.tools and not max_response_tokens:
            dict_request_kwargs["inferenceConfig"]["maxTokens"] = (
                self._default_max_tokens(self.SYSTEM_TOOL_DEFAULT_MAX_TOKENS)
            )
        if tools or tool_request.tools:
            dict_request_kwargs["toolConfig"] = self._build_converse_tool_config(
                tools, tool_choice, tool_request.tools
            )
        int_max_tokens: int = int(dict_request_kwargs["inferenceConfig"]["maxTokens"])
        dict_request_kwargs.update(
            self._thinking_converse_kwargs(
                max_tokens=int_max_tokens,
                tool_choice=tool_choice,
                inference_config=dict_request_kwargs["inferenceConfig"],
            )
        )
        # The caller's options can still replace the thinking fields, so
        # _apply_converse_call_options decides on the finished request whether
        # Nova 2 takes a limit.
        dict_request_kwargs["inferenceConfig"].setdefault("maxTokens", int_max_tokens)
        dict_request_kwargs.update(dict_merge_options)
        # After the thinking fields and the caller's options, which share
        # additionalModelRequestFields with Claude's built-in tools.
        AIToolAdapterBedrock.apply_request_fields(
            dict_request_kwargs, tool_request, messages
        )
        self._apply_converse_call_options(
            dict_request_kwargs,
            max_response_tokens or self._max_tokens_option(dict_merge_options),
        )
        # Normal return with the request.
        return dict_request_kwargs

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
        Sends one conversation turn via the Converse API with toolConfig.
        """
        call_client: Any = self._client_for_call(request_timeout_seconds)
        dict_merge_options, str_retry_override = self._split_provider_options(
            provider_options
        )
        dict_request_kwargs: dict[str, Any] = self._build_converse_conversation_request(
            system_prompt=system_prompt,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            max_response_tokens=max_response_tokens,
            dict_merge_options=dict_merge_options,
            prompt_cache=prompt_cache,
        )
        call_client = self._client_for_thinking(call_client, dict_request_kwargs)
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
            dict_response: dict[str, Any] = self._execute_converse_with_retries(
                lambda: call_client.converse(**dict_request_kwargs),
                retry_override=str_retry_override,
            )
            # Normal return with the observed conversation turn.
            return self._observed_converse_turn_result(dict_response)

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
        Streams one conversation turn via the ConverseStream API.
        """
        call_client: Any = self._client_for_call(request_timeout_seconds)
        dict_merge_options, str_retry_override = self._split_provider_options(
            provider_options
        )
        dict_request_kwargs: dict[str, Any] = self._build_converse_conversation_request(
            system_prompt=system_prompt,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            max_response_tokens=max_response_tokens,
            dict_merge_options=dict_merge_options,
            prompt_cache=prompt_cache,
        )
        call_client = self._client_for_thinking(call_client, dict_request_kwargs)

        rebuilder: ConverseTurnRebuilder = ConverseTurnRebuilder(
            "Bedrock", self.PROVIDER_ENGINE_TOKEN
        )

        def _open() -> OpenTurnStream:
            dict_opened: dict[str, Any] = self._execute_converse_with_retries(
                lambda: call_client.converse_stream(**dict_request_kwargs),
                retry_override=str_retry_override,
            )
            # The AWS request id comes with the opened stream, not its events.
            rebuilder.dict_response_metadata = dict(
                dict_opened.get("ResponseMetadata") or {}
            )
            event_stream: Any = dict_opened["stream"]
            interrupter: StreamInterrupter | None = bedrock_stream_interrupter(
                event_stream
            )
            if interrupter is not None:
                register_stream_closer(interrupter)
            # Normal return with the stream, ready to read.
            return OpenTurnStream(
                events=event_stream,
                close=getattr(event_stream, "close", None),
                interrupter=interrupter,
            )

        # Normal return with the event stream.
        return stream_conversation_turn(
            self,
            rebuilder=rebuilder,
            callable_open=_open,
            callable_observe=self._observed_converse_turn_result,
            callable_raise_error=self._raise_bedrock_stream_error,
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
        )

    def _raise_bedrock_stream_error(self, exception: Exception) -> None:
        """
        Types an error met while opening or reading a ConverseStream body.
        botocore reads the body through urllib3 and lets its errors through,
        and reports a damaged event with a parser error of its own.
        """
        self._raise_bedrock_request_error(exception)
        if isinstance(exception, (Urllib3Error, EventStreamParserError)):
            raise AiProviderRequestError(
                "Bedrock's stream was interrupted: "
                f"{type(exception).__name__}: {exception}",
                status_code=None,
                provider_engine=self.PROVIDER_ENGINE_TOKEN,
                fallback_reason=classify_transport_fallback_reason(
                    isinstance(exception, Urllib3TimeoutError)
                ),
            ) from exception
        # Normal return so other exceptions propagate unchanged.
        return None

    # Converse ContentBlock members as of botocore 1.43.40, used only when the
    # installed service model cannot be read. AWS adds members over time
    # (1.43.80 added toolAddition and toolRemoval), so a frozen list would
    # reject blocks Converse accepts; _converse_content_block_keys reads the
    # installed model instead and falls back to this.
    CONVERSE_CONTENT_BLOCK_KEYS_FALLBACK: ClassVar[frozenset[str]] = frozenset(
        {
            "audio",
            "cachePoint",
            "citationsContent",
            "document",
            "guardContent",
            "image",
            "reasoningContent",
            "searchResult",
            "text",
            "toolResult",
            "toolUse",
            "video",
        }
    )

    # Cache for the resolved member set; the service model does not change
    # within a process, and shape lookup walks a large JSON model.
    _FROZENSET_CONVERSE_BLOCK_KEYS: ClassVar[frozenset[str] | None] = None
    # (accepts cachePoint in system, accepts cachePoint ttl) for the installed
    # botocore; None until first read.
    _TUPLE_CACHE_POINT_SUPPORT: ClassVar[tuple[bool, bool] | None] = None

    _FROZENSET_CONVERSE_PARAMS: ClassVar[frozenset[str] | None] = None

    def _known_provider_option_keys(self) -> frozenset[str] | None:
        """
        Reports the top-level Converse request parameters botocore accepts.

        Provider options are merged into the Converse request kwargs, and
        botocore validates parameter names client-side, so an unrecognized key
        raises ParamValidationError before the request is sent. Read from the
        installed service model so a botocore that adds a parameter does not
        have it dropped here.

        Returns:
            Converse input member names, or None when the model cannot be
            read.
        """
        if AiBedrockCompletions._FROZENSET_CONVERSE_PARAMS is not None:
            # Early return with the resolved set; the model is process-stable.
            return AiBedrockCompletions._FROZENSET_CONVERSE_PARAMS
        try:
            import botocore.session

            frozenset_params: frozenset[str] = frozenset(
                botocore.session.get_session()
                .get_service_model("bedrock-runtime")
                .operation_model("Converse")
                .input_shape.members.keys()
            )
        except Exception as exception:
            # Early return: a botocore whose model cannot be read must not
            # cost the caller their options.
            _LOGGER.debug(
                "Could not read the Converse input shape (%s); "
                "forwarding provider_options unfiltered.",
                exception,
            )
            return None
        AiBedrockCompletions._FROZENSET_CONVERSE_PARAMS = frozenset_params
        # Normal return with the accepted Converse parameters.
        return frozenset_params

    def _normalize_messages(
        self,
        messages: list[dict[str, Any]] | None,
    ) -> list[dict[str, Any]] | None:
        """
        Translates interface-shaped messages into Converse content blocks.

        AIBaseCompletions documents messages as {role, content} dictionaries
        with string content; the Converse API requires content to be a list of
        blocks, and botocore rejects a bare string client-side before the
        request leaves the process. Entries whose content is already a list
        pass through unchanged, so a history carrying
        _extend_messages_with_turn_provider and
        _build_tool_result_message_provider output stays valid. Converse names
        the assistant role "assistant", matching the documented shape, so only
        the content wrapping differs.

        Args:
            messages: Caller-managed history in interface or Converse shape.

        Returns:
            New list of Converse-shaped messages, or None when the caller
            passed None.

        Raises:
            ValueError: When a message carries content this engine cannot
                translate, such as another engine's raw_content blocks.
        """
        if messages is None:
            # Early return: the structured surfaces accept a bare prompt.
            return None
        list_normalized: list[dict[str, Any]] = []
        # Loop over messages so each interface-shaped entry maps to blocks.
        for dict_message in messages:
            content: Any = dict_message.get("content")
            if is_neutral_content(content):
                # Neutral text, image, and PDF parts become Converse blocks.
                str_neutral_role: str = str(dict_message.get("role", "user"))
                list_neutral: list[Any] = neutral_parts(content, str_neutral_role)
                # A text-only model (DeepSeek, Qwen, GLM) refuses images here.
                self._require_conversation_images(list_neutral)
                list_normalized.append(
                    {
                        "role": str_neutral_role,
                        "content": self._converse_blocks_for_neutral(list_neutral),
                    }
                )
                continue
            if isinstance(content, list) and self._is_converse_block_list(content):
                # Already Converse-shaped: helper output passes through.
                list_normalized.append(dict_message)
                continue
            if not isinstance(content, str):
                # Neither string content nor Converse blocks is another
                # engine's shape. Forwarding it reaches botocore and raises
                # the same in-process ParamValidationError this method exists
                # to prevent, so name the helpers instead of guessing.
                raise ValueError(
                    "bedrock messages must carry string content or Converse "
                    "content blocks ("
                    + ", ".join(sorted(self._converse_content_block_keys()))
                    + "); got "
                    f"{type(content).__name__}. Replay assistant turns via "
                    "extend_messages_with_turn and tool results via "
                    "build_tool_result_message."
                )
            list_normalized.append(
                {
                    "role": str(dict_message.get("role", "user")),
                    "content": [{"text": content}],
                }
            )
        # Normal return with Converse-shaped messages.
        return list_normalized

    @staticmethod
    def _converse_blocks_for_neutral(list_parts: list[Any]) -> list[dict[str, Any]]:
        """
        Converse content blocks for neutral parts: `text`, `image` with raw
        bytes, and `document` (PDF) with raw bytes and a name.

        Converse names a document with letters, digits, spaces, hyphens,
        parentheses, and square brackets, no two spaces together, and unique
        within the message; it also wants a text block beside a document, so
        one is added when the message has none.
        """
        list_blocks: list[dict[str, Any]] = []
        set_names: set[str] = set()
        bool_has_document: bool = False
        # Loop over the parts in order.
        for int_index, part in enumerate(list_parts):
            int_limit: int | None = (
                INT_CONVERSE_MAX_IMAGE_BYTES
                if part.kind == MEDIA_KIND_IMAGE
                else (
                    INT_CONVERSE_MAX_DOCUMENT_BYTES
                    if part.kind == MEDIA_KIND_PDF
                    else None
                )
            )
            if int_limit is not None and len(part.data) > int_limit:
                # Refused here, not by Converse with a ValidationException.
                raise ValueError(
                    f"A {part.kind} of {len(part.data)} bytes exceeds Bedrock "
                    f"Converse's limit of {int_limit} bytes."
                )
            if part.kind == MEDIA_KIND_IMAGE:
                list_blocks.append(
                    {
                        "image": {
                            "format": part.mime_type.split("/", 1)[1],
                            "source": {"bytes": part.data},
                        }
                    }
                )
            elif part.kind == MEDIA_KIND_PDF:
                str_stem: str = re.sub(
                    r"\.pdf$", "", part.filename or "", flags=re.IGNORECASE
                )
                str_name: str = (
                    re.sub(
                        r"\s{2,}", " ", re.sub(r"[^A-Za-z0-9 ()\[\]-]", " ", str_stem)
                    ).strip()
                    or f"document {int_index + 1}"
                )
                while str_name in set_names:
                    str_name = f"{str_name} ({int_index + 1})"
                set_names.add(str_name)
                bool_has_document = True
                list_blocks.append(
                    {
                        "document": {
                            "format": "pdf",
                            "name": str_name,
                            "source": {"bytes": part.data},
                        }
                    }
                )
            else:
                list_blocks.append({"text": part.text})
        if bool_has_document and not any("text" in block for block in list_blocks):
            list_blocks.append({"text": "See the attached document."})
        # Normal return with the Converse blocks.
        return list_blocks

    @classmethod
    def _converse_content_block_keys(cls) -> frozenset[str]:
        """
        Returns the Converse ContentBlock members the installed SDK accepts.

        Read from the bedrock-runtime service model rather than hardcoded, so
        a botocore upgrade that adds a block type does not make this engine
        reject content Converse accepts. Resolved once per process.

        Returns:
            Member names of the ContentBlock shape, or
            CONVERSE_CONTENT_BLOCK_KEYS_FALLBACK when the model cannot be read.
        """
        if cls._FROZENSET_CONVERSE_BLOCK_KEYS is not None:
            # Early return with the resolved set; the model is process-stable.
            return cls._FROZENSET_CONVERSE_BLOCK_KEYS
        try:
            import botocore.session

            frozenset_keys: frozenset[str] = frozenset(
                botocore.session.get_session()
                .get_service_model("bedrock-runtime")
                .shape_for("ContentBlock")
                .members.keys()
            )
        except Exception as exception:
            # A botocore whose model or API differs must not break sending;
            # the fallback still covers every block this library emits.
            _LOGGER.debug(
                "Could not read the Converse ContentBlock shape (%s); "
                "using the built-in member list.",
                exception,
            )
            frozenset_keys = cls.CONVERSE_CONTENT_BLOCK_KEYS_FALLBACK
        AiBedrockCompletions._FROZENSET_CONVERSE_BLOCK_KEYS = frozenset_keys
        # Normal return with the resolved member set.
        return frozenset_keys

    @classmethod
    def _converse_cache_point_support(cls) -> tuple[bool, bool]:
        """
        Reports whether the installed botocore accepts cachePoint and its ttl.

        Older botocore releases reject a system cachePoint block, or its ttl
        field, with ParamValidationError before any request is sent. Reading
        the service model keeps a cost-only hint from failing a request on
        those releases. Resolved once per process.

        Returns:
            Tuple of (system accepts cachePoint, cachePoint accepts ttl);
            (False, False) when the service model cannot be read.
        """
        if cls._TUPLE_CACHE_POINT_SUPPORT is not None:
            # Early return with the resolved support; the model is process-stable.
            return cls._TUPLE_CACHE_POINT_SUPPORT
        try:
            import botocore.session

            service_model = botocore.session.get_session().get_service_model(
                "bedrock-runtime"
            )
            bool_cache_point: bool = (
                "cachePoint" in service_model.shape_for("SystemContentBlock").members
            )
            bool_ttl: bool = bool_cache_point and (
                "ttl" in service_model.shape_for("CachePointBlock").members
            )
        except Exception as exception:
            _LOGGER.debug(
                "Could not read the Converse cachePoint shape (%s); "
                "prompt cache hints will be ignored.",
                exception,
            )
            bool_cache_point, bool_ttl = False, False
        AiBedrockCompletions._TUPLE_CACHE_POINT_SUPPORT = (bool_cache_point, bool_ttl)
        # Normal return with the resolved support flags.
        return bool_cache_point, bool_ttl

    @classmethod
    def _is_converse_block_list(cls, content: list[Any]) -> bool:
        """
        Reports whether every entry is a Converse ContentBlock.

        Anthropic and OpenAI also carry list content, tagged with "type"
        rather than a Converse block name, so a bare isinstance(list) check
        would forward their history into the ParamValidationError this engine
        is avoiding.

        The test is that every key is a Converse member, not that some key is.
        An Anthropic text block is {"type": "text", "text": ...}, which does
        carry "text"; botocore rejects it on the unknown "type" key, so an
        intersection test would still let it through.

        Args:
            content: The content list from one caller-supplied message.

        Returns:
            True when the list is non-empty and every entry is a non-empty
            dict whose keys are all Converse ContentBlock members.
        """
        if not content:
            # Early return: an empty list names no block and Converse rejects it.
            return False
        # Normal return: every entry must be wholly Converse-shaped.
        return all(
            isinstance(block, dict)
            and bool(block)
            and block.keys() <= cls._converse_content_block_keys()
            for block in content
        )

    def _build_tool_result_message_provider(
        self,
        *,
        tool_call_id: str,
        result: dict[str, Any],
        is_error: bool,
    ) -> dict[str, Any]:
        """
        Builds one Converse toolResult user message.
        """
        dict_tool_result: dict[str, Any] = {
            "toolUseId": tool_call_id,
            "content": [{"json": result}],
        }
        if is_error:
            dict_tool_result["status"] = "error"
        # Normal return with the Converse-shaped tool-result entry.
        return {"role": "user", "content": [{"toolResult": dict_tool_result}]}

    def _extend_messages_with_turn_provider(
        self,
        *,
        messages: list[dict[str, Any]],
        turn: AITurnResult,
    ) -> None:
        """
        Appends one Converse assistant message wrapping the raw content blocks.
        """
        messages.append({"role": "assistant", "content": turn.raw_content})
        # Normal return after appending the assistant turn.
        return None

    def _native_output_schema(self, response_schema: dict[str, Any]) -> dict[str, Any]:
        """
        The schema in the form this model's structured output accepts.

        Claude rejects keywords such as `maxItems` and `minimum`, and objects
        that do not set `additionalProperties: false`. The open-weight
        families accept both, so their schemas are sent unchanged.
        """
        if "claude" in self.model.lower():
            # Early return with the schema Claude accepts.
            return build_claude_output_schema(
                response_schema, bool_string_lengths=False
            )
        # Normal return with the caller's schema.
        return response_schema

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
        Generates structured output via Converse outputConfig.textFormat.

        Reachable only on models whose capabilities flag structured-output
        support (AWS's supported-model list; see the capabilities class).
        """
        call_client: Any = self._client_for_structured_output(request_timeout_seconds)
        dict_merge_options, str_retry_override = self._split_provider_options(
            provider_options
        )
        str_system_prompt: str = self._resolve_system_prompt(
            system_prompt,
            None,
            AICompletionsPromptParamsBase.DEFAULT_STRICT_SCHEMA_SYSTEM_PROMPT,
        )
        list_messages: list[dict[str, Any]] = list(messages or [])
        if prompt is not None and prompt.strip():
            str_redacted_prompt: str = self.pii_middleware.process_input(prompt)
            list_messages.append(
                {"role": "user", "content": [{"text": str_redacted_prompt}]}
            )
        dict_request_kwargs: dict[str, Any] = {
            "modelId": self.model,
            "messages": list_messages,
            "system": self._build_converse_system(
                str_system_prompt, prompt_cache, list_messages, dict_merge_options
            ),
            "inferenceConfig": {"maxTokens": max_response_tokens},
            "outputConfig": {
                "textFormat": {
                    "type": "json_schema",
                    "structure": {
                        "jsonSchema": {
                            # The Converse API takes the schema as a JSON
                            # string; botocore rejects a dict before sending.
                            "schema": json.dumps(
                                self._native_output_schema(response_schema)
                            ),
                            "name": "structured_output",
                        }
                    },
                }
            },
        }
        dict_request_kwargs.update(
            self._thinking_converse_kwargs(
                max_tokens=max_response_tokens,
                inference_config=dict_request_kwargs["inferenceConfig"],
            )
        )
        dict_request_kwargs.update(dict_merge_options)
        self._apply_converse_call_options(dict_request_kwargs)
        dict_input_metadata: dict[str, ObservabilityMetadataValue] = {
            "response_mode": self.RESPONSE_MODE_STRUCTURED,
            "prompt_char_count": len(prompt) if prompt else 0,
            "message_count": len(messages) if messages else 0,
            "max_response_tokens": max_response_tokens,
        }

        def _execute_structured() -> (
            AiApiObservedCompletionsResultModel[AIStructuredOutputResult]
        ):
            dict_response: dict[str, Any] = self._execute_converse_with_retries(
                lambda: call_client.converse(**dict_request_kwargs),
                retry_override=str_retry_override,
            )
            str_stop_reason: str = str(
                dict_response.get("stopReason", "") or ""
            ).lower()
            finish_reason: AIFinishReason = self._normalize_finish_reason(
                str_stop_reason if str_stop_reason else None,
                self.DICT_FINISH_REASON_MAP,
            )
            usage: AITokenUsage = self._usage_from_converse(dict_response)
            list_content: list[dict[str, Any]] = (
                dict_response.get("output", {}).get("message", {}).get("content", [])
                or []
            )
            str_raw_text: str = "".join(
                str(dict_block.get("text") or "")
                for dict_block in list_content
                if "text" in dict_block
            )
            structured_result: AIStructuredOutputResult = (
                self._parse_structured_output_json(
                    raw_output_text=str_raw_text,
                    finish_reason=finish_reason,
                    usage=usage,
                    provider_label="Bedrock Converse API",
                )
            )
            # Normal return with the observed structured output result.
            return AiApiObservedCompletionsResultModel(
                return_value=structured_result,
                raw_output_text=structured_result.raw_text,
                finish_reason=str(dict_response.get("stopReason", "") or "") or None,
                provider_prompt_tokens=usage.input_tokens,
                provider_completion_tokens=usage.output_tokens,
                provider_reasoning_tokens=usage.reasoning_tokens,
                provider_cached_input_tokens=usage.cached_input_tokens,
                **self._cache_write_kwargs(dict_response),
                provider_total_tokens=usage.total_tokens,
                **self._bedrock_reported_kwargs(dict_response),
                uncharged=self._is_unbilled_converse_response(dict_response),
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
        )
        # Normal return with the caller-facing structured output result.
        return observed_result.return_value
