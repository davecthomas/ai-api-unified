# ai_google_gemini_completions.py
"""
Google Gemini completions implementation with structured prompting support.

Environment Variables Required:
    GOOGLE_GEMINI_API_KEY: API key used by default when GOOGLE_AUTH_METHOD is unset.
    GOOGLE_AUTH_METHOD: (optional) api_key | service_account
    GOOGLE_APPLICATION_CREDENTIALS: Path to service account JSON file for service-account auth
    COMPLETIONS_MODEL_NAME: (optional) Override default model, defaults to 'gemini-2.5-flash'

Default Endpoints:
    Uses Google Gemini APIs for text generation, defaulting to API-key auth.

Features:
    - Text completion generation
    - Structured prompting with function calling support
    - Schema-based response generation
    - Exponential backoff retry for rate limits and transient errors
    - Comprehensive error handling for authentication and API failures
    - Consistent with other provider patterns in this library

Error Handling:
    - HTTP 401: Clear authentication error with retry suggestion
    - HTTP 429/5xx: Exponential backoff retry with max attempts
    - Network errors: Retry with backoff
    - JSON parse errors: Clear error messages
"""

from __future__ import annotations

import base64
import itertools
import json
import logging
import time
from collections.abc import Iterator
from typing import Any, ClassVar, Type

from google import genai
from google.genai import errors as gerr
from google.genai.types import GenerateContentResponse
from pydantic import ValidationError

import ai_api_unified.ai_google_base as ai_google_base_module
from ai_api_unified.ai_completions_exceptions import (
    StructuredResponseTokenLimitError,
)
from ai_api_unified.ai_google_base import (
    AIGoogleBase,
    classify_gemini_fallback_reason,
)

from ..conversation_media import (
    MEDIA_KIND_IMAGE,
    MEDIA_KIND_PDF,
    is_neutral_content,
    neutral_parts,
)
from ..ai_base import (
    AI_TOOL_CHOICE_ANY,
    AIBaseCompletions,
    AiApiObservedCompletionsResultModel,
    AIFinishReason,
    AIStructuredOutputResult,
    AIStructuredPrompt,
    AICompletionsPromptParamsBase,
    AIConversationStreamEvent,
    AIPromptCacheHint,
    AITokenUsage,
    AITool,
    AIToolCall,
    AITurnResult,
    RETRY_POLICY_DEFAULT,
    RETRY_POLICY_NONE,
    SupportedDataType,
    normalize_retry_policy,
    register_stream_closer,
    resolve_retry_policy,
)
from ..builtin_tools import (
    AIBuiltinTool,
    AIBuiltinToolReport,
    builtin_tools_for_call,
    uses_metadata,
)
from .ai_conversation_stream import OpenTurnStream, stream_conversation_turn
from .ai_google_gemini_streams import (
    GeminiStreamInterrupter,
    GeminiTurnRebuilder,
    install_stream_hooks,
    read_with_interrupter,
)
from .ai_google_gemini_tools import AIToolAdapterGoogleGemini
from .ai_tool_adapter import AIToolRequest
from ..thinking import (
    THINKING_TEXT_REQUESTED,
    AIThinkingLevel,
    gemini_thinking_config,
)
from ..ai_provider_exceptions import (
    AiFallbackReason,
    AiProviderRequestError,
    classify_transport_fallback_reason,
)
from ..middleware.observability_runtime import (
    AiApiCallResultSummaryModel,
    ObservabilityMetadataValue,
)
from ..middleware.stream_usage_estimate import request_char_count
from ..pricing.pricing_registry import PROVIDER_GOOGLE, enforce_model_lifecycle
from ..util.env_settings import EnvSettings
from ..util.sdk_http import TUPLE_HTTP_TIMEOUT_ERRORS, TUPLE_HTTP_TRANSPORT_ERRORS
from ..util.log_safety import describe_exception
from .ai_google_gemini_capabilities import (
    AICompletionsCapabilitiesGoogle,
    AICompletionsPromptParamsGoogle,
)

GOOGLE_GENAI_ERRORS: object = gerr

_LOGGER: logging.Logger = logging.getLogger(__name__)

# Constants
DEFAULT_COMPLETIONS_MODEL: str = "gemini-3.8-flash"
DEFAULT_FALLBACK_MODEL: str = "gemini-3.8-flash"
MAX_RETRIES: int = 5
INITIAL_BACKOFF_DELAY: float = 1.0
BACKOFF_MULTIPLIER: float = 2.0
MAX_JITTER: float = 1.0
RETRY_STATUS_CODES: set[int] = {429, 500, 502, 503, 504}
STRUCTURED_DEFAULT_TEMPERATURE: float = 0.1
STRUCTURED_DEFAULT_TOP_P: float = 0.8
GENERATE_CONTENT_ACTION: str = "generateContent"
# Catalog queries block a metadata call that has an instant static
# fallback, so one retry absorbs a rate-limit blip without the multi-second
# sleep the completions budget would spend.
LIST_MODELS_MAX_RETRIES: int = 1
# How long a resolved model list stays good. The failure window is short so a
# recovered provider is picked up quickly, and non-zero so a provider that
# cannot answer at all costs one round trip per window rather than one per
# call.
LIST_MODELS_CACHE_TTL_SECONDS: float = 900.0
LIST_MODELS_FAILURE_TTL_SECONDS: float = 60.0

# Model specifications based on https://ai.google.dev/gemini-api/docs/models#model-variations
# Pricing source: Vertex AI Generative AI pricing tables (online, <=200K input tokens tier).
#  - Gemini 2.5 Pro: $1.25 / 1M input tokens  → 0.00125 / 1k
#  - Gemini 2.5 Flash: $0.30 / 1M input tokens → 0.00030 / 1k
#  - Gemini 2.5 Flash-Lite: $0.10 / 1M input tokens → 0.00010 / 1k
# Context window and status only. Pricing now lives in the pricing registry
# (single source of truth); lifecycle (deprecated/retired) is enforced there.
# Context window assumed for a model GEMINI_MODEL_SPECS does not list.
UNLISTED_MODEL_CONTEXT_TOKENS: int = 128_000

GEMINI_MODEL_SPECS: dict[str, dict[str, Any]] = {
    # Gemini 4 (GA Oct-Nov 2026): Carbon is the top reasoning tier, Neon the
    # faster reasoning tier, Hydrogen the Flash-equivalent. One 1,048,576
    # token window is shared by input and output (models.list 2026-12-14).
    "gemini-4-carbon": {"max_context_tokens": 1_048_576, "status": "Latest Stable"},
    "gemini-4-neon": {"max_context_tokens": 1_048_576, "status": "Latest Stable"},
    # Requests for Argon route to Carbon from 2026-12-15.
    "gemini-4-argon": {"max_context_tokens": 1_048_576, "status": "Deprecated"},
    "gemini-4-hydrogen": {
        "max_context_tokens": 1_048_576,
        "status": "Latest Stable",
    },
    # Gemini 3.x generation; token limits confirmed via the models.get API
    # 2026-08-03 and 2026-09-25: 1,048,576 in / 65,536 out.
    "gemini-3.8-flash": {"max_context_tokens": 1_048_576, "status": "Stable"},
    "gemini-3.7-flash": {"max_context_tokens": 1_048_576, "status": "Deprecated"},
    "gemini-3.6-flash": {"max_context_tokens": 1_048_576, "status": "Stable"},
    # Requests for 3.5 Flash route to 3.6 Flash.
    "gemini-3.5-flash": {"max_context_tokens": 1_048_576, "status": "Deprecated"},
    "gemini-3.5-flash-lite": {
        "max_context_tokens": 1_048_576,
        "status": "Latest Stable",
    },
    "gemini-3.1-flash-lite": {
        "max_context_tokens": 1_048_576,
        "status": "Deprecated",
    },
    # Latest pro tier is preview-only on the Gemini API as of 2026-08.
    "gemini-3.1-pro-preview": {"max_context_tokens": 1_048_576, "status": "Preview"},
    # Previous stable generation
    # Since 2026-12-01, 3.8 Flash answers for 2.5 Pro and 3.5 Flash-Lite for
    # 2.5 Flash.
    "gemini-2.5-pro": {"max_context_tokens": 1_048_576, "status": "Deprecated"},
    "gemini-2.5-flash": {"max_context_tokens": 1_048_576, "status": "Deprecated"},
    "gemini-2.5-flash-lite": {
        "max_context_tokens": 1_048_576,
        "status": "Stable",
    },
    # The 2.0 family and gemini-1.5-*-002 were removed: all are retired by
    # Google. models.list stopped naming the 2.0 models and generateContent
    # answers 404 for each (probed 2026-08-26), matching the 1.5 pair. This
    # list is also the fallback served when the live catalog cannot be
    # reached, so a dead entry here would be advertised as callable on
    # exactly the degraded path that cannot check it. The pricing registry
    # keeps RETIRED lifecycle entries so a request for them fails fast with a
    # clear error naming the replacement.
}


class GoogleGeminiCompletions(AIBaseCompletions, AIGoogleBase):
    """
    Google Gemini completions client with structured prompting support.

    Supports text generation and structured responses using function calling
    and schema-based generation.
    """

    # The class attribute is how AIFactory reads an engine's default model.
    DEFAULT_COMPLETIONS_MODEL: ClassVar[str] = DEFAULT_COMPLETIONS_MODEL

    def __init__(
        self,
        model: str = "",
        *,
        retry_policy: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Initialize Google Gemini completions client.

        Args:
            model: Completions model name, defaults to DEFAULT_COMPLETIONS_MODEL
            retry_policy: "default" keeps the engine's exponential-backoff
                retries; "none" disables them (single attempt). Falls back to
                the COMPLETIONS_RETRY_POLICY environment setting, then
                "default".
            base_url: Optional API base-URL override (gateways, proxies,
                local test servers). Falls back to
                GOOGLE_GEMINI_BASE_URL_OVERRIDE. Must be https:// unless it
                targets a loopback host.
            api_key: Optional API key for this client alone. Omitted, the
                key and auth method come from the settings, as always.
                Passed, the client uses API-key auth with it.
            dimensions: Not used for completions but kept for interface compatibility
        """
        AIGoogleBase.__init__(self, **kwargs)
        self._str_base_url_override: str | None = base_url
        self._str_api_key_override: str | None = api_key
        self.env: EnvSettings = EnvSettings()
        self.retry_policy: str = resolve_retry_policy(
            str_explicit=retry_policy,
            object_configured=self.env.get_setting(
                "COMPLETIONS_RETRY_POLICY", RETRY_POLICY_DEFAULT
            ),
        )
        self.geo_residency: str | None = self.env.get_geo_residency()
        if self.geo_residency:
            _LOGGER.warning(
                "AI_API_GEO_RESIDENCY=%s requested, but Google Gemini does not support data residency constraints. Using default location configuration.",
                self.geo_residency,
            )

        # Set model with fallbacks
        self.completions_model: str = model or self.env.get_setting(
            "COMPLETIONS_MODEL_NAME", self.DEFAULT_COMPLETIONS_MODEL
        )

        # Apply lifecycle policy on the requested model before any fallback so a
        # retired model fails fast instead of being silently swapped.
        enforce_model_lifecycle(PROVIDER_GOOGLE, self.completions_model)

        # A model the catalog does not list is sent as given, as the OpenAI
        # and Claude engines do, with a conservative context window. Gemini
        # answers an id it does not serve with an error the caller sees.
        if self.completions_model not in GEMINI_MODEL_SPECS:
            _LOGGER.info(
                "Model %s is not in the Gemini catalog; sending it as given "
                "with a %d-token context window.",
                self.completions_model,
                UNLISTED_MODEL_CONTEXT_TOKENS,
            )

        AIBaseCompletions.__init__(self, model=self.completions_model, **kwargs)

        # Initialize the client
        self._initialize_client()

        # Set up retry configuration
        self.max_retries: int = MAX_RETRIES
        self.initial_delay: float = INITIAL_BACKOFF_DELAY
        self.backoff_multiplier: float = BACKOFF_MULTIPLIER
        self.max_jitter: float = MAX_JITTER

    def _initialize_client(self) -> None:
        """Initialize the Google Gemini client with proper authentication."""
        ai_google_base_module.genai = genai
        ai_google_base_module.gerr = gerr
        dict_client_kwargs: dict[str, Any] = {
            "model": self.completions_model,
            "base_url": getattr(self, "_str_base_url_override", None),
        }
        str_own_key: str | None = getattr(self, "_str_api_key_override", None)
        if str_own_key is not None:
            # Passed only when set, so the call is unchanged without one.
            dict_client_kwargs["api_key"] = str_own_key
        self.client = self.get_client(**dict_client_kwargs)

    @property
    def model_name(self) -> str:
        """Return the current completions model name."""
        return self.completions_model

    @property
    def list_model_names(self) -> list[str]:
        """
        Returns completion model names, checked against the live catalog.

        The provider's catalog differs per auth path (Gemini API vs
        Vertex), project, and region, so the static GEMINI_MODEL_SPECS list
        can name models the current credentials cannot invoke. A successful
        query returns the spec entries the catalog lists, in spec order,
        plus the configured model, so model_name always appears here.

        How much the query verifies depends on the auth path. The Gemini API
        publishes supported_actions, so entries that cannot generateContent
        are dropped. Vertex publishes none — the SDK's Vertex converter does
        not map the field — and its publisher catalog is not scoped to
        GOOGLE_LOCATION, so there this is a name-presence check: a model
        listed globally but not served in the configured region still passes
        and can still answer 404 on generateContent.

        Unlike the other engines, whose lists are static literals, reading
        this property can make a blocking network call and can sleep on a
        transient error (bounded by LIST_MODELS_MAX_RETRIES). Both outcomes
        are cached per client instance and keyed on the configured model, so
        the cost is one round trip per TTL window rather than one per read.
        Call it off the event loop, as the HTTP service does. When the query
        fails (offline, restricted credentials, mocked SDK) the static spec
        list is returned and that outcome is cached for the shorter failure
        window. A query that answers but names none of the spec entries also
        falls back to the static list, and is cached for the full window,
        because a naming mismatch is stable rather than transient.
        """
        tuple_cache: tuple[str, float, list[str] | None] | None = getattr(
            self, "_list_model_names_cache", None
        )
        if tuple_cache is not None:
            str_cached_model, float_expires_at, list_cached = tuple_cache
            if (
                str_cached_model == self.completions_model
                and time.monotonic() < float_expires_at
            ):
                # Early return with the unexpired cached outcome; None means
                # the live query could not answer, so the static list stands.
                return list(GEMINI_MODEL_SPECS if list_cached is None else list_cached)
        list_resolved, float_ttl_seconds = self._resolve_live_model_names()
        self._list_model_names_cache = (
            self.completions_model,
            time.monotonic() + float_ttl_seconds,
            list_resolved,
        )
        # Normal return with the live-checked entries, or the static list when
        # the catalog could not answer.
        return list(GEMINI_MODEL_SPECS if list_resolved is None else list_resolved)

    def _resolve_live_model_names(self) -> tuple[list[str] | None, float]:
        """
        Resolves the live-checked model list for one cache fill.

        Returns:
            Tuple of the resolved list and the seconds it stays good. The
            list is None when the catalog could not answer, so the caller
            serves the static spec list. A failed call is transient and gets
            the short window; a catalog that answered but named none of the
            spec entries is a stable mismatch, so it gets the full window
            rather than re-querying every minute for the life of the process.
        """
        set_live_names: set[str] | None = self._list_catalog_model_names()
        if set_live_names is None:
            # Early return because the live query failed and already logged.
            return None, LIST_MODELS_FAILURE_TTL_SECONDS
        list_verified: list[str] = [
            str_name for str_name in GEMINI_MODEL_SPECS if str_name in set_live_names
        ]
        if not list_verified:
            _LOGGER.warning(
                "The live Gemini catalog named none of the %d known models; "
                "falling back to the static spec list.",
                len(GEMINI_MODEL_SPECS),
            )
            # Early return: sharing no names reads as a catalog whose naming
            # scheme did not match, not as zero callable models.
            return None, LIST_MODELS_CACHE_TTL_SECONDS
        # The configured model is always listed. The engine sends requests
        # against it, so omitting it would contradict this engine's own
        # model_name. The append covers a model outside the spec dict, which
        # __init__ rewrites today; leaning on that distant guard would leave
        # this promise true only by accident.
        set_listable: set[str] = set(set_live_names) | {self.completions_model}
        list_names: list[str] = [
            str_name for str_name in GEMINI_MODEL_SPECS if str_name in set_listable
        ]
        if self.completions_model not in list_names:
            list_names.append(self.completions_model)
        # Normal return with the live-checked spec entries.
        return list_names, LIST_MODELS_CACHE_TTL_SECONDS

    def _list_catalog_model_names(self) -> set[str] | None:
        """
        Queries the provider catalog for models it serves for generation.

        Transient listing failures retry on LIST_MODELS_MAX_RETRIES, since a
        single rate-limit blip would otherwise downgrade the caller to the
        static list without any signal in the return value.

        Returns:
            Bare model names (resource prefix stripped) the catalog serves,
            filtered by generateContent where the auth path publishes
            supported_actions. None when the listing call fails, so the
            caller can fall back to the static spec list.
        """
        int_max_retries: int | None = self._effective_max_retries()
        if int_max_retries is None:
            int_max_retries = LIST_MODELS_MAX_RETRIES

        def _query_catalog() -> list[str]:
            # Normal return with the catalog names this engine can serve.
            return self.list_models(
                self.client,
                required_action=GENERATE_CONTENT_ACTION,
                bool_strip_resource_prefix=True,
                bool_propagate_errors=True,
            )

        try:
            list_names: list[str] = self._retry_with_exponential_backoff(
                _query_catalog,
                max_retries=int_max_retries,
            )
        except Exception as list_error:
            _LOGGER.warning(
                "Live Gemini model listing failed; falling back to the "
                "static spec list: %s",
                list_error,
            )
            # Early return with None so the caller uses the static list.
            return None
        # Normal return with the catalog names.
        return set(list_names)

    # generateContent's tool shapes and its catalog of built-in tools.
    TOOL_ADAPTER: ClassVar[type[AIToolAdapterGoogleGemini]] = AIToolAdapterGoogleGemini

    def _checked_builtin_tools(
        self, builtin_tools: Any, list_tools: list[AITool]
    ) -> tuple[AIBuiltinTool, ...]:
        """
        Validates a call's built-in tools, and that Gemini can run them
        together; a fallback chain skips this model when it cannot.
        """
        tuple_tools: tuple[AIBuiltinTool, ...] = super()._checked_builtin_tools(
            builtin_tools, list_tools
        )
        AIToolAdapterGoogleGemini.check_tools(
            tuple_tools, f"{type(self).__name__} model '{self.model_name}'"
        )
        # Normal return with the validated tools.
        return tuple_tools

    @property
    def capabilities(self) -> AICompletionsCapabilitiesGoogle:
        """
        Return model capabilities for the current model, less the built-in
        tools models.json denies.
        """
        return AICompletionsCapabilitiesGoogle.for_model(
            self.completions_model
        ).model_copy(update=self._builtin_tool_capabilities())

    @property
    def max_context_tokens(self) -> int:
        """Return the maximum context window size for the current model."""
        dict_spec: dict[str, Any] | None = GEMINI_MODEL_SPECS.get(
            self.completions_model
        )
        # Normal return: the cataloged window, or the conservative default.
        return (
            int(dict_spec["max_context_tokens"])
            if dict_spec is not None
            else UNLISTED_MODEL_CONTEXT_TOKENS
        )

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
        Send a text prompt to Google Gemini and return the response.

        Args:
            prompt: Text prompt to send
            system_prompt: Optional persistent instructions; overrides
                other_params.system_prompt when both are supplied.
            max_response_tokens: Optional response token budget; maps to the
                GenerateContentConfig max_output_tokens field and overrides
                params.max_output_tokens when both are supplied.
            request_timeout_seconds: Optional per-call timeout; maps to
                per-request http_options (SDK milliseconds).
            other_params: Optional Google-specific parameters (AICompletionsPromptParamsGoogle)

        Returns:
            Generated text response
        """
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty or None")

        prompt = self.pii_middleware.process_input(prompt)

        # Use provided params or create default ones
        params = self._coerce_params(other_params)
        if system_prompt is not None and system_prompt.strip():
            params.system_prompt = system_prompt

        system_prompt = params.system_prompt
        int_max_output_tokens: int = max_response_tokens or params.max_output_tokens
        dict_input_metadata: dict[str, ObservabilityMetadataValue] = (
            self._build_completions_observability_input_metadata(
                prompt=prompt,
                system_prompt=system_prompt,
                other_params=params,
                response_mode=self.RESPONSE_MODE_TEXT,
                max_response_tokens=max_response_tokens,
            )
        )

        def _generate_text() -> AiApiObservedCompletionsResultModel[str]:
            try:
                contents: list[dict[str, Any]] = self._build_contents(
                    prompt=prompt, params=params
                )
                config: genai.types.GenerateContentConfig = self._build_config(
                    params=params,
                    system_prompt=system_prompt,
                    max_output_tokens=int_max_output_tokens,
                    request_timeout_seconds=request_timeout_seconds,
                )
                response: GenerateContentResponse = self.client.models.generate_content(
                    model=self.completions_model,
                    contents=contents,
                    config=config,
                )

                if not response.text:
                    _LOGGER.warning("Empty response from Gemini API")
                    return AiApiObservedCompletionsResultModel(
                        return_value="",
                        raw_output_text="",
                        finish_reason=self._extract_gemini_finish_reason(response),
                        provider_prompt_tokens=self._extract_gemini_prompt_tokens(
                            response
                        ),
                        provider_completion_tokens=self._extract_gemini_completion_tokens(
                            response
                        ),
                        provider_cached_input_tokens=self._extract_gemini_cached_tokens(
                            response
                        ),
                        provider_reasoning_tokens=self._extract_gemini_thought_tokens(
                            response
                        ),
                        provider_total_tokens=self._extract_gemini_total_tokens(
                            response
                        ),
                    )

                raw_output_text: str = response.text.strip()
                return AiApiObservedCompletionsResultModel(
                    return_value=raw_output_text,
                    raw_output_text=raw_output_text,
                    finish_reason=self._extract_gemini_finish_reason(response),
                    provider_prompt_tokens=self._extract_gemini_prompt_tokens(response),
                    provider_completion_tokens=self._extract_gemini_completion_tokens(
                        response
                    ),
                    provider_cached_input_tokens=self._extract_gemini_cached_tokens(
                        response
                    ),
                    provider_reasoning_tokens=self._extract_gemini_thought_tokens(
                        response
                    ),
                    provider_total_tokens=self._extract_gemini_total_tokens(response),
                )

            except Exception as generate_error:
                _LOGGER.error(
                    "Failed to generate text: %s", describe_exception(generate_error)
                )
                raise

        observed_result: AiApiObservedCompletionsResultModel[str] = (
            self._execute_provider_call_with_observability(
                capability=self.CLIENT_TYPE_COMPLETIONS,
                operation="send_prompt",
                dict_input_metadata=dict_input_metadata,
                callable_execute=lambda: self._run_with_typed_errors(
                    lambda: self._retry_with_exponential_backoff(
                        _generate_text,
                        max_retries=self._effective_max_retries(),
                    )
                ),
                callable_build_result_summary=lambda result, provider_elapsed_ms: self._build_completions_observability_result_summary(
                    observed_result=result,
                    provider_elapsed_ms=provider_elapsed_ms,
                ),
            )
        )
        sanitized_output: str = self.pii_middleware.process_output(
            observed_result.return_value
        )
        # Normal return with sanitized Gemini text after observability wrapping.
        return sanitized_output

    def _send_prompt_streaming_provider(
        self,
        prompt: str,
        *,
        other_params: AICompletionsPromptParamsBase | None = None,
    ) -> Iterator[str]:
        """
        Stream a text prompt response from Google Gemini chunk by chunk.

        Capability and PII gating already ran in the base template method, so
        the streamed chunks are yielded to the caller unmodified. There is no
        retry wrapper: retrying a partially consumed stream would duplicate
        output.

        Args:
            prompt: Validated text prompt to send.
            other_params: Optional Google-specific parameters (AICompletionsPromptParamsGoogle).

        Returns:
            Iterator of response text chunks in provider order.
        """
        params = self._coerce_params(other_params)
        system_prompt: str | None = params.system_prompt
        dict_input_metadata: dict[str, ObservabilityMetadataValue] = (
            self._build_completions_observability_input_metadata(
                prompt=prompt,
                system_prompt=system_prompt,
                other_params=params,
                response_mode=self.RESPONSE_MODE_TEXT,
            )
        )
        dict_input_metadata["response_streaming"] = True

        dict_stream_state: dict[str, Any] = {
            "list_text_parts": [],
            "int_chunk_count": 0,
            "last_chunk": None,
            "bool_completed": False,
        }

        def _open_stream() -> Iterator[str]:
            contents: list[dict[str, Any]] = self._build_contents(
                prompt=prompt, params=params
            )
            config: genai.types.GenerateContentConfig = self._build_config(
                params=params,
                system_prompt=system_prompt,
                max_output_tokens=params.max_output_tokens,
            )
            stream = self.client.models.generate_content_stream(
                model=self.completions_model,
                contents=contents,
                config=config,
            )
            # Loop through provider chunks so callers see text as it arrives.
            for chunk in stream:
                dict_stream_state["last_chunk"] = chunk
                str_chunk_text: str | None = chunk.text
                if str_chunk_text:
                    dict_stream_state["int_chunk_count"] += 1
                    dict_stream_state["list_text_parts"].append(str_chunk_text)
                    yield str_chunk_text
            dict_stream_state["bool_completed"] = True

        def _build_summary(provider_elapsed_ms: float) -> AiApiCallResultSummaryModel:
            last_chunk = dict_stream_state["last_chunk"]
            str_full_text: str = "".join(dict_stream_state["list_text_parts"])
            observed_result: AiApiObservedCompletionsResultModel[str] = (
                AiApiObservedCompletionsResultModel(
                    return_value=str_full_text,
                    raw_output_text=str_full_text,
                    finish_reason=(
                        self._extract_gemini_finish_reason(last_chunk)
                        if last_chunk is not None
                        else None
                    ),
                    provider_prompt_tokens=(
                        self._extract_gemini_prompt_tokens(last_chunk)
                        if last_chunk is not None
                        else None
                    ),
                    provider_completion_tokens=(
                        self._extract_gemini_completion_tokens(last_chunk)
                        if last_chunk is not None
                        else None
                    ),
                    provider_cached_input_tokens=(
                        self._extract_gemini_cached_tokens(last_chunk)
                        if last_chunk is not None
                        else None
                    ),
                    provider_reasoning_tokens=(
                        self._extract_gemini_thought_tokens(last_chunk)
                        if last_chunk is not None
                        else None
                    ),
                    provider_total_tokens=(
                        self._extract_gemini_total_tokens(last_chunk)
                        if last_chunk is not None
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

        # Normal return with the observability-wrapped Gemini stream.
        return self._execute_streaming_provider_call_with_observability(
            operation="send_prompt_streaming",
            dict_input_metadata=dict_input_metadata,
            callable_open_stream=_open_stream,
            callable_build_result_summary=_build_summary,
        )

    def strict_schema_prompt(
        self,
        prompt: str,
        response_model: Type[AIStructuredPrompt],
        max_response_tokens: int = AIBaseCompletions.STRUCTURED_DEFAULT_MAX_RESPONSE_TOKENS,
        *,
        other_params: AICompletionsPromptParamsBase | None = None,
    ) -> AIStructuredPrompt:
        """
        Generate a structured response using schema-based prompting.

        Args:
            prompt: Text prompt to send
            response_model: Pydantic model class for structured response
            max_response_tokens: Maximum tokens for response
            other_params: Optional provider-specific parameters, including custom system prompt.

        Returns:
            Structured response as an instance of response_model
        """
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty or None")

        prompt = self.pii_middleware.process_input(prompt)

        if not issubclass(response_model, AIStructuredPrompt):
            raise ValueError("response_model must be a subclass of AIStructuredPrompt")

        self._validate_structured_max_response_tokens(
            provider_name=self.PROVIDER_ENGINE_GOOGLE_GEMINI,
            model_name=self.completions_model,
            max_response_tokens=max_response_tokens,
        )

        params = self._coerce_params(other_params)

        system_prompt: str | None = (
            params.system_prompt
            if params.system_prompt is not None
            else AICompletionsPromptParamsBase.DEFAULT_STRICT_SCHEMA_SYSTEM_PROMPT
        )
        dict_input_metadata: dict[str, ObservabilityMetadataValue] = (
            self._build_completions_observability_input_metadata(
                prompt=prompt,
                system_prompt=system_prompt,
                other_params=params,
                response_mode=self.RESPONSE_MODE_STRUCTURED,
                max_response_tokens=max_response_tokens,
            )
        )

        def _generate_structured() -> (
            AiApiObservedCompletionsResultModel[AIStructuredPrompt]
        ):
            try:
                contents = self._build_contents(prompt=prompt, params=params)
                config = self._build_config(
                    params=params,
                    system_prompt=system_prompt,
                    max_output_tokens=max_response_tokens,
                    response_schema=response_model,
                )
                response: GenerateContentResponse = self.client.models.generate_content(
                    model=self.completions_model,
                    contents=contents,
                    config=config,
                )
                raw_output_text: str = response.text or ""
                if self._did_stop_on_max_tokens(response):
                    self._raise_structured_token_limit_error(
                        provider_name=self.PROVIDER_ENGINE_GOOGLE_GEMINI,
                        model_name=self.completions_model,
                        max_response_tokens=max_response_tokens,
                        finish_reason=self._extract_gemini_finish_reason(response),
                        raw_output_text=raw_output_text,
                    )

                if not response.text:
                    _LOGGER.warning(
                        "Empty response from Gemini API for structured prompt"
                    )
                    raise ValueError("Empty response from Gemini API")

                try:
                    content_str = self.pii_middleware.process_output(raw_output_text)
                    response_data = json.loads(content_str)
                    validated_response: AIStructuredPrompt = response_model(
                        **response_data
                    )
                    return AiApiObservedCompletionsResultModel(
                        return_value=validated_response,
                        raw_output_text=raw_output_text,
                        finish_reason=self._extract_gemini_finish_reason(response),
                        provider_prompt_tokens=self._extract_gemini_prompt_tokens(
                            response
                        ),
                        provider_completion_tokens=self._extract_gemini_completion_tokens(
                            response
                        ),
                        provider_cached_input_tokens=self._extract_gemini_cached_tokens(
                            response
                        ),
                        provider_reasoning_tokens=self._extract_gemini_thought_tokens(
                            response
                        ),
                        provider_total_tokens=self._extract_gemini_total_tokens(
                            response
                        ),
                    )
                except json.JSONDecodeError as json_error:
                    _LOGGER.warning(
                        "Failed to parse JSON response: model=%s error=%s response_char_count=%s",
                        self.completions_model,
                        describe_exception(json_error),
                        len(raw_output_text),
                    )
                    raise ValueError(
                        f"Invalid JSON response: {json_error}"
                    ) from json_error
                except ValidationError as validation_error:
                    list_validation_errors: list[dict[str, Any]] = (
                        validation_error.errors()
                    )
                    _LOGGER.warning(
                        "Structured response validation failed: model=%s error_count=%s response_char_count=%s",
                        self.completions_model,
                        len(list_validation_errors),
                        len(raw_output_text),
                    )
                    raise ValueError(
                        "Response validation failed with "
                        f"{len(list_validation_errors)} validation errors."
                    ) from None
            except StructuredResponseTokenLimitError:
                raise
            except Exception as structured_error:
                if "MAX_TOKENS" in str(structured_error).upper():
                    _LOGGER.error(
                        "Gemini structured prompt failed due to MAX_TOKENS for model=%s with max_response_tokens=%s.",
                        self.completions_model,
                        max_response_tokens,
                    )
                _LOGGER.error(
                    "Failed to generate structured response: model=%s error_type=%s",
                    self.completions_model,
                    type(structured_error).__name__,
                )
                raise

        observed_result: AiApiObservedCompletionsResultModel[AIStructuredPrompt] = (
            self._execute_provider_call_with_observability(
                capability=self.CLIENT_TYPE_COMPLETIONS,
                operation="strict_schema_prompt",
                dict_input_metadata=dict_input_metadata,
                callable_execute=lambda: self._run_with_typed_errors(
                    lambda: self._retry_with_exponential_backoff(
                        _generate_structured,
                        max_retries=self._effective_max_retries(),
                    )
                ),
                callable_build_result_summary=lambda result, provider_elapsed_ms: self._build_completions_observability_result_summary(
                    observed_result=result,
                    provider_elapsed_ms=provider_elapsed_ms,
                ),
            )
        )
        # Normal return with validated Gemini structured output after observability wrapping.
        return observed_result.return_value

    @staticmethod
    def _did_stop_on_max_tokens(response: GenerateContentResponse) -> bool:
        """
        Detect whether Gemini stopped generation because token output limit was reached.

        Args:
            response: Google GenerateContentResponse returned by the SDK.

        Returns:
            True when any candidate reports MAX_TOKENS as finish reason, otherwise False.
        """
        try:
            list_candidates: list[Any] = list(response.candidates or [])
        except TypeError:
            # Normal return because candidate collection could not be iterated safely.
            return False

        # Loop over response candidates to find a MAX_TOKENS finish reason.
        for object_candidate in list_candidates:
            try:
                str_finish_reason: str = str(object_candidate.finish_reason)
            except AttributeError:
                continue
            if "MAX_TOKENS" in str_finish_reason.upper():
                # Early return because at least one candidate hit token limit.
                return True

        # Normal return because no candidate reported token-limit termination.
        return False

    def _coerce_params(
        self, other_params: AICompletionsPromptParamsBase | None
    ) -> AICompletionsPromptParamsGoogle:
        """
        Convert base prompt params to Google-specific params while preserving
        media attachments and other shared fields.
        """

        if other_params is None:
            return AICompletionsPromptParamsGoogle()

        if isinstance(other_params, AICompletionsPromptParamsGoogle):
            return other_params

        return AICompletionsPromptParamsGoogle(**other_params.model_dump())

    def _build_contents(
        self,
        prompt: str,
        params: AICompletionsPromptParamsBase,
    ) -> list[dict[str, Any]]:
        """
        Assemble Google Gemini content parts for text and optional media.
        """

        user_parts: list[dict[str, Any]] = [{"text": prompt}]

        if params.has_included_media:
            for (
                _,
                media_type,
                media_bytes,
                mime_type,
            ) in params.iter_included_media():
                if media_type is not SupportedDataType.IMAGE:
                    continue
                if len(media_bytes) > AICompletionsPromptParamsBase.MAX_IMAGE_BYTES:
                    raise ValueError(
                        "Image attachment exceeds the maximum allowed size of "
                        f"{AICompletionsPromptParamsBase.MAX_IMAGE_BYTES} bytes."
                    )
                encoded_bytes: str = base64.b64encode(media_bytes).decode("ascii")
                user_parts.append(
                    {
                        "inline_data": {
                            "mime_type": mime_type,
                            "data": encoded_bytes,
                        }
                    }
                )
        return [{"role": "user", "parts": user_parts}]

    def _thinking_config_kwargs(
        self, other_params: AICompletionsPromptParamsBase | None = None
    ) -> dict[str, Any]:
        """
        The `thinking_config` entry that applies this call's thinking level
        (`thinking_level` on Gemini 3, `thinking_budget` on 2.5), or nothing
        on a model without a thinking control. Merged before
        provider_options, so a caller's own thinking_config wins.
        """
        level: AIThinkingLevel | None = self._thinking_for_call(other_params).applied
        if level is None:
            # Early return: no thinking control on this model.
            return {}
        dict_thinking: dict[str, Any] = dict(
            gemini_thinking_config(self.completions_model, level)
        )
        if THINKING_TEXT_REQUESTED.get() and level != AIThinkingLevel.OFF:
            # Thought summaries come back only when asked for.
            dict_thinking["include_thoughts"] = True
        # Normal return with the provider config for the level.
        return {"thinking_config": dict_thinking}

    @staticmethod
    def _apply_include_thoughts(dict_config_kwargs: dict[str, Any]) -> None:
        """
        Asks for thought summaries on a caller's own `thinking_config` when
        the call set include_thinking. Run after provider_options merge: the
        caller's config replaces the library's, which carried the request.
        Leaves an explicit include_thoughts, a zero thinking_budget, and the
        caller's own object unchanged (a copy is stored).
        """
        if not THINKING_TEXT_REQUESTED.get():
            # Early return: the call did not ask for thinking text.
            return
        config: Any = dict_config_kwargs.get("thinking_config")
        if isinstance(config, dict):
            if "include_thoughts" in config or config.get("thinking_budget") == 0:
                # Early return: the caller decided, or thinking is off.
                return
            dict_config_kwargs["thinking_config"] = {**config, "include_thoughts": True}
            # Early return with the copied dict config.
            return
        if config is None or not hasattr(config, "model_copy"):
            # Early return: nothing the request can be added to.
            return
        if (
            getattr(config, "include_thoughts", None) is not None
            or getattr(config, "thinking_budget", None) == 0
        ):
            # Early return: the caller decided, or thinking is off.
            return
        dict_config_kwargs["thinking_config"] = config.model_copy(
            update={"include_thoughts": True}
        )

    def _build_config(
        self,
        params: AICompletionsPromptParamsGoogle,
        system_prompt: str | None,
        max_output_tokens: int,
        response_schema: Type[AIStructuredPrompt] | None = None,
        *,
        response_json_schema: dict[str, Any] | None = None,
        request_timeout_seconds: float | None = None,
    ) -> genai.types.GenerateContentConfig:
        """
        Construct GenerateContentConfig, including optional system instruction.

        response_schema carries a pydantic class (legacy strict_schema_prompt
        path); response_json_schema carries a raw JSON Schema for
        send_structured_output. request_timeout_seconds maps to per-request
        http_options (the SDK timeout unit is milliseconds).
        """

        config_kwargs: dict[str, Any] = {
            "temperature": params.temperature,
            "top_p": params.top_p,
            "top_k": params.top_k,
            "max_output_tokens": max_output_tokens,
        }

        if system_prompt is not None:
            config_kwargs["system_instruction"] = system_prompt
        config_kwargs.update(self._thinking_config_kwargs(params))

        if response_schema is not None or response_json_schema is not None:
            config_kwargs["response_mime_type"] = "application/json"
            if response_schema is not None:
                config_kwargs["response_schema"] = response_schema
            else:
                config_kwargs["response_json_schema"] = response_json_schema
            default_temperature: float = AICompletionsPromptParamsGoogle.model_fields[
                "temperature"
            ].default
            if params.temperature == default_temperature:
                config_kwargs["temperature"] = STRUCTURED_DEFAULT_TEMPERATURE
            default_top_p: float = AICompletionsPromptParamsGoogle.model_fields[
                "top_p"
            ].default
            if params.top_p == default_top_p:
                config_kwargs["top_p"] = STRUCTURED_DEFAULT_TOP_P

        if request_timeout_seconds is not None:
            config_kwargs["http_options"] = genai.types.HttpOptions(
                timeout=int(request_timeout_seconds * 1000)
            )

        return genai.types.GenerateContentConfig(**config_kwargs)

    @staticmethod
    def _extract_gemini_finish_reason(response: GenerateContentResponse) -> str | None:
        """
        Returns the primary Gemini candidate finish reason when available.

        Args:
            response: Gemini SDK response object returned by `generate_content`.

        Returns:
            Finish reason string when a candidate exists, otherwise None.
        """
        if not response.candidates:
            # Early return because the Gemini response did not include candidates.
            return None
        # Normal return with the primary candidate finish reason.
        return str(response.candidates[0].finish_reason)

    @staticmethod
    def _extract_gemini_prompt_tokens(response: GenerateContentResponse) -> int | None:
        """
        Returns provider-reported prompt token counts from one Gemini response.

        Args:
            response: Gemini SDK response object returned by `generate_content`.

        Returns:
            Provider-reported prompt token count when available, otherwise None.
        """
        try:
            if response.usage_metadata is None:
                # Early return because the Gemini response did not include usage metadata.
                return None
            # Normal return with Gemini prompt token usage.
            return response.usage_metadata.prompt_token_count
        except AttributeError:
            # Early return because the SDK response did not expose usage metadata as expected.
            return None

    @staticmethod
    def _extract_gemini_completion_tokens(
        response: GenerateContentResponse,
    ) -> int | None:
        """
        Returns the billed output token count from one Gemini response: the
        answer (`candidates_token_count`) plus thinking
        (`thoughts_token_count`). Gemini reports the two separately and bills
        both at the output rate, so the answer count alone under-prices any
        call that thinks.

        Args:
            response: Gemini SDK response object returned by `generate_content`.

        Returns:
            Billed output token count when available, otherwise None.
        """
        try:
            if response.usage_metadata is None:
                # Early return because the Gemini response did not include usage metadata.
                return None
            raw_candidates: Any = response.usage_metadata.candidates_token_count
            raw_thoughts: Any = getattr(
                response.usage_metadata, "thoughts_token_count", None
            )
            int_candidates: int | None = (
                raw_candidates if isinstance(raw_candidates, int) else None
            )
            int_thoughts: int | None = (
                raw_thoughts if isinstance(raw_thoughts, int) else None
            )
            if int_candidates is None and int_thoughts is None:
                # Early return: no output count reported.
                return None
            # Normal return with answer plus thinking tokens.
            return (int_candidates or 0) + (int_thoughts or 0)
        except AttributeError:
            # Early return because the SDK response did not expose usage metadata as expected.
            return None

    @staticmethod
    def _extract_gemini_thought_tokens(response: Any) -> int | None:
        """Thinking tokens from one Gemini response, a subset of the output count."""
        usage: Any = getattr(response, "usage_metadata", None)
        raw: Any = getattr(usage, "thoughts_token_count", None)
        # Normal return with the count, or None when not reported.
        return raw if isinstance(raw, int) else None

    @staticmethod
    def _extract_gemini_total_tokens(response: GenerateContentResponse) -> int | None:
        """
        Returns provider-reported total token counts from one Gemini response.

        Args:
            response: Gemini SDK response object returned by `generate_content`.

        Returns:
            Provider-reported total token count when available, otherwise None.
        """
        try:
            if response.usage_metadata is None:
                # Early return because the Gemini response did not include usage metadata.
                return None
            # Normal return with Gemini total token usage.
            return response.usage_metadata.total_token_count
        except AttributeError:
            # Early return because the SDK response did not expose usage metadata as expected.
            return None

    @staticmethod
    def _extract_gemini_cached_tokens(
        response: GenerateContentResponse,
    ) -> int | None:
        """
        Returns provider-reported cached prompt token counts from a Gemini response.

        Gemini reports context-cache hits in
        `usage_metadata.cached_content_token_count`; they are a subset of
        `prompt_token_count`.

        Args:
            response: Gemini SDK response object returned by `generate_content`.

        Returns:
            Provider-reported cached prompt token count when available, otherwise None.
        """
        try:
            if response.usage_metadata is None:
                # Early return because the Gemini response did not include usage metadata.
                return None
            # Normal return with Gemini cached prompt token usage.
            return response.usage_metadata.cached_content_token_count
        except AttributeError:
            # Early return because the SDK response did not expose usage metadata as expected.
            return None

    # ── Conversation, structured output, async, retries (2.15.0) ────────────

    PROVIDER_ENGINE_TOKEN = "google-gemini"

    # Finish-reason markers matched as substrings of str(finish_reason), which
    # renders as e.g. "FinishReason.MAX_TOKENS" on the real SDK.
    TUPLE_LENGTH_FINISH_MARKERS = ("MAX_TOKENS",)
    TUPLE_REFUSAL_FINISH_MARKERS = (
        "SAFETY",
        "RECITATION",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "SPII",
    )

    def _effective_max_retries(self, retry_override: str | None = None) -> int | None:
        """
        Resolves the retry budget for one call from policy and override.

        Returns:
            0 when retries are disabled (single attempt), otherwise None so
            the backoff helper uses the engine default.
        """
        # getattr with a default keeps init-bypassing test doubles working.
        str_policy: str = getattr(self, "retry_policy", RETRY_POLICY_DEFAULT)
        if retry_override is not None:
            str_policy = normalize_retry_policy(retry_override)
        if str_policy == RETRY_POLICY_NONE:
            # Early return with a single-attempt budget.
            return 0
        # Normal return deferring to the engine default retry budget.
        return None

    def _run_with_typed_errors(self, callable_run: Any) -> Any:
        """
        Runs one call and re-raises Google transport errors as the typed error.

        The conversation and structured-output paths already do this inline;
        send_prompt and strict_schema_prompt route through here so every
        public method reports fallback_reason the same way.

        Args:
            callable_run: Zero-argument callable performing the call.

        Returns:
            Whatever callable_run returns.
        """
        try:
            # Normal return with the call's result.
            return callable_run()
        except Exception as exception:
            self._raise_gemini_request_error(exception)
            raise

    def _raise_request_error(self, exception: Exception) -> None:
        """Base hook; see _raise_gemini_request_error."""
        self._raise_gemini_request_error(exception)

    def _raise_gemini_request_error(self, exception: Exception) -> None:
        """
        Re-raises one Google SDK transport error as the typed request error.

        Probes the exception and its cause chain (the retry helper wraps
        exhausted errors in RuntimeError "from" the original) for Google API
        errors and their status codes. Non-Google exceptions propagate
        unchanged.
        """

        def _probe_status_code(error: Any) -> int | None:
            for str_attr in ("code", "status"):
                raw_value = getattr(error, str_attr, None)
                raw_value = getattr(raw_value, "value", raw_value)
                if isinstance(raw_value, int):
                    return raw_value
                if isinstance(raw_value, str) and raw_value.isdigit():
                    return int(raw_value)
            response = getattr(error, "response", None)
            raw_status = getattr(response, "status_code", None)
            if isinstance(raw_status, int):
                return raw_status
            return None

        # Loop over the exception and its cause so wrapped errors still map.
        for candidate in (exception, getattr(exception, "__cause__", None)):
            if candidate is None:
                continue
            str_module: str = type(candidate).__module__ or ""
            if str_module.startswith("google"):
                int_status: int | None = _probe_status_code(candidate)
                reason: AiFallbackReason | None = classify_gemini_fallback_reason(
                    int_status, str(candidate)
                )
                raise AiProviderRequestError(
                    f"Google Gemini request failed: {candidate}"
                    f"{self._vertex_location_hint(int_status)}",
                    status_code=int_status,
                    provider_engine=self.PROVIDER_ENGINE_TOKEN,
                    fallback_reason=reason,
                    # Gemini quotas are per model (for example
                    # GenerateRequestsPerDayPerProjectPerModel), so another
                    # Gemini model on the same key can still serve.
                    account_wide=reason is AiFallbackReason.AUTH_REJECTED,
                ) from exception
        if isinstance(exception, TUPLE_HTTP_TRANSPORT_ERRORS):
            # The SDK raises its httpx transport errors unwrapped (a timeout,
            # a refused connection, a reset mid-response), so map them the
            # way the other engines' SDKs map theirs to a connection error.
            raise AiProviderRequestError(
                f"Google Gemini request failed before a status was available: "
                f"{exception}",
                status_code=None,
                provider_engine=self.PROVIDER_ENGINE_TOKEN,
                fallback_reason=classify_transport_fallback_reason(
                    isinstance(exception, TUPLE_HTTP_TIMEOUT_ERRORS)
                ),
            ) from exception
        # Normal return so non-Google exceptions propagate unchanged.
        return None

    def _normalize_gemini_finish_reason(
        self,
        str_finish_reason: str | None,
        *,
        bool_has_tool_calls: bool,
    ) -> AIFinishReason:
        """
        Maps one Gemini finish-reason string onto the normalized enum.
        """
        if bool_has_tool_calls:
            # Early return because requested tool calls define the turn.
            return AIFinishReason.TOOL_USE
        str_upper: str = (str_finish_reason or "").upper()
        if any(marker in str_upper for marker in self.TUPLE_LENGTH_FINISH_MARKERS):
            # Early return because output was truncated at the budget.
            return AIFinishReason.LENGTH
        if any(marker in str_upper for marker in self.TUPLE_REFUSAL_FINISH_MARKERS):
            # Early return because the response was blocked or declined.
            return AIFinishReason.REFUSAL
        # Normal return because the turn completed normally.
        return AIFinishReason.COMPLETE

    def _usage_from_gemini(self, response: Any) -> AITokenUsage:
        """
        Builds the provider-neutral usage model from one Gemini response.
        """
        # Normal return with the provider-neutral token usage model.
        return AITokenUsage(
            input_tokens=self._extract_gemini_prompt_tokens(response),
            output_tokens=self._extract_gemini_completion_tokens(response),
            cached_input_tokens=self._extract_gemini_cached_tokens(response),
            total_tokens=self._extract_gemini_total_tokens(response),
            reasoning_tokens=self._extract_gemini_thought_tokens(response),
        )

    @staticmethod
    def _serialize_gemini_part(part: Any) -> dict[str, Any]:
        """
        Serializes one candidate content part into a replayable dictionary.

        The JSON dump base64-encodes bytes fields such as thought_signature,
        so the turn stays JSON-safe for the response cache and HTTP callers.
        google-genai decodes the base64 text back to bytes on replay.
        """
        model_dump = getattr(part, "model_dump", None)
        if callable(model_dump):
            try:
                dict_part: Any = model_dump(mode="json", exclude_none=True)
                if isinstance(dict_part, dict):
                    # Early return with the SDK-serialized part.
                    return dict_part
            except TypeError:
                # Fall through to attribute-based reconstruction (test doubles).
                pass
        function_call = getattr(part, "function_call", None)
        if function_call is not None:
            dict_function_call: dict[str, Any] = {
                "name": str(getattr(function_call, "name", "") or ""),
                "args": dict(getattr(function_call, "args", None) or {}),
            }
            return {"function_call": dict_function_call}
        str_text: Any = getattr(part, "text", None)
        if str_text:
            return {"text": str_text}
        # Normal return with an empty part placeholder for unknown shapes.
        return {}

    def _build_turn_result_from_gemini(self, response: Any) -> AITurnResult:
        """
        Maps one Gemini response onto the provider-neutral turn.

        Gemini function calls carry no stable call id, so AIToolCall.id is
        the function name; build_tool_result_message expects that name back.
        """
        list_text_parts: list[str] = []
        list_thinking_parts: list[str] = []
        list_tool_calls: list[AIToolCall] = []
        list_raw_parts: list[dict[str, Any]] = []
        candidates = getattr(response, "candidates", None) or []
        content = getattr(candidates[0], "content", None) if candidates else None
        # Loop over content parts so text, tool calls, and replay parts align.
        for part in getattr(content, "parts", None) or []:
            list_raw_parts.append(self._serialize_gemini_part(part))
            function_call = getattr(part, "function_call", None)
            if function_call is not None:
                str_name: str = str(getattr(function_call, "name", "") or "")
                list_tool_calls.append(
                    AIToolCall(
                        id=str_name,
                        name=str_name,
                        input=dict(getattr(function_call, "args", None) or {}),
                    )
                )
                continue
            str_part_text: Any = getattr(part, "text", None)
            if getattr(part, "thought", None) is True:
                # A thought summary, never part of the answer text.
                if isinstance(str_part_text, str) and str_part_text:
                    list_thinking_parts.append(str_part_text)
                continue
            if str_part_text:
                list_text_parts.append(str_part_text)
        str_finish_reason: str | None = self._extract_gemini_finish_reason(response)
        finish_reason: AIFinishReason = self._normalize_gemini_finish_reason(
            str_finish_reason,
            bool_has_tool_calls=bool(list_tool_calls),
        )
        str_text: str = "".join(list_text_parts)
        report: AIBuiltinToolReport = AIToolAdapterGoogleGemini.report(
            candidates[0] if candidates else None,
            str_model=self.completions_model,
            offered_kinds=AIToolAdapterGoogleGemini.offered_kinds(
                builtin_tools_for_call()
            ),
        )
        # Normal return with the provider-neutral turn result.
        return AITurnResult(
            text=str_text if str_text else None,
            thinking_text="\n\n".join(list_thinking_parts) or None,
            tool_calls=list_tool_calls,
            finish_reason=finish_reason,
            raw_content=list_raw_parts,
            usage=self._usage_from_gemini(response),
            builtin_tool_uses=report.uses,
            sources=report.sources,
            builtin_tool_calls=report.calls,
        )

    _FROZENSET_CONFIG_KEYS: ClassVar[frozenset[str] | None] = None
    TUPLE_NATIVE_THINKING_OPTION_PATHS: ClassVar[tuple[tuple[str, ...], ...]] = (
        ("thinking_config",),
    )

    def _known_provider_option_keys(self) -> frozenset[str] | None:
        """
        Reports the GenerateContentConfig fields this SDK accepts.

        Provider options are splatted into that pydantic model, which forbids
        extra fields, so an unrecognized key fails in-process. The model sets
        populate_by_name, so both the field name and its camelCase alias are
        accepted.

        Returns:
            Field names and aliases, or None when the model exposes no field
            metadata (a mocked SDK in tests).
        """
        if GoogleGeminiCompletions._FROZENSET_CONFIG_KEYS is not None:
            # Early return with the resolved set; the model is process-stable.
            return GoogleGeminiCompletions._FROZENSET_CONFIG_KEYS
        dict_fields: Any = getattr(
            genai.types.GenerateContentConfig, "model_fields", None
        )
        if not isinstance(dict_fields, dict) or not dict_fields:
            # Early return: a mocked or restructured SDK cannot be filtered.
            return None
        set_keys: set[str] = set()
        # Loop over fields so each name and its alias both stay callable.
        for str_name, field_info in dict_fields.items():
            set_keys.add(str_name)
            str_alias: Any = getattr(field_info, "alias", None)
            if isinstance(str_alias, str) and str_alias:
                set_keys.add(str_alias)
        GoogleGeminiCompletions._FROZENSET_CONFIG_KEYS = frozenset(set_keys)
        # Normal return with the accepted config keys.
        return GoogleGeminiCompletions._FROZENSET_CONFIG_KEYS

    def _normalize_messages(
        self,
        messages: list[dict[str, Any]] | None,
    ) -> list[dict[str, Any]] | None:
        """
        Translates interface-shaped messages into Gemini content dictionaries.

        AIBaseCompletions documents messages as {role, content} dictionaries;
        google-genai requires {role, parts: [...]} and names the assistant
        role "model". Entries already carrying "parts" pass through unchanged,
        so a history mixing caller-written messages with
        extend_messages_with_turn and build_tool_result_message output stays
        valid.

        Args:
            messages: Caller-managed history in interface or Gemini shape.

        Returns:
            New list of Gemini-shaped content dictionaries, or None when the
            caller passed None.

        Raises:
            ValueError: When a message carries non-string content this engine
                cannot translate, such as another engine's raw_content blocks.
        """
        if messages is None:
            # Early return: the structured surfaces accept a bare prompt.
            return None
        list_normalized: list[dict[str, Any]] = []
        # Loop over messages so each interface-shaped entry maps to parts.
        for dict_message in messages:
            if "parts" in dict_message:
                # Already Gemini-shaped: extend_messages_with_turn and
                # build_tool_result_message output passes through untouched.
                list_normalized.append(dict_message)
                continue
            content: Any = dict_message.get("content")
            if is_neutral_content(content):
                # Neutral text, image, and PDF parts become Gemini parts;
                # images and PDFs travel as inline data.
                str_neutral_role: str = str(dict_message.get("role", "user"))
                list_parts: list[dict[str, Any]] = []
                # Loop over the validated parts in order.
                for part in neutral_parts(content, str_neutral_role):
                    if part.mime_type == "image/gif":
                        # Not among Gemini's image types (PNG, JPEG, WebP,
                        # HEIC, HEIF); refused here, not by the API.
                        raise ValueError(
                            "google-gemini does not accept GIF images; send PNG, "
                            "JPEG, or WebP."
                        )
                    if part.kind in (MEDIA_KIND_IMAGE, MEDIA_KIND_PDF):
                        list_parts.append(
                            {
                                "inline_data": {
                                    "mime_type": part.mime_type,
                                    "data": part.data,
                                }
                            }
                        )
                    else:
                        list_parts.append({"text": part.text})
                list_normalized.append(
                    {
                        "role": (
                            "model"
                            if str_neutral_role == "assistant"
                            else str_neutral_role
                        ),
                        "parts": list_parts,
                    }
                )
                continue
            if not isinstance(content, str):
                # An entry with neither string content nor parts is another
                # engine's shape. Forwarding it reaches google-genai and
                # raises the same in-process ValidationError this method
                # exists to prevent, so name the helpers instead of guessing.
                raise ValueError(
                    "google-gemini messages must carry string content or "
                    "Gemini-shaped parts; got content of type "
                    f"{type(content).__name__}. Replay assistant turns via "
                    "extend_messages_with_turn and tool results via "
                    "build_tool_result_message."
                )
            str_role: str = str(dict_message.get("role", "user"))
            list_normalized.append(
                {
                    "role": "model" if str_role == "assistant" else str_role,
                    "parts": [{"text": content}],
                }
            )
        # Normal return with Gemini-shaped contents.
        return list_normalized

    def _build_gemini_conversation_config_kwargs(
        self,
        *,
        system_prompt: str,
        tools: list[AITool],
        tool_choice: str | None,
        max_response_tokens: int | None,
        request_timeout_seconds: float | None,
        dict_merge_options: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Builds GenerateContentConfig kwargs for one conversation turn.

        provider_options keys merge into the config kwargs, so callers can set
        any GenerateContentConfig field the engine has not mapped.
        """
        dict_config_kwargs: dict[str, Any] = {"system_instruction": system_prompt}
        if max_response_tokens is not None:
            dict_config_kwargs["max_output_tokens"] = max_response_tokens
        tool_request: AIToolRequest = AIToolAdapterGoogleGemini.builtin_request(
            builtin_tools_for_call(), self.completions_model
        )
        list_provider_tools: list[Any] = [
            *AIToolAdapterGoogleGemini.caller_tools(tools),
            *tool_request.tools,
        ]
        if list_provider_tools:
            dict_config_kwargs["tools"] = list_provider_tools
        # What the built-in tools need beside their definitions (a location
        # for Maps, in tool_config).
        dict_config_kwargs.update(tool_request.request_fields)
        if tool_choice is not None:
            dict_config_kwargs["tool_config"] = genai.types.ToolConfig(
                function_calling_config=genai.types.FunctionCallingConfig(
                    mode="ANY",
                    # Without names, ANY lets the model call any of the tools.
                    allowed_function_names=(
                        None if tool_choice == AI_TOOL_CHOICE_ANY else [tool_choice]
                    ),
                )
            )
        if request_timeout_seconds is not None:
            dict_config_kwargs["http_options"] = genai.types.HttpOptions(
                timeout=int(request_timeout_seconds * 1000)
            )
        dict_config_kwargs.update(self._thinking_config_kwargs())
        dict_config_kwargs.update(dict_merge_options)
        self._apply_include_thoughts(dict_config_kwargs)
        dict_config_kwargs.update(
            self._temperature_request_kwargs(
                bool_caller_set="temperature" in dict_merge_options,
                caller_value=dict_merge_options.get("temperature"),
            )
        )
        # Normal return with the conversation config kwargs.
        return dict_config_kwargs

    def _observed_gemini_turn_result(
        self, response: Any
    ) -> AiApiObservedCompletionsResultModel[AITurnResult]:
        """
        Wraps one Gemini response as an observed conversation-turn result.
        """
        turn_result: AITurnResult = self._build_turn_result_from_gemini(response)
        # Normal return with the observed turn result and usage metadata.
        return AiApiObservedCompletionsResultModel(
            return_value=turn_result,
            raw_output_text=turn_result.text or "",
            finish_reason=self._extract_gemini_finish_reason(response),
            provider_prompt_tokens=turn_result.usage.input_tokens,
            provider_completion_tokens=turn_result.usage.output_tokens,
            provider_reasoning_tokens=turn_result.usage.reasoning_tokens,
            provider_cached_input_tokens=turn_result.usage.cached_input_tokens,
            provider_total_tokens=turn_result.usage.total_tokens,
            dict_metadata={
                "tool_call_count": len(turn_result.tool_calls),
                **uses_metadata(turn_result.builtin_tool_uses),
            },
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
        Sends one conversation turn via generate_content with function tools.
        """
        dict_merge_options, str_retry_override = self._split_provider_options(
            provider_options
        )
        dict_config_kwargs: dict[str, Any] = (
            self._build_gemini_conversation_config_kwargs(
                system_prompt=system_prompt,
                tools=tools,
                tool_choice=tool_choice,
                max_response_tokens=max_response_tokens,
                request_timeout_seconds=request_timeout_seconds,
                dict_merge_options=dict_merge_options,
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

        def _generate_turn() -> AiApiObservedCompletionsResultModel[AITurnResult]:
            response = self.client.models.generate_content(
                model=self.completions_model,
                contents=messages,
                config=genai.types.GenerateContentConfig(**dict_config_kwargs),
            )
            # Normal return with the observed conversation turn.
            return self._observed_gemini_turn_result(response)

        def _execute_with_policy() -> AiApiObservedCompletionsResultModel[AITurnResult]:
            try:
                return self._retry_with_exponential_backoff(
                    _generate_turn,
                    max_retries=self._effective_max_retries(str_retry_override),
                )
            except Exception as exception:
                self._raise_gemini_request_error(exception)
                raise

        observed_result: AiApiObservedCompletionsResultModel[AITurnResult] = (
            self._execute_provider_call_with_observability(
                capability=self.CLIENT_TYPE_COMPLETIONS,
                operation="send_conversation",
                dict_input_metadata=dict_input_metadata,
                callable_execute=_execute_with_policy,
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
        Streams one conversation turn via generate_content_stream.
        """
        dict_merge_options, str_retry_override = self._split_provider_options(
            provider_options
        )
        dict_config_kwargs: dict[str, Any] = (
            self._build_gemini_conversation_config_kwargs(
                system_prompt=system_prompt,
                tools=tools,
                tool_choice=tool_choice,
                max_response_tokens=max_response_tokens,
                request_timeout_seconds=request_timeout_seconds,
                dict_merge_options=dict_merge_options,
            )
        )

        def _open() -> OpenTurnStream:
            install_stream_hooks(self.client)
            interrupter: GeminiStreamInterrupter = GeminiStreamInterrupter()
            # Registered before the request, which the SDK sends only when
            # the first chunk is asked for.
            register_stream_closer(interrupter)

            def _first_chunk() -> tuple[Iterator[Any], list[Any]]:
                sdk_stream: Iterator[Any] = iter(
                    self.client.models.generate_content_stream(
                        model=self.completions_model,
                        contents=messages,
                        config=genai.types.GenerateContentConfig(**dict_config_kwargs),
                    )
                )
                # Normal return with the stream and its first chunk, if any.
                return sdk_stream, list(
                    itertools.islice(read_with_interrupter(sdk_stream, interrupter), 1)
                )

            sdk_stream, list_first = self._retry_with_exponential_backoff(
                _first_chunk,
                max_retries=self._effective_max_retries(str_retry_override),
            )

            def _close() -> None:
                close: Any = getattr(sdk_stream, "close", None)
                if callable(close):
                    close()
                interrupter.close_response()

            # Normal return with the stream, its first chunk put back.
            return OpenTurnStream(
                events=itertools.chain(
                    list_first, read_with_interrupter(sdk_stream, interrupter)
                ),
                close=_close,
                interrupter=interrupter,
            )

        # Normal return with the event stream.
        return stream_conversation_turn(
            self,
            rebuilder=GeminiTurnRebuilder("Google Gemini", self.PROVIDER_ENGINE_TOKEN),
            callable_open=_open,
            callable_observe=self._observed_gemini_turn_result,
            callable_raise_error=self._raise_gemini_request_error,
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
        Async twin of _send_conversation_provider via client.aio.

        Async variants perform a single attempt (the engine backoff helper is
        synchronous); transport failures surface as typed request errors for
        caller-owned backoff.
        """
        dict_merge_options, _ = self._split_provider_options(provider_options)
        dict_config_kwargs: dict[str, Any] = (
            self._build_gemini_conversation_config_kwargs(
                system_prompt=system_prompt,
                tools=tools,
                tool_choice=tool_choice,
                max_response_tokens=max_response_tokens,
                request_timeout_seconds=request_timeout_seconds,
                dict_merge_options=dict_merge_options,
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

        async def _generate_turn() -> AiApiObservedCompletionsResultModel[AITurnResult]:
            try:
                response = await self.client.aio.models.generate_content(
                    model=self.completions_model,
                    contents=messages,
                    config=genai.types.GenerateContentConfig(**dict_config_kwargs),
                )
            except Exception as exception:
                self._raise_gemini_request_error(exception)
                raise
            # Normal return with the observed conversation turn.
            return self._observed_gemini_turn_result(response)

        observed_result: AiApiObservedCompletionsResultModel[AITurnResult] = (
            await self._execute_provider_acall_with_observability(
                capability=self.CLIENT_TYPE_COMPLETIONS,
                operation="asend_conversation",
                dict_input_metadata=dict_input_metadata,
                callable_execute=_generate_turn,
                callable_build_result_summary=lambda result, provider_elapsed_ms: self._build_completions_observability_result_summary(
                    observed_result=result,
                    provider_elapsed_ms=provider_elapsed_ms,
                ),
            )
        )
        # Normal return with the caller-facing conversation turn.
        return observed_result.return_value

    def _build_tool_result_message_provider(
        self,
        *,
        tool_call_id: str,
        result: dict[str, Any],
        is_error: bool,
    ) -> dict[str, Any]:
        """
        Builds one Gemini function-response user message.

        tool_call_id is the function name (Gemini function calls carry no
        stable id; AIToolCall.id is set to the name). Errors are encoded in
        the response payload under an "error" key.
        """
        dict_payload: dict[str, Any] = {"error": result} if is_error else result
        # Normal return with the Gemini-shaped function response entry.
        return {
            "role": "user",
            "parts": [
                {
                    "function_response": {
                        "name": tool_call_id,
                        "response": dict_payload,
                    }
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
        Appends one Gemini model turn wrapping the raw content parts.
        """
        messages.append({"role": "model", "parts": turn.raw_content})
        # Normal return after appending the model turn.
        return None

    def _build_gemini_structured_request(
        self,
        *,
        response_schema: dict[str, Any],
        system_prompt: str | None,
        prompt: str | None,
        messages: list[dict[str, Any]] | None,
        max_response_tokens: int,
        request_timeout_seconds: float | None,
        dict_merge_options: dict[str, Any],
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """
        Builds (contents, config kwargs) for one structured-output call.
        """
        str_system_prompt: str = self._resolve_system_prompt(
            system_prompt,
            None,
            AICompletionsPromptParamsBase.DEFAULT_STRICT_SCHEMA_SYSTEM_PROMPT,
        )
        list_contents: list[dict[str, Any]] = list(messages or [])
        if prompt is not None and prompt.strip():
            str_redacted_prompt: str = self.pii_middleware.process_input(prompt)
            list_contents.append(
                {"role": "user", "parts": [{"text": str_redacted_prompt}]}
            )
        dict_config_kwargs: dict[str, Any] = {
            "system_instruction": str_system_prompt,
            "max_output_tokens": max_response_tokens,
            "temperature": STRUCTURED_DEFAULT_TEMPERATURE,
            "top_p": STRUCTURED_DEFAULT_TOP_P,
            "response_mime_type": "application/json",
            "response_json_schema": response_schema,
        }
        if request_timeout_seconds is not None:
            dict_config_kwargs["http_options"] = genai.types.HttpOptions(
                timeout=int(request_timeout_seconds * 1000)
            )
        dict_config_kwargs.update(self._thinking_config_kwargs())
        dict_config_kwargs.update(dict_merge_options)
        # Only the caller's own field wins over the call's temperature, not
        # the structured-output default set above.
        dict_config_kwargs.update(
            self._temperature_request_kwargs(
                bool_caller_set="temperature" in dict_merge_options,
                caller_value=dict_merge_options.get("temperature"),
            )
        )
        # Normal return with contents and config kwargs.
        return list_contents, dict_config_kwargs

    def _build_structured_output_result_from_gemini(
        self, response: Any
    ) -> AIStructuredOutputResult:
        """
        Maps one Gemini structured response onto the provider-neutral result.
        """
        str_finish_reason: str | None = self._extract_gemini_finish_reason(response)
        finish_reason: AIFinishReason = self._normalize_gemini_finish_reason(
            str_finish_reason,
            bool_has_tool_calls=False,
        )
        usage: AITokenUsage = self._usage_from_gemini(response)
        raw_output_text: str = str(getattr(response, "text", "") or "")
        # Normal return with the parsed result, or a billed failure raised.
        return self._parse_structured_output_json(
            raw_output_text=raw_output_text,
            finish_reason=finish_reason,
            usage=usage,
            provider_label="Gemini API",
        )

    def _observed_gemini_structured_result(
        self, response: Any
    ) -> AiApiObservedCompletionsResultModel[AIStructuredOutputResult]:
        """
        Wraps one Gemini structured response as an observed result.
        """
        structured_result: AIStructuredOutputResult = (
            self._build_structured_output_result_from_gemini(response)
        )
        # Normal return with the observed structured output result.
        return AiApiObservedCompletionsResultModel(
            return_value=structured_result,
            raw_output_text=structured_result.raw_text,
            finish_reason=self._extract_gemini_finish_reason(response),
            provider_prompt_tokens=structured_result.usage.input_tokens,
            provider_completion_tokens=structured_result.usage.output_tokens,
            provider_reasoning_tokens=structured_result.usage.reasoning_tokens,
            provider_cached_input_tokens=structured_result.usage.cached_input_tokens,
            provider_total_tokens=structured_result.usage.total_tokens,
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
        Generates structured output via response_json_schema.
        """
        dict_merge_options, str_retry_override = self._split_provider_options(
            provider_options
        )
        list_contents, dict_config_kwargs = self._build_gemini_structured_request(
            response_schema=response_schema,
            system_prompt=system_prompt,
            prompt=prompt,
            messages=messages,
            max_response_tokens=max_response_tokens,
            request_timeout_seconds=request_timeout_seconds,
            dict_merge_options=dict_merge_options,
        )
        dict_input_metadata: dict[str, ObservabilityMetadataValue] = (
            self._build_structured_observability_metadata(
                prompt=prompt,
                messages=messages,
                max_response_tokens=max_response_tokens,
            )
        )

        def _generate_structured() -> (
            AiApiObservedCompletionsResultModel[AIStructuredOutputResult]
        ):
            response = self.client.models.generate_content(
                model=self.completions_model,
                contents=list_contents,
                config=genai.types.GenerateContentConfig(**dict_config_kwargs),
            )
            # Normal return with the observed structured output result.
            return self._observed_gemini_structured_result(response)

        def _execute_with_policy() -> (
            AiApiObservedCompletionsResultModel[AIStructuredOutputResult]
        ):
            try:
                return self._retry_with_exponential_backoff(
                    _generate_structured,
                    max_retries=self._effective_max_retries(str_retry_override),
                )
            except (ValueError, ValidationError):
                raise
            except Exception as exception:
                self._raise_gemini_request_error(exception)
                raise

        observed_result: AiApiObservedCompletionsResultModel[
            AIStructuredOutputResult
        ] = self._execute_provider_call_with_observability(
            capability=self.CLIENT_TYPE_COMPLETIONS,
            operation="send_structured_output",
            dict_input_metadata=dict_input_metadata,
            callable_execute=_execute_with_policy,
            callable_build_result_summary=lambda result, provider_elapsed_ms: self._build_completions_observability_result_summary(
                observed_result=result,
                provider_elapsed_ms=provider_elapsed_ms,
            ),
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
        Async twin of _send_structured_output_provider via client.aio.

        Single attempt; see _asend_conversation_provider.
        """
        dict_merge_options, _ = self._split_provider_options(provider_options)
        list_contents, dict_config_kwargs = self._build_gemini_structured_request(
            response_schema=response_schema,
            system_prompt=system_prompt,
            prompt=prompt,
            messages=messages,
            max_response_tokens=max_response_tokens,
            request_timeout_seconds=request_timeout_seconds,
            dict_merge_options=dict_merge_options,
        )
        dict_input_metadata: dict[str, ObservabilityMetadataValue] = (
            self._build_structured_observability_metadata(
                prompt=prompt,
                messages=messages,
                max_response_tokens=max_response_tokens,
            )
        )

        async def _generate_structured() -> (
            AiApiObservedCompletionsResultModel[AIStructuredOutputResult]
        ):
            try:
                response = await self.client.aio.models.generate_content(
                    model=self.completions_model,
                    contents=list_contents,
                    config=genai.types.GenerateContentConfig(**dict_config_kwargs),
                )
            except Exception as exception:
                self._raise_gemini_request_error(exception)
                raise
            # Normal return with the observed structured output result.
            return self._observed_gemini_structured_result(response)

        observed_result: AiApiObservedCompletionsResultModel[
            AIStructuredOutputResult
        ] = await self._execute_provider_acall_with_observability(
            capability=self.CLIENT_TYPE_COMPLETIONS,
            operation="asend_structured_output",
            dict_input_metadata=dict_input_metadata,
            callable_execute=_generate_structured,
            callable_build_result_summary=lambda result, provider_elapsed_ms: self._build_completions_observability_result_summary(
                observed_result=result,
                provider_elapsed_ms=provider_elapsed_ms,
            ),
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
        Async twin of send_prompt via client.aio.

        Single attempt; see _asend_conversation_provider.
        """
        str_redacted_prompt: str = self.pii_middleware.process_input(prompt)
        params = self._coerce_params(other_params)
        if system_prompt is not None and system_prompt.strip():
            params.system_prompt = system_prompt
        str_system_prompt: str | None = params.system_prompt
        int_max_output_tokens: int = max_response_tokens or params.max_output_tokens
        list_contents: list[dict[str, Any]] = self._build_contents(
            prompt=str_redacted_prompt, params=params
        )
        config: genai.types.GenerateContentConfig = self._build_config(
            params=params,
            system_prompt=str_system_prompt,
            max_output_tokens=int_max_output_tokens,
            request_timeout_seconds=request_timeout_seconds,
        )
        dict_input_metadata: dict[str, ObservabilityMetadataValue] = (
            self._build_completions_observability_input_metadata(
                prompt=str_redacted_prompt,
                system_prompt=str_system_prompt,
                other_params=params,
                response_mode=self.RESPONSE_MODE_TEXT,
                max_response_tokens=max_response_tokens,
            )
        )

        async def _generate_text() -> AiApiObservedCompletionsResultModel[str]:
            try:
                response = await self.client.aio.models.generate_content(
                    model=self.completions_model,
                    contents=list_contents,
                    config=config,
                )
            except Exception as exception:
                self._raise_gemini_request_error(exception)
                raise
            raw_output_text: str = str(getattr(response, "text", "") or "")
            # Normal return with the Gemini text output and usage metadata.
            return AiApiObservedCompletionsResultModel(
                return_value=raw_output_text,
                raw_output_text=raw_output_text,
                finish_reason=self._extract_gemini_finish_reason(response),
                provider_prompt_tokens=self._extract_gemini_prompt_tokens(response),
                provider_completion_tokens=self._extract_gemini_completion_tokens(
                    response
                ),
                provider_cached_input_tokens=self._extract_gemini_cached_tokens(
                    response
                ),
                provider_reasoning_tokens=self._extract_gemini_thought_tokens(response),
                provider_total_tokens=self._extract_gemini_total_tokens(response),
            )

        observed_result: AiApiObservedCompletionsResultModel[str] = (
            await self._execute_provider_acall_with_observability(
                capability=self.CLIENT_TYPE_COMPLETIONS,
                operation="asend_prompt",
                dict_input_metadata=dict_input_metadata,
                callable_execute=_generate_text,
                callable_build_result_summary=lambda result, provider_elapsed_ms: self._build_completions_observability_result_summary(
                    observed_result=result,
                    provider_elapsed_ms=provider_elapsed_ms,
                ),
            )
        )
        # Normal return with sanitized Gemini text after observability wrapping.
        return self.pii_middleware.process_output(observed_result.return_value)
