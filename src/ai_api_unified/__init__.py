"""
ai_api_unified public API exports.

This root module intentionally exports only stable base interfaces and factory
entry points. Concrete optional provider classes are not re-exported from this
namespace. Use the factories for runtime provider selection, or import concrete
providers directly from their implementation modules when needed.
"""

from __future__ import annotations

import logging as _logging
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version

# Loaded before the name is set: a submodule's first import binds the module
# object to its name here, so a later one would replace the version string.
from .__version__ import __version__ as _source_version

try:
    __version__: str = _pkg_version(__name__)
except PackageNotFoundError:
    __version__ = _source_version

from .conversation_media import media_part
from .builtin_tools import (
    AIBuiltinTool,
    AIBuiltinToolCall,
    AIBuiltinToolFile,
    AIBuiltinToolKind,
    AIBuiltinToolOptionSpec,
    AIBuiltinToolPolicy,
    AIBuiltinToolRunsOn,
    AIBuiltinToolSpec,
    AISource,
)
from .ai_base import (
    AI_TOOL_CHOICE_ANY,
    AIBase,
    AIBaseClassifier,
    AIBaseCompletions,
    AIBaseEmbeddings,
    AIBaseImageProperties,
    AIBaseImages,
    AIBaseVideoProperties,
    AIBaseVideos,
    AIBatchItemStatus,
    AIBatchJob,
    AIBatchRequestItem,
    AIBatchResultItem,
    AIBatchStatus,
    AIClassificationChoice,
    AIClassificationLevel,
    AIClassificationResult,
    AIClassifierCapabilitiesBase,
    AICompletionsCapabilitiesBase,
    AICompletionsPromptParamsBase,
    AIEmbeddingsCapabilitiesBase,
    AIEmbeddingsMultimodalParams,
    AIFinishReason,
    AIIncludedMediaParamsBase,
    AIMediaReference,
    AIPromptCacheHint,
    AIPromptCacheRetention,
    AIPromptResult,
    AIAsyncPromptStream,
    AIPromptStream,
    AIProviderOrgInfoBase,
    AIProviderOrgInfoCapability,
    AIStructuredOutputResult,
    AITokenUsage,
    AITool,
    AIToolCall,
    AIConversationStreamEvent,
    AITemperatureResolution,
    AITurnResult,
    AIRoutePreview,
    AIVideoArtifact,
    AIVideoGenerationJob,
    AIVideoGenerationResult,
    AIVideoGenerationStatus,
    AIStructuredPrompt,
    RETRY_POLICY_DEFAULT,
    RETRY_POLICY_NONE,
    SupportedDataType,
)
from .ai_completions_exceptions import (
    StructuredOutputValidationError,
    StructuredResponseTokenLimitError,
)
from .ai_provider_exceptions import (
    AiProviderCapabilityUnsupportedError,
    AiFallbackReason,
    AiProviderRequestError,
)
from .ai_factory import AIFactory
from .completions.ai_route_classifier import AiRouteClassifier
from .completions.ai_router_completions import AiRouterCompletions
from .routing.route_decision import AIRouteDecision
from .routing.router_config import (
    AIRouterClassifierConfig,
    AIRouterClassifierFallback,
    AIRouterConfig,
    AIRouterTier,
    load_router_config,
)
from .completions.ai_fallback_completions import (
    DEFAULT_FALLBACK_REASONS,
    AIFallbackCandidate,
    AiFallbackCompletions,
)
from .routing.config_checks import AIConfigRequirements
from .completions.ai_fallback_cooldown import (
    AiCandidateCooldowns,
    AIFallbackCooldownPolicy,
)
from .thinking import (
    AIThinkingCapabilities,
    AIThinkingLevel,
    AIThinkingResolution,
)
from .middleware.cache_store import CacheStore, InMemoryCacheStore, set_cache_store
from .middleware.middleware_config import ResponseCacheSettingsModel
from .ai_provider_exceptions import (
    AiBuiltinToolDeniedError,
    AiGuardrailBlockedError,
    AiModelDeniedError,
    AiModelUnreachableError,
    AiModelRequiredError,
    AiProviderConfigurationValueError,
    AiProviderRefusalError,
    AiProviderTurnPausedError,
)
from .middleware.guardrails import reset_guardrails, set_guardrail_classifier
from .middleware.middleware_config import GuardrailsSettingsModel
from .middleware.response_cache import (
    cache_mode,
    reset_response_cache,
    response_cache_clear,
    response_cache_entries,
    response_cache_stats,
)
from .middleware.request_cost import (
    AIRequestCostLineItem,
    AIRequestCostReport,
    collect_request_cost_reports,
    request_cost_scope,
    reset_request_id,
    set_request_id,
)
from .model_catalog import (
    AICatalogEngine,
    AICatalogModel,
    AICatalogModelUse,
    AICatalogSpeechFeatures,
    AIDescriptionSource,
    AIModelCapability,
    AIModelCatalog,
    get_model_catalog,
)
from .pricing import (
    AIModelInfo,
    AIModelPricing,
    AITokenRates,
    AIUpcomingRates,
    ModelLifecycleStatus,
    PricingUnit,
    get_model_info,
    get_model_pricing,
)
from .voice.ai_voice_base import (
    AIVoiceBase,
    AIVoiceCapabilities,
    AIVoiceDialogueTurn,
    AIVoiceSelectionBase,
)
from .voice.ai_voice_factory import AIVoiceFactory
from .voice.audio_models import AudioFormat
from .voice.ai_speech_to_text import (
    AISpeechToTextAttempt,
    AISpeechToTextCandidate,
    AISpeechToTextResult,
    AiSpeechToTextFallbackError,
    AiSpeechToTextInputError,
    aspeech_to_text_with_fallback,
    list_speech_to_text_engines,
    speech_to_text_with_fallback,
)

# The application owns handlers and levels; the library configures neither.
_logging.getLogger(__name__).addHandler(_logging.NullHandler())

__all__: list[str] = [
    "__version__",
    "AIFactory",
    "AIFallbackCandidate",
    "AiFallbackCompletions",
    "AiCandidateCooldowns",
    "AIFallbackCooldownPolicy",
    "AIConfigRequirements",
    "AiRouteClassifier",
    "AIRouteDecision",
    "AiRouterCompletions",
    "AIRouterClassifierConfig",
    "AIRouterClassifierFallback",
    "AIRouterConfig",
    "AIRouterTier",
    "load_router_config",
    "DEFAULT_FALLBACK_REASONS",
    "AIBase",
    "AIBaseClassifier",
    "AIBaseEmbeddings",
    "AIBaseCompletions",
    "AIBaseImages",
    "AIBaseImageProperties",
    "AIBaseVideos",
    "AIBaseVideoProperties",
    "AIClassificationChoice",
    "AIClassificationLevel",
    "AIClassificationResult",
    "AIClassifierCapabilitiesBase",
    "AIMediaReference",
    "AIVideoArtifact",
    "AIVideoGenerationJob",
    "AIVideoGenerationResult",
    "AIVideoGenerationStatus",
    "AIStructuredPrompt",
    "AIBatchRequestItem",
    "AIBatchResultItem",
    "AIBatchJob",
    "AIBatchStatus",
    "AIBatchItemStatus",
    "AICompletionsCapabilitiesBase",
    "AICompletionsPromptParamsBase",
    "AIEmbeddingsCapabilitiesBase",
    "AIEmbeddingsMultimodalParams",
    "AIBuiltinTool",
    "AIBuiltinToolCall",
    "AIBuiltinToolFile",
    "AIBuiltinToolKind",
    "AIBuiltinToolOptionSpec",
    "AIBuiltinToolPolicy",
    "AIBuiltinToolRunsOn",
    "AIBuiltinToolSpec",
    "AIFinishReason",
    "AIIncludedMediaParamsBase",
    "AIPromptCacheHint",
    "AIPromptCacheRetention",
    "AIProviderOrgInfoBase",
    "AIProviderOrgInfoCapability",
    "AIPromptResult",
    "AIPromptStream",
    "AIAsyncPromptStream",
    "AiBuiltinToolDeniedError",
    "AiGuardrailBlockedError",
    "AiModelDeniedError",
    "AiModelUnreachableError",
    "AiModelRequiredError",
    "AiProviderConfigurationValueError",
    "AiProviderRefusalError",
    "AiProviderTurnPausedError",
    "CacheStore",
    "GuardrailsSettingsModel",
    "reset_guardrails",
    "set_guardrail_classifier",
    "InMemoryCacheStore",
    "ResponseCacheSettingsModel",
    "cache_mode",
    "reset_response_cache",
    "response_cache_clear",
    "response_cache_entries",
    "response_cache_stats",
    "set_cache_store",
    "AIRequestCostLineItem",
    "AIRequestCostReport",
    "AIStructuredOutputResult",
    "AIThinkingCapabilities",
    "AIThinkingLevel",
    "AIThinkingResolution",
    "AITokenUsage",
    "AI_TOOL_CHOICE_ANY",
    "media_part",
    "AISource",
    "AITool",
    "AIToolCall",
    "AIConversationStreamEvent",
    "AITemperatureResolution",
    "AITurnResult",
    "AIRoutePreview",
    "AiProviderCapabilityUnsupportedError",
    "AiFallbackReason",
    "AiProviderRequestError",
    "RETRY_POLICY_DEFAULT",
    "RETRY_POLICY_NONE",
    "StructuredOutputValidationError",
    "StructuredResponseTokenLimitError",
    "SupportedDataType",
    "request_cost_scope",
    "set_request_id",
    "reset_request_id",
    "collect_request_cost_reports",
    "AIModelPricing",
    "AIModelInfo",
    "AICatalogEngine",
    "AICatalogModel",
    "AICatalogModelUse",
    "AICatalogSpeechFeatures",
    "AIDescriptionSource",
    "AIModelCapability",
    "AIModelCatalog",
    "get_model_catalog",
    "AITokenRates",
    "AIUpcomingRates",
    "ModelLifecycleStatus",
    "PricingUnit",
    "get_model_pricing",
    "get_model_info",
    "AIVoiceSelectionBase",
    "AIVoiceCapabilities",
    "AIVoiceDialogueTurn",
    "AIVoiceFactory",
    "AIVoiceBase",
    "AudioFormat",
    "AISpeechToTextAttempt",
    "AISpeechToTextCandidate",
    "AISpeechToTextResult",
    "AiSpeechToTextFallbackError",
    "AiSpeechToTextInputError",
    "aspeech_to_text_with_fallback",
    "list_speech_to_text_engines",
    "speech_to_text_with_fallback",
]
