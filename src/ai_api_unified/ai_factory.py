"""
Factory utilities for selecting provider implementations by runtime configuration.

This module resolves providers through the centralized AiProvider registry and
lazy loader to avoid import-time failures when optional extras are not installed.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import inspect
import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from pydantic import PrivateAttr

from .builtin_tools import AIBuiltinToolPolicy
from .ai_credentials import (
    DICT_KEY_SETTING_BY_PROVIDER,
    AIAwsCredentials,
    AICredentials,
    credential_provider_for_engine,
    resolve_credentials,
    validate_credential_id,
)
from .thinking import DEFAULT_THINKING_LEVEL, AIThinkingLevel, parse_thinking_level
from .ai_base import (
    AIBaseClassifier,
    AIBaseCompletions,
    AIBaseEmbeddings,
    AIBaseImages,
    AIBaseVideos,
)
from .speech_to_speech.ai_speech_to_speech_base import AIBaseSpeechToSpeech
from .ai_provider_exceptions import (
    AiModelDeniedError,
    AiModelUnreachableError,
    AiProviderError,
    AiFallbackReason,
    AiProviderCapabilityUnsupportedError,
    AiProviderConfigurationError,
    AiModelRequiredError,
    AiProviderConfigurationValueError,
    AiProviderDependencyUnavailableError,
    AiProviderRuntimeError,
)
from .completions.ai_route_classifier import AiRouteClassifier
from .completions.ai_router_completions import AiRouterCompletions
from .routing.router_config import (
    AIRouterClassifierConfig,
    AIRouterClassifierFallback,
    AIRouterConfig,
    load_router_config,
    prune_router_config,
)
from .ai_models_config import (
    DICT_SETTING_FIELD_NAMES,
    MODEL_POLICY_EVENT_DENIED,
    AIModelPolicy,
    AIEmbeddingsSetup,
    AIModelsConfig,
    model_label,
    parse_models_document,
)
from .util import ai_model_probes  # noqa: F401  (registers the provider probes)
from .util.ai_model_checker import (
    AI_MODEL_CHECK_KEY,
    AI_MODEL_CHECK_TIMEOUT_SECONDS_KEY,
    MODEL_CHECK_MODE_OFF,
    MODEL_CHECK_MODE_STRICT,
    AiModelChecker,
    AiModelCheckResult,
    AiModelCheckStatus,
    prune_candidates,
    resolve_model_check_mode,
)
from .routing.config_checks import (
    AIConfigRequirements,
    compute_config_id,
    enforce_requirements,
    parse_config_requirements,
    provider_of,
)
from .completions.ai_fallback_cooldown import (
    AIFallbackCooldownPolicy,
    parse_cooldown_policy,
)
from .completions.ai_fallback_completions import (
    DEFAULT_FALLBACK_REASONS,
    AIFallbackCandidate,
    AiFallbackCompletions,
    parse_fallback_candidates,
    parse_fallback_reasons,
)
from .ai_provider_loader import load_ai_provider_class
from .ai_provider_registry import (
    AI_PROVIDER_CAPABILITY_CLASSIFICATION,
    AiProviderSpec,
    AI_PROVIDER_CAPABILITY_COMPLETIONS,
    AI_PROVIDER_CAPABILITY_EMBEDDINGS,
    AI_PROVIDER_CAPABILITY_IMAGES,
    AI_PROVIDER_CAPABILITY_SPEECH_TO_SPEECH,
    AI_PROVIDER_CAPABILITY_VIDEOS,
    AI_PROVIDER_CAPABILITY_VOICE,
    TypeAiProviderCapability,
    get_ai_provider_spec,
)
from .util.env_settings import EnvSettings
from .voice.ai_voice_base import AIVoiceBase
from .voice.ai_voice_factory import (
    AI_VOICE_ENGINE_ENV_KEY,
    AI_VOICE_MODEL_NAME_KEY,
    FROZENSET_MODEL_NAME_VOICE_ENGINES,
    AIVoiceFactory,
    configured_voice_model,
)

_LOGGER: logging.Logger = logging.getLogger(__name__)

# The completions probe that can check a model of another capability: the
# provider's model catalog lists embeddings, image, and video models too.
DICT_PROBE_ENGINE_BY_CAPABILITY_ENGINE: dict[str, str] = {
    "openai": "openai",
    "google-gemini": "google-gemini",
    "titan": "bedrock",
    "bedrock": "bedrock",
    "nova": "bedrock",
    "nova-canvas": "bedrock",
    "nova-reel": "bedrock",
    "nova-sonic": "bedrock",
    "openai-realtime": "openai",
}
# The models.json setting an error names for each capability's model.
DICT_MODEL_SETTING_BY_CAPABILITY: dict[str, str] = {
    "embeddings": "embeddings.model",
    "images": "images.model",
    "videos": "videos.model",
    "speech_to_speech": "speech_to_speech.model",
    "voice": "voice.model",
}

DEFAULT_COMPLETIONS_ENGINE: str = ""
DEFAULT_EMBEDDING_ENGINE: str = ""
DEFAULT_IMAGE_ENGINE: str = ""
DEFAULT_VIDEO_ENGINE: str = ""
DEFAULT_EMBEDDING_DIMENSIONS: str = "0"
COMPLETIONS_MODEL_NAME_KEY: str = "COMPLETIONS_MODEL_NAME"
COMPLETIONS_ENGINE_KEY: str = "COMPLETIONS_ENGINE"
# Ordered engine:model pairs tried after the primary fails; see
# AiFallbackCompletions. Blank means no fallback.
COMPLETIONS_FALLBACKS_KEY: str = "COMPLETIONS_FALLBACKS"
# Comma-separated AiFallbackReason values that move a request to the next
# candidate. Blank means DEFAULT_FALLBACK_REASONS.
COMPLETIONS_FALLBACK_ON_KEY: str = "COMPLETIONS_FALLBACK_ON"
COMPLETIONS_ROUTER_CONFIG_KEY: str = "COMPLETIONS_ROUTER_CONFIG"
COMPLETIONS_ROUTER_CLASSIFIER_KEY: str = "COMPLETIONS_ROUTER_CLASSIFIER"
EMBEDDING_MODEL_NAME_KEY: str = "EMBEDDING_MODEL_NAME"
EMBEDDING_ENGINE_KEY: str = "EMBEDDING_ENGINE"
EMBEDDING_DIMENSIONS_KEY: str = "EMBEDDING_DIMENSIONS"
EMBEDDING_TASK_TYPE_KEY: str = "EMBEDDING_TASK_TYPE"
CLASSIFIER_ENGINE_KEY: str = "CLASSIFIER_ENGINE"
CLASSIFIER_MODEL_NAME_KEY: str = "CLASSIFIER_MODEL_NAME"
# Classification engine used when CLASSIFIER_ENGINE is unset and an OpenAI
# key is present: the native Decisions API.
DEFAULT_CLASSIFIER_ENGINE_WITH_OPENAI_KEY: str = "openai-decisions"
# Engines that serve only their own models, so a model configured for another
# engine of the same provider never applies to them.
FROZENSET_OWN_MODEL_ENGINES: frozenset[str] = frozenset(
    {"openai-decisions", "google-gemini-decisions"}
)
OPENAI_API_KEY_SETTING: str = "OPENAI_API_KEY"
IMAGE_MODEL_NAME_KEY: str = "IMAGE_MODEL_NAME"
IMAGE_ENGINE_KEY: str = "IMAGE_ENGINE"
VIDEO_MODEL_NAME_KEY: str = "VIDEO_MODEL_NAME"
# Engines whose provider SDK accepts a base-URL override. Others ignore the
# argument silently, so the factory rejects it for them instead.
FROZENSET_BASE_URL_OVERRIDE_COMPLETIONS_ENGINES: frozenset[str] = frozenset(
    {
        "claude",
        "openai",
        "openai-responses",
        "openai-compatible",
        "azure-openai",
        "google-gemini",
    }
)
VIDEO_ENGINE_KEY: str = "VIDEO_ENGINE"
SPEECH_TO_SPEECH_ENGINE_KEY: str = "SPEECH_TO_SPEECH_ENGINE"
SPEECH_TO_SPEECH_MODEL_NAME_KEY: str = "SPEECH_TO_SPEECH_MODEL_NAME"


# Settings a models document passed to a factory call answers in place of
# the process settings: the sections the factory itself resolves
# (completions, classifier, router, voice, model_check; allow and deny are
# read from the document directly). A key the document leaves unset takes the
# library default, never the process's value, so one caller's document is
# never completed from another configuration.
FROZENSET_DOCUMENT_SETTINGS: frozenset[str] = frozenset(
    {
        COMPLETIONS_ENGINE_KEY,
        COMPLETIONS_MODEL_NAME_KEY,
        COMPLETIONS_FALLBACKS_KEY,
        COMPLETIONS_FALLBACK_ON_KEY,
        "COMPLETIONS_THINKING",
        COMPLETIONS_ROUTER_CONFIG_KEY,
        COMPLETIONS_ROUTER_CLASSIFIER_KEY,
        CLASSIFIER_ENGINE_KEY,
        CLASSIFIER_MODEL_NAME_KEY,
        "CLASSIFIER_THINKING",
        SPEECH_TO_SPEECH_ENGINE_KEY,
        SPEECH_TO_SPEECH_MODEL_NAME_KEY,
        AI_VOICE_ENGINE_ENV_KEY,
        AI_VOICE_MODEL_NAME_KEY,
        AI_MODEL_CHECK_KEY,
        AI_MODEL_CHECK_TIMEOUT_SECONDS_KEY,
    }
)
DICT_PROVIDER_BY_KEY_SETTING: dict[str, str] = {
    str_setting: str_provider
    for str_provider, str_setting in DICT_KEY_SETTING_BY_PROVIDER.items()
}


class _CallSettings(EnvSettings):
    """
    The settings for one factory call that was handed a models document,
    per-call credentials, or both. Everything else reads as EnvSettings.
    """

    _call_document: AIModelsConfig | None = PrivateAttr(default=None)
    _call_credentials: AICredentials | None = PrivateAttr(default=None)

    @classmethod
    def for_call(
        cls, document: AIModelsConfig | None, credentials: AICredentials | None
    ) -> "_CallSettings":
        settings: _CallSettings = cls()
        settings._call_document = document
        settings._call_credentials = credentials
        # Normal return with the call's settings.
        return settings

    @property
    def call_document(self) -> AIModelsConfig | None:
        """The models document passed to the call, or None."""
        # Normal return with the document.
        return self._call_document

    @property
    def call_credentials(self) -> AICredentials | None:
        """The per-call credentials, or None."""
        # Normal return with the credentials.
        return self._call_credentials

    def get_setting(self, setting: str, default: Any = None) -> Any:
        if self._call_document is not None and setting in FROZENSET_DOCUMENT_SETTINGS:
            str_value: str | None = self._call_document.setting(setting)
            # Early return with the document's value, or the default.
            return default if str_value is None else str_value
        if (
            self._call_credentials is not None
            and setting in DICT_PROVIDER_BY_KEY_SETTING
        ):
            # Early return: with per-call credentials a provider's key is
            # the caller's or nothing; the environment's is not consulted.
            return (
                self._call_credentials.key_for_provider(
                    DICT_PROVIDER_BY_KEY_SETTING[setting]
                )
                or default
            )
        # Normal return with the process setting.
        return super().get_setting(setting, default)

    def get_models_config(self) -> Any:
        if self._call_document is not None:
            # Early return with the call's document.
            return self._call_document
        # Normal return with the process's models config.
        return super().get_models_config()


def _call_scope(
    env_settings: EnvSettings,
) -> tuple[AIModelsConfig | None, AICredentials | None]:
    """The models document and credentials a call's settings carry, if any."""
    if isinstance(env_settings, _CallSettings):
        # Early return with the call's own scope.
        return env_settings.call_document, env_settings.call_credentials
    # Normal return: a call on the process settings.
    return None, None


def _accepts_argument(callable_object: Any, str_name: str) -> bool:
    """True when a class or function takes the named keyword argument."""
    try:
        dict_parameters: Any = inspect.signature(callable_object).parameters
    except (TypeError, ValueError):
        # Early return: no signature to read.
        return False
    # Normal return: named outright, or swallowed by **kwargs.
    return str_name in dict_parameters or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in dict_parameters.values()
    )


def _is_python_module_available(str_module_name: str) -> bool:
    """
    Determines whether a Python module can be discovered without importing it.

    Args:
        str_module_name: Fully qualified module path to probe in import metadata.

    Returns:
        True when the module can be resolved by import machinery, otherwise False.
    """
    list_name_parts: list[str] = str_module_name.split(".")
    if not list_name_parts:
        # Early return because empty module names cannot be resolved.
        return False

    str_current_full_name: str = list_name_parts[0]
    try:
        module_spec: importlib.machinery.ModuleSpec | None = importlib.util.find_spec(
            str_current_full_name
        )
    except (ModuleNotFoundError, ValueError):
        # Early return because malformed or missing modules are unavailable.
        return False
    if module_spec is None:
        # Early return because top-level module is unavailable.
        return False

    # Loop over dotted module segments without importing parent packages.
    for str_name_part in list_name_parts[1:]:
        if module_spec.submodule_search_locations is None:
            # Early return because the current segment is not a package.
            return False
        str_current_full_name = f"{str_current_full_name}.{str_name_part}"
        module_spec = importlib.machinery.PathFinder.find_spec(
            str_current_full_name,
            module_spec.submodule_search_locations,
        )
        if module_spec is None:
            # Early return because dotted submodule segment was not found.
            return False

    # Normal return because module path was resolved without importing it.
    return True


def _is_ai_provider_available(
    str_capability: TypeAiProviderCapability,
    str_engine: str,
) -> bool:
    """
    Probes whether required dependency roots for a provider exist in this runtime.

    Args:
        str_capability: Capability bucket used for provider lookup.
        str_engine: Engine selector token under the capability bucket.

    Returns:
        True when all dependency roots for the provider can be discovered, otherwise False.
    """
    try:
        ai_provider_spec: AiProviderSpec = get_ai_provider_spec(
            str_capability, str_engine
        )
    except AiProviderConfigurationError:
        # Early return because provider is unavailable in this runtime.
        return False

    # Loop over dependency roots and fail-fast on the first missing dependency.
    for str_dependency_root in ai_provider_spec.set_str_dependency_roots:
        if not _is_python_module_available(str_dependency_root):
            # Early return because at least one required dependency root is unavailable.
            return False

    # Normal return because every dependency root for this provider is available.
    return True


# Legacy availability flags are eagerly defined as plain module attributes to keep
# introspection simple and avoid module-level __getattr__ indirection.
GOOGLE_GEMINI_AVAILABLE: bool = _is_ai_provider_available(
    AI_PROVIDER_CAPABILITY_COMPLETIONS,
    "google-gemini",
)
BEDROCK_AVAILABLE: bool = _is_ai_provider_available(
    AI_PROVIDER_CAPABILITY_COMPLETIONS,
    "nova",
)
TITAN_AVAILABLE: bool = _is_ai_provider_available(
    AI_PROVIDER_CAPABILITY_EMBEDDINGS,
    "titan",
)
BEDROCK_IMAGES_AVAILABLE: bool = _is_ai_provider_available(
    AI_PROVIDER_CAPABILITY_IMAGES,
    "nova-canvas",
)


class AIFactory:
    """
    Factory for creating provider clients for completions, embeddings, and images.
    """

    @staticmethod
    def _normalize_engine(
        str_engine_override: str | None, str_default_engine: str
    ) -> str:
        """
        Resolves and normalizes engine values from explicit overrides.

        Args:
            str_engine_override: Optional engine override from method caller.
            str_default_engine: Default engine fallback when override is empty.

        Returns:
            Lowercase normalized engine token.
        """
        str_engine_normalized: str = str_default_engine
        if str_engine_override is not None and str_engine_override.strip():
            str_engine_normalized = str_engine_override.strip().lower()
        # Normal return with normalized engine selector.
        return str_engine_normalized

    @staticmethod
    def _resolve_required_engine(
        *,
        env_settings: EnvSettings,
        str_engine_key: str,
        str_engine_override: str | None = None,
    ) -> str:
        """
        Resolves a required engine selector from override or environment config.

        Args:
            env_settings: Shared environment/settings accessor.
            str_engine_key: Environment variable name for the target capability.
            str_engine_override: Optional explicit caller override.

        Returns:
            Lowercase normalized engine token.

        Raises:
            ValueError: When the engine selector is not configured.
        """
        if str_engine_override is not None and str_engine_override.strip():
            return str_engine_override.strip().lower()

        object_engine_value: object = env_settings.get_setting(str_engine_key, "")
        str_engine_value: str = (
            str(object_engine_value) if object_engine_value is not None else ""
        )
        str_engine_normalized: str = str_engine_value.strip().lower()
        if not str_engine_normalized:
            raise ValueError(
                f"{DICT_SETTING_FIELD_NAMES.get(str_engine_key, str_engine_key)} in "
                "models.json must be configured explicitly; there is no default provider."
            )
        return str_engine_normalized

    @staticmethod
    def _engines_share_models(str_engine: str, str_other_engine: str) -> bool:
        """
        Whether two engines of one capability take the same model ids.

        Engines of one provider do: `openai` and `openai-responses`, or the
        Bedrock tokens. The decision engines take only their own models.
        """
        if str_engine == str_other_engine:
            # Early return: the same engine.
            return True
        if FROZENSET_OWN_MODEL_ENGINES & {str_engine, str_other_engine}:
            # Early return: one of them serves only its own models.
            return False
        str_provider: str | None = credential_provider_for_engine(str_engine)
        # Normal return: one provider behind both tokens.
        return (
            str_provider is not None
            and str_provider == credential_provider_for_engine(str_other_engine)
        )

    @staticmethod
    def _configured_model(
        *,
        env_settings: EnvSettings,
        str_engine: str,
        str_engine_key: str,
        str_model_key: str,
    ) -> str:
        """
        The configured model for one capability, when it is a model for the
        engine the call resolved to.

        A configured model belongs to the configured engine. A call that
        overrides the engine and names no model gets a blank here, so the
        engine's own default applies. With no engine configured, the model
        goes to whichever engine the call names.

        Args:
            env_settings: Settings accessor for the call.
            str_engine: The engine the call resolved to, normalized.
            str_engine_key: Settings key of the capability's engine.
            str_model_key: Settings key of the capability's model.

        Returns:
            The configured model, or "" for the engine's default.
        """
        str_model: str = str(env_settings.get_setting(str_model_key, "") or "").strip()
        str_configured_engine: str = (
            str(env_settings.get_setting(str_engine_key, "") or "").strip().lower()
        )
        if (
            str_model
            and str_configured_engine
            and not AIFactory._engines_share_models(str_engine, str_configured_engine)
        ):
            _LOGGER.debug(
                "%s names a model for %s; engine %s uses its own default model.",
                DICT_SETTING_FIELD_NAMES.get(str_model_key, str_model_key),
                str_configured_engine,
                str_engine,
            )
            # Early return: the configured model is another engine's.
            return ""
        # Normal return with the configured model, or blank when unset.
        return str_model

    @staticmethod
    def _lookup_provider_spec(str_capability: str, str_engine: str) -> AiProviderSpec:
        """
        The registry entry for a capability and engine; a miss raises the
        legacy unsupported-engine ValueError.
        """
        try:
            # Normal return with the registered spec.
            return get_ai_provider_spec(str_capability, str_engine)
        except AiProviderConfigurationError as exception:
            raise AIFactory._translate_config_exception(
                exception, str_capability, str_engine
            ) from exception

    @staticmethod
    def _construction_config_error(
        exception: AiProviderConfigurationError, str_capability: str, str_engine: str
    ) -> AiModelRequiredError | AiProviderConfigurationValueError:
        """
        The error for a configuration problem a provider class raised while
        it was built (a retired model, a missing key, a bad base URL). Its
        own message is kept, naming what to fix, and the engine is added for
        context. It is still a ValueError, as this path always raised, and
        also an AiProviderConfigurationError. A missing model keeps its own
        type, AiModelRequiredError.
        """
        str_message: str = (
            f"{exception} (building the {str_capability} client for engine "
            f"{str_engine!r})"
        )
        if isinstance(exception, AiModelRequiredError):
            # Early return: no model was named, rather than a wrong value.
            return AiModelRequiredError(str_message)
        # Normal return with the provider's message and the engine.
        return AiProviderConfigurationValueError(str_message)

    @staticmethod
    def _translate_config_exception(
        exception: AiProviderConfigurationError,
        str_capability: str,
        str_engine: str,
    ) -> ValueError:
        """
        Converts registry configuration misses into legacy ValueError behavior.
        Only lookups go through it (_lookup_provider_spec and the engine
        checks); an error from building a client keeps its own message
        (_construction_config_error).

        Args:
            exception: Original provider configuration exception.
            str_capability: Capability bucket that failed lookup.
            str_engine: Engine token that failed lookup.

        Returns:
            ValueError matching historical unsupported-engine behavior.
        """
        if str_capability == AI_PROVIDER_CAPABILITY_COMPLETIONS:
            # Normal return with legacy completions unsupported-engine error.
            return ValueError(f"Unsupported COMPLETIONS engine: {str_engine!r}")
        if str_capability == AI_PROVIDER_CAPABILITY_EMBEDDINGS:
            # Normal return with legacy embeddings unsupported-engine error.
            return ValueError(f"Unsupported EMBEDDING engine: {str_engine}")
        if str_capability == AI_PROVIDER_CAPABILITY_IMAGES:
            # Normal return with legacy images unsupported-engine error.
            return ValueError(f"Unsupported IMAGE engine: {str_engine!r}")
        if str_capability == AI_PROVIDER_CAPABILITY_VIDEOS:
            # Normal return with legacy videos unsupported-engine error.
            return ValueError(f"Unsupported VIDEO engine: {str_engine!r}")
        if str_capability == AI_PROVIDER_CAPABILITY_SPEECH_TO_SPEECH:
            # Normal return with the speech-to-speech unsupported-engine error.
            return ValueError(f"Unsupported SPEECH_TO_SPEECH engine: {str_engine!r}")
        # Normal return with generic unsupported engine error.
        return ValueError(str(exception))

    @staticmethod
    def get_ai_completions_client(
        model_name: str | None = None,
        completions_engine: str | None = None,
        base_url: str | None = None,
        fallbacks: Sequence[AIFallbackCandidate | tuple[str, str]] | None = None,
        fallback_on: Iterable[AiFallbackReason | str] | None = None,
        router: AIRouterConfig | None = None,
        thinking: AIThinkingLevel | str | None = None,
        cooldown: AIFallbackCooldownPolicy | bool | dict[str, Any] | None = None,
        require: AIConfigRequirements | dict[str, Any] | None = None,
        *,
        config: AIModelsConfig | Mapping[str, Any] | str | None = None,
        api_keys: Mapping[str, Any] | None = None,
        credential_id: str | None = None,
    ) -> AIBaseCompletions:
        """
        Instantiates the configured completions client.

        With a fallback chain (the `fallbacks` argument, or the
        COMPLETIONS_FALLBACKS setting when the argument is None), the result
        is an AiFallbackCompletions that retries a failed request on the
        next candidate. The primary is built here as usual; each fallback is
        built the first time a request needs it. An empty `fallbacks` list
        turns the chain off even when the setting is present.

        Args:
            model_name: Optional model override; falls back to the configured
                model, or to the engine's default when the engine argument
                names another engine than the configured one.
            completions_engine: Optional engine override; falls back to environment config.
            base_url: Optional API base-URL override for the primary.
            fallbacks: Optional ordered candidates, as AIFallbackCandidate or
                (engine, model) tuples, tried after the primary fails.
            fallback_on: Optional reasons that trigger the move to the next
                candidate; defaults to COMPLETIONS_FALLBACK_ON, then to
                UNAVAILABLE, RATE_LIMITED, QUOTA_EXHAUSTED, and AUTH_REJECTED.
            router: Optional complexity router config; defaults to the
                COMPLETIONS_ROUTER_CONFIG setting (a JSON file path or inline
                JSON). When present, the returned client classifies each
                request and routes it to a tier of models, with this engine
                and its chain as the default route.
            thinking: Optional provider-neutral thinking level (an
                AIThinkingLevel or its value: off, minimal, low, medium, high,
                max) applied to every client this call builds, the primary,
                its fallbacks, and the router's tiers; defaults to
                `completions.thinking` in models.json, then medium.
            cooldown: How long a fallback or tier candidate rests after a
                trigger failure (an AIFallbackCooldownPolicy, a bool, or its
                dict form); defaults to `completions.cooldown` in
                models.json, then the built-in rest per reason.
            require: What every route must offer (an AIConfigRequirements
                or its dict form), checked once here; defaults to
                `completions.require` in models.json. See
                routing/config_checks.py.
            config: Optional models document for this call alone (an
                AIModelsConfig, its dict form, or its JSON text), for an
                application that keeps one per user. It stands in for the
                process's models.json in the sections the factory resolves:
                `completions` (engine, model, fallbacks, fallback_on,
                thinking, cooldown, require, builtin_tools), `router`,
                `classifier`,
                `allow`, `deny`, and `model_check`, plus the
                `config_version` and `service` labels. A field the document
                leaves unset takes the library default, not the process's
                value. Explicit arguments still win. Settings the engines
                read themselves (`providers.*`, `completions.retry_policy`,
                `middleware`) stay process-wide.
            api_keys: Optional provider keys for this call alone, as
                {provider: key} with providers `openai`, `anthropic`,
                `google`, `openai_compatible`. Every client the call builds
                (primary, fallbacks, router tiers, classifier) uses them
                and none reads a key from the environment; an engine whose
                provider has no entry fails to build, and such a fallback
                or tier model is pruned by the model check. Needs
                `credential_id`. See ai_credentials.py.
            credential_id: Non-secret label for the keys (a user id and a
                key version, say). Model checks, cooldowns, and cached
                answers are kept per credential_id.

        Returns:
            Concrete AIBaseCompletions implementation for the requested engine,
            or an AiFallbackCompletions wrapping it when a chain is configured.
            Raises ValueError for unsupported engines (including a fallback
            engine, checked up front) and RuntimeError-derived provider
            exceptions for dependency/runtime loading failures.
        """
        credentials: AICredentials | None = resolve_credentials(api_keys, credential_id)
        document: AIModelsConfig | None = (
            parse_models_document(config) if config is not None else None
        )
        str_credential_id: str | None = (
            credentials.credential_id
            if credentials is not None
            else (validate_credential_id(credential_id) if credential_id else None)
        )
        env_settings: EnvSettings = (
            EnvSettings()
            if document is None and credentials is None
            else _CallSettings.for_call(document, credentials)
        )
        str_engine: str = AIFactory._resolve_required_engine(
            env_settings=env_settings,
            str_engine_key=COMPLETIONS_ENGINE_KEY,
            str_engine_override=completions_engine,
        )

        str_model_name: str
        if model_name is None:
            str_model_name = AIFactory._configured_model(
                env_settings=env_settings,
                str_engine=str_engine,
                str_engine_key=COMPLETIONS_ENGINE_KEY,
                str_model_key=COMPLETIONS_MODEL_NAME_KEY,
            )
        else:
            str_model_name = model_name

        list_fallbacks: list[AIFallbackCandidate] = AIFactory._resolve_fallback_chain(
            env_settings=env_settings, fallbacks=fallbacks
        )
        # Validate every fallback engine token before building anything, so
        # a typo fails at startup rather than during an outage.
        for candidate in list_fallbacks:
            try:
                get_ai_provider_spec(
                    AI_PROVIDER_CAPABILITY_COMPLETIONS, candidate.engine
                )
            except AiProviderConfigurationError as exception:
                raise AIFactory._translate_config_exception(
                    exception, AI_PROVIDER_CAPABILITY_COMPLETIONS, candidate.engine
                ) from exception
        router_config: AIRouterConfig | None = AIFactory._resolve_router_config(
            env_settings=env_settings, router=router
        )
        if router_config is not None:
            # Loop over tier candidates so a typo fails at startup, as for fallbacks.
            for tier in router_config.tiers:
                for candidate in tier.candidates:
                    try:
                        get_ai_provider_spec(
                            AI_PROVIDER_CAPABILITY_COMPLETIONS, candidate.engine
                        )
                    except AiProviderConfigurationError as exception:
                        raise AIFactory._translate_config_exception(
                            exception,
                            AI_PROVIDER_CAPABILITY_COMPLETIONS,
                            candidate.engine,
                        ) from exception
        # The configured routing, before policy and model-check pruning, so
        # the same configuration gives the same config_id in every process.
        list_fallbacks_configured: list[AIFallbackCandidate] = list(list_fallbacks)
        router_configured: AIRouterConfig | None = router_config
        policy: AIModelPolicy = AIFactory._model_policy(env_settings)
        AIFactory._require_allowed(
            policy, str_engine, str_model_name, "completions model"
        )
        list_fallbacks, router_config, str_classifier_missing = (
            AIFactory._apply_model_policy(
                env_settings=env_settings,
                policy=policy,
                list_fallbacks=list_fallbacks,
                router_config=router_config,
            )
        )
        (
            list_fallbacks,
            router_config,
            str_classifier_missing,
            error_primary_unreachable,
        ) = AIFactory._check_configured_models(
            env_settings=env_settings,
            primary_candidate=AIFallbackCandidate(
                engine=str_engine, model=str_model_name, base_url=base_url
            ),
            list_fallbacks=list_fallbacks,
            router_config=router_config,
            str_classifier_missing=str_classifier_missing,
        )
        primary_candidate: AIFallbackCandidate = AIFallbackCandidate(
            engine=str_engine, model=str_model_name, base_url=base_url
        )
        policy_builtin_tools: AIBuiltinToolPolicy = AIFactory._builtin_tool_policy(
            env_settings
        )
        enforce_requirements(
            AIFactory._resolve_requirements(env_settings=env_settings, require=require),
            [("default", [primary_candidate, *list_fallbacks])]
            + (
                [(tier.name, tier.candidates) for tier in router_config.tiers]
                if router_config is not None
                else []
            ),
            builtin_tool_policy=policy_builtin_tools,
            env_settings=env_settings,
        )
        level_thinking: AIThinkingLevel | None = parse_thinking_level(thinking)
        if level_thinking is None and document is not None:
            # A client reads its level from the process settings when none is
            # set on it, so the document's level (or the default) is set here.
            level_thinking = (
                parse_thinking_level(document.completions.thinking)
                or DEFAULT_THINKING_LEVEL
            )
        frozenset_reasons: frozenset[AiFallbackReason] = (
            AIFactory._resolve_fallback_reasons(
                env_settings=env_settings, fallback_on=fallback_on
            )
        )
        policy_cooldown: AIFallbackCooldownPolicy = AIFactory._resolve_cooldown(
            env_settings=env_settings, cooldown=cooldown
        )
        str_config_id: str = compute_config_id(
            {
                "primary": primary_candidate.model_dump(mode="json"),
                "fallbacks": [
                    c.model_dump(mode="json") for c in list_fallbacks_configured
                ],
                "fallback_on": sorted(r.value for r in frozenset_reasons),
                "router": (
                    router_configured.model_dump(mode="json", exclude={"pruned_tiers"})
                    if router_configured is not None
                    else None
                ),
                "cooldown": policy_cooldown.model_dump(mode="json"),
                "thinking": AIFactory._resolve_thinking_label(
                    env_settings=env_settings, level=level_thinking
                ),
            }
        )
        str_config_version: str | None = AIFactory._resolve_config_version(env_settings)
        str_service: str | None = AIFactory._resolve_service_name(env_settings)
        str_environment: str | None = AIFactory._resolve_environment(env_settings)

        def _stamp_identity(client: Any) -> None:
            """Records the configuration on a client that can carry it; a
            registry-loaded class outside AIBase is left as it is."""
            setter: Any = getattr(client, "set_config_identity", None)
            if callable(setter):
                setter(
                    str_config_id,
                    str_config_version,
                    str_service,
                    environment=str_environment,
                )
            if str_credential_id is not None:
                client.credential_id = str_credential_id
            if credentials is not None:
                # Guardrail checks run on the caller's keys (guardrails.py).
                client._call_credentials = credentials

        def _build_leveled(candidate: AIFallbackCandidate) -> AIBaseCompletions:
            """Builds one candidate's client with the thinking level and the
            configuration's identity. The allow/deny policy is checked here
            too, so a per-call model pin cannot reach a denied model. With
            per-call credentials the client is built with the caller's key
            for the candidate's provider, or not at all."""
            AIFactory._require_allowed(
                policy, candidate.engine, candidate.model, "completions model"
            )
            client: AIBaseCompletions = AIFactory._build_completions_client(
                candidate.engine,
                candidate.model,
                candidate.base_url,
                env_settings=env_settings,
                **AIFactory._credential_kwargs(
                    credentials,
                    candidate.engine,
                    AI_PROVIDER_CAPABILITY_COMPLETIONS,
                    str_credential_id,
                ),
            )
            if not candidate.model:
                AIFactory._require_default_allowed(
                    client,
                    policy=policy,
                    str_engine=candidate.engine,
                    str_what="completions model",
                )
            if level_thinking is not None:
                client.thinking_level = level_thinking
            setter: Any = getattr(client, "set_builtin_tool_policy", None)
            if callable(setter):
                setter(policy_builtin_tools, model_policy=policy)
            _stamp_identity(client)
            # Normal return with the leveled client.
            return client

        primary: AIBaseCompletions = _build_leveled(primary_candidate)
        if error_primary_unreachable is not None:
            # The build raises its own typed error first (a missing extra or
            # key); this covers a primary that builds but cannot be called.
            raise error_primary_unreachable
        default_client: AIBaseCompletions = primary
        if not list_fallbacks:
            # A single configured model serves a per-call pin itself: the
            # pinned model first, then this one.
            configure_pins: Any = getattr(primary, "_configure_model_pins", None)
            if callable(configure_pins):
                configure_pins(
                    candidate=primary_candidate,
                    client_builder=_build_leveled,
                    fallback_on=frozenset_reasons,
                    cooldown=policy_cooldown,
                )
        if list_fallbacks:
            default_client = AiFallbackCompletions(
                primary=primary,
                primary_candidate=AIFallbackCandidate(
                    engine=str_engine, model=str_model_name, base_url=base_url
                ),
                fallback_candidates=list_fallbacks,
                fallback_on=frozenset_reasons,
                client_builder=_build_leveled,
                cooldown=policy_cooldown,
            )
            _stamp_identity(default_client)
        if router_config is None:
            # Normal return without a router: the plain engine or its chain.
            return default_client
        classifier: AIBaseClassifier | None
        str_unavailable: str | None
        if str_classifier_missing is not None:
            classifier, str_unavailable = None, str_classifier_missing
        else:
            classifier, str_unavailable = AIFactory._resolve_router_classifier(
                env_settings=env_settings, router_config=router_config
            )
        router_client: AiRouterCompletions = AiRouterCompletions(
            default_client=default_client,
            config=router_config,
            classifier=classifier,
            client_builder=_build_leveled,
            fallback_on=router_config.fallback_on or frozenset_reasons,
            str_classifier_unavailable_reason=str_unavailable,
            cooldown=policy_cooldown,
            classifier_fallbacks=AIFactory._build_classifier_fallbacks(
                env_settings=env_settings,
                router_config=router_config,
                policy=policy,
                main_classifier=classifier,
            ),
        )
        _stamp_identity(router_client)
        # Normal return with the routing client over the default route.
        return router_client

    @staticmethod
    def get_route_classifier(
        router: AIRouterConfig | None = None,
        *,
        config: AIModelsConfig | Mapping[str, Any] | str | None = None,
        api_keys: Mapping[str, Any] | None = None,
        credential_id: str | None = None,
    ) -> AiRouteClassifier:
        """
        Builds a router that only classifies: it picks a request's tier and
        returns the tier's candidates, and answers no completions call.

        Tier candidates are returned as configured and never built, so they
        skip the engine-token check and the configured-model check that
        get_ai_completions_client runs on them. A candidate may name
        something the library has no engine for, such as
        `harness:pi-lean/claude:claude-sonnet-5`; the caller validates and
        runs its own candidates. The classifier is resolved exactly as for
        get_ai_completions_client, and a classifier the models.json
        allow/deny policy denies is left out, so every request routes to
        default_tier.

        With `api_keys`, the main classifier and every classifier fallback
        are built with the caller's keys and never read one from the
        environment, as in get_ai_completions_client. A main classifier
        whose provider has no key leaves the router on default_tier; a
        fallback without one is left out with a warning.

        Args:
            router: The router config; defaults to `router` in the call's
                document, else models.json (or COMPLETIONS_ROUTER_CONFIG).
            config: Optional models document for this call alone, as for
                get_ai_completions_client.
            api_keys: Optional provider keys for this call alone; requires
                `credential_id`. See ai_credentials.py.
            credential_id: Non-secret label for the keys.

        Returns:
            AiRouteClassifier: The classify-only router.

        Raises:
            ValueError: No router is configured, it names no default_tier,
                or `api_keys` came without a `credential_id`.
        """
        credentials: AICredentials | None
        env_settings: EnvSettings
        credentials, env_settings, _ = AIFactory._resolve_call(
            config, api_keys, credential_id
        )
        router_config: AIRouterConfig | None = AIFactory._resolve_router_config(
            env_settings=env_settings, router=router
        )
        if router_config is None:
            raise ValueError(
                "No router is configured: pass router=, or set `router` in "
                "models.json (or COMPLETIONS_ROUTER_CONFIG)."
            )
        policy: AIModelPolicy = AIFactory._model_policy(env_settings)
        candidate: AIFallbackCandidate | None = AIFactory._router_classifier_candidate(
            env_settings=env_settings, router_config=router_config
        )
        str_denied: str | None = (
            policy.denial_reason(candidate.engine, candidate.model)
            if candidate is not None
            else None
        )
        classifier: AIBaseClassifier | None
        str_unavailable: str | None
        if candidate is not None and str_denied is not None:
            classifier = None
            str_unavailable = f"classifier model {candidate.label} is {str_denied}"
        else:
            classifier, str_unavailable = AIFactory._resolve_router_classifier(
                env_settings=env_settings, router_config=router_config
            )
        route_classifier: AiRouteClassifier = AiRouteClassifier(
            config=router_config,
            classifier=classifier,
            classifier_fallbacks=AIFactory._build_classifier_fallbacks(
                env_settings=env_settings,
                router_config=router_config,
                policy=policy,
                main_classifier=classifier,
            ),
            str_classifier_unavailable_reason=str_unavailable,
            config_id=compute_config_id(
                {
                    "router": router_config.model_dump(
                        mode="json", exclude={"pruned_tiers"}
                    )
                }
            ),
            config_version=AIFactory._resolve_config_version(env_settings),
        )
        if credentials is not None:
            route_classifier.credential_id = credentials.credential_id
        # Normal return with the classify-only router.
        return route_classifier

    _LIST_LAST_MODEL_CHECK: list[AiModelCheckResult] = []

    @staticmethod
    def _model_policy(env_settings: EnvSettings) -> AIModelPolicy:
        """The allow/deny policy from models.json, or an open one."""
        config: Any = env_settings.get_models_config()
        # Normal return with the file's policy, or one that allows everything
        # (also when a test double stands in for the settings).
        return config.policy if isinstance(config, AIModelsConfig) else AIModelPolicy()

    @staticmethod
    def _builtin_tool_policy(env_settings: EnvSettings) -> AIBuiltinToolPolicy:
        """
        The `completions.builtin_tools` allow/deny policy of the call's
        models document, else of models.json; open when neither sets one.
        """
        config: Any = env_settings.get_models_config()
        # Normal return with the file's policy, or one that allows every tool.
        return (
            config.builtin_tool_policy
            if isinstance(config, AIModelsConfig)
            else AIBuiltinToolPolicy()
        )

    @staticmethod
    def _require_allowed(
        policy: AIModelPolicy, str_engine: str, str_model: str, str_what: str
    ) -> None:
        """
        Raises when the policy denies a model that a call needs outright.

        Args:
            policy: The allow/deny policy.
            str_engine: Engine token.
            str_model: Model id (blank for the engine default).
            str_what: What the model is, for the message.

        Raises:
            AiModelDeniedError: The policy denies the model (a ValueError).
        """
        str_reason: str | None = policy.denial_reason(str_engine, str_model)
        if str_reason is None:
            # Normal return: permitted.
            return None
        raise AiModelDeniedError(
            f"The {str_what} {model_label(str_engine, str_model)} is {str_reason} "
            "(models.json allow/deny).",
            engine=str_engine,
            model=str_model,
            reason=str_reason,
        )

    @staticmethod
    def _require_default_allowed(
        client: Any, *, policy: AIModelPolicy, str_engine: str, str_what: str
    ) -> None:
        """
        Applies the policy to the model a client built without one resolved
        to, so a pattern that denies a model by name also holds when that
        model is the engine's default.

        Raises:
            AiModelDeniedError: The policy denies the resolved model.
        """
        object_model: object = getattr(client, "model_name", None)
        if callable(object_model):
            # A property on most clients, a method on images and videos.
            object_model = object_model()
        if isinstance(object_model, str) and object_model:
            AIFactory._require_allowed(policy, str_engine, object_model, str_what)
        # Normal return: permitted, or a client that names no model.
        return None

    @staticmethod
    def _log_denied(
        policy: AIModelPolicy, candidate: AIFallbackCandidate, str_what: str
    ) -> bool:
        """Logs a denied candidate loudly; returns True when it is allowed."""
        str_reason: str | None = policy.denial_reason(candidate.engine, candidate.model)
        if str_reason is None:
            # Early return: permitted.
            return True
        _LOGGER.warning(
            "MODEL POLICY: configured %s %s is %s and will be ignored.",
            str_what,
            candidate.label,
            str_reason,
            extra={
                "ai_model_policy_event": MODEL_POLICY_EVENT_DENIED,
                "engine": candidate.engine,
                "model": candidate.model,
                "reason": str_reason,
            },
        )
        # Normal return: denied.
        return False

    @staticmethod
    def _apply_model_policy(
        *,
        env_settings: EnvSettings,
        policy: AIModelPolicy,
        list_fallbacks: list[AIFallbackCandidate],
        router_config: AIRouterConfig | None,
    ) -> tuple[list[AIFallbackCandidate], AIRouterConfig | None, str | None]:
        """
        Prunes denied fallback, tier, and classifier models; never raises.

        Returns:
            (pruned chain, pruned router config or None when no tier
            survived, reason the router classifier is unusable or None).
        """
        if not policy.allow and not policy.deny:
            # Early return: an open policy changes nothing.
            return list_fallbacks, router_config, None
        list_fallbacks = [
            candidate
            for candidate in list_fallbacks
            if AIFactory._log_denied(policy, candidate, "fallback model")
        ]
        str_classifier_missing: str | None = None
        if router_config is not None:
            classifier_candidate: AIFallbackCandidate | None = (
                AIFactory._router_classifier_candidate(
                    env_settings=env_settings, router_config=router_config
                )
            )
            if classifier_candidate is not None:
                str_reason: str | None = policy.denial_reason(
                    classifier_candidate.engine, classifier_candidate.model
                )
                if str_reason is not None:
                    str_classifier_missing = (
                        f"classifier model {classifier_candidate.label} is {str_reason}"
                    )
            # Loop over tiers so each denied tier model is logged once.
            for tier in router_config.tiers:
                for candidate in tier.candidates:
                    AIFactory._log_denied(
                        policy, candidate, f"tier {tier.name!r} model"
                    )
            router_config = AIFactory._prune_router_tiers(
                router_config,
                lambda candidate: policy.is_allowed(candidate.engine, candidate.model),
                str_why="denied by policy",
            )
        # Normal return with the pruned configuration.
        return list_fallbacks, router_config, str_classifier_missing

    @staticmethod
    def _prune_router_tiers(
        router_config: AIRouterConfig,
        callable_keep: Callable[[AIFallbackCandidate], bool],
        *,
        str_why: str,
    ) -> AIRouterConfig | None:
        """Prunes tiers through prune_router_config and logs what was dropped."""
        pruned: AIRouterConfig | None = prune_router_config(
            router_config, callable_keep
        )
        if pruned is None:
            _LOGGER.warning(
                "MODEL CHECK: every router tier lost all of its models (%s); "
                "routing is off and every call goes to the default route.",
                str_why,
                extra={"ai_model_check_event": "router_disabled"},
            )
            # Early return: nothing survived.
            return None
        # Loop over newly pruned tiers so each is logged once.
        for str_tier, str_next in pruned.pruned_tiers.items():
            if str_tier in router_config.pruned_tiers:
                continue
            _LOGGER.warning(
                "MODEL CHECK: router tier %r has no available model (%s) and will "
                "be ignored; requests for it go to %s.",
                str_tier,
                str_why,
                f"tier {str_next!r}" if str_next else "the default route",
                extra={
                    "ai_model_check_event": "router_tier_pruned",
                    "tier": str_tier,
                    "escalate_to": str_next,
                },
            )
        # Normal return with the pruned config.
        return pruned

    @staticmethod
    def set_cache_store(store: Any) -> None:
        """
        Replaces the process-wide cache store behind the response cache and
        the fallback cooldowns: any object with get(key), set(key, value,
        ttl_seconds), and delete(key); None restores the in-memory default.
        See middleware/cache_store.py.
        """
        from .middleware.cache_store import set_cache_store

        set_cache_store(store)
        # Normal return after swapping the store.
        return None

    @classmethod
    def last_model_check_report(cls) -> list[AiModelCheckResult]:
        """Results of the most recent configured-model check, in check order."""
        # Normal return with a copy of the last report.
        return list(cls._LIST_LAST_MODEL_CHECK)

    @staticmethod
    def _check_configured_models(
        *,
        env_settings: EnvSettings,
        primary_candidate: AIFallbackCandidate,
        list_fallbacks: list[AIFallbackCandidate],
        router_config: AIRouterConfig | None,
        str_classifier_missing: str | None = None,
    ) -> tuple[
        list[AIFallbackCandidate],
        AIRouterConfig | None,
        str | None,
        AiModelUnreachableError | None,
    ]:
        """
        Verifies every configured model and prunes the missing and the
        unreachable.

        Runs on every completions client build, a lone primary included;
        results are memoized per (engine, model, base_url, credentials), so
        a model is probed again only when one of those changes.
        model_check.mode selects the mode: "prune" (default) drops missing
        or unreachable fallback and tier models with a warning, "strict"
        raises on any of them, "off" skips the check. The primary cannot be
        pruned: when it is missing the factory raises ValueError, and when
        it is unreachable the caller raises AiModelUnreachableError after
        the build, in every mode but "off".

        Args:
            env_settings: Shared environment/settings accessor.
            primary_candidate: The configured completions LLM.
            list_fallbacks: The configured chain.
            router_config: The configured router, if any.
            str_classifier_missing: Why the router classifier is already
                unusable (the policy denied it); it is then not probed and
                the reason is passed through.

        Returns:
            (pruned chain, pruned router config or None when no tier
            survived, reason the router classifier is unusable or None,
            the error to raise when the primary cannot be reached or None).

        Raises:
            ValueError: The primary is missing, or strict mode found a
                missing or unreachable fallback, tier, or classifier model.
        """
        str_mode: str = resolve_model_check_mode(
            env_settings.get_setting(AI_MODEL_CHECK_KEY, "")
        )
        if str_mode == MODEL_CHECK_MODE_OFF:
            # Early return: the check is turned off.
            return list_fallbacks, router_config, str_classifier_missing, None
        list_candidates: list[AIFallbackCandidate] = [
            primary_candidate,
            *list_fallbacks,
        ]
        classifier_candidate: AIFallbackCandidate | None = None
        if router_config is not None:
            # Loop over tiers to collect every candidate.
            for tier in router_config.tiers:
                list_candidates.extend(tier.candidates)
            if str_classifier_missing is None:
                classifier_candidate = AIFactory._router_classifier_candidate(
                    env_settings=env_settings, router_config=router_config
                )
            if classifier_candidate is not None:
                list_candidates.append(classifier_candidate)
        raw_timeout: object = env_settings.get_setting(
            AI_MODEL_CHECK_TIMEOUT_SECONDS_KEY, ""
        )
        checker: AiModelChecker = (
            AiModelChecker(float_timeout_seconds=float(str(raw_timeout)))
            if str(raw_timeout or "").strip()
            else AiModelChecker()
        )
        credentials: AICredentials | None = _call_scope(env_settings)[1]
        list_results: list[AiModelCheckResult] = (
            checker.check_all(list_candidates)
            if credentials is None
            else checker.check_all(list_candidates, credentials)
        )
        AIFactory._LIST_LAST_MODEL_CHECK = list(list_results)
        dict_results: dict[tuple[str, str, str | None], AiModelCheckResult] = {
            (result.engine, result.model, result.base_url): result
            for result in list_results
        }

        def _keep(candidate: AIFallbackCandidate) -> bool:
            result: AiModelCheckResult | None = dict_results.get(
                (candidate.engine, candidate.model, candidate.base_url)
            )
            return result is None or result.keeps_model

        primary_result: AiModelCheckResult | None = dict_results.get(
            (
                primary_candidate.engine,
                primary_candidate.model,
                primary_candidate.base_url,
            )
        )
        if (
            primary_result is not None
            and primary_result.status is AiModelCheckStatus.MISSING
        ):
            raise ValueError(
                f"The configured completions model {primary_candidate.label} is not "
                "available and cannot be pruned: it is the default route. Fix "
                "completions.engine / completions.model in models.json."
            )
        error_primary_unreachable: AiModelUnreachableError | None = None
        if (
            primary_result is not None
            and primary_result.status is AiModelCheckStatus.UNREACHABLE
        ):
            error_primary_unreachable = AiModelUnreachableError(
                f"The configured completions model {primary_candidate.label} cannot "
                f"be reached ({primary_result.detail}) and cannot be pruned: it is "
                "the default route. Fix its credentials or extra.",
                engine=primary_candidate.engine,
                model=primary_candidate.model,
                detail=primary_result.detail,
            )
        list_failed: list[AiModelCheckResult] = [
            result
            for result in list_results
            if not result.keeps_model and result is not primary_result
        ]
        if str_mode == MODEL_CHECK_MODE_STRICT and list_failed:
            raise ValueError(
                "model_check.mode=strict: configured models missing or unreachable: "
                + ", ".join(
                    f"{r.label} ({r.status.value}: {r.detail})" for r in list_failed
                )
            )
        list_fallbacks = prune_candidates(list_fallbacks, dict_results)
        if classifier_candidate is not None and not _keep(classifier_candidate):
            str_classifier_missing = (
                f"classifier model {classifier_candidate.label} is not available"
                if dict_results[
                    (
                        classifier_candidate.engine,
                        classifier_candidate.model,
                        classifier_candidate.base_url,
                    )
                ].status
                is AiModelCheckStatus.MISSING
                else f"classifier model {classifier_candidate.label} cannot be reached"
            )
        if router_config is not None:
            router_config = AIFactory._prune_router_tiers(
                router_config, _keep, str_why="not available"
            )
        # Normal return with the pruned configuration.
        return (
            list_fallbacks,
            router_config,
            str_classifier_missing,
            error_primary_unreachable,
        )

    @staticmethod
    def _router_classifier_candidate(
        *, env_settings: EnvSettings, router_config: AIRouterConfig
    ) -> AIFallbackCandidate | None:
        """
        The (engine, model) the router's classifier would use, resolved the
        same way _resolve_router_classifier resolves it, so the model check
        can probe it without building it.

        Returns:
            The candidate, or None when the classifier is disabled or no
            engine can be named without a build.
        """
        str_setting: str = str(
            env_settings.get_setting(COMPLETIONS_ROUTER_CLASSIFIER_KEY, "") or ""
        ).strip()
        str_engine: str | None = None
        str_model: str | None = None
        str_base_url: str | None = None
        if str_setting:
            str_engine_part, _, str_model_part = str_setting.partition(":")
            str_engine = str_engine_part.strip().lower()
            str_model = str_model_part.strip() or None
            # The setting overrides engine and model; the config's base_url
            # still applies, as in _resolve_router_classifier.
            if router_config.classifier is not None:
                str_base_url = router_config.classifier.base_url
        elif router_config.classifier is not None:
            if router_config.classifier.disabled:
                # Early return: no classifier at all.
                return None
            str_engine = router_config.classifier.engine
            str_model = router_config.classifier.model
            str_base_url = router_config.classifier.base_url
        if not str_engine:
            str_engine = str(
                env_settings.get_setting(CLASSIFIER_ENGINE_KEY, "") or ""
            ).strip().lower() or (
                DEFAULT_CLASSIFIER_ENGINE_WITH_OPENAI_KEY
                if str(
                    env_settings.get_setting(OPENAI_API_KEY_SETTING, "") or ""
                ).strip()
                else ""
            )
        if not str_model:
            # As get_ai_classifier_client resolves it when no model is passed.
            str_model = (
                AIFactory._configured_model(
                    env_settings=env_settings,
                    str_engine=str_engine,
                    str_engine_key=CLASSIFIER_ENGINE_KEY,
                    str_model_key=CLASSIFIER_MODEL_NAME_KEY,
                )
                or None
            )
        if not str_engine or str_engine == "none":
            # Early return: nothing to probe.
            return None
        if str_engine == DEFAULT_CLASSIFIER_ENGINE_WITH_OPENAI_KEY and not str_model:
            # Local import: the classification module needs the openai extra.
            from .classification.ai_openai_decisions_classifier import (
                DECISIONS_DEFAULT_MODEL,
            )

            str_model = DECISIONS_DEFAULT_MODEL
        # Normal return with the probe candidate.
        return AIFallbackCandidate(
            engine=str_engine, model=str_model or "", base_url=str_base_url
        )

    @staticmethod
    def _resolve_router_config(
        *, env_settings: EnvSettings, router: AIRouterConfig | None
    ) -> AIRouterConfig | None:
        """
        Resolves the router config from the argument or COMPLETIONS_ROUTER_CONFIG.

        Args:
            env_settings: Shared environment/settings accessor.
            router: Explicit config, or None to read the setting.

        Returns:
            The config, or None when no router is configured.
        """
        if router is not None:
            # Early return with the explicit config.
            return router
        str_value: str = str(
            env_settings.get_setting(COMPLETIONS_ROUTER_CONFIG_KEY, "") or ""
        ).strip()
        if not str_value:
            # Early return: no router configured.
            return None
        # Normal return with the parsed config.
        return load_router_config(str_value)

    @staticmethod
    def _build_classifier_fallbacks(
        *,
        env_settings: EnvSettings,
        router_config: AIRouterConfig,
        policy: AIModelPolicy,
        main_classifier: AIBaseClassifier | None = None,
    ) -> list[tuple[AIRouterClassifierFallback, AIBaseClassifier]]:
        """
        Builds the router's classifier fallbacks, in order.

        None are built when classification is turned off (`classifier.engine`
        or COMPLETIONS_ROUTER_CLASSIFIER set to "none"). A fallback is left
        out, with a warning, when the allow/deny policy denies it, when the
        configured-model check finds it missing or unreachable (strict mode
        raises instead, as for the main classifier), when it is on the same
        provider as the classifier that actually runs before it, or when it
        cannot be built. Like the main classifier, a fallback never fails the
        factory call outside strict mode.

        Args:
            env_settings: The call's settings.
            router_config: The router config, whose classifier lists them.
            policy: The allow/deny policy.
            main_classifier: The main classifier as built, or None. Its
                engine is compared with the fallbacks' providers, since an
                override or the factory's own resolution can put it on a
                provider the config does not name.

        Returns:
            (configured entry, built classifier) for each usable fallback.

        Raises:
            ValueError: model_check.mode is strict and a fallback model is
                missing or unreachable.
        """
        list_configured: list[AIRouterClassifierFallback] = (
            list(router_config.classifier.fallbacks)
            if router_config.classifier is not None
            else []
        )
        if not list_configured:
            # Early return: nothing configured.
            return []
        str_override: str = str(
            env_settings.get_setting(COMPLETIONS_ROUTER_CLASSIFIER_KEY, "") or ""
        ).strip()
        bool_disabled: bool = (
            str_override.partition(":")[0].strip().lower() == "none"
            if str_override
            else (
                router_config.classifier is not None
                and router_config.classifier.disabled
            )
        )
        if bool_disabled:
            _LOGGER.info(
                "Router classification is off; its %d classifier fallback(s) are "
                "not built.",
                len(list_configured),
            )
            # Early return: an explicit opt-out covers the fallbacks too.
            return []
        str_mode: str = resolve_model_check_mode(
            env_settings.get_setting(AI_MODEL_CHECK_KEY, "")
        )
        checker: AiModelChecker | None = None
        if str_mode != MODEL_CHECK_MODE_OFF:
            raw_timeout: object = env_settings.get_setting(
                AI_MODEL_CHECK_TIMEOUT_SECONDS_KEY, ""
            )
            checker = (
                AiModelChecker(float_timeout_seconds=float(str(raw_timeout)))
                if str(raw_timeout or "").strip()
                else AiModelChecker()
            )
        credentials: AICredentials | None = _call_scope(env_settings)[1]
        list_seen_providers: list[tuple[str, str]] = []
        if main_classifier is not None:
            str_main_engine: str | None = AIFactory._classifier_engine_token(
                main_classifier
            )
            if str_main_engine:
                list_seen_providers.append(
                    (
                        provider_of(AIFallbackCandidate(engine=str_main_engine)),
                        f"the main classifier ({str_main_engine})",
                    )
                )
        list_built: list[tuple[AIRouterClassifierFallback, AIBaseClassifier]] = []
        # Loop over the fallbacks in order, keeping each one that passes.
        for fallback in list_configured:
            str_denied: str | None = policy.denial_reason(
                fallback.engine, fallback.model or ""
            )
            if str_denied is not None:
                _LOGGER.warning(
                    "Router classifier fallback %s is %s and will be ignored.",
                    fallback.label,
                    str_denied,
                    extra={
                        "ai_model_policy_event": MODEL_POLICY_EVENT_DENIED,
                        "engine": fallback.engine,
                        "model": fallback.model,
                    },
                )
                continue
            str_provider: str = provider_of(
                AIFallbackCandidate(engine=fallback.engine, base_url=fallback.base_url)
            )
            str_clash: str | None = next(
                (label for seen, label in list_seen_providers if seen == str_provider),
                None,
            )
            if str_clash is not None:
                _LOGGER.warning(
                    "Router classifier fallback %s is on provider %r, the same as "
                    "%s, so one outage would stop both; it will be ignored. Pick a "
                    "classifier on another provider.",
                    fallback.label,
                    str_provider,
                    str_clash,
                )
                continue
            if checker is not None and fallback.model:
                candidate = AIFallbackCandidate(
                    engine=fallback.engine,
                    model=fallback.model,
                    base_url=fallback.base_url,
                )
                result: AiModelCheckResult = (
                    checker.check(candidate)
                    if credentials is None
                    else checker.check(candidate, credentials)
                )
                if not result.keeps_model:
                    if str_mode == MODEL_CHECK_MODE_STRICT:
                        raise ValueError(
                            "model_check.mode=strict: classifier fallback "
                            f"{fallback.label} is {result.status.value} "
                            f"({result.detail})."
                        )
                    _LOGGER.warning(
                        "Router classifier fallback %s is %s (%s) and will be "
                        "ignored.",
                        fallback.label,
                        result.status.value,
                        result.detail,
                        extra={"ai_model_check_event": "classifier_fallback_pruned"},
                    )
                    continue
            try:
                built: AIBaseClassifier = AIFactory._build_classifier_client(
                    env_settings=env_settings,
                    classifier_engine=fallback.engine,
                    # Blank, not None: None would read the main classifier's
                    # CLASSIFIER_MODEL_NAME, which names another engine's
                    # model. A structured-output engine needs a model, which
                    # the config check requires.
                    model_name=fallback.model or "",
                    base_url=fallback.base_url,
                )
            except (ValueError, AiProviderError) as exception:
                _LOGGER.warning(
                    "Router classifier fallback %s is unavailable (%s: %s) and will "
                    "be ignored.",
                    fallback.label,
                    type(exception).__name__,
                    exception,
                )
                continue
            list_built.append((fallback, built))
            list_seen_providers.append((str_provider, fallback.label))
        # Normal return with the usable fallbacks.
        return list_built

    @staticmethod
    def _classifier_engine_token(classifier: AIBaseClassifier) -> str | None:
        """The engine token a built classifier runs on, or None."""
        str_engine: object = getattr(classifier, "str_engine", None) or getattr(
            classifier, "PROVIDER_ENGINE_TOKEN", None
        )
        # Normal return with the token, lowercased.
        return str(str_engine).strip().lower() if str_engine else None

    @staticmethod
    def _resolve_router_classifier(
        *, env_settings: EnvSettings, router_config: AIRouterConfig
    ) -> tuple[AIBaseClassifier | None, str | None]:
        """
        Builds the router's classifier, or explains why there is none.

        Order: COMPLETIONS_ROUTER_CLASSIFIER, then the config's classifier,
        then the classification factory's own resolution (CLASSIFIER_ENGINE,
        then openai-decisions when OPENAI_API_KEY is set). "none" turns the
        classifier off. A build failure never raises: the router degrades to
        its default route and logs the reason.

        Args:
            env_settings: Shared environment/settings accessor.
            router_config: The router config.

        Returns:
            (classifier or None, reason it is None or None).
        """
        str_setting: str = str(
            env_settings.get_setting(COMPLETIONS_ROUTER_CLASSIFIER_KEY, "") or ""
        ).strip()
        classifier_config: AIRouterClassifierConfig | None = router_config.classifier
        if str_setting:
            str_engine_part, _, str_model_part = str_setting.partition(":")
            classifier_config = AIRouterClassifierConfig(
                engine=str_engine_part.strip().lower() or None,
                model=str_model_part.strip() or None,
                base_url=(
                    classifier_config.base_url
                    if classifier_config is not None
                    else None
                ),
                timeout_seconds=(
                    classifier_config.timeout_seconds
                    if classifier_config is not None
                    else AIRouterClassifierConfig().timeout_seconds
                ),
                instructions=(
                    classifier_config.instructions
                    if classifier_config is not None
                    else None
                ),
            )
        if classifier_config is not None and classifier_config.disabled:
            # Early return: turned off on purpose.
            return None, "disabled"
        try:
            if not isinstance(env_settings, _CallSettings):
                if classifier_config is None:
                    # Early return with the factory-resolved classifier.
                    return AIFactory.get_ai_classifier_client(), None
                # Early return with the configured classifier; a None engine
                # keeps the factory's resolution while the model and
                # base_url hold.
                return (
                    AIFactory.get_ai_classifier_client(
                        classifier_engine=classifier_config.engine or None,
                        model_name=classifier_config.model,
                        base_url=classifier_config.base_url,
                    ),
                    None,
                )
            # Normal return with the classifier resolved from the call's own
            # document and built with the call's own credentials.
            return (
                AIFactory._build_classifier_client(
                    env_settings=env_settings,
                    classifier_engine=(
                        (classifier_config.engine or None)
                        if classifier_config is not None
                        else None
                    ),
                    model_name=(
                        classifier_config.model
                        if classifier_config is not None
                        else None
                    ),
                    base_url=(
                        classifier_config.base_url
                        if classifier_config is not None
                        else None
                    ),
                ),
                None,
            )
        except (ValueError, AiProviderError) as exception:
            _LOGGER.warning(
                "Router classifier unavailable (%s: %s); routing to the default route.",
                type(exception).__name__,
                exception,
            )
            # Early return: no classifier, with the reason.
            return None, f"{type(exception).__name__}: {exception}"

    @staticmethod
    def _resolve_fallback_chain(
        *,
        env_settings: EnvSettings,
        fallbacks: Sequence[AIFallbackCandidate | tuple[str, str]] | None,
    ) -> list[AIFallbackCandidate]:
        """
        Resolves the fallback chain from the argument or configuration.

        Args:
            env_settings: Shared environment/settings accessor.
            fallbacks: Explicit chain, or None to read COMPLETIONS_FALLBACKS.

        Returns:
            Candidates in order; empty when no chain is configured.
        """
        if fallbacks is None:
            object_value: object = env_settings.get_setting(
                COMPLETIONS_FALLBACKS_KEY, ""
            )
            # Normal return with the parsed setting.
            return parse_fallback_candidates(
                str(object_value) if object_value is not None else ""
            )
        # Normal return with the explicit chain, tuples normalized.
        return [
            (
                item
                if isinstance(item, AIFallbackCandidate)
                else AIFallbackCandidate(
                    engine=str(item[0]).strip().lower(), model=str(item[1]).strip()
                )
            )
            for item in fallbacks
        ]

    @staticmethod
    def _resolve_requirements(
        *,
        env_settings: EnvSettings,
        require: AIConfigRequirements | dict[str, Any] | None,
    ) -> AIConfigRequirements:
        """The explicit requirements, else `completions.require`, else none."""
        if require is not None:
            # Early return with the explicit requirements.
            return parse_config_requirements(require)
        config: Any = env_settings.get_models_config()
        # Normal return with the file's requirements, or none.
        return parse_config_requirements(
            config.completions.require if isinstance(config, AIModelsConfig) else None
        )

    @staticmethod
    def _resolve_environment(env_settings: EnvSettings) -> str | None:
        """The models.json environment merged in (AI_MODELS_ENV), or None."""
        config: Any = env_settings.get_models_config()
        # Normal return with the environment, or None.
        return config.environment if isinstance(config, AIModelsConfig) else None

    @staticmethod
    def _resolve_service_name(env_settings: EnvSettings) -> str | None:
        """The models.json `service` name, or None."""
        config: Any = env_settings.get_models_config()
        # Normal return with the name, or None.
        return config.service if isinstance(config, AIModelsConfig) else None

    @staticmethod
    def _resolve_config_version(env_settings: EnvSettings) -> str | None:
        """The models.json `config_version` label, or None."""
        config: Any = env_settings.get_models_config()
        # Normal return with the label, or None.
        return config.config_version if isinstance(config, AIModelsConfig) else None

    @staticmethod
    def _resolve_thinking_label(
        *, env_settings: EnvSettings, level: AIThinkingLevel | None
    ) -> str | None:
        """The thinking level the clients will use, for the config id."""
        if level is not None:
            # Early return with the explicit level.
            return level.value
        str_configured: Any = env_settings.get_setting("COMPLETIONS_THINKING", None)
        # Normal return with the configured level, or None for the default.
        return str(str_configured).strip().lower() if str_configured else None

    @staticmethod
    def _resolve_cooldown(
        *,
        env_settings: EnvSettings,
        cooldown: AIFallbackCooldownPolicy | bool | dict[str, Any] | None,
    ) -> AIFallbackCooldownPolicy:
        """
        Resolves the rest policy for fallback and tier candidates.

        Args:
            env_settings: Shared environment/settings accessor.
            cooldown: Explicit policy, or None to read `completions.cooldown`
                from models.json.

        Returns:
            The policy; the defaults when nothing is configured.
        """
        if cooldown is not None:
            # Early return with the explicit policy.
            return parse_cooldown_policy(cooldown)
        config: Any = env_settings.get_models_config()
        object_value: Any = (
            config.completions.cooldown if isinstance(config, AIModelsConfig) else None
        )
        # Normal return with the file's policy, or the defaults.
        return parse_cooldown_policy(object_value)

    @staticmethod
    def _resolve_fallback_reasons(
        *,
        env_settings: EnvSettings,
        fallback_on: Iterable[AiFallbackReason | str] | None,
    ) -> frozenset[AiFallbackReason]:
        """
        Resolves the reasons that trigger a fallback.

        Args:
            env_settings: Shared environment/settings accessor.
            fallback_on: Explicit reasons, or None to read COMPLETIONS_FALLBACK_ON.

        Returns:
            The reason set; DEFAULT_FALLBACK_REASONS when nothing is configured.
        """
        if fallback_on is not None:
            # Normal return with the explicit reasons.
            return parse_fallback_reasons(fallback_on)
        object_value: object = env_settings.get_setting(COMPLETIONS_FALLBACK_ON_KEY, "")
        str_value: str = str(object_value).strip() if object_value is not None else ""
        if not str_value:
            # Early return with the default reasons.
            return DEFAULT_FALLBACK_REASONS
        # Normal return with the configured reasons.
        return parse_fallback_reasons(str_value)

    @staticmethod
    def _credential_kwargs(
        credentials: AICredentials | None,
        str_engine: str,
        str_capability: str,
        str_credential_id: str | None = None,
    ) -> dict[str, Any]:
        """
        The api_key and credential_id arguments for building one engine's
        client; empty for a call on the process's own credentials.

        Raises:
            AiProviderConfigurationValueError: Per-call credentials hold no
                key the engine can use. The environment's key is never used
                in its place.
        """
        dict_kwargs: dict[str, Any] = {}
        if str_credential_id is not None:
            dict_kwargs["credential_id"] = str_credential_id
        if credentials is None:
            # Early return: the engine reads the process settings.
            return dict_kwargs
        try:
            object_key: Any = credentials.require_key_for_engine(str_engine)
            # A Bedrock engine takes the caller's AWS credentials, any other
            # engine its key.
            if isinstance(object_key, AIAwsCredentials):
                dict_kwargs["aws_credentials"] = object_key
            else:
                dict_kwargs["api_key"] = object_key
        except AiProviderConfigurationError as exception:
            raise AIFactory._construction_config_error(
                exception, str_capability, str_engine
            ) from exception
        dict_kwargs["credential_id"] = credentials.credential_id
        # Normal return with the caller's key for the engine's provider.
        return dict_kwargs

    @staticmethod
    def _default_completions_model(
        env_settings: EnvSettings,
        str_engine: str,
        class_client: type[AIBaseCompletions],
    ) -> str:
        """
        The model for a completions client built without one: the configured
        model when it is this engine's, else the class default.

        The default is passed to the constructor by name. Given a blank, the
        constructor reads COMPLETIONS_MODEL_NAME itself, which may name
        another engine's model.

        Raises:
            AiModelRequiredError: No model is configured for this engine and
                it has no default.
        """
        str_model: str = AIFactory._configured_model(
            env_settings=env_settings,
            str_engine=str_engine,
            str_engine_key=COMPLETIONS_ENGINE_KEY,
            str_model_key=COMPLETIONS_MODEL_NAME_KEY,
        ) or str(getattr(class_client, "DEFAULT_COMPLETIONS_MODEL", "") or "")
        if not str_model:
            # Raised here, whatever is configured: given a blank, the
            # constructor would read the process's COMPLETIONS_MODEL_NAME even
            # when the call came with its own config.
            str_reason: str = (
                "the configured completions.model belongs to another engine"
                if env_settings.get_setting(COMPLETIONS_MODEL_NAME_KEY, "")
                else "no completions.model is configured"
            )
            raise AiModelRequiredError(
                f"Engine {str_engine!r} needs a model: it has no default, and "
                f"{str_reason}. Pass model_name."
            )
        # Normal return with the engine's model.
        return str_model

    @staticmethod
    def _build_completions_client(
        str_engine: str,
        str_model_name: str,
        base_url: str | None,
        *,
        api_key: str | None = None,
        aws_credentials: AIAwsCredentials | None = None,
        credential_id: str | None = None,
        env_settings: EnvSettings | None = None,
    ) -> AIBaseCompletions:
        """
        Builds one completions engine client.

        Args:
            str_engine: Normalized engine token.
            str_model_name: Model name; blank means the configured model when
                it is this engine's, else the engine default.
            base_url: Optional API base-URL override.
            api_key: Optional per-call provider key; the engine then reads
                no key from the settings.
            aws_credentials: Optional per-call AWS credentials for a Bedrock
                engine, in place of the AWS credential chain.
            credential_id: Non-secret label of the per-call credentials,
                recorded on the client.
            env_settings: Settings for the call; the process's when omitted.

        Returns:
            Concrete AIBaseCompletions implementation for the engine.

        Raises:
            AiModelRequiredError: No model was named, none is configured for
                this engine, and it has no default.
        """
        try:
            # Resolve provider metadata first so engine-to-module mapping is centralized
            # in the registry and does not require hardcoded imports in the factory.
            ai_provider_spec: AiProviderSpec = AIFactory._lookup_provider_spec(
                AI_PROVIDER_CAPABILITY_COMPLETIONS, str_engine
            )
            # Lazy-load and validate the provider class at runtime. This is the core
            # refactor behavior that keeps optional SDK imports out of package import-time
            # while still enforcing the AIBaseCompletions interface contract.
            class_completions_client: type[AIBaseCompletions] = load_ai_provider_class(
                ai_provider_spec,
                AIBaseCompletions,
            )
            if not str_model_name:
                str_model_name = AIFactory._default_completions_model(
                    env_settings if env_settings is not None else EnvSettings(),
                    str_engine,
                    class_completions_client,
                )
            # Instantiate the resolved class only after lazy-load validation succeeds.
            dict_client_kwargs: dict[str, Any] = {"model": str_model_name}
            if base_url is not None:
                AIFactory._require_base_url_override_support(
                    str_engine=str_engine,
                    frozenset_supported=(
                        FROZENSET_BASE_URL_OVERRIDE_COMPLETIONS_ENGINES
                    ),
                )
                dict_client_kwargs["base_url"] = base_url
            if api_key is not None:
                if credential_provider_for_engine(str_engine) is None:
                    # Such an engine would ignore the key and authenticate
                    # with the process's own credentials.
                    raise AiProviderConfigurationError(
                        f"Engine {str_engine!r} does not take a per-call API key."
                    )
                dict_client_kwargs["api_key"] = api_key
            if aws_credentials is not None:
                dict_client_kwargs["aws_credentials"] = aws_credentials
            completions_client: AIBaseCompletions = class_completions_client(
                **dict_client_kwargs
            )
            if credential_id is not None:
                completions_client.credential_id = credential_id
            # Normal return with the configured completions provider client.
            return completions_client
        except AiProviderConfigurationError as exception:
            raise AIFactory._construction_config_error(
                exception, AI_PROVIDER_CAPABILITY_COMPLETIONS, str_engine
            ) from exception
        except AiProviderDependencyUnavailableError as exception:
            _LOGGER.warning(str(exception))
            raise
        except AiProviderRuntimeError:
            raise

    @staticmethod
    def _require_base_url_override_support(
        *,
        str_engine: str,
        frozenset_supported: frozenset[str],
    ) -> None:
        """
        Rejects a base-URL override for engines whose SDK cannot honor it.

        Args:
            str_engine: Resolved engine selector token.
            frozenset_supported: Engines whose SDK accepts a base URL.

        Raises:
            AiProviderCapabilityUnsupportedError: When the engine cannot
                honor a base-URL override.
        """
        if str_engine in frozenset_supported:
            # Normal return because this engine honors the override.
            return None
        raise AiProviderCapabilityUnsupportedError(
            f"Engine {str_engine!r} does not support a base-URL override. "
            f"Supported engines: {', '.join(sorted(frozenset_supported))}."
        )

    @staticmethod
    def _resolve_call(
        config: AIModelsConfig | Mapping[str, Any] | str | None,
        api_keys: Mapping[str, Any] | None,
        credential_id: str | None,
    ) -> tuple[AICredentials | None, EnvSettings, str | None]:
        """
        Resolves one factory call's credentials, settings, and credential_id,
        as get_ai_completions_client does.

        Returns:
            The per-call credentials or None, the settings the factory reads
            for this call, and the validated credential_id or None.
        """
        credentials: AICredentials | None = resolve_credentials(api_keys, credential_id)
        document: AIModelsConfig | None = (
            parse_models_document(config) if config is not None else None
        )
        str_credential_id: str | None = (
            credentials.credential_id
            if credentials is not None
            else (validate_credential_id(credential_id) if credential_id else None)
        )
        env_settings: EnvSettings = (
            EnvSettings()
            if document is None and credentials is None
            else _CallSettings.for_call(document, credentials)
        )
        # Normal return with the call's resolution.
        return credentials, env_settings, str_credential_id

    @staticmethod
    def _key_kwargs(
        credentials: AICredentials | None, str_engine: str, str_capability: str
    ) -> dict[str, Any]:
        """
        The `api_key` argument for one engine's constructor; empty on the
        process's own credentials.

        Raises:
            AiProviderConfigurationValueError: The credentials hold no key
                the engine can use, or the engine takes no per-call key. The
                environment's key is never used in its place.
        """
        dict_kwargs: dict[str, Any] = AIFactory._credential_kwargs(
            credentials, str_engine, str_capability
        )
        dict_kwargs.pop("credential_id", None)
        # Normal return with the key argument, if any.
        return dict_kwargs

    @staticmethod
    def _finish_capability_client(
        client: Any,
        *,
        env_settings: EnvSettings,
        str_capability: str,
        str_engine: str,
        str_model: str,
        dict_identity_extra: dict[str, Any] | None = None,
        credentials: AICredentials | None = None,
        str_credential_id: str | None = None,
        str_setting_path: str | None = None,
    ) -> None:
        """
        Checks a freshly built embeddings, images, or videos client's model
        against the policy when the call named none, and with the call's
        credentials, stamps the configuration identity on it,
        and records the credential_id that keeps its cache entries apart.
        """
        if str_credential_id is not None:
            client.credential_id = str_credential_id
        if not str_model:
            AIFactory._require_default_allowed(
                client,
                policy=AIFactory._model_policy(env_settings),
                str_engine=str_engine,
                str_what=f"{str_capability} model",
            )
        AIFactory._check_capability_model(
            env_settings=env_settings,
            str_capability=str_capability,
            str_engine=str_engine,
            str_model=str_model,
            credentials=credentials,
            str_setting_path=str_setting_path,
        )
        AIFactory._stamp_capability_identity(
            client,
            env_settings=env_settings,
            str_capability=str_capability,
            str_engine=str_engine,
            str_model=str_model,
            dict_identity_extra=dict_identity_extra,
        )
        # Normal return after the check and the stamp.
        return None

    @staticmethod
    def _check_capability_model(
        *,
        env_settings: EnvSettings,
        str_capability: str,
        str_engine: str,
        str_model: str,
        credentials: AICredentials | None = None,
        base_url: str | None = None,
        str_setting_path: str | None = None,
    ) -> None:
        """
        Verifies the configured model of an embeddings, images, videos, or
        voice client, as the completions check verifies its primary.

        `base_url` is the address the client calls, so the provider's key
        goes nowhere else; None lets the probe resolve its own.

        The probe is the completions engine's for the same provider (OpenAI,
        Gemini, Bedrock), memoized the same way. An engine without a probe
        (Voyage) or the engine's default model is not checked. model_check
        mode "off" skips the check; in every other mode a missing or
        unreachable model raises, since a single configured model has no
        fallback to prune to.

        Raises:
            ValueError: The provider says the model does not exist.
            AiModelUnreachableError: The model cannot be reached (no
                credentials, rejected credentials, extra not installed).
        """
        str_mode: str = resolve_model_check_mode(
            env_settings.get_setting(AI_MODEL_CHECK_KEY, "")
        )
        str_probe_engine: str | None = DICT_PROBE_ENGINE_BY_CAPABILITY_ENGINE.get(
            str_engine
        )
        if (
            str_mode == MODEL_CHECK_MODE_OFF
            or not str_model
            or str_probe_engine is None
            or AiModelChecker.probe_for(str_probe_engine) is None
        ):
            # Early return: nothing to check, or the check is off.
            return None
        raw_timeout: object = env_settings.get_setting(
            AI_MODEL_CHECK_TIMEOUT_SECONDS_KEY, ""
        )
        checker: AiModelChecker = (
            AiModelChecker(float_timeout_seconds=float(str(raw_timeout)))
            if str(raw_timeout or "").strip()
            else AiModelChecker()
        )
        # A per-call check probes with the caller's key and is memoized under
        # its credential_id.
        result: AiModelCheckResult = checker.check(
            AIFallbackCandidate(
                engine=str_probe_engine, model=str_model, base_url=base_url
            ),
            credentials,
        )
        str_setting: str = str_setting_path or DICT_MODEL_SETTING_BY_CAPABILITY.get(
            str_capability, f"{str_capability}.model"
        )
        str_label: str = model_label(str_engine, str_model)
        if result.status is AiModelCheckStatus.MISSING:
            raise ValueError(
                f"The configured {str_capability} model {str_label} is not "
                f"available ({result.detail}). Fix {str_setting} in models.json."
            )
        if result.status is AiModelCheckStatus.UNREACHABLE:
            raise AiModelUnreachableError(
                f"The configured {str_capability} model {str_label} cannot be "
                f"reached ({result.detail}). Fix its credentials or extra, or "
                f"{str_setting} in models.json.",
                engine=str_engine,
                model=str_model,
                detail=result.detail,
            )
        # Normal return: the model is available or cannot be verified.
        return None

    @staticmethod
    def _stamp_capability_identity(
        client: Any,
        *,
        env_settings: EnvSettings,
        str_capability: str,
        str_engine: str,
        str_model: str,
        dict_identity_extra: dict[str, Any] | None = None,
    ) -> None:
        """
        Records the configuration that built a non-completions client, so its
        calls and request cost reports carry `config_id`, `config_version`,
        and `service` like completions calls do.
        """
        setter: Any = getattr(client, "set_config_identity", None)
        if not callable(setter):
            # Early return: a registry-loaded class outside the base types.
            return None
        str_config_id: str = compute_config_id(
            {
                "capability": str_capability,
                "engine": str_engine,
                "model": str_model,
                **(dict_identity_extra or {}),
            }
        )
        setter(
            str_config_id,
            AIFactory._resolve_config_version(env_settings),
            AIFactory._resolve_service_name(env_settings),
            environment=AIFactory._resolve_environment(env_settings),
        )
        # Normal return after stamping.
        return None

    @staticmethod
    def get_ai_embedding_client(
        embedding_engine: str | None = None,
        model_name: str | None = None,
        *,
        config: AIModelsConfig | Mapping[str, Any] | str | None = None,
        api_keys: Mapping[str, Any] | None = None,
        credential_id: str | None = None,
        setup: str | None = None,
    ) -> AIBaseEmbeddings:
        """
        Instantiates the configured embeddings client.

        Args:
            embedding_engine: Optional engine override; falls back to environment config.
            model_name: Optional model override; falls back to the configured
                model, or to the engine's default when the engine argument
                names another engine than the configured one.
            setup: Optional name of an `embeddings.setups` entry in
                models.json. The setup supplies engine, model, dimensions and
                task_type; the EMBEDDING_* environment overrides do not apply
                to it, and `embedding_engine` / `model_name` still win over
                its engine and model. None uses the default `embeddings`
                block. An unknown name raises ValueError. The same policy and
                model checks run for a named setup as for the default, and
                there is no fallback from one setup to another.
            config: Optional models document for this call alone, as on
                get_ai_completions_client.
            api_keys: Optional provider keys for this call alone; requires
                `credential_id`. See ai_credentials.py.
            credential_id: Non-secret label for the keys; cached answers are
                kept per credential_id.

        Returns:
            Concrete AIBaseEmbeddings implementation for the requested engine.
            Raises ValueError for unsupported engines and RuntimeError-derived
            provider exceptions for dependency/runtime loading failures.
        """
        credentials, env_settings, str_credential_id = AIFactory._resolve_call(
            config, api_keys, credential_id
        )
        named_setup: AIEmbeddingsSetup | None = (
            AIFactory._named_embedding_setup(env_settings, setup)
            if setup is not None
            else None
        )
        str_engine: str
        str_model_name: str
        if named_setup is None:
            str_engine = AIFactory._resolve_required_engine(
                env_settings=env_settings,
                str_engine_key=EMBEDDING_ENGINE_KEY,
                str_engine_override=embedding_engine,
            )
            if not model_name:
                str_model_name = AIFactory._configured_model(
                    env_settings=env_settings,
                    str_engine=str_engine,
                    str_engine_key=EMBEDDING_ENGINE_KEY,
                    str_model_key=EMBEDDING_MODEL_NAME_KEY,
                )
            else:
                str_model_name = model_name
        else:
            str_setup_engine: str = named_setup.engine.strip().lower()
            str_engine = (
                embedding_engine.strip().lower()
                if embedding_engine is not None and embedding_engine.strip()
                else str_setup_engine
            )
            if model_name:
                str_model_name = model_name
            elif AIFactory._engines_share_models(str_engine, str_setup_engine):
                str_model_name = (named_setup.model or "").strip()
            else:
                # The setup's model belongs to its own engine.
                str_model_name = ""

        AIFactory._require_allowed(
            AIFactory._model_policy(env_settings),
            str_engine,
            str_model_name,
            "embeddings model",
        )
        raw_embedding_dimensions: str | int | None = (
            env_settings.get_setting(
                EMBEDDING_DIMENSIONS_KEY, DEFAULT_EMBEDDING_DIMENSIONS
            )
            if named_setup is None
            else named_setup.dimensions
        )
        int_dimensions: int = (
            0
            if raw_embedding_dimensions in (None, "")
            else int(raw_embedding_dimensions)
        )
        # This call's task type. Engines that take one get it explicitly, an
        # empty string included, so a per-call config never falls back to
        # process-wide settings.
        str_task_type: str = str(
            env_settings.get_setting(EMBEDDING_TASK_TYPE_KEY, "") or ""
            if named_setup is None
            else named_setup.task_type or ""
        ).strip()

        try:
            # Resolve provider metadata first so engine-to-module mapping is centralized
            # in the registry and does not require hardcoded imports in the factory.
            ai_provider_spec: AiProviderSpec = AIFactory._lookup_provider_spec(
                AI_PROVIDER_CAPABILITY_EMBEDDINGS, str_engine
            )
            # Lazy-load and validate the provider class at runtime. This is the core
            # refactor behavior that keeps optional SDK imports out of package import-time
            # while still enforcing the AIBaseEmbeddings interface contract.
            class_embeddings_client: type[AIBaseEmbeddings] = load_ai_provider_class(
                ai_provider_spec,
                AIBaseEmbeddings,
            )
            dict_task_type: dict[str, str] = (
                {"task_type": str_task_type}
                if "task_type" in inspect.signature(class_embeddings_client).parameters
                else {}
            )
            # Instantiate the resolved class only after lazy-load validation succeeds.
            embeddings_client: AIBaseEmbeddings = class_embeddings_client(
                # The default by name: given a blank, some engines read
                # EMBEDDING_MODEL_NAME, which may be another engine's model.
                model=str_model_name
                or getattr(class_embeddings_client, "DEFAULT_EMBEDDING_MODEL", ""),
                dimensions=int_dimensions,
                **dict_task_type,
                **AIFactory._key_kwargs(
                    credentials, str_engine, AI_PROVIDER_CAPABILITY_EMBEDDINGS
                ),
            )
        except AiProviderConfigurationError as exception:
            raise AIFactory._construction_config_error(
                exception, AI_PROVIDER_CAPABILITY_EMBEDDINGS, str_engine
            ) from exception
        except AiProviderDependencyUnavailableError as exception:
            _LOGGER.warning(str(exception))
            raise
        except AiProviderRuntimeError:
            raise
        AIFactory._finish_capability_client(
            embeddings_client,
            env_settings=env_settings,
            str_capability=AI_PROVIDER_CAPABILITY_EMBEDDINGS,
            str_engine=str_engine,
            str_model=str_model_name,
            dict_identity_extra={"dimensions": int_dimensions},
            credentials=credentials,
            str_credential_id=str_credential_id,
            str_setting_path=(
                f"embeddings.setups.{setup}.model" if named_setup is not None else None
            ),
        )
        # Normal return with configured embeddings provider client.
        return embeddings_client

    @staticmethod
    def _named_embedding_setup(
        env_settings: EnvSettings, str_setup: str
    ) -> AIEmbeddingsSetup:
        """
        The `embeddings.setups` entry a call named.

        Args:
            env_settings: Settings accessor for the call, which holds the
                call's models document when it was given one.
            str_setup: The setup name.

        Returns:
            The setup.

        Raises:
            ValueError: There is no models config, or it has no setup by
                that name. The message lists the names it has.
        """
        config: AIModelsConfig | None = env_settings.get_models_config()
        dict_setups: dict[str, AIEmbeddingsSetup] = (
            (config.embeddings.setups or {}) if config is not None else {}
        )
        setup: AIEmbeddingsSetup | None = dict_setups.get(str_setup)
        if setup is None:
            raise ValueError(
                f"Embeddings setup {str_setup!r} is not defined in "
                "embeddings.setups in models.json; defined: "
                f"{sorted(dict_setups) or 'none'}."
            )
        # Normal return with the named setup.
        return setup

    @staticmethod
    def list_completion_models(client: AIBaseCompletions) -> list[str]:
        """
        Returns all completion model names supported by the given client.

        Args:
            client: Concrete AIBaseCompletions implementation instance.

        Returns:
            list of supported completion model identifiers.
            Raises TypeError when the object is not an AIBaseCompletions instance.
        """
        if not isinstance(client, AIBaseCompletions):
            raise TypeError(f"Expected AIBaseCompletions, got {type(client).__name__}")
        # Normal return with provider model name collection.
        return client.list_model_names

    @staticmethod
    def _resolve_classifier_engine(
        *, env_settings: EnvSettings, str_engine_override: str | None
    ) -> str:
        """
        Resolves the classification engine: argument, CLASSIFIER_ENGINE, then
        the Decisions API when an OpenAI key is present.

        Args:
            env_settings: Loaded settings.
            str_engine_override: Explicit engine from the caller, if any.

        Returns:
            Normalized engine token.

        Raises:
            ValueError: Nothing names an engine and no OpenAI key is set.
        """
        if str_engine_override is not None and str_engine_override.strip():
            # Early return with the caller's choice.
            return str_engine_override.strip().lower()
        str_configured: str = (
            str(env_settings.get_setting(CLASSIFIER_ENGINE_KEY, "") or "")
            .strip()
            .lower()
        )
        if str_configured:
            # Early return with the configured engine.
            return str_configured
        if str(env_settings.get_setting(OPENAI_API_KEY_SETTING, "") or "").strip():
            _LOGGER.info(
                "%s is unset; using %s because %s is set.",
                CLASSIFIER_ENGINE_KEY,
                DEFAULT_CLASSIFIER_ENGINE_WITH_OPENAI_KEY,
                OPENAI_API_KEY_SETTING,
            )
            # Early return with the key-backed default.
            return DEFAULT_CLASSIFIER_ENGINE_WITH_OPENAI_KEY
        raise ValueError(
            "classifier.engine in models.json must be configured explicitly, or set "
            f"{OPENAI_API_KEY_SETTING} to use the default "
            f"{DEFAULT_CLASSIFIER_ENGINE_WITH_OPENAI_KEY} classifier."
        )

    @staticmethod
    def get_ai_classifier_client(
        classifier_engine: str | None = None,
        model_name: str | None = None,
        base_url: str | None = None,
        *,
        config: AIModelsConfig | Mapping[str, Any] | str | None = None,
        api_keys: Mapping[str, Any] | None = None,
        credential_id: str | None = None,
    ) -> AIBaseClassifier:
        """
        Builds a classification client.

        Args:
            classifier_engine: Engine token override; defaults to CLASSIFIER_ENGINE,
                then to openai-decisions when OPENAI_API_KEY is set. Tokens named
                after a completions engine (openai, claude, google-gemini, ...)
                classify through that engine's structured output.
            model_name: Model override; defaults to CLASSIFIER_MODEL_NAME, then
                COMPLETIONS_MODEL_NAME, then the engine's own default. A
                configured model is used only with its configured engine.
            base_url: Optional API base-URL override for engines that accept one.
            config: Optional models document for this call alone; its
                `classifier` section stands in for the process's. See
                get_ai_completions_client.
            api_keys: Optional provider keys for this call alone; the
                classifier then reads no key from the environment. Needs
                `credential_id`. See ai_credentials.py.
            credential_id: Non-secret label for the keys.

        Returns:
            Concrete AIBaseClassifier implementation for the engine.

        Raises:
            ValueError: No engine was configured and no OpenAI key is set, or
                the registry has no classification spec for the token.
        """
        credentials: AICredentials | None = resolve_credentials(api_keys, credential_id)
        document: AIModelsConfig | None = (
            parse_models_document(config) if config is not None else None
        )
        env_settings: EnvSettings = (
            EnvSettings()
            if document is None and credentials is None
            else _CallSettings.for_call(document, credentials)
        )
        # Normal return with the client built from the call's settings.
        return AIFactory._build_classifier_client(
            env_settings=env_settings,
            classifier_engine=classifier_engine,
            model_name=model_name,
            base_url=base_url,
        )

    @staticmethod
    def _build_classifier_client(
        *,
        env_settings: EnvSettings,
        classifier_engine: str | None,
        model_name: str | None,
        base_url: str | None,
    ) -> AIBaseClassifier:
        """
        Builds a classification client from one call's settings, which carry
        the call's models document and credentials when it was given any.
        """
        document, credentials = _call_scope(env_settings)
        str_engine: str = AIFactory._resolve_classifier_engine(
            env_settings=env_settings, str_engine_override=classifier_engine
        )
        str_model_name: str = (
            model_name
            if model_name is not None
            else AIFactory._configured_model(
                env_settings=env_settings,
                str_engine=str_engine,
                str_engine_key=CLASSIFIER_ENGINE_KEY,
                str_model_key=CLASSIFIER_MODEL_NAME_KEY,
            )
        )
        # Resolved before the build so a missing key reads as what it is:
        # `api_key`, or `aws_credentials` for a Bedrock engine.
        dict_key_kwargs: dict[str, Any] = (
            AIFactory._key_kwargs(
                credentials, str_engine, AI_PROVIDER_CAPABILITY_CLASSIFICATION
            )
            if credentials is not None
            else {}
        )
        try:
            ai_provider_spec: AiProviderSpec = AIFactory._lookup_provider_spec(
                AI_PROVIDER_CAPABILITY_CLASSIFICATION, str_engine
            )
            class_classifier_client: type[AIBaseClassifier] = load_ai_provider_class(
                ai_provider_spec,
                AIBaseClassifier,
            )
            dict_client_kwargs: dict[str, Any] = {
                "model": str_model_name.strip() or None,
                "engine": str_engine,
            }
            if base_url is not None:
                dict_client_kwargs["base_url"] = base_url
            if credentials is not None:
                dict_client_kwargs.update(dict_key_kwargs)
                if _accepts_argument(class_classifier_client, "credential_id"):
                    dict_client_kwargs["credential_id"] = credentials.credential_id
            if (
                document is not None
                and document.classifier.thinking
                and _accepts_argument(class_classifier_client, "thinking")
            ):
                # The classifier otherwise reads its level from the process.
                dict_client_kwargs["thinking"] = document.classifier.thinking
            if document is not None and _accepts_argument(
                class_classifier_client, "env_settings"
            ):
                # So a model or level the document leaves unset is never
                # answered by the process's settings.
                dict_client_kwargs["env_settings"] = env_settings
            classifier_client: AIBaseClassifier = class_classifier_client(
                **dict_client_kwargs
            )
            if credentials is not None:
                classifier_client.credential_id = credentials.credential_id
            AIFactory._stamp_capability_identity(
                classifier_client,
                env_settings=env_settings,
                str_capability=AI_PROVIDER_CAPABILITY_CLASSIFICATION,
                str_engine=str_engine,
                str_model=str(dict_client_kwargs.get("model") or ""),
            )
            # Normal return with the configured classification client.
            return classifier_client
        except AiProviderConfigurationError as exception:
            raise AIFactory._construction_config_error(
                exception, AI_PROVIDER_CAPABILITY_CLASSIFICATION, str_engine
            ) from exception
        except AiProviderDependencyUnavailableError as exception:
            _LOGGER.warning(str(exception))
            raise
        except AiProviderRuntimeError:
            raise

    @staticmethod
    def get_ai_images_client(
        image_model: str | None = None,
        *,
        config: AIModelsConfig | Mapping[str, Any] | str | None = None,
        api_keys: Mapping[str, Any] | None = None,
        credential_id: str | None = None,
    ) -> AIBaseImages:
        """
        Instantiates the configured image-generation client.

        Args:
            image_model: Optional model override; falls back to environment config.
            config: Optional models document for this call alone.
            api_keys: Optional provider keys for this call alone; requires
                `credential_id`. See ai_credentials.py.
            credential_id: Non-secret label for the keys.

        Returns:
            Concrete AIBaseImages implementation for the requested image engine.
            Raises ValueError for unsupported engines and RuntimeError-derived
            provider exceptions for dependency/runtime loading failures.
        """
        credentials, env_settings, str_credential_id = AIFactory._resolve_call(
            config, api_keys, credential_id
        )
        str_image_engine: str = AIFactory._resolve_required_engine(
            env_settings=env_settings,
            str_engine_key=IMAGE_ENGINE_KEY,
        )

        str_image_model_name: str | None
        if image_model is None:
            raw_image_model_name: str | None = env_settings.get_setting(
                IMAGE_MODEL_NAME_KEY, None
            )
            if raw_image_model_name is None or raw_image_model_name.strip() == "":
                str_image_model_name = None
            else:
                str_image_model_name = raw_image_model_name
        else:
            str_image_model_name = image_model
        AIFactory._require_allowed(
            AIFactory._model_policy(env_settings),
            str_image_engine,
            str_image_model_name or "",
            "image model",
        )
        try:
            # Resolve provider metadata first so engine-to-module mapping is centralized
            # in the registry and does not require hardcoded imports in the factory.
            ai_provider_spec: AiProviderSpec = AIFactory._lookup_provider_spec(
                AI_PROVIDER_CAPABILITY_IMAGES, str_image_engine
            )
            # Lazy-load and validate the provider class at runtime. This is the core
            # refactor behavior that keeps optional SDK imports out of package import-time
            # while still enforcing the AIBaseImages interface contract.
            class_ai_images_client: type[AIBaseImages] = load_ai_provider_class(
                ai_provider_spec,
                AIBaseImages,
            )
            # Instantiate the resolved class only after lazy-load validation succeeds.
            images_client: AIBaseImages = class_ai_images_client(
                model=str_image_model_name,
                **AIFactory._key_kwargs(
                    credentials, str_image_engine, AI_PROVIDER_CAPABILITY_IMAGES
                ),
            )
        except AiProviderConfigurationError as exception:
            raise AIFactory._construction_config_error(
                exception, AI_PROVIDER_CAPABILITY_IMAGES, str_image_engine
            ) from exception
        except AiProviderDependencyUnavailableError as exception:
            _LOGGER.warning(str(exception))
            raise
        except AiProviderRuntimeError:
            raise
        AIFactory._finish_capability_client(
            images_client,
            env_settings=env_settings,
            str_capability=AI_PROVIDER_CAPABILITY_IMAGES,
            str_engine=str_image_engine,
            str_model=str_image_model_name or "",
            credentials=credentials,
            str_credential_id=str_credential_id,
        )
        # Normal return with configured images provider client.
        return images_client

    @staticmethod
    def get_ai_video_client(
        model_name: str | None = None,
        video_engine: str | None = None,
        *,
        config: AIModelsConfig | Mapping[str, Any] | str | None = None,
        api_keys: Mapping[str, Any] | None = None,
        credential_id: str | None = None,
    ) -> AIBaseVideos:
        """
        Instantiates the configured video-generation client.

        Args:
            model_name: Optional model override; falls back to the configured
                model, or to the engine's default when the engine argument
                names another engine than the configured one.
            video_engine: Optional engine override; falls back to environment config.
            config: Optional models document for this call alone.
            api_keys: Optional provider keys for this call alone; requires
                `credential_id`. See ai_credentials.py.
            credential_id: Non-secret label for the keys.

        Returns:
            Concrete AIBaseVideos implementation for the requested video engine.
        """
        credentials, env_settings, str_credential_id = AIFactory._resolve_call(
            config, api_keys, credential_id
        )
        str_video_engine: str = AIFactory._resolve_required_engine(
            env_settings=env_settings,
            str_engine_key=VIDEO_ENGINE_KEY,
            str_engine_override=video_engine,
        )

        str_model_name: str | None
        if not model_name:
            str_model_name = (
                AIFactory._configured_model(
                    env_settings=env_settings,
                    str_engine=str_video_engine,
                    str_engine_key=VIDEO_ENGINE_KEY,
                    str_model_key=VIDEO_MODEL_NAME_KEY,
                )
                or None
            )
        else:
            str_model_name = model_name
        AIFactory._require_allowed(
            AIFactory._model_policy(env_settings),
            str_video_engine,
            str_model_name or "",
            "video model",
        )
        try:
            ai_provider_spec: AiProviderSpec = AIFactory._lookup_provider_spec(
                AI_PROVIDER_CAPABILITY_VIDEOS,
                str_video_engine,
            )
            class_ai_video_client: type[AIBaseVideos] = load_ai_provider_class(
                ai_provider_spec,
                AIBaseVideos,
            )
            video_client: AIBaseVideos = class_ai_video_client(
                # The default by name: given None, the engines read
                # VIDEO_MODEL_NAME, which may be another engine's model.
                model=str_model_name
                or getattr(class_ai_video_client, "DEFAULT_VIDEO_MODEL", None),
                **AIFactory._key_kwargs(
                    credentials, str_video_engine, AI_PROVIDER_CAPABILITY_VIDEOS
                ),
            )
        except AiProviderConfigurationError as exception:
            raise AIFactory._construction_config_error(
                exception, AI_PROVIDER_CAPABILITY_VIDEOS, str_video_engine
            ) from exception
        except AiProviderDependencyUnavailableError as exception:
            _LOGGER.warning(str(exception))
            raise
        except AiProviderRuntimeError:
            raise
        AIFactory._finish_capability_client(
            video_client,
            env_settings=env_settings,
            str_capability=AI_PROVIDER_CAPABILITY_VIDEOS,
            str_engine=str_video_engine,
            str_model=str_model_name or "",
            credentials=credentials,
            str_credential_id=str_credential_id,
        )
        # Normal return with configured video provider client.
        return video_client

    @staticmethod
    def get_ai_speech_to_speech_client(
        model_name: str | None = None,
        speech_to_speech_engine: str | None = None,
        *,
        config: AIModelsConfig | Mapping[str, Any] | str | None = None,
        api_keys: Mapping[str, Any] | None = None,
        credential_id: str | None = None,
    ) -> AIBaseSpeechToSpeech:
        """
        Instantiates the configured speech-to-speech client, which opens
        live spoken conversations with one model.

        Args:
            model_name: Optional model override; falls back to
                `speech_to_speech.model` (SPEECH_TO_SPEECH_MODEL_NAME) when
                `speech_to_speech_engine` does not name another engine, then
                the engine's default model.
            speech_to_speech_engine: Optional engine override; falls back to
                `speech_to_speech.engine` (SPEECH_TO_SPEECH_ENGINE):
                `nova-sonic` (Amazon Nova Sonic on Bedrock) or
                `openai-realtime` (OpenAI Realtime).
            config: Optional models document for this call alone.
            api_keys: Optional provider keys for this call alone; requires
                `credential_id`. A Bedrock engine takes the `aws` entry.
            credential_id: Non-secret label for the keys.

        Returns:
            Concrete AIBaseSpeechToSpeech for the requested engine.

        Raises:
            ValueError: No engine is configured, or the engine is unknown.
            AiModelDeniedError: models.json allow/deny refuses the model.
            AiProviderDependencyUnavailableError: The engine's extra
                (`bedrock_speech` or `openai_speech`) is not installed.
        """
        credentials, env_settings, str_credential_id = AIFactory._resolve_call(
            config, api_keys, credential_id
        )
        str_engine: str = AIFactory._resolve_required_engine(
            env_settings=env_settings,
            str_engine_key=SPEECH_TO_SPEECH_ENGINE_KEY,
            str_engine_override=speech_to_speech_engine,
        )
        str_model_name: str | None = model_name
        if str_model_name is None:
            str_model_name = (
                AIFactory._configured_model(
                    env_settings=env_settings,
                    str_engine=str_engine,
                    str_engine_key=SPEECH_TO_SPEECH_ENGINE_KEY,
                    str_model_key=SPEECH_TO_SPEECH_MODEL_NAME_KEY,
                )
                or None
            )
        AIFactory._require_allowed(
            AIFactory._model_policy(env_settings),
            str_engine,
            str_model_name or "",
            "speech-to-speech model",
        )
        try:
            ai_provider_spec: AiProviderSpec = AIFactory._lookup_provider_spec(
                AI_PROVIDER_CAPABILITY_SPEECH_TO_SPEECH,
                str_engine,
            )
            class_client: type[AIBaseSpeechToSpeech] = load_ai_provider_class(
                ai_provider_spec,
                AIBaseSpeechToSpeech,
            )
            client: AIBaseSpeechToSpeech = class_client(
                model=str_model_name,
                **AIFactory._key_kwargs(
                    credentials, str_engine, AI_PROVIDER_CAPABILITY_SPEECH_TO_SPEECH
                ),
            )
        except AiProviderConfigurationError as exception:
            raise AIFactory._construction_config_error(
                exception, AI_PROVIDER_CAPABILITY_SPEECH_TO_SPEECH, str_engine
            ) from exception
        except AiProviderDependencyUnavailableError as exception:
            _LOGGER.warning(str(exception))
            raise
        except AiProviderRuntimeError:
            raise
        AIFactory._finish_capability_client(
            client,
            env_settings=env_settings,
            str_capability=AI_PROVIDER_CAPABILITY_SPEECH_TO_SPEECH,
            str_engine=str_engine,
            # Like images and videos: an engine's default model is not checked.
            str_model=str_model_name or "",
            credentials=credentials,
            str_credential_id=str_credential_id,
        )
        # Normal return with the configured speech-to-speech client.
        return client

    @staticmethod
    def get_ai_voice_client(
        voice_engine: str | None = None,
        base_url: str | None = None,
        retry_policy: str | None = None,
        *,
        model_name: str | None = None,
        config: AIModelsConfig | Mapping[str, Any] | str | None = None,
        api_keys: Mapping[str, Any] | None = None,
        credential_id: str | None = None,
    ) -> AIVoiceBase:
        """
        Instantiates the configured voice (text-to-speech) client.

        Delegates to AIVoiceFactory, which owns voice provider construction, so
        every capability is reachable from the same factory.

        Args:
            voice_engine: Optional engine override; falls back to AI_VOICE_ENGINE config.
            base_url: Optional API base-URL override for engines whose SDK accepts one.
            retry_policy: Optional retry policy for engines whose SDK accepts one.
            model_name: Optional speech model, one of the engine's
                `list_models_capabilities`; falls back to `voice.model` when
                the engine is the configured one, then the engine's default.
            config: Optional models document for this call alone. Its
                `voice` engine and model, allow/deny rules and model check
                stand in for the process's.
            api_keys: Optional provider keys for this call alone; requires
                `credential_id`. See ai_credentials.py.
            credential_id: Non-secret label for the keys.

        Returns:
            Concrete AIVoiceBase implementation for the requested voice engine.

        Raises:
            ValueError: No engine is configured, or the engine is unknown.
            AiProviderConfigurationError: The engine has no model named
                `model_name`, or it is retired. The same problem in the
                configuration raises AiProviderConfigurationValueError.
            AiModelDeniedError: models.json allow/deny refuses the model.
                The engine's default is refused by the deny list alone; one
                missing from the allow list logs a warning.
            AiProviderCapabilityUnsupportedError: The engine cannot take an
                argument, such as `model_name` on azure.
        """
        credentials, env_settings, str_credential_id = AIFactory._resolve_call(
            config, api_keys, credential_id
        )
        str_voice_engine: str = AIFactory._resolve_required_engine(
            env_settings=env_settings,
            str_engine_key=AI_VOICE_ENGINE_ENV_KEY,
            str_engine_override=voice_engine,
        )

        str_named_model: str = (model_name or "").strip()
        str_model_name: str = str_named_model or configured_voice_model(
            env_settings, str_voice_engine
        )
        policy: AIModelPolicy = AIFactory._model_policy(env_settings)
        # Voice ignored both lists before 4.13.0, and models_sample.json
        # allowed no voice engine. A call that names no model therefore keeps
        # working when only the allow list is in its way.
        policy_default: AIModelPolicy = AIModelPolicy(deny=policy.deny)
        AIFactory._require_allowed(
            policy if str_model_name else policy_default,
            str_voice_engine,
            str_model_name,
            "voice model",
        )

        # AIVoiceFactory owns the per-engine support check, since it is the
        # layer that accepts and forwards these arguments.
        dict_provider_kwargs: dict[str, Any] = AIFactory._key_kwargs(
            credentials, str_voice_engine, AI_PROVIDER_CAPABILITY_VOICE
        )
        if base_url is not None:
            dict_provider_kwargs["base_url"] = base_url
        if retry_policy is not None:
            dict_provider_kwargs["retry_policy"] = retry_policy
        # Only a model the caller named: AIVoiceFactory reads the configured
        # one itself, and reports a wrong one as a configuration error. It
        # reads this call's settings, so it builds the model checked above.
        if str_named_model:
            dict_provider_kwargs["model_name"] = str_named_model
        voice_client: AIVoiceBase = AIVoiceFactory.create(
            str_voice_engine, env_settings=env_settings, **dict_provider_kwargs
        )
        if str_credential_id is not None:
            voice_client.credential_id = str_credential_id
        # Every call is checked too: selected_model can change, and on Azure
        # the voice picks the model. An allow list without the model built
        # here is still no reason to refuse that model, or an Azure voice,
        # since no caller can name a model there.
        str_built: str = getattr(voice_client, "model_name", "")
        bool_built_allowed: bool = policy.is_allowed(str_voice_engine, str_built)

        def _require_call_allowed(str_model: str) -> None:
            bool_selected: bool = (
                str_model != str_built
                and str_voice_engine in FROZENSET_MODEL_NAME_VOICE_ENGINES
            )
            AIFactory._require_allowed(
                policy if bool_built_allowed or bool_selected else policy_default,
                str_voice_engine,
                str_model,
                "voice model",
            )

        voice_client.set_model_policy(_require_call_allowed)
        if not str_model_name:
            AIFactory._require_default_allowed(
                voice_client,
                policy=policy_default,
                str_engine=str_voice_engine,
                str_what="voice model",
            )
            str_default: str = getattr(voice_client, "model_name", "")
            str_reason: str | None = policy.denial_reason(str_voice_engine, str_default)
            if str_reason is not None:
                _LOGGER.warning(
                    "The default voice model %s is %s (models.json). It is "
                    "used anyway; a call that names it is refused. Add "
                    "%s:* to allow.",
                    model_label(str_voice_engine, str_default),
                    str_reason,
                    str_voice_engine,
                )
        # An address passed to this call may be a server with no model catalog.
        if base_url is None:
            AIFactory._check_capability_model(
                env_settings=env_settings,
                str_capability=AI_PROVIDER_CAPABILITY_VOICE,
                str_engine=str_voice_engine,
                str_model=str_model_name,
                credentials=credentials,
                base_url=getattr(voice_client, "base_url", None),
            )
        AIFactory._stamp_capability_identity(
            voice_client,
            env_settings=env_settings,
            str_capability=AI_PROVIDER_CAPABILITY_VOICE,
            str_engine=str_voice_engine,
            str_model=str_model_name,
        )
        # Normal return with the voice client resolved by the voice factory.
        return voice_client
