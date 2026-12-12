"""
Factory for creating voice provider clients through centralized lazy loading.
"""

from __future__ import annotations

import logging
from typing import Any

from ai_api_unified.ai_provider_exceptions import (
    AiProviderCapabilityUnsupportedError,
    AiProviderConfigurationError,
    AiProviderConfigurationValueError,
    AiProviderDependencyUnavailableError,
    AiProviderRuntimeError,
)
from ai_api_unified.ai_provider_loader import load_ai_provider_class
from ai_api_unified.ai_provider_registry import (
    AiProviderSpec,
    AI_PROVIDER_CAPABILITY_VOICE,
    get_ai_provider_spec,
)
from ai_api_unified.util.env_settings import EnvSettings
from ai_api_unified.voice.ai_voice_base import AIVoiceBase, SpeechModelRefusedError

_LOGGER: logging.Logger = logging.getLogger(__name__)

AI_VOICE_ENGINE_ENV_KEY: str = "AI_VOICE_ENGINE"
AI_VOICE_MODEL_NAME_KEY: str = "AI_VOICE_MODEL_NAME"
# Only the OpenAI voice provider shares AIOpenAIBase, so it is the one voice
# engine whose constructor accepts these arguments.
FROZENSET_AI_OPENAI_BASE_VOICE_ENGINES: frozenset[str] = frozenset({"openai"})
FROZENSET_AI_OPENAI_BASE_VOICE_KWARGS: frozenset[str] = frozenset(
    {"base_url", "retry_policy"}
)
# Every voice engine takes a per-call key; the factory passes `api_key` only
# when the call carries per-call credentials.
FROZENSET_API_KEY_VOICE_ENGINES: frozenset[str] = frozenset(
    {"openai", "google", "azure", "elevenlabs"}
)
# Azure Speech has no model argument: the voice a call names decides it.
FROZENSET_MODEL_NAME_VOICE_ENGINES: frozenset[str] = frozenset(
    {"openai", "google", "elevenlabs"}
)
DICT_ENGINES_BY_VOICE_KWARG: dict[str, frozenset[str]] = {
    "api_key": FROZENSET_API_KEY_VOICE_ENGINES,
    "model_name": FROZENSET_MODEL_NAME_VOICE_ENGINES,
    **{
        str_kwarg_name: FROZENSET_AI_OPENAI_BASE_VOICE_ENGINES
        for str_kwarg_name in FROZENSET_AI_OPENAI_BASE_VOICE_KWARGS
    },
}


def configured_voice_model(env_settings: EnvSettings, str_engine: str) -> str:
    """
    The configured speech model (`voice.model`), when it is for this engine.

    A configured model belongs to the configured engine. A call that names
    another engine gets a blank here, so that engine's own default applies.

    Args:
        env_settings: Settings accessor for the call.
        str_engine: The engine the call resolved to, normalized.

    Returns:
        The configured model, or "" for the engine's default.
    """
    str_model: str = str(
        env_settings.get_setting(AI_VOICE_MODEL_NAME_KEY, "") or ""
    ).strip()
    str_configured_engine: str = (
        str(env_settings.get_setting(AI_VOICE_ENGINE_ENV_KEY, "") or "").strip().lower()
    )
    if str_configured_engine and str_configured_engine != str_engine:
        # Early return: the configured model is another engine's.
        return ""
    # Normal return with the configured model, or blank when unset.
    return str_model


class AIVoiceFactory:
    """
    Factory to create AI voice clients based on environment configuration.
    """

    @staticmethod
    def create(
        voice_engine: str | None = None,
        *,
        model_name: str | None = None,
        env_settings: EnvSettings | None = None,
        **kwargs: Any,
    ) -> AIVoiceBase:
        """
        Creates a voice provider client based on the configured voice engine.

        Args:
            voice_engine: Optional engine override; falls back to AI_VOICE_ENGINE config.
            model_name: Optional speech model, one of the engine's
                `list_models_capabilities`; falls back to `voice.model` when
                the engine is the configured one, then the engine's default.
            env_settings: Where `voice.engine` and `voice.model` are read;
                defaults to the process settings. AIFactory passes the
                call's own when the call carries a models document.
            **kwargs: Provider-specific constructor arguments such as base_url
                and retry_policy, forwarded to the resolved voice provider.

        Returns:
            Concrete AIVoiceBase implementation for the requested voice engine.

        Raises:
            ValueError: No engine is configured, or the engine is unknown.
            AiProviderConfigurationError: The engine has no model named
                `model_name`, or it is retired. The same problem in the
                configuration raises AiProviderConfigurationValueError.
            AiProviderCapabilityUnsupportedError: The engine cannot take an
                argument, such as `model_name` on azure.
            AiProviderDependencyUnavailableError: The engine's extra is not
                installed.
        """
        if env_settings is None:
            env_settings = EnvSettings()
        str_engine: str
        if voice_engine is not None and voice_engine.strip():
            str_engine = voice_engine.strip().lower()
        else:
            object_engine_value: object = env_settings.get_setting(
                AI_VOICE_ENGINE_ENV_KEY, ""
            )
            str_engine = (
                str(object_engine_value).strip().lower()
                if object_engine_value is not None
                else ""
            )
        if not str_engine:
            raise ValueError(
                "voice.engine in models.json must be configured explicitly; there is no default provider."
            )

        # Scope this catch to the registry lookup alone. Provider construction
        # raises the same exception type for unrelated reasons -- a rejected
        # plaintext base URL among them -- and reporting those as an unsupported
        # engine sends the caller after the wrong problem.
        try:
            ai_provider_spec: AiProviderSpec = get_ai_provider_spec(
                AI_PROVIDER_CAPABILITY_VOICE, str_engine
            )
        except AiProviderConfigurationError as exception:
            _LOGGER.error("Unsupported AI_VOICE_ENGINE: %s", str_engine)
            raise ValueError(
                f"Unsupported AI_VOICE_ENGINE: {str_engine}"
            ) from exception

        str_named_model: str = (model_name or "").strip()
        str_model_name: str = str_named_model or configured_voice_model(
            env_settings, str_engine
        )
        if str_model_name:
            kwargs["model_name"] = str_model_name
        AIVoiceFactory._require_provider_kwargs_support(
            str_engine=str_engine,
            dict_provider_kwargs=kwargs,
        )

        try:
            class_ai_voice_provider: type[AIVoiceBase] = load_ai_provider_class(
                ai_provider_spec,
                AIVoiceBase,
            )
            voice_provider_client: AIVoiceBase = class_ai_voice_provider(
                engine=str_engine, **kwargs
            )
            # Normal return with resolved voice provider client.
            return voice_provider_client
        except AiProviderConfigurationError as exception:
            if str_named_model and isinstance(exception, SpeechModelRefusedError):
                # The caller named the model, so the caller can fix it.
                raise
            raise AiProviderConfigurationValueError(
                f"{exception} (building the voice client for engine {str_engine!r})"
            ) from exception
        except AiProviderDependencyUnavailableError as exception:
            _LOGGER.warning(str(exception))
            raise
        except AiProviderRuntimeError:
            raise

    @staticmethod
    def _require_provider_kwargs_support(
        *,
        str_engine: str,
        dict_provider_kwargs: dict[str, Any],
    ) -> None:
        """
        Rejects provider kwargs for voice engines whose constructor cannot honor them.

        This lives here rather than in AIFactory because this is the factory that
        accepts the kwargs: AIVoiceBase ignores unknown model fields, so an
        unguarded override would be dropped in silence.

        Args:
            str_engine: Resolved voice engine selector token.
            dict_provider_kwargs: Provider constructor arguments supplied by the caller.

        Raises:
            AiProviderCapabilityUnsupportedError: When the engine cannot honor a
                supplied argument.
        """
        for str_kwarg_name in sorted(dict_provider_kwargs):
            frozenset_supported: frozenset[str] = DICT_ENGINES_BY_VOICE_KWARG.get(
                str_kwarg_name, frozenset()
            )
            if str_engine in frozenset_supported:
                continue
            raise AiProviderCapabilityUnsupportedError(
                f"Voice engine {str_engine!r} does not support {str_kwarg_name!r}. "
                + (
                    f"Supported engines: {', '.join(sorted(frozenset_supported))}."
                    if frozenset_supported
                    else "No voice engine accepts that argument."
                )
                + (
                    " Azure takes the model from the voice, so choose a voice."
                    if str_kwarg_name == "model_name" and str_engine == "azure"
                    else ""
                )
            )
