"""
Azure OpenAI completions, the `azure-openai` engine.

Azure's v1 API takes the plain OpenAI client at
`https://<resource>.openai.azure.com/openai/v1/`, with the deployment name as
the model and no api-version parameter, so the engine is the
openai-compatible engine with Azure's settings. Chat completions, tools,
structured output, streaming, and async are inherited.

Settings (environment, or `providers.azure_openai` in models.json):
- AZURE_OPENAI_ENDPOINT: the resource URL; `/openai/v1/` is appended.
- AZURE_OPENAI_API_KEY: the key, for `api_key` auth (the default).
- AZURE_OPENAI_AUTH: `api_key` or `entra_id`. Entra ID uses azure-identity's
  DefaultAzureCredential (the `azure_openai` extra); the SDK asks for a fresh
  token before each request.
- AZURE_OPENAI_TOKEN_SCOPE: the Entra ID scope.
- `providers.azure_openai.deployments`: deployment -> the OpenAI model it
  runs. A deployment name is chosen by the customer, so pricing and the
  model lifecycle come from this map. An unmapped deployment runs unpriced,
  with a warning.

Azure's data plane cannot list deployments, so the configured-model check
reports the model as unverifiable instead of probing it.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, ClassVar

from openai import AsyncOpenAI

from ..ai_base import (
    RETRY_POLICY_NONE,
    AICompletionsCapabilitiesBase,
    validate_base_url_override,
)
from ..ai_provider_exceptions import (
    AiProviderConfigurationError,
    AiProviderDependencyUnavailableError,
)
from ..middleware.request_cost import (
    PRICING_MODEL_METADATA_KEY,
    PRICING_PROVIDER_METADATA_KEY,
)
from ..pricing.model_pricing import AIModelInfo, ModelLifecycleStatus
from ..pricing.pricing_registry import (
    DICT_MODEL_INFO,
    enforce_model_lifecycle,
    get_model_info,
    get_model_pricing,
)
from .ai_openai_compatible_completions import AiOpenAICompatibleCompletions
from .ai_openai_completions import AICompletionsCapabilitiesOpenAI

_LOGGER: logging.Logger = logging.getLogger(__name__)

PROVIDER_AZURE_OPENAI: str = "azure_openai"
PROVIDER_OPENAI: str = "openai"
AUTH_API_KEY: str = "api_key"
AUTH_ENTRA_ID: str = "entra_id"
DEFAULT_TOKEN_SCOPE: str = "https://cognitiveservices.azure.com/.default"
V1_PATH: str = "/openai/v1"
_SET_WARNED_DEPLOYMENTS: set[str] = set()


def parse_deployments(value: Any) -> dict[str, str]:
    """
    Reads the deployment map from the file (a mapping) or the environment
    (`prod-gpt=gpt-6.1-sol,batch=gpt-6-luna`).

    Raises:
        AiProviderConfigurationError: When an entry has no `=` or is blank.
    """
    if value is None or value == "":
        # Early return: no deployments mapped.
        return {}
    if isinstance(value, str) and value.strip().startswith("{"):
        # The settings layer can hand the file's map over as JSON text.
        try:
            value = json.loads(value)
        except ValueError as exception:
            raise AiProviderConfigurationError(
                "AZURE_OPENAI_DEPLOYMENTS is not a valid JSON object."
            ) from exception
    if isinstance(value, Mapping):
        # Early return with the file's map.
        return {str(name): str(model) for name, model in value.items()}
    dict_deployments: dict[str, str] = {}
    # Loop over comma-separated `deployment=model` entries.
    for str_entry in str(value).split(","):
        if not str_entry.strip():
            continue
        str_name, str_sep, str_model = str_entry.partition("=")
        if not str_sep or not str_name.strip() or not str_model.strip():
            raise AiProviderConfigurationError(
                "AZURE_OPENAI_DEPLOYMENTS entries are deployment=model; got "
                f"{str_entry.strip()!r}."
            )
        dict_deployments[str_name.strip()] = str_model.strip()
    # Normal return with the parsed map.
    return dict_deployments


def _entra_token_provider(str_scope: str) -> Callable[[], str]:
    """
    A callable that returns a current Entra ID bearer token.

    Raises:
        AiProviderDependencyUnavailableError: When azure-identity is missing.
    """
    try:
        from azure.identity import DefaultAzureCredential, get_bearer_token_provider
    except ImportError as exception:
        raise AiProviderDependencyUnavailableError(
            "AZURE_OPENAI_AUTH=entra_id needs azure-identity. Install it with "
            "poetry add 'ai-api-unified[azure_openai]'."
        ) from exception
    # Normal return with the SDK-refreshing token provider.
    return get_bearer_token_provider(DefaultAzureCredential(), str_scope)


class AiAzureOpenAICompletions(AiOpenAICompatibleCompletions):
    """Chat Completions on an Azure OpenAI resource's v1 API."""

    PROVIDER_REGISTRY_LABEL: ClassVar[str] = PROVIDER_AZURE_OPENAI
    PROVIDER_DISPLAY_NAME: ClassVar[str] = "Azure OpenAI"
    PROVIDER_ENGINE_TOKEN: ClassVar[str] = "azure-openai"
    API_KEY_SETTING: ClassVar[str] = "AZURE_OPENAI_API_KEY"
    BOOL_API_KEY_REQUIRED: ClassVar[bool] = True
    BASE_URL_SETTING: ClassVar[str] = "AZURE_OPENAI_ENDPOINT"
    DEFAULT_BASE_URL: ClassVar[str | None] = None
    # Azure's current models, reasoning ones included, take this field.
    MAX_TOKENS_REQUEST_FIELD: ClassVar[str] = "max_completion_tokens"
    STRUCTURED_OUTPUT_MODE_SETTING: ClassVar[str | None] = None
    CONTEXT_WINDOW_SETTING: ClassVar[str | None] = None
    # A deployment may or may not be a reasoning model, and a non-reasoning
    # one rejects reasoning_effort, so no thinking field is sent.
    THINKING_CONTROL_SETTING: ClassVar[str | None] = None
    THINKING_CONTROL: ClassVar[str | None] = "none"

    def __init__(self, model: str = "", **kwargs: Any):
        """
        Initializes the client for one deployment.

        Args:
            model: Deployment name; falls back to COMPLETIONS_MODEL_NAME.
            **kwargs: Passed through (api_key, base_url, retry_policy, ...).
        """
        self._token_provider: Callable[[], str] | None = None
        # The (provider, model) this deployment is priced as, once resolved.
        self._pricing_target: tuple[str, str] | None = None
        super().__init__(model=model, **kwargs)
        self._resolve_deployment_pricing()

    # ── Auth and endpoint ───────────────────────────────────────────────────

    def _auth_method(self) -> str:
        """The configured auth method, `api_key` when unset."""
        str_auth: str = (
            str(self.env.get_setting("AZURE_OPENAI_AUTH", "") or "").strip().lower()
        )
        if str_auth in ("", AUTH_API_KEY):
            # Early return: key auth.
            return AUTH_API_KEY
        if str_auth == AUTH_ENTRA_ID:
            # Early return: Entra ID.
            return AUTH_ENTRA_ID
        raise AiProviderConfigurationError(
            f"AZURE_OPENAI_AUTH must be '{AUTH_API_KEY}' or '{AUTH_ENTRA_ID}'; "
            f"got {str_auth!r}."
        )

    def _resolve_api_key(self) -> Any:
        """
        The key, or with Entra ID a token provider the SDK calls before each
        request.
        """
        if self._auth_method() == AUTH_ENTRA_ID:
            str_scope: str = (
                str(self.env.get_setting("AZURE_OPENAI_TOKEN_SCOPE", "") or "").strip()
                or DEFAULT_TOKEN_SCOPE
            )
            self._token_provider = _entra_token_provider(str_scope)
            # Normal return with the token provider in place of a key.
            return self._token_provider
        # Normal return with the configured key.
        return super()._resolve_api_key()

    def get_api_base_url(self, *, base_url: str | None = None) -> str:
        """
        The resource's v1 base URL: the endpoint with `/openai/v1/` appended
        unless it already ends with it. https is required.

        Raises:
            AiProviderConfigurationError: When no endpoint is configured.
        """
        str_endpoint: str = str(
            base_url or self.env.get_setting(self.BASE_URL_SETTING, "") or ""
        ).strip()
        if not str_endpoint:
            raise AiProviderConfigurationError(
                "AZURE_OPENAI_ENDPOINT must be set to the resource URL, such as "
                "https://<resource>.openai.azure.com."
            )
        str_trimmed: str = str_endpoint.rstrip("/")
        if not str_trimmed.endswith(V1_PATH):
            str_trimmed = f"{str_trimmed}{V1_PATH}"
        # Normal return with the validated v1 base URL.
        return validate_base_url_override(
            f"{str_trimmed}/", str_env_key=self.BASE_URL_SETTING
        )

    @property
    def async_client(self) -> AsyncOpenAI:
        """
        The async client. With Entra ID the SDK needs an async token
        provider, so the sync one runs on a worker thread.
        """
        if self._token_provider is None:
            # Early return: key auth uses the base client.
            return super().async_client
        if self._async_client is None:
            sync_provider: Callable[[], str] = self._token_provider

            async def _async_provider() -> str:
                # Normal return with a fresh token, fetched off the event loop.
                return await asyncio.to_thread(sync_provider)

            async_provider: Callable[[], Awaitable[str]] = _async_provider
            dict_client_kwargs: dict[str, Any] = {
                "api_key": async_provider,
                "base_url": self.base_url,
            }
            if self.retry_policy == RETRY_POLICY_NONE:
                dict_client_kwargs["max_retries"] = 0
            self._async_client = AsyncOpenAI(**dict_client_kwargs)
        # Normal return with the shared async client.
        return self._async_client

    # ── Deployments and pricing ─────────────────────────────────────────────

    def _resolve_deployment_pricing(self) -> None:
        """
        Resolves this client's deployment to the cataloged model it runs,
        applies that model's lifecycle policy, and warns once about an
        unmapped deployment.

        The mapping is held on the client and travels with each call's
        metadata, so a later configuration change never reprices an existing
        client's calls.
        """
        dict_deployments: dict[str, str] = parse_deployments(
            self.env.get_setting("AZURE_OPENAI_DEPLOYMENTS", None)
        )
        str_deployment: str = str(self.completions_model)
        str_model: str | None = dict_deployments.get(str_deployment)
        if str_model is None and (PROVIDER_AZURE_OPENAI, str_deployment) in (
            DICT_MODEL_INFO
        ):
            # A deployment named exactly like a cataloged Azure model.
            str_model = str_deployment
        if str_model is None:
            if str_deployment not in _SET_WARNED_DEPLOYMENTS:
                _SET_WARNED_DEPLOYMENTS.add(str_deployment)
                _LOGGER.warning(
                    "Azure OpenAI deployment %r has no entry in "
                    "providers.azure_openai.deployments; its calls run unpriced.",
                    str_deployment,
                )
            # Early return: nothing to price the deployment as.
            return None
        str_provider: str = (
            PROVIDER_AZURE_OPENAI
            if (PROVIDER_AZURE_OPENAI, str_model) in DICT_MODEL_INFO
            else PROVIDER_OPENAI
        )
        self._pricing_target = (str_provider, str_model)
        model_info: AIModelInfo | None = get_model_info(str_provider, str_model)
        if (
            str_provider == PROVIDER_AZURE_OPENAI
            or model_info is None
            or model_info.status is not ModelLifecycleStatus.RETIRED
        ):
            # Azure sets its own retirement dates, often months after
            # OpenAI's, so a model OpenAI retired may still be served here.
            enforce_model_lifecycle(str_provider, str_model)
        # The capabilities were built during init, before the mapping was
        # read, so they are rebuilt to pick up the deployment's price.
        self._capabilities = self._build_capabilities()
        # Normal return after resolving the mapping.
        return None

    def _build_capabilities(self) -> AICompletionsCapabilitiesBase:
        """The compatible engine's capabilities, priced as the mapped model."""
        capabilities: AICompletionsCapabilitiesBase = super()._build_capabilities()
        # Azure deployments are OpenAI models, which read images; the vendor
        # image list (empty unless configured) does not describe them.
        capabilities = capabilities.model_copy(
            update={"accepts_conversation_images": True}
        )
        target: tuple[str, str] | None = getattr(self, "_pricing_target", None)
        if target is not None:
            dict_update: dict[str, Any] = {"pricing": get_model_pricing(*target)}
            # The mapped model's context window keeps the context guard on.
            int_window: int | None = (
                AICompletionsCapabilitiesOpenAI.DICT_OPENAI_CONTEXT_WINDOWS.get(
                    target[1].strip().lower()
                )
            )
            if int_window is not None:
                dict_update["context_window_length"] = int_window
            capabilities = capabilities.model_copy(update=dict_update)
        # Normal return with the capabilities.
        return capabilities

    def _build_observability_call_context(self, **kwargs: Any) -> Any:
        """Adds the model each call is priced as, for cost resolution."""
        call_context: Any = super()._build_observability_call_context(**kwargs)
        target: tuple[str, str] | None = getattr(self, "_pricing_target", None)
        if target is None:
            # Early return: an unmapped deployment runs unpriced.
            return call_context
        # Normal return with the pricing target in the call's metadata.
        return dataclasses.replace(
            call_context,
            dict_metadata={
                **call_context.dict_metadata,
                PRICING_PROVIDER_METADATA_KEY: target[0],
                PRICING_MODEL_METADATA_KEY: target[1],
            },
        )
