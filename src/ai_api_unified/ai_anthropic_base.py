# ai_anthropic_base.py

"""
Shared client setup for providers backed by the native Anthropic API
(api.anthropic.com). Claude models are also reachable through Amazon Bedrock
via the `anthropic` completions engine; this base is only for the direct
Anthropic API path (`claude` engine), which authenticates with
ANTHROPIC_API_KEY.
"""

from __future__ import annotations

import logging
from typing import Any

import httpx
from anthropic import Anthropic, AsyncAnthropic

from ai_api_unified.ai_base import (
    AIProviderOrgInfoBase,
    resolve_base_url_override,
    AIProviderOrgInfoCapability,
    ORG_INFO_SOURCE_ADMIN_API,
    ORG_INFO_SOURCE_NONE,
    ORG_INFO_SOURCE_RESPONSE_HEADER,
    RETRY_POLICY_DEFAULT,
    RETRY_POLICY_NONE,
    resolve_retry_policy,
)
from ai_api_unified.ai_provider_exceptions import AiProviderRequestError
from ai_api_unified.util.env_settings import EnvSettings

_LOGGER: logging.Logger = logging.getLogger(__name__)

RETRY_POLICY_KEY: str = "COMPLETIONS_RETRY_POLICY"
ANTHROPIC_ADMIN_KEY_SETTING: str = "ANTHROPIC_ADMIN_KEY"
ANTHROPIC_BASE_URL_OVERRIDE_SETTING: str = "ANTHROPIC_BASE_URL_OVERRIDE"
ANTHROPIC_ADMIN_BASE_URL_OVERRIDE_SETTING: str = "ANTHROPIC_ADMIN_BASE_URL_OVERRIDE"
ANTHROPIC_DEFAULT_BASE_URL: str = "https://api.anthropic.com"
ANTHROPIC_ADMIN_ORGANIZATION_PATH: str = "/v1/organizations/me"
ANTHROPIC_API_VERSION: str = "2023-06-01"
ANTHROPIC_ORG_ID_RESPONSE_HEADER: str = "anthropic-organization-id"
ORG_RESOLUTION_TIMEOUT_SECONDS: float = 10.0


class AIProviderOrgInfoAnthropic(AIProviderOrgInfoBase):
    """
    Anthropic organization identity.

    Carries the normalized base fields today; Anthropic-native additions
    (for example workspace detail) belong here rather than on the base.
    """


class AIAnthropicBase:
    """
    Base class for native Anthropic API interactions.

    Retry behavior: the Anthropic SDK retries transient failures (408, 409,
    429, and 5xx) twice by default with exponential backoff. Pass
    retry_policy="none" (or set COMPLETIONS_RETRY_POLICY=none) to disable SDK
    retries so caller-owned backoff is the only retry layer.
    """

    def __init__(
        self,
        *,
        retry_policy: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        **kwargs: Any,
    ):
        """
        Initialize the AIAnthropicBase class with environment settings and API credentials.

        Args:
            retry_policy: "default" keeps the Anthropic SDK's built-in retries;
                "none" disables them (max_retries=0). Falls back to the
                COMPLETIONS_RETRY_POLICY environment setting, then "default".
            base_url: Optional API base-URL override (gateways, proxies,
                local test servers). Falls back to
                ANTHROPIC_BASE_URL_OVERRIDE, then the Anthropic default.
                Must be https:// unless it targets a loopback host.
            api_key: Optional API key for this client alone. Omitted, the
                key is ANTHROPIC_API_KEY from the settings, as always.
                Passed, the settings key is not read, and neither is
                ANTHROPIC_ADMIN_KEY, which belongs to the process's own
                organization.
        """
        self.env = EnvSettings()
        bool_own_key: bool = api_key is not None
        self.api_key = (
            api_key if bool_own_key else self.env.get_setting("ANTHROPIC_API_KEY")
        )
        self.user = self.env.get_setting("ANTHROPIC_USER", "default_user")
        if not self.api_key or self.api_key.strip() == "":
            raise ValueError(
                "The api_key passed to the Anthropic client is blank."
                if bool_own_key
                else "ANTHROPIC_API_KEY environment variable must be set."
            )

        self.retry_policy: str = self._resolve_retry_policy(retry_policy)
        # Always pass base_url explicitly so the SDK's own ANTHROPIC_BASE_URL
        # variable cannot take effect without passing the https validation.
        self.base_url: str = (
            resolve_base_url_override(
                self.env,
                str_env_key=ANTHROPIC_BASE_URL_OVERRIDE_SETTING,
                str_explicit=base_url,
            )
            or ANTHROPIC_DEFAULT_BASE_URL
        )
        int_max_retries: int | None = (
            0 if self.retry_policy == RETRY_POLICY_NONE else None
        )
        dict_client_kwargs: dict[str, Any] = {
            "api_key": self.api_key,
            "base_url": self.base_url,
        }
        if int_max_retries is not None:
            dict_client_kwargs["max_retries"] = int_max_retries
        self.client = Anthropic(**dict_client_kwargs)
        # The async client is created lazily so purely synchronous consumers
        # never pay for an unused event-loop-bound transport.
        self._async_client: AsyncAnthropic | None = None
        self.backoff_delays = [1, 2, 4, 8, 16]
        # Optional Admin API key for organization-level finops attribution.
        # A client built with its own key belongs to another organization,
        # so the process's admin key would name the wrong one.
        self.admin_key: str = (
            ""
            if bool_own_key
            else str(self.env.get_setting(ANTHROPIC_ADMIN_KEY_SETTING, "") or "")
        )
        # The admin key grants org-wide read/write, far beyond the inference
        # key, so it does NOT follow ANTHROPIC_BASE_URL_OVERRIDE: routing
        # inference through a gateway must not silently hand that gateway an
        # org-administration credential. Sending it elsewhere is opt-in.
        self.admin_base_url: str = (
            resolve_base_url_override(
                self.env,
                str_env_key=ANTHROPIC_ADMIN_BASE_URL_OVERRIDE_SETTING,
            )
            or ANTHROPIC_DEFAULT_BASE_URL
        )
        # Org-identity caching (success cache + enrichment negative cache)
        # lives on AIBase; this base only implements the fetch hooks.

    def _resolve_retry_policy(self, retry_policy: str | None) -> str:
        """
        Resolves the effective retry policy from the constructor or environment.

        Args:
            retry_policy: Optional explicit constructor override.

        Returns:
            Normalized retry policy token ("default" or "none").

        Raises:
            ValueError: When an unrecognized retry policy value is supplied.
        """
        # Normal return with the normalized retry policy token.
        return resolve_retry_policy(
            str_explicit=retry_policy,
            object_configured=self.env.get_setting(
                RETRY_POLICY_KEY, RETRY_POLICY_DEFAULT
            ),
        )

    @property
    def async_client(self) -> AsyncAnthropic:
        """
        Returns the lazily created AsyncAnthropic client for async variants.
        """
        if self._async_client is None:
            int_max_retries: int | None = (
                0 if self.retry_policy == RETRY_POLICY_NONE else None
            )
            dict_client_kwargs: dict[str, Any] = {
                "api_key": self.api_key,
                "base_url": self.base_url,
            }
            if int_max_retries is not None:
                dict_client_kwargs["max_retries"] = int_max_retries
            self._async_client = AsyncAnthropic(**dict_client_kwargs)
        # Normal return with the shared async client instance.
        return self._async_client

    def _get_org_info_provider(self) -> AIProviderOrgInfoAnthropic:
        """
        Resolves Anthropic organization identity, raising on failure.

        With ANTHROPIC_ADMIN_KEY set, the Admin API supplies org id and name;
        without it, one free count_tokens probe captures the org id from the
        anthropic-organization-id response header. Caching lives on AIBase.

        Raises:
            AiProviderRequestError: When resolution fails, carrying the HTTP
                status code when one was available.
        """
        if self.admin_key and self.admin_key.strip():
            # Normal return with the admin-resolved identity.
            return self._fetch_org_info_via_admin_api()
        # Normal return with the header-resolved identity (id only).
        return self._fetch_org_id_via_header_probe()

    def _get_org_info_capability_provider(self) -> AIProviderOrgInfoCapability:
        """
        Declares Anthropic org-identity resolvability as configured.
        """
        bool_has_admin_key: bool = bool(self.admin_key and self.admin_key.strip())
        # Normal return with the configured capability declaration.
        return AIProviderOrgInfoCapability(
            supports_org_id=True,
            supports_org_name=bool_has_admin_key,
            requirement=(
                None
                if bool_has_admin_key
                else "set ANTHROPIC_ADMIN_KEY (Admin API key) to resolve org_name"
            ),
        )

    def _fetch_org_info_via_admin_api(self) -> AIProviderOrgInfoAnthropic:
        """
        Fetches organization id and name from the Anthropic Admin API.

        Raises:
            AiProviderRequestError: On transport failure (status_code=None)
                or a non-200 response (status_code set), for example a
                rejected ANTHROPIC_ADMIN_KEY.
        """
        try:
            response: httpx.Response = httpx.get(
                f"{self.admin_base_url.rstrip('/')}"
                f"{ANTHROPIC_ADMIN_ORGANIZATION_PATH}",
                headers={
                    "x-api-key": self.admin_key,
                    "anthropic-version": ANTHROPIC_API_VERSION,
                },
                timeout=ORG_RESOLUTION_TIMEOUT_SECONDS,
            )
        except Exception as exception:
            raise AiProviderRequestError(
                "Anthropic Admin API organization lookup failed before a "
                f"status was available: {exception.__class__.__name__}",
                status_code=None,
                provider_engine="claude",
            ) from exception
        if response.status_code != 200:
            raise AiProviderRequestError(
                "Anthropic Admin API organization lookup failed with status "
                f"{response.status_code}. Verify ANTHROPIC_ADMIN_KEY.",
                status_code=response.status_code,
                provider_engine="claude",
            )
        dict_payload: dict = response.json()
        raw_org_id = dict_payload.get("id")
        raw_org_name = dict_payload.get("name")
        # Normal return with the admin-resolved identity.
        return AIProviderOrgInfoAnthropic(
            org_id=str(raw_org_id) if raw_org_id else None,
            org_name=str(raw_org_name) if raw_org_name else None,
            source=ORG_INFO_SOURCE_ADMIN_API,
        )

    def _fetch_org_id_via_header_probe(self) -> AIProviderOrgInfoAnthropic:
        """
        Captures the organization id from one free count_tokens response.

        The Messages API stamps anthropic-organization-id on responses; the
        count_tokens endpoint runs no inference and bills nothing.

        Raises:
            AiProviderRequestError: When the probe request fails.
        """
        str_model: str = str(
            getattr(self, "completions_model", "") or "claude-haiku-4-5"
        )
        try:
            raw_response = self.client.messages.with_raw_response.count_tokens(
                model=str_model,
                messages=[{"role": "user", "content": "."}],
            )
        except Exception as exception:
            raise AiProviderRequestError(
                "Anthropic organization header probe failed: "
                f"{exception.__class__.__name__}",
                status_code=(
                    getattr(exception, "status_code", None)
                    if isinstance(getattr(exception, "status_code", None), int)
                    else None
                ),
                provider_engine="claude",
            ) from exception
        raw_org_id = raw_response.headers.get(ANTHROPIC_ORG_ID_RESPONSE_HEADER)
        # Normal return with the header-resolved identity (id only).
        return AIProviderOrgInfoAnthropic(
            org_id=str(raw_org_id) if raw_org_id else None,
            org_name=None,
            source=(
                ORG_INFO_SOURCE_RESPONSE_HEADER if raw_org_id else ORG_INFO_SOURCE_NONE
            ),
        )
