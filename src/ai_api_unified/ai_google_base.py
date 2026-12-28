from __future__ import (
    annotations,
)  # Keep annotations as strings to avoid import-order issues.

import logging
import os
import secrets
import time
from typing import Any, Callable, ClassVar, TypeVar

from google import genai

from ai_api_unified.ai_base import (
    AIProviderOrgInfoBase,
    AIProviderOrgInfoCapability,
    ORG_INFO_SOURCE_CONFIGURATION,
    ORG_INFO_SOURCE_NONE,
    resolve_base_url_override,
)
from google.api_core import exceptions as gexc  # Provided by google-* libs
from google.auth.exceptions import DefaultCredentialsError
from google.genai import errors as gerr
from google.genai import pagers

from ai_api_unified.ai_provider_exceptions import (
    AiFallbackReason,
    AiProviderConfigurationValueError,
    AiProviderError,
    AiProviderRequestError,
    AiProviderRuntimeError,
    classify_fallback_reason_by_status,
)
from ai_api_unified.util.env_settings import EnvSettings
from ai_api_unified.util.log_safety import describe_exception
from ai_api_unified.util.sdk_http import (
    TUPLE_HTTP_TIMEOUT_ERRORS,
    TUPLE_HTTP_TRANSPORT_ERRORS,
)

GOOGLE_BASE_URL_OVERRIDE_SETTING: str = "GOOGLE_GEMINI_BASE_URL_OVERRIDE"
GOOGLE_CREDENTIALS_FILE_SETTING: str = "GOOGLE_APPLICATION_CREDENTIALS"
GOOGLE_CLOUD_PLATFORM_SCOPE: str = "https://www.googleapis.com/auth/cloud-platform"
# Vertex location when GOOGLE_LOCATION is unset. Gemini 3.x models (and the
# 3.x image model) are served only from the global endpoint; a regional
# location such as us-central1 answers 404 on generateContent for them
# while models.get still answers 200 (probed 2026-10-21, issue #45).
GOOGLE_LOCATION_GLOBAL: str = "global"
DEFAULT_GOOGLE_LOCATION: str = GOOGLE_LOCATION_GLOBAL
# The Gemini Developer API version the client pins, the default before
# google-genai 3.0.0. The SDK's own variable overrides it.
GEMINI_DEVELOPER_API_VERSION: str = "v1beta"
# The Gemini Developer API host (the google-genai default).
GEMINI_DEVELOPER_BASE_URL: str = "https://generativelanguage.googleapis.com/"
GOOGLE_GENAI_API_VERSION_ENV: str = "GOOGLE_GENAI_API_VERSION"

T = TypeVar("T")

_LOGGER: logging.Logger = logging.getLogger(__name__)


def gemini_audio_input_tokens(response: Any, *, cached: bool = False) -> int | None:
    """
    The audio share of one Gemini response's prompt tokens, or of the ones
    read from a cache. Some models bill audio at a rate of its own. None when
    Gemini reported no audio.
    """
    usage: Any = getattr(response, "usage_metadata", None)
    details: Any = getattr(
        usage, "cache_tokens_details" if cached else "prompt_tokens_details", None
    )
    if not isinstance(details, (list, tuple)):
        # Early return: no per-modality counts.
        return None
    list_counts: list[int] = [
        detail.token_count
        for detail in details
        if "AUDIO" in str(getattr(detail, "modality", "")).upper()
        and isinstance(getattr(detail, "token_count", None), int)
    ]
    # Normal return with the audio tokens, or None when there were none.
    return sum(list_counts) if list_counts else None


# Message fragments that mark a Gemini 429 as an exhausted daily quota rather
# than a per-minute rate limit. Google reports both as RESOURCE_EXHAUSTED and
# both carry the "check your plan and billing details" sentence, so only the
# quota id (for example GenerateRequestsPerDayPerProjectPerModel) tells them
# apart.
TUPLE_GEMINI_HARD_QUOTA_HINTS: tuple[str, ...] = (
    "perday",
    "per_day",
    "per day",
    "daily",
)


# Lowercase fragments Google sends with a 400 INVALID_ARGUMENT when the API
# key itself is bad ("API key not valid. Please pass a valid API key.",
# reason API_KEY_INVALID, or an expired key). The status alone reads as a
# malformed request.
TUPLE_GEMINI_AUTH_HINTS: tuple[str, ...] = (
    "api key not valid",
    "api_key_invalid",
    "api key expired",
)


# Reasons a failure of the init-time metadata call is treated as a provider
# outage rather than a configuration error: the client is still returned, so
# a fallback chain can start and serve while the provider is down.
FROZENSET_GEMINI_INIT_TRANSIENT_REASONS: frozenset[AiFallbackReason] = frozenset(
    {
        AiFallbackReason.UNAVAILABLE,
        AiFallbackReason.RATE_LIMITED,
        AiFallbackReason.TIMEOUT,
    }
)


def gemini_init_failure_is_transient(error: Exception) -> bool:
    """
    True when the init-time models.get failed because the provider is down
    or slow (5xx, 429, timeout, refused connection), not because the
    configuration is wrong.

    Args:
        error: What models.get raised.

    Returns:
        True for an outage; False for anything that should stop the build.
    """
    if isinstance(error, TUPLE_HTTP_TIMEOUT_ERRORS):
        # Early return: the request timed out.
        return True
    if isinstance(error, TUPLE_HTTP_TRANSPORT_ERRORS):
        # Early return: the host could not be reached.
        return True
    if isinstance(error, (gexc.ServiceUnavailable, gexc.DeadlineExceeded)):
        # Early return: api_core's outage errors.
        return True
    raw_code: Any = getattr(error, "code", None)
    int_status: int | None = raw_code if isinstance(raw_code, int) else None
    # Normal return: transient only for an outage-class status.
    return (
        int_status is not None
        and classify_gemini_fallback_reason(int_status, str(error))
        in FROZENSET_GEMINI_INIT_TRANSIENT_REASONS
    )


def classify_gemini_fallback_reason(
    status_code: int | None, message: str
) -> AiFallbackReason | None:
    """
    Maps one Google API error to a fallback reason.

    Args:
        status_code: HTTP status probed from the error, if any.
        message: The error's message text.

    Returns:
        The fallback reason, or None when another model would not help.
    """
    str_lower: str = message.lower()
    if status_code == 429 and any(
        hint in str_lower for hint in TUPLE_GEMINI_HARD_QUOTA_HINTS
    ):
        # Early return: a plan or daily quota, which backoff cannot clear.
        return AiFallbackReason.QUOTA_EXHAUSTED
    if (
        status_code in (400, 403)
        and "not supported" in str_lower
        and ("model" in str_lower)
    ):
        # Early return: Gemini reports a retired model as a 400/403.
        return AiFallbackReason.MODEL_UNAVAILABLE
    if status_code == 400 and any(
        hint in str_lower for hint in TUPLE_GEMINI_AUTH_HINTS
    ):
        # Early return: a rejected API key, reported as a 400.
        return AiFallbackReason.AUTH_REJECTED
    # Normal return with the status-only classification.
    return classify_fallback_reason_by_status(status_code)


class AIGoogleBase:
    """
    Shared utils for Google clients.

    Semantics preserved:
    - WARNING on retryable attempts prior to sleeping
    - ERROR on non-retryable failures
    - ERROR when retries are exhausted
    - Jitter via `secrets` (no new deps)

    Usage:
        return self._retry_with_exponential_backoff(lambda: client.call(...))
    """

    # Subclasses may override these directly as attributes.
    max_retries: int = 5
    initial_delay: float = 1.0
    backoff_multiplier: float = 2.0
    max_jitter: float = 1.0  # seconds
    retryable_http_status_codes: ClassVar[set[int]] = {408, 429, 500, 502, 503, 504}
    retryable_message_hints: ClassVar[tuple[str, ...]] = (
        "rate limit",
        "quota",
        "temporarily unavailable",
        "deadline exceeded",
        "backend error",
        "connection reset",
        "network",
    )

    # Markers in str(finish_reason) that mean Gemini declined to answer.
    TUPLE_REFUSAL_FINISH_MARKERS: ClassVar[tuple[str, ...]] = (
        "SAFETY",
        "RECITATION",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "SPII",
    )

    GOOGLE_AUTH_METHOD_API_KEY: ClassVar[str] = "api_key"
    GOOGLE_AUTH_METHOD_SERVICE_ACCOUNT: ClassVar[str] = "service_account"

    def _load_service_account_credentials(self, env_settings: EnvSettings) -> Any:
        """
        Credentials from the key file GOOGLE_APPLICATION_CREDENTIALS names,
        read through EnvSettings so a path set in `.env` works
        the same as an exported one. None when unset, so the Google client
        falls back to Application Default Credentials.

        Raises:
            AiProviderConfigurationValueError: The path is set but the file is
                missing or is not a service account key.
        """
        str_path: str = str(
            env_settings.get_setting(GOOGLE_CREDENTIALS_FILE_SETTING, "") or ""
        ).strip()
        if not str_path:
            # Early return: no key file, so the client uses ADC.
            return None
        from google.oauth2 import service_account

        try:
            credentials: Any = service_account.Credentials.from_service_account_file(
                str_path, scopes=[GOOGLE_CLOUD_PLATFORM_SCOPE]
            )
        except (OSError, ValueError, KeyError) as error:
            raise AiProviderConfigurationValueError(
                f"{GOOGLE_CREDENTIALS_FILE_SETTING}={str_path} could not be loaded "
                f"as a service account key ({error.__class__.__name__}). Point it "
                "at the JSON key file downloaded for the service account."
            ) from error
        # Normal return with the key file's credentials.
        return credentials

    def _engine_token_for_errors(self) -> str | None:
        """
        Names the engine on an error raised while the client is built.

        Returns:
            The class's PROVIDER_ENGINE_TOKEN when it defines one, else what
            the engine's observability resolver returns (google-gemini for
            embeddings, images, and videos; the configured engine for voice),
            else None, as for a bare AIGoogleBase.
        """
        raw_token: Any = getattr(self, "PROVIDER_ENGINE_TOKEN", None)
        if isinstance(raw_token, str) and raw_token:
            # Early return with the engine's declared token.
            return raw_token
        resolver: Any = getattr(self, "_resolve_observability_provider_engine", None)
        if not callable(resolver):
            # Early return: a bare Google client has no engine name.
            return None
        try:
            raw_resolved: Any = resolver()
        except Exception:  # noqa: BLE001 - naming must never hide the error
            # Early return: a half-built engine cannot name itself.
            return None
        # Normal return with the resolved name, or None when it is blank.
        return raw_resolved if isinstance(raw_resolved, str) and raw_resolved else None

    def _vertex_location_hint(self, status_code: int | None) -> str:
        """
        Advice appended to a 404 from Vertex in a regional location, where
        the model exists but is not served; empty otherwise.
        """
        if status_code != 404:
            # Early return: only a missing model gets the hint.
            return ""
        env_settings: EnvSettings = EnvSettings()
        if (
            self._resolve_google_auth_method(env_settings)
            == self.GOOGLE_AUTH_METHOD_API_KEY
        ):
            # Early return: the Gemini API has no locations.
            return ""
        str_location: str = str(
            env_settings.get_setting("GOOGLE_LOCATION", None) or DEFAULT_GOOGLE_LOCATION
        ).strip()
        if str_location.lower() == GOOGLE_LOCATION_GLOBAL:
            # Early return: already on the global endpoint.
            return ""
        # Normal return with the advice.
        return (
            f" Vertex location {str_location!r} does not serve this model; "
            "Gemini 3.x models are served only from the global location. Set "
            "providers.google.location (GOOGLE_LOCATION) to 'global'."
        )

    def _resolve_google_auth_method(
        self,
        env_settings: EnvSettings,
        *,
        use_api_key: bool = False,
    ) -> str:
        """
        Resolves the active Google authentication mode for the current request.

        Args:
            env_settings: Shared environment/settings accessor.
            use_api_key: Explicit override used by legacy call sites.

        Returns:
            Normalized Google auth method token.
        """
        auth_method_value: object = env_settings.get_setting(
            "GOOGLE_AUTH_METHOD",
            self.GOOGLE_AUTH_METHOD_API_KEY,
        )
        auth_method: str = (
            str(auth_method_value).strip().lower()
            if auth_method_value is not None
            else self.GOOGLE_AUTH_METHOD_API_KEY
        )
        if use_api_key or getattr(self, "_str_api_key_override", None):
            # A client built with its own key always authenticates with it.
            return self.GOOGLE_AUTH_METHOD_API_KEY
        if not auth_method:
            return self.GOOGLE_AUTH_METHOD_API_KEY
        return auth_method

    def get_client(
        self,
        model: str,
        *,
        use_api_key: bool = False,
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> genai.Client:
        """
        Initialize the Google Gemini client with either Vertex AI credentials or an API key.

        Parameters
        ----------
        model:
            Model identifier to validate once the client is created.
        use_api_key:
            Backward-compatible explicit override that forces API-key mode.
        base_url:
            Optional API base-URL override (gateways, proxies, local test
            servers), falling back to GOOGLE_GEMINI_BASE_URL_OVERRIDE. Must
            be https:// unless it targets a loopback host. When unset, the
            google-genai SDK resolves its own default, including its native
            GOOGLE_GEMINI_BASE_URL / GOOGLE_VERTEX_BASE_URL variables, which
            this library does not validate.
        api_key:
            Optional API key for this client alone. Passed, the client uses
            API-key auth with it and GOOGLE_GEMINI_API_KEY is not read.
        """

        env_settings: EnvSettings = EnvSettings()
        if api_key is not None:
            if not api_key.strip():
                raise AiProviderConfigurationValueError(
                    "The api_key passed to the Google Gemini client is blank."
                )
            self._str_api_key_override = api_key.strip()
        str_own_key: str | None = getattr(self, "_str_api_key_override", None)
        auth_method: str = self._resolve_google_auth_method(
            env_settings,
            use_api_key=use_api_key,
        )
        str_base_url: str | None = resolve_base_url_override(
            env_settings,
            str_env_key=GOOGLE_BASE_URL_OVERRIDE_SETTING,
            str_explicit=base_url,
        )
        credentials: Any = (
            None
            if auth_method == self.GOOGLE_AUTH_METHOD_API_KEY
            else self._load_service_account_credentials(env_settings)
        )
        dict_http_options: dict[str, Any] = {}
        if str_base_url:
            dict_http_options["base_url"] = str_base_url
        elif auth_method == self.GOOGLE_AUTH_METHOD_API_KEY:
            # Explicit, so the SDK never reads GOOGLE_GEMINI_BASE_URL and
            # sends the key to a host nothing validated.
            dict_http_options["base_url"] = GEMINI_DEVELOPER_BASE_URL
        if (
            auth_method == self.GOOGLE_AUTH_METHOD_API_KEY
            and not os.environ.get(GOOGLE_GENAI_API_VERSION_ENV, "").strip()
        ):
            # google-genai 3.0.0 moved the Gemini Developer API default from
            # v1beta to v1, which lacks preview models, the -latest aliases,
            # and context caching. Pinning v1beta keeps 2.x behavior on every
            # SDK version; GOOGLE_GENAI_API_VERSION, read by the SDK, wins.
            dict_http_options["api_version"] = GEMINI_DEVELOPER_API_VERSION
        dict_client_kwargs: dict[str, Any] = {}
        if dict_http_options:
            dict_client_kwargs["http_options"] = genai.types.HttpOptions(
                **dict_http_options
            )

        try:
            if auth_method == self.GOOGLE_AUTH_METHOD_API_KEY:
                api_key = str_own_key or env_settings.get_setting(
                    "GOOGLE_GEMINI_API_KEY", None
                )
                if not api_key:
                    raise AiProviderConfigurationValueError(
                        "GOOGLE_GEMINI_API_KEY is not configured but API-key auth was selected."
                    )
                client: genai.Client = genai.Client(
                    api_key=api_key, **dict_client_kwargs
                )
            else:
                project_id: str = env_settings.get_setting("GOOGLE_PROJECT_ID", "")
                location: str = (
                    env_settings.get_setting("GOOGLE_LOCATION", None)
                    or DEFAULT_GOOGLE_LOCATION
                )
                client = genai.Client(
                    vertexai=True,
                    project=project_id,
                    location=location,
                    credentials=credentials,
                    **dict_client_kwargs,
                )

            try:
                model_resource: genai.types.Model | None = client.models.get(
                    model=model
                )
                if model_resource is None:
                    _LOGGER.info(
                        "Successfully initialized Google Gemini model: %s",
                        model,
                    )
                else:
                    _LOGGER.info(
                        "Successfully initialized Google Gemini model: %s",
                        model_resource.name,
                    )
                return client
            except TypeError as type_error:
                _LOGGER.error(
                    "Invalid model type for Google Gemini operations: %s",
                    type_error,
                )
                raise RuntimeError(
                    f"Invalid model type for Google Gemini operations: {type_error}"
                ) from type_error
            except Exception as model_error:
                raw_code: Any = getattr(model_error, "code", None)
                int_code: int | None = raw_code if isinstance(raw_code, int) else None
                if (
                    int_code is not None
                    and classify_gemini_fallback_reason(int_code, str(model_error))
                    is AiFallbackReason.AUTH_REJECTED
                ):
                    # A refused key or service account is configuration, not
                    # an outage: typed, so the factory and callers report it
                    # as a provider that is not configured.
                    raise AiProviderConfigurationValueError(
                        f"Google refused the Gemini credentials ({int_code}) "
                        f"while checking model {model!r}: "
                        f"{describe_exception(model_error)}"
                    ) from model_error
                if int_code == 404:
                    # Gemini does not serve this model: the same request error
                    # a 404 raises once the client is built. Whoever named
                    # the model owns the fix, and only the caller knows who
                    # that was, so the status travels with the error.
                    raise AiProviderRequestError(
                        f"Gemini has no model {model!r} (404)."
                        f"{self._vertex_location_hint(int_code)}",
                        status_code=int_code,
                        provider_engine=self._engine_token_for_errors(),
                    ) from model_error
                if gemini_init_failure_is_transient(model_error):
                    # The provider is down, not misconfigured: return the
                    # client so the factory can start; the first request
                    # fails over and the chain's cooldown rests this model.
                    _LOGGER.warning(
                        "Gemini model %s could not be checked at startup "
                        "(provider unavailable: %s); starting anyway.",
                        model,
                        model_error,
                    )
                    return client
                _LOGGER.warning(
                    "Failed to initialize model %s: %s",
                    model,
                    model_error,
                )
                raise

        except AiProviderError:
            # An error this library raised above keeps its type and status.
            raise
        except DefaultCredentialsError as cred_error:
            raise AiProviderConfigurationValueError(
                "Google authentication failed. Please ensure GOOGLE_APPLICATION_CREDENTIALS "
                "environment variable points to a valid service account JSON file, or "
                "set GOOGLE_AUTH_METHOD=api_key with GOOGLE_GEMINI_API_KEY. "
                f"Error: {cred_error}"
            ) from cred_error
        except ValueError as value_error:
            raise AiProviderConfigurationValueError(
                "Invalid or missing configuration for Google Gemini client. "
                "Provide GOOGLE_GEMINI_API_KEY when GOOGLE_AUTH_METHOD=api_key, or set "
                "GOOGLE_APPLICATION_CREDENTIALS / GOOGLE_PROJECT_ID / GOOGLE_LOCATION "
                "for service-account / Vertex AI mode."
            ) from value_error
        except Exception as init_error:
            # In the provider hierarchy (still a RuntimeError), so callers
            # that skip an unavailable provider, such as the router's
            # classifier fallbacks, catch it.
            raise AiProviderRuntimeError(
                f"Failed to initialize Google Gemini client: {init_error}"
            ) from init_error

    def list_models(
        self,
        client: genai.Client,
        *,
        name_filter: str | None = None,
        required_action: str | None = None,
        bool_strip_resource_prefix: bool = False,
        bool_propagate_errors: bool = False,
    ) -> list[str]:
        """
        Return available Gemini model identifiers filtered by substring.

        Args:
            client: Configured google-genai client to query.
            name_filter: Optional substring every returned name must contain.
            required_action: Optional supported_actions entry a model must
                publish (for example "generateContent"). Entries publishing
                no supported_actions are kept: the SDK's Vertex converter
                never populates the field, so absence means "unreported"
                rather than "unsupported".
            bool_strip_resource_prefix: Return bare names ("gemini-2.5-flash")
                instead of full resource names ("models/gemini-2.5-flash").
            bool_propagate_errors: Raise the listing failure instead of
                logging it and returning an empty list, so a caller that
                distinguishes "listing failed" from "listing was empty" can.

        Returns:
            Model identifiers matching every supplied filter.
        """

        list_model_names: list[str] = []
        try:
            # The for loop handles paging automatically
            list_models: pagers.Pager = client.models.list()
            for model_metadata in list_models:
                model_name: str = getattr(model_metadata, "name", "")
                if not model_name:
                    continue
                if name_filter and name_filter not in model_name:
                    continue
                if required_action is not None:
                    list_actions: list[str] = list(
                        getattr(model_metadata, "supported_actions", None) or []
                    )
                    if list_actions and required_action not in list_actions:
                        continue
                if bool_strip_resource_prefix:
                    model_name = model_name.rsplit("/", 1)[-1]
                list_model_names.append(model_name)
        except Exception as model_error:
            if bool_propagate_errors:
                raise
            _LOGGER.warning(
                "Failed to list Google Gemini models: %s",
                model_error,
            )
        return list_model_names

    def _retry_with_exponential_backoff(
        self,
        operation: Callable[[], T],
        *,
        max_retries: int | None = None,
        initial_delay: float | None = None,
        backoff_multiplier: float | None = None,
        max_jitter: float | None = None,
    ) -> T:
        """
        Execute `operation()` with exponential backoff on transient Google/HTTP errors.

        Parameters
        ----------
        operation : Callable[[], T]
            Zero-argument callable performing the API call.
        max_retries, initial_delay, backoff_multiplier, max_jitter :
            Optional per-call overrides; otherwise instance attributes are used.
        logger : logging.Logger | None
            Optional explicit logger; defaults to module-level _LOGGER.

        Returns
        -------
        T : Result from `operation()`.

        Raises
        ------
        Exception : Re-raises last exception on non-retryable or after exhaustion.
        """

        effective_max_retries: int = (
            max_retries if max_retries is not None else self.max_retries
        )
        effective_initial_delay: float = (
            initial_delay if initial_delay is not None else self.initial_delay
        )
        effective_backoff_multiplier: float = (
            backoff_multiplier
            if backoff_multiplier is not None
            else self.backoff_multiplier
        )
        effective_max_jitter: float = (
            max_jitter if max_jitter is not None else self.max_jitter
        )

        def _extract_status_code(error: Exception) -> int | None:
            status_code: int | None = None

            if hasattr(error, "code"):
                error_any: Any = error
                code_value = error_any.code
                if isinstance(code_value, int):
                    status_code = code_value
                elif hasattr(code_value, "value"):
                    value_candidate = code_value.value
                    if isinstance(value_candidate, int):
                        status_code = value_candidate

            if status_code is None and hasattr(error, "status"):
                error_any = error
                status_value = error_any.status
                if isinstance(status_value, int):
                    status_code = status_value
                elif isinstance(status_value, str) and status_value.isdigit():
                    status_code = int(status_value)

            if status_code is None and hasattr(error, "response"):
                error_any = error
                response = error_any.response
                if response is not None and hasattr(response, "status_code"):
                    status_candidate = response.status_code
                    if isinstance(status_candidate, int):
                        status_code = status_candidate
                    elif (
                        isinstance(status_candidate, str) and status_candidate.isdigit()
                    ):
                        status_code = int(status_candidate)

            return status_code

        def _cannot_recover(status_code: int | None, message_text: str) -> bool:
            reason: AiFallbackReason | None = classify_gemini_fallback_reason(
                status_code, message_text
            )
            return reason in (
                AiFallbackReason.QUOTA_EXHAUSTED,
                AiFallbackReason.MODEL_UNAVAILABLE,
                AiFallbackReason.AUTH_REJECTED,
            )

        def _should_retry_message(message_text: str) -> bool:
            lower_text: str = message_text.lower()
            return any(hint in lower_text for hint in self.retryable_message_hints)

        def _retry_later(
            exception: Exception,
            *,
            warning_context: str,
            exhaustion_context: str,
        ) -> None:
            nonlocal attempt_index

            if attempt_index >= effective_max_retries:
                _LOGGER.error(
                    "%s retries exhausted after %d attempts: %s",
                    exhaustion_context,
                    effective_max_retries,
                    describe_exception(exception),
                )
                raise RuntimeError(
                    f"{exhaustion_context} retries exhausted after {effective_max_retries} attempts: {exception}"
                ) from exception

            base_delay: float = effective_initial_delay * (
                effective_backoff_multiplier**attempt_index
            )
            jitter_fraction: float = secrets.randbelow(1_000_000) / 1_000_000.0
            sleep_seconds: float = base_delay + (jitter_fraction * effective_max_jitter)

            _LOGGER.warning(
                "%s on attempt %d/%d: %s. Retrying in %.2fs...",
                warning_context,
                attempt_index + 1,
                effective_max_retries,
                describe_exception(exception),
                sleep_seconds,
            )
            time.sleep(sleep_seconds)
            attempt_index += 1

        attempt_index: int = 0
        while True:
            try:
                return operation()

            # --- Explicit non-retryable Google API classes ---
            except (
                gexc.InvalidArgument,
                gexc.PermissionDenied,
                gexc.Unauthenticated,
            ) as exc:
                status_code: int | None = _extract_status_code(exc)
                _LOGGER.error(
                    "Non-retryable Google API error%s: %s",
                    f" ({status_code})" if status_code is not None else "",
                    describe_exception(exc),
                )
                raise RuntimeError(
                    f"Google API error{f' ({status_code})' if status_code is not None else ''}: {exc}"
                ) from exc

            # --- Canonical retryable Google API classes ---
            except (
                gexc.ResourceExhausted,  # 429 / quota
                gexc.ServiceUnavailable,  # 503
                gexc.DeadlineExceeded,  # 504-ish
                gexc.InternalServerError,  # 500
                gexc.Aborted,  # safe to retry
                gexc.RetryError,  # wrapped retries
            ) as exc:
                if _cannot_recover(_extract_status_code(exc), str(exc)):
                    # Early exit: a daily quota, so backoff is wasted.
                    raise RuntimeError(f"Google API error: {exc}") from exc
                _retry_later(
                    exc,
                    warning_context="Retryable Google API error",
                    exhaustion_context="Google API",
                )

            # --- Other Google API errors with status/message available ---
            except gexc.GoogleAPICallError as api_error:
                status_code: int | None = _extract_status_code(api_error)

                if status_code == 403:
                    _LOGGER.error(
                        "Google access forbidden (403): %s. Check IAM permissions and that the relevant API is enabled.",
                        describe_exception(api_error),
                    )
                    raise RuntimeError(
                        "Access forbidden (403) when calling Google API. Verify IAM permissions and API enablement."
                    ) from api_error

                message_text: str = str(api_error)
                if (
                    status_code in self.retryable_http_status_codes
                    or _should_retry_message(message_text)
                ):
                    _retry_later(
                        api_error,
                        warning_context="Transient Google API error",
                        exhaustion_context="Google API",
                    )
                    continue

                _LOGGER.error(
                    "Non-retryable Google API error%s: %s",
                    f" ({status_code})" if status_code is not None else "",
                    describe_exception(api_error),
                )
                raise RuntimeError(
                    f"Google API error{f' ({status_code})' if status_code is not None else ''}: {api_error}"
                ) from api_error

            # --- Gemini python client errors ---
            except gerr.ServerError as gemini_server_error:
                _retry_later(
                    gemini_server_error,
                    warning_context="Google Gemini server error",
                    exhaustion_context="Google Gemini server error",
                )

            except gerr.ClientError as gemini_error:
                status_code: int | None = _extract_status_code(gemini_error)

                if status_code == 403:
                    _LOGGER.error(
                        "Google Gemini access forbidden (403): %s. Possibly due to the Vertex AI API not being enabled or insufficient IAM permissions.",
                        describe_exception(gemini_error),
                    )
                    raise RuntimeError(
                        "Access forbidden (403) when calling Google Gemini. Verify IAM permissions and API enablement."
                    ) from gemini_error

                message_text_gemini: str = str(gemini_error)
                str_hint: str = self._vertex_location_hint(status_code)
                if _cannot_recover(status_code, message_text_gemini):
                    # Early exit: quota or model gone, so backoff is wasted.
                    # Wrapped like the non-retryable branch below, so the
                    # public exception type does not change.
                    raise RuntimeError(
                        f"Google Gemini error{f' ({status_code})' if status_code is not None else ''}: {gemini_error}{str_hint}"
                    ) from gemini_error
                if (
                    status_code in self.retryable_http_status_codes
                    or _should_retry_message(message_text_gemini)
                ):
                    _retry_later(
                        gemini_error,
                        warning_context="Transient Google Gemini error",
                        exhaustion_context="Google Gemini",
                    )
                    continue

                _LOGGER.error(
                    "Non-retryable Google Gemini error%s: %s%s",
                    f" ({status_code})" if status_code is not None else "",
                    describe_exception(gemini_error),
                    str_hint,
                )
                raise RuntimeError(
                    f"Google Gemini error{f' ({status_code})' if status_code is not None else ''}: {gemini_error}{str_hint}"
                ) from gemini_error

            except gerr.APIError as gemini_api_error:
                status_code_api: int | None = _extract_status_code(gemini_api_error)
                message_text_api: str = str(gemini_api_error)

                if _cannot_recover(status_code_api, message_text_api):
                    # Early exit: quota or model gone, so backoff is wasted.
                    raise RuntimeError(
                        f"Google Gemini API error{f' ({status_code_api})' if status_code_api is not None else ''}: {gemini_api_error}"
                    ) from gemini_api_error
                if (
                    status_code_api in self.retryable_http_status_codes
                    or _should_retry_message(message_text_api)
                ):
                    _retry_later(
                        gemini_api_error,
                        warning_context="Transient Google Gemini API error",
                        exhaustion_context="Google Gemini API",
                    )
                    continue

                _LOGGER.error(
                    "Non-retryable Google Gemini API error%s: %s",
                    f" ({status_code_api})" if status_code_api is not None else "",
                    describe_exception(gemini_api_error),
                )
                raise RuntimeError(
                    f"Google Gemini API error{f' ({status_code_api})' if status_code_api is not None else ''}: {gemini_api_error}"
                ) from gemini_api_error

            # --- Anything else: non-retryable ---
            except Exception as unexpected:
                _LOGGER.error(
                    "Unexpected non-retryable error: %s",
                    describe_exception(unexpected),
                )
                raise

    @staticmethod
    def _google_configured_project_id() -> str | None:
        """Returns the configured GCP project id, when one is set."""
        from ai_api_unified.util.env_settings import EnvSettings

        raw_project_id = EnvSettings().get_setting("GOOGLE_PROJECT_ID", "")
        str_project_id: str = str(raw_project_id or "").strip()
        # Normal return with the configured project id or None.
        return str_project_id or None

    def _get_org_info_provider(self) -> "AIProviderOrgInfoGoogle":
        """
        Builds Google attribution identity from configuration.

        Google's Developer (api_key) endpoint exposes no caller identity,
        and project display-name lookup would require the Cloud Resource
        Manager API and credentials this library does not carry — so
        attribution uses the configured GOOGLE_PROJECT_ID as the org id,
        with no org name.
        """
        str_project_id: str | None = self._google_configured_project_id()
        if str_project_id:
            # Normal return with the configured project identity.
            return AIProviderOrgInfoGoogle(
                org_id=str_project_id,
                org_name=None,
                source=ORG_INFO_SOURCE_CONFIGURATION,
            )
        # Normal return declaring no identity in api_key-only configurations.
        return AIProviderOrgInfoGoogle(source=ORG_INFO_SOURCE_NONE)

    def _get_org_info_capability_provider(self) -> AIProviderOrgInfoCapability:
        """Declares Google org-identity resolvability as configured."""
        bool_has_project: bool = self._google_configured_project_id() is not None
        # Normal return with the configured capability declaration.
        return AIProviderOrgInfoCapability(
            supports_org_id=bool_has_project,
            supports_org_name=False,
            requirement=(
                "project display-name lookup is not supported; attribution "
                "uses the GCP project id"
                if bool_has_project
                else "set GOOGLE_PROJECT_ID (service-account mode) to "
                "attribute by GCP project id"
            ),
        )


class AIProviderOrgInfoGoogle(AIProviderOrgInfoBase):
    """Google attribution identity: the configured GCP project id."""
