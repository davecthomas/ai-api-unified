# ai_typesafe_jev_classifier.py
"""
Classification through TypeSafe's Jev model (the `jev` engine).

Jev is a "System One" model: it reads a state and answers typed questions,
writing no text. This engine sends one Choice question per call to
`POST https://api.typesafe.ai/v1/systemone` and maps the answer's choice,
confidence and probabilities onto AIClassificationResult. The contract is
TypeSafe's own API reference (docs.typesafe.ai, read 2026-11-29):

    request:  {"model": "jev-latest", "state": <text>,
               "questions": {<name>: {"type": "choice",
                                      "instructions": <text>,
                                      "criteria": {<option>: <description>}}}}
    response: {"model": "jev-1.14.0",
               "answers": {<name>: {"type": "choice", "choice": <option>,
                                    "confidence": <0..1>,
                                    "probabilities": {<option>: <0..1>}}},
               "usage": {"input_tokens": <n>, "output_tokens": <n>}}

Only Choice is offered here, which is what the router asks. Jev's Score and
yes/no (Noul) questions are not mapped yet, so classify_score and
classify_predicate raise AiProviderCapabilityUnsupportedError.

Auth is `Authorization: Bearer <TYPESAFE_API_KEY>`. The call uses httpx, a
core dependency, so the engine needs no extra. TYPESAFE_BASE_URL_OVERRIDE
points it at another host (https required except for loopback).

Pricing: input tokens only, $0.042 per million for every Jev version, under
the registry provider "typesafe". `jev-latest` moves to new versions, so the
result records the versioned model that answered; pin a version (for
example `jev-1.13.0`) where thresholds must stay stable.
"""

from __future__ import annotations

import math
from typing import Any, ClassVar

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError

from ..ai_base import (
    AIBaseClassifier,
    AIClassificationChoice,
    AIClassificationResult,
    AIClassifierCapabilitiesBase,
    AITokenUsage,
    resolve_base_url_override,
)
from ..ai_provider_exceptions import (
    AiFallbackReason,
    AiProviderRequestError,
    classify_fallback_reason_by_status,
    classify_transport_fallback_reason,
)
from ..middleware.observability_runtime import (
    TOKEN_COUNT_SOURCE_ESTIMATED,
    TOKEN_COUNT_SOURCE_PROVIDER,
)
from ..pricing.pricing_registry import (
    PROVIDER_TYPESAFE,
    enforce_model_lifecycle,
    get_model_pricing,
)
from ..util.env_settings import EnvSettings

JEV_ENGINE_TOKEN: str = "jev"
JEV_DEFAULT_MODEL: str = "jev-latest"
JEV_DEFAULT_BASE_URL: str = "https://api.typesafe.ai"
JEV_SYSTEM_ONE_PATH: str = "/v1/systemone"
JEV_MODELS_PATH: str = "/v1/models"
TYPESAFE_API_KEY_SETTING: str = "TYPESAFE_API_KEY"
TYPESAFE_BASE_URL_OVERRIDE_SETTING: str = "TYPESAFE_BASE_URL_OVERRIDE"
# Models TypeSafe lists as current (docs.typesafe.ai/models), plus aliases.
TUPLE_JEV_MODELS: tuple[str, ...] = (
    "jev-latest",
    "jev-1.14.0",
    "jev-1.13.0",
)
# A Choice question takes at most 255 options.
JEV_MAX_CHOICES: int = 255
# Used when no per-call timeout is given; TypeSafe's integrations use 3 s.
JEV_DEFAULT_TIMEOUT_SECONDS: float = 10.0
# Rough tokens-per-character ratio, only when a response carries no usage.
JEV_CHARS_PER_TOKEN_ESTIMATE: int = 4
STR_QUESTION_NAME: str = "answer"
STR_DEFAULT_CHOICE_INSTRUCTIONS: str = "Which option best describes the input?"
# 402 is not in TypeSafe's reference; a payment-required answer means the
# account is out of credit, as on other providers.
INT_STATUS_PAYMENT_REQUIRED: int = 402


class _JevChoiceAnswer(BaseModel):
    """One Choice answer; tolerant of fields not read here."""

    model_config = ConfigDict(extra="allow")

    type: str
    choice: str | None = None
    confidence: float | None = None
    probabilities: dict[str, float] | None = None


class _JevResponse(BaseModel):
    """A System One response; tolerant of fields not read here."""

    model_config = ConfigDict(extra="allow")

    model: str | None = None
    answers: dict[str, _JevChoiceAnswer]
    usage: dict[str, Any] | None = None


class AiTypeSafeJevClassifier(AIBaseClassifier):
    """
    Classifies through TypeSafe's Jev model.

    Args:
        model: Jev model or alias; blank means jev-latest.
        engine: Accepted for factory uniformity; ignored.
        base_url: Optional API base-URL override.
        api_key: Optional key for this client alone; omitted means
            TYPESAFE_API_KEY from the settings.

    Raises:
        ValueError: No key is configured.
    """

    PROVIDER_ENGINE_TOKEN: ClassVar[str] = JEV_ENGINE_TOKEN
    PROVIDER_DISPLAY_NAME: ClassVar[str] = "TypeSafe Jev"
    PROVIDER_VENDOR_TYPESAFE: ClassVar[str] = PROVIDER_TYPESAFE

    def __init__(
        self,
        model: str | None = None,
        *,
        engine: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        super().__init__(model=(model or "").strip() or JEV_DEFAULT_MODEL)
        env: EnvSettings = EnvSettings()
        str_key: str = (
            api_key.strip()
            if api_key is not None
            else str(env.get_setting(TYPESAFE_API_KEY_SETTING, "") or "").strip()
        )
        if not str_key:
            raise ValueError(
                "The api_key passed to the TypeSafe Jev client is blank."
                if api_key is not None
                else f"{TYPESAFE_API_KEY_SETTING} environment variable must be set."
            )
        self._str_api_key: str = str_key
        self.base_url: str = (
            resolve_base_url_override(
                env,
                str_env_key=TYPESAFE_BASE_URL_OVERRIDE_SETTING,
                str_explicit=base_url,
            )
            or JEV_DEFAULT_BASE_URL
        ).rstrip("/")
        self._client: httpx.Client = httpx.Client(
            base_url=self.base_url, headers=self._headers()
        )
        self._async_client: httpx.AsyncClient | None = None
        enforce_model_lifecycle(PROVIDER_TYPESAFE, str(self.model))

    def _headers(self) -> dict[str, str]:
        # Normal return with the request headers; the key stays off the repr.
        return {
            "Authorization": f"Bearer {self._str_api_key}",
            "Content-Type": "application/json",
        }

    def __repr__(self) -> str:
        # Normal return naming the model only; the key never appears.
        return f"AiTypeSafeJevClassifier(model={self.model!r})"

    @property
    def async_client(self) -> httpx.AsyncClient:
        """The lazily created async HTTP client."""
        if self._async_client is None:
            self._async_client = httpx.AsyncClient(
                base_url=self.base_url, headers=self._headers()
            )
        # Normal return with the shared async client.
        return self._async_client

    @property
    def list_model_names(self) -> list[str]:
        """Jev models and aliases TypeSafe lists as current."""
        # Normal return with the catalog.
        return list(TUPLE_JEV_MODELS)

    @property
    def capabilities(self) -> AIClassifierCapabilitiesBase:
        """Choice only, async, priced from the registry's TypeSafe entry."""
        # Normal return with the Jev descriptor.
        return AIClassifierCapabilitiesBase(
            supports_choice=True,
            supports_predicate=False,
            supports_score=False,
            supports_images=False,
            supports_async=True,
            max_choices=JEV_MAX_CHOICES,
            pricing=get_model_pricing(PROVIDER_TYPESAFE, str(self.model)),
        )

    def _resolve_observability_provider_vendor(self) -> str:
        # Normal return: cost events price this call under TypeSafe.
        return self.PROVIDER_VENDOR_TYPESAFE

    def _resolve_observability_provider_engine(self) -> str:
        # Normal return with the engine token.
        return self.PROVIDER_ENGINE_TOKEN

    def _resolve_observability_model_name(self) -> str | None:
        # Normal return with the configured model, which the registry prices.
        return str(self.model)

    # ── Provider hooks ──────────────────────────────────────────────────────

    def _classify_choice_provider(
        self,
        str_text: str,
        list_choices: list[AIClassificationChoice],
        *,
        instructions: str | None,
        request_timeout_seconds: float | None,
    ) -> AIClassificationResult:
        dict_body: dict[str, Any] = self._body(str_text, list_choices, instructions)
        try:
            response: httpx.Response = self._client.post(
                JEV_SYSTEM_ONE_PATH,
                json=dict_body,
                timeout=request_timeout_seconds or JEV_DEFAULT_TIMEOUT_SECONDS,
            )
        except httpx.HTTPError as exception:
            raise self._transport_error(exception) from exception
        # Normal return with the mapped answer.
        return self._map_choice(response, dict_body)

    async def _aclassify_choice_provider(
        self,
        str_text: str,
        list_choices: list[AIClassificationChoice],
        *,
        instructions: str | None,
        request_timeout_seconds: float | None,
    ) -> AIClassificationResult:
        dict_body: dict[str, Any] = self._body(str_text, list_choices, instructions)
        try:
            response: httpx.Response = await self.async_client.post(
                JEV_SYSTEM_ONE_PATH,
                json=dict_body,
                timeout=request_timeout_seconds or JEV_DEFAULT_TIMEOUT_SECONDS,
            )
        except httpx.HTTPError as exception:
            raise self._transport_error(exception) from exception
        # Normal return with the mapped answer.
        return self._map_choice(response, dict_body)

    # ── Request and response ────────────────────────────────────────────────

    def _body(
        self,
        str_text: str,
        list_choices: list[AIClassificationChoice],
        instructions: str | None,
    ) -> dict[str, Any]:
        """The System One request for one Choice question."""
        # Normal return with the request body. A blank description is sent
        # as null, which Jev reads as "interpret the option by its name".
        return {
            "model": str(self.model),
            "state": str_text,
            "questions": {
                STR_QUESTION_NAME: {
                    "type": "choice",
                    "instructions": instructions or STR_DEFAULT_CHOICE_INSTRUCTIONS,
                    "criteria": {
                        choice.value: choice.description or None
                        for choice in list_choices
                    },
                }
            },
        }

    def _transport_error(self, exception: httpx.HTTPError) -> AiProviderRequestError:
        """A failure before any status arrived, as the typed request error."""
        bool_timeout: bool = isinstance(exception, httpx.TimeoutException)
        # Normal return with the typed error.
        return AiProviderRequestError(
            f"{self.PROVIDER_DISPLAY_NAME} request failed before a status was "
            f"available: {type(exception).__name__}",
            status_code=None,
            provider_engine=self.PROVIDER_ENGINE_TOKEN,
            fallback_reason=classify_transport_fallback_reason(bool_timeout),
        )

    def _status_error(self, response: httpx.Response) -> AiProviderRequestError:
        """
        A non-200 answer as the typed request error. The body's `detail` is
        quoted only for 400 and 422, which TypeSafe documents; it describes
        the request, never the key.
        """
        int_status: int = response.status_code
        reason: AiFallbackReason | None = (
            AiFallbackReason.QUOTA_EXHAUSTED
            if int_status == INT_STATUS_PAYMENT_REQUIRED
            else classify_fallback_reason_by_status(int_status)
        )
        str_detail: str = ""
        if int_status in (400, 422):
            try:
                str_detail = f": {str(response.json().get('detail'))[:300]}"
            except Exception:
                str_detail = ""
        # Normal return with the typed error.
        return AiProviderRequestError(
            f"{self.PROVIDER_DISPLAY_NAME} request failed with status "
            f"{int_status}{str_detail}",
            status_code=int_status,
            provider_engine=self.PROVIDER_ENGINE_TOKEN,
            fallback_reason=reason,
        )

    def _map_choice(
        self, response: httpx.Response, dict_body: dict[str, Any]
    ) -> AIClassificationResult:
        """Maps a System One response onto the classification result."""
        if response.status_code != 200:
            raise self._status_error(response)
        try:
            parsed: _JevResponse = _JevResponse.model_validate(response.json())
        except (ValueError, ValidationError) as exception:
            raise AiProviderRequestError(
                f"{self.PROVIDER_DISPLAY_NAME} returned a response that is not a "
                "System One answer.",
                status_code=response.status_code,
                provider_engine=self.PROVIDER_ENGINE_TOKEN,
                fallback_reason=None,
            ) from exception
        answer: _JevChoiceAnswer | None = parsed.answers.get(STR_QUESTION_NAME)
        set_options: set[str] = set(
            dict_body["questions"][STR_QUESTION_NAME]["criteria"]
        )
        bool_refused: bool = (
            answer is None
            or answer.type != "choice"
            or not answer.choice
            or answer.choice not in set_options
        )
        usage, str_source = self._usage(parsed, dict_body)
        # Normal return with the mapped result.
        return AIClassificationResult(
            question_type="choice",
            choice=None if bool_refused or answer is None else answer.choice,
            confidence=answer.confidence if answer is not None else None,
            probabilities=(
                {str(key): float(value) for key, value in answer.probabilities.items()}
                if answer is not None and answer.probabilities
                else None
            ),
            refused=bool_refused,
            raw_text=answer.model_dump_json() if answer is not None else "",
            usage=usage,
            token_source=str_source,
            provider_engine=self.PROVIDER_ENGINE_TOKEN,
            # The versioned model that answered; jev-latest moves.
            model_name=parsed.model or str(self.model),
        )

    @staticmethod
    def _usage(
        parsed: _JevResponse, dict_body: dict[str, Any]
    ) -> tuple[AITokenUsage, str]:
        """Provider usage when present, else an estimate from the request."""
        raw_input: Any = (parsed.usage or {}).get("input_tokens")
        if isinstance(raw_input, int):
            # Early return with the provider's count; output is free.
            return (
                AITokenUsage(
                    input_tokens=raw_input, output_tokens=0, total_tokens=raw_input
                ),
                TOKEN_COUNT_SOURCE_PROVIDER,
            )
        question: dict[str, Any] = dict_body["questions"][STR_QUESTION_NAME]
        str_request: str = " ".join(
            [
                str(dict_body["state"]),
                str(question["instructions"]),
                *(
                    f"{key} {value or ''}"
                    for key, value in question["criteria"].items()
                ),
            ]
        )
        int_estimate: int = max(
            1, math.ceil(len(str_request) / JEV_CHARS_PER_TOKEN_ESTIMATE)
        )
        # Normal return with the estimate.
        return (
            AITokenUsage(
                input_tokens=int_estimate, output_tokens=0, total_tokens=int_estimate
            ),
            TOKEN_COUNT_SOURCE_ESTIMATED,
        )
