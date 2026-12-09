# ai_google_gemini_decisions_classifier.py
"""
Classification through Google's Gemini Decisions API.

The Decisions API (POST /v1beta/decisions, model gemini-decision-1) answers
closed questions about one input: pick one of the given options (a "choice"
question), say whether a condition holds (a "noul" question), or rate the
input on an ordered rubric (a "score" question). Every answer carries
calibrated probabilities. Output tokens are free; input bills once per
request at one rate for every modality.

Only the Gemini Developer API serves it, not Vertex AI, so this engine always
authenticates with a Gemini API key, whatever GOOGLE_AUTH_METHOD says. The
call goes through google-genai's `client.decisions`, which arrived in
google-genai 3.2.0; an older SDK fails construction with an upgrade hint.

Metering: the response carries `usage.total_input_tokens`; when it does not,
the engine estimates input tokens from the request text and reports
`token_source="estimated"` so the cost event is never silently zero.
"""

from __future__ import annotations

import math
from typing import Any, ClassVar

from google import genai

from ..ai_base import (
    AIBaseClassifier,
    AIClassificationChoice,
    AIClassificationLevel,
    AIClassificationResult,
    AIClassifierCapabilitiesBase,
    AITokenUsage,
)
from ..ai_google_base import (
    GEMINI_DEVELOPER_API_VERSION,
    AIGoogleBase,
    classify_gemini_fallback_reason,
)
from ..ai_provider_exceptions import (
    AiProviderConfigurationValueError,
    AiProviderRequestError,
    classify_transport_fallback_reason,
)
from ..middleware.observability_runtime import (
    TOKEN_COUNT_SOURCE_ESTIMATED,
    TOKEN_COUNT_SOURCE_PROVIDER,
)
from ..pricing.pricing_registry import (
    PROVIDER_GOOGLE,
    enforce_model_lifecycle,
    get_model_pricing,
)
from ..util.env_settings import EnvSettings
from ..util.sdk_http import TUPLE_HTTP_TIMEOUT_ERRORS, TUPLE_HTTP_TRANSPORT_ERRORS

GEMINI_DECISIONS_DEFAULT_MODEL: str = "gemini-decision-1"
# Models the Decisions API serves. One so far.
FROZENSET_GEMINI_DECISIONS_MODELS: frozenset[str] = frozenset(
    {GEMINI_DECISIONS_DEFAULT_MODEL}
)
# The API accepts 2 to 255 options per choice question.
GEMINI_DECISIONS_MAX_CHOICES: int = 255
# First google-genai release with client.decisions.
GEMINI_DECISIONS_MIN_SDK_VERSION: str = "3.2.0"
# Rough tokens-per-character ratio for English text, used only when the
# response carries no usage block.
GEMINI_DECISIONS_CHARS_PER_TOKEN_ESTIMATE: int = 4
# The one question each call asks, keyed by this caller-chosen id.
STR_QUESTION_ID: str = "answer"

STR_DEFAULT_CHOICE_INSTRUCTIONS: str = "Which option best describes the input?"
STR_DEFAULT_SCORE_INSTRUCTIONS: str = "Rate the input on the scale, lowest level first."

# SDK error class names, matched by name: google-genai raises these from a
# private module whose path is not a stable import.
STR_SDK_TIMEOUT_ERROR: str = "APITimeoutError"
STR_SDK_CONNECTION_ERROR: str = "APIConnectionError"


def _mro_names(exception: BaseException) -> set[str]:
    """Class names in the exception's hierarchy."""
    # Normal return with every class name the exception inherits.
    return {klass.__name__ for klass in type(exception).__mro__}


class AiGoogleGeminiDecisionsClassifier(AIGoogleBase, AIBaseClassifier):
    """
    Classifies through the Gemini Decisions API.

    AIGoogleBase comes first so its org-identity hooks override AIBase's
    no-op defaults; it has no __init__, so AIBaseClassifier's runs.

    Args:
        model: Decisions model; blank means gemini-decision-1.
        engine: Accepted for factory uniformity; ignored.
        base_url: Optional API base-URL override.
        api_key: Gemini API key for this client alone; GOOGLE_GEMINI_API_KEY
            is not read when it is given.
    """

    PROVIDER_ENGINE_TOKEN: ClassVar[str] = "google-gemini-decisions"
    PROVIDER_DISPLAY_NAME: ClassVar[str] = "Gemini Decisions"

    def __init__(
        self,
        model: str | None = None,
        *,
        engine: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        AIBaseClassifier.__init__(
            self, model=(model or "").strip() or GEMINI_DECISIONS_DEFAULT_MODEL
        )
        enforce_model_lifecycle(PROVIDER_GOOGLE, str(self.model))
        if not hasattr(genai.Client, "decisions"):
            raise AiProviderConfigurationValueError(
                f"{self.PROVIDER_DISPLAY_NAME} needs google-genai "
                f"{GEMINI_DECISIONS_MIN_SDK_VERSION} or later; the installed "
                f"version has no Decisions API. Upgrade with: "
                f"poetry add 'google-genai>={GEMINI_DECISIONS_MIN_SDK_VERSION}'"
            )
        if (
            api_key is None
            and not str(
                EnvSettings().get_setting("GOOGLE_GEMINI_API_KEY", "") or ""
            ).strip()
        ):
            raise AiProviderConfigurationValueError(
                f"{self.PROVIDER_DISPLAY_NAME} needs GOOGLE_GEMINI_API_KEY: only "
                "the Gemini Developer API serves it, so service-account "
                "(Vertex AI) credentials cannot call it."
            )
        # use_api_key: Vertex AI does not serve Decisions, so a process set
        # to service-account auth still calls it with the API key.
        self.client: genai.Client = self.get_client(
            model=str(self.model),
            use_api_key=True,
            base_url=base_url,
            api_key=api_key,
        )

    @property
    def pricing_model_key(self) -> str:
        """Registry key the call is priced under: the model itself."""
        # Normal return with the model name.
        return str(self.model)

    @property
    def list_model_names(self) -> list[str]:
        """Models the Decisions API serves."""
        # Normal return with the sorted catalog.
        return sorted(FROZENSET_GEMINI_DECISIONS_MODELS)

    @property
    def capabilities(self) -> AIClassifierCapabilitiesBase:
        """Every question type, async, up to 255 options, priced per input."""
        # Normal return with the Decisions descriptor.
        return AIClassifierCapabilitiesBase(
            supports_choice=True,
            supports_predicate=True,
            supports_score=True,
            supports_images=False,
            supports_async=True,
            max_choices=GEMINI_DECISIONS_MAX_CHOICES,
            pricing=get_model_pricing(PROVIDER_GOOGLE, self.pricing_model_key),
        )

    def _resolve_observability_provider_engine(self) -> str:
        # Normal return with the engine token.
        return self.PROVIDER_ENGINE_TOKEN

    def _resolve_observability_model_name(self) -> str | None:
        # Cost events look pricing up by model name.
        return self.pricing_model_key

    # ── Provider hooks ──────────────────────────────────────────────────────

    def _classify_choice_provider(
        self,
        str_text: str,
        list_choices: list[AIClassificationChoice],
        *,
        instructions: str | None,
        request_timeout_seconds: float | None,
    ) -> AIClassificationResult:
        dict_question: dict[str, Any] = self._choice_question(
            list_choices, instructions
        )
        response: Any = self._create(str_text, dict_question, request_timeout_seconds)
        # Normal return with the mapped answer.
        return self._map_choice_answer(response, str_text, dict_question)

    def _classify_predicate_provider(
        self,
        str_text: str,
        *,
        instructions: str,
        request_timeout_seconds: float | None,
    ) -> AIClassificationResult:
        dict_question: dict[str, Any] = self._predicate_question(instructions)
        response: Any = self._create(str_text, dict_question, request_timeout_seconds)
        # Normal return with the mapped answer.
        return self._map_predicate_answer(response, str_text, dict_question)

    def _classify_score_provider(
        self,
        str_text: str,
        list_levels: list[AIClassificationLevel],
        *,
        instructions: str | None,
        request_timeout_seconds: float | None,
    ) -> AIClassificationResult:
        dict_question: dict[str, Any] = self._score_question(list_levels, instructions)
        response: Any = self._create(str_text, dict_question, request_timeout_seconds)
        # Normal return with the mapped answer.
        return self._map_score_answer(response, str_text, dict_question, list_levels)

    async def _aclassify_choice_provider(
        self,
        str_text: str,
        list_choices: list[AIClassificationChoice],
        *,
        instructions: str | None,
        request_timeout_seconds: float | None,
    ) -> AIClassificationResult:
        dict_question: dict[str, Any] = self._choice_question(
            list_choices, instructions
        )
        response: Any = await self._acreate(
            str_text, dict_question, request_timeout_seconds
        )
        # Normal return with the mapped answer.
        return self._map_choice_answer(response, str_text, dict_question)

    async def _aclassify_predicate_provider(
        self,
        str_text: str,
        *,
        instructions: str,
        request_timeout_seconds: float | None,
    ) -> AIClassificationResult:
        dict_question: dict[str, Any] = self._predicate_question(instructions)
        response: Any = await self._acreate(
            str_text, dict_question, request_timeout_seconds
        )
        # Normal return with the mapped answer.
        return self._map_predicate_answer(response, str_text, dict_question)

    async def _aclassify_score_provider(
        self,
        str_text: str,
        list_levels: list[AIClassificationLevel],
        *,
        instructions: str | None,
        request_timeout_seconds: float | None,
    ) -> AIClassificationResult:
        dict_question: dict[str, Any] = self._score_question(list_levels, instructions)
        response: Any = await self._acreate(
            str_text, dict_question, request_timeout_seconds
        )
        # Normal return with the mapped answer.
        return self._map_score_answer(response, str_text, dict_question, list_levels)

    # ── Request shaping ─────────────────────────────────────────────────────

    @staticmethod
    def _choice_question(
        list_choices: list[AIClassificationChoice], instructions: str | None
    ) -> dict[str, Any]:
        # Normal return with the choice question: option id -> description.
        return {
            "type": "choice",
            "instructions": instructions or STR_DEFAULT_CHOICE_INSTRUCTIONS,
            "criteria": {choice.value: choice.description for choice in list_choices},
        }

    @staticmethod
    def _predicate_question(instructions: str) -> dict[str, Any]:
        # Normal return with the yes/no ("noul") question.
        return {"type": "noul", "instructions": instructions}

    @staticmethod
    def _score_question(
        list_levels: list[AIClassificationLevel], instructions: str | None
    ) -> dict[str, Any]:
        # Normal return with the score question: one rubric line per level,
        # lowest first; the API numbers them from 0.
        return {
            "type": "score",
            "instructions": instructions or STR_DEFAULT_SCORE_INSTRUCTIONS,
            "criteria": [
                (
                    f"{level.label}: {level.description}"
                    if level.description
                    else level.label
                )
                for level in list_levels
            ],
        }

    def _create_kwargs(
        self,
        str_text: str,
        dict_question: dict[str, Any],
        request_timeout_seconds: float | None,
    ) -> dict[str, Any]:
        dict_kwargs: dict[str, Any] = {
            "model": str(self.model),
            "input": str_text,
            "questions": {STR_QUESTION_ID: dict_question},
            # Decisions is served on v1beta only, whatever the SDK default or
            # GOOGLE_GENAI_API_VERSION says.
            "api_version": GEMINI_DEVELOPER_API_VERSION,
        }
        if request_timeout_seconds is not None:
            dict_kwargs["timeout"] = request_timeout_seconds
        # Normal return with the create() arguments.
        return dict_kwargs

    def _create(
        self,
        str_text: str,
        dict_question: dict[str, Any],
        request_timeout_seconds: float | None,
    ) -> Any:
        """Asks one question and returns the SDK response."""
        try:
            # Normal return with the SDK response.
            return self.client.decisions.create(
                **self._create_kwargs(str_text, dict_question, request_timeout_seconds)
            )
        except Exception as exception:
            self._raise_request_error(exception)
            raise

    async def _acreate(
        self,
        str_text: str,
        dict_question: dict[str, Any],
        request_timeout_seconds: float | None,
    ) -> Any:
        """Async twin of _create."""
        try:
            # Normal return with the SDK response.
            return await self.client.aio.decisions.create(
                **self._create_kwargs(str_text, dict_question, request_timeout_seconds)
            )
        except Exception as exception:
            self._raise_request_error(exception)
            raise

    def _raise_request_error(self, exception: Exception) -> None:
        """
        Re-raises one SDK transport error as the typed request error,
        classified the way the Gemini completions engine classifies its own.
        """
        set_names: set[str] = _mro_names(exception)
        bool_timeout: bool = STR_SDK_TIMEOUT_ERROR in set_names or isinstance(
            exception, TUPLE_HTTP_TIMEOUT_ERRORS
        )
        if bool_timeout or (
            STR_SDK_CONNECTION_ERROR in set_names
            or isinstance(exception, TUPLE_HTTP_TRANSPORT_ERRORS)
        ):
            # A timeout is also a connection error in the SDK, so this branch
            # comes before the status check.
            raise AiProviderRequestError(
                f"{self.PROVIDER_DISPLAY_NAME} request failed before a status "
                f"was available: {exception}",
                status_code=None,
                provider_engine=self.PROVIDER_ENGINE_TOKEN,
                fallback_reason=classify_transport_fallback_reason(bool_timeout),
            ) from exception
        raw_status: Any = getattr(exception, "status_code", None)
        if isinstance(raw_status, int):
            raise AiProviderRequestError(
                f"{self.PROVIDER_DISPLAY_NAME} request failed with status "
                f"{raw_status}: {exception}",
                status_code=raw_status,
                provider_engine=self.PROVIDER_ENGINE_TOKEN,
                fallback_reason=classify_gemini_fallback_reason(
                    raw_status, str(exception)
                ),
            ) from exception
        # Normal return so non-transport exceptions propagate unchanged.
        return None

    # ── Response mapping ────────────────────────────────────────────────────

    @staticmethod
    def _answer(response: Any) -> Any | None:
        """
        The answer to the one question, or None when the input was blocked
        or the answer is missing or of a type this engine does not read.
        """
        prompt_feedback: Any = getattr(response, "prompt_feedback", None)
        if getattr(prompt_feedback, "block_reason", None):
            # Early return: the input was blocked, so there is no answer.
            return None
        dict_answers: Any = getattr(response, "answers", None) or {}
        answer: Any = dict_answers.get(STR_QUESTION_ID)
        if answer is None or getattr(answer, "is_unknown", False):
            # Early return: no answer to read.
            return None
        # Normal return with the answer.
        return answer

    @staticmethod
    def _raw_text(response: Any) -> str:
        # Normal return with the response JSON, for debugging.
        dump: Any = getattr(response, "model_dump_json", None)
        return dump() if callable(dump) else str(response)

    def _usage(
        self, response: Any, str_text: str, dict_question: dict[str, Any]
    ) -> tuple[AITokenUsage, str]:
        """Provider usage when present, else an estimate from the request text."""
        usage: Any = getattr(response, "usage", None)
        raw_input: Any = getattr(usage, "total_input_tokens", None)
        if isinstance(raw_input, int):
            raw_total: Any = getattr(usage, "total_tokens", None)
            # Early return with the provider's counts; output is free.
            return (
                AITokenUsage(
                    input_tokens=raw_input,
                    output_tokens=0,
                    total_tokens=raw_total if isinstance(raw_total, int) else raw_input,
                ),
                TOKEN_COUNT_SOURCE_PROVIDER,
            )
        raw_criteria: Any = dict_question.get("criteria", [])
        list_criteria: list[str] = (
            [f"{key} {value}" for key, value in raw_criteria.items()]
            if isinstance(raw_criteria, dict)
            else [str(item) for item in raw_criteria]
        )
        str_request: str = " ".join(
            [str_text, str(dict_question.get("instructions", "")), *list_criteria]
        )
        int_estimate: int = max(
            1, math.ceil(len(str_request) / GEMINI_DECISIONS_CHARS_PER_TOKEN_ESTIMATE)
        )
        # Normal return with the estimate.
        return (
            AITokenUsage(
                input_tokens=int_estimate, output_tokens=0, total_tokens=int_estimate
            ),
            TOKEN_COUNT_SOURCE_ESTIMATED,
        )

    def _result(
        self,
        response: Any,
        str_text: str,
        dict_question: dict[str, Any],
        **kwargs: Any,
    ) -> AIClassificationResult:
        """Builds a result with the fields every question type shares."""
        usage, str_source = self._usage(response, str_text, dict_question)
        # Normal return with the result.
        return AIClassificationResult(
            raw_text=self._raw_text(response),
            usage=usage,
            token_source=str_source,
            provider_engine=self.PROVIDER_ENGINE_TOKEN,
            model_name=str(self.model),
            **kwargs,
        )

    def _map_choice_answer(
        self, response: Any, str_text: str, dict_question: dict[str, Any]
    ) -> AIClassificationResult:
        answer: Any = self._answer(response)
        str_choice: Any = getattr(answer, "choice", None)
        if not isinstance(str_choice, str):
            # Early return: blocked or unanswered.
            return self._result(
                response, str_text, dict_question, question_type="choice", refused=True
            )
        # Normal return with the picked option and its distribution.
        return self._result(
            response,
            str_text,
            dict_question,
            question_type="choice",
            choice=str_choice,
            confidence=getattr(answer, "confidence", None),
            probabilities=dict(getattr(answer, "probabilities", None) or {}) or None,
        )

    def _map_predicate_answer(
        self, response: Any, str_text: str, dict_question: dict[str, Any]
    ) -> AIClassificationResult:
        answer: Any = self._answer(response)
        raw_probability: Any = getattr(answer, "noul", None)
        if not isinstance(raw_probability, (int, float)):
            # Early return: blocked or unanswered.
            return self._result(
                response,
                str_text,
                dict_question,
                question_type="predicate",
                refused=True,
            )
        # Normal return with P(true).
        return self._result(
            response,
            str_text,
            dict_question,
            question_type="predicate",
            probability=float(raw_probability),
            confidence=getattr(answer, "confidence", None),
        )

    def _map_score_answer(
        self,
        response: Any,
        str_text: str,
        dict_question: dict[str, Any],
        list_levels: list[AIClassificationLevel],
    ) -> AIClassificationResult:
        answer: Any = self._answer(response)
        raw_score: Any = getattr(answer, "score", None)
        if not isinstance(raw_score, (int, float)):
            # Early return: blocked or unanswered.
            return self._result(
                response, str_text, dict_question, question_type="score", refused=True
            )
        list_labels: list[str] = [level.label for level in list_levels]
        # The API keys probabilities by level index ("0", "1", ...); report
        # them by the caller's labels.
        dict_probabilities: dict[str, float] = {}
        for str_index, raw_probability in (
            getattr(answer, "probabilities", None) or {}
        ).items():
            if str(str_index).isdigit() and int(str_index) < len(list_labels):
                dict_probabilities[list_labels[int(str_index)]] = float(raw_probability)
        str_label: str | None = (
            max(dict_probabilities, key=lambda label: dict_probabilities[label])
            if dict_probabilities
            else list_labels[min(max(round(float(raw_score)), 0), len(list_labels) - 1)]
        )
        # The API's score is the probability-weighted level index; normalize
        # it over the scale and clamp into [0, 1].
        float_score: float = min(
            max(float(raw_score) / (len(list_labels) - 1), 0.0), 1.0
        )
        # Normal return with the scored result.
        return self._result(
            response,
            str_text,
            dict_question,
            question_type="score",
            choice=str_label,
            score=float_score,
            confidence=getattr(answer, "confidence", None),
            probabilities=dict_probabilities or None,
        )
