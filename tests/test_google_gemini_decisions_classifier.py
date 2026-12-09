# tests/test_google_gemini_decisions_classifier.py
"""
AiGoogleGeminiDecisionsClassifier against a mocked google-genai client:
construction (API-key auth always, SDK floor, missing key), the request for
each question type, answer mapping from the SDK's own response types,
blocked and missing answers, provider versus estimated usage, error
classification, the cost event, the model probe, and registration.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest

genai = pytest.importorskip("google.genai")
genai_decisions = pytest.importorskip("google.genai.decisions")
interactions_errors = pytest.importorskip("google.genai._interactions_errors")

from ai_api_unified import (  # noqa: E402
    AIClassificationChoice,
    AIClassificationLevel,
    AiFallbackReason,
    AiProviderConfigurationValueError,
    AiProviderRequestError,
)
from ai_api_unified.ai_google_base import AIGoogleBase  # noqa: E402
from ai_api_unified.ai_provider_registry import (  # noqa: E402
    AI_PROVIDER_CAPABILITY_CLASSIFICATION,
    get_ai_provider_spec,
)
from ai_api_unified.classification import (  # noqa: E402
    ai_google_gemini_decisions_classifier as module,
)
from ai_api_unified.classification.ai_google_gemini_decisions_classifier import (  # noqa: E402
    AiGoogleGeminiDecisionsClassifier,
)
from ai_api_unified.middleware.middleware_config import (  # noqa: E402
    ObservabilitySettingsModel,
)
from ai_api_unified.middleware.observability import (  # noqa: E402
    COST_LOGGER_NAME,
    LoggerBackedObservabilityMiddleware,
)
from ai_api_unified.pricing.pricing_registry import get_model_pricing  # noqa: E402
from ai_api_unified.util import ai_model_probes  # noqa: E402
from ai_api_unified.util.ai_model_checker import AiModelChecker  # noqa: E402

ENGINE: str = "google-gemini-decisions"
MODEL: str = "gemini-decision-1"
URL: str = "https://generativelanguage.googleapis.com/v1beta/decisions"

CHOICES: list[AIClassificationChoice] = [
    AIClassificationChoice(value="refund", description="Asks for money back."),
    AIClassificationChoice(value="info"),
]
LEVELS: list[AIClassificationLevel] = [
    AIClassificationLevel(label="minor"),
    AIClassificationLevel(label="moderate", description="needs follow-up"),
    AIClassificationLevel(label="severe"),
]


@contextmanager
def _settings(**overrides: str) -> Iterator[None]:
    dict_all: dict[str, str] = {"GOOGLE_GEMINI_API_KEY": "test-key", **overrides}
    with (
        patch(
            "ai_api_unified.util.env_settings.EnvSettings.get_setting",
            side_effect=lambda key, default=None: dict_all.get(key, default),
        ),
        patch.dict(os.environ, dict_all, clear=False),
    ):
        yield


def _response(dict_body: dict[str, Any]) -> Any:
    """The SDK's own response type, so mapping is tested against it."""
    return genai_decisions.CreateDecisionResponse.model_validate(dict_body)


def _choice_body(**extra: Any) -> dict[str, Any]:
    return {
        "answers": {
            "answer": {
                "type": "choice",
                "choice": "refund",
                "confidence": 0.96,
                "probabilities": {"refund": 0.96, "info": 0.04},
            }
        },
        **extra,
    }


def _client(dict_body: dict[str, Any] | None = None) -> Mock:
    client = Mock()
    client.decisions.create = Mock(return_value=_response(dict_body or _choice_body()))
    client.aio.decisions.create = AsyncMock(
        return_value=_response(dict_body or _choice_body())
    )
    return client


def _classifier(
    dict_body: dict[str, Any] | None = None, **kwargs: Any
) -> AiGoogleGeminiDecisionsClassifier:
    with (
        _settings(),
        patch.object(AIGoogleBase, "get_client", return_value=_client(dict_body)),
    ):
        classifier = AiGoogleGeminiDecisionsClassifier(**kwargs)
    classifier._resolve_provider_organization = lambda: (None, None)  # type: ignore[method-assign]
    return classifier


def _status_error(int_status: int, str_message: str) -> Exception:
    request = httpx.Request("POST", URL)
    return interactions_errors.APIStatusError(
        str_message,
        response=httpx.Response(int_status, request=request),
        body={"error": {"code": int_status, "message": str_message}},
    )


class _CaptureHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


class TestBuild:
    def test_defaults(self) -> None:
        classifier = _classifier()
        assert classifier.model_name == MODEL
        assert classifier.pricing_model_key == MODEL
        assert classifier.list_model_names == [MODEL]
        caps = classifier.capabilities
        assert caps.supports_choice and caps.supports_predicate and caps.supports_score
        assert caps.supports_async is True and caps.supports_images is False
        assert caps.max_choices == 255
        assert caps.pricing is not None
        assert caps.pricing.token_rates.input_per_1m == Decimal("0.10")
        assert caps.pricing.token_rates.output_per_1m == Decimal("0")

    def test_pricing_registry_entry(self) -> None:
        pricing = get_model_pricing("google", MODEL)
        assert pricing is not None
        assert pricing.token_rates.input_per_1m == Decimal("0.10")
        assert pricing.token_rates.output_per_1m == Decimal("0")

    def test_client_always_uses_api_key_auth(self) -> None:
        with (
            _settings(GOOGLE_AUTH_METHOD="service_account"),
            patch.object(AIGoogleBase, "get_client", return_value=_client()) as get,
        ):
            AiGoogleGeminiDecisionsClassifier(base_url="https://gw.example.com")
        assert get.call_args.kwargs == {
            "model": MODEL,
            "use_api_key": True,
            "base_url": "https://gw.example.com",
            "api_key": None,
        }

    def test_per_call_key_skips_the_process_key(self) -> None:
        with (
            _settings(GOOGLE_GEMINI_API_KEY=""),
            patch.object(AIGoogleBase, "get_client", return_value=_client()) as get,
        ):
            AiGoogleGeminiDecisionsClassifier(api_key="call-key")
        assert get.call_args.kwargs["api_key"] == "call-key"

    def test_missing_key_fails_before_any_call(self) -> None:
        with (
            _settings(GOOGLE_GEMINI_API_KEY=""),
            patch.object(AIGoogleBase, "get_client") as get,
            pytest.raises(
                AiProviderConfigurationValueError, match="GOOGLE_GEMINI_API_KEY"
            ),
        ):
            AiGoogleGeminiDecisionsClassifier()
        get.assert_not_called()

    def test_an_sdk_without_decisions_fails_with_the_floor(self) -> None:
        with (
            _settings(),
            patch.object(module.genai, "Client", type("Client", (), {})),
            patch.object(AIGoogleBase, "get_client") as get,
            pytest.raises(AiProviderConfigurationValueError, match="3.2.0"),
        ):
            AiGoogleGeminiDecisionsClassifier()
        get.assert_not_called()

    def test_org_info_hooks_come_from_the_google_base(self) -> None:
        assert (
            AiGoogleGeminiDecisionsClassifier._get_org_info_provider
            is AIGoogleBase._get_org_info_provider
        )

    def test_registered_for_the_factory(self) -> None:
        spec = get_ai_provider_spec(AI_PROVIDER_CAPABILITY_CLASSIFICATION, ENGINE)
        assert spec.str_class_name == "AiGoogleGeminiDecisionsClassifier"
        assert spec.str_required_extra == "google_gemini"


class TestChoice:
    def test_request_and_mapping(self) -> None:
        classifier = _classifier()
        result = classifier.classify_choice(
            "I want my money back.",
            CHOICES,
            instructions="What does the customer want?",
            request_timeout_seconds=2.5,
        )
        assert result.choice == "refund" and result.confidence == 0.96
        assert result.probabilities == {"refund": 0.96, "info": 0.04}
        assert result.refused is False
        assert result.provider_engine == ENGINE and result.model_name == MODEL
        assert classifier.client.decisions.create.call_args.kwargs == {
            "model": MODEL,
            "input": "I want my money back.",
            "questions": {
                "answer": {
                    "type": "choice",
                    "instructions": "What does the customer want?",
                    "criteria": {"refund": "Asks for money back.", "info": ""},
                }
            },
            "api_version": "v1beta",
            "timeout": 2.5,
        }

    def test_default_instructions_and_no_timeout(self) -> None:
        classifier = _classifier()
        classifier.classify_choice("hi", CHOICES)
        kwargs = classifier.client.decisions.create.call_args.kwargs
        assert kwargs["questions"]["answer"]["instructions"]
        assert "timeout" not in kwargs

    def test_blocked_input_is_a_refusal(self) -> None:
        classifier = _classifier({"prompt_feedback": {"block_reason": "SAFETY"}})
        result = classifier.classify_choice("hi", CHOICES)
        assert result.refused is True and result.choice is None

    def test_missing_answer_is_a_refusal(self) -> None:
        classifier = _classifier({"answers": {}})
        assert classifier.classify_choice("hi", CHOICES).refused is True

    def test_provider_usage_is_preferred(self) -> None:
        classifier = _classifier(
            _choice_body(usage={"total_input_tokens": 57, "total_tokens": 57})
        )
        result = classifier.classify_choice("hi", CHOICES)
        assert result.usage.input_tokens == 57 and result.usage.output_tokens == 0
        assert result.token_source == "provider"

    def test_missing_usage_is_estimated_from_the_request(self) -> None:
        classifier = _classifier()
        result = classifier.classify_choice("x" * 400, CHOICES)
        assert result.token_source == "estimated"
        assert result.usage.input_tokens is not None
        assert result.usage.input_tokens >= 100

    def test_async_uses_the_aio_client(self) -> None:
        classifier = _classifier()
        result = asyncio.run(classifier.aclassify_choice("hi", CHOICES))
        assert result.choice == "refund"
        classifier.client.aio.decisions.create.assert_awaited_once()
        classifier.client.decisions.create.assert_not_called()

    def test_more_than_255_choices_is_rejected_locally(self) -> None:
        classifier = _classifier()
        list_many = [AIClassificationChoice(value=f"c{index}") for index in range(256)]
        with pytest.raises(ValueError, match="at most 255"):
            classifier.classify_choice("hi", list_many)
        classifier.client.decisions.create.assert_not_called()


class TestPredicateAndScore:
    def test_predicate(self) -> None:
        classifier = _classifier(
            {"answers": {"answer": {"type": "noul", "noul": 0.83, "confidence": 0.83}}}
        )
        result = classifier.classify_predicate(
            "Refund me", instructions="Does the user want a refund?"
        )
        assert result.probability == 0.83 and result.refused is False
        assert result.confidence == 0.83
        assert classifier.client.decisions.create.call_args.kwargs["questions"] == {
            "answer": {"type": "noul", "instructions": "Does the user want a refund?"}
        }

    def test_predicate_blocked(self) -> None:
        classifier = _classifier({"prompt_feedback": {"block_reason": "SAFETY"}})
        result = classifier.classify_predicate("hi", instructions="Upset?")
        assert result.refused is True and result.probability is None

    def test_score_maps_indexes_to_labels(self) -> None:
        classifier = _classifier(
            {
                "answers": {
                    "answer": {
                        "type": "score",
                        "score": 1.6,
                        "confidence": 0.64,
                        "legend": {"0": "minor", "1": "moderate", "2": "severe"},
                        "probabilities": {"0": 0.02, "1": 0.34, "2": 0.64},
                    }
                }
            }
        )
        result = classifier.classify_score("hi", LEVELS)
        # 1.6 is the weighted level index; over 2 steps that is 0.8.
        assert result.score == pytest.approx(0.8)
        assert result.choice == "severe" and result.confidence == 0.64
        assert result.probabilities == {"minor": 0.02, "moderate": 0.34, "severe": 0.64}
        question = classifier.client.decisions.create.call_args.kwargs["questions"][
            "answer"
        ]
        assert question["type"] == "score"
        assert question["criteria"] == ["minor", "moderate: needs follow-up", "severe"]

    def test_score_without_distribution_uses_the_nearest_level(self) -> None:
        classifier = _classifier(
            {
                "answers": {
                    "answer": {
                        "type": "score",
                        "score": 0.9,
                        "confidence": 0.5,
                        "legend": {},
                        "probabilities": {},
                    }
                }
            }
        )
        result = classifier.classify_score("hi", LEVELS)
        assert result.choice == "moderate"
        assert result.score == pytest.approx(0.45)
        assert result.probabilities is None

    def test_score_blocked(self) -> None:
        classifier = _classifier({"prompt_feedback": {"block_reason": "SAFETY"}})
        assert classifier.classify_score("hi", LEVELS).refused is True


class TestErrors:
    def _raises(self, error: Exception) -> AiProviderRequestError:
        classifier = _classifier()
        classifier.client.decisions.create = Mock(side_effect=error)  # type: ignore[method-assign]
        with pytest.raises(AiProviderRequestError) as exc_info:
            classifier.classify_choice("hi", CHOICES)
        assert exc_info.value.provider_engine == ENGINE
        return exc_info.value

    def test_daily_quota_is_classified(self) -> None:
        error = self._raises(_status_error(429, "Quota exceeded: requests per day"))
        assert error.status_code == 429
        assert error.fallback_reason is AiFallbackReason.QUOTA_EXHAUSTED

    def test_rejected_key_is_classified(self) -> None:
        error = self._raises(_status_error(400, "API key not valid."))
        assert error.fallback_reason is AiFallbackReason.AUTH_REJECTED

    def test_timeout_is_typed(self) -> None:
        error = self._raises(
            interactions_errors.APITimeoutError(request=httpx.Request("POST", URL))
        )
        assert error.status_code is None
        assert error.fallback_reason is AiFallbackReason.TIMEOUT

    def test_connection_failure_is_typed(self) -> None:
        error = self._raises(
            interactions_errors.APIConnectionError(request=httpx.Request("POST", URL))
        )
        assert error.status_code is None
        assert error.fallback_reason is not AiFallbackReason.TIMEOUT

    def test_async_errors_are_typed_too(self) -> None:
        classifier = _classifier()
        classifier.client.aio.decisions.create = AsyncMock(
            side_effect=_status_error(503, "unavailable")
        )
        with pytest.raises(AiProviderRequestError) as exc_info:
            asyncio.run(classifier.aclassify_choice("hi", CHOICES))
        assert exc_info.value.status_code == 503

    def test_other_exceptions_propagate_unchanged(self) -> None:
        classifier = _classifier()
        classifier.client.decisions.create = Mock(side_effect=KeyError("boom"))  # type: ignore[method-assign]
        with pytest.raises(KeyError):
            classifier.classify_choice("hi", CHOICES)


class TestMetering:
    def test_cost_event_prices_input_only(self) -> None:
        handler = _CaptureHandler()
        logger = logging.getLogger(COST_LOGGER_NAME)
        logger.addHandler(handler)
        logger.setLevel(logging.DEBUG)
        try:
            classifier = _classifier(_choice_body(usage={"total_input_tokens": 100000}))
            classifier._observability_middleware = LoggerBackedObservabilityMiddleware(
                ObservabilitySettingsModel(emit_cost=True)
            )
            classifier.classify_choice("hi", CHOICES)
        finally:
            logger.removeHandler(handler)
        assert len(handler.records) == 1
        fields = handler.records[0].args[1]
        assert fields["model"] == MODEL
        assert fields["provider"] == "google"
        assert fields["provider_engine"] == ENGINE
        assert fields["capability"] == "classification"
        assert fields["input_tokens"] == 100000 and fields["output_tokens"] == 0
        # 100000 * 0.10 / 1M = 0.01
        assert Decimal(fields["usd_cost"]) == Decimal("0.01")


class TestProbe:
    def test_registered(self) -> None:
        ai_model_probes.register_default_probes()
        assert AiModelChecker.probe_for(ENGINE) is not None

    def test_a_model_outside_the_catalog_is_missing(self) -> None:
        status, str_detail = ai_model_probes.probe_google_gemini_decisions(
            "gemini-3.8-flash", None
        )
        assert status.value == "missing" and "gemini-decision-1" in str_detail

    def test_no_key_is_unreachable(self) -> None:
        with _settings(GOOGLE_GEMINI_API_KEY=""):
            status, str_detail = ai_model_probes.probe_google_gemini_decisions("", None)
        assert status.value == "unreachable" and "API key" in str_detail

    def test_a_missing_extra_is_unreachable(self) -> None:
        # Without google-genai the classifier module cannot import; the probe
        # must still answer, or the check records an error and strict mode
        # keeps the model.
        import builtins

        real_import = builtins.__import__

        def _no_classifier(name: str, *args: Any, **kwargs: Any) -> Any:
            if name.endswith("ai_google_gemini_decisions_classifier"):
                raise ImportError("No module named 'google.genai'")
            return real_import(name, *args, **kwargs)

        with patch.object(builtins, "__import__", _no_classifier):
            status, str_detail = ai_model_probes.probe_google_gemini_decisions("", None)
        assert status.value == "unreachable" and "google_gemini" in str_detail

    def test_checks_the_catalog_with_the_api_key(self) -> None:
        with (
            _settings(GOOGLE_AUTH_METHOD="service_account"),
            patch.object(
                ai_model_probes,
                "probe_google_gemini",
                return_value=("available", "ok"),
            ) as probe,
        ):
            ai_model_probes.probe_google_gemini_decisions("", "https://gw.example")
        probe.assert_called_once_with(MODEL, "https://gw.example", api_key="test-key")
