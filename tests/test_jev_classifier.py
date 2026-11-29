# tests/test_jev_classifier.py
"""
The `jev` classification engine (TypeSafe's System One API), over a mocked
HTTP transport: the request it sends, how it maps answers, refusals and
errors, usage and pricing, the key handling, the factory and registry
wiring, the model probe, and its place in a classifier fallback chain.
No test reaches TypeSafe.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Callable, Iterator
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from ai_api_unified import (
    AIClassificationChoice,
    AIFactory,
    AiFallbackReason,
    AiProviderRequestError,
    AIRouterClassifierConfig,
    AIRouterClassifierFallback,
)
from ai_api_unified.ai_provider_exceptions import AiProviderCapabilityUnsupportedError
from ai_api_unified.classification.ai_typesafe_jev_classifier import (
    JEV_DEFAULT_MODEL,
    AiTypeSafeJevClassifier,
)
from ai_api_unified.pricing.pricing_registry import PROVIDER_TYPESAFE, get_model_pricing
from ai_api_unified.routing.config_checks import provider_of
from ai_api_unified.completions.ai_fallback_completions import AIFallbackCandidate
from ai_api_unified.util import ai_model_probes
from ai_api_unified.util.ai_model_checker import AiModelCheckStatus

FAKE_KEY: str = "fake-not-a-key-typesafe"
CHOICES: list[AIClassificationChoice] = [
    AIClassificationChoice(value="standard", description="A change in one module."),
    AIClassificationChoice(value="complex", description="Cross-module changes."),
    AIClassificationChoice(value="trivial"),
]


@pytest.fixture(autouse=True)
def _environment() -> Iterator[None]:
    with patch.dict(
        os.environ,
        {"TYPESAFE_API_KEY": FAKE_KEY, "AI_MODELS_CONFIG": ""},
        clear=False,
    ):
        os.environ.pop("TYPESAFE_BASE_URL_OVERRIDE", None)
        yield


def _answer(
    choice: str | None = "complex",
    *,
    model: str = "jev-1.14.0",
    usage: dict[str, Any] | None = None,
    question: str = "answer",
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "answers": {
            question: {
                "type": "choice",
                "choice": choice,
                "confidence": 0.72,
                "probabilities": {"standard": 0.2, "complex": 0.75, "trivial": 0.05},
            }
        },
    }
    body["usage"] = (
        usage if usage is not None else {"input_tokens": 120, "output_tokens": 3}
    )
    return body


def _classifier(
    handler: Callable[[httpx.Request], httpx.Response], **kwargs: Any
) -> tuple[AiTypeSafeJevClassifier, list[httpx.Request]]:
    """A Jev classifier whose HTTP clients answer through `handler`."""
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    classifier = AiTypeSafeJevClassifier(**kwargs)
    transport = httpx.MockTransport(record)
    classifier._client = httpx.Client(
        base_url=classifier.base_url, headers=classifier._headers(), transport=transport
    )
    classifier._async_client = httpx.AsyncClient(
        base_url=classifier.base_url, headers=classifier._headers(), transport=transport
    )
    return classifier, seen


def _ok(body: dict[str, Any]) -> Callable[[httpx.Request], httpx.Response]:
    return lambda request: httpx.Response(200, json=body)


class TestRequest:
    def test_sends_one_choice_question_to_system_one(self) -> None:
        classifier, seen = _classifier(_ok(_answer()))
        classifier.classify_choice(
            "Add a --dry-run flag", CHOICES, instructions="Pick a tier."
        )
        request = seen[0]
        assert request.method == "POST"
        assert str(request.url) == "https://api.typesafe.ai/v1/systemone"
        assert request.headers["authorization"] == f"Bearer {FAKE_KEY}"
        body = json.loads(request.content)
        assert body == {
            "model": "jev-latest",
            "state": "Add a --dry-run flag",
            "questions": {
                "answer": {
                    "type": "choice",
                    "instructions": "Pick a tier.",
                    "criteria": {
                        "standard": "A change in one module.",
                        "complex": "Cross-module changes.",
                        "trivial": None,
                    },
                }
            },
        }

    def test_a_pinned_model_and_a_timeout_are_sent(self) -> None:
        timeouts: list[Any] = []

        def handler(request: httpx.Request) -> httpx.Response:
            timeouts.append(request.extensions.get("timeout"))
            return httpx.Response(200, json=_answer())

        classifier, seen = _classifier(handler, model="jev-1.13.0")
        classifier.classify_choice("x", CHOICES, request_timeout_seconds=3.0)
        assert json.loads(seen[0].content)["model"] == "jev-1.13.0"
        assert timeouts[0]["read"] == 3.0

    def test_default_instructions_when_none_given(self) -> None:
        classifier, seen = _classifier(_ok(_answer()))
        classifier.classify_choice("x", CHOICES)
        question = json.loads(seen[0].content)["questions"]["answer"]
        assert question["instructions"]

    def test_base_url_override(self) -> None:
        with patch.dict(
            os.environ, {"TYPESAFE_BASE_URL_OVERRIDE": "https://jev.example.test"}
        ):
            classifier, seen = _classifier(_ok(_answer()))
        classifier.classify_choice("x", CHOICES)
        assert str(seen[0].url) == "https://jev.example.test/v1/systemone"


class TestAnswer:
    def test_maps_choice_confidence_probabilities_usage_and_model(self) -> None:
        classifier, _ = _classifier(_ok(_answer()))
        result = classifier.classify_choice("x", CHOICES)
        assert result.choice == "complex" and not result.refused
        assert result.confidence == 0.72
        assert result.probabilities == {
            "standard": 0.2,
            "complex": 0.75,
            "trivial": 0.05,
        }
        assert result.usage.input_tokens == 120 and result.usage.output_tokens == 0
        assert result.token_source == "provider"
        assert result.provider_engine == "jev"
        assert result.model_name == "jev-1.14.0"

    @pytest.mark.parametrize(
        "body",
        [
            _answer(None),
            _answer("not-an-option"),
            _answer(question="other"),
        ],
    )
    def test_no_usable_choice_is_a_refusal(self, body: dict[str, Any]) -> None:
        classifier, _ = _classifier(_ok(body))
        result = classifier.classify_choice("x", CHOICES)
        assert result.refused and result.choice is None

    def test_missing_usage_is_estimated(self) -> None:
        body = _answer()
        del body["usage"]
        classifier, _ = _classifier(_ok(body))
        result = classifier.classify_choice("x" * 400, CHOICES)
        assert result.token_source == "estimated"
        assert result.usage.input_tokens >= 100

    def test_async_matches_sync(self) -> None:
        classifier, seen = _classifier(_ok(_answer("standard")))
        result = asyncio.run(classifier.aclassify_choice("x", CHOICES))
        assert result.choice == "standard" and len(seen) == 1

    def test_predicate_and_score_are_not_offered(self) -> None:
        classifier, _ = _classifier(_ok(_answer()))
        assert not classifier.capabilities.supports_predicate
        assert not classifier.capabilities.supports_score
        with pytest.raises(AiProviderCapabilityUnsupportedError):
            classifier.classify_predicate("x", instructions="Is it hard?")


class TestErrors:
    @pytest.mark.parametrize(
        ("status", "reason"),
        [
            (401, AiFallbackReason.AUTH_REJECTED),
            (402, AiFallbackReason.QUOTA_EXHAUSTED),
            (429, AiFallbackReason.RATE_LIMITED),
            (529, AiFallbackReason.UNAVAILABLE),
            (503, AiFallbackReason.UNAVAILABLE),
            (400, None),
            (422, None),
        ],
    )
    def test_status_maps_to_the_typed_error(
        self, status: int, reason: AiFallbackReason | None
    ) -> None:
        classifier, _ = _classifier(
            lambda request: httpx.Response(status, json={"detail": "bad state"})
        )
        with pytest.raises(AiProviderRequestError) as caught:
            classifier.classify_choice("x", CHOICES)
        assert caught.value.status_code == status
        assert caught.value.fallback_reason is reason
        assert caught.value.provider_engine == "jev"
        assert FAKE_KEY not in str(caught.value)

    def test_validation_detail_is_quoted_for_422(self) -> None:
        classifier, _ = _classifier(
            lambda request: httpx.Response(422, json={"detail": [{"msg": "too big"}]})
        )
        with pytest.raises(AiProviderRequestError, match="too big"):
            classifier.classify_choice("x", CHOICES)

    def test_a_timeout_is_a_timeout(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("slow", request=request)

        classifier, _ = _classifier(handler)
        with pytest.raises(AiProviderRequestError) as caught:
            classifier.classify_choice("x", CHOICES)
        assert caught.value.fallback_reason is AiFallbackReason.TIMEOUT
        assert caught.value.status_code is None

    def test_a_refused_connection_is_unavailable(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("down", request=request)

        classifier, _ = _classifier(handler)
        with pytest.raises(AiProviderRequestError) as caught:
            asyncio.run(classifier.aclassify_choice("x", CHOICES))
        assert caught.value.fallback_reason is AiFallbackReason.UNAVAILABLE

    def test_a_body_that_is_not_an_answer_is_an_error(self) -> None:
        classifier, _ = _classifier(_ok({"unexpected": True}))
        with pytest.raises(AiProviderRequestError, match="not a System One answer"):
            classifier.classify_choice("x", CHOICES)


class TestKeyAndWiring:
    def test_a_missing_key_fails_at_construction(self) -> None:
        with patch.dict(os.environ, {"TYPESAFE_API_KEY": ""}):
            with pytest.raises(ValueError, match="TYPESAFE_API_KEY"):
                AiTypeSafeJevClassifier()

    def test_an_explicit_key_wins_and_a_blank_one_fails(self) -> None:
        classifier = AiTypeSafeJevClassifier(api_key="fake-other-key")
        assert classifier._headers()["Authorization"] == "Bearer fake-other-key"
        with pytest.raises(ValueError, match="blank"):
            AiTypeSafeJevClassifier(api_key=" ")

    def test_the_key_is_not_in_the_repr(self) -> None:
        assert FAKE_KEY not in repr(AiTypeSafeJevClassifier())

    def test_the_factory_builds_it_on_the_default_model(self) -> None:
        classifier = AIFactory.get_ai_classifier_client(
            classifier_engine="jev", model_name=""
        )
        assert isinstance(classifier, AiTypeSafeJevClassifier)
        assert classifier.model == JEV_DEFAULT_MODEL

    @pytest.mark.parametrize("model", ["jev-latest", "jev-1.14.0", "jev-1.13.0"])
    def test_every_listed_model_is_priced_on_input_only(self, model: str) -> None:
        pricing = get_model_pricing(PROVIDER_TYPESAFE, model)
        assert pricing is not None and pricing.token_rates is not None
        assert str(pricing.token_rates.input_per_1m) == "0.042"
        assert pricing.token_rates.output_per_1m == 0

    def test_cost_events_price_it_under_typesafe(self) -> None:
        classifier = AiTypeSafeJevClassifier()
        assert classifier._resolve_observability_provider_vendor() == "typesafe"
        assert classifier._resolve_observability_model_name() == "jev-latest"
        assert classifier.capabilities.pricing is not None

    def test_jev_is_its_own_provider(self) -> None:
        assert provider_of(AIFallbackCandidate(engine="jev")) == "typesafe"

    def test_the_chain_muxxy_configures_is_accepted(self) -> None:
        config = AIRouterClassifierConfig(
            engine="openai-decisions",
            fallbacks=[
                AIRouterClassifierFallback(engine="jev", model="jev-latest"),
                AIRouterClassifierFallback(engine="claude", model="claude-haiku-5-5"),
            ],
        )
        assert [f.label for f in config.fallbacks] == [
            "jev:jev-latest",
            "claude:claude-haiku-5-5",
        ]

    def test_a_second_jev_fallback_is_refused(self) -> None:
        with pytest.raises(ValueError, match="'typesafe'"):
            AIRouterClassifierConfig(
                engine="openai-decisions",
                fallbacks=[
                    AIRouterClassifierFallback(engine="jev"),
                    AIRouterClassifierFallback(engine="jev", model="jev-1.13.0"),
                ],
            )


class TestProbe:
    def _probe(self, status: int, body: Any, model: str = "jev-1.13.0") -> Any:
        with patch.object(
            httpx, "get", return_value=httpx.Response(status, json=body)
        ) as getter:
            answer = ai_model_probes.probe_jev(model, None)
        assert getter.call_args.args[0] == "https://api.typesafe.ai/v1/models"
        return answer

    # The list's real shape, from GET /v1/models on 2026-11-29: aliases only.
    LISTED: dict[str, Any] = {
        "models": [
            {"name": "jev-latest", "description": "Latest Jev"},
            {"name": "jev-preview", "description": "Next Jev"},
        ]
    }

    def test_a_listed_alias_is_available(self) -> None:
        status, _ = self._probe(200, self.LISTED, "jev-latest")
        assert status is AiModelCheckStatus.AVAILABLE

    def test_a_version_the_list_leaves_out_is_kept(self) -> None:
        status, _ = self._probe(200, self.LISTED, "jev-1.13.0")
        assert status is AiModelCheckStatus.UNVERIFIABLE

    def test_an_unlisted_name_that_is_not_a_version_is_missing(self) -> None:
        status, _ = self._probe(200, self.LISTED, "jev-turbo")
        assert status is AiModelCheckStatus.MISSING

    def test_a_rejected_key_is_unreachable(self) -> None:
        assert self._probe(401, {})[0] is AiModelCheckStatus.UNREACHABLE

    def test_no_key_is_unreachable_without_a_call(self) -> None:
        with patch.dict(os.environ, {"TYPESAFE_API_KEY": ""}):
            assert ai_model_probes.probe_jev("jev-latest", None)[0] is (
                AiModelCheckStatus.UNREACHABLE
            )
