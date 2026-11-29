# tests/test_jev_classifier_nonmock.py
"""
Live checks of the `jev` engine and the classifier fallback chain against
TypeSafe, Anthropic and OpenAI. Each sends one short, benign task
description to classify; nothing is generated.

    poetry run pytest -m nonmock tests/test_jev_classifier_nonmock.py -q -s

Skips when TYPESAFE_API_KEY is not configured.
"""

from __future__ import annotations

import pytest

from ai_api_unified import (
    AIClassificationChoice,
    AIFactory,
    AIRouterClassifierConfig,
    AIRouterClassifierFallback,
    AIRouterConfig,
    AIRouterTier,
)
from ai_api_unified.util.ai_model_checker import AiModelChecker
from ai_api_unified.util.env_settings import EnvSettings

pytestmark = pytest.mark.nonmock

STR_TASK: str = "Rename a variable in one function and update its two call sites."
TIERS: list[AIRouterTier] = [
    AIRouterTier(
        name="standard",
        description="A small change inside one file or module.",
        models=["claude:claude-haiku-5-5"],  # type: ignore[call-arg]
    ),
    AIRouterTier(
        name="complex",
        description="A change across many modules, or a new subsystem.",
        models=["claude:claude-sonnet-5-5"],  # type: ignore[call-arg]
    ),
]


def _require(str_setting: str) -> None:
    if not str(EnvSettings().get_setting(str_setting, "") or "").strip():
        pytest.skip(f"Skipping: {str_setting} is not configured")


def test_jev_answers_a_choice() -> None:
    _require("TYPESAFE_API_KEY")
    classifier = AIFactory.get_ai_classifier_client(
        classifier_engine="jev", model_name=""
    )
    result = classifier.classify_choice(
        STR_TASK,
        [
            AIClassificationChoice(value=tier.name, description=tier.description)
            for tier in TIERS
        ],
    )
    print(result.choice, result.confidence, result.model_name, result.usage)
    assert result.choice in {"standard", "complex"} and not result.refused
    assert result.confidence is not None
    assert result.usage.input_tokens > 0 and result.token_source == "provider"
    assert result.model_name and result.model_name.startswith("jev-")


def test_the_chain_reaches_jev_when_openai_rejects_the_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require("TYPESAFE_API_KEY")
    _require("OPENAI_API_KEY")
    monkeypatch.setenv("OPENAI_API_KEY", "rejected-key-for-classifier-fallback-test")
    AiModelChecker.reset_cache()
    router = AIFactory.get_route_classifier(
        router=AIRouterConfig(
            tiers=TIERS,
            default_tier="standard",
            classifier=AIRouterClassifierConfig(
                engine="openai-decisions",
                fallbacks=[
                    AIRouterClassifierFallback(engine="jev", model="jev-latest"),
                    AIRouterClassifierFallback(
                        engine="claude", model="claude-haiku-5-5"
                    ),
                ],
            ),
        )
    )
    decision = router.classify_route(STR_TASK)
    print(decision)
    assert decision.method in {"classifier", "low_confidence"}
    assert decision.classifier is not None
    assert decision.classifier.startswith("jev:")
