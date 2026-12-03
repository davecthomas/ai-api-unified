# tests/test_classifier_fallbacks.py
"""
Router classifier fallbacks: classifiers tried in order when the one before
raises, times out, refuses, or names no known tier.

Covers the order and what moves a request to the next classifier, the
default route when none gives a tier, the per-fallback timeout and unsure
threshold, the answering classifier on the route decision and the routed
log, classifier cost summed over every attempt, the config check that
refuses two classifiers on one provider, models.json carrying the list, and
the factory building the fallbacks for both routers. A router configured
without fallbacks behaves as before (test_model_router.py covers that).
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any
from unittest.mock import Mock, patch

import pytest

from ai_api_unified import (
    AIBaseClassifier,
    AIFactory,
    AiRouteClassifier,
    AIRouterClassifierConfig,
    AIRouterClassifierFallback,
    AIRouterConfig,
    AiRouterCompletions,
)
from ai_api_unified.ai_models_config import AIModelPolicy, load_models_config
from ai_api_unified.completions.ai_fallback_completions import (
    DEFAULT_FALLBACK_REASONS,
)
from tests.test_model_router import (
    LOGGER_NAME,
    R,
    _engines,
    _err,
    _FakeClassifier,
    _FakeEngine,
    _tier,
)
from tests.test_request_cost import CLASSIFIER_COST, _PricedClassifier

STR_TASK: str = "Add a --dry-run flag to the export command."
OPENAI: str = "openai-decisions"
CLAUDE: str = "claude"
GEMINI: str = "google-gemini"


def _named(classifier: AIBaseClassifier, model: str) -> AIBaseClassifier:
    """Gives a fake classifier a model name, so labels tell them apart."""
    classifier.model = model
    return classifier


def _config(
    *fallbacks: AIRouterClassifierFallback,
    main_engine: str = OPENAI,
    main_model: str | None = "gpt-6-luna",
    **classifier_kwargs: Any,
) -> AIRouterConfig:
    return AIRouterConfig(
        tiers=[_tier("easy", "claude:e"), _tier("hard", "claude:h")],
        default_tier="easy",
        classifier=AIRouterClassifierConfig(
            engine=main_engine,
            model=main_model,
            fallbacks=list(fallbacks),
            **classifier_kwargs,
        ),
    )


def _router(
    main: AIBaseClassifier | None,
    *fallbacks: tuple[AIRouterClassifierFallback, AIBaseClassifier],
    config: AIRouterConfig | None = None,
) -> AiRouterCompletions:
    engines = _engines("e", "h")
    return AiRouterCompletions(
        default_client=_FakeEngine("d"),
        config=config or _config(*(entry for entry, _ in fallbacks)),
        classifier=main,
        client_builder=Mock(side_effect=lambda candidate: engines[candidate.label]),
        fallback_on=DEFAULT_FALLBACK_REASONS,
        cooldown=False,
        classifier_fallbacks=list(fallbacks),
    )


def _haiku(classifier: AIBaseClassifier, **kwargs: Any) -> tuple[Any, Any]:
    return (
        AIRouterClassifierFallback(engine=CLAUDE, model="claude-haiku-5-5", **kwargs),
        _named(classifier, "claude-haiku-5-5"),
    )


def _gemini(classifier: AIBaseClassifier, **kwargs: Any) -> tuple[Any, Any]:
    return (
        AIRouterClassifierFallback(engine=GEMINI, model="gemini-3.8-flash", **kwargs),
        _named(classifier, "gemini-3.8-flash"),
    )


def _main(classifier: AIBaseClassifier) -> AIBaseClassifier:
    return _named(classifier, "gpt-6-luna")


def _failures(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [
        r
        for r in caplog.records
        if getattr(r, "ai_router_event", None) == "classifier_failed"
    ]


class TestOrder:
    @pytest.mark.parametrize(
        ("main", "error"),
        [
            (_FakeClassifier(fail=_err(R.UNAVAILABLE, 503)), "AiProviderRequestError"),
            (_FakeClassifier(fail=TimeoutError("slow")), "TimeoutError"),
            (_FakeClassifier(None), "refusal"),
            (_FakeClassifier("bogus"), "unknown_tier"),
        ],
    )
    def test_a_main_classifier_with_no_tier_passes_to_the_first_fallback(
        self,
        main: AIBaseClassifier,
        error: str,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        haiku = _FakeClassifier("hard")
        router = _router(_main(main), _haiku(haiku))
        with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
            decision = router.classify_route(STR_TASK)
        assert decision.tier == "hard" and decision.method == "classifier"
        assert decision.classifier == "claude:claude-haiku-5-5"
        assert len(haiku.calls) == 1
        failed = _failures(caplog)
        assert len(failed) == 1
        assert failed[0].error == error
        assert failed[0].classifier == "openai-decisions:gpt-6-luna"
        assert failed[0].routed_to == "next_classifier"
        assert failed[0].next_classifier == "claude:claude-haiku-5-5"
        # classify_route logs no routed event; a routed call does.
        caplog.clear()
        with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
            assert router.send_prompt(STR_TASK) == "h:ok"
        routed = [
            r for r in caplog.records if getattr(r, "ai_router_event", "") == "routed"
        ]
        assert routed[0].classifier == "claude:claude-haiku-5-5"

    def test_fallbacks_are_tried_in_order_until_one_answers(self) -> None:
        haiku = _FakeClassifier(fail=_err(R.UNAVAILABLE, 529))
        gemini = _FakeClassifier("hard")
        router = _router(
            _main(_FakeClassifier(fail=_err(R.UNAVAILABLE))),
            _haiku(haiku),
            _gemini(gemini),
        )
        decision = router.classify_route(STR_TASK)
        assert decision.classifier == "google-gemini:gemini-3.8-flash"
        assert len(haiku.calls) == 1 and len(gemini.calls) == 1

    def test_an_answering_main_classifier_never_calls_a_fallback(self) -> None:
        haiku = _FakeClassifier("easy")
        router = _router(_main(_FakeClassifier("hard")), _haiku(haiku))
        decision = router.classify_route(STR_TASK)
        assert decision.tier == "hard"
        assert decision.classifier == "openai-decisions:gpt-6-luna"
        assert haiku.calls == []

    def test_none_answering_routes_to_the_default_tier(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        router = _router(
            _main(_FakeClassifier(fail=_err(R.UNAVAILABLE))),
            _haiku(_FakeClassifier(None)),
        )
        with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
            decision = router.classify_route(STR_TASK)
        assert decision.tier == "easy" and decision.method == "default"
        assert decision.classifier is None
        failed = _failures(caplog)
        assert [r.routed_to for r in failed] == ["next_classifier", "easy"]
        assert failed[1].next_classifier is None

    def test_a_missing_main_classifier_still_uses_the_fallbacks(self) -> None:
        router = _router(None, _haiku(_FakeClassifier("hard")))
        decision = router.classify_route(STR_TASK)
        assert decision.tier == "hard"
        assert decision.classifier == "claude:claude-haiku-5-5"
        assert router.classifiers == ["claude:claude-haiku-5-5"]

    def test_the_main_classifier_alone_records_its_label(self) -> None:
        router = _router(_main(_FakeClassifier("hard")))
        assert router.classify_route(STR_TASK).classifier == (
            "openai-decisions:gpt-6-luna"
        )

    def test_a_request_answered_by_a_fallback_runs_on_the_tier(self) -> None:
        router = _router(
            _main(_FakeClassifier(fail=_err(R.UNAVAILABLE))),
            _haiku(_FakeClassifier("hard")),
        )
        assert router.send_prompt(STR_TASK) == "h:ok"
        assert router.last_tier == "hard"

    def test_async_follows_the_same_order(self) -> None:
        router = _router(
            _main(_FakeClassifier(fail=_err(R.UNAVAILABLE))),
            _haiku(_FakeClassifier(fail=TimeoutError("slow"))),
            _gemini(_FakeClassifier("hard")),
        )
        decision = asyncio.run(router.aclassify_route(STR_TASK))
        assert decision.classifier == "google-gemini:gemini-3.8-flash"
        assert asyncio.run(router.asend_prompt(STR_TASK)) == "h:ok"

    def test_the_label_does_not_carry_over_to_the_next_call(self) -> None:
        main = _main(_FakeClassifier("hard"))
        router = _router(main, _haiku(_FakeClassifier("hard")))
        assert router.classify_route(STR_TASK).classifier is not None
        assert (
            router.classify_route(
                STR_TASK, provider_options={"route": "easy"}
            ).classifier
            is None
        )


class TestPerFallbackSettings:
    def test_timeout_and_confidence_default_to_the_main_classifiers(self) -> None:
        haiku = _FakeClassifier("easy", confidence=0.5)
        config = _config(
            AIRouterClassifierFallback(engine=CLAUDE, model="claude-haiku-5-5"),
            timeout_seconds=3.0,
            min_confidence=0.7,
        )
        router = _router(
            _main(_FakeClassifier(fail=_err(R.UNAVAILABLE))),
            (config.classifier.fallbacks[0], _named(haiku, "claude-haiku-5-5")),
            config=config,
        )
        decision = router.classify_route(STR_TASK)
        assert haiku.calls[0]["request_timeout_seconds"] == 3.0
        assert decision.tier == "hard" and decision.method == "low_confidence"

    def test_a_fallbacks_own_timeout_and_confidence_win(self) -> None:
        haiku = _FakeClassifier("easy", confidence=0.5)
        entry = AIRouterClassifierFallback(
            engine=CLAUDE,
            model="claude-haiku-5-5",
            timeout_seconds=8,
            min_confidence=0.4,
        )
        config = _config(entry, timeout_seconds=3.0, min_confidence=0.7)
        router = _router(
            _main(_FakeClassifier(fail=_err(R.UNAVAILABLE))),
            (entry, _named(haiku, "claude-haiku-5-5")),
            config=config,
        )
        decision = router.classify_route(STR_TASK)
        assert haiku.calls[0]["request_timeout_seconds"] == 8
        assert decision.tier == "easy" and decision.method == "classifier"


class TestCost:
    def test_classifier_usd_sums_every_attempt(self) -> None:
        router = _router(
            _PricedClassifier(None),
            (
                AIRouterClassifierFallback(engine=CLAUDE, model="claude-haiku-5-5"),
                _PricedClassifier("hard"),
            ),
        )
        decision = router.classify_route(STR_TASK)
        assert decision.tier == "hard"
        assert decision.classifier_usd == CLASSIFIER_COST * 2

    def test_one_answering_classifier_costs_one_call(self) -> None:
        router = _router(
            _PricedClassifier("hard"),
            (
                AIRouterClassifierFallback(engine=CLAUDE, model="claude-haiku-5-5"),
                _PricedClassifier("hard"),
            ),
        )
        assert router.classify_route(STR_TASK).classifier_usd == CLASSIFIER_COST


class TestConfigCheck:
    def test_a_fallback_on_the_main_classifiers_provider_is_refused(self) -> None:
        with pytest.raises(ValueError, match="same as the main classifier") as caught:
            _config(AIRouterClassifierFallback(engine="openai", model="gpt-6-luna"))
        message: str = str(caught.value)
        assert "classifier.fallbacks[0]" in message and "'openai'" in message
        assert "Pick a classifier on another provider" in message

    def test_two_fallbacks_on_one_provider_are_refused(self) -> None:
        with pytest.raises(ValueError, match=r"classifier\.fallbacks\[1\]"):
            _config(
                AIRouterClassifierFallback(engine=CLAUDE, model="claude-haiku-5-5"),
                AIRouterClassifierFallback(engine=CLAUDE, model="claude-sonnet-5-5"),
            )

    def test_distinct_providers_are_accepted(self) -> None:
        config = _config(
            AIRouterClassifierFallback(engine=CLAUDE, model="claude-haiku-5-5"),
            AIRouterClassifierFallback(engine=GEMINI, model="gemini-3.8-flash"),
        )
        assert [f.label for f in config.classifier.fallbacks] == [
            "claude:claude-haiku-5-5",
            "google-gemini:gemini-3.8-flash",
        ]

    def test_bedrock_claude_and_native_claude_are_different_providers(self) -> None:
        _config(
            AIRouterClassifierFallback(engine=CLAUDE, model="claude-haiku-5-5"),
            AIRouterClassifierFallback(
                engine="anthropic", model="us.anthropic.claude-haiku-5-5"
            ),
        )

    def test_a_main_classifier_left_to_the_factory_is_not_compared(self) -> None:
        _config(
            AIRouterClassifierFallback(engine=OPENAI),
            main_engine=None,  # type: ignore[arg-type]
            main_model=None,
        )

    def test_a_fallback_needs_an_engine(self) -> None:
        with pytest.raises(ValueError):
            AIRouterClassifierFallback(engine="none")
        with pytest.raises(ValueError):
            AIRouterClassifierFallback(engine="  ")

    def test_json_spelling_loads(self) -> None:
        config = AIRouterConfig.model_validate(
            {
                "tiers": [{"name": "easy", "models": ["claude:e"]}],
                "classifier": {
                    "engine": OPENAI,
                    "fallbacks": [
                        {"engine": "claude", "model": "claude-haiku-5-5"},
                        {
                            "engine": "google-gemini",
                            "model": "gemini-3.8-flash",
                            "timeout_seconds": 2,
                        },
                    ],
                },
            }
        )
        assert config.classifier.fallbacks[1].timeout_seconds == 2

    def test_no_fallbacks_is_the_default(self) -> None:
        assert AIRouterClassifierConfig().fallbacks == []


class TestModelsJson:
    def test_the_classifier_section_carries_fallbacks_to_the_router(self) -> None:
        config = load_models_config(
            '{"classifier": {"engine": "openai-decisions", "fallbacks": '
            '[{"engine": "claude", "model": "claude-haiku-5-5"}]},'
            ' "router": {"tiers": [{"name": "easy", "models": ["claude:e"]}]}}'
        )
        router = AIRouterConfig.model_validate_json(
            config.setting("COMPLETIONS_ROUTER_CONFIG") or "{}"
        )
        assert [f.label for f in router.classifier.fallbacks] == [
            "claude:claude-haiku-5-5"
        ]

    def test_the_classifier_section_refuses_a_same_provider_fallback(self) -> None:
        config = load_models_config(
            '{"classifier": {"engine": "claude", "fallbacks": '
            '[{"engine": "claude", "model": "claude-haiku-5-5"}]},'
            ' "router": {"tiers": [{"name": "easy", "models": ["claude:e"]}]}}'
        )
        with pytest.raises(ValueError, match="one outage would stop both"):
            AIRouterConfig.model_validate_json(
                config.setting("COMPLETIONS_ROUTER_CONFIG") or "{}"
            )


class TestFactory:
    @pytest.fixture(autouse=True)
    def _no_live_probes(self) -> Any:
        """The model check off unless a test turns it on with a fake probe."""
        with patch.dict(os.environ, {"AI_MODEL_CHECK": "off"}):
            yield

    def _harness(self, *fallbacks: AIRouterClassifierFallback) -> AIRouterConfig:
        return AIRouterConfig(
            tiers=[
                _tier(
                    "standard",
                    "harness:pi-lean/claude:claude-sonnet-5",
                    description="A change inside one module.",
                ),
                _tier(
                    "complex",
                    "harness:pi-careful/claude:claude-opus-5-5",
                    description="Cross-module changes.",
                ),
            ],
            default_tier="standard",
            classifier=AIRouterClassifierConfig(
                engine=OPENAI, fallbacks=list(fallbacks)
            ),
        )

    def test_the_route_classifier_builds_and_uses_the_fallbacks(self) -> None:
        config = self._harness(
            AIRouterClassifierFallback(engine=CLAUDE, model="claude-haiku-5-5")
        )
        built: dict[str, AIBaseClassifier] = {
            OPENAI: _named(_FakeClassifier(fail=_err(R.UNAVAILABLE)), "gpt-6-luna"),
            CLAUDE: _named(_FakeClassifier("complex"), "claude-haiku-5-5"),
        }
        with (
            patch.object(
                AIFactory,
                "get_ai_classifier_client",
                side_effect=lambda **kwargs: built[kwargs["classifier_engine"]],
            ),
            patch.object(
                AIFactory,
                "_build_classifier_client",
                side_effect=lambda **kwargs: built[kwargs["classifier_engine"]],
            ),
        ):
            classifier: AiRouteClassifier = AIFactory.get_route_classifier(
                router=config
            )
        assert classifier.classifiers == [
            "openai-decisions:gpt-6-luna",
            "claude:claude-haiku-5-5",
        ]
        decision = classifier.classify_route(STR_TASK)
        assert decision.tier == "complex"
        assert decision.classifier == "claude:claude-haiku-5-5"

    def test_an_unbuildable_fallback_is_left_out_with_a_warning(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        config = self._harness(
            AIRouterClassifierFallback(engine=CLAUDE, model="claude-haiku-5-5"),
            AIRouterClassifierFallback(engine=GEMINI, model="gemini-3.8-flash"),
        )

        def build(**kwargs: Any) -> AIBaseClassifier:
            if kwargs["classifier_engine"] == CLAUDE:
                raise ValueError("ANTHROPIC_API_KEY environment variable must be set.")
            return _named(_FakeClassifier("complex"), "gemini-3.8-flash")

        with (
            patch.object(
                AIFactory,
                "get_ai_classifier_client",
                return_value=_named(_FakeClassifier("standard"), "gpt-6-luna"),
            ),
            patch.object(AIFactory, "_build_classifier_client", side_effect=build),
            caplog.at_level(logging.WARNING),
        ):
            classifier = AIFactory.get_route_classifier(router=config)
        assert classifier.classifiers == [
            "openai-decisions:gpt-6-luna",
            "google-gemini:gemini-3.8-flash",
        ]
        assert any(
            "claude:claude-haiku-5-5 is unavailable" in r.getMessage()
            for r in caplog.records
        )

    def test_a_denied_fallback_is_never_built(self) -> None:
        config = self._harness(
            AIRouterClassifierFallback(engine=CLAUDE, model="claude-haiku-5-5")
        )
        with (
            patch.object(
                AIFactory,
                "_model_policy",
                return_value=AIModelPolicy(deny=["claude:claude-haiku-5-5"]),
            ),
            patch.object(
                AIFactory,
                "get_ai_classifier_client",
                return_value=_named(_FakeClassifier("standard"), "gpt-6-luna"),
            ),
            patch.object(
                AIFactory,
                "_build_classifier_client",
                side_effect=AssertionError("a denied fallback must not be built"),
            ),
        ):
            classifier = AIFactory.get_route_classifier(router=config)
        assert classifier.classifiers == ["openai-decisions:gpt-6-luna"]

    def test_fallbacks_change_the_config_id(self) -> None:
        with (
            patch.object(
                AIFactory,
                "get_ai_classifier_client",
                return_value=_named(_FakeClassifier("standard"), "gpt-6-luna"),
            ),
            patch.object(
                AIFactory,
                "_build_classifier_client",
                return_value=_named(_FakeClassifier("standard"), "claude-haiku-5-5"),
            ),
        ):
            plain = AIFactory.get_route_classifier(router=self._harness())
            with_fallback = AIFactory.get_route_classifier(
                router=self._harness(
                    AIRouterClassifierFallback(engine=CLAUDE, model="claude-haiku-5-5")
                )
            )
        assert plain.config_id != with_fallback.config_id

    def test_the_completions_router_gets_the_fallbacks(self) -> None:
        fake_router = Mock()
        with (
            patch(
                "ai_api_unified.ai_factory.AiRouterCompletions",
                return_value=fake_router,
            ) as constructor,
            patch.object(
                AIFactory,
                "_build_classifier_fallbacks",
                return_value=["sentinel"],
            ),
            patch.object(
                AIFactory, "_resolve_router_classifier", return_value=(None, "x")
            ),
            patch.object(
                AIFactory, "_build_completions_client", return_value=_FakeEngine("d")
            ),
            patch.dict("os.environ", {"AI_MODELS_CONFIG": "", "AI_MODEL_CHECK": "off"}),
        ):
            AIFactory.get_ai_completions_client(
                completions_engine="claude",
                model_name="claude-haiku-5-5",
                fallbacks=[],
                router=_config(
                    AIRouterClassifierFallback(engine=CLAUDE, model="claude-haiku-5-5")
                ),
            )
        assert constructor.call_args.kwargs["classifier_fallbacks"] == ["sentinel"]

    def test_the_route_classifier_runs_on_the_callers_keys(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        config = AIRouterConfig(
            tiers=self._harness().tiers,
            default_tier="standard",
            classifier=AIRouterClassifierConfig(
                engine="jev",
                fallbacks=[
                    AIRouterClassifierFallback(engine=CLAUDE, model="claude-haiku-5-5"),
                    AIRouterClassifierFallback(engine=GEMINI, model="gemini-3.8-flash"),
                ],
            ),
        )
        real_build: Any = AIFactory._build_classifier_client
        list_keys: list[tuple[str, Any]] = []

        def build(**kwargs: Any) -> AIBaseClassifier:
            str_engine: str = kwargs["classifier_engine"]
            credentials: Any = kwargs["env_settings"].call_credentials
            list_keys.append((str_engine, credentials.key_for_engine(str_engine)))
            if str_engine == CLAUDE:
                # No anthropic key: the real build refuses it.
                return real_build(**kwargs)
            return _named(_FakeClassifier("complex"), f"{str_engine}-model")

        with (
            patch.object(
                AIFactory,
                "get_ai_classifier_client",
                side_effect=AssertionError("built on the process's keys"),
            ),
            patch.object(AIFactory, "_build_classifier_client", side_effect=build),
            caplog.at_level(logging.WARNING),
        ):
            classifier = AIFactory.get_route_classifier(
                router=config,
                api_keys={"typesafe": "ts-user", "google": "g-user"},
                credential_id="user-1:v1",
            )
        assert list_keys == [
            ("jev", "ts-user"),
            (CLAUDE, None),
            (GEMINI, "g-user"),
        ]
        assert classifier.classifiers == [
            "jev:jev-model",
            "google-gemini:google-gemini-model",
        ]
        assert classifier.credential_id == "user-1:v1"
        assert any(
            "claude:claude-haiku-5-5 is unavailable" in r.getMessage()
            for r in caplog.records
        )

    def test_a_main_classifier_without_a_caller_key_routes_to_the_default(
        self,
    ) -> None:
        with patch.object(
            AIFactory,
            "get_ai_classifier_client",
            side_effect=AssertionError("built on the process's keys"),
        ):
            classifier = AIFactory.get_route_classifier(
                router=self._harness(),
                api_keys={"typesafe": "ts-user"},
                credential_id="user-1",
            )
        decision = classifier.classify_route(STR_TASK)
        assert decision.tier == "standard"
        assert decision.classifier is None

    def test_api_keys_need_a_credential_id(self) -> None:
        with pytest.raises(ValueError):
            AIFactory.get_route_classifier(
                router=self._harness(), api_keys={"typesafe": "ts-user"}
            )

    def _build_all(self, config: AIRouterConfig, **env: str) -> AiRouteClassifier:
        main = _named(_FakeClassifier("standard"), "gpt-6-luna")
        main.PROVIDER_ENGINE_TOKEN = OPENAI  # type: ignore[attr-defined]
        with (
            patch.dict(os.environ, env),
            patch.object(AIFactory, "get_ai_classifier_client", return_value=main),
            patch.object(
                AIFactory,
                "_build_classifier_client",
                side_effect=lambda **kwargs: _named(
                    _FakeClassifier("complex"), kwargs["model_name"] or "default"
                ),
            ),
        ):
            return AIFactory.get_route_classifier(router=config)

    def test_classification_turned_off_builds_no_fallbacks(self) -> None:
        config = AIRouterConfig(
            tiers=self._harness().tiers,
            default_tier="standard",
            classifier=AIRouterClassifierConfig(
                engine="none",
                fallbacks=[
                    AIRouterClassifierFallback(engine=CLAUDE, model="claude-haiku-5-5")
                ],
            ),
        )
        with patch.object(
            AIFactory,
            "_build_classifier_client",
            side_effect=AssertionError("classification is off"),
        ):
            classifier = AIFactory.get_route_classifier(router=config)
        assert classifier.classifiers == []
        assert classifier.classify_route(STR_TASK).method == "default"

    def test_the_override_turned_off_builds_no_fallbacks(self) -> None:
        classifier = self._build_all(
            self._harness(
                AIRouterClassifierFallback(engine=CLAUDE, model="claude-haiku-5-5")
            ),
            COMPLETIONS_ROUTER_CLASSIFIER="none",
        )
        assert "claude:claude-haiku-5-5" not in classifier.classifiers

    def test_a_fallback_on_the_running_main_classifiers_provider_is_left_out(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        # The config leaves the main engine to the factory, which resolves it
        # to openai-decisions, so the config check could not see the clash.
        config = AIRouterConfig(
            tiers=self._harness().tiers,
            default_tier="standard",
            classifier=AIRouterClassifierConfig(
                fallbacks=[
                    AIRouterClassifierFallback(engine="openai", model="gpt-6-luna"),
                    AIRouterClassifierFallback(engine=CLAUDE, model="claude-haiku-5-5"),
                ]
            ),
        )
        with caplog.at_level(logging.WARNING):
            classifier = self._build_all(config)
        assert classifier.classifiers == [
            "openai-decisions:gpt-6-luna",
            "claude:claude-haiku-5-5",
        ]
        assert any(
            "one outage would stop both" in r.getMessage() for r in caplog.records
        )

    def test_a_missing_fallback_model_is_pruned_and_strict_raises(self) -> None:
        from ai_api_unified.util.ai_model_checker import AiModelChecker
        from ai_api_unified.util.ai_model_checker import AiModelCheckStatus as S

        saved = dict(AiModelChecker._DICT_PROBE_BY_ENGINE)
        AiModelChecker.reset_cache()
        AiModelChecker.register_probe(
            CLAUDE,
            lambda model, base_url, **_: (
                (S.MISSING, "fake 404") if "gone" in model else (S.AVAILABLE, "ok")
            ),
        )
        try:
            config = self._harness(
                AIRouterClassifierFallback(engine=CLAUDE, model="claude-gone-1")
            )
            classifier = self._build_all(config, AI_MODEL_CHECK="prune")
            assert classifier.classifiers == ["openai-decisions:gpt-6-luna"]
            with pytest.raises(ValueError, match="strict: classifier fallback"):
                self._build_all(config, AI_MODEL_CHECK="strict")
        finally:
            AiModelChecker._DICT_PROBE_BY_ENGINE.clear()
            AiModelChecker._DICT_PROBE_BY_ENGINE.update(saved)
            AiModelChecker.reset_cache()


class TestCopilotFindings:
    def test_a_structured_output_fallback_needs_a_model(self) -> None:
        with pytest.raises(ValueError, match="needs a model"):
            AIRouterClassifierFallback(engine=CLAUDE)
        # Native classifiers have defaults of their own.
        AIRouterClassifierFallback(engine=OPENAI)
        AIRouterClassifierFallback(engine="jev")

    def test_the_label_names_the_engine_that_runs(self) -> None:
        from ai_api_unified.completions.ai_router_completions import (
            classifier_label,
        )

        structured = _named(_FakeClassifier("easy"), "claude-haiku-5-5")
        structured.str_engine = CLAUDE  # type: ignore[attr-defined]
        assert classifier_label(structured, OPENAI, None) == "claude:claude-haiku-5-5"
