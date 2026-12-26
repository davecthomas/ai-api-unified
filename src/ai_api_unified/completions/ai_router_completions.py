# ai_router_completions.py
"""
Completions client that routes each request to a tier of models by the
prompt's classified complexity.

AiRouterCompletions wraps the default client the factory builds today (the
configured completions LLM and its fallback chain) plus an ordered list of
tiers, each an engine:model chain of its own. On a request it classifies the
latest user text with a classification engine (see AIBaseClassifier), picks
the tier the classifier names, and runs the call on that tier's chain. The
chain is an AiFallbackCompletions, so provider failures, engine families,
and same-account skips behave exactly as they do without a router.

The router adds one failure behavior of its own: when a tier's chain is
exhausted on a trigger reason, it escalates to the next tier up; with
on_exhausted "any" it then descends below the pick, and with "raise" it
re-raises. An unsure classifier (below classifier.min_confidence) sends the
call one tier up, and a route_floor or the follow-up ratchet keeps a pick
from going below a floor. Each tier may carry its own thinking level. The classifier can never fail a user's call: no
classifier, a classifier error, or a refusal routes to the default tier or
the default chain, and the reason is logged. With classifier.fallbacks, a
classifier that gives no tier passes the request to the next one in order,
and only when none gives a tier does it go to the default route.

Every call logs a `routed` event before it runs, and pushes route tags
(route_id, route_tier, route_method) onto the observability context so the
engine's own input, output, and cost events carry them.

A call pinned to one model (see ai_model_pin.py) skips the classifier and
any `route` or `route_floor` option: it runs on the chain of the tier that
holds the pinned model, else on the default chain, with route method
`model_pin`, and never escalates.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid
from contextvars import ContextVar
from dataclasses import dataclass
from collections.abc import Awaitable, Callable, Iterator
from decimal import Decimal
from typing import Any, ClassVar, Type, TypeVar

from ..ai_base import (
    iterate_in_copied_context,
    AIBaseClassifier,
    aenveloped_completions_call,
    enveloped_completions_call,
    AIBaseCompletions,
    AIBatchJob,
    AIBatchRequestItem,
    AIBatchResultItem,
    AIClassificationChoice,
    AIClassificationResult,
    AICompletionsCapabilitiesBase,
    AICompletionsPromptParamsBase,
    AIConversationStreamEvent,
    AIPromptCacheHint,
    AIProviderOrgInfoBase,
    AIProviderOrgInfoCapability,
    AIRoutePreview,
    AIStructuredOutputResult,
    AIStructuredPrompt,
    AITool,
    AITurnResult,
)
from ..ai_provider_exceptions import AiFallbackReason, AiProviderRequestError
from ..middleware.observability import filter_log_identifiers
from ..middleware.observability_runtime import (
    ObservabilityContextModel,
    get_observability_context,
    reset_observability_context,
    set_observability_context,
)
from ..middleware.request_cost import (
    RequestCostScope,
    current_request_cost_scope,
    note_served_route,
    request_cost_scope,
)
from ..pricing.pricing_registry import get_model_pricing
from ..thinking import parse_thinking_level
from ..routing.route_decision import AIRouteDecision
from ..routing.router_config import (
    AIRouterClassifierFallback,
    AIRouterConfig,
    AIRouterTier,
    classification_text_for,
)
from .ai_fallback_cooldown import AIFallbackCooldownPolicy
from ..ai_provider_exceptions import AiProviderConfigurationError
from .ai_fallback_completions import (
    DICT_ENGINE_FAMILY_BY_TOKEN,
    AIFallbackCandidate,
    AiFallbackCompletions,
    history_family_of,
)
from .ai_model_pin import (
    ROUTE_METHOD_MODEL_PIN,
    current_model_pin,
    find_pinned_candidate,
)

_LOGGER: logging.Logger = logging.getLogger(__name__)

T = TypeVar("T")

# Values of the `ai_router_event` field on this module's log records.
ROUTER_EVENT_ROUTED: str = "routed"
ROUTER_EVENT_CLASSIFIER_UNAVAILABLE: str = "classifier_unavailable"
ROUTER_EVENT_CLASSIFIER_FAILED: str = "classifier_failed"
ROUTER_EVENT_TIER_EXHAUSTED: str = "tier_exhausted"
ROUTER_EVENT_TIER_UNBUILDABLE: str = "tier_unbuildable"
ROUTER_EVENT_TIER_DESCENDED: str = "tier_descended"
ROUTER_EVENT_CLASSIFIER_COSTLY: str = "classifier_costly"

# Values of the `method` field on a routed event.
ROUTE_METHOD_CLASSIFIER: str = "classifier"
ROUTE_METHOD_DEFAULT: str = "default"
ROUTE_METHOD_PINNED: str = "pinned"
ROUTE_METHOD_OVERRIDE: str = "override"
ROUTE_METHOD_LOW_CONFIDENCE: str = "low_confidence"
ROUTE_METHOD_FLOOR: str = "floor"
ROUTE_METHOD_CEILING: str = "ceiling"

# Methods a floor (route_floor, or the follow-up ratchet) may raise. An
# override or a pinned history is never moved.
FROZENSET_FLOORABLE_METHODS: frozenset[str] = frozenset(
    {ROUTE_METHOD_CLASSIFIER, ROUTE_METHOD_LOW_CONFIDENCE, ROUTE_METHOD_DEFAULT}
)

# Tier index the running call may not route or escalate above (its
# route_ceiling), or None. _select sets it on every routed call, so it never
# carries over from an earlier call in the same context.
ROUTE_CEILING_INDEX: ContextVar[int | None] = ContextVar(
    "ai_api_unified_route_ceiling_index", default=None
)

# engine:model of the classifier whose answer picked the running call's tier,
# or None when no classifier gave one. _select sets it on every routed call.
ROUTE_CLASSIFIER_LABEL: ContextVar[str | None] = ContextVar(
    "ai_api_unified_route_classifier_label", default=None
)


@dataclass(frozen=True)
class _ClassifierAttempt:
    """One classifier in the router's order, with the settings it runs under."""

    classifier: AIBaseClassifier
    label: str
    timeout_seconds: float | None
    min_confidence: float | None


def classifier_label(
    classifier: AIBaseClassifier, str_engine: str | None, str_model: str | None
) -> str:
    """engine:model for a classifier: the engine and model it actually runs."""
    # The built client's own token first: an override can run a different
    # engine from the one the config names.
    engine: Any = (
        getattr(classifier, "str_engine", None)
        or getattr(classifier, "PROVIDER_ENGINE_TOKEN", None)
        or str_engine
    )
    if not engine:
        try:
            engine = classifier._resolve_observability_provider_engine()
        except Exception:
            engine = type(classifier).__name__
    model: Any = getattr(classifier, "model_name", None) or str_model or "<default>"
    # Normal return with the label.
    return f"{engine}:{model}"


# Pricing-registry provider by engine token, for the classifier cost check.
DICT_PRICING_PROVIDER_BY_TOKEN: dict[str, str] = {
    "openai": "openai",
    "openai-responses": "openai",
    "openai-decisions": "openai",
    "claude": "anthropic",
    "google-gemini": "google",
    "google-gemini-decisions": "google",
    "anthropic": "bedrock",
    "bedrock": "bedrock",
    "nova": "bedrock",
    "llama": "bedrock",
    "mistral": "bedrock",
    "cohere": "bedrock",
    "ai21": "bedrock",
}

# Observability tags pushed around every routed call.
TAG_ROUTE_ID: str = "route_id"
TAG_ROUTE_TIER: str = "route_tier"
TAG_ROUTE_METHOD: str = "route_method"
TAG_ROUTER_ROLE: str = "router_role"
TAG_VALUE_CLASSIFIER_ROLE: str = "classifier"

# Tier label used in tags and logs for the default chain.
STR_DEFAULT_CHAIN_LABEL: str = "default"

STR_ROUTING_INSTRUCTIONS: str = (
    "Classify how demanding this request is for a language model, so it can "
    "be sent to a model of matching capability. Judge the request itself, "
    "not its length. Pick the one tier whose description fits best."
)


class AiRouterCompletions(AIBaseCompletions):
    """
    Completions client that picks a tier of models per request.

    Construct through AIFactory.get_ai_completions_client(router=...) or the
    COMPLETIONS_ROUTER_CONFIG setting. Direct construction suits tests.
    """

    # Reserved provider option: a tier name, or "default", pins one call.
    PROVIDER_OPTION_ROUTE: ClassVar[str] = "route"
    # Reserved provider option: a tier name the call may not route below.
    PROVIDER_OPTION_ROUTE_FLOOR: ClassVar[str] = "route_floor"
    # Reserved provider option: a tier name the call may not route or
    # escalate above.
    PROVIDER_OPTION_ROUTE_CEILING: ClassVar[str] = "route_ceiling"
    # Streams open on a tier's chain and then its candidate; see
    # middleware/response_cache.py.
    BOOL_ROUTES_CALLS: ClassVar[bool] = True

    def __init__(
        self,
        *,
        default_client: AIBaseCompletions,
        config: AIRouterConfig,
        classifier: AIBaseClassifier | None,
        client_builder: Callable[[AIFallbackCandidate], AIBaseCompletions],
        fallback_on: frozenset[AiFallbackReason],
        str_classifier_unavailable_reason: str | None = None,
        cooldown: AIFallbackCooldownPolicy | None = None,
        classifier_fallbacks: (
            list[tuple[AIRouterClassifierFallback, AIBaseClassifier]] | None
        ) = None,
    ) -> None:
        """
        Args:
            default_client: The configured completions LLM, with its own
                fallback chain when one is configured.
            config: Tiers and policy.
            classifier: The classification engine, or None to route every
                call to the default tier or chain (or to the fallbacks,
                when there are any).
            client_builder: Builds one engine client from a candidate.
            fallback_on: Trigger reasons for tiers that set none.
            str_classifier_unavailable_reason: Why no classifier was built,
                logged once; None when one was.
            cooldown: Rest policy for every tier's chain; None means the
                defaults.
            classifier_fallbacks: The classifiers tried, in order, when the
                one before gives no tier, each with its configured entry.
                None or empty keeps the single classifier.
        """
        super().__init__(model=default_client.model_name)
        self._default_client: AIBaseCompletions = default_client
        self._config: AIRouterConfig = config
        self._classifier: AIBaseClassifier | None = classifier
        self._client_builder: Callable[[AIFallbackCandidate], AIBaseCompletions] = (
            client_builder
        )
        self._fallback_on: frozenset[AiFallbackReason] = frozenset(fallback_on)
        self._cooldown: AIFallbackCooldownPolicy | None = cooldown
        self._tier_clients: dict[int, AiFallbackCompletions | None] = {}
        # Held while a tier's chain is built, so two calls that reach an
        # unbuilt tier at once (one on a worker thread) build it once.
        self._lock_tiers: threading.Lock = threading.Lock()
        self._last_tier_index: int | None = None
        self._last_route_client: AIBaseCompletions = default_client
        self._last_decision: AIClassificationResult | None = None
        self._int_default_tier_index: int | None = (
            config.tier_index(config.default_tier)
            if config.default_tier is not None
            else None
        )
        main_config: Any = config.classifier
        self._classifier_attempts: list[_ClassifierAttempt] = []
        if classifier is not None:
            self._classifier_attempts.append(
                _ClassifierAttempt(
                    classifier=classifier,
                    label=classifier_label(
                        classifier,
                        main_config.engine if main_config is not None else None,
                        main_config.model if main_config is not None else None,
                    ),
                    timeout_seconds=(
                        main_config.timeout_seconds if main_config is not None else None
                    ),
                    min_confidence=(
                        main_config.min_confidence if main_config is not None else None
                    ),
                )
            )
        # Loop over the fallbacks in their configured order.
        for fallback, fallback_classifier in classifier_fallbacks or []:
            self._classifier_attempts.append(
                _ClassifierAttempt(
                    classifier=fallback_classifier,
                    label=classifier_label(
                        fallback_classifier, fallback.engine, fallback.model
                    ),
                    timeout_seconds=(
                        fallback.timeout_seconds
                        if fallback.timeout_seconds is not None
                        else (
                            main_config.timeout_seconds
                            if main_config is not None
                            else None
                        )
                    ),
                    min_confidence=(
                        fallback.min_confidence
                        if fallback.min_confidence is not None
                        else (
                            main_config.min_confidence
                            if main_config is not None
                            else None
                        )
                    ),
                )
            )
        if classifier is None and self._classifier_attempts:
            _LOGGER.warning(
                "ROUTER: no main classifier (%s); calls are classified by %s.",
                str_classifier_unavailable_reason or "not configured",
                ", ".join(attempt.label for attempt in self._classifier_attempts),
                extra={
                    "ai_router_event": ROUTER_EVENT_CLASSIFIER_UNAVAILABLE,
                    "reason": str_classifier_unavailable_reason or "not_configured",
                    "classifiers": [
                        attempt.label for attempt in self._classifier_attempts
                    ],
                },
            )
        elif classifier is None:
            _LOGGER.warning(
                "ROUTER: no classifier (%s); every call routes to %s.",
                str_classifier_unavailable_reason or "not configured",
                self._tier_label(self._int_default_tier_index),
                extra={
                    "ai_router_event": ROUTER_EVENT_CLASSIFIER_UNAVAILABLE,
                    "reason": str_classifier_unavailable_reason or "not_configured",
                    "routed_to": self._tier_label(self._int_default_tier_index),
                },
            )
        else:
            self._warn_if_classifier_costly()

    def _warn_if_classifier_costly(self) -> None:
        """
        Warns once when the classifier's input rate is at or above the
        cheapest tier primary's, since classifying then costs about as much
        as sending the request to that tier outright.
        """
        assert self._classifier is not None
        capabilities: Any = getattr(self._classifier, "capabilities", None)
        pricing: Any = getattr(capabilities, "pricing", None)
        rates: Any = getattr(pricing, "token_rates", None)
        if rates is None:
            # Early return: the classifier is not priced.
            return None
        cheapest: tuple[Decimal, str] | None = None
        # Loop over tier primaries for the lowest priced input rate.
        for tier in self._config.tiers:
            candidate: AIFallbackCandidate = tier.candidates[0]
            str_provider: str | None = DICT_PRICING_PROVIDER_BY_TOKEN.get(
                candidate.engine
            )
            if str_provider is None or not candidate.model:
                continue
            tier_pricing: Any = get_model_pricing(str_provider, candidate.model)
            tier_rates: Any = getattr(tier_pricing, "token_rates", None)
            if tier_rates is None:
                continue
            if cheapest is None or tier_rates.input_per_1m < cheapest[0]:
                cheapest = (tier_rates.input_per_1m, tier.label)
        if cheapest is None or rates.input_per_1m < cheapest[0]:
            # Early return: cheaper than every priced tier, or nothing to compare.
            return None
        _LOGGER.warning(
            "ROUTER: the classifier %s costs $%s per 1M input tokens, at or above "
            "the cheapest tier %s ($%s); classifying may cost about as much as "
            "routing every request there.",
            self._classifier.model_name,
            rates.input_per_1m,
            cheapest[1],
            cheapest[0],
            extra={
                "ai_router_event": ROUTER_EVENT_CLASSIFIER_COSTLY,
                "classifier_model": self._classifier.model_name,
                "classifier_input_per_1m": float(rates.input_per_1m),
                "cheapest_tier": cheapest[1],
                "cheapest_tier_input_per_1m": float(cheapest[0]),
            },
        )
        # Normal return after the warning.
        return None

    # ── Introspection ───────────────────────────────────────────────────────

    @property
    def default_client(self) -> AIBaseCompletions:
        """The configured completions LLM (and its chain)."""
        # Normal return with the default client.
        return self._default_client

    @property
    def tiers(self) -> list[AIRouterTier]:
        """The tiers, ascending capability."""
        # Normal return with a copy.
        return list(self._config.tiers)

    @property
    def config(self) -> AIRouterConfig:
        """The router configuration."""
        # Normal return with the config.
        return self._config

    @property
    def classifiers(self) -> list[str]:
        """engine:model of every classifier the router tries, in order."""
        # Normal return with the labels.
        return [attempt.label for attempt in self._classifier_attempts]

    @property
    def classifier(self) -> AIBaseClassifier | None:
        """The classification engine, or None."""
        # Normal return with the classifier.
        return self._classifier

    @property
    def last_decision(self) -> AIClassificationResult | None:
        """The classifier's result on the most recent classified call."""
        # Normal return with the decision.
        return self._last_decision

    @property
    def last_tier(self) -> str | None:
        """Name of the tier that served the most recent call; None for the default chain."""
        # Normal return with the tier name.
        return (
            None
            if self._last_tier_index is None
            else self._config.tiers[self._last_tier_index].name
        )

    @property
    def last_route_client(self) -> AIBaseCompletions:
        """The client that served the most recent call."""
        # Normal return with the client.
        return self._last_route_client

    def for_tier(self, str_name: str) -> AIBaseCompletions:
        """
        The chain client for one tier, for calls that must bypass routing.

        Args:
            str_name: Tier name, or "default" for the default chain.

        Returns:
            That tier's AiFallbackCompletions, or the default client.

        Raises:
            ValueError: No such tier.
        """
        str_resolved: str | None = self._config.resolve_tier_name(
            str_name.strip().lower()
        )
        if str_resolved is None or str_resolved == STR_DEFAULT_CHAIN_LABEL:
            # Early return with the default chain (also a pruned tier with
            # nothing above it).
            return self._default_client
        int_index: int | None = self._config.tier_index(str_resolved)
        if int_index is None:
            raise ValueError(
                f"Unknown router tier {str_name!r}; expected one of "
                f"{[tier.name for tier in self._config.tiers]} or 'default'."
            )
        client: AiFallbackCompletions | None = self._tier_client(int_index)
        if client is None:
            raise AiProviderRequestError(
                f"Router tier {str_name!r} could not be built.",
                status_code=None,
                fallback_reason=None,
            )
        # Normal return with the tier's chain.
        return client

    # ── Pass-through to the default client ──────────────────────────────────

    @property
    def last_thinking(self) -> Any:
        """The thinking resolution of the client that served the last call."""
        # Normal return via the serving client.
        return self._last_route_client.last_thinking

    @property
    def thinking_level(self) -> Any:
        """The default route's level; the setter applies one level to every tier."""
        # Normal return via the default client, which every tier mirrors.
        return self._default_client.thinking_level

    @thinking_level.setter
    def thinking_level(self, value: Any) -> None:
        self._thinking_level = parse_thinking_level(value)
        self._default_client.thinking_level = self._thinking_level
        # Loop over built tiers so each chain applies the level; later builds
        # pick it up in _tier_client.
        for int_index, chain in self._tier_clients.items():
            if chain is not None:
                chain.thinking_level = self._tier_thinking(int_index)
        # Normal return after propagating the level.
        return None

    @property
    def capabilities(self) -> AICompletionsCapabilitiesBase:
        # Normal return with the default client's capabilities.
        return self._default_client.capabilities

    @property
    def list_model_names(self) -> list[str]:
        # Normal return with the default client's catalog.
        return self._default_client.list_model_names

    @property
    def max_context_tokens(self) -> int:
        # Normal return with the default client's limit.
        return self._default_client.max_context_tokens

    def get_org_info(self) -> AIProviderOrgInfoBase:
        # Normal return with the default client's org info.
        return self._default_client.get_org_info()

    def get_org_info_capability(self) -> AIProviderOrgInfoCapability:
        # Normal return with the default client's capability.
        return self._default_client.get_org_info_capability()

    @property
    def price_per_1k_tokens(self) -> float:
        # Normal return priced at the last route.
        return self._last_route_client.price_per_1k_tokens

    def compute_completion_cost(
        self,
        *,
        input_tokens: int,
        output_tokens: int = 0,
        cached_input_tokens: int = 0,
        cache_write_5m_tokens: int = 0,
        cache_write_1h_tokens: int = 0,
        cache_write_30m_tokens: int = 0,
        cache_write_12h_tokens: int = 0,
    ) -> float:
        # Normal return priced at the last route.
        return self._last_route_client.compute_completion_cost(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_input_tokens=cached_input_tokens,
            cache_write_5m_tokens=cache_write_5m_tokens,
            cache_write_1h_tokens=cache_write_1h_tokens,
            cache_write_30m_tokens=cache_write_30m_tokens,
            cache_write_12h_tokens=cache_write_12h_tokens,
        )

    def count_tokens(
        self,
        prompt: str,
        *,
        other_params: AICompletionsPromptParamsBase | None = None,
    ) -> int:
        # Normal return with the default client's count.
        return self._default_client.count_tokens(prompt, other_params=other_params)

    def strict_schema_prompt(
        self,
        prompt: str,
        response_model: Type[AIStructuredPrompt],
        max_response_tokens: int = AIBaseCompletions.STRUCTURED_DEFAULT_MAX_RESPONSE_TOKENS,
        *,
        other_params: AICompletionsPromptParamsBase | None = None,
    ) -> AIStructuredPrompt:
        """Legacy path; not routed."""
        # Normal return from the default client.
        return self._default_client.strict_schema_prompt(
            prompt, response_model, max_response_tokens, other_params=other_params
        )

    def submit_batch(self, requests: list[AIBatchRequestItem]) -> AIBatchJob:
        # Normal return from the default client.
        return self._default_client.submit_batch(requests)

    def get_batch(self, batch: str | AIBatchJob) -> AIBatchJob:
        # Normal return from the default client.
        return self._default_client.get_batch(batch)

    def get_batch_results(self, batch: str | AIBatchJob) -> list[AIBatchResultItem]:
        try:
            # Normal return from the default client.
            return self._default_client.get_batch_results(batch)
        finally:
            # The fetch is where a batch's cost is recorded.
            self._last_request_cost = self._default_client.last_request_cost

    def cancel_batch(self, batch: str | AIBatchJob) -> AIBatchJob:
        # Normal return from the default client.
        return self._default_client.cancel_batch(batch)

    def run_batch(
        self,
        requests: list[AIBatchRequestItem],
        *,
        timeout_seconds: float | None = None,
        poll_interval_seconds: float | None = None,
    ) -> list[AIBatchResultItem]:
        try:
            # Normal return from the default client.
            return self._default_client.run_batch(
                requests,
                timeout_seconds=timeout_seconds,
                poll_interval_seconds=poll_interval_seconds,
            )
        finally:
            self._last_request_cost = self._default_client.last_request_cost

    # ── Tier clients ────────────────────────────────────────────────────────

    def _tier_client(self, int_index: int) -> AiFallbackCompletions | None:
        """
        Builds a tier's chain the first time it is needed.

        Args:
            int_index: Tier position.

        Returns:
            The chain, or None when its primary could not be built (logged
            once; the tier stays out for the rest of the process).
        """
        if int_index in self._tier_clients:
            # Early return with the cached chain or its tombstone.
            return self._tier_clients[int_index]
        with self._lock_tiers:
            # Normal return with the chain this thread or another built.
            return self._build_tier_client(int_index)

    def _build_tier_client(self, int_index: int) -> AiFallbackCompletions | None:
        """_tier_client's build, run with _lock_tiers held."""
        if int_index in self._tier_clients:
            # Early return: another call built it while this one waited.
            return self._tier_clients[int_index]
        tier: AIRouterTier = self._config.tiers[int_index]
        try:
            primary: AIBaseCompletions = self._client_builder(tier.candidates[0])
        except Exception as exception:
            _LOGGER.error(
                "ROUTER tier %s could not be built and is out of the router "
                "for this process: %s",
                tier.label,
                exception,
                extra={
                    "ai_router_event": ROUTER_EVENT_TIER_UNBUILDABLE,
                    "tier": tier.name,
                    "error": type(exception).__name__,
                },
            )
            self._tier_clients[int_index] = None
            # Early return: unbuildable.
            return None
        client: AiFallbackCompletions = AiFallbackCompletions(
            primary=primary,
            primary_candidate=tier.candidates[0],
            fallback_candidates=tier.candidates[1:],
            client_builder=self._client_builder,
            fallback_on=tier.fallback_on or self._fallback_on,
            cooldown=self._cooldown,
        )
        level_tier: Any = self._tier_thinking(int_index)
        if level_tier is not None:
            client.thinking_level = level_tier
        self._tier_clients[int_index] = client
        # Normal return with the new chain.
        return client

    def _tier_thinking(self, int_index: int) -> Any:
        """A tier's own thinking level, else the router's, else None."""
        level_tier: Any = self._config.tiers[int_index].thinking
        # Normal return with the tier's level, or the router-wide one.
        return level_tier if level_tier is not None else self._thinking_level

    def _client_at(self, int_index: int | None) -> AIBaseCompletions | None:
        """The default client for None, else the tier's chain."""
        if int_index is None:
            # Early return with the default chain.
            return self._default_client
        # Normal return with the tier's chain, or None if unbuildable.
        return self._tier_client(int_index)

    async def _aclient_at(self, int_index: int | None) -> AIBaseCompletions | None:
        """
        Async twin of _client_at: a tier not built yet is built on a worker
        thread, since a build can load a provider SDK and create its client,
        and the event loop must keep running other calls meanwhile.
        """
        if int_index is None or int_index in self._tier_clients:
            # Early return with the default chain or the tier's cached one.
            return self._client_at(int_index)
        # Normal return with the tier's chain, built off the event loop.
        return await asyncio.to_thread(self._client_at, int_index)

    def _tier_label(self, int_index: int | None) -> str:
        # Normal return with the tier name or the default label.
        return (
            STR_DEFAULT_CHAIN_LABEL
            if int_index is None
            else self._config.tiers[int_index].name
        )

    @staticmethod
    def _candidate_family(candidate: AIFallbackCandidate) -> str | None:
        # Normal return with the token's family, or None for an unknown token.
        return DICT_ENGINE_FAMILY_BY_TOKEN.get(candidate.engine)

    # ── Selection ───────────────────────────────────────────────────────────

    def _strip_route_option(
        self, provider_options: dict[str, Any] | None
    ) -> tuple[dict[str, Any] | None, str | None, str | None, str | None]:
        """
        Removes the reserved route, route_floor, and route_ceiling keys
        before options reach a chain.

        Args:
            provider_options: The call's provider_options.

        Returns:
            (remaining options or None, the route override or None, the
            route floor or None, the route ceiling or None).
        """
        if not provider_options:
            # Early return: nothing to strip.
            return None, None, None, None
        dict_copy: dict[str, Any] = dict(provider_options)

        def _pop(str_key: str) -> str | None:
            raw: Any = dict_copy.pop(str_key, None)
            # Normal return with the normalized tier name, or None.
            return str(raw).strip().lower() if raw not in (None, "") else None

        str_route: str | None = _pop(self.PROVIDER_OPTION_ROUTE)
        str_floor: str | None = _pop(self.PROVIDER_OPTION_ROUTE_FLOOR)
        str_ceiling: str | None = _pop(self.PROVIDER_OPTION_ROUTE_CEILING)
        # Normal return with the stripped options and the three hints.
        return dict_copy or None, str_route, str_floor, str_ceiling

    def _select(
        self,
        *,
        str_text: str,
        messages: list[dict[str, Any]] | None,
        str_route: str | None,
        str_operation: str,
        str_route_id: str,
        str_floor: str | None = None,
        str_ceiling: str | None = None,
    ) -> tuple[int | None, str, AIClassificationResult | None]:
        """
        Decides which tier serves one call, then applies any floor and
        ceiling. A call pinned to a model skips all three and runs on the
        pin's route.
        """
        pin: AIFallbackCandidate | None = current_model_pin()
        int_ceiling: int | None = (
            None if pin is not None else self._ceiling_index(str_ceiling, str_floor)
        )
        ROUTE_CEILING_INDEX.set(int_ceiling)
        ROUTE_CLASSIFIER_LABEL.set(None)
        if pin is not None:
            # Early return: the pin decides the route; nothing is classified.
            return self._pin_tier(pin), ROUTE_METHOD_MODEL_PIN, None
        int_index, str_method, decision = self._select_unfloored(
            str_text=str_text,
            messages=messages,
            str_route=str_route,
            str_operation=str_operation,
            str_route_id=str_route_id,
        )
        int_floored, str_floored = self._apply_floor(
            int_index, str_method, messages, str_floor
        )
        # Normal return with the floored and capped selection.
        return (
            *self._apply_ceiling(int_floored, str_floored, int_ceiling),
            decision,
        )

    def _apply_floor(
        self,
        int_index: int | None,
        str_method: str,
        messages: list[dict[str, Any]] | None,
        str_floor: str | None,
    ) -> tuple[int | None, str]:
        """
        Raises a classified or default pick to the call's floor: the
        route_floor option, and with followup "ratchet" the tier that served
        this client's previous call when the history is a follow-up.

        Raises:
            ValueError: route_floor names no tier.
        """
        if str_method not in FROZENSET_FLOORABLE_METHODS:
            # Early return: an override or a pinned history is never moved.
            return int_index, str_method
        int_floor: int | None = None
        if str_floor is not None:
            str_resolved: str | None = self._config.resolve_tier_name(str_floor)
            int_floor = (
                self._config.tier_index(str_resolved)
                if str_resolved is not None
                else None
            )
            if int_floor is None and str_resolved is not None:
                raise ValueError(
                    f"Unknown router tier {str_floor!r} in provider_options "
                    f"'{self.PROVIDER_OPTION_ROUTE_FLOOR}'; expected one of "
                    f"{[tier.name for tier in self._config.tiers]}."
                )
        if (
            self._config.followup == "ratchet"
            and self._last_tier_index is not None
            and any(message.get("role") == "assistant" for message in (messages or []))
        ):
            int_floor = (
                self._last_tier_index
                if int_floor is None
                else max(int_floor, self._last_tier_index)
            )
        if int_floor is None or (int_index is not None and int_index >= int_floor):
            # Early return: the pick is at or above the floor.
            return int_index, str_method
        # Normal return: the pick is raised to the floor.
        return int_floor, ROUTE_METHOD_FLOOR

    def _ceiling_index(
        self, str_ceiling: str | None, str_floor: str | None
    ) -> int | None:
        """
        The tier index a call may not go above, or None.

        Raises:
            ValueError: route_ceiling names no tier, or sits below route_floor.
        """
        if str_ceiling is None:
            # Early return: no ceiling on this call.
            return None
        str_resolved: str | None = self._config.resolve_tier_name(str_ceiling)
        int_ceiling: int | None = (
            self._config.tier_index(str_resolved) if str_resolved is not None else None
        )
        if int_ceiling is None:
            raise ValueError(
                f"Unknown router tier {str_ceiling!r} in provider_options "
                f"'{self.PROVIDER_OPTION_ROUTE_CEILING}'; expected one of "
                f"{[tier.name for tier in self._config.tiers]}."
            )
        if str_floor is not None:
            str_floor_tier: str | None = self._config.resolve_tier_name(str_floor)
            int_floor: int | None = (
                self._config.tier_index(str_floor_tier)
                if str_floor_tier is not None
                else None
            )
            if int_floor is not None and int_floor > int_ceiling:
                raise ValueError(
                    f"provider_options '{self.PROVIDER_OPTION_ROUTE_FLOOR}' "
                    f"{str_floor!r} is above "
                    f"'{self.PROVIDER_OPTION_ROUTE_CEILING}' {str_ceiling!r}."
                )
        # Normal return with the ceiling's tier index.
        return int_ceiling

    @staticmethod
    def _apply_ceiling(
        int_index: int | None, str_method: str, int_ceiling: int | None
    ) -> tuple[int | None, str]:
        """
        Lowers a classified, default, or floored pick to the call's ceiling.
        An override and a pinned history are never moved, and the default
        chain is not a tier, so it is left alone. The ceiling wins over the
        follow-up ratchet; an explicit route_floor above it is rejected
        earlier.
        """
        if (
            int_ceiling is None
            or int_index is None
            or int_index <= int_ceiling
            or str_method not in (*FROZENSET_FLOORABLE_METHODS, ROUTE_METHOD_FLOOR)
        ):
            # Early return: nothing to lower.
            return int_index, str_method
        # Normal return: the pick is lowered to the ceiling.
        return int_ceiling, ROUTE_METHOD_CEILING

    def _select_unfloored(
        self,
        *,
        str_text: str,
        messages: list[dict[str, Any]] | None,
        str_route: str | None,
        str_operation: str,
        str_route_id: str,
    ) -> tuple[int | None, str, AIClassificationResult | None]:
        """
        Decides which tier serves one call, before any floor.

        Args:
            str_text: The text to classify.
            messages: The call's history, if any.
            str_route: A per-call override, if any.
            str_operation: Method name, for logs.
            str_route_id: Correlation id for this call's events.

        Returns:
            (tier index or None for the default chain, route method, the
            classifier's result if it ran).

        Raises:
            ValueError: The override names no tier.
        """
        if str_route is not None:
            str_resolved: str | None = self._config.resolve_tier_name(str_route)
            if str_resolved is None or str_resolved == STR_DEFAULT_CHAIN_LABEL:
                # Early return: pinned to the default chain (or a pruned tier
                # with nothing above it).
                return None, ROUTE_METHOD_OVERRIDE, None
            int_override: int | None = self._config.tier_index(str_resolved)
            if int_override is None:
                raise ValueError(
                    f"Unknown router tier {str_route!r} in provider_options "
                    f"'{self.PROVIDER_OPTION_ROUTE}'; expected one of "
                    f"{[tier.name for tier in self._config.tiers]} or 'default'."
                )
            # Early return: pinned to the named tier.
            return int_override, ROUTE_METHOD_OVERRIDE, None
        str_family: str | None = history_family_of(messages or [])
        if str_family is not None:
            # Early return: engine-shaped history stays in its family.
            return self._pinned_tier(str_family), ROUTE_METHOD_PINNED, None
        if not self._classifier_attempts:
            # Early return: no classifier, so the default route.
            return self._int_default_tier_index, ROUTE_METHOD_DEFAULT, None
        if not str_text.strip():
            # Early return: nothing to classify.
            return self._int_default_tier_index, ROUTE_METHOD_DEFAULT, None
        str_text = self._redacted_input_text(str_text)
        last_decision: AIClassificationResult | None = None
        # Loop over the classifiers in order until one gives a tier.
        for int_attempt, attempt in enumerate(self._classifier_attempts):
            float_started: float = time.perf_counter()
            try:
                decision: AIClassificationResult = self._classify(
                    str_text, str_route_id, attempt
                )
            except Exception as exception:
                self._log_classifier_failed(
                    str_operation,
                    str_route_id,
                    attempt=attempt,
                    int_attempt=int_attempt,
                    error=type(exception).__name__,
                    fallback_reason=getattr(exception, "fallback_reason", None),
                    float_started=float_started,
                )
                continue
            last_decision = decision
            pick: tuple[int | None, str] | None = self._pick_for_decision(
                decision,
                attempt,
                int_attempt,
                str_operation,
                str_route_id,
                float_started,
            )
            if pick is not None:
                ROUTE_CLASSIFIER_LABEL.set(attempt.label)
                # Early return with the classified tier.
                return *pick, decision
        # Normal return: no classifier gave a tier, so the default route.
        return self._int_default_tier_index, ROUTE_METHOD_DEFAULT, last_decision

    def _pick_for_decision(
        self,
        decision: AIClassificationResult,
        attempt: _ClassifierAttempt,
        int_attempt: int,
        str_operation: str,
        str_route_id: str,
        float_started: float,
    ) -> tuple[int | None, str] | None:
        """
        Maps a classifier answer to a tier, honoring pruned tiers, or returns
        None (and logs why) when the answer names no tier.
        """
        self._last_decision = decision
        if decision.refused or not decision.choice:
            self._log_classifier_failed(
                str_operation,
                str_route_id,
                attempt=attempt,
                int_attempt=int_attempt,
                error="refusal" if decision.refused else "unknown_tier",
                fallback_reason=None,
                float_started=float_started,
                decision=decision,
            )
            # Early return: no usable answer.
            return None
        if decision.choice in self._config.pruned_tiers:
            str_next: str | None = self._config.pruned_tiers[decision.choice]
            # Early return: a pruned tier goes to the next higher survivor.
            return self._raise_if_unsure(
                self._config.tier_index(str_next) if str_next else None,
                decision,
                attempt.min_confidence,
            )
        int_index: int | None = self._config.tier_index(decision.choice)
        if int_index is None:
            self._log_classifier_failed(
                str_operation,
                str_route_id,
                attempt=attempt,
                int_attempt=int_attempt,
                error="unknown_tier",
                fallback_reason=None,
                float_started=float_started,
                decision=decision,
            )
            # Early return: the classifier named no tier we know.
            return None
        # Normal return with the classified tier, raised one when unsure.
        return self._raise_if_unsure(int_index, decision, attempt.min_confidence)

    def _raise_if_unsure(
        self,
        int_index: int | None,
        decision: AIClassificationResult,
        float_min: float | None,
    ) -> tuple[int | None, str]:
        """
        Moves a pick one tier up when the classifier's confidence is below
        its min_confidence; a classifier that reports none keeps it.
        """
        if (
            float_min is None
            or decision.confidence is None
            or decision.confidence >= float_min
            or int_index is None
            or int_index + 1 >= len(self._config.tiers)
        ):
            # Early return: confident enough, unchecked, or already on top.
            return int_index, ROUTE_METHOD_CLASSIFIER
        # Normal return with the next tier up.
        return int_index + 1, ROUTE_METHOD_LOW_CONFIDENCE

    def _pinned_tier(self, str_family: str) -> int | None:
        """
        The tier that serves an engine-shaped history: the tier that served
        the last call when its family matches, else the first tier with a
        candidate of that family, else the default chain.
        """
        list_eligible: list[int] = [
            int_index
            for int_index, tier in enumerate(self._config.tiers)
            if any(
                self._candidate_family(candidate) == str_family
                for candidate in tier.candidates
            )
        ]
        if self._last_tier_index in list_eligible:
            # Early return: stay where the conversation was.
            return self._last_tier_index
        # Normal return with the first eligible tier, or the default chain.
        return list_eligible[0] if list_eligible else None

    def _classify(
        self, str_text: str, str_route_id: str, attempt: _ClassifierAttempt
    ) -> AIClassificationResult:
        """Runs one classifier with the router role and route id tagged on its call."""
        list_choices: list[AIClassificationChoice] = [
            AIClassificationChoice(value=tier.name, description=tier.description)
            for tier in self._config.tiers
        ]
        str_instructions: str = STR_ROUTING_INSTRUCTIONS
        if self._config.classifier and self._config.classifier.instructions:
            str_instructions = f"{self._config.classifier.instructions.strip()}\n{STR_ROUTING_INSTRUCTIONS}"
        token = self._push_tags(
            {TAG_ROUTER_ROLE: TAG_VALUE_CLASSIFIER_ROLE, TAG_ROUTE_ID: str_route_id}
        )
        try:
            # Normal return with the classifier's decision.
            return attempt.classifier.classify_choice(
                str_text,
                list_choices,
                instructions=str_instructions,
                request_timeout_seconds=attempt.timeout_seconds,
            )
        finally:
            reset_observability_context(token)

    async def _aclassify(
        self, str_text: str, str_route_id: str, attempt: _ClassifierAttempt
    ) -> AIClassificationResult:
        """Async twin of _classify; falls back to the sync path without async support."""
        if not attempt.classifier.capabilities.supports_async:
            # Early return via the sync path.
            return self._classify(str_text, str_route_id, attempt)
        list_choices: list[AIClassificationChoice] = [
            AIClassificationChoice(value=tier.name, description=tier.description)
            for tier in self._config.tiers
        ]
        str_instructions: str = STR_ROUTING_INSTRUCTIONS
        if self._config.classifier and self._config.classifier.instructions:
            str_instructions = f"{self._config.classifier.instructions.strip()}\n{STR_ROUTING_INSTRUCTIONS}"
        token = self._push_tags(
            {TAG_ROUTER_ROLE: TAG_VALUE_CLASSIFIER_ROLE, TAG_ROUTE_ID: str_route_id}
        )
        try:
            # Normal return with the classifier's decision.
            return await attempt.classifier.aclassify_choice(
                str_text,
                list_choices,
                instructions=str_instructions,
                request_timeout_seconds=attempt.timeout_seconds,
            )
        finally:
            reset_observability_context(token)

    async def _aselect(
        self,
        *,
        str_text: str,
        messages: list[dict[str, Any]] | None,
        str_route: str | None,
        str_operation: str,
        str_route_id: str,
        str_floor: str | None = None,
        str_ceiling: str | None = None,
    ) -> tuple[int | None, str, AIClassificationResult | None]:
        """Async twin of _select."""
        pin: AIFallbackCandidate | None = current_model_pin()
        int_ceiling: int | None = (
            None if pin is not None else self._ceiling_index(str_ceiling, str_floor)
        )
        ROUTE_CEILING_INDEX.set(int_ceiling)
        ROUTE_CLASSIFIER_LABEL.set(None)
        if pin is not None:
            # Early return: the pin decides the route; nothing is classified.
            return self._pin_tier(pin), ROUTE_METHOD_MODEL_PIN, None
        int_index, str_method, decision = await self._aselect_unfloored(
            str_text=str_text,
            messages=messages,
            str_route=str_route,
            str_operation=str_operation,
            str_route_id=str_route_id,
        )
        int_floored, str_floored = self._apply_floor(
            int_index, str_method, messages, str_floor
        )
        # Normal return with the floored and capped selection.
        return (
            *self._apply_ceiling(int_floored, str_floored, int_ceiling),
            decision,
        )

    async def _aselect_unfloored(
        self,
        *,
        str_text: str,
        messages: list[dict[str, Any]] | None,
        str_route: str | None,
        str_operation: str,
        str_route_id: str,
    ) -> tuple[int | None, str, AIClassificationResult | None]:
        """Async twin of _select_unfloored."""
        if str_route is not None or history_family_of(messages or []) is not None:
            # Early return: no classifier call is involved.
            return self._select_unfloored(
                str_text=str_text,
                messages=messages,
                str_route=str_route,
                str_operation=str_operation,
                str_route_id=str_route_id,
            )
        if not self._classifier_attempts or not str_text.strip():
            # Early return: the default route.
            return self._int_default_tier_index, ROUTE_METHOD_DEFAULT, None
        str_text = self._redacted_input_text(str_text)
        last_decision: AIClassificationResult | None = None
        # Loop over the classifiers in order until one gives a tier.
        for int_attempt, attempt in enumerate(self._classifier_attempts):
            float_started: float = time.perf_counter()
            try:
                decision: AIClassificationResult = await self._aclassify(
                    str_text, str_route_id, attempt
                )
            except Exception as exception:
                self._log_classifier_failed(
                    str_operation,
                    str_route_id,
                    attempt=attempt,
                    int_attempt=int_attempt,
                    error=type(exception).__name__,
                    fallback_reason=getattr(exception, "fallback_reason", None),
                    float_started=float_started,
                )
                continue
            last_decision = decision
            pick: tuple[int | None, str] | None = self._pick_for_decision(
                decision,
                attempt,
                int_attempt,
                str_operation,
                str_route_id,
                float_started,
            )
            if pick is not None:
                ROUTE_CLASSIFIER_LABEL.set(attempt.label)
                # Early return with the classified tier.
                return *pick, decision
        # Normal return: no classifier gave a tier, so the default route.
        return self._int_default_tier_index, ROUTE_METHOD_DEFAULT, last_decision

    # ── Dispatch ────────────────────────────────────────────────────────────

    def _tier_takes_family(self, int_index: int, str_family: str | None) -> bool:
        """
        True when a tier may serve this call. A family-pinned history can
        only replay on a tier with a candidate of that family.
        """
        # Normal return with the family check.
        return str_family is None or any(
            self._candidate_family(candidate) == str_family
            for candidate in self._config.tiers[int_index].candidates
        )

    def _next_tier_up(self, int_index: int, str_family: str | None) -> int | None:
        """
        The next tier above one that may serve this call, or None. A
        route_ceiling bounds the climb.
        """
        int_ceiling: int | None = ROUTE_CEILING_INDEX.get()
        int_top: int = (
            len(self._config.tiers)
            if int_ceiling is None
            else min(len(self._config.tiers), int_ceiling + 1)
        )
        # Loop upward for the first tier that can take the call.
        for int_next in range(int_index + 1, int_top):
            if self._tier_takes_family(int_next, str_family):
                # Early return with the eligible tier.
                return int_next
        # Normal return: nothing above may serve the call.
        return None

    def _next_tier(
        self, int_current: int, int_pick: int, str_family: str | None
    ) -> int | None:
        """
        Where a call goes after its current tier is exhausted, or None.

        Upward from the current tier first. With on_exhausted "any", once
        nothing above may serve, the tiers below the pick follow, nearest
        first; a call already below the pick keeps going down.
        """
        if int_current >= int_pick:
            int_up: int | None = self._next_tier_up(int_current, str_family)
            if int_up is not None:
                # Early return with the next tier up.
                return int_up
            int_below: int = int_pick - 1
        else:
            int_below = int_current - 1
        if self._config.on_exhausted != "any":
            # Early return: only "any" descends.
            return None
        # Loop downward for the nearest lower tier that can take the call.
        for int_next in range(int_below, -1, -1):
            if self._tier_takes_family(int_next, str_family):
                # Early return with the lower tier.
                return int_next
        # Normal return: no tier may serve the call.
        return None

    def _should_escalate(
        self,
        int_index: int | None,
        int_pick: int | None,
        exception: BaseException,
        str_family: str | None,
    ) -> bool:
        """
        True when a failed tier should hand the call to the next tier up.

        Only a trigger failure on a tier that has an eligible tier above it
        escalates; the default chain, "raise" mode, a non-trigger error, and
        the top tier all re-raise.
        """
        if int_index is None or self._config.on_exhausted == "raise":
            # Early return: nothing above the default chain, or raise mode.
            return False
        if int_pick is None or self._next_tier(int_index, int_pick, str_family) is None:
            # Early return: no tier above may serve the call.
            return False
        reason: Any = getattr(exception, "fallback_reason", None)
        client: AiFallbackCompletions | None = self._tier_clients.get(int_index)
        frozenset_reasons: frozenset[AiFallbackReason] = (
            client.fallback_on if client is not None else self._fallback_on
        )
        # Normal return: escalate only on a trigger reason.
        return reason is not None and reason in frozenset_reasons

    def _run(
        self,
        str_operation: str,
        call: Callable[[AIBaseCompletions], T],
        *,
        int_index: int | None,
        str_method: str,
        decision: AIClassificationResult | None,
        str_route_id: str,
        messages: list[dict[str, Any]] | None = None,
    ) -> T:
        """
        Runs one call on the selected tier, escalating on exhaustion.

        Args:
            str_operation: Method name, for logs.
            call: Invokes the operation on one client.
            int_index: Selected tier, or None for the default chain.
            str_method: How the tier was chosen, for logs.
            decision: The classifier's result, if it ran.
            str_route_id: Correlation id for this call's events.
            messages: The call's history, so escalation stays in its family.

        Returns:
            The first successful result.
        """
        self._log_routed(str_operation, str_route_id, int_index, str_method, decision)
        str_family: str | None = history_family_of(messages or [])
        int_current: int | None = int_index
        while True:
            client: AIBaseCompletions | None = self._client_at(int_current)
            if str_method == ROUTE_METHOD_MODEL_PIN:
                client = self._pin_client(client, int_current)
            if client is None:
                int_current = self._next_after_unbuildable(
                    int_current, int_index, str_operation, str_route_id, str_family
                )
                continue
            token = self._push_tags(
                {
                    TAG_ROUTE_ID: str_route_id,
                    TAG_ROUTE_TIER: self._tier_label(int_current),
                    TAG_ROUTE_METHOD: str_method,
                }
            )
            try:
                result: T = call(client)
            except Exception as exception:
                if str_method == ROUTE_METHOD_MODEL_PIN or not self._should_escalate(
                    int_current, int_index, exception, str_family
                ):
                    raise
                assert int_current is not None and int_index is not None
                int_next: int | None = self._next_tier(
                    int_current, int_index, str_family
                )
                assert int_next is not None
                self._log_tier_exhausted(
                    str_operation, str_route_id, int_current, int_next, exception
                )
                int_current = int_next
                continue
            finally:
                reset_observability_context(token)
            note_served_route(
                route_tier=self._tier_label(int_current),
                route_method=str_method,
                route_confidence=(
                    decision.confidence if decision is not None else None
                ),
            )
            self._last_tier_index = int_current
            self._last_route_client = client
            # Normal return with the result.
            return result

    async def _arun(
        self,
        str_operation: str,
        call: Callable[[AIBaseCompletions], Awaitable[T]],
        *,
        int_index: int | None,
        str_method: str,
        decision: AIClassificationResult | None,
        str_route_id: str,
        messages: list[dict[str, Any]] | None = None,
    ) -> T:
        """Async twin of _run."""
        self._log_routed(str_operation, str_route_id, int_index, str_method, decision)
        str_family: str | None = history_family_of(messages or [])
        int_current: int | None = int_index
        while True:
            client: AIBaseCompletions | None = await self._aclient_at(int_current)
            if str_method == ROUTE_METHOD_MODEL_PIN:
                client = self._pin_client(client, int_current)
            if client is None:
                int_current = self._next_after_unbuildable(
                    int_current, int_index, str_operation, str_route_id, str_family
                )
                continue
            token = self._push_tags(
                {
                    TAG_ROUTE_ID: str_route_id,
                    TAG_ROUTE_TIER: self._tier_label(int_current),
                    TAG_ROUTE_METHOD: str_method,
                }
            )
            try:
                result: T = await call(client)
            except Exception as exception:
                if str_method == ROUTE_METHOD_MODEL_PIN or not self._should_escalate(
                    int_current, int_index, exception, str_family
                ):
                    raise
                assert int_current is not None and int_index is not None
                int_next: int | None = self._next_tier(
                    int_current, int_index, str_family
                )
                assert int_next is not None
                self._log_tier_exhausted(
                    str_operation, str_route_id, int_current, int_next, exception
                )
                int_current = int_next
                continue
            finally:
                reset_observability_context(token)
            note_served_route(
                route_tier=self._tier_label(int_current),
                route_method=str_method,
                route_confidence=(
                    decision.confidence if decision is not None else None
                ),
            )
            self._last_tier_index = int_current
            self._last_route_client = client
            # Normal return with the result.
            return result

    def _next_after_unbuildable(
        self,
        int_index: int | None,
        int_pick: int | None,
        str_operation: str,
        str_route_id: str,
        str_family: str | None,
    ) -> int | None:
        """
        Picks where a call goes when its tier could not be built: the next
        eligible tier up in escalate mode, else the error propagates.
        """
        if int_index is None:
            # Should not happen: the default client is always built.
            raise AiProviderRequestError(
                "Router default chain is unavailable.",
                status_code=None,
                fallback_reason=None,
            )
        int_next: int | None = (
            None
            if self._config.on_exhausted == "raise"
            else self._next_tier(
                int_index, int_pick if int_pick is not None else int_index, str_family
            )
        )
        if int_next is None:
            raise AiProviderRequestError(
                f"Router tier {self._config.tiers[int_index].name!r} could not be "
                "built and no other tier may serve this call.",
                status_code=None,
                fallback_reason=None,
            )
        _LOGGER.error(
            "ROUTER: %s cannot use tier %s (unbuildable); moving to %s.",
            str_operation,
            self._config.tiers[int_index].name,
            self._config.tiers[int_next].name,
            extra={
                "ai_router_event": ROUTER_EVENT_TIER_EXHAUSTED,
                "route_id": str_route_id,
                "operation": str_operation,
                "tier": self._config.tiers[int_index].name,
                "fallback_reason": "unbuildable",
                "escalate_to": self._config.tiers[int_next].name,
            },
        )
        # Normal return with the next eligible tier.
        return int_next

    @staticmethod
    def _push_tags(dict_tags: dict[str, str]) -> Any:
        """Replaces the observability context with the same ids and merged tags."""
        context: ObservabilityContextModel = get_observability_context()
        # Normal return with the reset token.
        return set_observability_context(
            caller_id=context.caller_id,
            session_id=context.session_id,
            workflow_id=context.workflow_id,
            tags={**dict(context.tags), **dict_tags},
        )

    # ── Model pins ──────────────────────────────────────────────────────────

    def _known_pin_candidates(self) -> list[AIFallbackCandidate]:
        """The default chain's candidates, then every tier's, for a bare-model pin."""
        list_candidates: list[AIFallbackCandidate] = list(
            self._default_client._known_pin_candidates()
        )
        # Loop over the tiers to add their candidates in tier order.
        for tier in self._config.tiers:
            list_candidates.extend(tier.candidates)
        # Normal return with every configured candidate.
        return list_candidates

    def _model_pin_target(self, pin: AIFallbackCandidate) -> AIBaseCompletions:
        """The router serves its own pins."""
        # Normal return: send_prompt picks the pinned route.
        return self

    def _pin_tier(self, pin: AIFallbackCandidate) -> int | None:
        """
        The route a pinned call runs on: the default chain when it holds the
        pinned model, else the first tier that does, else the default chain.
        """
        if (
            find_pinned_candidate(pin, self._default_client._known_pin_candidates())
            is not None
        ):
            # Early return: the default chain holds the pinned model.
            return None
        # Loop over the tiers for the first that holds the pinned model.
        for int_index, tier in enumerate(self._config.tiers):
            if find_pinned_candidate(pin, tier.candidates) is not None:
                # Early return with that tier.
                return int_index
        # Normal return: the default chain falls back for an unlisted pin.
        return None

    def _pin_client(
        self, client: AIBaseCompletions | None, int_index: int | None
    ) -> AIBaseCompletions:
        """
        The client that runs a pinned call on the chosen route.

        Raises:
            AiProviderConfigurationError: The route could not be built, or
                its client cannot serve a pin.
        """
        pin: AIFallbackCandidate | None = current_model_pin()
        target: AIBaseCompletions | None = (
            client._model_pin_target(pin)
            if client is not None and pin is not None
            else client
        )
        if target is None:
            raise AiProviderConfigurationError(
                f"Router route {self._tier_label(int_index)} cannot serve a call "
                f"pinned to {pin.label if pin is not None else 'a model'}."
            )
        # Normal return with the route's pin-aware client.
        return target

    # ── Logging ─────────────────────────────────────────────────────────────

    def _log_routed(
        self,
        str_operation: str,
        str_route_id: str,
        int_index: int | None,
        str_method: str,
        decision: AIClassificationResult | None,
    ) -> None:
        context: ObservabilityContextModel = get_observability_context()
        _LOGGER.info(
            "ROUTED: %s -> %s (%s%s).",
            str_operation,
            self._tier_label(int_index),
            str_method,
            (
                f", confidence {decision.confidence}"
                if decision is not None and decision.confidence is not None
                else ""
            ),
            extra=filter_log_identifiers(
                {
                    "ai_router_event": ROUTER_EVENT_ROUTED,
                    "route_id": str_route_id,
                    "operation": str_operation,
                    "tier": self._tier_label(int_index),
                    "tier_index": int_index,
                    "method": str_method,
                    "classifier": ROUTE_CLASSIFIER_LABEL.get(),
                    "classifier_engine": (
                        decision.provider_engine if decision is not None else None
                    ),
                    "classifier_model": (
                        decision.model_name if decision is not None else None
                    ),
                    "confidence": decision.confidence if decision is not None else None,
                    "probabilities": (
                        decision.probabilities if decision is not None else None
                    ),
                    "classifier_latency_ms": (
                        decision.latency_ms if decision is not None else None
                    ),
                    "classifier_input_tokens": (
                        decision.usage.input_tokens if decision is not None else None
                    ),
                    "classifier_token_source": (
                        decision.token_source if decision is not None else None
                    ),
                    "classifier_usd_cost": (
                        self._classifier_cost() if decision is not None else None
                    ),
                    "caller_id": context.caller_id,
                    "session_id": context.session_id,
                    "workflow_id": context.workflow_id,
                    "config_id": self.config_id,
                    "config_version": self.config_version,
                },
                self._get_observability_middleware,
            ),
        )

    @staticmethod
    def _classifier_cost() -> float | None:
        """
        USD cost of this request's classifier call, read from the request
        ledger so it matches the classifier's own cost event (cache tokens
        included), or None when unpriced or no request is open.
        """
        scope: RequestCostScope | None = current_request_cost_scope()
        if scope is None:
            # Early return: no request ledger to read.
            return None
        usd_cost: Decimal | None = scope.classifier_cost()
        # Normal return with the ledger's classifier spend.
        return float(usd_cost) if usd_cost is not None else None

    def _log_classifier_failed(
        self,
        str_operation: str,
        str_route_id: str,
        *,
        attempt: _ClassifierAttempt,
        int_attempt: int,
        error: str,
        fallback_reason: Any,
        float_started: float,
        decision: AIClassificationResult | None = None,
    ) -> None:
        bool_has_next: bool = int_attempt + 1 < len(self._classifier_attempts)
        str_routed_to: str = (
            f"classifier {self._classifier_attempts[int_attempt + 1].label}"
            if bool_has_next
            else self._tier_label(self._int_default_tier_index)
        )
        _LOGGER.warning(
            "ROUTER: classifier %s failed on %s (%s); %s %s.",
            attempt.label,
            str_operation,
            error,
            "trying" if bool_has_next else "routing to",
            str_routed_to,
            extra={
                "ai_router_event": ROUTER_EVENT_CLASSIFIER_FAILED,
                "route_id": str_route_id,
                "operation": str_operation,
                "classifier": attempt.label,
                "classifier_position": int_attempt,
                "classifier_engine": (
                    decision.provider_engine
                    if decision is not None
                    else attempt.classifier._resolve_observability_provider_engine()
                ),
                "classifier_model": (
                    decision.model_name
                    if decision is not None
                    else attempt.classifier.model_name
                ),
                "error": error,
                "fallback_reason": (
                    fallback_reason.value
                    if isinstance(fallback_reason, AiFallbackReason)
                    else fallback_reason
                ),
                "latency_ms": (time.perf_counter() - float_started) * 1000.0,
                "routed_to": (
                    "next_classifier"
                    if bool_has_next
                    else self._tier_label(self._int_default_tier_index)
                ),
                "next_classifier": (
                    self._classifier_attempts[int_attempt + 1].label
                    if bool_has_next
                    else None
                ),
            },
        )

    def _log_tier_exhausted(
        self,
        str_operation: str,
        str_route_id: str,
        int_index: int,
        int_next: int,
        exception: BaseException,
    ) -> None:
        reason: Any = getattr(exception, "fallback_reason", None)
        str_reason: Any = (
            reason.value if isinstance(reason, AiFallbackReason) else reason
        )
        bool_down: bool = int_next < int_index
        _LOGGER.error(
            "ROUTER: %s exhausted tier %s (%s); %s to %s: %s",
            str_operation,
            self._config.tiers[int_index].name,
            str_reason,
            "descending" if bool_down else "escalating",
            self._config.tiers[int_next].name,
            exception,
            extra={
                "ai_router_event": ROUTER_EVENT_TIER_EXHAUSTED,
                "route_id": str_route_id,
                "operation": str_operation,
                "tier": self._config.tiers[int_index].name,
                "fallback_reason": str_reason,
                "escalate_to": self._config.tiers[int_next].name,
                "direction": "down" if bool_down else "up",
                "config_id": self.config_id,
            },
        )
        if bool_down:
            _LOGGER.warning(
                "ROUTER: %s is moving down to tier %s; the answer may be weaker "
                "than the classifier asked for.",
                str_operation,
                self._config.tiers[int_next].name,
                extra={
                    "ai_router_event": ROUTER_EVENT_TIER_DESCENDED,
                    "route_id": str_route_id,
                    "operation": str_operation,
                    "tier": self._config.tiers[int_index].name,
                    "descend_to": self._config.tiers[int_next].name,
                    "fallback_reason": str_reason,
                },
            )

    # ── Route preview ───────────────────────────────────────────────────────

    def preview_route(
        self,
        prompt: str | None = None,
        *,
        messages: list[dict[str, Any]] | None = None,
        system_prompt: str | None = None,
        max_response_tokens: int | None = None,
        provider_options: dict[str, Any] | None = None,
        bool_count_tokens: bool = False,
    ) -> AIRoutePreview:
        """
        Picks the tier this request would use, exactly as a call would (the
        classifier, overrides, floors, a pinned history), then previews that
        tier's chain. The classifier call is real and billed; its cost is on
        the preview as `classifier_usd`. Nothing is sent to an answering
        model, and no route is logged.
        """
        _, str_route, str_floor, str_ceiling = self._strip_route_option(
            provider_options
        )
        str_route_id: str = uuid.uuid4().hex
        with request_cost_scope(
            "preview_route", default_request_id=str_route_id
        ) as scope:
            int_index, str_method, decision = self._select(
                str_text=classification_text_for(prompt, messages),
                messages=messages,
                str_route=str_route,
                str_floor=str_floor,
                str_ceiling=str_ceiling,
                str_operation="preview_route",
                str_route_id=str_route_id,
            )
        client: AIBaseCompletions | None = self._client_at(int_index)
        if client is None:
            # The tier cannot be built; the call would move on, so preview
            # the default route.
            client, int_index = self._default_client, None
        preview: AIRoutePreview = client.preview_route(
            prompt,
            messages=messages,
            system_prompt=system_prompt,
            max_response_tokens=max_response_tokens,
            bool_count_tokens=bool_count_tokens,
        )
        classifier_usd: Any = (
            scope.report.classifier_usd if scope.report is not None else None
        )
        # Normal return with the tier, how it was chosen, and the preview cost.
        return preview.model_copy(
            update={
                "tier": (
                    self._config.tiers[int_index].name
                    if int_index is not None
                    else None
                ),
                "method": str_method,
                "confidence": decision.confidence if decision is not None else None,
                "classifier_usd": classifier_usd or preview.classifier_usd,
                "config_id": self.config_id or preview.config_id,
            }
        )

    # ── Route classification ────────────────────────────────────────────────

    def classify_route(
        self,
        prompt: str | None = None,
        *,
        messages: list[dict[str, Any]] | None = None,
        provider_options: dict[str, Any] | None = None,
    ) -> AIRouteDecision:
        """
        Picks the tier this request would use, exactly as a call would (the
        classifier, overrides, floors, ceilings, a pinned history), and
        returns it with the tier's candidates. Builds and calls none of the
        candidates, so a caller can run them itself. The classifier call is
        real and billed; its cost is on the decision as `classifier_usd`.
        No route is logged, and the follow-up ratchet is not advanced.

        Args:
            prompt: The request text, when it is a single prompt.
            messages: The request history, when it is a conversation.
            provider_options: Only `route`, `route_floor` and
                `route_ceiling` are read.

        Returns:
            AIRouteDecision: The tier, how it was chosen, and its candidates.

        Raises:
            ValueError: A route option names no tier, or route_floor sits
                above route_ceiling.
        """
        _, str_route, str_floor, str_ceiling = self._strip_route_option(
            provider_options
        )
        str_route_id: str = uuid.uuid4().hex
        with request_cost_scope(
            "classify_route", default_request_id=str_route_id
        ) as scope:
            int_index, str_method, decision = self._select(
                str_text=classification_text_for(prompt, messages),
                messages=messages,
                str_route=str_route,
                str_floor=str_floor,
                str_ceiling=str_ceiling,
                str_operation="classify_route",
                str_route_id=str_route_id,
            )
        # Normal return with the pick and its candidates.
        return self._route_decision(int_index, str_method, decision, scope)

    async def aclassify_route(
        self,
        prompt: str | None = None,
        *,
        messages: list[dict[str, Any]] | None = None,
        provider_options: dict[str, Any] | None = None,
    ) -> AIRouteDecision:
        """Async twin of classify_route."""
        _, str_route, str_floor, str_ceiling = self._strip_route_option(
            provider_options
        )
        str_route_id: str = uuid.uuid4().hex
        with request_cost_scope(
            "classify_route", default_request_id=str_route_id
        ) as scope:
            int_index, str_method, decision = await self._aselect(
                str_text=classification_text_for(prompt, messages),
                messages=messages,
                str_route=str_route,
                str_floor=str_floor,
                str_ceiling=str_ceiling,
                str_operation="classify_route",
                str_route_id=str_route_id,
            )
        # Normal return with the pick and its candidates.
        return self._route_decision(int_index, str_method, decision, scope)

    def _route_decision(
        self,
        int_index: int | None,
        str_method: str,
        decision: AIClassificationResult | None,
        scope: Any,
    ) -> AIRouteDecision:
        """The decision for a selection: the tier's candidates, or the default chain's."""
        candidates: list[AIFallbackCandidate] = (
            list(self._config.tiers[int_index].candidates)
            if int_index is not None
            else list(self._default_client._known_pin_candidates())
        )
        classifier_usd: Any = (
            scope.report.classifier_usd if scope.report is not None else None
        )
        # Normal return with the decision.
        return AIRouteDecision(
            tier=self._tier_label(int_index) if int_index is not None else None,
            method=str_method,
            confidence=decision.confidence if decision is not None else None,
            thinking=(
                self._tier_thinking(int_index)
                if int_index is not None
                else self._thinking_level
            ),
            candidates=candidates,
            classifier=ROUTE_CLASSIFIER_LABEL.get(),
            classifier_usd=classifier_usd or Decimal("0"),
            config_id=self.config_id,
        )

    # ── Public API ──────────────────────────────────────────────────────────

    def send_prompt(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        max_response_tokens: int | None = None,
        request_timeout_seconds: float | None = None,
        other_params: AICompletionsPromptParamsBase | None = None,
    ) -> str:
        str_route_id: str = uuid.uuid4().hex

        def _routed() -> str:
            int_index, str_method, decision = self._select(
                str_text=prompt,
                messages=None,
                str_route=None,
                str_operation="send_prompt",
                str_route_id=str_route_id,
            )
            # Normal return with the serving tier's text.
            return self._run(
                "send_prompt",
                lambda client: client.send_prompt(
                    prompt,
                    system_prompt=system_prompt,
                    max_response_tokens=max_response_tokens,
                    request_timeout_seconds=request_timeout_seconds,
                    other_params=other_params,
                ),
                int_index=int_index,
                str_method=str_method,
                decision=decision,
                str_route_id=str_route_id,
            )

        # Normal return: the classifier and every tier attempt are charged
        # to one request keyed by the route id.
        return self._with_request_cost_scope(
            "send_prompt", _routed, default_request_id=str_route_id
        )

    async def asend_prompt(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        max_response_tokens: int | None = None,
        request_timeout_seconds: float | None = None,
        other_params: AICompletionsPromptParamsBase | None = None,
    ) -> str:
        str_route_id: str = uuid.uuid4().hex

        async def _routed() -> str:
            int_index, str_method, decision = await self._aselect(
                str_text=prompt,
                messages=None,
                str_route=None,
                str_operation="asend_prompt",
                str_route_id=str_route_id,
            )
            # Normal return with the serving tier's text.
            return await self._arun(
                "asend_prompt",
                lambda client: client.asend_prompt(
                    prompt,
                    system_prompt=system_prompt,
                    max_response_tokens=max_response_tokens,
                    request_timeout_seconds=request_timeout_seconds,
                    other_params=other_params,
                ),
                int_index=int_index,
                str_method=str_method,
                decision=decision,
                str_route_id=str_route_id,
            )

        # Normal return with the request-scoped result.
        return await self._awith_request_cost_scope(
            "asend_prompt", _routed, default_request_id=str_route_id
        )

    def send_prompt_streaming(
        self,
        prompt: str,
        *,
        other_params: AICompletionsPromptParamsBase | None = None,
    ) -> Iterator[str]:
        """Classifies once, then streams from the chosen tier; escalation only before the first chunk."""
        str_route_id: str = uuid.uuid4().hex
        # Normal return with the routing generator, charged to one request.
        return self._stream_with_request_cost_scope(
            "send_prompt_streaming",
            lambda: self._stream(prompt, other_params, str_route_id),
            default_request_id=str_route_id,
        )

    def _stream(
        self,
        prompt: str,
        other_params: AICompletionsPromptParamsBase | None,
        str_route_id: str,
    ) -> Iterator[str]:
        int_index, str_method, decision = self._select(
            str_text=prompt,
            messages=None,
            str_route=None,
            str_operation="send_prompt_streaming",
            str_route_id=str_route_id,
        )
        self._log_routed(
            "send_prompt_streaming", str_route_id, int_index, str_method, decision
        )
        int_current: int | None = int_index
        while True:
            client: AIBaseCompletions | None = self._client_at(int_current)
            if client is None:
                int_current = self._next_after_unbuildable(
                    int_current, int_index, "send_prompt_streaming", str_route_id, None
                )
                continue
            token = self._push_tags(
                {
                    TAG_ROUTE_ID: str_route_id,
                    TAG_ROUTE_TIER: self._tier_label(int_current),
                    TAG_ROUTE_METHOD: str_method,
                }
            )
            try:
                iterator: Iterator[str] = client.send_prompt_streaming(
                    prompt, other_params=other_params
                )
                str_first: str = next(iterator)
            except StopIteration:
                reset_observability_context(token)
                self._last_tier_index = int_current
                self._last_route_client = client
                # Early return: an empty stream.
                return
            except Exception as exception:
                reset_observability_context(token)
                if not self._should_escalate(int_current, int_index, exception, None):
                    raise
                assert int_current is not None and int_index is not None
                int_next: int | None = self._next_tier(int_current, int_index, None)
                assert int_next is not None
                self._log_tier_exhausted(
                    "send_prompt_streaming",
                    str_route_id,
                    int_current,
                    int_next,
                    exception,
                )
                int_current = int_next
                continue
            self._last_tier_index = int_current
            self._last_route_client = client
            try:
                yield str_first
                yield from iterator
            finally:
                reset_observability_context(token)
            # Early return: the stream completed on this tier.
            return

    @enveloped_completions_call
    def send_structured_output(
        self,
        prompt: str | None = None,
        *,
        response_model: Type[AIStructuredPrompt] | None = None,
        response_schema: dict[str, Any] | None = None,
        system_prompt: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        max_response_tokens: int = AIBaseCompletions.STRUCTURED_DEFAULT_MAX_RESPONSE_TOKENS,
        request_timeout_seconds: float | None = None,
        provider_options: dict[str, Any] | None = None,
        prompt_cache: AIPromptCacheHint | None = None,
        temperature: float | None = None,
    ) -> AIStructuredOutputResult:
        str_route_id: str = uuid.uuid4().hex
        dict_options, str_route, str_floor, str_ceiling = self._strip_route_option(
            provider_options
        )

        def _routed() -> AIStructuredOutputResult:
            int_index, str_method, decision = self._select(
                str_text=classification_text_for(prompt, messages),
                messages=messages,
                str_route=str_route,
                str_floor=str_floor,
                str_ceiling=str_ceiling,
                str_operation="send_structured_output",
                str_route_id=str_route_id,
            )
            # Normal return with the serving tier's result.
            return self._run(
                "send_structured_output",
                lambda client: client.send_structured_output(
                    prompt,
                    response_model=response_model,
                    response_schema=response_schema,
                    system_prompt=system_prompt,
                    messages=messages,
                    max_response_tokens=max_response_tokens,
                    request_timeout_seconds=request_timeout_seconds,
                    provider_options=dict_options,
                    prompt_cache=prompt_cache,
                    temperature=temperature,
                ),
                int_index=int_index,
                str_method=str_method,
                decision=decision,
                str_route_id=str_route_id,
                messages=messages,
            )

        # Normal return with the request-scoped result.
        with self._purpose_scope(provider_options):
            return self._with_request_cost_scope(
                "send_structured_output",
                _routed,
                default_request_id=str_route_id,
            )

    @aenveloped_completions_call
    async def asend_structured_output(
        self,
        prompt: str | None = None,
        *,
        response_model: Type[AIStructuredPrompt] | None = None,
        response_schema: dict[str, Any] | None = None,
        system_prompt: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        max_response_tokens: int = AIBaseCompletions.STRUCTURED_DEFAULT_MAX_RESPONSE_TOKENS,
        request_timeout_seconds: float | None = None,
        provider_options: dict[str, Any] | None = None,
        prompt_cache: AIPromptCacheHint | None = None,
        temperature: float | None = None,
    ) -> AIStructuredOutputResult:
        str_route_id: str = uuid.uuid4().hex
        dict_options, str_route, str_floor, str_ceiling = self._strip_route_option(
            provider_options
        )

        async def _routed() -> AIStructuredOutputResult:
            int_index, str_method, decision = await self._aselect(
                str_text=classification_text_for(prompt, messages),
                messages=messages,
                str_route=str_route,
                str_floor=str_floor,
                str_ceiling=str_ceiling,
                str_operation="asend_structured_output",
                str_route_id=str_route_id,
            )
            # Normal return with the serving tier's result.
            return await self._arun(
                "asend_structured_output",
                lambda client: client.asend_structured_output(
                    prompt,
                    response_model=response_model,
                    response_schema=response_schema,
                    system_prompt=system_prompt,
                    messages=messages,
                    max_response_tokens=max_response_tokens,
                    request_timeout_seconds=request_timeout_seconds,
                    provider_options=dict_options,
                    prompt_cache=prompt_cache,
                    temperature=temperature,
                ),
                int_index=int_index,
                str_method=str_method,
                decision=decision,
                str_route_id=str_route_id,
                messages=messages,
            )

        # Normal return with the request-scoped result.
        with self._purpose_scope(provider_options):
            return await self._awith_request_cost_scope(
                "asend_structured_output",
                _routed,
                default_request_id=str_route_id,
            )

    @enveloped_completions_call
    def send_conversation(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        *,
        tools: list[AITool] | None = None,
        builtin_tools: Any = None,
        tool_choice: str | None = None,
        max_response_tokens: int | None = None,
        request_timeout_seconds: float | None = None,
        provider_options: dict[str, Any] | None = None,
        prompt_cache: AIPromptCacheHint | None = None,
        temperature: float | None = None,
    ) -> AITurnResult:
        str_route_id: str = uuid.uuid4().hex
        dict_options, str_route, str_floor, str_ceiling = self._strip_route_option(
            provider_options
        )

        def _routed() -> AITurnResult:
            int_index, str_method, decision = self._select(
                str_text=classification_text_for(None, messages),
                messages=messages,
                str_route=str_route,
                str_floor=str_floor,
                str_ceiling=str_ceiling,
                str_operation="send_conversation",
                str_route_id=str_route_id,
            )
            # Normal return with the serving tier's turn.
            return self._run(
                "send_conversation",
                lambda client: client.send_conversation(
                    system_prompt,
                    messages,
                    tools=tools,
                    builtin_tools=builtin_tools,
                    tool_choice=tool_choice,
                    max_response_tokens=max_response_tokens,
                    request_timeout_seconds=request_timeout_seconds,
                    provider_options=dict_options,
                    prompt_cache=prompt_cache,
                    temperature=temperature,
                ),
                int_index=int_index,
                str_method=str_method,
                decision=decision,
                str_route_id=str_route_id,
                messages=messages,
            )

        # Normal return with the request-scoped turn.
        with self._purpose_scope(provider_options):
            return self._with_request_cost_scope(
                "send_conversation",
                _routed,
                default_request_id=str_route_id,
            )

    @aenveloped_completions_call
    async def asend_conversation(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        *,
        tools: list[AITool] | None = None,
        builtin_tools: Any = None,
        tool_choice: str | None = None,
        max_response_tokens: int | None = None,
        request_timeout_seconds: float | None = None,
        provider_options: dict[str, Any] | None = None,
        prompt_cache: AIPromptCacheHint | None = None,
        temperature: float | None = None,
    ) -> AITurnResult:
        str_route_id: str = uuid.uuid4().hex
        dict_options, str_route, str_floor, str_ceiling = self._strip_route_option(
            provider_options
        )

        async def _routed() -> AITurnResult:
            int_index, str_method, decision = await self._aselect(
                str_text=classification_text_for(None, messages),
                messages=messages,
                str_route=str_route,
                str_floor=str_floor,
                str_ceiling=str_ceiling,
                str_operation="asend_conversation",
                str_route_id=str_route_id,
            )
            # Normal return with the serving tier's turn.
            return await self._arun(
                "asend_conversation",
                lambda client: client.asend_conversation(
                    system_prompt,
                    messages,
                    tools=tools,
                    builtin_tools=builtin_tools,
                    tool_choice=tool_choice,
                    max_response_tokens=max_response_tokens,
                    request_timeout_seconds=request_timeout_seconds,
                    provider_options=dict_options,
                    prompt_cache=prompt_cache,
                    temperature=temperature,
                ),
                int_index=int_index,
                str_method=str_method,
                decision=decision,
                str_route_id=str_route_id,
                messages=messages,
            )

        # Normal return with the request-scoped turn.
        with self._purpose_scope(provider_options):
            return await self._awith_request_cost_scope(
                "asend_conversation",
                _routed,
                default_request_id=str_route_id,
            )

    def send_conversation_streaming(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        *,
        tools: list[AITool] | None = None,
        builtin_tools: Any = None,
        tool_choice: str | None = None,
        max_response_tokens: int | None = None,
        request_timeout_seconds: float | None = None,
        provider_options: dict[str, Any] | None = None,
        prompt_cache: AIPromptCacheHint | None = None,
        temperature: float | None = None,
    ) -> Iterator[AIConversationStreamEvent]:
        """
        Classifies once, then streams the turn from the chosen tier;
        escalation happens only before the first event.
        """
        self._refuse_stream_under_output_redaction()
        str_operation: str = self.STREAM_OPERATION_CONVERSATION
        str_route_id: str = uuid.uuid4().hex
        dict_options, str_route, str_floor, str_ceiling = self._strip_route_option(
            self._stream_provider_options(provider_options)
        )

        def _open() -> Iterator[AIConversationStreamEvent]:
            # Normal return with the routing stream, charged to one request.
            return self._stream_with_request_cost_scope(
                str_operation,
                lambda: self._stream_conversation(
                    system_prompt=system_prompt,
                    messages=messages,
                    tools=tools,
                    builtin_tools=builtin_tools,
                    tool_choice=tool_choice,
                    max_response_tokens=max_response_tokens,
                    request_timeout_seconds=request_timeout_seconds,
                    provider_options=dict_options,
                    prompt_cache=prompt_cache,
                    temperature=temperature,
                    str_route=str_route,
                    str_floor=str_floor,
                    str_ceiling=str_ceiling,
                    str_route_id=str_route_id,
                    purpose_options=provider_options,
                ),
                default_request_id=str_route_id,
            )

        # Normal return with the enveloped stream, isolated from the caller's context.
        return iterate_in_copied_context(
            lambda: self._enveloped_stream(str_operation, _open)
        )

    def _stream_conversation(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[AITool] | None,
        builtin_tools: Any = None,
        tool_choice: str | None,
        max_response_tokens: int | None,
        request_timeout_seconds: float | None,
        provider_options: dict[str, Any] | None,
        prompt_cache: AIPromptCacheHint | None,
        temperature: float | None = None,
        str_route: str | None,
        str_floor: str | None,
        str_ceiling: str | None,
        str_route_id: str,
        purpose_options: dict[str, Any] | None,
    ) -> Iterator[AIConversationStreamEvent]:
        """Generator behind send_conversation_streaming."""
        str_operation: str = self.STREAM_OPERATION_CONVERSATION
        with self._purpose_scope(purpose_options):
            int_index, str_method, decision = self._select(
                str_text=classification_text_for(None, messages),
                messages=messages,
                str_route=str_route,
                str_floor=str_floor,
                str_ceiling=str_ceiling,
                str_operation=str_operation,
                str_route_id=str_route_id,
            )
            self._log_routed(
                str_operation, str_route_id, int_index, str_method, decision
            )
            str_family: str | None = history_family_of(messages or [])
            int_current: int | None = int_index
            # Loop over tiers until one yields its first event.
            while True:
                client: AIBaseCompletions | None = self._client_at(int_current)
                if client is None:
                    int_current = self._next_after_unbuildable(
                        int_current, int_index, str_operation, str_route_id, str_family
                    )
                    continue
                token = self._push_tags(
                    {
                        TAG_ROUTE_ID: str_route_id,
                        TAG_ROUTE_TIER: self._tier_label(int_current),
                        TAG_ROUTE_METHOD: str_method,
                    }
                )
                try:
                    iterator: Iterator[AIConversationStreamEvent] = (
                        client.send_conversation_streaming(
                            system_prompt,
                            messages,
                            tools=tools,
                            builtin_tools=builtin_tools,
                            tool_choice=tool_choice,
                            max_response_tokens=max_response_tokens,
                            request_timeout_seconds=request_timeout_seconds,
                            provider_options=provider_options,
                            prompt_cache=prompt_cache,
                            temperature=temperature,
                        )
                    )
                    first: AIConversationStreamEvent = next(iterator)
                except StopIteration:
                    reset_observability_context(token)
                    self._last_tier_index = int_current
                    self._last_route_client = client
                    # Early return: an empty stream.
                    return
                except Exception as exception:
                    reset_observability_context(token)
                    if not self._should_escalate(
                        int_current, int_index, exception, str_family
                    ):
                        raise
                    assert int_current is not None and int_index is not None
                    int_next: int | None = self._next_tier(
                        int_current, int_index, str_family
                    )
                    assert int_next is not None
                    self._log_tier_exhausted(
                        str_operation, str_route_id, int_current, int_next, exception
                    )
                    int_current = int_next
                    continue
                note_served_route(
                    route_tier=self._tier_label(int_current),
                    route_method=str_method,
                    route_confidence=(
                        decision.confidence if decision is not None else None
                    ),
                )
                self._last_tier_index = int_current
                self._last_route_client = client
                try:
                    yield first
                    yield from iterator
                finally:
                    reset_observability_context(token)
                # Early return: the stream completed on this tier.
                return

    # ── History helpers ─────────────────────────────────────────────────────

    def _client_for_history(
        self, messages: list[dict[str, Any]] | None
    ) -> AIBaseCompletions:
        """The client whose family shaped a history, else the last route."""
        str_family: str | None = history_family_of(messages or [])
        if str_family is None:
            # Early return with the last route.
            return self._last_route_client
        client: AIBaseCompletions | None = self._client_at(
            self._pinned_tier(str_family)
        )
        # Normal return with the pinned client, or the last route if unbuildable.
        return client if client is not None else self._last_route_client

    def build_tool_result_message(
        self,
        *,
        tool_call_id: str,
        result: dict[str, Any],
        is_error: bool = False,
        messages: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        client: AIBaseCompletions = self._client_for_history(messages)
        if isinstance(client, AiFallbackCompletions):
            # Early return via the chain, which routes by the history itself.
            return client.build_tool_result_message(
                tool_call_id=tool_call_id,
                result=result,
                is_error=is_error,
                messages=messages,
            )
        # Normal return via a plain engine, whose base takes no messages.
        return client.build_tool_result_message(
            tool_call_id=tool_call_id, result=result, is_error=is_error
        )

    def extend_messages_with_turn(
        self,
        messages: list[dict[str, Any]],
        turn: AITurnResult,
    ) -> list[dict[str, Any]]:
        """Appends the turn in the shape of the engine that produced it."""
        # Loop over tiers for the candidate that produced the turn.
        for int_index, tier in enumerate(self._config.tiers):
            for candidate in tier.candidates:
                if (
                    turn.provider_engine == candidate.engine
                    and turn.model_name
                    and turn.model_name == candidate.model
                ):
                    client: AIBaseCompletions | None = self._client_at(int_index)
                    if client is not None:
                        # Early return via the producing tier's chain.
                        return client.extend_messages_with_turn(messages, turn)
        # Normal return via the last route, else the default client.
        return self._last_route_client.extend_messages_with_turn(messages, turn)
