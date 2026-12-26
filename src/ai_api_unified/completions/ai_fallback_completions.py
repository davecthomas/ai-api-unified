# ai_fallback_completions.py
"""
Completions client that retries a failed request on another model.

AiFallbackCompletions wraps an ordered list of (engine, model) candidates.
The first is the primary, constructed up front as usual. The rest are built
lazily, the first time a request needs them. Before that, the factory's
configured-model check (util/ai_model_checker.py) has already probed every
candidate: a fallback that does not exist or cannot be reached (no key,
rejected key, extra not installed) is pruned at startup with a WARNING, so
it never breaks startup and never surprises a failover. A build that still
fails at failover time takes the candidate out for the rest of the process.

A request moves to the next candidate only when the engine raises
AiProviderRequestError with a fallback_reason in the configured set (by
default UNAVAILABLE, RATE_LIMITED, QUOTA_EXHAUSTED, and AUTH_REJECTED;
MODEL_UNAVAILABLE is off because it usually means a configuration typo that
should fail loudly).
Every other exception propagates: validation errors, capability errors, a
refusal, or a timeout would not go better on a different model.

Three limits follow from the engines' request shapes:

- A conversation whose history already holds engine-shaped entries
  (assistant raw_content, tool results) cannot replay on another engine
  family. The wrapper reads which family shaped the history, routes the
  turn to the first candidate of that family, and on a trigger failure
  tries the family's later candidates in chain order; candidates of other
  families are left out. A later candidate that then fails for a reason
  that is not a trigger (it may reject a shape only its sibling can replay)
  raises the first failure, with its own chained as the cause. Routing is
  a function of the history, so one client can serve many conversations.
- An account-wide failure (by default QUOTA_EXHAUSTED or AUTH_REJECTED,
  unless the engine marks it per-model) makes the call skip later candidates
  on the same account (same engine and base_url) instead of spending a
  request on each.
- A trigger failure also benches the candidate for a while (see
  ai_fallback_cooldown.py), so later calls start at the next candidate
  instead of paying the failed one's retry backoff again. A resting
  candidate is tried last, never dropped.
- A streaming call fails over only if the error arrives before the first
  chunk; after that the caller already holds partial output.
- Batches, token counting, and capabilities always go to the primary. Cost
  helpers price at the candidate that served the most recent call.

A call pinned to one model (see ai_model_pin.py) starts on that model and
then tries the chain's own candidates in order. A pinned model outside the
chain is built on first use, kept after the configured candidates, and
never tried by an unpinned call.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Awaitable, Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any, ClassVar, Type, TypeVar

from pydantic import BaseModel, ConfigDict

from ..builtin_tools import kinds_of, normalize_builtin_tools
from ..conversation_media import has_neutral_images, is_neutral_content
from ..ai_base import (
    iterate_in_copied_context,
    AIBaseCompletions,
    aenveloped_completions_call,
    enveloped_completions_call,
    AIBatchJob,
    AIBatchRequestItem,
    AIBatchResultItem,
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
from ..ai_provider_exceptions import (
    AiFallbackReason,
    AiProviderConfigurationError,
    AiProviderRequestError,
)
from ..middleware.observability_runtime import (
    get_observability_context,
    reset_observability_context,
    set_observability_context,
)
from ..middleware.request_cost import note_served_route
from ..thinking import parse_thinking_level
from .ai_fallback_cooldown import (
    FALLBACK_EVENT_RESTING,
    AiCandidateCooldowns,
    AIFallbackCooldownPolicy,
    parse_cooldown_policy,
)

_LOGGER: logging.Logger = logging.getLogger(__name__)

T = TypeVar("T")

# Observability tag naming the chain position of the candidate a call is
# trying. A harness engine derives its run id from it (with the route tier),
# so a retried call finds the run it started.
TAG_CANDIDATE_INDEX: str = "candidate_index"


@contextmanager
def candidate_index_scope(int_index: int) -> Iterator[None]:
    """
    Places one candidate's chain position in the request-scoped
    observability context while that candidate runs.

    Args:
        int_index: The candidate's position in the chain's configuration
            (a pinned pair outside it follows the configured ones). It does
            not change with cooldown order, so a retry sees the same value.
    """
    context = get_observability_context()
    token = set_observability_context(
        caller_id=context.caller_id,
        session_id=context.session_id,
        workflow_id=context.workflow_id,
        tags={**dict(context.tags), TAG_CANDIDATE_INDEX: str(int_index)},
    )
    try:
        yield
    finally:
        reset_observability_context(token)


# Values of the `ai_fallback_event` field on this module's log records, so a
# log processor can count and alert on each without parsing the message.
FALLBACK_EVENT_FAILOVER: str = "failover"
FALLBACK_EVENT_SERVED: str = "served_by_fallback"
FALLBACK_EVENT_EXHAUSTED: str = "chain_exhausted"
FALLBACK_EVENT_UNBUILDABLE: str = "candidate_unbuildable"
FALLBACK_EVENT_SKIPPED: str = "candidate_skipped"
FALLBACK_EVENT_REJECTED_HISTORY: str = "candidate_rejected_history"

# Reasons a fallback client acts on unless configured otherwise.
DEFAULT_FALLBACK_REASONS: frozenset[AiFallbackReason] = frozenset(
    {
        AiFallbackReason.UNAVAILABLE,
        AiFallbackReason.RATE_LIMITED,
        AiFallbackReason.QUOTA_EXHAUSTED,
        AiFallbackReason.AUTH_REJECTED,
    }
)

# Roles a provider-neutral conversation history may use. Anything else
# (tool results, engine-shaped assistant turns) is engine-specific.
FROZENSET_NEUTRAL_ROLES: frozenset[str] = frozenset({"user", "assistant", "system"})

# Engine families, by the request shape their conversation history takes.
# Ordered so a subclass module (openai_responses) matches before its base
# (openai) when walking a class's MRO.
# Request-shape family by factory engine token, so a chain can tell which
# candidates share a family before building them. A token outside this map
# is resolved from the built client (engine_family_of) instead.
DICT_ENGINE_FAMILY_BY_TOKEN: dict[str, str] = {
    "openai": "openai",
    "openai-compatible": "openai",
    "openai-responses": "openai-responses",
    "claude": "anthropic",
    "google-gemini": "gemini",
    # "anthropic" is Claude on Bedrock (AiBedrockCompletions): Converse shapes.
    "anthropic": "bedrock",
    "bedrock": "bedrock",
    "nova": "bedrock",
    "llama": "bedrock",
    "mistral": "bedrock",
    "cohere": "bedrock",
    "ai21": "bedrock",
}

TUPLE_ENGINE_FAMILY_MODULE_MARKERS: tuple[tuple[str, str], ...] = (
    ("ai_openai_responses_completions", "openai-responses"),
    ("ai_openai_completions", "openai"),
    ("ai_anthropic_completions", "anthropic"),
    ("ai_bedrock_completions", "bedrock"),
    ("ai_google_gemini_completions", "gemini"),
)

# Top-level item types the Responses API uses in its input list. A message
# item carries a role too, so this check runs before the role-based ones.
FROZENSET_RESPONSES_ITEM_TYPES: frozenset[str] = frozenset(
    {"message", "function_call", "function_call_output", "reasoning"}
)

# Keys a Chat Completions assistant message may carry beyond role and
# content. Any of them marks the history as OpenAI-shaped; other providers
# reject them.
FROZENSET_OPENAI_ASSISTANT_KEYS: frozenset[str] = frozenset(
    {"tool_calls", "function_call", "annotations", "refusal", "audio"}
)

# Keys a provider-neutral message may carry. Exactly these two: OpenAI also
# accepts "name", but Anthropic and Bedrock reject it as an unknown key.
FROZENSET_NEUTRAL_MESSAGE_KEYS: frozenset[str] = frozenset({"role", "content"})

# Content-block keys Converse uses; a block with one of these and no "type"
# is Bedrock-shaped.
FROZENSET_CONVERSE_BLOCK_KEYS: frozenset[str] = frozenset(
    {"text", "toolUse", "toolResult", "image", "document", "cachePoint"}
)


class AIFallbackCandidate(BaseModel):
    """
    One (engine, model) pair in a fallback chain.

    Attributes:
        engine: Completions engine token, as the factory accepts it.
        model: Model name for that engine; blank means the configured
            completions model when it is this engine's, else the engine
            default.
        base_url: Optional API base-URL override for engines that accept one.
    """

    model_config = ConfigDict(frozen=True)

    engine: str
    model: str = ""
    base_url: str | None = None

    @property
    def account_key(self) -> tuple[str, str | None]:
        """Engine and base_url, which together pick the credentials used."""
        # Normal return with the account identity.
        return (self.engine, self.base_url)

    @property
    def label(self) -> str:
        """Short engine:model form for logs."""
        # Normal return with the log label.
        return f"{self.engine}:{self.model or '<default>'}"


def parse_fallback_candidates(str_value: str) -> list[AIFallbackCandidate]:
    """
    Parses the COMPLETIONS_FALLBACKS setting.

    The format is comma-separated `engine:model` pairs. The split is on the
    first colon only, since Bedrock model ids contain colons
    (`bedrock:amazon.nova-lite-v1:0`). A pair with no colon names an engine
    and takes that engine's default model.

    Args:
        str_value: Raw setting text; blank means no fallbacks.

    Returns:
        Candidates in the order given.
    """
    list_candidates: list[AIFallbackCandidate] = []
    # Loop over each comma-separated pair.
    for str_item in str_value.split(","):
        str_pair: str = str_item.strip()
        if not str_pair:
            continue
        str_engine, _, str_model = str_pair.partition(":")
        list_candidates.append(
            AIFallbackCandidate(
                engine=str_engine.strip().lower(), model=str_model.strip()
            )
        )
    # Normal return with the parsed chain.
    return list_candidates


def parse_fallback_reasons(
    value: Iterable[AiFallbackReason | str] | str,
) -> frozenset[AiFallbackReason]:
    """
    Normalizes a fallback-reason set from configuration or code.

    Args:
        value: A comma-separated string of reason values, or an iterable of
            reasons or reason values.

    Returns:
        The reasons as a frozenset.

    Raises:
        ValueError: When a value is not an AiFallbackReason.
    """
    list_raw: list[AiFallbackReason | str] = (
        [item for item in value.split(",")] if isinstance(value, str) else list(value)
    )
    set_reasons: set[AiFallbackReason] = set()
    # Loop over each raw entry so a typo names itself.
    for raw in list_raw:
        if isinstance(raw, AiFallbackReason):
            set_reasons.add(raw)
            continue
        str_token: str = str(raw).strip().lower()
        if not str_token:
            continue
        try:
            set_reasons.add(AiFallbackReason(str_token))
        except ValueError as exception:
            raise ValueError(
                f"Unknown fallback reason {str_token!r}; expected one of "
                f"{', '.join(reason.value for reason in AiFallbackReason)}."
            ) from exception
    # Normal return with the normalized set.
    return frozenset(set_reasons)


def engine_family_of(client: AIBaseCompletions) -> str | None:
    """
    Names the request-shape family of one engine client.

    An engine may declare its family in FALLBACK_ENGINE_FAMILY; otherwise the
    class MRO is walked so vendor subclasses (an OpenAI-compatible vendor
    engine, a Responses engine) resolve to the family whose shapes they use.

    Args:
        client: A completions engine.

    Returns:
        The family name, or None for an engine outside the known set.
    """
    str_declared: Any = getattr(client, "FALLBACK_ENGINE_FAMILY", None)
    if isinstance(str_declared, str):
        # Early return with the engine's own declaration.
        return str_declared
    # Loop over the MRO so the most derived module wins.
    for klass in type(client).__mro__:
        str_module: str = klass.__module__
        for str_marker, str_family in TUPLE_ENGINE_FAMILY_MODULE_MARKERS:
            if str_marker in str_module:
                # Early return with the first family matched.
                return str_family
    # Normal return: unknown family.
    return None


def _image_capability(messages: Any) -> tuple[str, ...]:
    """The capability a candidate needs to read the history's images, if any.

    A candidate on a text-only model is skipped for such a history, so a
    failure on the starting model moves to one that can read it.
    """
    # Normal return with the flag, or nothing.
    return ("accepts_conversation_images",) if has_neutral_images(messages) else ()


# Prefix of a capability that names a built-in tool kind a candidate needs.
STR_BUILTIN_TOOL_CAPABILITY_PREFIX: str = "builtin_tool:"


class _BuiltinToolsNeed(str):
    """
    A call's built-in tools, as a capability a fallback candidate needs.

    Reads as `builtin_tool:<kind>,...` in a log line. A candidate has it
    when it can serve the tools as the call asks: the model has each kind,
    models.json allows it, the provider has a field for each option set,
    and the kinds can share a turn with the caller's own tools when the
    call offers any. For a one-shot prompt, the provider must also run every
    tool itself.
    """

    tuple_tools: tuple[Any, ...]
    bool_own_tools: bool
    bool_one_shot: bool

    def __new__(
        cls,
        tuple_tools: tuple[Any, ...],
        bool_own_tools: bool,
        bool_one_shot: bool = False,
    ) -> "_BuiltinToolsNeed":
        need: _BuiltinToolsNeed = super().__new__(
            cls,
            ",".join(
                f"{STR_BUILTIN_TOOL_CAPABILITY_PREFIX}{str_kind}"
                for str_kind in kinds_of(tuple_tools)
            ),
        )
        need.tuple_tools = tuple_tools
        need.bool_own_tools = bool_own_tools
        need.bool_one_shot = bool_one_shot
        # Normal return with the need.
        return need


def _builtin_tool_capabilities(
    builtin_tools: Any, bool_own_tools: bool = False, bool_one_shot: bool = False
) -> tuple[str, ...]:
    """The capability a candidate needs to run a call's built-in tools.

    A candidate that cannot serve them as asked is skipped, so a failure on
    the starting model moves to one that can.

    Args:
        builtin_tools: The call's built-in tools.
        bool_own_tools: True when the call also offers the caller's own
            tools.
        bool_one_shot: True for a prompt, which the caller cannot answer.
    """
    tuple_tools: tuple[Any, ...] = normalize_builtin_tools(builtin_tools)
    if not tuple_tools:
        # Early return: no tool is offered.
        return ()
    # Normal return with the one need.
    return (_BuiltinToolsNeed(tuple_tools, bool_own_tools, bool_one_shot),)


def _has_capability(client: Any, str_capability: str) -> bool:
    """True when a candidate's model has the named capability."""
    if isinstance(str_capability, _BuiltinToolsNeed):
        if isinstance(client, AIBaseCompletions):
            # Early return with whether the client would serve the call.
            return client.serves_builtin_tools(
                str_capability.tuple_tools,
                own_tools=str_capability.bool_own_tools,
                one_shot=str_capability.bool_one_shot,
            )
        set_kinds: set[Any] = {
            getattr(kind, "value", kind)
            for kind in getattr(client.capabilities, "builtin_tools", ()) or ()
        }
        # Early return with whether the model has every kind.
        return all(tool.kind in set_kinds for tool in str_capability.tuple_tools)
    if str_capability.startswith(STR_BUILTIN_TOOL_CAPABILITY_PREFIX):
        str_kind: str = str_capability[len(STR_BUILTIN_TOOL_CAPABILITY_PREFIX) :]
        # Early return with whether the model has that built-in tool.
        return str_kind in {
            getattr(kind, "value", kind)
            for kind in getattr(client.capabilities, "builtin_tools", ()) or ()
        }
    # Normal return with the capability flag.
    return bool(getattr(client.capabilities, str_capability, False))


def history_family_of(messages: list[dict[str, Any]]) -> str | None:
    """
    Names the engine family that shaped a conversation history.

    Args:
        messages: Caller-managed message history.

    Returns:
        The family name, or None when every message is provider-neutral.
    """
    # Loop over messages until one carries an engine-specific shape.
    for message in messages:
        if not isinstance(message, dict):
            continue
        if "parts" in message:
            # Early return: Gemini content objects.
            return "gemini"
        if message.get("type") in FROZENSET_RESPONSES_ITEM_TYPES or (
            "role" not in message and "type" in message
        ):
            # Early return: Responses API input items, including message
            # items, which carry a role as well as a type.
            return "openai-responses"
        if message.get("role") == "tool" or (
            FROZENSET_OPENAI_ASSISTANT_KEYS & message.keys()
        ):
            # Early return: Chat Completions tool results, tool calls, or an
            # assistant message carrying SDK fields.
            return "openai"
        content: Any = message.get("content")
        if not isinstance(content, list) or is_neutral_content(content):
            # A string, or neutral text and media parts any engine replays.
            continue
        for block in content:
            if isinstance(block, dict):
                if "type" in block:
                    # Early return: Messages API content blocks.
                    return "anthropic"
                if FROZENSET_CONVERSE_BLOCK_KEYS & block.keys():
                    # Early return: Converse content blocks.
                    return "bedrock"
            elif getattr(block, "type", None) is not None:
                # Early return: replayed Messages API SDK objects.
                return "anthropic"
    # Normal return: nothing engine-specific found.
    return None


class AiFallbackCompletions(AIBaseCompletions):
    """
    Completions client that fails over across an ordered candidate chain.

    Construct through AIFactory.get_ai_completions_client(fallbacks=...) or
    the COMPLETIONS_FALLBACKS setting. See the module docstring for the
    failover rules and their limits.
    """

    # Reserved per-call provider_options key; "none" keeps the call on its
    # starting candidate. Stripped before the options reach an engine.
    PROVIDER_OPTION_FALLBACK: ClassVar[str] = "fallback"
    # Streams open on a candidate, whose own stream guard runs; see
    # middleware/response_cache.py.
    BOOL_ROUTES_CALLS: ClassVar[bool] = True

    # Marker for candidates whose construction failed; never retried.
    _UNBUILDABLE: ClassVar[object] = object()

    def __init__(
        self,
        *,
        primary: AIBaseCompletions,
        primary_candidate: AIFallbackCandidate,
        fallback_candidates: Sequence[AIFallbackCandidate],
        client_builder: Callable[[AIFallbackCandidate], AIBaseCompletions],
        fallback_on: Iterable[AiFallbackReason] = DEFAULT_FALLBACK_REASONS,
        cooldown: AIFallbackCooldownPolicy | bool | dict[str, Any] | None = None,
    ) -> None:
        """
        Args:
            primary: The already-constructed primary engine client.
            primary_candidate: The primary's engine and model, for logs and
                result stamping.
            fallback_candidates: Candidates to try, in order, after the primary.
            client_builder: Builds a client for one candidate; called lazily.
            fallback_on: Reasons that move a request to the next candidate.
            cooldown: How long a candidate rests after a trigger failure;
                None means the defaults, False turns cooldowns off.
        """
        super().__init__(model=primary.model)
        self._candidates: list[AIFallbackCandidate] = [
            primary_candidate,
            *fallback_candidates,
        ]
        # Configured candidates come first; pinned models outside the chain
        # are appended after them by _pin_index.
        self._int_configured: int = len(self._candidates)
        self._lock_pins: threading.Lock = threading.Lock()
        self._clients: dict[int, Any] = {0: primary}
        # One lock per candidate, held while it is built, so a pinned call's
        # worker thread and a call on the event loop build it once; builds of
        # different candidates do not wait on each other.
        self._dict_build_locks: dict[int, threading.Lock] = {}
        self._lock_build_locks: threading.Lock = threading.Lock()
        self._client_builder: Callable[[AIFallbackCandidate], AIBaseCompletions] = (
            client_builder
        )
        self._fallback_on: frozenset[AiFallbackReason] = frozenset(fallback_on)
        self._cooldown: AIFallbackCooldownPolicy = parse_cooldown_policy(cooldown)
        # A chain runs on one set of credentials: its primary's. With
        # per-call credentials its cooldowns are kept under their id.
        self.credential_id = getattr(primary, "credential_id", None)
        # Index of the candidate that served the most recent call of any kind.
        self._last_route_index: int = 0

    # ── Introspection and primary-only delegation ───────────────────────────

    @property
    def primary(self) -> AIBaseCompletions:
        """The primary engine client."""
        # Normal return with the eagerly built primary.
        return self._clients[0]

    @property
    def candidates(self) -> list[AIFallbackCandidate]:
        """The chain, primary first."""
        # Normal return with a copy so callers cannot reorder the chain.
        return list(self._candidates[: self._int_configured])

    @property
    def fallback_on(self) -> frozenset[AiFallbackReason]:
        """Reasons that move a request to the next candidate."""
        # Normal return with the configured reason set.
        return self._fallback_on

    @property
    def cooldown(self) -> AIFallbackCooldownPolicy:
        """How long a candidate rests after a trigger failure."""
        # Normal return with the policy.
        return self._cooldown

    @property
    def last_route(self) -> AIFallbackCandidate:
        """The candidate that served the most recent call."""
        # Normal return with the last serving candidate.
        return self._candidates[self._last_route_index]

    @property
    def last_route_client(self) -> AIBaseCompletions:
        """The engine client that served the most recent call."""
        client: AIBaseCompletions | None = self._client_at(self._last_route_index)
        # Normal return: a candidate that served a call was built.
        return client if client is not None else self.primary

    @property
    def last_thinking(self) -> Any:
        """The thinking resolution of the candidate that served the last call."""
        # Normal return via the serving candidate.
        return self.last_route_client.last_thinking

    @property
    def thinking_level(self) -> Any:
        """The primary's level; the setter applies one level to every candidate."""
        # Normal return via the primary, which every candidate mirrors.
        return self.primary.thinking_level

    @thinking_level.setter
    def thinking_level(self, value: Any) -> None:
        self._thinking_level = parse_thinking_level(value)
        # Loop over built candidates, pinned models included, so each applies
        # the level; later builds pick it up in _client_at.
        for _, client in self._built_clients(bool_include_pins=True):
            client.thinking_level = self._thinking_level
        # Normal return after propagating the level.
        return None

    @property
    def capabilities(self) -> AICompletionsCapabilitiesBase:
        """The primary's capabilities."""
        # Normal return with the primary descriptor.
        return self.primary.capabilities

    @property
    def list_model_names(self) -> list[str]:
        """The primary's model catalog."""
        # Normal return with the primary catalog.
        return self.primary.list_model_names

    @property
    def max_context_tokens(self) -> int:
        """The primary's context window."""
        # Normal return with the primary context window.
        return self.primary.max_context_tokens

    def get_org_info(self) -> AIProviderOrgInfoBase:
        """The primary's organization identity."""
        # Normal return with the primary's identity.
        return self.primary.get_org_info()

    def get_org_info_capability(self) -> AIProviderOrgInfoCapability:
        """The primary's organization-identity capability."""
        # Normal return with the primary's capability.
        return self.primary.get_org_info_capability()

    @property
    def price_per_1k_tokens(self) -> float:
        """Blended rate of the candidate that served the most recent call."""
        # Normal return priced at the last route.
        return self.last_route_client.price_per_1k_tokens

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
        """
        Cost at the rates of the candidate that served the most recent call.

        Usage on a turn or structured result names its route in
        provider_engine and model_name; call this right after that call.
        """
        # Normal return priced at the last route.
        return self.last_route_client.compute_completion_cost(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_input_tokens=cached_input_tokens,
            cache_write_5m_tokens=cache_write_5m_tokens,
            cache_write_1h_tokens=cache_write_1h_tokens,
            cache_write_30m_tokens=cache_write_30m_tokens,
            cache_write_12h_tokens=cache_write_12h_tokens,
        )

    # ── Chain mechanics ─────────────────────────────────────────────────────

    def _client_at(self, int_index: int) -> AIBaseCompletions | None:
        """
        Returns the client for one candidate, building it on first use.

        A candidate whose construction fails, for any reason, is logged once
        and skipped on every later request: a missing extra or bad
        configuration does not clear on its own, and a build error must not
        replace the outage error that started the failover.

        Args:
            int_index: Position in the chain.

        Returns:
            The client, or None when the candidate cannot be built.
        """
        if int_index in self._clients:
            cached: Any = self._clients[int_index]
            # Early return with the cached client, or None if unbuildable.
            return None if cached is self._UNBUILDABLE else cached
        with self._build_lock(int_index):
            # Normal return with the client this call or another one built.
            return self._build_client_at(int_index)

    def _build_lock(self, int_index: int) -> threading.Lock:
        """The lock one candidate's build holds, created on first use."""
        with self._lock_build_locks:
            # Normal return with the candidate's lock.
            return self._dict_build_locks.setdefault(int_index, threading.Lock())

    def _build_client_at(self, int_index: int) -> AIBaseCompletions | None:
        """_client_at's build, run with the candidate's build lock held."""
        if int_index in self._clients:
            cached: Any = self._clients[int_index]
            # Early return: another call built it, or failed to, meanwhile.
            return None if cached is self._UNBUILDABLE else cached
        candidate: AIFallbackCandidate = self._candidates[int_index]
        try:
            client: AIBaseCompletions = self._client_builder(candidate)
        except Exception as exception:
            _LOGGER.error(
                "FALLBACK candidate %s cannot be built and will be skipped for "
                "the rest of the process: %s",
                candidate.label,
                exception,
                extra={
                    "ai_fallback_event": FALLBACK_EVENT_UNBUILDABLE,
                    "fallback_candidate": candidate.label,
                },
            )
            self._clients[int_index] = self._UNBUILDABLE
            # Early return: this candidate is out of the chain.
            return None
        if self._thinking_level is not None:
            client.thinking_level = self._thinking_level
        self._clients[int_index] = client
        # Normal return with the newly built client.
        return client

    def _built_clients(
        self, *, bool_include_pins: bool = False
    ) -> list[tuple[int, AIBaseCompletions]]:
        """Candidates already built, in chain order; pinned models only on request."""
        # Normal return with (index, client) for each usable built client.
        return [
            (int_index, client)
            for int_index, client in sorted(self._clients.items())
            if client is not self._UNBUILDABLE
            and (bool_include_pins or int_index < self._int_configured)
        ]

    # ── Model pins ──────────────────────────────────────────────────────────

    def _known_pin_candidates(self) -> list[AIFallbackCandidate]:
        """The configured chain, for resolving a bare-model pin."""
        # Normal return with the configured candidates.
        return self.candidates

    def _model_pin_target(self, pin: AIFallbackCandidate) -> AIBaseCompletions:
        """A chain serves its own pins."""
        # Normal return: this chain starts the call on the pin.
        return self

    def _pin_index(self, pin: AIFallbackCandidate) -> int:
        """
        Chain position of the pinned model, building it on first use when
        the chain does not hold it.

        Unlike a configured fallback, a pinned model that cannot be built
        raises: the caller named it, so a silent move to another model would
        hide the mistake.

        Args:
            pin: The resolved pin.

        Returns:
            The position to start the call from.

        Raises:
            Whatever the client builder raises (a denied model, an unknown
            engine, a missing extra or key).
        """
        from .ai_model_pin import find_pinned_candidate

        with self._lock_pins:
            int_found: int | None = find_pinned_candidate(pin, self._candidates)
            if int_found is not None and int_found < self._int_configured:
                if self._client_at(int_found) is None:
                    raise AiProviderConfigurationError(
                        f"Pinned model {pin.label} is in this chain but could "
                        "not be built; see the earlier FALLBACK error."
                    )
                # Early return with the configured candidate.
                return int_found
            if int_found is not None and self._clients.get(int_found) is not None:
                # Early return with a pinned model built by an earlier call.
                return int_found
            client: AIBaseCompletions = self._client_builder(pin)
            if self._thinking_level is not None:
                client.thinking_level = self._thinking_level
            if int_found is None:
                self._candidates.append(pin)
                int_found = len(self._candidates) - 1
            self._clients[int_found] = client
            # Normal return with the newly built pinned model.
            return int_found

    def _pinned_start(self, int_start: int) -> tuple[int, int | None]:
        """
        Where a call starts, given the active pin.

        Args:
            int_start: The start the call would use unpinned.

        Returns:
            (start position, pinned position or None when not pinned).
        """
        from .ai_model_pin import current_model_pin

        pin: AIFallbackCandidate | None = current_model_pin()
        if pin is None:
            # Early return: not pinned.
            return int_start, None
        int_pin: int = self._pin_index(pin)
        # Normal return: the pin is the start.
        return int_pin, int_pin

    async def _apinned_start(self, int_start: int) -> tuple[int, int | None]:
        """
        Async twin of _pinned_start: a pinned call resolves its start on a
        worker thread, since the first call to a pinned model builds it,
        which can load a provider SDK. The thread sees the active pin, as
        asyncio.to_thread copies the context.
        """
        from .ai_model_pin import current_model_pin

        if current_model_pin() is None:
            # Early return: not pinned.
            return int_start, None
        # Normal return with the pinned start, resolved off the event loop.
        return await asyncio.to_thread(self._pinned_start, int_start)

    def _candidate_family(self, int_index: int) -> str | None:
        """
        Names one candidate's request-shape family without building it.

        Args:
            int_index: Chain position.

        Returns:
            The family from the built client when there is one, else from
            the engine token, else None when neither can say.
        """
        client: Any = self._clients.get(int_index)
        if client is not None and client is not self._UNBUILDABLE:
            # Early return with the built client's own family.
            return engine_family_of(client)
        # Normal return from the engine token, or None for an unknown one.
        return DICT_ENGINE_FAMILY_BY_TOKEN.get(self._candidates[int_index].engine)

    def _route_for_history(
        self, messages: list[dict[str, Any]], *, bool_include_pins: bool = False
    ) -> int | None:
        """
        Picks the candidate a conversation history can replay on.

        Args:
            messages: Caller-managed message history.
            bool_include_pins: Also match pinned models built by earlier
                calls, after the configured chain. For shaping tool results
                only: a call starts on a pin through the pin itself, never
                through history routing.

        Returns:
            None when the history is provider-neutral (any candidate will
            do), otherwise the first built candidate of the family that
            shaped it; a failure there may move to the family's later
            candidates. When no built candidate is of that family, the
            first configured one that is gets built: a fresh client, such
            as one on another server, may be handed history that an
            earlier client's fallback wrote. A history that is not neutral
            but matches no known family (a key a provider's SDK added that
            this module does not list) pins to the candidate that served the
            most recent call, since that is the engine most likely to have
            produced it; guessing the primary would replay a foreign shape
            there.
        """
        if self._history_is_engine_neutral(messages):
            # Early return: neutral history.
            return None
        str_family: str | None = history_family_of(messages)
        if str_family is None:
            # Early return: engine-shaped but unrecognized; stay where the
            # last call was served.
            return self._last_route_index
        # Loop over built candidates for one of the shaping family.
        for int_index, client in self._built_clients(
            bool_include_pins=bool_include_pins
        ):
            if engine_family_of(client) == str_family:
                # Early return with the matching candidate.
                return int_index
        # Loop over the configured candidates not built yet, building one of
        # the shaping family (or of a family only its client can name).
        for int_index in range(self._int_configured):
            if int_index in self._clients or self._candidate_family(int_index) not in (
                str_family,
                None,
            ):
                continue
            client_built: AIBaseCompletions | None = self._client_at(int_index)
            if client_built is not None and (
                engine_family_of(client_built) == str_family
            ):
                # Early return with the newly built candidate of the family.
                return int_index
        # Normal return: no candidate is of the family; the primary will
        # report the shape mismatch as its own error.
        return 0

    def _strip_reserved_options(
        self, provider_options: dict[str, Any] | None
    ) -> tuple[dict[str, Any] | None, bool]:
        """
        Removes the reserved fallback key before options reach an engine.

        Args:
            provider_options: The call's provider_options.

        Returns:
            (options without the key, or None when nothing remains; whether
            fallback is allowed for this call).
        """
        if not provider_options:
            # Early return: nothing to strip.
            return provider_options, True
        dict_copy: dict[str, Any] = dict(provider_options)
        str_value: str = str(dict_copy.pop(self.PROVIDER_OPTION_FALLBACK, "") or "")
        # Normal return with the stripped copy and the opt-out flag.
        return dict_copy or None, str_value.strip().lower() != "none"

    def _attempts(
        self,
        *,
        int_start: int,
        bool_allow_fallback: bool,
        tuple_capabilities: tuple[str, ...],
        set_failed_accounts: set[tuple[str, str | None]],
        str_family: str | None = None,
        int_pin: int | None = None,
    ) -> Iterator[tuple[int, AIBaseCompletions, bool, int | None]]:
        """
        Yields the candidates one call may try, in order.

        A candidate resting after a recent trigger failure moves to the end
        of the order, unless every candidate is resting; the order is then
        the chain's own.

        The starting candidate is never skipped: the engine's own template
        method raises the typed capability error there, as it would without
        a chain. A later candidate that lacks a required capability, or
        whose account already failed this call with an account-level reason,
        is skipped with a warning. With str_family set, a later candidate of
        another family is left out without a log line: it was never a
        choice for this history.

        Args:
            int_start: Chain position to start from.
            bool_allow_fallback: False yields only the starting candidate.
            tuple_capabilities: Capability flags a fallback candidate needs.
            set_failed_accounts: Account keys that failed this call with an
                account-level reason; filled in by _should_continue while the
                caller iterates.
            str_family: When set, only candidates of this request-shape
                family may follow the starting one.
            int_pin: The pinned model's position, when the call is pinned:
                it goes first and keeps its place whether or not it rests,
                and the configured candidates follow in chain order.

        Yields:
            (index, client, is_last, index tried next or None) for each
            candidate to try.
        """
        list_indexes: list[int]
        if not bool_allow_fallback:
            list_indexes = [int_start]
        elif int_pin is not None:
            int_start = int_pin
            list_indexes = [int_pin] + [
                int_index
                for int_index in range(self._int_configured)
                if int_index != int_pin
            ]
        else:
            list_indexes = list(range(int_start, self._int_configured))
        if str_family is not None:
            # Keep the start, the family's candidates, and any candidate
            # whose family is only known once built.
            list_indexes = [
                int_index
                for int_index in list_indexes
                if int_index == int_start
                or self._candidate_family(int_index) in (str_family, None)
            ]
        if bool_allow_fallback and len(list_indexes) > 1:
            list_indexes = (
                [list_indexes[0], *self._order_by_rest(list_indexes[1:])]
                if int_pin is not None
                else self._order_by_rest(list_indexes)
            )
        # Loop over the chain positions this call may use.
        for int_position, int_index in enumerate(list_indexes):
            candidate: AIFallbackCandidate = self._candidates[int_index]
            if candidate.account_key in set_failed_accounts:
                _LOGGER.warning(
                    "FALLBACK candidate %s skipped: its account already failed "
                    "this call.",
                    candidate.label,
                    extra={
                        "ai_fallback_event": FALLBACK_EVENT_SKIPPED,
                        "fallback_candidate": candidate.label,
                    },
                )
                continue
            client: AIBaseCompletions | None = self._client_at(int_index)
            if client is None:
                continue
            if (
                str_family is not None
                and int_index != int_start
                and engine_family_of(client) != str_family
            ):
                # The token did not name a family; the built client does.
                continue
            if int_index != int_start:
                list_missing: list[str] = [
                    str_capability
                    for str_capability in tuple_capabilities
                    if not _has_capability(client, str_capability)
                ]
                if list_missing:
                    _LOGGER.warning(
                        "FALLBACK candidate %s skipped: %s not supported.",
                        self._candidates[int_index].label,
                        ", ".join(list_missing),
                        extra={
                            "ai_fallback_event": FALLBACK_EVENT_SKIPPED,
                            "fallback_candidate": self._candidates[int_index].label,
                        },
                    )
                    continue
            int_next: int | None = (
                list_indexes[int_position + 1]
                if int_position + 1 < len(list_indexes)
                else None
            )
            yield int_index, client, int_next is None, int_next

    def _order_by_rest(self, list_indexes: list[int]) -> list[int]:
        """
        Moves resting candidates behind the others, keeping each group's
        chain order; returns the order unchanged when all, or none, rest.
        """
        if not self._cooldown.enabled:
            # Early return: cooldowns are off.
            return list_indexes
        list_ready: list[int] = []
        list_resting: list[int] = []
        # Loop over the positions to split ready from resting.
        for int_index in list_indexes:
            candidate: AIFallbackCandidate = self._candidates[int_index]
            if AiCandidateCooldowns.resting(
                str_engine=candidate.engine,
                str_model=candidate.model,
                base_url=candidate.base_url,
                **self._cooldown_scope(),
            ):
                list_resting.append(int_index)
            else:
                list_ready.append(int_index)
        if not list_resting or not list_ready:
            # Early return: nothing to reorder.
            return list_indexes
        _LOGGER.debug(
            "FALLBACK: %s resting; this call tries them last.",
            ", ".join(self._candidates[i].label for i in list_resting),
            extra={
                "ai_fallback_event": FALLBACK_EVENT_RESTING,
                "fallback_resting": [self._candidates[i].label for i in list_resting],
            },
        )
        # Normal return: ready candidates first, resting ones last.
        return list_ready + list_resting

    def _mark_served(self, int_index: int) -> None:
        """Ends the cooldown of the candidate that served a call."""
        candidate: AIFallbackCandidate = self._candidates[int_index]
        AiCandidateCooldowns.clear(
            str_engine=candidate.engine,
            str_model=candidate.model,
            base_url=candidate.base_url,
            str_label=candidate.label,
            **self._cooldown_scope(),
        )

    def _cooldown_scope(self) -> dict[str, str]:
        """
        The credential_id argument for a cooldown call: empty for a chain on
        the process's own credentials, so those calls are what they always
        were.
        """
        str_id: str | None = self.credential_id
        # Normal return with the scope, if any.
        return {"credential_id": str_id} if str_id else {}

    def _should_continue(
        self,
        error: AiProviderRequestError,
        *,
        int_index: int,
        bool_is_last: bool,
        str_operation: str,
        set_failed_accounts: set[tuple[str, str | None]],
        int_next: int | None = None,
    ) -> bool:
        """
        Decides whether a failed attempt moves the call to the next candidate,
        and benches the failed candidate on a trigger failure.

        Args:
            error: The typed request error the candidate raised.
            int_index: Chain position that failed.
            bool_is_last: True when no candidate follows.
            int_next: Chain position tried next, for the log line.
            str_operation: Method name, for logs.
            set_failed_accounts: Gains the failed candidate's account key when
                the error is account-wide, so _attempts skips its siblings.

        Returns:
            True to try the next candidate; False to re-raise.
        """
        if error.fallback_reason not in self._fallback_on:
            # Early return: not a fallback trigger, so the error propagates.
            return False
        str_reason: str = error.fallback_reason.value if error.fallback_reason else ""
        failed: AIFallbackCandidate = self._candidates[int_index]
        if error.account_wide:
            set_failed_accounts.add(failed.account_key)
        if error.fallback_reason is not None:
            AiCandidateCooldowns.bench(
                str_engine=failed.engine,
                str_model=failed.model,
                base_url=failed.base_url,
                reason=error.fallback_reason,
                bool_account_wide=error.account_wide,
                float_seconds=self._cooldown.seconds_for(error.fallback_reason),
                str_label=failed.label,
                **self._cooldown_scope(),
            )
        if bool_is_last:
            self._log_exhausted(str_operation, error, self._candidates[int_index].label)
            # Early return: nothing left to try; the caller re-raises.
            return False
        str_next: str = self._candidates[
            int_next if int_next is not None else int_index + 1
        ].label
        _LOGGER.error(
            "FALLBACK: %s failed on %s (%s, status %s); trying %s next: %s",
            str_operation,
            self._candidates[int_index].label,
            str_reason,
            error.status_code,
            str_next,
            error,
            extra={
                "ai_fallback_event": FALLBACK_EVENT_FAILOVER,
                "operation": str_operation,
                "fallback_from": self._candidates[int_index].label,
                "fallback_to": str_next,
                "fallback_reason": str_reason,
                "status_code": error.status_code,
                "config_id": self.config_id,
            },
        )
        # Normal return: move on.
        return True

    def _log_exhausted(
        self,
        str_operation: str,
        last_error: AiProviderRequestError | None,
        str_candidates: str,
    ) -> None:
        """
        Logs that no candidate could serve a request.

        Args:
            str_operation: Method name, for logs.
            last_error: The failure that ended the chain, if any candidate ran.
            str_candidates: Labels of the candidates that were tried or skipped.
        """
        _LOGGER.error(
            "FALLBACK EXHAUSTED: %s failed on every candidate (%s); raising %s.",
            str_operation,
            str_candidates,
            last_error if last_error is not None else "a request error",
            extra={
                "ai_fallback_event": FALLBACK_EVENT_EXHAUSTED,
                "operation": str_operation,
                "fallback_reason": (
                    last_error.fallback_reason.value
                    if last_error is not None and last_error.fallback_reason
                    else ""
                ),
                "config_id": self.config_id,
            },
        )

    def _log_served_by_fallback(
        self,
        int_index: int,
        int_start: int,
        str_operation: str,
        error: AiProviderRequestError,
    ) -> None:
        """
        Logs that a fallback served a request the primary could not.

        Emitted once per request that actually moved, so a dashboard can
        count degraded requests without also counting every later turn of a
        conversation that is pinned to a fallback engine.

        Args:
            int_index: Chain position that served the call.
            int_start: Chain position whose failure started the failover.
            str_operation: Method name, for logs.
            error: The failure that started the failover.
        """
        _LOGGER.warning(
            "FALLBACK SERVED: %s answered by %s after %s failed (%s).",
            str_operation,
            self._candidates[int_index].label,
            self._candidates[int_start].label,
            error.fallback_reason.value if error.fallback_reason else "",
            extra={
                "ai_fallback_event": FALLBACK_EVENT_SERVED,
                "operation": str_operation,
                "fallback_from": self._candidates[int_start].label,
                "fallback_to": self._candidates[int_index].label,
                "fallback_reason": (
                    error.fallback_reason.value if error.fallback_reason else ""
                ),
                "config_id": self.config_id,
            },
        )

    @staticmethod
    def _typed_error(
        client: AIBaseCompletions, exception: Exception
    ) -> AiProviderRequestError | None:
        """
        Returns the typed form of an exception, via the engine's own mapping.

        Streaming providers surface raw SDK errors at the first `next()`, so
        the wrapper asks the engine to classify them the way its blocking
        paths do.

        Args:
            client: The engine that raised.
            exception: What it raised.

        Returns:
            The typed request error, or None when the engine maps nothing.
        """
        if isinstance(exception, AiProviderRequestError):
            # Early return: already typed.
            return exception
        try:
            client._raise_request_error(exception)
        except AiProviderRequestError as typed:
            # Early return with the engine's classification.
            return typed
        # Normal return: not a transport error.
        return None

    def _stamp_route(self, result: T, int_index: int) -> T:
        """
        Records which candidate served a call, on the result where it fits.

        Args:
            result: The value the engine returned.
            int_index: Chain position that served the call.

        Returns:
            The same result; turn and structured results gain route fields.
        """
        self._last_route_index = int_index
        client: AIBaseCompletions | None = self._client_at(int_index)
        note_served_route(
            engine=self._candidates[int_index].engine,
            model=client.model_name if client is not None else None,
        )
        if isinstance(result, (AITurnResult, AIStructuredOutputResult)):
            result.provider_engine = self._candidates[int_index].engine
            result.model_name = client.model_name if client is not None else None
        # Normal return with the (possibly stamped) result.
        return result

    def _run(
        self,
        str_operation: str,
        call: Callable[[AIBaseCompletions], T],
        *,
        tuple_capabilities: tuple[str, ...] = (),
        bool_allow_fallback: bool = True,
        int_start: int = 0,
        str_family: str | None = None,
    ) -> T:
        """
        Runs one call across the chain inside a request-cost scope, so every
        attempt (failed or served) lands on one request total.

        See `_run_chain` for the arguments and the failover rules.
        """
        # Normal return with the chain's result, charged to one request.
        return self._with_request_cost_scope(
            str_operation,
            lambda: self._run_chain(
                str_operation,
                call,
                tuple_capabilities=tuple_capabilities,
                bool_allow_fallback=bool_allow_fallback,
                int_start=int_start,
                str_family=str_family,
            ),
        )

    def _run_chain(
        self,
        str_operation: str,
        call: Callable[[AIBaseCompletions], T],
        *,
        tuple_capabilities: tuple[str, ...] = (),
        bool_allow_fallback: bool = True,
        int_start: int = 0,
        str_family: str | None = None,
    ) -> T:
        """
        Runs one call across the chain until a candidate serves it.

        Args:
            str_operation: Method name, for logs.
            call: Invokes the operation on one client.
            tuple_capabilities: Capability flags a fallback candidate needs.
            bool_allow_fallback: False keeps the call on the starting candidate.
            int_start: Chain position to start from.
            str_family: When set, the history is engine-shaped and only this
                family's candidates may follow the starting one.

        Returns:
            The first successful result.

        Raises:
            AiProviderRequestError: The last eligible failure when no later
                candidate could be tried, or the first ineligible one. On a
                family-bound call, a later candidate's ineligible failure
                raises the first failure instead, with the later one as its
                cause.
        """
        int_start, int_pin = self._pinned_start(int_start)
        last_error: AiProviderRequestError | None = None
        int_failed_from: int = int_start
        set_failed_accounts: set[tuple[str, str | None]] = set()
        # Loop over the chain until a candidate serves the call.
        for int_index, client, bool_is_last, int_next in self._attempts(
            int_start=int_start,
            bool_allow_fallback=bool_allow_fallback,
            tuple_capabilities=tuple_capabilities,
            set_failed_accounts=set_failed_accounts,
            str_family=str_family,
            int_pin=int_pin,
        ):
            try:
                with candidate_index_scope(int_index):
                    result: T = call(client)
            except AiProviderRequestError as error:
                if not self._should_continue(
                    error,
                    int_index=int_index,
                    bool_is_last=bool_is_last,
                    str_operation=str_operation,
                    set_failed_accounts=set_failed_accounts,
                    int_next=int_next,
                ):
                    raised: AiProviderRequestError = self._first_failure(
                        error, last_error, int_index, str_operation, str_family
                    )
                    if raised is error:
                        # Bare re-raise keeps the engine's own cause chain.
                        raise
                    raise raised from error
                if last_error is None:
                    int_failed_from = int_index
                last_error = error
                continue
            if last_error is not None:
                self._log_served_by_fallback(
                    int_index, int_failed_from, str_operation, last_error
                )
            self._mark_served(int_index)
            # Early return with the first result.
            return self._stamp_route(result, int_index)
        # Normal exit: every later candidate was skipped after a failure.
        raise self._exhausted(
            last_error, int_start, str_operation, bool_pinned=int_pin is not None
        )

    async def _arun(
        self,
        str_operation: str,
        call: Callable[[AIBaseCompletions], Awaitable[T]],
        *,
        tuple_capabilities: tuple[str, ...] = (),
        bool_allow_fallback: bool = True,
        int_start: int = 0,
        str_family: str | None = None,
    ) -> T:
        """Async twin of _run."""
        # Normal return with the chain's result, charged to one request.
        return await self._awith_request_cost_scope(
            str_operation,
            lambda: self._arun_chain(
                str_operation,
                call,
                tuple_capabilities=tuple_capabilities,
                bool_allow_fallback=bool_allow_fallback,
                int_start=int_start,
                str_family=str_family,
            ),
        )

    async def _arun_chain(
        self,
        str_operation: str,
        call: Callable[[AIBaseCompletions], Awaitable[T]],
        *,
        tuple_capabilities: tuple[str, ...] = (),
        bool_allow_fallback: bool = True,
        int_start: int = 0,
        str_family: str | None = None,
    ) -> T:
        """Async twin of _run_chain."""
        int_start, int_pin = await self._apinned_start(int_start)
        last_error: AiProviderRequestError | None = None
        int_failed_from: int = int_start
        set_failed_accounts: set[tuple[str, str | None]] = set()
        # Loop over the chain until a candidate serves the call.
        for int_index, client, bool_is_last, int_next in self._attempts(
            int_start=int_start,
            bool_allow_fallback=bool_allow_fallback,
            tuple_capabilities=tuple_capabilities,
            set_failed_accounts=set_failed_accounts,
            str_family=str_family,
            int_pin=int_pin,
        ):
            try:
                with candidate_index_scope(int_index):
                    result: T = await call(client)
            except AiProviderRequestError as error:
                if not self._should_continue(
                    error,
                    int_index=int_index,
                    bool_is_last=bool_is_last,
                    str_operation=str_operation,
                    set_failed_accounts=set_failed_accounts,
                    int_next=int_next,
                ):
                    raised: AiProviderRequestError = self._first_failure(
                        error, last_error, int_index, str_operation, str_family
                    )
                    if raised is error:
                        # Bare re-raise keeps the engine's own cause chain.
                        raise
                    raise raised from error
                if last_error is None:
                    int_failed_from = int_index
                last_error = error
                continue
            if last_error is not None:
                self._log_served_by_fallback(
                    int_index, int_failed_from, str_operation, last_error
                )
            self._mark_served(int_index)
            # Early return with the first result.
            return self._stamp_route(result, int_index)
        # Normal exit: every later candidate was skipped after a failure.
        raise self._exhausted(
            last_error, int_start, str_operation, bool_pinned=int_pin is not None
        )

    def _first_failure(
        self,
        error: AiProviderRequestError,
        first_error: AiProviderRequestError | None,
        int_index: int,
        str_operation: str,
        str_family: str | None,
    ) -> AiProviderRequestError:
        """
        Picks the error to raise when a candidate fails with no trigger.

        On a family-bound call, a later candidate may reject a history that
        only its sibling can replay (a signed thinking block, a reasoning
        item bound to one model). Raising that rejection would hide the
        failure that moved the call, so the first failure is raised and the
        rejection becomes its cause. Everywhere else the error is its own.

        Args:
            error: The failure that is not a trigger.
            first_error: The trigger failure that moved the call, if any.
            int_index: Chain position that failed.
            str_operation: Method name, for logs.
            str_family: The family the call is bound to, if any.

        Returns:
            The error to raise.
        """
        if str_family is None or first_error is None:
            # Normal return: not a family-bound failover.
            return error
        _LOGGER.error(
            "FALLBACK: %s on %s rejected the %s history (status %s); raising "
            "the failure that moved the call: %s",
            str_operation,
            self._candidates[int_index].label,
            str_family,
            error.status_code,
            error,
            extra={
                "ai_fallback_event": FALLBACK_EVENT_REJECTED_HISTORY,
                "operation": str_operation,
                "fallback_candidate": self._candidates[int_index].label,
                "status_code": error.status_code,
            },
        )
        # Normal return with the failure that started the failover.
        return first_error

    def _exhausted(
        self,
        last_error: AiProviderRequestError | None,
        int_start: int,
        str_operation: str,
        *,
        bool_pinned: bool = False,
    ) -> Exception:
        """
        Builds the error to raise when the chain produced no result.

        Args:
            last_error: The last eligible failure, if any candidate ran.
            int_start: The chain position the call started from.
            str_operation: Method name, for logs.
            bool_pinned: True when the call started on a pinned model, so
                the whole chain followed it.

        Returns:
            The last error, or a request error naming an unusable start.
        """
        list_indexes: list[int] = (
            [int_start] + [i for i in range(self._int_configured) if i != int_start]
            if bool_pinned
            else list(range(int_start, self._int_configured))
        )
        self._log_exhausted(
            str_operation,
            last_error,
            ", ".join(self._candidates[i].label for i in list_indexes),
        )
        if last_error is not None:
            # Normal return with the failure that ended the chain.
            return last_error
        # Normal return for the case where the starting candidate could not
        # be built, so nothing ran at all.
        return AiProviderRequestError(
            f"Fallback candidate {self._candidates[int_start].label} could not "
            "be built and no other candidate was eligible for this call.",
            status_code=None,
            fallback_reason=None,
        )

    @staticmethod
    def _history_is_engine_neutral(messages: list[dict[str, Any]]) -> bool:
        """
        Reports whether a conversation history can replay on any engine.

        Neutral history is user, assistant, and system messages whose
        content is plain text or a neutral parts list (text, images, PDFs;
        see conversation_media.py) and that carry no other keys, since a key
        one provider's SDK adds (annotations, refusal) is one another
        rejects.

        Args:
            messages: Caller-managed message history.

        Returns:
            True when every message is provider-neutral.
        """
        # Normal return after checking every message.
        return all(
            isinstance(message, dict)
            and str(message.get("role", "")) in FROZENSET_NEUTRAL_ROLES
            and (
                isinstance(message.get("content"), str)
                or is_neutral_content(message.get("content"))
            )
            and set(message) <= FROZENSET_NEUTRAL_MESSAGE_KEYS
            for message in messages
        )

    def _routing_for(
        self,
        messages: list[dict[str, Any]] | None,
        provider_options: dict[str, Any] | None,
    ) -> tuple[int, bool, dict[str, Any] | None, str | None]:
        """
        Resolves where a history-bearing call starts and how far it may move.

        Args:
            messages: Caller-managed history, if the call carries one.
            provider_options: The call's provider_options.

        Returns:
            (start index, fallback allowed, provider_options for the engine,
            family the call is bound to or None).
        """
        dict_options, bool_allowed = self._strip_reserved_options(provider_options)
        list_messages: list[dict[str, Any]] = messages or []
        int_route: int | None = self._route_for_history(list_messages)
        if int_route is None:
            # Normal return: neutral history starts at the primary.
            return 0, bool_allowed, dict_options, None
        str_family: str | None = history_family_of(list_messages)
        if str_family is None:
            # Normal return: engine-shaped but unrecognized, so pinned to
            # the candidate that served the last call.
            return int_route, False, dict_options, None
        # Normal return: bound to the family that shaped the history.
        return int_route, bool_allowed, dict_options, str_family

    # ── Text prompts ────────────────────────────────────────────────────────

    def send_prompt(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        max_response_tokens: int | None = None,
        request_timeout_seconds: float | None = None,
        other_params: AICompletionsPromptParamsBase | None = None,
    ) -> str:
        """Sends a text prompt, failing over across the chain."""
        # Normal return with the first candidate's text.
        return self._run(
            "send_prompt",
            lambda client: client.send_prompt(
                prompt,
                system_prompt=system_prompt,
                max_response_tokens=max_response_tokens,
                request_timeout_seconds=request_timeout_seconds,
                other_params=other_params,
            ),
            tuple_capabilities=_builtin_tool_capabilities(
                getattr(other_params, "builtin_tools", None), bool_one_shot=True
            ),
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
        """Async twin of send_prompt."""
        # Normal return with the first candidate's text.
        return await self._arun(
            "asend_prompt",
            lambda client: client.asend_prompt(
                prompt,
                system_prompt=system_prompt,
                max_response_tokens=max_response_tokens,
                request_timeout_seconds=request_timeout_seconds,
                other_params=other_params,
            ),
            tuple_capabilities=(
                "supports_async",
                *_builtin_tool_capabilities(
                    getattr(other_params, "builtin_tools", None), bool_one_shot=True
                ),
            ),
        )

    def send_prompt_streaming(
        self,
        prompt: str,
        *,
        other_params: AICompletionsPromptParamsBase | None = None,
    ) -> Iterator[str]:
        """
        Streams a text prompt, failing over only before the first chunk.

        Once a candidate has yielded output the caller holds partial text,
        so a later failure propagates rather than restarting elsewhere.
        """
        # Normal return with the failover-aware generator, charged to one request.
        return self._stream_with_request_cost_scope(
            "send_prompt_streaming",
            lambda: self._stream_with_fallback(prompt, other_params),
        )

    def _stream_with_fallback(
        self,
        prompt: str,
        other_params: AICompletionsPromptParamsBase | None,
    ) -> Iterator[str]:
        """Generator behind send_prompt_streaming."""
        last_error: AiProviderRequestError | None = None
        int_failed_from: int = 0
        set_failed_accounts: set[tuple[str, str | None]] = set()
        # Loop over the chain until a candidate yields its first chunk.
        for int_index, client, bool_is_last, int_next in self._attempts(
            int_start=0,
            bool_allow_fallback=True,
            tuple_capabilities=(
                "supports_streaming",
                *_builtin_tool_capabilities(
                    getattr(other_params, "builtin_tools", None), bool_one_shot=True
                ),
            ),
            set_failed_accounts=set_failed_accounts,
        ):
            iterator: Iterator[str] = client.send_prompt_streaming(
                prompt, other_params=other_params
            )
            try:
                str_first: str = next(iterator)
            except StopIteration:
                self._mark_served(int_index)
                self._last_route_index = int_index
                # Early return: the candidate served an empty stream.
                return
            except Exception as exception:
                # Streaming providers raise the SDK's own error at the first
                # next(); classify it the way the engine's blocking paths do.
                error: AiProviderRequestError | None = self._typed_error(
                    client, exception
                )
                if error is None or not self._should_continue(
                    error,
                    int_index=int_index,
                    bool_is_last=bool_is_last,
                    str_operation="send_prompt_streaming",
                    set_failed_accounts=set_failed_accounts,
                    int_next=int_next,
                ):
                    raise error if error is not None else exception
                if last_error is None:
                    int_failed_from = int_index
                last_error = error
                continue
            if last_error is not None:
                self._log_served_by_fallback(
                    int_index, int_failed_from, "send_prompt_streaming", last_error
                )
            self._mark_served(int_index)
            self._last_route_index = int_index
            yield str_first
            yield from iterator
            # Early return: the stream completed on this candidate.
            return
        # Normal exit: every later candidate was skipped after a failure.
        raise self._exhausted(last_error, 0, "send_prompt_streaming")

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
        Previews the candidate this chain would try first: the primary, or
        the first candidate that is not resting after a recent failure.
        """
        client: AIBaseCompletions = self.primary
        # Loop over the rest-aware order for the first buildable candidate.
        for int_index in self._order_by_rest(list(range(self._int_configured))):
            candidate_client: AIBaseCompletions | None = self._client_at(int_index)
            if candidate_client is not None:
                client = candidate_client
                break
        preview: AIRoutePreview = self._preview_for_client(
            client,
            prompt=prompt,
            messages=messages,
            system_prompt=system_prompt,
            max_response_tokens=max_response_tokens,
            bool_count_tokens=bool_count_tokens,
        )
        # Normal return with the chain's configuration identity.
        return preview.model_copy(
            update={"config_id": self.config_id or preview.config_id}
        )

    def count_tokens(
        self,
        prompt: str,
        *,
        other_params: AICompletionsPromptParamsBase | None = None,
    ) -> int:
        """Counts tokens on the primary; counts are model-specific."""
        # Normal return with the primary's count.
        return self.primary.count_tokens(prompt, other_params=other_params)

    # ── Structured output ───────────────────────────────────────────────────

    def strict_schema_prompt(
        self,
        prompt: str,
        response_model: Type[AIStructuredPrompt],
        max_response_tokens: int = AIBaseCompletions.STRUCTURED_DEFAULT_MAX_RESPONSE_TOKENS,
        *,
        other_params: AICompletionsPromptParamsBase | None = None,
    ) -> AIStructuredPrompt:
        """Runs strict_schema_prompt, failing over across the chain."""
        # Normal return with the first candidate's parsed model.
        return self._run(
            "strict_schema_prompt",
            lambda client: client.strict_schema_prompt(
                prompt,
                response_model,
                max_response_tokens,
                other_params=other_params,
            ),
        )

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
        """
        Runs send_structured_output, failing over while messages are neutral.

        An engine-shaped history routes to the family that shaped it and
        may fail over within that family.
        """
        int_start, bool_allowed, dict_options, str_family = self._routing_for(
            messages, provider_options
        )
        # Normal return with the serving candidate's structured result.
        with self._purpose_scope(provider_options):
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
                tuple_capabilities=(
                    "supports_structured_output",
                    *_image_capability(messages),
                ),
                bool_allow_fallback=bool_allowed,
                int_start=int_start,
                str_family=str_family,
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
        """Async twin of send_structured_output."""
        int_start, bool_allowed, dict_options, str_family = self._routing_for(
            messages, provider_options
        )
        # Normal return with the serving candidate's structured result.
        with self._purpose_scope(provider_options):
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
                tuple_capabilities=(
                    "supports_async",
                    "supports_structured_output",
                    *_image_capability(messages),
                ),
                bool_allow_fallback=bool_allowed,
                int_start=int_start,
                str_family=str_family,
            )

    # ── Conversations ───────────────────────────────────────────────────────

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
        """
        Sends one conversation turn, failing over while the history is neutral.

        Once the history holds engine-shaped entries, the turn goes to the
        family that shaped it and may fail over within that family.
        """
        int_start, bool_allowed, dict_options, str_family = self._routing_for(
            messages, provider_options
        )
        # Normal return with the serving candidate's turn.
        with self._purpose_scope(provider_options):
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
                tuple_capabilities=(
                    "supports_tool_use",
                    *_image_capability(messages),
                    *_builtin_tool_capabilities(builtin_tools, bool(tools)),
                ),
                bool_allow_fallback=bool_allowed,
                int_start=int_start,
                str_family=str_family,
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
        """Async twin of send_conversation."""
        int_start, bool_allowed, dict_options, str_family = self._routing_for(
            messages, provider_options
        )
        # Normal return with the serving candidate's turn.
        with self._purpose_scope(provider_options):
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
                tuple_capabilities=(
                    "supports_async",
                    "supports_tool_use",
                    *_image_capability(messages),
                    *_builtin_tool_capabilities(builtin_tools, bool(tools)),
                ),
                bool_allow_fallback=bool_allowed,
                int_start=int_start,
                str_family=str_family,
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
        Streams one conversation turn, failing over only before the first
        event, with the same history rules as send_conversation.
        """
        self._refuse_stream_under_output_redaction()
        str_operation: str = self.STREAM_OPERATION_CONVERSATION
        int_start, bool_allowed, dict_options, str_family = self._routing_for(
            messages, self._stream_provider_options(provider_options)
        )

        def _open() -> Iterator[AIConversationStreamEvent]:
            # Normal return with the failover-aware stream, charged to one request.
            return self._stream_with_request_cost_scope(
                str_operation,
                lambda: self._stream_conversation_with_fallback(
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
                    int_start=int_start,
                    bool_allowed=bool_allowed,
                    str_family=str_family,
                    purpose_options=provider_options,
                ),
            )

        # Normal return with the enveloped stream, isolated from the caller's context.
        return iterate_in_copied_context(
            lambda: self._enveloped_stream(str_operation, _open)
        )

    def _stream_conversation_with_fallback(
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
        int_start: int,
        bool_allowed: bool,
        str_family: str | None,
        purpose_options: dict[str, Any] | None,
    ) -> Iterator[AIConversationStreamEvent]:
        """Generator behind send_conversation_streaming."""
        str_operation: str = self.STREAM_OPERATION_CONVERSATION
        last_error: AiProviderRequestError | None = None
        int_failed_from: int = int_start
        set_failed_accounts: set[tuple[str, str | None]] = set()
        with self._purpose_scope(purpose_options):
            # Loop over the chain until a candidate yields its first event.
            for int_index, client, bool_is_last, int_next in self._attempts(
                int_start=int_start,
                bool_allow_fallback=bool_allowed,
                tuple_capabilities=(
                    "supports_tool_use",
                    *_image_capability(messages),
                    *_builtin_tool_capabilities(builtin_tools, bool(tools)),
                ),
                set_failed_accounts=set_failed_accounts,
                str_family=str_family,
            ):
                # The candidate's index tags its calls for the stream's whole
                # life, as on blocking calls. This generator runs in its own
                # copied context (iterate_in_copied_context), so the scope
                # never shows in the caller's between events.
                with candidate_index_scope(int_index):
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
                        self._mark_served(int_index)
                        self._last_route_index = int_index
                        # Early return: the candidate served an empty stream.
                        return
                    except Exception as exception:
                        error: AiProviderRequestError | None = self._typed_error(
                            client, exception
                        )
                        if error is None:
                            raise
                        if not self._should_continue(
                            error,
                            int_index=int_index,
                            bool_is_last=bool_is_last,
                            str_operation=str_operation,
                            set_failed_accounts=set_failed_accounts,
                            int_next=int_next,
                        ):
                            # A later candidate's history rejection does not
                            # hide the failure that moved the call.
                            raised: AiProviderRequestError = self._first_failure(
                                error, last_error, int_index, str_operation, str_family
                            )
                            if raised is error and error is exception:
                                # Bare re-raise keeps the engine's own cause chain.
                                raise
                            raise raised from exception
                        if last_error is None:
                            int_failed_from = int_index
                        last_error = error
                        continue
                    if last_error is not None:
                        self._log_served_by_fallback(
                            int_index, int_failed_from, str_operation, last_error
                        )
                    self._mark_served(int_index)
                    # Loop over the serving candidate's events, stamping the turn.
                    for event in _chain_first(first, iterator):
                        if event.turn is not None:
                            event = event.model_copy(
                                update={
                                    "turn": self._stamp_route(event.turn, int_index)
                                }
                            )
                        yield event
                    # Early return: the stream completed on this candidate.
                    return
        # Normal exit: every later candidate was skipped after a failure.
        raise self._exhausted(last_error, int_start, str_operation)

    def _client_for_history(self, messages: list[dict[str, Any]]) -> AIBaseCompletions:
        """
        The engine whose shapes a history uses.

        Args:
            messages: Caller-managed message history.

        Returns:
            The candidate of the shaping family, a pinned model included;
            for neutral history, the candidate that served the most recent
            call, since that is the one whose turn the caller is about to
            append.
        """
        int_route: int | None = self._route_for_history(
            messages, bool_include_pins=True
        )
        if int_route is None:
            # Early return: the turn just served shapes what comes next.
            return self.last_route_client
        client: AIBaseCompletions | None = self._client_at(int_route)
        # Normal return with the shaping family's client.
        return client if client is not None else self.primary

    def build_tool_result_message(
        self,
        *,
        tool_call_id: str,
        result: dict[str, Any],
        is_error: bool = False,
        messages: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """
        Builds the tool-result message in the shape of the serving engine.

        Args:
            tool_call_id: Id of the tool call being answered.
            result: The tool's output.
            is_error: True when the tool failed.
            messages: The conversation's history. Pass it whenever one
                client serves several conversations; it names the engine
                whose shape the result must take. Without it, the candidate
                that served the most recent call is used.
        """
        client: AIBaseCompletions = (
            self._client_for_history(messages)
            if messages is not None
            else self.last_route_client
        )
        # Normal return with the engine-shaped tool result.
        return client.build_tool_result_message(
            tool_call_id=tool_call_id, result=result, is_error=is_error
        )

    def extend_messages_with_turn(
        self,
        messages: list[dict[str, Any]],
        turn: AITurnResult,
    ) -> list[dict[str, Any]]:
        """Appends the assistant turn in the shape of the engine that made it."""
        client: AIBaseCompletions = self._client_for_turn(turn, messages)
        # Normal return with the extended history.
        return client.extend_messages_with_turn(messages, turn)

    def _client_for_turn(
        self, turn: AITurnResult, messages: list[dict[str, Any]]
    ) -> AIBaseCompletions:
        """
        The engine that produced a turn, read from its route stamp.

        Args:
            turn: A turn this client returned.
            messages: The conversation's history, used when the turn carries
                no stamp.

        Returns:
            The candidate named by the stamp, else the history's engine.
        """
        if turn.provider_engine is not None:
            # Loop over built candidates for the one the stamp names.
            for int_index, client in self._built_clients(bool_include_pins=True):
                candidate: AIFallbackCandidate = self._candidates[int_index]
                if (
                    candidate.engine == turn.provider_engine
                    and client.model_name == turn.model_name
                ):
                    # Early return with the stamped candidate.
                    return client
        # Normal return by history shape.
        return self._client_for_history(messages)

    # ── Batches: primary only ───────────────────────────────────────────────

    def submit_batch(self, requests: list[AIBatchRequestItem]) -> AIBatchJob:
        """Submits on the primary; batch jobs are provider-specific."""
        # Normal return with the primary's job.
        return self.primary.submit_batch(requests)

    def get_batch(self, batch: str | AIBatchJob) -> AIBatchJob:
        """Polls on the primary."""
        # Normal return with the primary's job state.
        return self.primary.get_batch(batch)

    def get_batch_results(self, batch: str | AIBatchJob) -> list[AIBatchResultItem]:
        """Fetches results on the primary, and keeps the record of their cost."""
        try:
            # Normal return with the primary's results.
            return self.primary.get_batch_results(batch)
        finally:
            self._last_request_cost = self.primary.last_request_cost

    def cancel_batch(self, batch: str | AIBatchJob) -> AIBatchJob:
        """Cancels on the primary."""
        # Normal return with the primary's job state.
        return self.primary.cancel_batch(batch)

    def run_batch(
        self,
        requests: list[AIBatchRequestItem],
        *,
        timeout_seconds: float | None = None,
        poll_interval_seconds: float | None = None,
    ) -> list[AIBatchResultItem]:
        """Runs a batch end to end on the primary, and keeps its cost record."""
        try:
            # Normal return with the primary's batch results.
            return self.primary.run_batch(
                requests,
                timeout_seconds=timeout_seconds,
                poll_interval_seconds=poll_interval_seconds,
            )
        finally:
            self._last_request_cost = self.primary.last_request_cost


def _chain_first(first: Any, iterator: Iterator[Any]) -> Iterator[Any]:
    """Yields an already-taken first item, then the rest of its iterator."""
    yield first
    yield from iterator
