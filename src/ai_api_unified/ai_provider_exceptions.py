"""
Typed exceptions for optional provider dependency and runtime failures.

These exceptions centralize provider-loading failures so factories can expose
consistent, actionable errors to callers.
"""

from __future__ import annotations

from decimal import Decimal
from enum import Enum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ai_api_unified.ai_base import AITokenUsage
    from ai_api_unified.middleware.request_cost import AIRequestCostReport


class AiFallbackReason(str, Enum):
    """
    Why a failed provider request is a candidate for retry on another model.

    Set on AiProviderRequestError by each engine from the provider's own error
    codes, since an HTTP status alone does not separate a rate limit from an
    exhausted quota. Errors that a different model would not fix (validation,
    a content refusal) carry no reason. Account-level
    failures (a rejected key, a spend cap) do carry one: a candidate on
    another provider uses another account.

    Members:
        UNAVAILABLE: The provider or model cannot serve right now: 5xx,
            overloaded, model not ready, or the connection failed.
        RATE_LIMITED: A transient 429; the engine's own backoff runs first.
        QUOTA_EXHAUSTED: Billing, credit, quota, or a spend cap is used up,
            so retrying the same model is pointless.
        AUTH_REJECTED: The provider rejected the credentials or the account
            (401/403, an invalid or expired key, a disabled organization).
            Retrying the same provider is pointless; another provider's
            account can still serve.
        TIMEOUT: The caller's own deadline passed before the provider
            answered. Off by default in the fallback layer: the deadline is
            a caller setting, and failing over adds the next candidate's
            wait on top of it. A caller with a short deadline turns it on
            to treat a hung provider as an outage.
        MODEL_UNAVAILABLE: The model id is unknown, retired, or not offered
            in the configured region. Usually a configuration error, so a
            fallback layer should not act on it unless told to.
        INVALID_OUTPUT: The model answered a structured request, and was
            billed for it, but the answer is not valid JSON, not a JSON
            object, or fails the response model. Off by default: a bad
            answer then costs a second billed call on another model, which
            is a spending decision. Turn it on to let the chain try the next
            model and the router escalate on bad output; each discarded
            answer is a wasted line item on the request's cost report.
        RUN_FAILED: A harness run ended without finishing its task (an
            error, a turn or time limit). Off by default: the next candidate
            is a second paid run, which is a spending decision. Starts no
            cooldown, because one hard task says nothing about whether the
            candidate is healthy.
    """

    UNAVAILABLE = "unavailable"
    RATE_LIMITED = "rate_limited"
    QUOTA_EXHAUSTED = "quota_exhausted"
    MODEL_UNAVAILABLE = "model_unavailable"
    AUTH_REJECTED = "auth_rejected"
    TIMEOUT = "timeout"
    INVALID_OUTPUT = "invalid_output"
    RUN_FAILED = "run_failed"


class _DeriveFallbackReason:
    """Sentinel type: derive fallback_reason from status_code."""


# Sentinel for "derive fallback_reason from status_code"; distinct from None,
# which means the error is not a fallback trigger.
DERIVE_FALLBACK_REASON: _DeriveFallbackReason = _DeriveFallbackReason()

# Reasons the same model may clear on its own, so in-engine backoff applies.
FROZENSET_TRANSIENT_FALLBACK_REASONS: frozenset[AiFallbackReason] = frozenset(
    {AiFallbackReason.UNAVAILABLE, AiFallbackReason.RATE_LIMITED}
)

# Reasons that usually hold for the whole provider account, not one model, so
# a fallback layer can skip other candidates on the same account. An engine
# whose quota or access is scoped per model passes account_wide=False.
FROZENSET_ACCOUNT_FALLBACK_REASONS: frozenset[AiFallbackReason] = frozenset(
    {AiFallbackReason.QUOTA_EXHAUSTED, AiFallbackReason.AUTH_REJECTED}
)


def classify_fallback_reason_by_status(
    status_code: int | None,
) -> AiFallbackReason | None:
    """
    Maps an HTTP status to a fallback reason using only the status.

    Engines refine this with provider error codes; this is the shared
    baseline for statuses whose meaning does not vary by provider. A missing
    status is not a trigger here: it covers connection failures and
    timeouts, which are, but also missing credentials and malformed
    responses, which are not. Engines that can tell them apart pass the
    reason explicitly (see classify_transport_fallback_reason).

    Args:
        status_code: Provider HTTP status, or None when none was available.

    Returns:
        The reason, or None when the status is not a fallback trigger.
    """
    if status_code is None:
        # Early return: without a status the failure cannot be classified.
        return None
    if status_code == 429:
        # Early return for a rate limit.
        return AiFallbackReason.RATE_LIMITED
    if status_code == 404:
        # Early return for an unknown model or endpoint.
        return AiFallbackReason.MODEL_UNAVAILABLE
    if status_code in (401, 403):
        # Early return: the provider refused this account's credentials.
        return AiFallbackReason.AUTH_REJECTED
    if status_code in (500, 502, 503, 504, 529):
        # Early return for a server-side outage or overload.
        return AiFallbackReason.UNAVAILABLE
    # Normal return: other statuses are caller or request problems.
    return None


def classify_transport_fallback_reason(bool_timeout: bool) -> AiFallbackReason | None:
    """
    Classifies a failure that happened before any HTTP status arrived.

    A timeout is the caller's own deadline, reported as TIMEOUT so a caller
    that opts in can fail over; a failed connection means the host is
    unreachable.

    Args:
        bool_timeout: True when the failure was a client-side timeout.

    Returns:
        TIMEOUT for a timeout, UNAVAILABLE for a connection failure.
    """
    # Normal return with the transport classification.
    return AiFallbackReason.TIMEOUT if bool_timeout else AiFallbackReason.UNAVAILABLE


class AiProviderError(RuntimeError):
    """
    Base exception for all provider resolution and loading failures.

    Attributes:
        cost: The request's cost report when this error ended a request the
            library opened: every provider call it made, failed tries
            included, with totals. Set on any exception that leaves the
            outermost request scope; None until then.
    """

    cost: AIRequestCostReport | None = None


class AiProviderDependencyUnavailableError(AiProviderError):
    """
    Raised when a selected provider requires an optional dependency extra that
    is not installed in the current environment.
    """


class AiProviderConfigurationError(AiProviderError):
    """
    Raised when provider metadata or engine selection is invalid.
    """


class AiProviderConfigurationValueError(AiProviderConfigurationError, ValueError):
    """
    A configuration problem found while building a provider client (a
    retired model, a missing credential, an invalid base URL), raised by the
    factory with the provider's own message. Also a ValueError, the type
    the factory has always raised on this path, so existing handlers keep
    working.
    """


class AiModelRequiredError(AiProviderConfigurationError, ValueError):
    """
    No model was named for an engine that has no default model
    (azure-openai, openai-compatible), and none is configured for it. Pass
    `model_name`, or configure a model for that engine.

    Separate from AiProviderConfigurationValueError, which reports a value
    that is set and wrong, so a service can tell a request that left the
    model out from a broken deployment. Also a ValueError, the type the
    factory has always raised here, so existing handlers keep working.
    """


class AiModelUnreachableError(AiProviderConfigurationError):
    """
    The configured-model check found a model this deployment cannot call:
    no credentials, credentials the provider rejected, no base URL, or the
    engine's extra not installed. An AiProviderConfigurationError, the type
    the factory raised for it before, so existing handlers keep working;
    the type lets a caller tell a deployment that cannot reach the model
    (a server problem) from a request that named a wrong one.

    Attributes:
        engine: The engine token.
        model: The model id.
        detail: What the check found, for example "no AWS credentials".
    """

    def __init__(self, message: str, *, engine: str, model: str, detail: str) -> None:
        super().__init__(message)
        self.engine: str = engine
        self.model: str = model
        self.detail: str = detail

    def __reduce__(self) -> tuple[Any, ...]:
        # The keyword-only fields are not in args, so pickling needs its own
        # rebuild. The state keeps what was attached later, such as the
        # request's cost report.
        # Normal return with the rebuild recipe and the instance state.
        return (
            _rebuild_model_unreachable_error,
            (str(self), self.engine, self.model, self.detail),
            self.__dict__.copy(),
        )


def _rebuild_model_unreachable_error(
    message: str, engine: str, model: str, detail: str
) -> AiModelUnreachableError:
    """Unpickles an AiModelUnreachableError."""
    # Normal return with the rebuilt error.
    return AiModelUnreachableError(message, engine=engine, model=model, detail=detail)


class AiModelDeniedError(ValueError):
    """
    The models.json allow/deny policy refuses a model the call needs. A
    ValueError, the type the factory has always raised for it, so existing
    handlers keep working; the type lets a caller tell a policy refusal from
    a broken configuration.

    Attributes:
        engine: The engine token.
        model: The model id, or "" for the engine's default.
        reason: The policy's reason, for example "denied" or "not allowed".
    """

    def __init__(self, message: str, *, engine: str, model: str, reason: str) -> None:
        super().__init__(message)
        self.engine: str = engine
        self.model: str = model
        self.reason: str = reason

    def __reduce__(self) -> tuple[Any, ...]:
        # The keyword-only fields are not in args, so pickling (a process
        # pool, multiprocessing) needs its own rebuild. The state keeps what
        # was attached later, such as the request's cost report.
        # Normal return with the rebuild recipe and the instance state.
        return (
            _rebuild_model_denied_error,
            (str(self), self.engine, self.model, self.reason),
            self.__dict__.copy(),
        )


def _rebuild_model_denied_error(
    message: str, engine: str, model: str, reason: str
) -> AiModelDeniedError:
    """Unpickles an AiModelDeniedError."""
    # Normal return with the rebuilt error.
    return AiModelDeniedError(message, engine=engine, model=model, reason=reason)


class AiProviderRuntimeError(AiProviderError):
    """
    Raised when provider loading fails due to runtime issues unrelated to
    missing dependency extras.
    """


class AiProviderCapabilityUnsupportedError(AiProviderError):
    """
    Raised when a caller requests an operation or input modality that the
    configured provider model does not support, per its capabilities descriptor.
    """


class AiBuiltinToolDeniedError(AiProviderError):
    """
    The models.json built-in tool policy (`completions.builtin_tools`)
    refuses a built-in tool the call offers.

    Not an AiProviderRequestError: a denied tool is a policy decision, so a
    fallback chain or router never moves the call to another model for it.

    Attributes:
        engine: The engine token of the client that refused.
        kind: The built-in tool's kind name, for example "code_execution".
        reason: The policy's reason, naming the deny pattern or saying the
            kind is not on the allow list.
    """

    def __init__(self, message: str, *, engine: str, kind: str, reason: str) -> None:
        super().__init__(message)
        self.engine: str = engine
        self.kind: str = kind
        self.reason: str = reason

    def __reduce__(self) -> tuple[Any, ...]:
        # The keyword-only fields are not in args, so pickling needs its own
        # rebuild. The state keeps what was attached later.
        # Normal return with the rebuild recipe and the instance state.
        return (
            _rebuild_builtin_tool_denied_error,
            (str(self), self.engine, self.kind, self.reason),
            self.__dict__.copy(),
        )


def _rebuild_builtin_tool_denied_error(
    message: str, engine: str, kind: str, reason: str
) -> AiBuiltinToolDeniedError:
    """Unpickles an AiBuiltinToolDeniedError."""
    # Normal return with the rebuilt error.
    return AiBuiltinToolDeniedError(message, engine=engine, kind=kind, reason=reason)


class AiProviderRefusalError(AiProviderRuntimeError):
    """
    The provider declined the request (a safety refusal), so a call that
    returns only text has no answer to return.

    A RuntimeError, the type the engines raised for it before, so existing
    handlers keep working. Not an AiProviderRequestError: a fallback chain
    does not move a refused request to another model.

    Attributes:
        usage: The tokens the provider bills for the declined request, or None
            when it bills none or reported none.
    """

    usage: AITokenUsage | None = None


class AiProviderTurnPausedError(AiProviderRuntimeError):
    """
    A one-shot prompt that offers built-in tools was still paused by the
    provider after the library's resumes, so it has no answer yet.

    send_conversation returns such a turn with finish_reason "paused"
    instead, and the caller can send it again to continue.
    """


class AiGuardrailBlockedError(AiProviderRuntimeError):
    """
    Raised when a guardrail check blocks a request or an answer.

    Not an AiProviderRequestError: a blocked call is a policy decision, not a
    provider failure, so a fallback chain or router never moves it to
    another model. The record names the check, never the content it found.

    Attributes:
        check: The check that fired (prompt_injection, harmful_content, or a
            custom check's name).
        direction: "input" (the request) or "output" (the answer).
        backend: What made the decision (rules, classifier, openai_moderation).
        score: The backend's score or probability, when it reports one.
        categories: Category labels the backend reported, when any.
        source: "request" (the caller's own text) or "tool_result" (text a
            tool returned, sent back in a conversation).
        tool_call_ids: For a tool_result block, the ids of the tool calls
            whose results fired, so the caller can drop or redact them and
            send the turn again.
    """

    def __init__(
        self,
        message: str,
        *,
        check: str,
        direction: str,
        backend: str,
        score: float | None = None,
        categories: tuple[str, ...] = (),
        source: str = "request",
        tool_call_ids: tuple[str, ...] = (),
    ) -> None:
        super().__init__(message)
        self.check: str = check
        self.direction: str = direction
        self.backend: str = backend
        self.score: float | None = score
        self.categories: tuple[str, ...] = categories
        self.source: str = source
        self.tool_call_ids: tuple[str, ...] = tool_call_ids
        # A guardrail decision is final; nothing about it says another
        # model would answer differently.
        self.fallback_reason: AiFallbackReason | None = None


class AiProviderRequestError(AiProviderRuntimeError):
    """
    Raised when a provider API request fails with an HTTP-level error.

    Carries the provider HTTP status code so caller-owned backoff logic can
    classify 429/5xx/529 responses uniformly across engines.

    Attributes:
        status_code: HTTP status code reported by the provider, or None when
            the failure happened before a status was available (for example a
            connection error or client-side timeout).
        provider_engine: Engine selector token of the provider that failed.
        fallback_reason: Why another model might serve this request, or None
            when a different model would not help; see AiFallbackReason.
            Engines set it from provider error codes. When not supplied, it
            is derived from status_code alone; pass None explicitly to mark
            an error that must not trigger a fallback.
        account_wide: True when the failure holds for every model on the same
            provider account, so a fallback layer can skip them. When not
            supplied, it is True for the reasons in
            FROZENSET_ACCOUNT_FALLBACK_REASONS; engines whose quota or model
            access is scoped per model pass False.
        usage: Token usage the failed call was billed for, as an
            AITokenUsage, or None when nothing was billed.
        reported_usd_cost: The dollar cost a remote service reported for the
            failed call, when the engine prices nothing itself (a harness run
            reports what its model turns cost). The request's cost report
            uses it in place of registry pricing.
        reported_cost_source: Who reported `reported_usd_cost`; it becomes
            the line item's pricing_source.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        provider_engine: str | None = None,
        fallback_reason: (
            AiFallbackReason | None | _DeriveFallbackReason
        ) = DERIVE_FALLBACK_REASON,
        account_wide: bool | None = None,
        usage: Any = None,
        reported_usd_cost: Decimal | None = None,
        reported_cost_source: str | None = None,
    ) -> None:
        super().__init__(message)
        self.usage: Any = usage
        self.reported_usd_cost: Decimal | None = reported_usd_cost
        self.reported_cost_source: str | None = reported_cost_source
        self.status_code: int | None = status_code
        self.provider_engine: str | None = provider_engine
        self.fallback_reason: AiFallbackReason | None
        if isinstance(fallback_reason, _DeriveFallbackReason):
            self.fallback_reason = classify_fallback_reason_by_status(status_code)
        else:
            self.fallback_reason = fallback_reason
        self.account_wide: bool = (
            account_wide
            if account_wide is not None
            else self.fallback_reason in FROZENSET_ACCOUNT_FALLBACK_REASONS
        )

    @property
    def is_transient(self) -> bool:
        """True when the same model may recover, so backoff is worth trying."""
        # Normal return with the transient-reason membership.
        return self.fallback_reason in FROZENSET_TRANSIENT_FALLBACK_REASONS
