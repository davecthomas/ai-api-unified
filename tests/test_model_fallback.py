# ruff: noqa: E402
# test_model_fallback.py
"""
Tests for AiFallbackCompletions and the factory's fallback chain.

Most cases use a small fake engine so the chain mechanics (eligibility,
lazy construction, capability skips, conversation stickiness, streaming
cut-off, per-call opt-out) are tested without SDK doubles. One end-to-end
case runs the real claude and openai engines with mocked SDK clients, so
the error classification from the engines feeds the wrapper as in
production.
"""

import asyncio
import logging
import os
from collections.abc import Iterator
from typing import Any, Type
from unittest.mock import Mock, patch

import httpx
import pytest

from ai_api_unified import (
    DEFAULT_FALLBACK_REASONS,
    AIFactory,
    AIFallbackCandidate,
    AiFallbackCompletions,
    AiFallbackReason,
    AiProviderRequestError,
)
from ai_api_unified.ai_base import (
    AIBaseCompletions,
    AICompletionsCapabilitiesBase,
    AICompletionsPromptParamsBase,
    AIFinishReason,
    AIStructuredOutputResult,
    AIStructuredPrompt,
    AITurnResult,
)
from ai_api_unified.ai_provider_exceptions import (
    AiProviderCapabilityUnsupportedError,
    AiProviderConfigurationError,
    AiProviderDependencyUnavailableError,
)
from ai_api_unified.completions.ai_fallback_completions import (
    parse_fallback_candidates,
    parse_fallback_reasons,
)

R = AiFallbackReason


class _Answer(AIStructuredPrompt):
    answer: str

    @staticmethod
    def get_prompt() -> str:
        return "hi"


def _err(reason: AiFallbackReason | None, status: int | None = 503) -> Exception:
    return AiProviderRequestError(
        f"fail:{reason}", status_code=status, fallback_reason=reason
    )


def _caps(**overrides: Any) -> AICompletionsCapabilitiesBase:
    dict_fields: dict[str, Any] = {
        "context_window_length": 1000,
        "supports_streaming": True,
        "supports_tool_use": True,
        "supports_structured_output": True,
        "supports_async": True,
    }
    dict_fields.update(overrides)
    return AICompletionsCapabilitiesBase(**dict_fields)


class _FakeEngine(AIBaseCompletions):
    """One candidate: returns its name, or raises `fail` on every call."""

    def __init__(
        self,
        name: str,
        *,
        fail: Exception | None = None,
        capabilities: AICompletionsCapabilitiesBase | None = None,
        chunks: list[str] | None = None,
        fail_after_first_chunk: bool = False,
        family: str = "anthropic",
    ) -> None:
        super().__init__(model=name)
        self.fail = fail
        self._caps = capabilities or _caps()
        self.chunks = chunks if chunks is not None else [f"{name}-1", f"{name}-2"]
        self.fail_after_first_chunk = fail_after_first_chunk
        # Read by engine_family_of, so fakes can stand in for engine families.
        self.FALLBACK_ENGINE_FAMILY = family
        self.calls: list[str] = []
        self.last_kwargs: dict[str, Any] = {}

    def _maybe_fail(self, op: str, **kwargs: Any) -> None:
        self.calls.append(op)
        self.last_kwargs = kwargs
        if op.startswith("a") and not self._caps.supports_async:
            raise AiProviderCapabilityUnsupportedError(f"{self.model}: no async")
        if self.fail is not None:
            raise self.fail

    @property
    def capabilities(self) -> AICompletionsCapabilitiesBase:
        return self._caps

    @property
    def list_model_names(self) -> list[str]:
        return [str(self.model)]

    @property
    def max_context_tokens(self) -> int:
        return 1000

    def send_prompt(self, prompt: str, **kwargs: Any) -> str:
        self._maybe_fail("send_prompt")
        return f"{self.model}:ok"

    async def asend_prompt(self, prompt: str, **kwargs: Any) -> str:
        self._maybe_fail("asend_prompt")
        return f"{self.model}:ok"

    def send_prompt_streaming(
        self, prompt: str, *, other_params: Any = None
    ) -> Iterator[str]:
        def _gen() -> Iterator[str]:
            self.calls.append("send_prompt_streaming")
            if self.fail is not None and not self.fail_after_first_chunk:
                raise self.fail
            yield self.chunks[0]
            if self.fail is not None:
                raise self.fail
            yield from self.chunks[1:]

        return _gen()

    def count_tokens(self, prompt: str, *, other_params: Any = None) -> int:
        self.calls.append("count_tokens")
        return 42

    def strict_schema_prompt(
        self,
        prompt: str,
        response_model: Type[AIStructuredPrompt],
        max_response_tokens: int = 2048,
        *,
        other_params: AICompletionsPromptParamsBase | None = None,
    ) -> AIStructuredPrompt:
        self._maybe_fail("strict_schema_prompt")
        return response_model(answer=str(self.model))

    def send_structured_output(self, prompt: Any = None, **kwargs: Any) -> Any:
        self._maybe_fail("send_structured_output", **kwargs)
        return AIStructuredOutputResult(
            data={"answer": str(self.model)}, finish_reason=AIFinishReason.COMPLETE
        )

    async def asend_structured_output(self, prompt: Any = None, **kwargs: Any) -> Any:
        self._maybe_fail("asend_structured_output", **kwargs)
        return AIStructuredOutputResult(
            data={"answer": str(self.model)}, finish_reason=AIFinishReason.COMPLETE
        )

    def send_conversation(
        self, system_prompt: str, messages: list[dict[str, Any]], **kwargs: Any
    ) -> AITurnResult:
        self._maybe_fail("send_conversation", **kwargs)
        return AITurnResult(
            text=f"{self.model}:turn",
            finish_reason=AIFinishReason.COMPLETE,
            raw_content=[{"type": "text", "text": "x"}],
        )

    async def asend_conversation(
        self, system_prompt: str, messages: list[dict[str, Any]], **kwargs: Any
    ) -> AITurnResult:
        self._maybe_fail("asend_conversation", **kwargs)
        return AITurnResult(
            text=f"{self.model}:turn",
            finish_reason=AIFinishReason.COMPLETE,
            raw_content=[{"type": "text", "text": "x"}],
        )

    def build_tool_result_message(self, **kwargs: Any) -> dict[str, Any]:
        if self.FALLBACK_ENGINE_FAMILY == "openai":
            return {"role": "tool", "tool_call_id": "t", "engine": str(self.model)}
        return {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t"}],
            "engine": str(self.model),
        }

    def extend_messages_with_turn(
        self, messages: list[dict[str, Any]], turn: AITurnResult
    ) -> list[dict[str, Any]]:
        # Append in this family's shape so routing can read it back.
        if self.FALLBACK_ENGINE_FAMILY == "openai":
            messages.append({"role": "assistant", "tool_calls": [{"id": "t"}]})
        else:
            messages.append({"role": "assistant", "content": turn.raw_content})
        return messages


LOGGER_NAME: str = "ai_api_unified.completions.ai_fallback_completions"


def _anthropic_history() -> list[dict[str, Any]]:
    """A history shaped by the Messages API, so it is pinned to that family."""
    return [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": [{"type": "text", "text": "x"}]},
        {"role": "user", "content": "more"},
    ]


def _chain_primary_503() -> _FakeEngine:
    return _FakeEngine("p", fail=_err(R.UNAVAILABLE, 503))


def _chain(
    *engines: _FakeEngine,
    shared_account: bool = False,
    tokens: tuple[str, ...] | None = None,
    **kwargs: Any,
) -> AiFallbackCompletions:
    """
    Builds a wrapper whose builder hands out the given engines in order.

    Each candidate gets its own base_url, so they count as separate provider
    accounts, unless shared_account puts them all on one. Candidates use
    the engine token "fake" unless tokens names one per engine, which lets a
    test exercise the static token-to-family map.
    """

    def _base_url(engine: _FakeEngine) -> str | None:
        return None if shared_account else f"https://{engine.model}.test"

    def _token(int_index: int) -> str:
        return tokens[int_index] if tokens is not None else "fake"

    list_rest: list[_FakeEngine] = list(engines[1:])
    dict_by_label: dict[str, _FakeEngine] = {
        f"{_token(int_index + 1)}:{engine.model}": engine
        for int_index, engine in enumerate(list_rest)
    }
    builder: Mock = Mock(side_effect=lambda c: dict_by_label[c.label])
    wrapper = AiFallbackCompletions(
        primary=engines[0],
        primary_candidate=AIFallbackCandidate(
            engine=_token(0),
            model=str(engines[0].model),
            base_url=_base_url(engines[0]),
        ),
        fallback_candidates=[
            AIFallbackCandidate(
                engine=_token(int_index + 1),
                model=str(engine.model),
                base_url=_base_url(engine),
            )
            for int_index, engine in enumerate(list_rest)
        ],
        client_builder=builder,
        **kwargs,
    )
    wrapper.builder = builder  # type: ignore[attr-defined]
    return wrapper


# ── Parsing and defaults ────────────────────────────────────────────────────


class TestParsing:
    def test_candidates_split_on_first_colon_only(self) -> None:
        list_candidates = parse_fallback_candidates(
            "openai:gpt-5.6-luna, bedrock:amazon.nova-lite-v1:0 ,google-gemini"
        )
        assert [c.engine for c in list_candidates] == [
            "openai",
            "bedrock",
            "google-gemini",
        ]
        assert list_candidates[1].model == "amazon.nova-lite-v1:0"
        assert list_candidates[2].model == ""

    def test_blank_setting_means_no_chain(self) -> None:
        assert parse_fallback_candidates("  ") == []

    def test_reasons_parse_values_and_members(self) -> None:
        assert parse_fallback_reasons("unavailable, QUOTA_EXHAUSTED") == {
            R.UNAVAILABLE,
            R.QUOTA_EXHAUSTED,
        }
        assert parse_fallback_reasons([R.RATE_LIMITED, "unavailable"]) == {
            R.RATE_LIMITED,
            R.UNAVAILABLE,
        }

    def test_unknown_reason_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="bogus"):
            parse_fallback_reasons("bogus")

    def test_timeout_parses(self) -> None:
        assert parse_fallback_reasons("timeout") == {R.TIMEOUT}

    def test_default_reasons_exclude_model_unavailable_and_timeout(self) -> None:
        assert DEFAULT_FALLBACK_REASONS == {
            R.UNAVAILABLE,
            R.RATE_LIMITED,
            R.QUOTA_EXHAUSTED,
            R.AUTH_REJECTED,
        }


# ── Chain mechanics ─────────────────────────────────────────────────────────


class TestFailover:
    def test_primary_success_never_builds_a_fallback(self) -> None:
        wrapper = _chain(_FakeEngine("p"), _FakeEngine("f"))
        assert wrapper.send_prompt("hi") == "p:ok"
        wrapper.builder.assert_not_called()
        assert wrapper.last_route.model == "p"

    @pytest.mark.parametrize("reason", sorted(DEFAULT_FALLBACK_REASONS))
    def test_default_reasons_fail_over(self, reason: AiFallbackReason) -> None:
        fallback = _FakeEngine("f")
        wrapper = _chain(_FakeEngine("p", fail=_err(reason)), fallback)
        assert wrapper.send_prompt("hi") == "f:ok"
        assert wrapper.last_route.model == "f"

    def test_fallback_is_built_once(self) -> None:
        wrapper = _chain(_FakeEngine("p", fail=_err(R.UNAVAILABLE)), _FakeEngine("f"))
        wrapper.send_prompt("hi")
        wrapper.send_prompt("hi")
        assert wrapper.builder.call_count == 1

    def test_model_unavailable_does_not_fail_over_by_default(self) -> None:
        wrapper = _chain(
            _FakeEngine("p", fail=_err(R.MODEL_UNAVAILABLE, 404)), _FakeEngine("f")
        )
        with pytest.raises(AiProviderRequestError):
            wrapper.send_prompt("hi")
        wrapper.builder.assert_not_called()

    def test_model_unavailable_fails_over_when_configured(self) -> None:
        wrapper = _chain(
            _FakeEngine("p", fail=_err(R.MODEL_UNAVAILABLE, 404)),
            _FakeEngine("f"),
            fallback_on={R.MODEL_UNAVAILABLE},
        )
        assert wrapper.send_prompt("hi") == "f:ok"

    @pytest.mark.parametrize("reason", [R.QUOTA_EXHAUSTED, R.AUTH_REJECTED])
    def test_account_failure_skips_same_account_candidates(
        self, reason: AiFallbackReason, caplog: pytest.LogCaptureFixture
    ) -> None:
        sibling = _FakeEngine("sibling")
        other = _FakeEngine("other")
        wrapper = _chain(_FakeEngine("p", fail=_err(reason, 400)), sibling, other)
        # p and sibling share an account; other is a different provider.
        wrapper._candidates[1] = wrapper._candidates[1].model_copy(
            update={"base_url": wrapper._candidates[0].base_url}
        )
        with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
            assert wrapper.send_prompt("hi") == "other:ok"
        assert sibling.calls == []
        assert [c.args[0].model for c in wrapper.builder.call_args_list] == ["other"]
        assert "candidate_skipped" in [r.ai_fallback_event for r in caplog.records]

    def test_per_model_quota_still_tries_same_account(self) -> None:
        sibling = _FakeEngine("sibling")
        error = AiProviderRequestError(
            "per-model quota",
            status_code=429,
            fallback_reason=R.QUOTA_EXHAUSTED,
            account_wide=False,
        )
        wrapper = _chain(_FakeEngine("p", fail=error), sibling, shared_account=True)
        assert wrapper.send_prompt("hi") == "sibling:ok"

    def test_transient_failure_still_tries_same_account(self) -> None:
        sibling = _FakeEngine("sibling")
        wrapper = _chain(
            _FakeEngine("p", fail=_err(R.UNAVAILABLE)), sibling, shared_account=True
        )
        assert wrapper.send_prompt("hi") == "sibling:ok"

    def test_account_failure_exhausts_when_only_same_account_remains(self) -> None:
        sibling = _FakeEngine("sibling")
        wrapper = _chain(
            _FakeEngine("p", fail=_err(R.AUTH_REJECTED, 401)),
            sibling,
            shared_account=True,
        )
        with pytest.raises(AiProviderRequestError) as exc_info:
            wrapper.send_prompt("hi")
        assert exc_info.value.fallback_reason is R.AUTH_REJECTED
        assert sibling.calls == []

    def test_async_account_failure_skips_same_account(self) -> None:
        sibling = _FakeEngine("sibling")
        other = _FakeEngine("other")
        wrapper = _chain(
            _FakeEngine("p", fail=_err(R.QUOTA_EXHAUSTED, 429)), sibling, other
        )
        wrapper._candidates[1] = wrapper._candidates[1].model_copy(
            update={"base_url": wrapper._candidates[0].base_url}
        )
        assert asyncio.run(wrapper.asend_prompt("hi")) == "other:ok"
        assert sibling.calls == []

    def test_streaming_account_failure_skips_same_account(self) -> None:
        sibling = _FakeEngine("sibling")
        other = _FakeEngine("other")
        wrapper = _chain(
            _FakeEngine("p", fail=_err(R.AUTH_REJECTED, 403)), sibling, other
        )
        wrapper._candidates[1] = wrapper._candidates[1].model_copy(
            update={"base_url": wrapper._candidates[0].base_url}
        )
        assert list(wrapper.send_prompt_streaming("hi")) == ["other-1", "other-2"]
        assert sibling.calls == []

    def test_timeout_does_not_fail_over_by_default(self) -> None:
        wrapper = _chain(_FakeEngine("p", fail=_err(R.TIMEOUT, None)), _FakeEngine("f"))
        with pytest.raises(AiProviderRequestError) as exc_info:
            wrapper.send_prompt("hi")
        assert exc_info.value.fallback_reason is R.TIMEOUT
        wrapper.builder.assert_not_called()

    def test_timeout_fails_over_when_configured(self) -> None:
        sibling = _FakeEngine("sibling")
        wrapper = _chain(
            _FakeEngine("p", fail=_err(R.TIMEOUT, None)),
            sibling,
            shared_account=True,
            fallback_on={*DEFAULT_FALLBACK_REASONS, R.TIMEOUT},
        )
        # A hung model says nothing about its account, so the sibling runs.
        assert wrapper.send_prompt("hi") == "sibling:ok"

    def test_timeout_fails_over_before_first_chunk_when_configured(self) -> None:
        wrapper = _chain(
            _FakeEngine("p", fail=_err(R.TIMEOUT, None)),
            _FakeEngine("f"),
            fallback_on={R.TIMEOUT},
        )
        assert list(wrapper.send_prompt_streaming("hi")) == ["f-1", "f-2"]

    def test_error_without_reason_propagates(self) -> None:
        wrapper = _chain(_FakeEngine("p", fail=_err(None, 400)), _FakeEngine("f"))
        with pytest.raises(AiProviderRequestError):
            wrapper.send_prompt("hi")
        wrapper.builder.assert_not_called()

    def test_non_request_errors_propagate(self) -> None:
        wrapper = _chain(
            _FakeEngine("p", fail=ValueError("bad prompt")), _FakeEngine("f")
        )
        with pytest.raises(ValueError):
            wrapper.send_prompt("hi")
        wrapper.builder.assert_not_called()

    def test_all_candidates_failing_raises_the_last_error(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        wrapper = _chain(
            _FakeEngine("p", fail=_err(R.UNAVAILABLE)),
            _FakeEngine("f", fail=_err(R.QUOTA_EXHAUSTED, 429)),
        )
        with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
            with pytest.raises(AiProviderRequestError) as exc_info:
                wrapper.send_prompt("hi")
        assert exc_info.value.fallback_reason is R.QUOTA_EXHAUSTED
        list_events = [r.ai_fallback_event for r in caplog.records]
        assert list_events == [
            "candidate_cooldown",
            "failover",
            "candidate_cooldown",
            "chain_exhausted",
        ]
        assert caplog.records[-1].levelno == logging.ERROR

    def test_failover_and_served_events_are_logged(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        wrapper = _chain(_chain_primary_503(), _FakeEngine("f"))
        with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
            wrapper.send_prompt("hi")
        dict_by_event = {r.ai_fallback_event: r for r in caplog.records}
        failover = dict_by_event["failover"]
        assert failover.levelno == logging.ERROR
        assert failover.fallback_from == "fake:p"
        assert failover.fallback_to == "fake:f"
        assert failover.fallback_reason == "unavailable"
        assert failover.status_code == 503
        served = dict_by_event["served_by_fallback"]
        assert served.levelno == logging.WARNING
        assert served.fallback_to == "fake:f"
        assert "FALLBACK SERVED" in served.getMessage()

    def test_primary_success_logs_nothing(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        wrapper = _chain(_FakeEngine("p"), _FakeEngine("f"))
        with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
            wrapper.send_prompt("hi")
        assert caplog.records == []

    def test_unbuildable_candidate_is_skipped_and_not_rebuilt(self) -> None:
        third = _FakeEngine("t")
        wrapper = _chain(
            _FakeEngine("p", fail=_err(R.UNAVAILABLE)), _FakeEngine("f"), third
        )
        dict_map = {"fake:t": third}
        wrapper.builder.side_effect = lambda c: dict_map.get(c.label) or (
            _ for _ in ()
        ).throw(AiProviderDependencyUnavailableError("no extra"))
        assert wrapper.send_prompt("hi") == "t:ok"
        wrapper.send_prompt("hi")
        # Built "f" once (failed) and "t" once.
        assert wrapper.builder.call_count == 2

    def test_candidate_missing_the_capability_is_skipped(self) -> None:
        wrapper = _chain(
            _FakeEngine("p", fail=_err(R.UNAVAILABLE)),
            _FakeEngine("f", capabilities=_caps(supports_structured_output=False)),
            _FakeEngine("t"),
        )
        result = wrapper.send_structured_output(
            "hi", response_schema={"type": "object"}
        )
        assert result.data == {"answer": "t"}
        assert result.provider_engine == "fake"
        assert result.model_name == "t"

    def test_strict_schema_prompt_fails_over(self) -> None:
        wrapper = _chain(
            _FakeEngine("p", fail=_err(R.RATE_LIMITED, 429)), _FakeEngine("f")
        )
        assert wrapper.strict_schema_prompt("hi", _Answer).answer == "f"

    def test_async_prompt_fails_over(self) -> None:
        wrapper = _chain(_FakeEngine("p", fail=_err(R.UNAVAILABLE)), _FakeEngine("f"))
        assert asyncio.run(wrapper.asend_prompt("hi")) == "f:ok"

    def test_async_structured_output_skips_a_candidate_without_it(self) -> None:
        wrapper = _chain(
            _FakeEngine("p", fail=_err(R.UNAVAILABLE)),
            _FakeEngine("f", capabilities=_caps(supports_structured_output=False)),
            _FakeEngine("t"),
        )
        result = asyncio.run(
            wrapper.asend_structured_output("hi", response_schema={"type": "object"})
        )
        assert result.data == {"answer": "t"}

    def test_any_build_error_skips_the_candidate_once(self) -> None:
        third = _FakeEngine("t")
        wrapper = _chain(
            _FakeEngine("p", fail=_err(R.UNAVAILABLE)), _FakeEngine("f"), third
        )
        dict_map = {"fake:t": third}

        def _build(candidate: AIFallbackCandidate) -> _FakeEngine:
            if candidate.label in dict_map:
                return dict_map[candidate.label]
            raise RuntimeError("constructor exploded")

        wrapper.builder.side_effect = _build
        assert wrapper.send_prompt("hi") == "t:ok"
        wrapper.send_prompt("hi")
        assert wrapper.builder.call_count == 2

    def test_price_per_1k_tokens_is_a_property_of_the_serving_candidate(
        self,
    ) -> None:
        class _PricedFake(_FakeEngine):
            @property
            def price_per_1k_tokens(self) -> float:
                return 0.25

        # Only the fallback is priced, so the assertion also proves the
        # wrapper reads the serving candidate rather than the primary (whose
        # base property yields 0.0 with no pricing).
        wrapper = _chain(_FakeEngine("p", fail=_err(R.UNAVAILABLE)), _PricedFake("f"))
        wrapper.send_prompt("hi")
        # The base declares a property; the wrapper used to expose a method
        # that called the property as a function and raised TypeError.
        assert wrapper.price_per_1k_tokens == 0.25

    def test_cost_helpers_price_at_the_serving_candidate(self) -> None:
        fallback = _FakeEngine("f")
        fallback.compute_completion_cost = Mock(return_value=1.5)  # type: ignore[method-assign]
        wrapper = _chain(_FakeEngine("p", fail=_err(R.UNAVAILABLE)), fallback)
        wrapper.send_prompt("hi")
        assert wrapper.compute_completion_cost(input_tokens=10, output_tokens=5) == 1.5
        fallback.compute_completion_cost.assert_called_once_with(
            input_tokens=10,
            output_tokens=5,
            cached_input_tokens=0,
            cache_write_5m_tokens=0,
            cache_write_1h_tokens=0,
            cache_write_30m_tokens=0,
            cache_write_12h_tokens=0,
        )

    def test_org_info_is_delegated_to_the_primary(self) -> None:
        primary = _FakeEngine("p")
        primary.get_org_info = Mock(return_value="org")  # type: ignore[method-assign]
        wrapper = _chain(primary, _FakeEngine("f"))
        assert wrapper.get_org_info() == "org"

    def test_count_tokens_and_batches_stay_on_the_primary(self) -> None:
        primary = _FakeEngine("p", fail=_err(R.UNAVAILABLE))
        primary.submit_batch = Mock(return_value="job")  # type: ignore[method-assign]
        wrapper = _chain(primary, _FakeEngine("f"))
        assert wrapper.count_tokens("hi") == 42
        assert wrapper.submit_batch([]) == "job"
        wrapper.builder.assert_not_called()


# ── Per-call opt-out ────────────────────────────────────────────────────────


class TestPerCallOptOut:
    def test_provider_options_fallback_none_keeps_the_primary(self) -> None:
        wrapper = _chain(_FakeEngine("p", fail=_err(R.UNAVAILABLE)), _FakeEngine("f"))
        with pytest.raises(AiProviderRequestError):
            wrapper.send_conversation(
                "sys",
                [{"role": "user", "content": "hi"}],
                provider_options={"fallback": "none"},
            )
        wrapper.builder.assert_not_called()

    def test_reserved_key_never_reaches_the_engine(self) -> None:
        primary = _FakeEngine("p")
        wrapper = _chain(primary, _FakeEngine("f"))
        wrapper.send_conversation(
            "sys",
            [{"role": "user", "content": "hi"}],
            provider_options={"fallback": "none", "temperature": 0.1},
        )
        assert primary.last_kwargs["provider_options"] == {"temperature": 0.1}
        wrapper.send_conversation(
            "sys",
            [{"role": "user", "content": "hi"}],
            provider_options={"fallback": "none"},
        )
        assert primary.last_kwargs["provider_options"] is None


# ── Conversations ───────────────────────────────────────────────────────────


class TestConversations:
    def test_neutral_history_fails_over_and_stamps_the_route(self) -> None:
        wrapper = _chain(_FakeEngine("p", fail=_err(R.UNAVAILABLE)), _FakeEngine("f"))
        turn = wrapper.send_conversation("sys", [{"role": "user", "content": "hi"}])
        assert turn.text == "f:turn"
        assert turn.provider_engine == "fake"
        assert turn.model_name == "f"

    def test_engine_shaped_history_routes_to_its_family(self) -> None:
        primary = _FakeEngine("p", fail=_err(R.UNAVAILABLE), family="anthropic")
        fallback = _FakeEngine("f", family="openai")
        wrapper = _chain(primary, fallback)
        list_messages: list[dict[str, Any]] = [{"role": "user", "content": "hi"}]
        turn = wrapper.send_conversation("sys", list_messages)
        wrapper.extend_messages_with_turn(list_messages, turn)
        list_messages.append(
            wrapper.build_tool_result_message(
                tool_call_id="t", result={}, messages=list_messages
            )
        )
        assert list_messages[-1]["engine"] == "f"
        # The primary recovers, but the history is OpenAI-shaped, so it
        # stays on "f" with fallback off.
        primary.fail = None
        turn2 = wrapper.send_conversation("sys", list_messages)
        assert turn2.text == "f:turn"
        assert primary.calls.count("send_conversation") == 1

    def test_tool_result_takes_a_built_pins_shape(self) -> None:
        """A pin outside the chain shapes the tool results for its history."""
        pinned = _FakeEngine("x", family="openai")
        wrapper = _chain(_FakeEngine("p", family="anthropic"))
        wrapper._client_builder = lambda candidate: pinned
        wrapper._pin_index(AIFallbackCandidate(engine="openai", model="x"))
        list_messages: list[dict[str, Any]] = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "tool_calls": [{"id": "t"}]},
        ]
        assert (
            wrapper.build_tool_result_message(
                tool_call_id="t", result={}, messages=list_messages
            )["engine"]
            == "x"
        )

    @pytest.mark.parametrize("tokens", [None, ("claude", "openai")])
    def test_fresh_client_routes_history_to_an_unbuilt_candidate(
        self, tokens: tuple[str, ...] | None
    ) -> None:
        """History an earlier client's fallback wrote, read on a new server."""
        primary = _FakeEngine("p", family="anthropic")
        fallback = _FakeEngine("f", family="openai")
        wrapper = _chain(primary, fallback, tokens=tokens)
        list_messages: list[dict[str, Any]] = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "tool_calls": [{"id": "t"}]},
        ]
        assert (
            wrapper.build_tool_result_message(
                tool_call_id="t", result={}, messages=list_messages
            )["engine"]
            == "f"
        )
        assert wrapper.send_conversation("sys", list_messages).text == "f:turn"
        assert "send_conversation" not in primary.calls

    def test_one_client_serves_conversations_on_different_engines(self) -> None:
        primary = _FakeEngine("p", family="anthropic")
        fallback = _FakeEngine("f", family="openai")
        # Recovery on the very next call is the point here, so no rest.
        wrapper = _chain(primary, fallback, cooldown=False)
        # Conversation A fails over to "f" on its first turn.
        primary.fail = _err(R.UNAVAILABLE)
        list_a: list[dict[str, Any]] = [{"role": "user", "content": "a"}]
        wrapper.extend_messages_with_turn(
            list_a, wrapper.send_conversation("sys", list_a)
        )
        # Conversation B starts on a recovered "p".
        primary.fail = None
        list_b: list[dict[str, Any]] = [{"role": "user", "content": "b"}]
        wrapper.extend_messages_with_turn(
            list_b, wrapper.send_conversation("sys", list_b)
        )
        # Interleaved second turns each go to the engine that shaped them.
        assert wrapper.send_conversation("sys", list_a).text == "f:turn"
        assert wrapper.send_conversation("sys", list_b).text == "p:turn"
        assert (
            wrapper.build_tool_result_message(
                tool_call_id="t", result={}, messages=list_a
            )["engine"]
            == "f"
        )
        assert (
            wrapper.build_tool_result_message(
                tool_call_id="t", result={}, messages=list_b
            )["engine"]
            == "p"
        )

    def test_structured_output_routes_by_history_shape(self) -> None:
        primary = _FakeEngine("p", family="anthropic")
        fallback = _FakeEngine("f", family="openai")
        wrapper = _chain(primary, fallback)
        primary.fail = _err(R.UNAVAILABLE)
        list_messages: list[dict[str, Any]] = [{"role": "user", "content": "hi"}]
        wrapper.extend_messages_with_turn(
            list_messages, wrapper.send_conversation("sys", list_messages)
        )
        primary.fail = None
        result = wrapper.send_structured_output(
            "summarize", response_schema={"type": "object"}, messages=list_messages
        )
        assert result.data == {"answer": "f"}
        assert "send_structured_output" not in primary.calls

    def test_pinned_candidate_without_async_raises_its_own_capability_error(
        self,
    ) -> None:
        primary = _FakeEngine("p", fail=_err(R.UNAVAILABLE), family="anthropic")
        fallback = _FakeEngine(
            "f", family="openai", capabilities=_caps(supports_async=False)
        )
        wrapper = _chain(primary, fallback)
        list_messages: list[dict[str, Any]] = [{"role": "user", "content": "hi"}]
        wrapper.extend_messages_with_turn(
            list_messages, wrapper.send_conversation("sys", list_messages)
        )
        with pytest.raises(AiProviderCapabilityUnsupportedError):
            asyncio.run(wrapper.asend_conversation("sys", list_messages))

    def test_engine_shaped_history_fails_over_within_its_family(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        # Both fakes are in the "anthropic" family, like opus then sonnet.
        wrapper = _chain(_FakeEngine("p", fail=_err(R.UNAVAILABLE)), _FakeEngine("f"))
        with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
            turn = wrapper.send_conversation("sys", _anthropic_history())
        assert turn.text == "f:turn"
        served = [
            r for r in caplog.records if r.ai_fallback_event == "served_by_fallback"
        ]
        assert served[0].fallback_from == "fake:p"

    def test_cross_family_candidate_is_left_out_without_being_built(self) -> None:
        gemini = _FakeEngine("g", family="gemini")
        sibling = _FakeEngine("s")
        wrapper = _chain(
            _FakeEngine("p", fail=_err(R.UNAVAILABLE)),
            gemini,
            sibling,
            tokens=("claude", "google-gemini", "claude"),
        )
        assert wrapper.send_conversation("sys", _anthropic_history()).text == "s:turn"
        # The token names Gemini's family, so it is never built for this turn.
        assert [c.args[0].model for c in wrapper.builder.call_args_list] == ["s"]
        assert gemini.calls == []

    def test_unknown_token_candidate_is_built_then_filtered(self) -> None:
        other = _FakeEngine("o", family="openai")
        sibling = _FakeEngine("s")
        wrapper = _chain(_FakeEngine("p", fail=_err(R.UNAVAILABLE)), other, sibling)
        assert wrapper.send_conversation("sys", _anthropic_history()).text == "s:turn"
        # "fake" is not in the token map, so "o" is built to read its family,
        # then left out.
        assert other.calls == []
        assert wrapper.builder.call_count == 2

    def test_pinned_turn_honors_the_same_account_skip(self) -> None:
        sibling = _FakeEngine("s")
        wrapper = _chain(
            _FakeEngine("p", fail=_err(R.AUTH_REJECTED, 401)),
            sibling,
            shared_account=True,
        )
        with pytest.raises(AiProviderRequestError) as exc_info:
            wrapper.send_conversation("sys", _anthropic_history())
        assert exc_info.value.fallback_reason is R.AUTH_REJECTED
        assert sibling.calls == []

    def test_sibling_rejecting_the_history_raises_the_first_failure(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        first = _err(R.UNAVAILABLE, 529)
        rejection = _err(None, 400)
        wrapper = _chain(_FakeEngine("p", fail=first), _FakeEngine("s", fail=rejection))
        with caplog.at_level(logging.ERROR, logger=LOGGER_NAME):
            with pytest.raises(AiProviderRequestError) as exc_info:
                wrapper.send_conversation("sys", _anthropic_history())
        assert exc_info.value is first
        assert exc_info.value.__cause__ is rejection
        assert "candidate_rejected_history" in [
            r.ai_fallback_event for r in caplog.records
        ]

    def test_neutral_call_sibling_rejection_is_its_own_error(self) -> None:
        rejection = _err(None, 400)
        sdk_error = RuntimeError("sdk")
        rejection.__cause__ = sdk_error
        wrapper = _chain(
            _FakeEngine("p", fail=_err(R.UNAVAILABLE)), _FakeEngine("s", fail=rejection)
        )
        with pytest.raises(AiProviderRequestError) as exc_info:
            wrapper.send_conversation("sys", [{"role": "user", "content": "hi"}])
        assert exc_info.value is rejection
        # The engine's own cause survives; the error is not chained to itself.
        assert exc_info.value.__cause__ is sdk_error

    def test_anthropic_token_is_the_bedrock_family(self) -> None:
        # "anthropic" builds AiBedrockCompletions (Converse shapes), so it is
        # a sibling of "nova", not of "claude".
        sibling = _FakeEngine("s", family="bedrock")
        wrapper = _chain(
            _FakeEngine("p", fail=_err(R.UNAVAILABLE), family="bedrock"),
            sibling,
            tokens=("nova", "anthropic"),
        )
        list_messages: list[dict[str, Any]] = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [{"text": "x"}]},
            {"role": "user", "content": "more"},
        ]
        assert wrapper.send_conversation("sys", list_messages).text == "s:turn"

    def test_next_turn_routes_back_to_the_first_family_candidate(self) -> None:
        primary = _FakeEngine("p", fail=_err(R.UNAVAILABLE))
        sibling = _FakeEngine("s")
        # Recovery on the very next call is the point here, so no rest.
        wrapper = _chain(primary, sibling, cooldown=False)
        list_messages = _anthropic_history()
        wrapper.extend_messages_with_turn(
            list_messages, wrapper.send_conversation("sys", list_messages)
        )
        primary.fail = None
        assert wrapper.send_conversation("sys", list_messages).text == "p:turn"

    def test_pinned_turn_reason_set_still_applies(self) -> None:
        wrapper = _chain(
            _FakeEngine("p", fail=_err(R.MODEL_UNAVAILABLE, 404)), _FakeEngine("s")
        )
        with pytest.raises(AiProviderRequestError):
            wrapper.send_conversation("sys", _anthropic_history())
        wrapper.builder.assert_not_called()

    def test_unrecognized_shape_stays_pinned(self) -> None:
        wrapper = _chain(_FakeEngine("p", fail=_err(R.UNAVAILABLE)), _FakeEngine("s"))
        list_messages: list[dict[str, Any]] = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "x", "vendor_field": 1},
            {"role": "user", "content": "more"},
        ]
        with pytest.raises(AiProviderRequestError):
            wrapper.send_conversation("sys", list_messages)
        wrapper.builder.assert_not_called()

    def test_async_pinned_turn_fails_over_within_its_family(self) -> None:
        wrapper = _chain(_FakeEngine("p", fail=_err(R.UNAVAILABLE)), _FakeEngine("s"))
        turn = asyncio.run(wrapper.asend_conversation("sys", _anthropic_history()))
        assert turn.text == "s:turn"

    def test_async_conversation_fails_over(self) -> None:
        wrapper = _chain(_FakeEngine("p", fail=_err(R.UNAVAILABLE)), _FakeEngine("f"))
        turn = asyncio.run(
            wrapper.asend_conversation("sys", [{"role": "user", "content": "hi"}])
        )
        assert turn.text == "f:turn"


# ── Streaming ───────────────────────────────────────────────────────────────


class TestStreaming:
    def test_conversation_stream_refused_under_output_redaction(self) -> None:
        """The wrapper refuses before routing, as every engine would."""
        wrapper = _chain(_FakeEngine("p"), _FakeEngine("f"))
        wrapper.pii_middleware = Mock(bool_enabled=True, str_direction="input_output")
        with pytest.raises(AiProviderConfigurationError, match="input_only"):
            wrapper.send_conversation_streaming(
                "sys", [{"role": "user", "content": "hi"}]
            )
        wrapper.builder.assert_not_called()

    def test_failure_before_first_chunk_fails_over(self) -> None:
        wrapper = _chain(_FakeEngine("p", fail=_err(R.UNAVAILABLE)), _FakeEngine("f"))
        assert list(wrapper.send_prompt_streaming("hi")) == ["f-1", "f-2"]
        assert wrapper.last_route.model == "f"

    def test_failure_after_first_chunk_propagates(self) -> None:
        wrapper = _chain(
            _FakeEngine("p", fail=_err(R.UNAVAILABLE), fail_after_first_chunk=True),
            _FakeEngine("f"),
        )
        iterator = wrapper.send_prompt_streaming("hi")
        assert next(iterator) == "p-1"
        with pytest.raises(AiProviderRequestError):
            next(iterator)
        wrapper.builder.assert_not_called()

    def test_real_openai_stream_error_fails_over(self) -> None:
        openai = pytest.importorskip("openai")
        from ai_api_unified.completions.ai_openai_completions import (
            AiOpenAICompletions,
        )

        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            primary = AiOpenAICompletions(model="gpt-5.1")
        primary.client = Mock()
        request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
        primary.client.chat.completions.create.side_effect = openai.APIStatusError(
            "overloaded",
            response=httpx.Response(503, request=request),
            body={"error": {"code": None, "message": "overloaded"}},
        )
        fallback = _FakeEngine("f")
        wrapper = AiFallbackCompletions(
            primary=primary,
            primary_candidate=AIFallbackCandidate(engine="openai", model="gpt-5.1"),
            fallback_candidates=[AIFallbackCandidate(engine="fake", model="f")],
            client_builder=lambda candidate: fallback,
        )
        assert list(wrapper.send_prompt_streaming("hi")) == ["f-1", "f-2"]
        assert wrapper.last_route.engine == "fake"


# ── Factory ─────────────────────────────────────────────────────────────────


def _patch_settings(dict_settings: dict[str, str]) -> Any:
    return patch(
        "ai_api_unified.util.env_settings.EnvSettings.get_setting",
        side_effect=lambda key, default=None: dict_settings.get(key, default),
    )


BASE_SETTINGS: dict[str, str] = {
    "COMPLETIONS_ENGINE": "claude",
    "COMPLETIONS_MODEL_NAME": "claude-opus-4-8",
    "ANTHROPIC_API_KEY": "test-key",
    "OPENAI_API_KEY": "test-key",
}


class TestFactory:
    def test_no_chain_returns_the_plain_engine(self) -> None:
        pytest.importorskip("anthropic")
        from ai_api_unified.completions.ai_anthropic_completions import (
            AiAnthropicCompletions,
        )

        with _patch_settings(BASE_SETTINGS), patch.dict(os.environ, BASE_SETTINGS):
            client = AIFactory.get_ai_completions_client()
        assert isinstance(client, AiAnthropicCompletions)

    def test_setting_builds_a_lazy_chain(self) -> None:
        pytest.importorskip("anthropic")
        with (
            _patch_settings(
                {**BASE_SETTINGS, "COMPLETIONS_FALLBACKS": "openai:gpt-5.1"}
            ),
            patch.dict(os.environ, BASE_SETTINGS),
        ):
            client = AIFactory.get_ai_completions_client()
        assert isinstance(client, AiFallbackCompletions)
        assert [c.label for c in client.candidates] == [
            "claude:claude-opus-4-8",
            "openai:gpt-5.1",
        ]
        assert client.fallback_on == DEFAULT_FALLBACK_REASONS
        assert list(client._clients) == [0]

    def test_empty_argument_overrides_the_setting(self) -> None:
        pytest.importorskip("anthropic")
        with (
            _patch_settings(
                {**BASE_SETTINGS, "COMPLETIONS_FALLBACKS": "openai:gpt-5.1"}
            ),
            patch.dict(os.environ, BASE_SETTINGS),
        ):
            client = AIFactory.get_ai_completions_client(fallbacks=[])
        assert not isinstance(client, AiFallbackCompletions)

    def test_unknown_fallback_engine_fails_at_startup(self) -> None:
        with _patch_settings(BASE_SETTINGS), patch.dict(os.environ, BASE_SETTINGS):
            with pytest.raises(ValueError, match="Unsupported COMPLETIONS engine"):
                AIFactory.get_ai_completions_client(fallbacks=[("nope", "x")])

    def test_unknown_reason_setting_fails_at_startup(self) -> None:
        pytest.importorskip("anthropic")
        with (
            _patch_settings(
                {
                    **BASE_SETTINGS,
                    "COMPLETIONS_FALLBACKS": "openai:gpt-5.1",
                    "COMPLETIONS_FALLBACK_ON": "bogus",
                }
            ),
            patch.dict(os.environ, BASE_SETTINGS),
        ):
            with pytest.raises(ValueError, match="bogus"):
                AIFactory.get_ai_completions_client()

    def test_end_to_end_claude_overloaded_serves_from_openai(self) -> None:
        anthropic = pytest.importorskip("anthropic")
        pytest.importorskip("openai")
        with _patch_settings(BASE_SETTINGS), patch.dict(os.environ, BASE_SETTINGS):
            client = AIFactory.get_ai_completions_client(
                fallbacks=[("openai", "gpt-5.1")]
            )
            assert isinstance(client, AiFallbackCompletions)
            # Build the OpenAI fallback through the factory while the settings
            # (its API key) are still patched, then mock its SDK.
            openai_client = client._client_at(1)
        assert openai_client is not None
        request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
        client.primary.client = Mock()
        client.primary.client.messages.create.side_effect = anthropic.APIStatusError(
            "Overloaded",
            response=httpx.Response(529, request=request),
            body={"error": {"type": "overloaded_error", "message": "Overloaded"}},
        )
        message = Mock(spec=["content", "tool_calls", "refusal", "model_dump"])
        message.content = "from openai"
        message.tool_calls = None
        message.refusal = None
        openai_client.client = Mock()
        openai_client.client.chat.completions.create.return_value = Mock(
            choices=[Mock(message=message, finish_reason="stop")],
            usage=Mock(
                prompt_tokens=1,
                completion_tokens=1,
                total_tokens=2,
                prompt_tokens_details=Mock(cached_tokens=None),
            ),
        )
        assert client.send_prompt("hi") == "from openai"
        assert client.last_route.engine == "openai"


# ── Issue 65: OpenAI text-only turns must not read as provider-neutral ──────


def _openai_engine_with_text_reply(text: str) -> Any:
    """Real openai engine whose mocked SDK returns a text-only assistant turn."""
    openai_module = pytest.importorskip("openai")
    from openai.types.chat import ChatCompletionMessage

    from ai_api_unified.completions.ai_openai_completions import AiOpenAICompletions

    with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
        engine = AiOpenAICompletions(model="gpt-4o-mini")
    engine.client = Mock()
    # The real SDK message type, so raw_content is model_dump(exclude_none=True)
    # and carries every field the SDK sets, such as annotations=[].
    message = ChatCompletionMessage(role="assistant", content=text, annotations=[])
    engine.client.chat.completions.create.return_value = Mock(
        choices=[Mock(message=message, finish_reason="stop")],
        usage=Mock(
            prompt_tokens=1,
            completion_tokens=1,
            total_tokens=2,
            prompt_tokens_details=Mock(cached_tokens=None),
        ),
    )
    del openai_module
    return engine


class TestIssue65OpenAITextTurn:
    def test_text_only_openai_turn_replays_without_sdk_fields(self) -> None:
        engine = _openai_engine_with_text_reply("Blue.")
        list_messages: list[dict[str, Any]] = [{"role": "user", "content": "Pick."}]
        turn = engine.send_conversation("Be brief.", list_messages)
        engine.extend_messages_with_turn(list_messages, turn)
        assert list_messages[-1] == {"role": "assistant", "content": "Blue."}

    def test_second_turn_after_failover_stays_on_openai(self) -> None:
        primary = _FakeEngine(
            "p", fail=_err(R.MODEL_UNAVAILABLE, 404), family="anthropic"
        )
        openai_engine = _openai_engine_with_text_reply("Blue.")
        wrapper = AiFallbackCompletions(
            primary=primary,
            primary_candidate=AIFallbackCandidate(engine="fake", model="p"),
            fallback_candidates=[
                AIFallbackCandidate(engine="openai", model="gpt-4o-mini")
            ],
            client_builder=lambda candidate: openai_engine,
            fallback_on={R.MODEL_UNAVAILABLE},
        )
        list_messages: list[dict[str, Any]] = [{"role": "user", "content": "Pick."}]
        turn = wrapper.send_conversation("Be brief.", list_messages)
        assert turn.provider_engine == "openai"
        wrapper.extend_messages_with_turn(list_messages, turn)
        list_messages.append({"role": "user", "content": "Which did you pick?"})
        # A healthy primary must not receive the OpenAI turn's SDK fields, and
        # a plain-text history may go to any candidate, so either route is
        # acceptable as long as the replayed message is clean.
        primary.fail = None
        turn2 = wrapper.send_conversation("Be brief.", list_messages)
        assert turn2.text in ("Blue.", "p:turn")
        assert all(set(m) <= {"role", "content"} for m in list_messages)

    def test_responses_message_item_reads_as_openai_responses(self) -> None:
        from ai_api_unified.completions.ai_fallback_completions import (
            history_family_of,
        )

        list_messages: list[dict[str, Any]] = [
            {"role": "user", "content": "hi"},
            {
                "type": "message",
                "role": "assistant",
                "id": "msg_1",
                "status": "completed",
                "content": [
                    {"type": "output_text", "text": "Blue.", "annotations": []}
                ],
            },
        ]
        assert history_family_of(list_messages) == "openai-responses"

    def test_assistant_message_with_sdk_fields_reads_as_openai(self) -> None:
        from ai_api_unified.completions.ai_fallback_completions import (
            history_family_of,
        )

        assert (
            history_family_of(
                [{"role": "assistant", "content": "Blue.", "annotations": []}]
            )
            == "openai"
        )
        assert (
            history_family_of(
                [{"role": "assistant", "content": "Blue.", "refusal": None}]
            )
            == "openai"
        )


# ── Every real engine's saved turn must route back to that engine ───────────


def _usage_mock(**kwargs: Any) -> Mock:
    return Mock(**kwargs)


def _real_engine_with_text_turn(str_family: str) -> Any:
    """
    Builds one real engine with a mocked SDK that answers a text-only turn,
    using the SDK's own response types where it has them, so raw_content is
    the shape production code would save.
    """
    if str_family == "anthropic":
        anthropic = pytest.importorskip("anthropic")
        from ai_api_unified.completions.ai_anthropic_completions import (
            AiAnthropicCompletions,
        )

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
            engine = AiAnthropicCompletions(model="claude-opus-4-8")
        engine.client = Mock()
        engine.client.messages.create.return_value = Mock(
            content=[anthropic.types.TextBlock(type="text", text="Blue.")],
            stop_reason="end_turn",
            usage=_usage_mock(
                input_tokens=1, output_tokens=1, cache_read_input_tokens=None
            ),
        )
        return engine
    if str_family == "openai":
        return _openai_engine_with_text_reply("Blue.")
    if str_family == "openai-responses":
        pytest.importorskip("openai")
        from openai.types.responses import ResponseOutputMessage, ResponseOutputText

        from ai_api_unified.completions.ai_openai_responses_completions import (
            AiOpenAIResponsesCompletions,
        )

        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            engine = AiOpenAIResponsesCompletions(model="gpt-5.1")
        engine.client = Mock()
        item = ResponseOutputMessage(
            id="msg_1",
            type="message",
            role="assistant",
            status="completed",
            content=[
                ResponseOutputText(type="output_text", text="Blue.", annotations=[])
            ],
        )
        engine.client.responses.create.return_value = Mock(
            output=[item],
            output_text="Blue.",
            status="completed",
            usage=_usage_mock(
                input_tokens=1,
                output_tokens=1,
                total_tokens=2,
                input_tokens_details=Mock(cached_tokens=None),
            ),
        )
        return engine
    if str_family == "bedrock":
        pytest.importorskip("boto3")
        from ai_api_unified.completions.ai_bedrock_completions import (
            AiBedrockCompletions,
        )

        with patch("ai_api_unified.ai_bedrock_base.boto3"):
            engine = AiBedrockCompletions(model="us.anthropic.claude-opus-5")
        engine.client = Mock()
        engine.client.converse.return_value = {
            "output": {
                "message": {"role": "assistant", "content": [{"text": "Blue."}]}
            },
            "stopReason": "end_turn",
            "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
        }
        return engine
    if str_family == "gemini":
        genai = pytest.importorskip("google.genai")
        from ai_api_unified.completions.ai_google_gemini_completions import (
            GoogleGeminiCompletions,
        )

        with patch.object(
            GoogleGeminiCompletions,
            "_initialize_client",
            lambda self: setattr(self, "client", Mock()),
        ):
            engine = GoogleGeminiCompletions(model="gemini-2.5-flash")
        engine.client.models.generate_content.return_value = Mock(
            candidates=[
                Mock(
                    content=Mock(parts=[genai.types.Part(text="Blue.")]),
                    finish_reason="FinishReason.STOP",
                )
            ],
            usage_metadata=Mock(
                prompt_token_count=1,
                candidates_token_count=1,
                total_token_count=2,
                cached_content_token_count=None,
            ),
            text="Blue.",
        )
        return engine
    raise AssertionError(str_family)


class TestEveryEngineTurnRoutesHome:
    @pytest.mark.parametrize(
        "str_family", ["anthropic", "openai", "openai-responses", "bedrock", "gemini"]
    )
    def test_saved_text_turn_is_recognized(self, str_family: str) -> None:
        from ai_api_unified.completions.ai_fallback_completions import (
            engine_family_of,
            history_family_of,
        )

        engine = _real_engine_with_text_turn(str_family)
        assert engine_family_of(engine) == str_family
        list_messages: list[dict[str, Any]] = [{"role": "user", "content": "Pick."}]
        turn = engine.send_conversation("Be brief.", list_messages)
        engine.extend_messages_with_turn(list_messages, turn)
        # A neutral turn may replay anywhere; an engine-shaped one must name
        # its own family, never another engine's and never "unknown".
        if AiFallbackCompletions._history_is_engine_neutral(list_messages):
            assert str_family == "openai"
        else:
            assert history_family_of(list_messages) == str_family


class TestNeutralityEdges:
    def test_name_key_is_not_neutral(self) -> None:
        list_messages: list[dict[str, Any]] = [
            {"role": "user", "name": "alice", "content": "hi"}
        ]
        assert AiFallbackCompletions._history_is_engine_neutral(list_messages) is False

    def test_unknown_extra_key_pins_to_the_last_route(self) -> None:
        # An OpenAI-compatible server (DeepSeek, Qwen) adds reasoning_content;
        # no family lists it, so the turn must stay where it was served.
        primary = _FakeEngine("p", fail=_err(R.UNAVAILABLE), family="anthropic")
        fallback = _FakeEngine("f", family="openai")
        wrapper = _chain(primary, fallback)
        list_messages: list[dict[str, Any]] = [{"role": "user", "content": "hi"}]
        wrapper.send_conversation("sys", list_messages)
        list_messages.append(
            {"role": "assistant", "content": "Blue.", "reasoning_content": "..."}
        )
        list_messages.append({"role": "user", "content": "more"})
        primary.fail = None
        turn = wrapper.send_conversation("sys", list_messages)
        assert turn.text == "f:turn"
        assert primary.calls.count("send_conversation") == 1


# ── Cooldowns ───────────────────────────────────────────────────────────────


class _Clock:
    """A settable stand-in for time.monotonic."""

    def __init__(self) -> None:
        self.float_now: float = 1000.0

    def __call__(self) -> float:
        return self.float_now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    from ai_api_unified.completions.ai_fallback_cooldown import AiCandidateCooldowns

    fake: _Clock = _Clock()
    monkeypatch.setattr(AiCandidateCooldowns, "callable_now", fake)
    return fake


class TestCooldown:
    def test_failed_primary_rests_and_later_calls_start_at_the_fallback(
        self, clock: _Clock, caplog: pytest.LogCaptureFixture
    ) -> None:
        primary = _FakeEngine("p", fail=_err(R.UNAVAILABLE))
        fallback = _FakeEngine("f")
        wrapper = _chain(primary, fallback)
        with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
            assert wrapper.send_prompt("hi") == "f:ok"
        bench = [
            r
            for r in caplog.records
            if getattr(r, "ai_fallback_event", "") == "candidate_cooldown"
        ]
        assert bench[0].fallback_candidate == "fake:p"
        assert bench[0].cooldown_seconds == 30.0
        primary.calls.clear()
        # Within the rest, the primary is not called at all.
        clock.float_now += 29
        assert wrapper.send_prompt("hi") == "f:ok"
        assert wrapper.send_prompt("hi") == "f:ok"
        assert primary.calls == []
        assert wrapper.last_route.label == "fake:f"

    def test_primary_is_retried_when_the_rest_ends_and_recovery_is_logged(
        self, clock: _Clock, caplog: pytest.LogCaptureFixture
    ) -> None:
        primary = _FakeEngine("p", fail=_err(R.RATE_LIMITED, 429))
        wrapper = _chain(primary, _FakeEngine("f"))
        wrapper.send_prompt("hi")
        primary.fail = None
        clock.float_now += 31
        with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
            assert wrapper.send_prompt("hi") == "p:ok"
        assert any(
            getattr(r, "ai_fallback_event", "") == "candidate_recovered"
            for r in caplog.records
        )

    def test_resting_candidate_is_still_tried_last(self, clock: _Clock) -> None:
        primary = _FakeEngine("p", fail=_err(R.UNAVAILABLE))
        fallback = _FakeEngine("f")
        wrapper = _chain(primary, fallback)
        wrapper.send_prompt("hi")
        # The primary recovers but is still resting; the fallback breaks.
        primary.fail = None
        fallback.fail = _err(R.UNAVAILABLE)
        primary.calls.clear()
        assert wrapper.send_prompt("hi") == "p:ok"
        assert primary.calls == ["send_prompt"]

    def test_every_candidate_resting_keeps_the_chain_order(self, clock: _Clock) -> None:
        primary = _FakeEngine("p", fail=_err(R.UNAVAILABLE))
        fallback = _FakeEngine("f", fail=_err(R.UNAVAILABLE))
        wrapper = _chain(primary, fallback)
        with pytest.raises(AiProviderRequestError):
            wrapper.send_prompt("hi")
        primary.fail = None
        assert wrapper.send_prompt("hi") == "p:ok"

    def test_account_wide_failure_rests_the_whole_account(self, clock: _Clock) -> None:
        primary = _FakeEngine("p", fail=_err(R.QUOTA_EXHAUSTED, 429))
        sibling = _FakeEngine("s")
        other = _FakeEngine("o")
        wrapper = _chain(primary, sibling, other, shared_account=True)
        with pytest.raises(AiProviderRequestError):
            # The same-account skip leaves nothing else on this call.
            wrapper.send_prompt("hi")
        from ai_api_unified.completions.ai_fallback_cooldown import (
            AiCandidateCooldowns,
        )

        rest = AiCandidateCooldowns.resting(
            str_engine="fake", str_model="s", base_url=None
        )
        assert rest is not None and rest.reason is R.QUOTA_EXHAUSTED
        assert rest.float_until == clock.float_now + 300

    def test_non_trigger_and_invalid_output_do_not_rest(self, clock: _Clock) -> None:
        primary = _FakeEngine("p", fail=_err(R.MODEL_UNAVAILABLE, 404))
        wrapper = _chain(primary, _FakeEngine("f"))
        with pytest.raises(AiProviderRequestError):
            wrapper.send_prompt("hi")
        primary.fail = _err(R.INVALID_OUTPUT, None)
        wrapper_invalid = _chain(
            primary, _FakeEngine("f"), fallback_on=[R.INVALID_OUTPUT]
        )
        assert wrapper_invalid.send_prompt("hi") == "f:ok"
        primary.fail = None
        primary.calls.clear()
        assert wrapper.send_prompt("hi") == "p:ok"
        assert wrapper_invalid.send_prompt("hi") == "p:ok"

    def test_policy_overrides_and_disable(self, clock: _Clock) -> None:
        primary = _FakeEngine("p", fail=_err(R.UNAVAILABLE))
        wrapper = _chain(
            primary, _FakeEngine("f"), cooldown={"seconds": {"unavailable": 5}}
        )
        wrapper.send_prompt("hi")
        primary.fail = None
        clock.float_now += 4
        assert wrapper.send_prompt("hi") == "f:ok"
        clock.float_now += 2
        assert wrapper.send_prompt("hi") == "p:ok"
        off = _chain(
            _FakeEngine("p2", fail=_err(R.UNAVAILABLE)),
            _FakeEngine("f2"),
            cooldown=False,
        )
        off.send_prompt("hi")
        off.primary.fail = None  # type: ignore[attr-defined]
        assert off.send_prompt("hi") == "p2:ok"

    def test_rotated_credentials_end_the_rest(
        self, clock: _Clock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from ai_api_unified.util.ai_model_checker import AiModelChecker

        monkeypatch.setitem(
            AiModelChecker._DICT_CREDENTIAL_SETTINGS_BY_ENGINE, "fake", ("FAKE_KEY",)
        )
        monkeypatch.setenv("FAKE_KEY", "old")
        primary = _FakeEngine("p", fail=_err(R.AUTH_REJECTED, 401))
        wrapper = _chain(primary, _FakeEngine("f"))
        wrapper.send_prompt("hi")
        primary.fail = None
        assert wrapper.send_prompt("hi") == "f:ok"
        monkeypatch.setenv("FAKE_KEY", "new")
        assert wrapper.send_prompt("hi") == "p:ok"

    def test_rest_is_shared_across_chains(self, clock: _Clock) -> None:
        first = _chain(_FakeEngine("p", fail=_err(R.UNAVAILABLE)), _FakeEngine("f"))
        first.send_prompt("hi")
        healthy_primary = _FakeEngine("p")
        second = _chain(healthy_primary, _FakeEngine("f"))
        assert second.send_prompt("hi") == "f:ok"
        assert healthy_primary.calls == []

    def test_async_and_streaming_honor_the_rest(self, clock: _Clock) -> None:
        primary = _FakeEngine("p", fail=_err(R.UNAVAILABLE))
        wrapper = _chain(primary, _FakeEngine("f"))
        wrapper.send_prompt("hi")
        primary.fail = None
        primary.calls.clear()
        assert asyncio.run(wrapper.asend_prompt("hi")) == "f:ok"
        assert list(wrapper.send_prompt_streaming("hi")) == ["f-1", "f-2"]
        assert primary.calls == []

    def test_served_log_names_the_candidate_that_failed(
        self, clock: _Clock, caplog: pytest.LogCaptureFixture
    ) -> None:
        primary = _FakeEngine("p", fail=_err(R.UNAVAILABLE))
        second = _FakeEngine("s")
        third = _FakeEngine("t")
        wrapper = _chain(primary, second, third)
        wrapper.send_prompt("hi")
        second.fail = _err(R.UNAVAILABLE)
        clock.float_now += 1
        with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
            assert wrapper.send_prompt("hi") == "t:ok"
        served = [
            r
            for r in caplog.records
            if getattr(r, "ai_fallback_event", "") == "served_by_fallback"
        ]
        assert served[-1].fallback_from == "fake:s"


class TestCooldownPolicy:
    def test_parse_forms(self) -> None:
        from ai_api_unified import AIFallbackCooldownPolicy
        from ai_api_unified.completions.ai_fallback_cooldown import (
            parse_cooldown_policy,
        )

        assert parse_cooldown_policy(None).seconds_for(R.QUOTA_EXHAUSTED) == 300
        assert parse_cooldown_policy(False).seconds_for(R.UNAVAILABLE) == 0
        policy = parse_cooldown_policy({"seconds": {"Rate_Limited": 7}})
        assert isinstance(policy, AIFallbackCooldownPolicy)
        assert policy.seconds_for(R.RATE_LIMITED) == 7
        assert policy.seconds_for(R.UNAVAILABLE) == 30
        assert policy.seconds_for(R.INVALID_OUTPUT) == 0

    @pytest.mark.parametrize(
        "bad", [{"seconds": {"nope": 1}}, {"seconds": {"unavailable": -1}}]
    )
    def test_bad_policy_is_rejected(self, bad: dict[str, Any]) -> None:
        from ai_api_unified.completions.ai_fallback_cooldown import (
            parse_cooldown_policy,
        )

        with pytest.raises(ValueError):
            parse_cooldown_policy(bad)

    def test_factory_reads_models_json(self, tmp_path: Any) -> None:
        import json

        from ai_api_unified.ai_models_config import clear_models_config_cache

        path = tmp_path / "models.json"
        path.write_text(
            json.dumps(
                {
                    "completions": {
                        "engine": "claude",
                        "model": "claude-haiku-4-5",
                        "cooldown": {"seconds": {"unavailable": 12}},
                    }
                }
            )
        )
        clear_models_config_cache()
        with patch.dict(os.environ, {"AI_MODELS_CONFIG": str(path)}):
            from ai_api_unified.util.env_settings import EnvSettings

            policy = AIFactory._resolve_cooldown(
                env_settings=EnvSettings(), cooldown=None
            )
            assert policy.seconds_for(R.UNAVAILABLE) == 12
            explicit = AIFactory._resolve_cooldown(
                env_settings=EnvSettings(), cooldown=False
            )
            assert not explicit.enabled
        clear_models_config_cache()
