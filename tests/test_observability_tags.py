# tests/test_observability_tags.py
"""
Caller tags for one call: `validate_observability_tags` checks them against
one set of rules, `observability_tags` adds them to every event the calls in
its block emit (input, output, error, and cost) and to the request's cost
report, and `tag_*` in the structured-field allowlist exports them all.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Iterator
from contextlib import nullcontext
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from ai_api_unified.classification import ai_structured_output_classifier
from ai_api_unified.completions import (
    ai_fallback_completions,
    ai_model_pin,
    ai_router_completions,
)
from ai_api_unified.middleware import (
    MAX_OBSERVABILITY_TAG_KEY_LENGTH,
    MAX_OBSERVABILITY_TAG_VALUE_LENGTH,
    MAX_OBSERVABILITY_TAGS,
    RESERVED_OBSERVABILITY_TAG_KEYS,
    AiObservabilityTagError,
    get_observability_context,
    observability_tags,
    reset_observability_context,
    set_observability_context,
    validate_observability_tags,
)
from ai_api_unified.middleware import guardrails, request_cost
from ai_api_unified.middleware.middleware_config import ObservabilitySettingsModel
from ai_api_unified.middleware.observability import (
    COST_LOGGER_NAME,
    OBSERVABILITY_LOGGER_NAME,
    LoggerBackedObservabilityMiddleware,
)
from ai_api_unified.middleware.request_cost import request_cost_scope
from ai_api_unified.middleware.structured_logging import (
    build_structured_extra,
    is_field_allowed,
)
from ai_api_unified.routing import config_checks
from ai_api_unified.speech_to_speech import ai_speech_to_speech_base
from tests.test_guardrails import RULES_ONLY, guardrails_on  # noqa: F401
from tests.test_request_cost import _PricedEngine
from tests.test_turn_result_envelope import MESSAGES, _TemplateEngine

TAGS: dict[str, Any] = {"feature": "summaries", "ab_bucket": "b", "beta": True}
LOGGED_TAGS: dict[str, str] = {
    "tag_feature": "summaries",
    "tag_ab_bucket": "b",
    "tag_beta": "true",
}


class _CaptureHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def events(self) -> list[tuple[str, dict[str, Any]]]:
        return [(record.args[0], record.args[1]) for record in self.records]


@pytest.fixture
def capture() -> Iterator[_CaptureHandler]:
    handler = _CaptureHandler()
    loggers = [
        logging.getLogger(OBSERVABILITY_LOGGER_NAME),
        logging.getLogger(COST_LOGGER_NAME),
    ]
    for logger in loggers:
        logger.addHandler(handler)
        logger.setLevel(logging.DEBUG)
    yield handler
    for logger in loggers:
        logger.removeHandler(handler)


def _logged_engine(fail: Exception | None = None) -> _PricedEngine:
    engine = _PricedEngine("e", fail=fail)
    engine._observability_middleware = LoggerBackedObservabilityMiddleware(
        ObservabilitySettingsModel(emit_cost=True)
    )
    return engine


def _tag_fields(dict_fields: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in dict_fields.items()
        if key.startswith("tag_") and key != "tag_request_id"
    }


class TestValidation:
    def test_no_tags_is_valid(self) -> None:
        assert validate_observability_tags(None) == {}
        assert validate_observability_tags({}) == {}

    def test_values_become_the_text_the_events_carry(self) -> None:
        assert validate_observability_tags(
            {"name": "  acme ", "tier": 2, "ratio": 2.5, "beta": True, "off": False}
        ) == {
            "name": "acme",
            "tier": "2",
            "ratio": "2.5",
            "beta": "true",
            "off": "false",
        }

    def test_the_limits_themselves_pass(self) -> None:
        dict_tags: dict[str, Any] = {
            f"k{index}": "v" for index in range(MAX_OBSERVABILITY_TAGS - 1)
        }
        dict_tags["k" * MAX_OBSERVABILITY_TAG_KEY_LENGTH] = (
            "v" * MAX_OBSERVABILITY_TAG_VALUE_LENGTH
        )
        assert validate_observability_tags(dict_tags) == dict_tags

    @pytest.mark.parametrize(
        ("tags", "message"),
        [
            (["feature"], "object of names to values"),
            (
                {f"k{index}": "v" for index in range(MAX_OBSERVABILITY_TAGS + 1)},
                "At most 20 tags",
            ),
        ],
    )
    def test_a_wrong_whole_has_no_key(self, tags: Any, message: str) -> None:
        with pytest.raises(AiObservabilityTagError, match=message) as raised:
            validate_observability_tags(tags)
        assert raised.value.key is None

    @pytest.mark.parametrize(
        "str_key",
        ["Feature", "ab-bucket", "two words", "", "k" * 65, "naïve"],
    )
    def test_a_bad_name_is_named(self, str_key: str) -> None:
        with pytest.raises(AiObservabilityTagError, match="lowercase") as raised:
            validate_observability_tags({str_key: "x"})
        assert raised.value.key == str_key[:MAX_OBSERVABILITY_TAG_KEY_LENGTH]

    def test_a_name_that_is_not_text_is_refused(self) -> None:
        with pytest.raises(AiObservabilityTagError) as raised:
            validate_observability_tags({7: "x"})  # type: ignore[dict-item]
        assert raised.value.key == "7"

    @pytest.mark.parametrize("str_key", sorted(RESERVED_OBSERVABILITY_TAG_KEYS))
    def test_a_name_the_library_sets_is_reserved(self, str_key: str) -> None:
        with pytest.raises(AiObservabilityTagError, match="reserved") as raised:
            validate_observability_tags({str_key: "x"})
        assert raised.value.key == str_key

    def test_every_tag_the_library_sets_is_reserved(self) -> None:
        # A caller tag with one of these names would be overwritten inside
        # the library and disagree with the cost report. `tenant` and
        # `purpose` are tags callers set, so they stay open.
        list_modules = [
            request_cost,
            guardrails,
            ai_router_completions,
            ai_fallback_completions,
            ai_model_pin,
            ai_structured_output_classifier,
            ai_speech_to_speech_base,
            config_checks,
        ]
        set_library_tags: set[str] = {
            value
            for module in list_modules
            for name, value in vars(module).items()
            if re.fullmatch(r"(OBSERVABILITY_)?TAG_[A-Z_]+", name)
            and not name.startswith(("TAG_VALUE_", "TAG_FIELD_"))
            and isinstance(value, str)
        }
        assert set_library_tags - {"tenant", "purpose"} <= (
            RESERVED_OBSERVABILITY_TAG_KEYS
        )
        assert "route_id" in set_library_tags  # the scan found the router

    def test_the_readme_lists_every_reserved_name(self) -> None:
        str_readme: str = (Path(__file__).parents[1] / "README.md").read_text()
        str_row: str = next(
            line
            for line in str_readme.splitlines()
            if line.startswith("| Reserved names |")
        )
        assert set(re.findall(r"`([a-z_]+)`", str_row)) == set(
            RESERVED_OBSERVABILITY_TAG_KEYS
        )

    def test_a_service_can_reserve_more_names(self) -> None:
        assert validate_observability_tags({"team": "x"}) == {"team": "x"}
        with pytest.raises(AiObservabilityTagError, match="reserved") as raised:
            validate_observability_tags(
                {"team": "x"}, extra_reserved_keys={"team", "project"}
            )
        assert raised.value.key == "team"

    @pytest.mark.parametrize(
        ("value", "message"),
        [
            ({"id": 7}, "string, number, or boolean"),
            (["a"], "string, number, or boolean"),
            (None, "string, number, or boolean"),
            (float("nan"), "finite"),
            (float("inf"), "finite"),
            ("   ", "blank"),
            ("v" * (MAX_OBSERVABILITY_TAG_VALUE_LENGTH + 1), "longer than 128"),
            ("line\nforged", "control character"),
            # Past Python's int-to-text digit limit, str() itself refuses.
            pytest.param(10**5000, "longer than 128", id="huge-int"),
        ],
    )
    def test_a_bad_value_is_named(self, value: Any, message: str) -> None:
        with pytest.raises(AiObservabilityTagError, match=message) as raised:
            validate_observability_tags({"feature": value})
        assert raised.value.key == "feature"

    def test_the_error_is_a_value_error(self) -> None:
        assert issubclass(AiObservabilityTagError, ValueError)


class TestBlock:
    def test_tags_hold_for_the_block_and_then_go(self) -> None:
        token = set_observability_context(
            caller_id="svc", session_id="s1", tags={"tenant": "acme", "feature": "a"}
        )
        try:
            with observability_tags({"feature": "b", "beta": True}) as dict_added:
                context = get_observability_context()
                assert dict(context.tags) == {
                    "tenant": "acme",
                    "feature": "b",
                    "beta": "true",
                }
                assert (context.caller_id, context.session_id) == ("svc", "s1")
                assert dict_added == {"feature": "b", "beta": "true"}
            assert dict(get_observability_context().tags) == {
                "tenant": "acme",
                "feature": "a",
            }
        finally:
            reset_observability_context(token)

    def test_tags_go_when_the_block_raises(self) -> None:
        with pytest.raises(RuntimeError):
            with observability_tags({"feature": "b"}):
                raise RuntimeError("boom")
        assert dict(get_observability_context().tags) == {}

    def test_bad_tags_change_nothing(self) -> None:
        before = get_observability_context()
        with pytest.raises(AiObservabilityTagError):
            with observability_tags({"Feature": "b"}):
                pytest.fail("the block must not run")
        assert get_observability_context() is before

    def test_no_tags_leave_the_context_alone(self) -> None:
        before = get_observability_context()
        with observability_tags(None) as dict_added:
            assert get_observability_context() is before
            assert dict_added == {}

    def test_tags_hold_across_awaits(self) -> None:
        async def _seen() -> dict[str, str]:
            await asyncio.sleep(0)
            return dict(get_observability_context().tags)

        async def _run() -> dict[str, str]:
            with observability_tags({"feature": "b"}):
                return await _seen()

        assert asyncio.run(_run()) == {"feature": "b"}


class TestEvents:
    def test_every_event_and_the_report_carry_the_tags(
        self, capture: _CaptureHandler
    ) -> None:
        engine = _logged_engine()
        with patch(
            "ai_api_unified.middleware.observability.get_observability_middleware",
            return_value=engine._observability_middleware,
        ):
            with observability_tags(TAGS):
                engine.send_prompt("hi")
        events = capture.events()
        assert sorted(name for name, _ in events) == [
            "ai_api_call_cost",
            "ai_api_call_input",
            "ai_api_call_output",
            "ai_api_request_cost",
        ]
        for _, dict_fields in events:
            assert _tag_fields(dict_fields) == LOGGED_TAGS
        assert engine.last_request_cost.tags == {
            "feature": "summaries",
            "ab_bucket": "b",
            "beta": "true",
        }

    def test_the_error_event_carries_the_tags(self, capture: _CaptureHandler) -> None:
        engine = _logged_engine(fail=RuntimeError("down"))
        with pytest.raises(RuntimeError):
            with observability_tags(TAGS):
                engine.send_prompt("hi")
        dict_events = dict(capture.events())
        assert _tag_fields(dict_events["ai_api_call_error"]) == LOGGED_TAGS

    def test_a_streamed_call_inside_the_block_is_tagged(
        self, capture: _CaptureHandler
    ) -> None:
        engine = _logged_engine()
        with observability_tags(TAGS):
            assert list(engine.send_prompt_streaming("hi")) == ["e-1", "e-2"]
        dict_events = dict(capture.events())
        assert _tag_fields(dict_events["ai_api_call_output"]) == LOGGED_TAGS

    def test_a_call_inside_an_outer_request_keeps_its_own_tags(self) -> None:
        engine = _TemplateEngine("p")
        with request_cost_scope("workflow-step") as scope:
            with observability_tags({"feature": "summaries"}):
                tagged = engine.send_conversation("sys", MESSAGES)
            untagged = engine.send_conversation("sys", MESSAGES)
        # The call's own report has its tags and the request's id.
        assert tagged.cost.tags == {"feature": "summaries"}
        assert tagged.cost.request_id == scope.report.request_id
        # The shared request report and the other call do not.
        assert scope.report.tags == {}
        assert untagged.cost.tags == {}

    @pytest.mark.parametrize("bool_outer_request", [False, True])
    def test_a_per_call_purpose_beats_the_context_purpose(
        self, bool_outer_request: bool
    ) -> None:
        engine = _TemplateEngine("p")
        token = set_observability_context(tags={"purpose": "default"})
        try:
            with request_cost_scope("step") if bool_outer_request else nullcontext():
                turn = engine.send_conversation(
                    "sys", MESSAGES, provider_options={"purpose": "summarize"}
                )
        finally:
            reset_observability_context(token)
        assert turn.cost.purpose == "summarize"
        if not bool_outer_request:
            assert engine.last_request_cost.purpose == "summarize"

    @pytest.mark.parametrize("bool_async", [False, True])
    def test_a_per_call_purpose_reaches_a_guarded_calls_reports(
        self, guardrails_on: Any, bool_async: bool  # noqa: F811 (pytest fixture)
    ) -> None:
        # Input guardrails open the request and the result's ledger before
        # the call body runs, so the purpose must be in place before them.
        guardrails_on({**RULES_ONLY, "custom": [{"name": "no_zzz", "terms": ["zzz"]}]})
        engine = _TemplateEngine("p")
        token = set_observability_context(tags={"purpose": "default"})
        try:
            dict_kwargs: dict[str, Any] = {"provider_options": {"purpose": "summarize"}}
            turn = (
                asyncio.run(engine.asend_conversation("sys", MESSAGES, **dict_kwargs))
                if bool_async
                else engine.send_conversation("sys", MESSAGES, **dict_kwargs)
            )
        finally:
            reset_observability_context(token)
        assert turn.cost.purpose == "summarize"
        assert engine.last_request_cost.purpose == "summarize"
        # The hint never reaches the provider.
        assert "purpose" not in (engine.last_kwargs.get("provider_options") or {})

    def test_the_next_call_is_not_tagged(self, capture: _CaptureHandler) -> None:
        engine = _logged_engine()
        with observability_tags(TAGS):
            engine.send_prompt("hi")
        capture.records.clear()
        engine.send_prompt("again")
        for _, dict_fields in capture.events():
            assert _tag_fields(dict_fields) == {}


class TestStructuredExport:
    def test_the_wildcard_allows_every_tag_and_nothing_else(self) -> None:
        assert is_field_allowed("tag_feature", ["tag_*"])
        assert is_field_allowed("tag_anything_at_all", ["tag_*"])
        assert not is_field_allowed("caller_id", ["tag_*"])
        assert not is_field_allowed("tag_feature", [])
        assert is_field_allowed("tag_feature", ["tag_feature"])
        assert not is_field_allowed("tag_other", ["tag_feature"])

    def test_tags_are_exported_only_when_allowed(self) -> None:
        dict_fields: dict[str, Any] = {"model": "gpt-5.4", **LOGGED_TAGS}
        dict_default = build_structured_extra("ai_api_call_output", dict_fields)
        dict_all = build_structured_extra(
            "ai_api_call_output", dict_fields, allowlist=["tag_*"]
        )
        assert not any("tag_" in key for key in dict_default)
        assert {
            key.removeprefix("ai_api_unified."): value
            for key, value in dict_all.items()
            if "tag_" in key
        } == LOGGED_TAGS
