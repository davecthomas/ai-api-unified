# test_structured_logging.py
"""
Tests for export-safe logging: no root logger changes on import, structured
event fields behind an allowlist, and exception logs without message text.
"""

from __future__ import annotations

import ast
import logging
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from ai_api_unified.middleware import guardrails, observability
from ai_api_unified.middleware.middleware import (
    AUDIT_LOGGER_NAME,
    METRICS_LOGGER_NAME,
    log_middleware_observability_events,
)
from ai_api_unified.middleware.middleware_config import ObservabilitySettingsModel
from ai_api_unified.middleware.observability import (
    COST_LOGGER_NAME,
    OBSERVABILITY_LOGGER_NAME,
    LoggerBackedObservabilityMiddleware,
    NoOpObservabilityMiddleware,
    filter_log_identifiers,
)
from ai_api_unified.middleware.observability_runtime import (
    AiApiCallContextModel,
    AiApiCallResultSummaryModel,
    reset_observability_context,
    set_observability_context,
)
from ai_api_unified.middleware.structured_logging import (
    OTEL_EVENT_NAME_FIELD,
    STRUCTURED_FIELD_PREFIX,
)
from ai_api_unified.util.log_safety import describe_exception

SECRET: str = "secret prompt text"
PATH_SOURCE: Path = Path(observability.__file__).resolve().parents[1]
SET_ROOT_LOGGING_FUNCTIONS: set[str] = {
    "basicConfig",
    "critical",
    "debug",
    "error",
    "exception",
    "info",
    "log",
    "warning",
}
DICT_IDENTIFIERS: dict[str, object] = {
    "caller_id": "caller-1",
    "session_id": "session-1",
    "workflow_id": "workflow-1",
    "config_id": "config-1",
}


def _context() -> AiApiCallContextModel:
    return AiApiCallContextModel(
        call_id="call-1",
        event_time_utc=datetime.now(timezone.utc),
        capability="completions",
        operation="send_prompt",
        provider_vendor="openai",
        provider_engine="openai",
        model_name="gpt-5.4",
        model_version=None,
        direction="output",
        originating_caller_id="caller-1",
        dict_metadata={
            "session_id": "session-1",
            "prompt_char_count": 12,
            "key_added_later": "unreviewed-value",
            "request_id": "app-request-1",
        },
        dict_tags={"run_id": "run-1"},
        provider_org_name="Example Org",
    )


def _emit(
    caplog: pytest.LogCaptureFixture, **settings: Any
) -> dict[str, logging.LogRecord]:
    """Emits an output event and a cost event, keyed by event name."""
    caplog.set_level(logging.INFO, logger=OBSERVABILITY_LOGGER_NAME)
    caplog.set_level(logging.INFO, logger=COST_LOGGER_NAME)
    LoggerBackedObservabilityMiddleware(
        ObservabilitySettingsModel(emit_cost=True, **settings)
    ).after_call(
        _context(),
        AiApiCallResultSummaryModel(
            provider_elapsed_ms=10.0,
            provider_prompt_tokens=1000,
            provider_completion_tokens=500,
        ),
    )
    return {
        record.args[0]: record
        for record in caplog.records
        if record.name in (OBSERVABILITY_LOGGER_NAME, COST_LOGGER_NAME)
    }


def _field(record: logging.LogRecord, str_name: str) -> Any:
    return getattr(record, f"{STRUCTURED_FIELD_PREFIX}{str_name}", None)


class TestRootLogger:
    def test_import_leaves_the_root_logger_alone(self) -> None:
        # A new process, because this one has already imported the library.
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import logging; root = logging.getLogger();"
                "before = (list(root.handlers), root.level);"
                "import ai_api_unified;"
                "assert (list(root.handlers), root.level) == before;"
                "names = [type(h).__name__ for h in"
                " logging.getLogger('ai_api_unified').handlers];"
                "assert names == ['NullHandler'], names",
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr

    def test_no_module_logs_through_the_root_logger(self) -> None:
        # logging.error() and its siblings call basicConfig() when the root
        # logger has no handler.
        list_calls: list[str] = [
            f"{path.name}:{node.lineno}"
            for path in PATH_SOURCE.rglob("*.py")
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "logging"
            and node.func.attr in SET_ROOT_LOGGING_FUNCTIONS
        ]
        assert list_calls == []


class TestStructuredEvents:
    def test_off_by_default_and_unchanged(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        for str_event, record in _emit(caplog).items():
            assert record.getMessage() == f"{str_event} {record.args[1]}"
            assert not hasattr(record, OTEL_EVENT_NAME_FIELD)
            assert not any(
                key.startswith(STRUCTURED_FIELD_PREFIX) for key in vars(record)
            )

    def test_message_is_the_name_and_fields_are_safe(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        records = _emit(caplog, structured_fields=True)
        assert set(records) == {"ai_api_call_output", "ai_api_call_cost"}
        for str_event, record in records.items():
            assert record.getMessage() == str_event
            assert getattr(record, OTEL_EVENT_NAME_FIELD) == str_event
            # Exactly what a log exporter sees: everything except args.
            str_exported = repr({k: v for k, v in vars(record).items() if k != "args"})
            for str_private in (
                "caller-1",
                "session-1",
                "run-1",
                "Example Org",
                "unreviewed-value",
                "app-request-1",
            ):
                assert str_private not in str_exported
            assert None not in [
                value
                for key, value in vars(record).items()
                if key.startswith(STRUCTURED_FIELD_PREFIX)
            ]
        assert _field(records["ai_api_call_output"], "prompt_char_count") == 12
        assert _field(records["ai_api_call_cost"], "usd_cost") == "0.0100"

    def test_args_keep_the_full_payload(self, caplog: pytest.LogCaptureFixture) -> None:
        record = _emit(caplog, structured_fields=True)["ai_api_call_cost"]
        assert record.args[1]["caller_id"] == "caller-1"
        assert record.args[1]["tag_run_id"] == "run-1"
        assert record.args[1]["org_name"] == "Example Org"

    def test_allowlist_adds_only_the_named_fields(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        records = _emit(
            caplog,
            structured_fields=True,
            structured_field_allowlist=["caller_id", "tag_run_id"],
        )
        output, cost = records["ai_api_call_output"], records["ai_api_call_cost"]
        assert _field(output, "originating_caller_id") == "caller-1"
        assert _field(cost, "caller_id") == "caller-1"
        assert _field(output, "tag_run_id") == "run-1"
        assert _field(output, "session_id") is None
        assert _field(cost, "org_name") is None

    def test_error_event_has_the_type_and_no_message(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        LoggerBackedObservabilityMiddleware(
            ObservabilitySettingsModel(structured_fields=True)
        ).on_error(_context(), RuntimeError(SECRET), 5.0)
        record = next(r for r in caplog.records if r.name == OBSERVABILITY_LOGGER_NAME)
        assert record.getMessage() == "ai_api_call_error"
        assert _field(record, "exception_type") == "RuntimeError"
        assert SECRET not in repr(vars(record))

    def test_timing_and_audit_events_keep_messages_and_gain_fields(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO, logger=AUDIT_LOGGER_NAME)
        caplog.set_level(logging.INFO, logger=METRICS_LOGGER_NAME)
        log_middleware_observability_events(
            str_middleware_name="pii_redaction",
            str_direction="input",
            float_elapsed_ms=1.23456,
            int_security_action_count=2,
            tuple_str_categories=("EMAIL",),
            bool_security_control_applied=True,
        )
        audit, timing = caplog.records
        assert audit.getMessage().startswith("security_control_applied control=")
        assert getattr(audit, OTEL_EVENT_NAME_FIELD) == "security_control_applied"
        assert _field(audit, "redaction_count") == 2
        assert _field(timing, "elapsed_ms") == 1.235
        assert _field(timing, "categories") == ("EMAIL",)


class TestIdentifierFilter:
    def test_unchanged_when_structured_mode_or_observability_is_off(self) -> None:
        for middleware in (
            NoOpObservabilityMiddleware(),
            LoggerBackedObservabilityMiddleware(ObservabilitySettingsModel()),
        ):
            assert (
                filter_log_identifiers(DICT_IDENTIFIERS, lambda m=middleware: m)
                == DICT_IDENTIFIERS
            )

    def test_structured_mode_keeps_only_allowed_identifiers(self) -> None:
        middleware = LoggerBackedObservabilityMiddleware(
            ObservabilitySettingsModel(
                structured_fields=True, structured_field_allowlist=["session_id"]
            )
        )
        assert filter_log_identifiers(
            {**DICT_IDENTIFIERS, "tier": "hard"}, lambda: middleware
        ) == {"session_id": "session-1", "tier": "hard"}

    def test_a_policy_failure_drops_identifiers_and_does_not_raise(self) -> None:
        def _fail() -> Any:
            raise RuntimeError("config unreadable")

        assert filter_log_identifiers({**DICT_IDENTIFIERS, "tier": "hard"}, _fail) == {
            "tier": "hard"
        }

    def test_guardrail_events_apply_the_filter(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        middleware = LoggerBackedObservabilityMiddleware(
            ObservabilitySettingsModel(structured_fields=True)
        )
        monkeypatch.setattr(
            observability, "get_observability_middleware", lambda: middleware
        )
        token = set_observability_context(caller_id="caller-1")
        try:
            guardrails._log(
                guardrails.GUARDRAIL_EVENT_CHECK_FAILED,
                None,
                str_check="harmful_content",
                str_direction="input",
                str_backend="judge",
                str_operation="send_prompt",
                error=RuntimeError(SECRET),
            )
        finally:
            reset_observability_context(token)
        record = next(r for r in caplog.records if hasattr(r, "ai_guardrail_event"))
        assert not hasattr(record, "caller_id")
        assert record.operation == "send_prompt"

    @pytest.mark.parametrize(
        "str_file,str_event",
        [
            ("completions/ai_router_completions.py", "ROUTER_EVENT_ROUTED"),
            ("middleware/response_cache.py", "CACHE_EVENT_HIT"),
        ],
    )
    def test_router_and_cache_events_apply_the_filter(
        self, str_file: str, str_event: str
    ) -> None:
        tree = ast.parse((PATH_SOURCE / str_file).read_text(encoding="utf-8"))
        list_filtered: list[str] = [
            ast.unparse(keyword.value)
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            for keyword in node.keywords
            if keyword.arg == "extra" and "'caller_id'" in ast.unparse(keyword.value)
        ]
        assert len(list_filtered) == 1
        assert list_filtered[0].startswith("filter_log_identifiers(")
        assert str_event in list_filtered[0]


class TestDescribeException:
    def test_leaves_out_the_message_and_gives_the_location(self) -> None:
        try:
            raise ValueError(SECRET)
        except ValueError as error:
            str_description = describe_exception(error)
        assert SECRET not in str_description
        assert str_description.startswith("ValueError at=test_structured_logging.py:")

    def test_leaves_out_rejected_model_output(self) -> None:
        class _Answer(BaseModel):
            answer: int

        with pytest.raises(ValidationError) as caught:
            _Answer.model_validate({"answer": SECRET})
        assert SECRET in str(caught.value)
        assert SECRET not in describe_exception(caught.value)

    @pytest.mark.parametrize(
        "dict_attributes,str_expected",
        [
            (
                {"status_code": 400, "code": "invalid_value", "request_id": "req_1"},
                "RuntimeError status=400 code=invalid_value request_id=req_1",
            ),
            (
                {"code": 429, "status": "RESOURCE_EXHAUSTED"},
                "RuntimeError status=429 code=RESOURCE_EXHAUSTED",
            ),
            (
                {"response": {"Error": {"Code": "ThrottlingException"}}},
                "RuntimeError code=ThrottlingException",
            ),
            # Values that could hold free text are left out.
            ({"code": SECRET, "request_id": SECRET, "status": SECRET}, "RuntimeError"),
            ({"status_code": True, "code": 7}, "RuntimeError"),
        ],
    )
    def test_reads_each_sdk_shape(
        self, dict_attributes: dict[str, Any], str_expected: str
    ) -> None:
        error = RuntimeError(SECRET)
        for str_name, value in dict_attributes.items():
            setattr(error, str_name, value)
        assert describe_exception(error) == str_expected

    def test_a_property_that_raises_is_skipped(self) -> None:
        class _NoResponse(Exception):
            @property
            def response(self) -> Any:
                raise RuntimeError("no response attached")

        assert describe_exception(_NoResponse(SECRET)) == "_NoResponse"


def test_redaction_failure_log_leaves_out_the_text(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ai_api_unified.middleware.pii_redactor import AiApiPiiMiddleware
    from ai_api_unified.middleware.redaction_exceptions import (
        PiiRedactionRuntimeError,
    )

    middleware = AiApiPiiMiddleware.__new__(AiApiPiiMiddleware)
    middleware.bool_enabled = True
    middleware.str_direction = "input_output"
    middleware._redactor = object()

    def _fail(**_: Any) -> str:
        raise ValueError(SECRET)

    monkeypatch.setattr(middleware, "_execute_with_observability", _fail)
    for callable_process in (middleware.process_input, middleware.process_output):
        with pytest.raises(PiiRedactionRuntimeError):
            callable_process(SECRET)
    assert len(caplog.records) == 2
    assert SECRET not in caplog.text
    assert all(record.exc_info is None for record in caplog.records)
