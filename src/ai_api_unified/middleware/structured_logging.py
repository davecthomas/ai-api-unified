"""
Turns library events into structured log fields that OpenTelemetry can export.

OpenTelemetry's Python logging handler exports a record's rendered message and
its `extra` fields. It does not export `record.args`. A structured event
therefore renders only its name, carries allowlisted values in `extra`, and
keeps the full payload in `record.args` for in-process handlers such as a cost
sink.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Mapping
from typing import Any

EVENT_LOG_MESSAGE: str = "%s %s"
# `%.0s` consumes the payload argument and renders none of it, so the payload
# stays in record.args and out of the message.
STRUCTURED_EVENT_LOG_MESSAGE: str = "%s%.0s"
# OpenTelemetry's logging handler moves this field to the record's event name.
OTEL_EVENT_NAME_FIELD: str = "otel.event.name"
STRUCTURED_FIELD_PREFIX: str = "ai_api_unified."

CALLER_ID_FIELD: str = "caller_id"
ORIGINATING_CALLER_ID_FIELD: str = "originating_caller_id"
# Caller tags are emitted as `tag_<name>`; this allowlist entry exports them all.
TAG_FIELD_PREFIX: str = "tag_"
ALL_TAGS_ALLOWLIST_ENTRY: str = "tag_*"
# Correlation identifiers the router, response cache, and guardrails attach to
# their own events. Structured mode drops them unless settings allow them.
# config_id is among them because the cache and guardrails copy it from
# caller-supplied tags.
FROZENSET_IDENTIFIER_FIELDS: frozenset[str] = frozenset(
    {CALLER_ID_FIELD, "session_id", "workflow_id", "config_id"}
)

# The only payload fields exported by default. A field missing here stays in
# record.args: identifiers, tags, organization names, tenant, caller-defined
# tool and voice names, paths, and any metadata key added later. request_id is
# left out because request_cost_scope accepts one from the application.
FROZENSET_DEFAULT_STRUCTURED_FIELDS: frozenset[str] = frozenset(
    {
        # Call identity and outcome
        "call_id",
        "capability",
        "direction",
        "error_type",
        "event_time_utc",
        "exception_type",
        "finish_reason",
        "model",
        "model_name",
        "model_version",
        "operation",
        "originating_caller_id_source",
        "outcome",
        "provider",
        "provider_elapsed_ms",
        "provider_engine",
        "provider_reported_model",
        "provider_response_id",
        "provider_vendor",
        # Token counts
        "cache_write_12h_tokens",
        "cache_write_1h_tokens",
        "cache_write_30m_tokens",
        "cache_write_5m_tokens",
        "cached_input_tokens",
        "input_token_count",
        "input_token_count_source",
        "input_tokens",
        "output_token_count",
        "output_token_count_source",
        "output_tokens",
        "provider_cache_write_12h_tokens",
        "provider_cache_write_1h_tokens",
        "provider_cache_write_30m_tokens",
        "provider_cache_write_5m_tokens",
        "provider_cached_input_tokens",
        "provider_completion_tokens",
        "provider_prompt_tokens",
        "provider_reasoning_tokens",
        "provider_total_tokens",
        # Cost, per call and per request
        "billed_calls",
        "builtin_tool_unpriced",
        "builtin_tool_usd",
        "builtin_tool_uses",
        "cache_hit",
        "calls_count",
        "classifier_usd",
        "currency",
        "elapsed_ms",
        "estimated",
        "estimated_calls",
        "failed_calls",
        "pricing_confidence",
        "pricing_effective_date",
        "pricing_model",
        "pricing_provider",
        "pricing_source",
        "served_by",
        "served_by_method",
        "served_by_tier",
        "started_at_utc",
        "status",
        "total_usd",
        "turn_id",
        "unpriced_calls",
        "unpriced_requests",
        "usd_cost",
        "usd_saved",
        "wasted_usd",
        # Request and response shape: counts, sizes, and fixed options
        "aspect_ratio",
        "batch_mode",
        "embedding_count",
        "emotion_prompt_char_count",
        "generated_image_count",
        "generated_video_count",
        "has_media_attachments",
        "input_audio_byte_count",
        "input_text_char_count",
        "max_response_tokens",
        "media_attachment_count",
        "media_mime_types",
        "media_total_bytes",
        "message_count",
        "output_audio_byte_count",
        "output_audio_format",
        "output_char_count",
        "prompt_char_count",
        "refused",
        "requested_dimensions",
        "response_mode",
        "response_streaming",
        "returned_dimensions",
        "stream_chunk_count",
        "stream_completed",
        "system_prompt_char_count",
        "tool_call_count",
        "tool_count",
        "total_output_bytes",
        # Middleware timing and audit
        "categories",
        "middleware",
        "redaction_count",
    }
)


def is_field_allowed(str_field: str, allowlist: Collection[str]) -> bool:
    """
    Reports whether settings allow a field that is not exported by default.

    Args:
        str_field: Payload field name.
        allowlist: Extra field names from settings.

    Returns:
        True when the field is listed. `caller_id` also covers
        `originating_caller_id`, its name on lifecycle events, and `tag_*`
        covers every `tag_<name>` field, since caller tag names are not
        known in advance.
    """
    if str_field == ORIGINATING_CALLER_ID_FIELD and CALLER_ID_FIELD in allowlist:
        # Early return: one setting covers both names for the caller.
        return True
    if str_field.startswith(TAG_FIELD_PREFIX) and ALL_TAGS_ALLOWLIST_ENTRY in allowlist:
        # Early return: the wildcard covers every caller tag.
        return True
    # Normal return with the plain membership check.
    return str_field in allowlist


def build_structured_extra(
    str_event_name: str,
    dict_fields: Mapping[str, Any],
    allowlist: Collection[str] = (),
) -> dict[str, Any]:
    """
    Builds the `extra` mapping for one structured event.

    Args:
        str_event_name: Event name, such as `ai_api_call_output`.
        dict_fields: Full event payload.
        allowlist: Field names to export in addition to the defaults.

    Returns:
        The event name plus each allowed, non-null field, prefixed so no name
        can collide with a standard log record attribute.
    """
    dict_extra: dict[str, Any] = {OTEL_EVENT_NAME_FIELD: str_event_name}
    # Loop over the payload so only allowed, non-null values are exported.
    for str_field, value in dict_fields.items():
        if value is None:
            continue
        if str_field in FROZENSET_DEFAULT_STRUCTURED_FIELDS or is_field_allowed(
            str_field, allowlist
        ):
            dict_extra[f"{STRUCTURED_FIELD_PREFIX}{str_field}"] = value
    # Normal return with the export-safe fields.
    return dict_extra


def log_event(
    logger: logging.Logger,
    int_level: int,
    str_event_name: str,
    dict_fields: Mapping[str, Any],
    *,
    bool_structured: bool,
    allowlist: Collection[str] = (),
) -> None:
    """
    Logs one library event. `record.args` is `(name, payload)` in both modes.

    Args:
        logger: Logger for the event.
        int_level: Log level.
        str_event_name: Event name.
        dict_fields: Full event payload.
        bool_structured: True to render only the event name and add fields.
        allowlist: Field names to export in addition to the defaults.

    Returns:
        None after the event is logged.
    """
    if not bool_structured:
        logger.log(int_level, EVENT_LOG_MESSAGE, str_event_name, dict_fields)
        # Early return: structured mode is off, so the event is unchanged.
        return None
    logger.log(
        int_level,
        STRUCTURED_EVENT_LOG_MESSAGE,
        str_event_name,
        dict_fields,
        extra=build_structured_extra(str_event_name, dict_fields, allowlist),
    )
    # Normal return after logging the structured event.
    return None
