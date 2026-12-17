# conversation_redaction.py
"""
PII redaction for conversation history: the caller's messages, in any
engine's shape.

A conversation sends the whole history on every turn. Each message the
caller supplies is redacted before it reaches a provider: user messages,
tool results in each engine's shape (Claude tool_result blocks, OpenAI
`tool` messages, every Responses `*_call_output` item plus
`tool_search_output` and `mcp_approval_response`, Gemini functionResponse
parts, Bedrock toolResult blocks), and the neutral text parts. The model's own earlier turns pass through unchanged: the model only
ever saw redacted text, and its turns go back to the provider that wrote
them, whose signatures must stay intact.

Inside a caller message, every string is redacted except the fields that
give the message its structure (role, type, ids, tool names, media types)
and media payloads (images, documents, audio), which redaction cannot read.
A tool result's own payload is redacted in full, its keys and fields like
`name` included, since it is the caller's data; two keys that redact to the
same text are numbered (`<PERSON>`, `<PERSON>#2`). Media parts (images,
files, screenshots) pass through wherever they sit. Fields this module does not know are
redacted, so a new shape fails toward redaction.

The caller's list is never changed: a redacted copy is returned.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final

from ai_api_unified.middleware.guardrails import (
    ITEM_MCP_APPROVAL_RESPONSE,
    ITEM_TOOL_SEARCH_OUTPUT,
    STR_CALL_OUTPUT_ITEM_SUFFIX,
)

# Roles whose messages the caller supplies.
FROZENSET_CALLER_ROLES: Final[frozenset[str]] = frozenset({"user", "tool", "function"})

# Responses API input items, with no role, that carry the caller's data,
# besides every `*_call_output` item (function, custom tool, shell, patch,
# computer). The guardrails read the same items as tool results.
FROZENSET_CALLER_ITEM_TYPES: Final[frozenset[str]] = frozenset(
    {ITEM_TOOL_SEARCH_OUTPUT, ITEM_MCP_APPROVAL_RESPONSE}
)

# Media parts by type: an image, file, or screenshot, passed as given
# wherever it sits, a tool result's payload included.
FROZENSET_MEDIA_PART_TYPES: Final[frozenset[str]] = frozenset(
    {
        "media",
        "image",
        "document",
        "input_image",
        "input_file",
        "input_audio",
        "image_url",
        "computer_screenshot",
    }
)

# Separates a payload key from the number that keeps it distinct, when two
# keys redact to the same text.
KEY_COLLISION_SEPARATOR: Final[str] = "#"

# Fields that give a message its structure; their values are never redacted
# outside a tool result's payload.
FROZENSET_STRUCTURAL_KEYS: Final[frozenset[str]] = frozenset(
    {
        "role",
        "type",
        "id",
        "tool_use_id",
        "tool_call_id",
        "call_id",
        "toolUseId",
        "approval_request_id",
        "name",
        "status",
        "is_error",
        "cache_control",
        "signature",
        "thought_signature",
        "thoughtSignature",
        "mime_type",
        "mimeType",
        "media_type",
        "format",
    }
)

# Media payloads (base64 data, URLs to images or files), passed as given.
FROZENSET_MEDIA_KEYS: Final[frozenset[str]] = frozenset(
    {
        "source",
        "data",
        "bytes",
        "image_url",
        "inline_data",
        "inlineData",
        "file_data",
        "fileData",
        "input_audio",
        "image",
        "document",
        "video",
        "audio",
        "file",
    }
)

# A tool result's payload: Gemini's functionResponse.response, the
# Responses API's output, and Bedrock's toolResult json. Everything in it
# is redacted, keys included, except media parts.
FROZENSET_PAYLOAD_KEYS: Final[frozenset[str]] = frozenset(
    {"response", "output", "json"}
)


def is_caller_message(message: Any) -> bool:
    """
    True when the caller supplied this message: a user or tool message, or
    a Responses API tool-output item.

    Args:
        message: One history entry.

    Returns:
        Whether the message is redacted before it is sent.
    """
    if not isinstance(message, dict):
        # Early return: not a message this module reads.
        return False
    str_role: Any = message.get("role")
    if isinstance(str_role, str):
        # Early return by role.
        return str_role in FROZENSET_CALLER_ROLES
    str_type: Any = message.get("type")
    # Normal return by Responses item type.
    return isinstance(str_type, str) and (
        str_type in FROZENSET_CALLER_ITEM_TYPES
        or str_type.endswith(STR_CALL_OUTPUT_ITEM_SUFFIX)
    )


def _distinct_key(dict_out: dict[str, Any], str_key: str) -> str:
    """
    `str_key`, numbered when the object already holds it: two payload keys
    that redact to the same text both survive.
    """
    if str_key not in dict_out:
        # Early return: the key is free.
        return str_key
    int_count: int = 2
    while f"{str_key}{KEY_COLLISION_SEPARATOR}{int_count}" in dict_out:
        int_count += 1
    # Normal return with the first free numbered key.
    return f"{str_key}{KEY_COLLISION_SEPARATOR}{int_count}"


def _redacted(value: Any, redact: Callable[[str], str], bool_payload: bool) -> Any:
    """
    `value` with its strings redacted.

    Args:
        value: Part of a caller message.
        redact: The text redactor.
        bool_payload: True inside a tool result's payload, where every
            string is redacted whatever its key, and the keys too.

    Returns:
        A redacted copy; scalars other than strings are returned as given.
    """
    if isinstance(value, str):
        # Early return with the redacted text.
        return redact(value) if value else value
    if isinstance(value, list):
        # Early return with each item redacted.
        return [_redacted(item, redact, bool_payload) for item in value]
    if not isinstance(value, dict):
        # Early return: a number, bool, None, or bytes.
        return value
    if value.get("type") in FROZENSET_MEDIA_PART_TYPES:
        # Early return: an image, file, or screenshot redaction cannot read.
        return value
    dict_out: dict[str, Any] = {}
    for str_key, item in value.items():
        if bool_payload:
            str_out_key: Any = (
                _distinct_key(dict_out, redact(str_key))
                if isinstance(str_key, str) and str_key
                else str_key
            )
            dict_out[str_out_key] = _redacted(item, redact, True)
        elif str_key in FROZENSET_STRUCTURAL_KEYS or str_key in FROZENSET_MEDIA_KEYS:
            dict_out[str_key] = item
        else:
            dict_out[str_key] = _redacted(
                item, redact, str_key in FROZENSET_PAYLOAD_KEYS
            )
    # Normal return with the redacted object.
    return dict_out


def redact_caller_messages(
    messages: list[dict[str, Any]], redact: Callable[[str], str]
) -> list[dict[str, Any]]:
    """
    A copy of a conversation history with the caller's messages redacted.

    Args:
        messages: The history, in any engine's shape.
        redact: The text redactor, such as the PII middleware's
            process_input.

    Returns:
        The history with each caller message redacted; the model's turns
        are the same objects as in `messages`.
    """
    # Normal return with caller messages redacted and model turns as given.
    return [
        _redacted(message, redact, False) if is_caller_message(message) else message
        for message in messages
    ]
