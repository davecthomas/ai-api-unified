# conversation_redaction.py
"""
PII redaction for conversation history: the caller's messages, in any
engine's shape.

A conversation sends the whole history on every turn. Each message the
caller supplies is redacted before it reaches a provider: user, system,
and developer messages, tool results in each engine's shape (Claude tool_result blocks, OpenAI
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
same text are numbered (`<PERSON>`, `<PERSON>#2`). Text files (neutral
media parts, Claude text documents, OpenAI data-URL files, Bedrock text
documents) are decoded, redacted with their names, and encoded again.
A user, system, or developer message's `name` (the speaker) is redacted
into the characters providers accept in it; a tool message's `name` stays.
Images, PDFs, audio, and screenshots keep their bytes wherever they sit,
and their titles, contexts, and file names are redacted; a Bedrock
document's name is redacted into the characters Bedrock accepts. Fields
this module does not know are redacted, so a new shape fails toward
redaction.

The caller's list is never changed: a redacted copy is returned.
"""

from __future__ import annotations

import base64
import binascii
import re
from collections.abc import Callable
from typing import Any, Final

from ai_api_unified.conversation_media import NEUTRAL_PART_MEDIA, is_text_mime
from ai_api_unified.middleware.guardrails import (
    ITEM_MCP_APPROVAL_RESPONSE,
    ITEM_TOOL_SEARCH_OUTPUT,
    STR_CALL_OUTPUT_ITEM_SUFFIX,
)

# Roles whose messages the caller supplies.
FROZENSET_CALLER_ROLES: Final[frozenset[str]] = frozenset(
    {"user", "tool", "function", "system", "developer"}
)

# Roles whose `name` names a speaker, a person maybe; a tool or function
# message's `name` names the tool and stays.
FROZENSET_SPEAKER_ROLES: Final[frozenset[str]] = frozenset(
    {"user", "system", "developer"}
)

# Characters OpenAI accepts in a speaker's name; a redacted name keeps only
# these, so "[REDACTED:NAME]" becomes "REDACTED_NAME".
RE_SPEAKER_NAME_DISALLOWED: Final[re.Pattern[str]] = re.compile(r"[^A-Za-z0-9_-]+")

# Characters Bedrock accepts in a document name (letters, digits, single
# spaces, hyphens, parentheses, square brackets); a redacted name keeps only
# these, so "[REDACTED:NAME] resume" becomes "[REDACTED NAME] resume".
RE_BEDROCK_NAME_DISALLOWED: Final[re.Pattern[str]] = re.compile(
    r"[^A-Za-z0-9\s\-()\[\]]+"
)
BEDROCK_DOCUMENT_NAME_FALLBACK: Final[str] = "document"

# The text a media part carries beside its bytes: a title, a context note,
# a file name.
TUPLE_MEDIA_TEXT_FIELDS: Final[tuple[str, ...]] = ("title", "context", "filename")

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

# Bedrock document formats whose bytes are text.
FROZENSET_BEDROCK_TEXT_FORMATS: Final[frozenset[str]] = frozenset(
    {"txt", "csv", "md", "html"}
)

# Claude's text document source, and an OpenAI file's data-URL prefix.
CLAUDE_TEXT_SOURCE: Final[str] = "text"
DATA_URL_PREFIX: Final[str] = "data:"
DATA_URL_BASE64_MARKER: Final[str] = ";base64,"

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
    True when the caller supplied this message: a user, system, developer,
    or tool message, or a Responses API tool-output item.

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


def _redacted_base64_text(str_data: str, redact: Callable[[str], str]) -> str | None:
    """
    Base64 text redacted and re-encoded, or None when it is not base64 of
    UTF-8 text (the engine refuses such a part before it sends it).
    """
    try:
        data: bytes = base64.b64decode("".join(str_data.split()), validate=True)
        str_text: str = data.decode("utf-8")
    except (binascii.Error, ValueError):
        # Early return: not readable as text.
        return None
    # Normal return with the redacted text, encoded again.
    return base64.b64encode(redact(str_text).encode("utf-8")).decode("ascii")


def _redacted_data_url(str_url: str, redact: Callable[[str], str]) -> str | None:
    """A text file's base64 data URL with its text redacted, or None."""
    if not str_url.startswith(DATA_URL_PREFIX) or DATA_URL_BASE64_MARKER not in str_url:
        # Early return: not a base64 data URL.
        return None
    str_head, str_data = str_url.split(DATA_URL_BASE64_MARKER, 1)
    if not is_text_mime(str_head[len(DATA_URL_PREFIX) :]):
        # Early return: an image or PDF.
        return None
    str_redacted: str | None = _redacted_base64_text(str_data, redact)
    # Normal return with the redacted URL, or None when unreadable.
    return (
        None
        if str_redacted is None
        else f"{str_head}{DATA_URL_BASE64_MARKER}{str_redacted}"
    )


def _redacted_names(
    dict_file: dict[str, Any], redact: Callable[[str], str], *keys: str
) -> dict[str, Any]:
    """`dict_file` with the named string fields (file names, titles) redacted."""
    dict_out: dict[str, Any] = dict(dict_file)
    for str_key in keys:
        if isinstance(dict_out.get(str_key), str) and dict_out[str_key]:
            dict_out[str_key] = redact(dict_out[str_key])
    # Normal return with the copy.
    return dict_out


def _redacted_speaker_name(str_name: str, redact: Callable[[str], str]) -> str | None:
    """
    A speaker's name, redacted into the characters providers accept, or None
    when nothing is left of it (the caller then drops the field).
    """
    str_redacted: str = redact(str_name)
    if str_redacted == str_name:
        # Early return: no PII found.
        return str_name
    str_safe: str = RE_SPEAKER_NAME_DISALLOWED.sub("_", str_redacted).strip("_")
    # Normal return with the safe name, or None.
    return str_safe or None


def _redacted_bedrock_name(str_name: str, redact: Callable[[str], str]) -> str:
    """A Bedrock document name, redacted into the characters Bedrock accepts."""
    str_redacted: str = redact(str_name)
    if str_redacted == str_name:
        # Early return: no PII found.
        return str_name
    str_safe: str = RE_BEDROCK_NAME_DISALLOWED.sub(
        " ", str_redacted.replace("<", "[").replace(">", "]").replace("_", " ")
    )
    str_safe = " ".join(str_safe.split())
    # Normal return with the safe name, never empty.
    return str_safe or BEDROCK_DOCUMENT_NAME_FALLBACK


def _redacted_text_file(
    value: dict[str, Any], redact: Callable[[str], str]
) -> dict[str, Any] | None:
    """
    A text file part with its text and name redacted, or None when `value`
    is not one. Covers the library's neutral media part, Claude's text
    document, and OpenAI's data-URL file (`input_file`, or Chat's `file`).
    """
    str_type: Any = value.get("type")
    if str_type == NEUTRAL_PART_MEDIA and is_text_mime(value.get("mime_type")):
        dict_out: dict[str, Any] = _redacted_names(value, redact, "filename")
        if isinstance(value.get("data"), str):
            str_data: str | None = _redacted_base64_text(value["data"], redact)
            if str_data is not None:
                dict_out["data"] = str_data
        # Early return with the redacted neutral text file.
        return dict_out
    source: Any = value.get("source")
    if (
        str_type == "document"
        and isinstance(source, dict)
        and source.get("type") == CLAUDE_TEXT_SOURCE
    ):
        dict_out = _redacted_names(value, redact, "title", "context")
        dict_out["source"] = _redacted_names(source, redact, "data")
        # Early return with the redacted Claude text document.
        return dict_out
    if str_type == "input_file" and isinstance(value.get("file_data"), str):
        str_url: str | None = _redacted_data_url(value["file_data"], redact)
        if str_url is None:
            # Early return: an image or PDF file, passed as given.
            return None
        dict_out = _redacted_names(value, redact, "filename")
        dict_out["file_data"] = str_url
        # Early return with the redacted OpenAI Responses text file.
        return dict_out
    # Normal return: not a text file part.
    return None


def _redacted_keyed_file(
    str_key: str, item: Any, redact: Callable[[str], str]
) -> dict[str, Any] | None:
    """
    A text file held under a media key, redacted: Bedrock's `document` with
    text bytes, or Chat Completions' `file` with a text data URL. None when
    the item is not a text file, so it passes as given.
    """
    if not isinstance(item, dict):
        # Early return: not a file object.
        return None
    if str_key == "file" and isinstance(item.get("file_data"), str):
        dict_out: dict[str, Any] = _redacted_names(item, redact, "filename")
        str_url: str | None = _redacted_data_url(item["file_data"], redact)
        if str_url is not None:
            dict_out["file_data"] = str_url
        # Early return with the Chat Completions file: its name redacted, and
        # its text too when it is a text file.
        return dict_out
    source: Any = item.get("source")
    if str_key == "document" and isinstance(item.get("name"), str):
        # A Bedrock document of any format: its name is redacted into the
        # characters Bedrock accepts, then a text document's bytes below.
        item = {**item, "name": _redacted_bedrock_name(item["name"], redact)}
    if (
        str_key == "document"
        and str(item.get("format") or "").lower() in FROZENSET_BEDROCK_TEXT_FORMATS
        and isinstance(source, dict)
    ):
        dict_source: dict[str, Any] = dict(source)
        if isinstance(source.get("bytes"), (bytes, bytearray)):
            try:
                str_text: str = bytes(source["bytes"]).decode("utf-8")
            except UnicodeDecodeError:
                # Early return: not UTF-8; Bedrock reads it as given.
                return None
            dict_source["bytes"] = redact(str_text).encode("utf-8")
        if isinstance(source.get("text"), str):
            dict_source["text"] = redact(source["text"])
        # Early return with the redacted Bedrock text document.
        return {**item, "source": dict_source}
    if str_key == "document" and isinstance(item.get("name"), str):
        # Early return with a Bedrock PDF or other binary document, its name
        # redacted and its bytes as given.
        return item
    # Normal return: not a file this module reads.
    return None


def redact_payload(value: Any, redact: Callable[[str], str]) -> Any:
    """
    `value` redacted as a tool result's payload: every string, and every
    key, with keys that redact to the same text numbered (`<PERSON>#2`).

    Args:
        value: A tool's input or output, as JSON-like data.
        redact: The text redactor.

    Returns:
        A redacted copy; scalars other than strings are returned as given.
    """
    # Normal return with the payload redacted in full.
    return _redacted(value, redact, True)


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
    dict_text_file: dict[str, Any] | None = _redacted_text_file(value, redact)
    if dict_text_file is not None:
        # Early return: a text file, its text and name redacted.
        return dict_text_file
    if value.get("type") in FROZENSET_MEDIA_PART_TYPES:
        # Early return: an image, file, or screenshot, its bytes as given and
        # its title, context, and file name redacted.
        return _redacted_names(value, redact, *TUPLE_MEDIA_TEXT_FIELDS)
    dict_out: dict[str, Any] = {}
    for str_key, item in value.items():
        if bool_payload:
            str_out_key: Any = (
                _distinct_key(dict_out, redact(str_key))
                if isinstance(str_key, str) and str_key
                else str_key
            )
            dict_out[str_out_key] = _redacted(item, redact, True)
        elif str_key in FROZENSET_MEDIA_KEYS:
            dict_keyed: dict[str, Any] | None = _redacted_keyed_file(
                str_key, item, redact
            )
            dict_out[str_key] = item if dict_keyed is None else dict_keyed
        elif str_key in FROZENSET_STRUCTURAL_KEYS:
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
        (
            _redacted_caller_message(message, redact)
            if is_caller_message(message)
            else message
        )
        for message in messages
    ]


def _redacted_caller_message(
    message: dict[str, Any], redact: Callable[[str], str]
) -> dict[str, Any]:
    """One caller message redacted, its speaker's name included."""
    dict_out: dict[str, Any] = _redacted(message, redact, False)
    str_name: Any = message.get("name")
    if message.get("role") in FROZENSET_SPEAKER_ROLES and isinstance(str_name, str):
        str_safe: str | None = _redacted_speaker_name(str_name, redact)
        if str_safe is None:
            dict_out.pop("name", None)
        else:
            dict_out["name"] = str_safe
    # Normal return with the redacted message.
    return dict_out
