"""
Describes exceptions in logs without their message text.

A provider error, a response validation error, or a redaction failure can
quote the prompt, the response, or the text being redacted. Log exporters send
the message, and the traceback when `exc_info` is set, off the host. Log calls
on those paths record this description instead and leave `exc_info` unset. The
exception itself still reaches the caller unchanged wherever it is raised.
"""

from __future__ import annotations

import re
from pathlib import PurePath
from types import TracebackType
from typing import Any

# Provider codes and request ids are short tokens. Anything else, such as a
# sentence, could quote request content and is left out.
PATTERN_SAFE_TOKEN: re.Pattern[str] = re.compile(r"[A-Za-z0-9_.\-]{1,64}")
MIN_HTTP_STATUS: int = 100
MAX_HTTP_STATUS: int = 599


def _read_attribute(source: Any, str_name: str) -> Any:
    """
    Reads one attribute, treating a property that raises as missing.

    Args:
        source: Object to read from.
        str_name: Attribute name.

    Returns:
        The attribute value, or None when it is missing or cannot be read.
    """
    try:
        # Normal return with the attribute value or None.
        return getattr(source, str_name, None)
    except Exception:
        # Early return: some SDK properties raise when no response is attached.
        return None


def _safe_status(value: Any) -> int | None:
    """
    Returns an HTTP status code, or None for any other value.

    Args:
        value: Candidate status value.

    Returns:
        The status as a plain int when it is in the HTTP range.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        # Early return: not a numeric status.
        return None
    int_status: int = int(value)
    # Normal return with an in-range status only.
    return int_status if MIN_HTTP_STATUS <= int_status <= MAX_HTTP_STATUS else None


def _safe_token(value: Any) -> str | None:
    """
    Returns a short identifier token, or None for any other value.

    Args:
        value: Candidate code or request id.

    Returns:
        The value when it is a string made only of identifier characters.
    """
    if isinstance(value, str) and PATTERN_SAFE_TOKEN.fullmatch(value):
        # Normal return with a token that cannot hold a sentence.
        return value
    # Early return: missing, or could hold free text.
    return None


def _raise_location(exception: BaseException) -> str | None:
    """
    Returns `file.py:line` for the frame that raised, never source text.

    Args:
        exception: Exception whose traceback is read.

    Returns:
        File name and line number, or None when there is no traceback.
    """
    traceback: TracebackType | None = exception.__traceback__
    if traceback is None:
        # Early return: the exception was never raised.
        return None
    # Loop to the innermost frame, where the exception was raised.
    while traceback.tb_next is not None:
        traceback = traceback.tb_next
    str_file: str = PurePath(traceback.tb_frame.f_code.co_filename).name
    # Normal return with the location of the raise.
    return f"{str_file}:{traceback.tb_lineno}"


def describe_exception(exception: BaseException) -> str:
    """
    Describes an exception for a log line without its message.

    Args:
        exception: Exception to describe.

    Returns:
        The class name, then whichever of these are available: HTTP status,
        provider error code, provider request id, and raise location. For
        example `BadRequestError status=400 code=invalid_value at=_base.py:99`.
    """
    response: Any = _read_attribute(exception, "response")
    dict_error: Any = response.get("Error") if isinstance(response, dict) else None
    raw_code: Any = _read_attribute(exception, "code")

    int_status: int | None = None
    # Loop over where the SDKs keep a status: OpenAI and Anthropic, httpx,
    # then Google, whose `code` is the HTTP status.
    for candidate in (
        _read_attribute(exception, "status_code"),
        _read_attribute(response, "status_code"),
        raw_code,
    ):
        int_status = _safe_status(candidate)
        if int_status is not None:
            break

    str_code: str | None = None
    # Loop over where the SDKs keep a code: OpenAI, botocore, then Google.
    for candidate in (
        raw_code,
        dict_error.get("Code") if isinstance(dict_error, dict) else None,
        _read_attribute(exception, "status"),
    ):
        str_code = _safe_token(candidate)
        if str_code is not None:
            break

    list_parts: list[str] = [type(exception).__name__]
    # Loop over the optional details so only those present are written.
    for str_label, detail in (
        ("status", int_status),
        ("code", str_code),
        ("request_id", _safe_token(_read_attribute(exception, "request_id"))),
        ("at", _raise_location(exception)),
    ):
        if detail is not None:
            list_parts.append(f"{str_label}={detail}")
    # Normal return with the message-free description.
    return " ".join(list_parts)
