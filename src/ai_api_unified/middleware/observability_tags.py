"""
Caller tags for one call or one block of calls, checked against one set of
rules.

`set_observability_context(tags=...)` sets tags for a whole request and drops
blank values without complaint. `observability_tags(...)` adds tags for the
calls made inside its block and rejects a tag that breaks the rules, so a
service that takes tags from its own clients (such as an HTTP API) can refuse
bad input with an error that names the key. `validate_observability_tags`
applies the same rules on their own.

Every tag reaches the log events the calls emit as a `tag_<name>` field,
cost events included, and the request's cost report. Tags are never sent to
a provider and are not part of the response cache key.
"""

from __future__ import annotations

import math
import re
from collections.abc import Collection, Iterator, Mapping
from contextlib import contextmanager
from contextvars import Token
from typing import Final

from ai_api_unified.middleware.observability_runtime import (
    ObservabilityContextModel,
    push_observability_tags,
    reset_observability_context,
)

MAX_OBSERVABILITY_TAGS: Final[int] = 20
MAX_OBSERVABILITY_TAG_KEY_LENGTH: Final[int] = 64
MAX_OBSERVABILITY_TAG_VALUE_LENGTH: Final[int] = 128
# Lowercase letters, digits, and underscores, so `tag_<name>` is a plain
# field name in every log backend.
OBSERVABILITY_TAG_KEY_PATTERN: Final[re.Pattern[str]] = re.compile(
    rf"[a-z0-9_]{{1,{MAX_OBSERVABILITY_TAG_KEY_LENGTH}}}"
)
# Control characters, including the newlines that would let a value forge a
# log line.
_CONTROL_CHARACTERS: Final[re.Pattern[str]] = re.compile(r"[\x00-\x1f\x7f]")
# Names the library sets itself, or emits as fields beside the tags. A caller
# tag with one of these names would be overwritten inside the library and
# contradict the value the cost report holds. A test checks that every tag
# the library sets is listed here; `tenant` and `purpose` are caller tags.
RESERVED_OBSERVABILITY_TAG_KEYS: Final[frozenset[str]] = frozenset(
    {
        "caller_id",
        "candidate_index",
        "classifier_role",
        "config_env",
        "config_id",
        "config_version",
        "guardrail_check",
        "guardrail_flags",
        "model_pin",
        "request_id",
        "route_id",
        "route_method",
        "route_tier",
        "router_role",
        "service",
        "session_id",
        "speech_session_id",
        "workflow_id",
    }
)

ObservabilityTagValue = str | int | float | bool


class AiObservabilityTagError(ValueError):
    """
    A caller tag broke the tag rules.

    Attributes:
        key: The offending tag name, or None when the tags as a whole are
            wrong (not a mapping, or too many).
    """

    def __init__(self, message: str, *, key: str | None = None) -> None:
        super().__init__(message)
        self.key: str | None = key


def _tag_value_text(str_key: str, value: object) -> str:
    """
    Turns one tag value into the text the log events carry.

    Args:
        str_key: The tag name, for the error message.
        value: The caller's value.

    Returns:
        The value as text: booleans as `true` or `false`, numbers in their
        plain form, strings trimmed.

    Raises:
        AiObservabilityTagError: The value is not a string, number, or
            boolean, is not finite, is blank, is too long, or holds a
            control character.
    """
    str_value: str
    if isinstance(value, bool):
        str_value = "true" if value else "false"
    elif isinstance(value, int):
        try:
            str_value = str(value)
        except ValueError as error:
            # Past Python's int-to-text digit limit: far over the length cap.
            raise AiObservabilityTagError(
                f"Tag {str_key!r} is longer than "
                f"{MAX_OBSERVABILITY_TAG_VALUE_LENGTH} characters.",
                key=str_key,
            ) from error
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise AiObservabilityTagError(
                f"Tag {str_key!r} must be a finite number.", key=str_key
            )
        str_value = repr(value)
    elif isinstance(value, str):
        str_value = value.strip()
    else:
        raise AiObservabilityTagError(
            f"Tag {str_key!r} must be a string, number, or boolean, "
            f"not {type(value).__name__}.",
            key=str_key,
        )
    if not str_value:
        raise AiObservabilityTagError(f"Tag {str_key!r} is blank.", key=str_key)
    if len(str_value) > MAX_OBSERVABILITY_TAG_VALUE_LENGTH:
        raise AiObservabilityTagError(
            f"Tag {str_key!r} is longer than "
            f"{MAX_OBSERVABILITY_TAG_VALUE_LENGTH} characters.",
            key=str_key,
        )
    if _CONTROL_CHARACTERS.search(str_value):
        raise AiObservabilityTagError(
            f"Tag {str_key!r} contains a control character.", key=str_key
        )
    # Normal return with the value as it will be logged.
    return str_value


def validate_observability_tags(
    tags: Mapping[str, object] | None,
    *,
    extra_reserved_keys: Collection[str] = (),
) -> dict[str, str]:
    """
    Checks caller tags and returns them as the text the log events carry.

    The rules: at most 20 tags; names of 1 to 64 lowercase letters, digits,
    or underscores, none of them a name the library sets itself
    (`RESERVED_OBSERVABILITY_TAG_KEYS`); values that are strings, numbers, or
    booleans, at most 128 characters as text, not blank, with no control
    characters. Nested objects and lists are refused.

    Args:
        tags: The caller's tags, or None for none.
        extra_reserved_keys: More names the caller may not use, such as the
            ones a service sets from its own headers.

    Returns:
        The tags with every value as text, in the caller's order. Empty when
        `tags` is None or empty.

    Raises:
        AiObservabilityTagError: A rule was broken; `key` names the tag when
            one tag is at fault.
    """
    if tags is None:
        # Early return: no tags is valid.
        return {}
    if not isinstance(tags, Mapping):
        raise AiObservabilityTagError(
            "Tags must be an object of names to values, " f"not {type(tags).__name__}."
        )
    if len(tags) > MAX_OBSERVABILITY_TAGS:
        raise AiObservabilityTagError(
            f"At most {MAX_OBSERVABILITY_TAGS} tags are allowed; got {len(tags)}."
        )
    frozenset_reserved: frozenset[str] = RESERVED_OBSERVABILITY_TAG_KEYS | frozenset(
        extra_reserved_keys
    )
    dict_tags: dict[str, str] = {}
    # Loop over the tags so the first broken rule is reported with its key.
    for key, value in tags.items():
        if not isinstance(key, str) or not OBSERVABILITY_TAG_KEY_PATTERN.fullmatch(key):
            str_key: str = str(key)[:MAX_OBSERVABILITY_TAG_KEY_LENGTH]
            raise AiObservabilityTagError(
                f"Tag name {str_key!r} must be 1 to "
                f"{MAX_OBSERVABILITY_TAG_KEY_LENGTH} lowercase letters, digits, "
                "or underscores.",
                key=str_key,
            )
        if key in frozenset_reserved:
            raise AiObservabilityTagError(
                f"Tag name {key!r} is reserved; the server sets it.", key=key
            )
        dict_tags[key] = _tag_value_text(key, value)
    # Normal return with the checked tags.
    return dict_tags


@contextmanager
def observability_tags(
    tags: Mapping[str, ObservabilityTagValue] | None,
) -> Iterator[dict[str, str]]:
    """
    Adds tags to every log event emitted by the calls made inside the block.

    The tags join the current observability context: a tag already set
    there with the same name is replaced for the block, and the previous
    context comes back when the block ends. Wrap one call to tag one call:

        with observability_tags({"feature": "summaries", "ab_bucket": "b"}):
            client.send_prompt(prompt)

    The block must stay open until the call finishes, including the whole
    of a streamed response.

    Args:
        tags: The tags to add, checked by `validate_observability_tags`.
            None or empty adds nothing.

    Yields:
        The tags as the log events carry them.

    Raises:
        AiObservabilityTagError: A tag broke the rules; nothing was added.
    """
    dict_tags: dict[str, str] = validate_observability_tags(tags)
    if not dict_tags:
        # Early yield: nothing to add, so the context is left as it is.
        yield dict_tags
        return
    token: Token[ObservabilityContextModel] = push_observability_tags(dict_tags)
    try:
        yield dict_tags
    finally:
        reset_observability_context(token)
