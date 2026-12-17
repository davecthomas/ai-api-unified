# conversation_replay.py
"""
A conversation turn packed into one opaque string, for callers that keep no
state between calls.

`send_conversation` needs each earlier assistant turn back in the shape of the
engine that produced it (Claude content blocks, an OpenAI message, Gemini
parts). A caller that holds history in its own format, such as an ADK session
or an HTTP client, cannot store that shape itself. It stores this token
instead and hands it back with the next call, where it is unpacked into the
engine's messages.

A token is a version, a dot, and base64 of compact JSON holding the messages
the serving engine's `extend_messages_with_turn` appends for the turn. It is
not signed or encrypted: it holds the caller's own conversation, and a
decoded token is still only history sent to a model.

- `v2` is plain JSON, the encoding ai-api-unified-http's conversation tokens
  use. A turn whose messages are all JSON values is written as v2.
- `v3` is written when a message holds bytes, such as Bedrock's encrypted
  reasoning (`reasoningContent.redactedContent`). A bytes value becomes the
  one-key object `{"__bytes__": "<standard base64>"}`. A one-key object the
  messages themselves hold under `__bytes__` or `__literal__` is wrapped as
  `{"__literal__": {...}}`, so it reads back unchanged. v2 tokens are read
  as plain JSON, as before.
"""

from __future__ import annotations

import base64
import binascii
import json
import logging
from typing import Any, Final

from .ai_base import AIBaseCompletions, AITurnResult
from .ai_provider_exceptions import AiProviderCapabilityUnsupportedError

_LOGGER: logging.Logger = logging.getLogger(__name__)

# Plain JSON, shared with ai-api-unified-http.
REPLAY_TOKEN_VERSION: Final[str] = "v2"
# JSON with tagged bytes.
REPLAY_TOKEN_VERSION_TAGGED: Final[str] = "v3"
_SEPARATOR: Final[str] = "."

# The one key of a v3 object that stands for a bytes value.
BYTES_KEY: Final[str] = "__bytes__"
# The one key of a v3 object that holds a message object as it was.
LITERAL_KEY: Final[str] = "__literal__"
_FROZENSET_TAG_KEYS: Final[frozenset[str]] = frozenset({BYTES_KEY, LITERAL_KEY})


class AIConversationReplayError(ValueError):
    """Raised when a replay token is malformed, has an unknown version, or
    holds a value JSON cannot carry."""


def _holds_bytes(value: Any) -> bool:
    """True when a bytes value sits anywhere inside `value`."""
    if isinstance(value, (bytes, bytearray)):
        # Early return: this is bytes.
        return True
    if isinstance(value, dict):
        # Early return: any member holds bytes.
        return any(_holds_bytes(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        # Early return: any item holds bytes.
        return any(_holds_bytes(item) for item in value)
    # Normal return: a scalar.
    return False


def _tagged(value: Any) -> Any:
    """`value` in the v3 form: bytes tagged, look-alike objects wrapped."""
    if isinstance(value, (bytes, bytearray)):
        # Early return with the tagged bytes.
        return {BYTES_KEY: base64.b64encode(bytes(value)).decode("ascii")}
    if isinstance(value, dict):
        dict_walked: dict[str, Any] = {
            str_key: _tagged(item) for str_key, item in value.items()
        }
        if len(dict_walked) == 1 and set(dict_walked) <= _FROZENSET_TAG_KEYS:
            # Early return: an object that would read as a tag, kept as is.
            return {LITERAL_KEY: dict_walked}
        # Early return with the walked object.
        return dict_walked
    if isinstance(value, (list, tuple)):
        # Early return with the walked list.
        return [_tagged(item) for item in value]
    # Normal return: a scalar.
    return value


def _untagged(value: Any) -> Any:
    """The inverse of `_tagged`."""
    if isinstance(value, dict):
        if len(value) == 1 and isinstance(value.get(BYTES_KEY), str):
            # Early return with the original bytes.
            return base64.b64decode(value[BYTES_KEY], validate=True)
        if len(value) == 1 and isinstance(value.get(LITERAL_KEY), dict):
            # Early return with the wrapped object, its members read as v3.
            return {
                str_key: _untagged(item) for str_key, item in value[LITERAL_KEY].items()
            }
        # Early return with the walked object.
        return {str_key: _untagged(item) for str_key, item in value.items()}
    if isinstance(value, list):
        # Early return with the walked list.
        return [_untagged(item) for item in value]
    # Normal return: a scalar.
    return value


def encode_turn_messages(messages: list[dict[str, Any]]) -> str | None:
    """
    Packs a turn's engine-shaped messages into a replay token.

    Args:
        messages: What the serving engine's `extend_messages_with_turn`
            appended to an empty history for the turn.

    Returns:
        The token: v2 for plain JSON, v3 when the messages hold bytes. None
        when the turn produced no messages.

    Raises:
        AIConversationReplayError: When a message holds a value that is
            neither JSON nor bytes.
    """
    if not messages:
        # Early return: nothing to replay.
        return None
    bool_tagged: bool = _holds_bytes(messages)
    str_version: str = (
        REPLAY_TOKEN_VERSION_TAGGED if bool_tagged else REPLAY_TOKEN_VERSION
    )
    try:
        bytes_payload: bytes = json.dumps(
            {"messages": _tagged(messages) if bool_tagged else messages},
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as e:
        raise AIConversationReplayError(
            f"Conversation replay cannot encode this turn: {e}."
        ) from e
    str_body: str = base64.urlsafe_b64encode(bytes_payload).decode("ascii")
    # Normal return with the versioned token.
    return f"{str_version}{_SEPARATOR}{str_body}"


def decode_turn_messages(token: str) -> list[dict[str, Any]]:
    """
    Unpacks a replay token into the engine-shaped messages it carries.

    Args:
        token: A token from `encode_turn_messages`, or an ai-api-unified-http
            v2 conversation token's messages.

    Returns:
        The turn's messages, ready to splice into the history.

    Raises:
        AIConversationReplayError: When the token is malformed or has a
            version this library does not read.
    """
    str_version, str_separator, str_body = token.partition(_SEPARATOR)
    if not str_separator or str_version not in (
        REPLAY_TOKEN_VERSION,
        REPLAY_TOKEN_VERSION_TAGGED,
    ):
        raise AIConversationReplayError(
            f"Conversation replay token has version {str_version!r}; this "
            f"library reads {REPLAY_TOKEN_VERSION!r} and "
            f"{REPLAY_TOKEN_VERSION_TAGGED!r}."
        )
    try:
        object_decoded: Any = json.loads(
            base64.urlsafe_b64decode(str_body.encode("ascii")).decode("utf-8")
        )
        if str_version == REPLAY_TOKEN_VERSION_TAGGED:
            object_decoded = _untagged(object_decoded)
    except (binascii.Error, UnicodeError, json.JSONDecodeError, ValueError) as e:
        raise AIConversationReplayError(
            f"Conversation replay token could not be decoded: {e}."
        ) from e
    list_messages: Any = (
        object_decoded.get("messages") if isinstance(object_decoded, dict) else None
    )
    if not isinstance(list_messages, list) or not all(
        isinstance(message, dict) for message in list_messages
    ):
        raise AIConversationReplayError(
            "Conversation replay token does not carry a list of messages."
        )
    # Normal return with the engine-shaped messages.
    return list_messages


def turn_replay_token(client: AIBaseCompletions, turn: AITurnResult) -> str | None:
    """
    Packs one turn into a replay token, in the shape of the engine that
    served it.

    A fallback chain or router hands the turn to the engine its route stamp
    names, so the token replays to that engine.

    Args:
        client: The client that ran the turn.
        turn: The turn send_conversation returned.

    Returns:
        The token, or None when the turn has nothing to replay, the model
        takes no tool-use conversations, or the turn holds a value the token
        cannot carry (logged; the caller then sends the turn as text).
    """
    try:
        list_messages: list[dict[str, Any]] = client.extend_messages_with_turn([], turn)
    except AiProviderCapabilityUnsupportedError:
        # Early return: a model without tool use has no turn shape to keep.
        return None
    try:
        # Normal return with the packed turn, or None for an empty one.
        return encode_turn_messages(list_messages)
    except AIConversationReplayError as e:
        _LOGGER.warning("No replay token for this turn: %s", e)
        # Early return: the turn is replayed as text instead.
        return None
