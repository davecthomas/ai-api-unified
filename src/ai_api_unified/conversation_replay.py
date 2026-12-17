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

The token is `v2.` followed by base64 of compact JSON holding the messages
the serving engine's `extend_messages_with_turn` appends for the turn. It is
the same encoding ai-api-unified-http's conversation tokens use. It is not
signed or encrypted: it holds the caller's own conversation, and a decoded
token is still only history sent to a model.
"""

from __future__ import annotations

import base64
import binascii
import json
from typing import Any, Final

from .ai_base import AIBaseCompletions, AITurnResult
from .ai_provider_exceptions import AiProviderCapabilityUnsupportedError

# Bumped when the encoding changes.
REPLAY_TOKEN_VERSION: Final[str] = "v2"
_SEPARATOR: Final[str] = "."


class AIConversationReplayError(ValueError):
    """Raised when a replay token is malformed or has an unknown version."""


def encode_turn_messages(messages: list[dict[str, Any]]) -> str | None:
    """
    Packs a turn's engine-shaped messages into a replay token.

    Args:
        messages: What the serving engine's `extend_messages_with_turn`
            appended to an empty history for the turn.

    Returns:
        The token, or None when the turn produced no messages.
    """
    if not messages:
        # Early return: nothing to replay.
        return None
    bytes_payload: bytes = json.dumps(
        {"messages": messages}, separators=(",", ":"), default=str
    ).encode("utf-8")
    str_body: str = base64.urlsafe_b64encode(bytes_payload).decode("ascii")
    # Normal return with the versioned token.
    return f"{REPLAY_TOKEN_VERSION}{_SEPARATOR}{str_body}"


def decode_turn_messages(token: str) -> list[dict[str, Any]]:
    """
    Unpacks a replay token into the engine-shaped messages it carries.

    Args:
        token: A token from `encode_turn_messages`.

    Returns:
        The turn's messages, ready to splice into the history.

    Raises:
        AIConversationReplayError: When the token is malformed or has a
            version this library does not read.
    """
    str_version, str_separator, str_body = token.partition(_SEPARATOR)
    if not str_separator or str_version != REPLAY_TOKEN_VERSION:
        raise AIConversationReplayError(
            f"Conversation replay token has version {str_version!r}; this "
            f"library reads {REPLAY_TOKEN_VERSION!r}."
        )
    try:
        object_decoded: Any = json.loads(
            base64.urlsafe_b64decode(str_body.encode("ascii")).decode("utf-8")
        )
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
        The token, or None when the turn has nothing to replay or the model
        takes no tool-use conversations.
    """
    try:
        list_messages: list[dict[str, Any]] = client.extend_messages_with_turn([], turn)
    except AiProviderCapabilityUnsupportedError:
        # Early return: a model without tool use has no turn shape to keep.
        return None
    # Normal return with the packed turn, or None for an empty one.
    return encode_turn_messages(list_messages)
