# stream_usage_estimate.py

"""
Estimates the tokens of a stream whose caller stopped reading early.

OpenAI and Bedrock report a stream's tokens in its last event, and Claude
reports the output tokens there. A caller that stops before it never sees
them, yet the provider bills the request and whatever the model had written.
The estimate counts characters, so the call is recorded with a cost, marked as
an estimate, instead of none.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from .observability_runtime import (
    TOKEN_COUNT_SOURCE_ESTIMATED,
    AiApiCallResultSummaryModel,
)

# English text runs close to four characters a token on every provider here.
INT_CHARS_PER_TOKEN: int = 4
# Fields of a replayed turn the model does not read as text: labels, ids, and
# the sealed reasoning and signatures a provider hands back to itself.
FROZENSET_UNCOUNTED_KEYS: frozenset[str] = frozenset(
    {
        "cache_control",
        "call_id",
        "encrypted_content",
        "id",
        "mime_type",
        "media_type",
        "role",
        "signature",
        "status",
        "thoughtSignature",
        "thought_signature",
        "toolUseId",
        "tool_call_id",
        "tool_use_id",
        "type",
    }
)
# Blocks that hold a picture or a document. Their tokens do not follow from
# the length of their data, so they are left out.
FROZENSET_MEDIA_KEYS: frozenset[str] = frozenset(
    {
        "data",
        "file_data",
        "image_url",
        "inlineData",
        "inline_data",
        "redactedContent",
        "source",
    }
)
# A replayed image OpenAI generated: its base64 sits in the block's `result`.
STR_GENERATED_IMAGE_TYPE: str = "image_generation_call"


@dataclass(frozen=True)
class StreamCharCounts:
    """
    What a stream's estimate is made from.

    Attributes:
        int_request: Characters of text the request sent.
        int_received: Characters the model had written: text, thinking, and
            tool call input.
    """

    int_request: int
    int_received: int


def text_char_count(value: Any) -> int:
    """
    The characters of text inside a message, at any depth.

    Args:
        value: A message, a list of them, or any part of one. Attached
            pictures and documents, ids, and sealed reasoning count nothing.
    """
    if isinstance(value, str):
        # Early return with a piece of text.
        return len(value)
    if isinstance(value, Mapping):
        if value.get("type") == STR_GENERATED_IMAGE_TYPE:
            # Early return: a picture.
            return 0
        # Early return with the sum over the fields the model reads.
        return sum(
            text_char_count(item)
            for str_key, item in value.items()
            if str_key not in FROZENSET_UNCOUNTED_KEYS
            and str_key not in FROZENSET_MEDIA_KEYS
        )
    if isinstance(value, (list, tuple)):
        # Early return with the sum over the list.
        return sum(text_char_count(item) for item in value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        # Early return with a number, as it is written.
        return len(str(value))
    # Normal return: bytes, flags, and empty fields hold no text.
    return 0


def request_char_count(
    system_prompt: str | None, messages: Iterable[Any], tools: Iterable[Any]
) -> int:
    """
    The characters of text one conversation request sends.

    Args:
        system_prompt: The system prompt, if any.
        messages: The history, in the engine's own shape.
        tools: The caller's tools (AITool).
    """
    # Normal return with the prompt, the history, and each tool's definition.
    return (
        len(system_prompt or "")
        + text_char_count(list(messages))
        + sum(
            len(tool.name)
            + len(tool.description)
            + len(json.dumps(tool.input_schema, default=str))
            for tool in tools
        )
    )


def estimated_tokens(int_chars: int) -> int:
    """The tokens a number of characters comes to, rounded up."""
    # Normal return with the estimate.
    return math.ceil(int_chars / INT_CHARS_PER_TOKEN)


def estimate_missing_usage(
    summary: AiApiCallResultSummaryModel, counts: StreamCharCounts
) -> AiApiCallResultSummaryModel:
    """
    Fills the token counts a provider had not reported when the caller left.

    A count the provider did report stays as it is, with its source.

    Args:
        summary: The summary built from what arrived.
        counts: The characters sent and received.

    Returns:
        The summary with both counts, each labeled with its source; the same
        object when nothing was missing.
    """
    dict_changes: dict[str, Any] = {}
    if summary.provider_prompt_tokens is None:
        int_input: int = estimated_tokens(counts.int_request)
        dict_changes.update(
            input_token_count=int_input,
            input_token_count_source=TOKEN_COUNT_SOURCE_ESTIMATED,
            provider_prompt_tokens=int_input,
        )
    if summary.provider_completion_tokens is None:
        int_output: int = estimated_tokens(counts.int_received)
        dict_changes.update(
            output_token_count=int_output,
            output_token_count_source=TOKEN_COUNT_SOURCE_ESTIMATED,
            provider_completion_tokens=int_output,
        )
    if not dict_changes:
        # Early return: the provider reported both.
        return summary
    estimated: AiApiCallResultSummaryModel = replace(summary, **dict_changes)
    # Normal return with a total that agrees with the two counts.
    return replace(
        estimated,
        provider_total_tokens=(estimated.provider_prompt_tokens or 0)
        + (estimated.provider_completion_tokens or 0),
    )
