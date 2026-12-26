# claude_refusals.py

"""
Which requests Claude declined are billed. The Claude and Bedrock engines
share the rule, because Anthropic and AWS publish the same one.

A refusal reports its tokens whether or not it is billed, and no field says
which. The published rule reads it from when the refusal came and from its
category (both pages read 2026-12-26):

- https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback/pricing
- https://docs.aws.amazon.com/bedrock/latest/userguide/model-cards-anthropic.html
  ("Billing notes")
"""

from __future__ import annotations

from typing import Any

# The categories not billed when Claude declines before any output. Every
# other category is billed, so one added later is never recorded as free.
FROZENSET_UNBILLED_REFUSAL_CATEGORIES: frozenset[str] = frozenset(
    {"cyber", "cryptanalysis", "general_harms"}
)


def is_empty_text_block(block: Any) -> bool:
    """
    Whether a content block is text with nothing in it. A stream can open one
    and close it again before a refusal.

    Args:
        block: A Messages block (`type: "text"`, as an SDK object or a dict)
            or a Converse one (a dict whose only key is `text`).
    """
    if isinstance(block, dict):
        bool_text: bool = block.get("type") == "text" or set(block) == {"text"}
        # Early return for a dict block.
        return bool_text and not block.get("text") and not block.get("citations")
    # Normal return for an SDK block.
    return (
        getattr(block, "type", None) == "text"
        and not getattr(block, "text", None)
        and not getattr(block, "citations", None)
    )


def has_output(list_blocks: Any) -> bool:
    """
    Whether a response's content holds any output. Every block counts but an
    empty text block, so a kind this library does not know is never free.
    """
    # Normal return: False for no content at all.
    return any(not is_empty_text_block(block) for block in list_blocks or [])


def stream_event_has_output(event: Any) -> bool:
    """has_output for one Messages stream event, as its blocks arrive."""
    str_type: str = getattr(event, "type", "")
    if str_type == "content_block_start":
        # Early return: a text block opens empty; every other kind is output.
        return not is_empty_text_block(getattr(event, "content_block", None))
    if str_type == "content_block_delta":
        delta: Any = getattr(event, "delta", None)
        # Early return: every delta is output but a text delta with no text.
        return getattr(delta, "type", "") != "text_delta" or bool(
            getattr(delta, "text", "")
        )
    # Normal return: no other event brings content.
    return False


def is_unbilled_refusal(stop_details: Any, *, bool_had_output: bool) -> bool:
    """
    Whether the provider bills nothing for a request Claude declined.

    Args:
        stop_details: The refusal's `stop_details`, as an SDK object or a
            dict. None is a refusal with no category.
        bool_had_output: Whether Claude had started answering; see has_output.
            The output token count does not say so, since it can be above
            zero for an empty answer.

    Returns:
        True for a refusal before any output with no category, or in one the
        provider does not bill. False for every other refusal.
    """
    if bool_had_output:
        # Early return: a refusal partway through is billed in any category.
        return False
    category: Any = (
        stop_details.get("category")
        if isinstance(stop_details, dict)
        else getattr(stop_details, "category", None)
    )
    # Normal return: no category, or one the provider does not bill.
    return (
        not isinstance(category, str)
        or category in FROZENSET_UNBILLED_REFUSAL_CATEGORIES
    )
