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


def is_unbilled_refusal(stop_details: Any, *, bool_had_output: bool) -> bool:
    """
    Whether the provider bills nothing for a request Claude declined.

    Args:
        stop_details: The refusal's `stop_details`, as an SDK object or a
            dict. None is a refusal with no category.
        bool_had_output: Whether Claude had started answering. The response's
            content says so: it is empty on a refusal before any output. The
            output token count does not, since it can be above zero for an
            empty answer.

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
