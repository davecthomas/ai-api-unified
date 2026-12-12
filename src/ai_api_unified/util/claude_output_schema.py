"""
JSON Schema rewriting for Claude's structured output.

Claude's structured output compiles the schema into a grammar and answers
400 for keywords the grammar cannot express, such as `maxItems` or
`minimum`. The helpers here move those keywords into the node's
`description`, where the model still reads them, so a schema written for
another provider works on Claude unchanged.

The keyword list was checked against the Messages API on 2026-12-12 with
Claude Haiku 5.5 and Claude Haiku 4.5. Bedrock's differs by the string
lengths, per
https://docs.aws.amazon.com/bedrock/latest/userguide/structured-output.html
"""

from __future__ import annotations

import copy
import json
from typing import Any

# Keywords Claude rejects at any value. Each one only narrows what the node
# allows, so moving it out of the grammar never forbids a valid answer.
FROZENSET_UNSUPPORTED_KEYWORDS: frozenset[str] = frozenset(
    {
        # Numbers
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        # Arrays
        "maxItems",
        "uniqueItems",
        "contains",
        "minContains",
        "maxContains",
        # Objects
        "minProperties",
        "maxProperties",
        "propertyNames",
        # Any type
        "not",
        "discriminator",
        # Only beside an `anyOf`; on its own it has become one by then.
        "oneOf",
    }
)

# Accepted by the Messages API and rejected by Bedrock.
FROZENSET_STRING_LENGTH_KEYWORDS: frozenset[str] = frozenset({"minLength", "maxLength"})

# The only `minItems` values Claude accepts.
TUPLE_SUPPORTED_MIN_ITEMS: tuple[int, ...] = (0, 1)

# String formats Claude accepts, as the Anthropic SDK lists them.
FROZENSET_SUPPORTED_STRING_FORMATS: frozenset[str] = frozenset(
    {
        "date-time",
        "time",
        "date",
        "duration",
        "email",
        "hostname",
        "uri",
        "ipv4",
        "ipv6",
        "uuid",
    }
)


def build_claude_output_schema(
    schema: dict[str, Any], *, bool_string_lengths: bool = True
) -> dict[str, Any]:
    """
    Copies a JSON Schema into the form Claude's structured output accepts.

    Every object node gets `additionalProperties: false`, which Claude
    requires, unless the caller set it. Keywords Claude rejects move into
    the node's `description`. `oneOf` becomes `anyOf`, or moves too when the
    node already has an `anyOf`. Claude reads the
    moved constraints but is not held to them: a `response_model` still
    enforces them when the answer is parsed, and a caller who passes a raw
    schema checks the answer.

    Keywords whose removal would forbid valid answers stay in place, so
    Claude's 400 reaches the caller: `patternProperties`, an open
    `additionalProperties`, and `prefixItems` beside `items`.

    Args:
        schema: The schema to rewrite; it is not modified.
        bool_string_lengths: Whether the API takes `minLength` and
            `maxLength`. The Messages API does; Bedrock does not.

    Returns:
        A new schema.
    """
    dict_schema: dict[str, Any] = copy.deepcopy(schema)
    _rewrite_node(
        dict_schema,
        (
            FROZENSET_UNSUPPORTED_KEYWORDS
            if bool_string_lengths
            else FROZENSET_UNSUPPORTED_KEYWORDS | FROZENSET_STRING_LENGTH_KEYWORDS
        ),
    )
    # Normal return with the rewritten copy.
    return dict_schema


def _rewrite_node(node: Any, frozenset_rejected: frozenset[str]) -> None:
    """Rewrites one schema node and its child schemas in place."""
    if not isinstance(node, dict):
        # Early return: a boolean schema or an absent keyword.
        return None
    if _allows_type(node, "object"):
        node.setdefault("additionalProperties", False)
    if isinstance(node.get("oneOf"), list) and "anyOf" not in node:
        node["anyOf"] = node.pop("oneOf")
    _move_unsupported_keywords(node, frozenset_rejected)
    # Recurse only through schema-bearing keywords, so a property that is
    # named after a keyword ("minimum", "properties") is never mistaken for
    # one. "properties" and "$defs" hold name -> schema mappings; the rest
    # hold one schema or a list of them.
    for mapping_key in ("properties", "$defs", "definitions", "patternProperties"):
        mapping: Any = node.get(mapping_key)
        if isinstance(mapping, dict):
            for child_schema in mapping.values():
                _rewrite_node(child_schema, frozenset_rejected)
    for schema_key in ("items", "additionalProperties"):
        _rewrite_node(node.get(schema_key), frozenset_rejected)
    for list_key in ("anyOf", "allOf", "prefixItems"):
        list_schemas: Any = node.get(list_key)
        if isinstance(list_schemas, list):
            for child_schema in list_schemas:
                _rewrite_node(child_schema, frozenset_rejected)
    # Normal return after rewriting the node and its children.
    return None


def _allows_type(node: dict[str, Any], str_type: str) -> bool:
    """Whether the node's `type` is, or its list of types includes, a type."""
    object_type: Any = node.get("type")
    # Normal return for either spelling, such as ["string", "null"].
    return object_type == str_type or (
        isinstance(object_type, list) and str_type in object_type
    )


def _move_unsupported_keywords(
    node: dict[str, Any], frozenset_rejected: frozenset[str]
) -> None:
    """Moves the keywords Claude rejects into the node's description."""
    list_moved: list[str] = [
        f"{str_key}: {json.dumps(node.pop(str_key), ensure_ascii=False)}"
        for str_key in list(node)
        if _is_unsupported(node, str_key, frozenset_rejected)
    ]
    if not list_moved:
        # Early return: Claude accepts the node as it is.
        return None
    str_constraints: str = "{" + ", ".join(list_moved) + "}"
    str_description: str = str(node.get("description") or "")
    node["description"] = (
        f"{str_description}\n\n{str_constraints}"
        if str_description
        else str_constraints
    )
    # Normal return with the constraints in the description.
    return None


def _is_unsupported(
    node: dict[str, Any], str_key: str, frozenset_rejected: frozenset[str]
) -> bool:
    """Whether Claude rejects this keyword on this node."""
    if str_key == "minItems":
        # Early return: only two values are accepted.
        return node[str_key] not in TUPLE_SUPPORTED_MIN_ITEMS
    if str_key == "prefixItems":
        # Early return: beside `items`, which covers the elements after the
        # prefix, removing it would hold the prefix to the wrong schema.
        return "items" not in node
    if str_key == "format":
        # Early return: the format list applies to strings.
        return (
            _allows_type(node, "string")
            and node[str_key] not in FROZENSET_SUPPORTED_STRING_FORMATS
        )
    # Normal return for the keywords rejected at any value.
    return str_key in frozenset_rejected
