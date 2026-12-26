# ruff: noqa: E402

"""
Tests for the JSON Schema rewriting Claude's structured output needs.

Claude answers 400 for schema keywords its grammar cannot express, so the
engines that serve Claude move them into the description. The open-weight
models on Bedrock accept those keywords, and their schemas are untouched.
"""

import copy
import json
from typing import Any, Literal, Union
from unittest.mock import Mock, patch

import pytest
from pydantic import BaseModel, Field, conlist

pytest.importorskip("anthropic")
pytest.importorskip("boto3")

from ai_api_unified.ai_base import AIStructuredPrompt
from ai_api_unified.ai_completions_exceptions import StructuredOutputValidationError
from ai_api_unified.completions.ai_anthropic_completions import AiAnthropicCompletions
from ai_api_unified.completions.ai_bedrock_completions import AiBedrockCompletions
from ai_api_unified.util.claude_output_schema import build_claude_output_schema

# The schema from the report: a 400 from Anthropic before the rewrite.
FIVE_SENTENCES: dict[str, Any] = {
    "type": "object",
    "properties": {
        "sentences": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 5,
            "maxItems": 5,
        }
    },
    "required": ["sentences"],
    "additionalProperties": False,
}


class _Sentences(AIStructuredPrompt):
    sentences: conlist(str, min_length=5, max_length=5) = []  # type: ignore[valid-type]

    @staticmethod
    def get_prompt(input_text: str = "") -> str:
        return input_text


def _rewrite(node: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    return build_claude_output_schema(node, **kwargs)


class TestRewrite:
    def test_array_bounds_move_to_the_description(self) -> None:
        node = _rewrite(FIVE_SENTENCES)["properties"]["sentences"]
        assert node == {
            "type": "array",
            "items": {"type": "string"},
            "description": "{minItems: 5, maxItems: 5}",
        }

    def test_the_callers_schema_is_not_modified(self) -> None:
        before = copy.deepcopy(FIVE_SENTENCES)
        _rewrite(FIVE_SENTENCES)
        assert FIVE_SENTENCES == before

    def test_an_existing_description_is_kept(self) -> None:
        node = _rewrite({"type": "integer", "minimum": 1, "description": "A count."})
        assert node == {"type": "integer", "description": "A count.\n\n{minimum: 1}"}

    @pytest.mark.parametrize("int_min", [0, 1])
    def test_supported_min_items_stay(self, int_min: int) -> None:
        node = {"type": "array", "items": {"type": "string"}, "minItems": int_min}
        assert _rewrite(node) == node

    @pytest.mark.parametrize(
        ("str_type", "str_key", "value"),
        [
            ("number", "minimum", 1),
            ("number", "maximum", 9),
            ("number", "exclusiveMinimum", 0),
            ("number", "exclusiveMaximum", 9),
            ("number", "multipleOf", 2),
            ("array", "uniqueItems", True),
            ("array", "contains", {"type": "string"}),
            ("array", "prefixItems", [{"type": "string"}]),
            ("object", "minProperties", 1),
            ("object", "maxProperties", 2),
            ("object", "propertyNames", {"pattern": "^a"}),
            ("string", "not", {"const": "x"}),
            ("string", "format", "binary"),
        ],
    )
    def test_each_rejected_keyword_moves(
        self, str_type: str, str_key: str, value: Any
    ) -> None:
        node = _rewrite({"type": str_type, str_key: value})
        assert str_key not in node
        assert node["description"] == f"{{{str_key}: {json.dumps(value)}}}"

    @pytest.mark.parametrize(
        "node",
        [
            {"type": "string", "minLength": 2, "maxLength": 9, "pattern": "^a"},
            {"type": "string", "format": "date-time"},
            {"type": ["string", "null"], "default": None, "title": "T"},
            {"enum": ["a", "b"]},
            {"$ref": "#/$defs/S", "description": "d"},
        ],
    )
    def test_accepted_schemas_are_unchanged(self, node: dict[str, Any]) -> None:
        assert _rewrite(node) == node

    def test_string_lengths_move_when_the_api_rejects_them(self) -> None:
        node = _rewrite(
            {"type": "string", "minLength": 2, "pattern": "^a"},
            bool_string_lengths=False,
        )
        assert node == {
            "type": "string",
            "pattern": "^a",
            "description": "{minLength: 2}",
        }

    def test_a_nullable_object_is_closed(self) -> None:
        schema = _rewrite({"type": ["object", "null"], "properties": {}})
        assert schema["additionalProperties"] is False

    def test_a_nullable_string_loses_an_unlisted_format(self) -> None:
        schema = _rewrite({"type": ["string", "null"], "format": "binary"})
        assert schema == {
            "type": ["string", "null"],
            "description": '{format: "binary"}',
        }

    def test_one_of_beside_any_of_moves(self) -> None:
        """Claude takes neither the pair nor an allOf of two anyOf."""
        any_of = [{"type": "string"}, {"type": "null"}]
        schema = _rewrite({"anyOf": any_of, "oneOf": [{"type": "string"}]})
        assert schema == {
            "anyOf": any_of,
            "description": '{oneOf: [{"type": "string"}]}',
        }

    def test_a_discriminated_union_becomes_any_of(self) -> None:
        class _Cat(BaseModel):
            kind: Literal["cat"]

        class _Dog(BaseModel):
            kind: Literal["dog"]
            age: int = Field(ge=0)

        class _Pet(BaseModel):
            pet: Union[_Cat, _Dog] = Field(discriminator="kind")

        schema = _rewrite(_Pet.model_json_schema())
        node = schema["properties"]["pet"]
        assert [v["$ref"] for v in node["anyOf"]] == ["#/$defs/_Cat", "#/$defs/_Dog"]
        assert "oneOf" not in node and "discriminator" not in node
        assert schema["$defs"]["_Dog"]["additionalProperties"] is False
        assert "minimum" not in schema["$defs"]["_Dog"]["properties"]["age"]

    @pytest.mark.parametrize("str_defs", ["$defs", "definitions"])
    def test_nested_schemas_are_rewritten(self, str_defs: str) -> None:
        schema = _rewrite(
            {
                "type": "object",
                "properties": {"a": {"anyOf": [{"type": "integer", "maximum": 3}]}},
                str_defs: {"N": {"type": "object", "properties": {}}},
            }
        )
        assert schema["properties"]["a"]["anyOf"][0]["description"] == "{maximum: 3}"
        assert schema[str_defs]["N"]["additionalProperties"] is False

    def test_a_property_named_like_a_keyword_is_kept(self) -> None:
        schema = _rewrite(
            {
                "type": "object",
                "properties": {"maximum": {"type": "integer"}, "not": {"type": "null"}},
            }
        )
        assert set(schema["properties"]) == {"maximum", "not"}
        assert "description" not in schema

    @pytest.mark.parametrize(
        "node",
        [
            {"type": "object", "additionalProperties": True},
            {"type": "object", "additionalProperties": {"type": "string"}},
            {
                "type": "array",
                "prefixItems": [{"type": "string"}],
                "items": {"type": "integer"},
            },
        ],
    )
    def test_a_keyword_whose_removal_forbids_answers_stays(
        self, node: dict[str, Any]
    ) -> None:
        # Claude's 400 tells the caller; a rewrite would return wrong data.
        assert _rewrite(node) == node


class TestAnthropicEngine:
    @staticmethod
    def _client(list_sentences: list[str]) -> AiAnthropicCompletions:
        client = AiAnthropicCompletions(model="claude-haiku-5-5", api_key="test-key")
        client.client = Mock()
        client.client.messages.create.return_value = Mock(
            content=[Mock(type="text", text=json.dumps({"sentences": list_sentences}))],
            stop_reason="end_turn",
            usage=Mock(input_tokens=1, output_tokens=1, cache_read_input_tokens=None),
        )
        return client

    @staticmethod
    def _sent_node(client: AiAnthropicCompletions) -> dict[str, Any]:
        kwargs = client.client.messages.create.call_args.kwargs
        return kwargs["output_config"]["format"]["schema"]["properties"]["sentences"]

    def test_a_raw_schema_is_rewritten(self) -> None:
        client = self._client(["a"])
        result = client.send_structured_output("x", response_schema=FIVE_SENTENCES)
        assert result.data == {"sentences": ["a"]}
        assert "maxItems" not in self._sent_node(client)

    def test_a_model_is_rewritten_and_still_enforced(self) -> None:
        client = self._client(["a"])
        with pytest.raises(StructuredOutputValidationError):
            client.send_structured_output("x", response_model=_Sentences)
        assert "minItems" not in self._sent_node(client)

    def test_strict_schema_prompt_is_rewritten(self) -> None:
        client = self._client(list("abcde"))
        assert client.strict_schema_prompt("x", _Sentences).sentences == list("abcde")
        assert "minItems" not in self._sent_node(client)


class TestBedrockEngine:
    @staticmethod
    def _sent_schema(str_model: str, schema: dict[str, Any]) -> dict[str, Any]:
        with patch("ai_api_unified.ai_bedrock_base.boto3"):
            client = AiBedrockCompletions(model=str_model)
        client.client = Mock()
        # Structured output waits longer, on a client of its own.
        client._create_runtime_client = Mock(return_value=client.client)
        client.client.converse.return_value = {
            "output": {"message": {"role": "assistant", "content": [{"text": "{}"}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
        }
        client.send_structured_output("x", response_schema=schema)
        kwargs = client.client.converse.call_args.kwargs
        return json.loads(
            kwargs["outputConfig"]["textFormat"]["structure"]["jsonSchema"]["schema"]
        )

    def test_claude_is_rewritten_without_string_lengths(self) -> None:
        schema = copy.deepcopy(FIVE_SENTENCES)
        schema["properties"]["sentences"]["items"]["minLength"] = 2
        sent = self._sent_schema("us.anthropic.claude-opus-4-6-v1", schema)
        assert sent == build_claude_output_schema(schema, bool_string_lengths=False)
        assert "minLength" not in sent["properties"]["sentences"]["items"]

    def test_open_weight_models_keep_their_bounds(self) -> None:
        sent = self._sent_schema("qwen.qwen3-32b-v1:0", FIVE_SENTENCES)
        assert sent == FIVE_SENTENCES
