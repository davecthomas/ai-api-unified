# adk_response.py
"""
ai-api-unified result to ADK response.

A finished turn becomes one `LlmResponse` whose content holds the model's
thinking (when asked for), its text, and its tool calls with the provider's
ids. The first text or tool-call part also carries the turn's replay token in
`Part.thought_signature`, prefixed so it is never mistaken for a Gemini
signature. ADK stores the content with the session and sends it back on the
next call, which is how a new UnifiedLlm on another server continues the
conversation. ADK keeps a part's signature in the history it sends to the
model that wrote it.
"""

from __future__ import annotations

import json
from typing import Any, Final

from google.adk.models.llm_response import LlmResponse
from google.genai import types

from ..ai_base import (
    AIBaseCompletions,
    AIFinishReason,
    AIStructuredOutputResult,
    AITokenUsage,
    AITurnResult,
)
from ..conversation_replay import turn_replay_token
from .adk_request import adk_call_ids, replay_signature

# ADK's finish reason for each of the library's.
DICT_FINISH_REASONS: Final[dict[AIFinishReason, types.FinishReason]] = {
    AIFinishReason.COMPLETE: types.FinishReason.STOP,
    AIFinishReason.TOOL_USE: types.FinishReason.STOP,
    AIFinishReason.LENGTH: types.FinishReason.MAX_TOKENS,
    AIFinishReason.REFUSAL: types.FinishReason.SAFETY,
    AIFinishReason.PAUSED: types.FinishReason.OTHER,
}

# Key of this library's entry in `LlmResponse.custom_metadata`.
CUSTOM_METADATA_KEY: Final[str] = "ai_api_unified"


def usage_metadata(
    usage: AITokenUsage,
) -> types.GenerateContentResponseUsageMetadata | None:
    """
    The library's token counts in ADK's usage shape.

    The library counts reasoning tokens inside output tokens. ADK, like
    Gemini, counts them apart, so they move from candidates to thoughts.
    """
    if usage.input_tokens is None and usage.output_tokens is None:
        # Early return: the provider reported nothing.
        return None
    int_reasoning: int = usage.reasoning_tokens or 0
    int_candidates: int | None = (
        max(usage.output_tokens - int_reasoning, 0)
        if usage.output_tokens is not None
        else None
    )
    int_total: int | None = usage.total_tokens
    if int_total is None:
        int_total = (usage.input_tokens or 0) + (usage.output_tokens or 0)
    # Normal return with the converted counts.
    return types.GenerateContentResponseUsageMetadata(
        prompt_token_count=usage.input_tokens,
        candidates_token_count=int_candidates,
        thoughts_token_count=usage.reasoning_tokens,
        cached_content_token_count=usage.cached_input_tokens,
        total_token_count=int_total,
    )


def _metadata(result: AITurnResult | AIStructuredOutputResult) -> dict[str, Any]:
    """Which model served the call, its route, and its cost, for ADK's event."""
    dict_entry: dict[str, Any] = {
        "provider_engine": result.provider_engine,
        "model_name": result.model_name,
        "provider": result.provider,
        "route_tier": result.route_tier,
        "route_method": result.route_method,
        "model_pin": getattr(result, "model_pin", None),
    }
    cost: Any = getattr(result, "cost", None)
    if cost is not None:
        dict_entry["cost_usd"] = str(cost.total_usd)
    # Normal return with the set fields only.
    return {
        CUSTOM_METADATA_KEY: {
            str_key: value for str_key, value in dict_entry.items() if value
        }
    }


def _attach_replay_token(parts: list[types.Part], str_token: str | None) -> None:
    """
    Puts the replay token, with the turn's tool-call ids, on the first text
    or tool-call part.
    """
    if str_token is None:
        # Early return: nothing to carry.
        return
    list_call_ids: list[str] = [
        part.function_call.id or "" for part in parts if part.function_call is not None
    ]
    for part in parts:
        if part.thought:
            continue
        if part.text or part.function_call is not None:
            part.thought_signature = replay_signature(str_token, list_call_ids)
            # Early return once the token is on a part ADK keeps.
            return


def turn_response(client: AIBaseCompletions, turn: AITurnResult) -> LlmResponse:
    """
    One finished turn as ADK's final response.

    Args:
        client: The client that ran the turn; it shapes the replay token.
        turn: The turn send_conversation returned.

    Returns:
        The response, with the replay token on its content.
    """
    list_parts: list[types.Part] = []
    if turn.thinking_text:
        list_parts.append(types.Part(text=turn.thinking_text, thought=True))
    if turn.text:
        list_parts.append(types.Part(text=turn.text))
    list_adk_ids: list[str] = adk_call_ids(
        [tool_call.id for tool_call in turn.tool_calls]
    )
    for tool_call, str_adk_id in zip(turn.tool_calls, list_adk_ids, strict=True):
        list_parts.append(
            types.Part(
                function_call=types.FunctionCall(
                    id=str_adk_id, name=tool_call.name, args=tool_call.input
                )
            )
        )
    _attach_replay_token(list_parts, turn_replay_token(client, turn))
    # Normal return with the final response.
    return LlmResponse(
        content=types.Content(role="model", parts=list_parts),
        partial=False,
        finish_reason=DICT_FINISH_REASONS.get(
            turn.finish_reason, types.FinishReason.OTHER
        ),
        usage_metadata=usage_metadata(turn.usage),
        model_version=turn.model_name,
        custom_metadata=_metadata(turn),
    )


def structured_response(result: AIStructuredOutputResult) -> LlmResponse:
    """
    A structured answer as ADK's final response: the JSON as text, which ADK
    checks against the agent's output schema.

    The turn carries no replay token. It holds plain text, which every engine
    reads back as an assistant message.
    """
    str_text: str = (
        json.dumps(result.data, ensure_ascii=False)
        if result.data is not None
        else result.raw_text
    )
    # Normal return with the final response.
    return LlmResponse(
        content=types.Content(role="model", parts=[types.Part(text=str_text)]),
        partial=False,
        finish_reason=DICT_FINISH_REASONS.get(
            result.finish_reason, types.FinishReason.OTHER
        ),
        usage_metadata=usage_metadata(result.usage),
        model_version=result.model_name,
        custom_metadata=_metadata(result),
    )


def partial_response(str_text: str, *, bool_thought: bool) -> LlmResponse:
    """One streamed piece of text or thinking, as ADK's partial response."""
    # Normal return with the partial chunk.
    return LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part(text=str_text, thought=bool_thought or None)],
        ),
        partial=True,
    )
