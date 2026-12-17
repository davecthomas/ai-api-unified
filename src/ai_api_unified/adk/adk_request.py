# adk_request.py
"""
ADK request to ai-api-unified call: history, tools, and settings.

ADK sends the whole conversation on every call as `types.Content` entries.
Each model turn this library produced carries a replay token on one of its
parts (see adk_response.py). The token holds the turn in the serving engine's
own shape, so it is spliced into the history in place of the visible parts:
thinking blocks, signatures, and tool calls go back exactly as the provider
sent them. A model turn without a token, such as one from before an agent
moved to this class, is rebuilt from its text, and its tool calls and their
results become plain text the next model can read.
"""

from __future__ import annotations

import copy
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Final

from google.genai import types
from pydantic import BaseModel

from ..ai_base import (
    AI_TOOL_CHOICE_ANY,
    AIBaseCompletions,
    AICompletionsPromptParamsBase,
    AITool,
)
from ..builtin_tools import AIBuiltinTool
from ..completions.ai_fallback_completions import AiFallbackCompletions
from ..completions.ai_router_completions import AiRouterCompletions
from ..conversation_media import media_part
from ..conversation_replay import AIConversationReplayError, decode_turn_messages
from ..thinking import DICT_GEMINI_25_BUDGET, AIThinkingLevel

_LOGGER: logging.Logger = logging.getLogger(__name__)

# Marks this library's replay token inside `Part.thought_signature`, so a
# signature some other model left in the history is never read as one.
REPLAY_SIGNATURE_PREFIX: Final[bytes] = b"ai-api-unified:"
# Separates the token from the JSON list of the turn's tool-call ids. A
# token is ASCII letters, digits, and "._-=", so it never holds a newline.
REPLAY_CALL_IDS_SEPARATOR: Final[bytes] = b"\n"

# Gemini's provider-run tools, by `types.Tool` field, and the built-in tool
# each becomes here.
DICT_BUILTIN_TOOL_FIELDS: Final[dict[str, str]] = {
    "google_search": "web_search",
    "google_search_retrieval": "web_search",
    "url_context": "web_fetch",
    "code_execution": "code_execution",
    "google_maps": "maps",
}

# The options of each Gemini provider-run tool that are passed on, under
# Gemini's own names, in the built-in tool's `options`. An option not listed
# is refused.
DICT_BUILTIN_TOOL_OPTIONS: Final[dict[str, frozenset[str]]] = {
    "google_search": frozenset({"time_range_filter", "exclude_domains"}),
    "google_maps": frozenset({"enable_widget"}),
}

# The library's thinking level for each Gemini thinking level.
DICT_THINKING_LEVELS: Final[dict[str, str]] = {
    "MINIMAL": "minimal",
    "LOW": "low",
    "MEDIUM": "medium",
    "HIGH": "high",
}

# The list-holding keys of a user message that can take several tool results.
TUPLE_MERGEABLE_KEYS: Final[tuple[str, ...]] = ("content", "parts")

# Joins a tool-call id that repeats within one turn to its occurrence
# number, so each call has its own ADK id. The Gemini engine uses the
# function name as the id, and a function name cannot hold "#".
TOOL_CALL_ID_SEPARATOR: Final[str] = "#"


def adk_call_ids(list_provider_ids: list[str]) -> list[str]:
    """
    ADK ids for one turn's tool calls, unique within the turn.

    ADK matches tool results and confirmations to calls by id. An id the
    provider repeats in a turn (two parallel calls to one Gemini function)
    gets its occurrence number, `get_weather#1` and `get_weather#2`. Other
    ids are kept as the provider gave them.

    Args:
        list_provider_ids: The provider's tool-call ids, in order.

    Returns:
        The ADK ids, in the same order.
    """
    dict_totals: dict[str, int] = {}
    for str_id in list_provider_ids:
        dict_totals[str_id] = dict_totals.get(str_id, 0) + 1
    dict_seen: dict[str, int] = {}
    list_adk_ids: list[str] = []
    for str_id in list_provider_ids:
        if not str_id or dict_totals[str_id] == 1:
            list_adk_ids.append(str_id)
            continue
        dict_seen[str_id] = dict_seen.get(str_id, 0) + 1
        list_adk_ids.append(f"{str_id}{TOOL_CALL_ID_SEPARATOR}{dict_seen[str_id]}")
    # Normal return with one ADK id per call.
    return list_adk_ids


def provider_call_ids(list_adk_ids: list[str]) -> dict[str, str]:
    """
    The provider's id for each ADK id of one turn: the inverse of
    `adk_call_ids`.

    An id is read as numbered only when its turn holds the whole run
    `<id>#1` through `<id>#<n>`, n of 2 or more, as `adk_call_ids` writes
    it. Every other id is its own provider id.

    Args:
        list_adk_ids: The ADK ids of one model turn's tool calls, in order.

    Returns:
        The provider id, keyed by ADK id.
    """
    dict_numbers: dict[str, list[int]] = {}
    for str_adk_id in list_adk_ids:
        str_base, str_separator, str_number = str_adk_id.rpartition(
            TOOL_CALL_ID_SEPARATOR
        )
        if str_separator and str_base and str_number.isdigit():
            dict_numbers.setdefault(str_base, []).append(int(str_number))
    set_numbered: set[str] = {
        str_base
        for str_base, list_numbers in dict_numbers.items()
        if len(list_numbers) >= 2
        and sorted(list_numbers) == list(range(1, len(list_numbers) + 1))
    }
    dict_provider_ids: dict[str, str] = {}
    for str_adk_id in list_adk_ids:
        str_base = str_adk_id.rpartition(TOOL_CALL_ID_SEPARATOR)[0]
        dict_provider_ids[str_adk_id] = (
            str_base if str_base in set_numbered else str_adk_id
        )
    # Normal return with the provider id for each ADK id.
    return dict_provider_ids


@dataclass
class AdkCallInput:
    """
    One ADK request as ai-api-unified call arguments.

    Attributes:
        system_prompt: The agent's instructions.
        messages: History in the shapes the library takes.
        tools: The function tools the request lets the model call.
        tool_choice: A tool the model must call, AI_TOOL_CHOICE_ANY, or None.
        builtin_tools: Provider-run tools the agent asked for.
        response_schema: The JSON Schema of the agent's output, or None.
        temperature: Sampling temperature, or None for the model default.
        max_response_tokens: Output budget, or None for the engine default.
        request_timeout_seconds: Per-call timeout, or None.
        provider_options: Per-call options (thinking level and the like).
    """

    system_prompt: str
    messages: list[dict[str, Any]]
    tools: list[AITool] = field(default_factory=list)
    tool_choice: str | None = None
    builtin_tools: list[AIBuiltinTool] = field(default_factory=list)
    response_schema: dict[str, Any] | None = None
    temperature: float | None = None
    max_response_tokens: int | None = None
    request_timeout_seconds: float | None = None
    provider_options: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AdkReplay:
    """
    What a model turn's signature carries for replay.

    Attributes:
        token: The replay token.
        call_ids: The ADK ids of the turn's tool calls when it was written,
            or None when the signature does not list them.
    """

    token: str
    call_ids: list[str] | None


def replay_signature(str_token: str, list_call_ids: list[str]) -> bytes:
    """
    The `thought_signature` that carries a turn's replay token and its tool
    calls' ADK ids, so a turn ADK later trimmed can be told apart.
    """
    # Normal return with the prefixed token, a newline, and the ids as JSON.
    return (
        REPLAY_SIGNATURE_PREFIX
        + str_token.encode("ascii")
        + REPLAY_CALL_IDS_SEPARATOR
        + json.dumps(list_call_ids).encode("utf-8")
    )


def replay_from_parts(parts: list[types.Part]) -> AdkReplay | None:
    """
    Finds this library's replay token among a model turn's parts.

    Args:
        parts: The parts of one model content.

    Returns:
        The token and the call ids written with it, or None when no part
        carries a token.
    """
    for part in parts:
        bytes_signature: bytes | None = part.thought_signature
        if not bytes_signature or not bytes_signature.startswith(
            REPLAY_SIGNATURE_PREFIX
        ):
            continue
        bytes_token, bytes_separator, bytes_ids = bytes_signature[
            len(REPLAY_SIGNATURE_PREFIX) :
        ].partition(REPLAY_CALL_IDS_SEPARATOR)
        list_call_ids: list[str] | None = None
        if bytes_separator:
            try:
                object_ids: Any = json.loads(bytes_ids.decode("utf-8"))
            except (UnicodeError, json.JSONDecodeError):
                object_ids = None
            if isinstance(object_ids, list) and all(
                isinstance(str_id, str) for str_id in object_ids
            ):
                list_call_ids = object_ids
        # Early return with the first token found.
        return AdkReplay(
            token=bytes_token.decode("ascii", errors="replace"),
            call_ids=list_call_ids,
        )
    # Normal return: the turn carries no token.
    return None


def _json_text(value: Any) -> str:
    """Compact JSON for a value ADK holds, with non-JSON values as strings."""
    return json.dumps(value, ensure_ascii=False, default=str, sort_keys=True)


def _json_safe(value: Any) -> Any:
    """A deep copy of a value with everything JSON cannot hold as strings."""
    return json.loads(json.dumps(value, default=str))


def _append_text(messages: list[dict[str, Any]], str_role: str, str_text: str) -> None:
    """
    Appends a plain text message, joining it to a plain one of the same role.

    Engines that need user and assistant turns to alternate (Bedrock) accept
    two texts from one side as one message.
    """
    if not str_text:
        # Early return: nothing to add.
        return
    if messages:
        dict_last: dict[str, Any] = messages[-1]
        if (
            dict_last.keys() == {"role", "content"}
            and dict_last["role"] == str_role
            and isinstance(dict_last["content"], str)
        ):
            dict_last["content"] = f"{dict_last['content']}\n\n{str_text}"
            # Early return after joining the previous message.
            return
    messages.append({"role": str_role, "content": str_text})


def _merged(previous: dict[str, Any], built: dict[str, Any]) -> dict[str, Any] | None:
    """
    One user message holding two tool results, or None when the shape has no
    list to merge into.

    Claude and Bedrock hold results in `content`, Gemini in `parts`. Gemini
    wants every result of a turn together, and Bedrock wants user and
    assistant turns to alternate. OpenAI takes one message per result.
    """
    for str_key in TUPLE_MERGEABLE_KEYS:
        if (
            previous.keys() == built.keys() == {"role", str_key}
            and previous["role"] == built["role"]
            and isinstance(previous[str_key], list)
            and isinstance(built[str_key], list)
        ):
            # Early return with the merged message.
            return {
                "role": previous["role"],
                str_key: [*previous[str_key], *built[str_key]],
            }
    # Normal return: this shape keeps one message per result.
    return None


def _tool_result_message(
    client: AIBaseCompletions,
    history: list[dict[str, Any]],
    function_response: types.FunctionResponse,
    str_provider_id: str,
) -> dict[str, Any]:
    """
    Builds one tool result in the shape of the engine the history is in.

    ADK reports a tool that raised as a response holding only `error`, so
    that response is sent as a failed result.

    Args:
        client: The client that will serve the call.
        history: The history so far, which picks a chain's engine.
        function_response: ADK's tool result.
        str_provider_id: The provider's id for the call it answers.
    """
    dict_result: dict[str, Any] = _json_safe(function_response.response or {})
    bool_is_error: bool = set(dict_result) == {"error"}
    if isinstance(client, (AiFallbackCompletions, AiRouterCompletions)):
        # Early return: a chain or router picks the engine from the history.
        return client.build_tool_result_message(
            tool_call_id=str_provider_id,
            result=dict_result,
            is_error=bool_is_error,
            messages=list(history),
        )
    # Normal return via a single engine.
    return client.build_tool_result_message(
        tool_call_id=str_provider_id,
        result=dict_result,
        is_error=bool_is_error,
    )


def _model_turn_messages(
    messages: list[dict[str, Any]],
    parts: list[types.Part],
    dict_replayed_call_ids: dict[str, str],
) -> None:
    """
    Appends one model turn: its replay token's messages, or its text.

    Args:
        messages: History being built, extended in place.
        parts: The model content's parts.
        dict_replayed_call_ids: The provider id of each tool call whose turn
            was replayed in the engine's shape, keyed by ADK id, updated in
            place. Their results are sent as tool results; every other
            result is sent as text.

    A turn is sent as text when its token is missing or unreadable, or when
    ADK removed tool calls from it after writing (ADK drops calls a stopped
    turn never answered), since the token would bring them back unanswered.
    """
    list_turn_ids: list[str] = [
        part.function_call.id or "" for part in parts if part.function_call is not None
    ]
    # An earlier turn's call with the same id (Gemini's ids are function
    # names) must not claim this turn's results.
    for str_id in list_turn_ids:
        dict_replayed_call_ids.pop(str_id, None)
    replay: AdkReplay | None = replay_from_parts(parts)
    if (
        replay is not None
        and replay.call_ids is not None
        and (sorted(replay.call_ids) != sorted(list_turn_ids))
    ):
        _LOGGER.info(
            "ADK removed tool calls from a model turn after it was written; "
            "sending the turn as text."
        )
        replay = None
    if replay is not None:
        try:
            messages.extend(decode_turn_messages(replay.token))
        except AIConversationReplayError as e:
            _LOGGER.warning(
                "ADK model turn carries an unreadable replay token (%s); "
                "sending its text instead.",
                e,
            )
        else:
            dict_replayed_call_ids.update(
                provider_call_ids([str_id for str_id in list_turn_ids if str_id])
            )
            # Early return after replaying the turn in the engine's shape.
            return
    list_texts: list[str] = [
        part.text for part in parts if part.text and not part.thought
    ]
    for part in parts:
        if part.function_call is not None:
            list_texts.append(
                f"[Called tool {part.function_call.name} with arguments "
                f"{_json_text(part.function_call.args or {})}]"
            )
    _append_text(messages, "assistant", "\n\n".join(list_texts))


def _user_turn_messages(
    client: AIBaseCompletions,
    messages: list[dict[str, Any]],
    parts: list[types.Part],
    dict_replayed_call_ids: dict[str, str],
) -> None:
    """
    Appends one user turn: tool results, text, and attached media.

    Raises:
        ValueError: When a part refers to a file by URI, which the library
            cannot fetch.
    """
    bool_in_results: bool = False
    list_blocks: list[dict[str, Any]] = []
    for part in parts:
        function_response: types.FunctionResponse | None = part.function_response
        if function_response is not None and function_response.id in (
            dict_replayed_call_ids
        ):
            dict_built: dict[str, Any] = _tool_result_message(
                client,
                messages,
                function_response,
                dict_replayed_call_ids[function_response.id],
            )
            dict_merged: dict[str, Any] | None = (
                _merged(messages[-1], dict_built) if bool_in_results else None
            )
            if dict_merged is not None:
                messages[-1] = dict_merged
            else:
                messages.append(dict_built)
            bool_in_results = True
            continue
        if function_response is not None:
            list_blocks.append(
                {
                    "type": "text",
                    "text": (
                        f"[Tool {function_response.name} returned "
                        f"{_json_text(function_response.response or {})}]"
                    ),
                }
            )
        elif part.inline_data is not None and part.inline_data.data:
            list_blocks.append(
                media_part(
                    part.inline_data.data,
                    part.inline_data.mime_type or "application/octet-stream",
                    filename=part.inline_data.display_name,
                )
            )
        elif part.file_data is not None:
            raise ValueError(
                "UnifiedLlm cannot send a file by URI "
                f"({part.file_data.file_uri}); attach its bytes as inline data."
            )
        elif part.text and not part.thought:
            list_blocks.append({"type": "text", "text": part.text})
    if not list_blocks:
        # Early return: the turn held only tool results, or nothing.
        return
    if all(block["type"] == "text" for block in list_blocks):
        _append_text(
            messages, "user", "\n\n".join(block["text"] for block in list_blocks)
        )
    else:
        messages.append({"role": "user", "content": list_blocks})


def history_messages(
    client: AIBaseCompletions, contents: list[types.Content]
) -> list[dict[str, Any]]:
    """
    Builds the library's history from ADK's contents.

    Args:
        client: The client that will serve the call; it shapes tool results.
        contents: ADK's conversation, oldest first.

    Returns:
        History for send_conversation.
    """
    list_messages: list[dict[str, Any]] = []
    dict_replayed_call_ids: dict[str, str] = {}
    for content in contents:
        list_parts: list[types.Part] = list(content.parts or [])
        if not list_parts:
            continue
        if content.role == "model":
            _model_turn_messages(list_messages, list_parts, dict_replayed_call_ids)
        else:
            _user_turn_messages(
                client, list_messages, list_parts, dict_replayed_call_ids
            )
    # Normal return with the built history.
    return list_messages


def schema_to_json_schema(schema: Any) -> dict[str, Any]:
    """
    Converts a schema ADK carries into JSON Schema.

    Args:
        schema: A JSON Schema dict, a `types.Schema`, or a pydantic model
            class.

    Returns:
        A JSON Schema dict the caller may change.

    Raises:
        ValueError: When the schema is of another kind.
    """
    if isinstance(schema, dict):
        # Early return with a copy of a JSON Schema dict.
        return copy.deepcopy(schema)
    if isinstance(schema, type) and issubclass(schema, BaseModel):
        # Early return with the pydantic model's own schema.
        return schema.model_json_schema()
    if isinstance(schema, types.Schema):
        # Early return with google-genai's own conversion.
        return schema.json_schema.model_dump(mode="json", exclude_none=True)
    raise ValueError(
        f"UnifiedLlm cannot read a schema of type {type(schema).__name__}."
    )


def _function_tool(declaration: types.FunctionDeclaration) -> AITool:
    """One ADK function declaration as a library tool."""
    object_schema: Any = (
        declaration.parameters_json_schema
        if declaration.parameters_json_schema is not None
        else declaration.parameters
    )
    dict_schema: dict[str, Any] = (
        schema_to_json_schema(object_schema)
        if object_schema is not None
        else {"type": "object", "properties": {}}
    )
    dict_schema.setdefault("type", "object")
    # Normal return with the provider-neutral tool.
    return AITool(
        name=declaration.name or "",
        description=declaration.description or "",
        input_schema=dict_schema,
    )


def _builtin_tool(str_field: str, object_config: Any) -> AIBuiltinTool:
    """
    One Gemini provider-run tool as the library's built-in tool, with the
    options the library can send.

    Raises:
        ValueError: When the tool sets an option the library cannot send, so
            a filter or a limit is never dropped without notice.
    """
    dict_options: dict[str, Any] = (
        object_config.model_dump(mode="json", exclude_none=True)
        if isinstance(object_config, BaseModel)
        else {}
    )
    set_unsupported: set[str] = set(dict_options) - DICT_BUILTIN_TOOL_OPTIONS.get(
        str_field, frozenset()
    )
    if set_unsupported:
        raise ValueError(
            f"UnifiedLlm cannot send the {str_field} option(s) "
            f"{sorted(set_unsupported)}."
        )
    # Normal return with the configured built-in tool.
    return AIBuiltinTool(kind=DICT_BUILTIN_TOOL_FIELDS[str_field], options=dict_options)


def _tools(
    config: types.GenerateContentConfig,
) -> tuple[list[AITool], list[AIBuiltinTool]]:
    """
    The agent's function tools and the provider-run tools it asked for.

    Raises:
        ValueError: When a tool is of a kind the library has no name for, or
            sets an option the library cannot send.
    """
    list_tools: list[AITool] = []
    list_builtin: list[AIBuiltinTool] = []
    for tool in config.tools or []:
        if not isinstance(tool, types.Tool):
            raise ValueError(
                "UnifiedLlm takes tools as google.genai types.Tool entries, "
                f"not {type(tool).__name__}."
            )
        for declaration in tool.function_declarations or []:
            list_tools.append(_function_tool(declaration))
        set_other: set[str] = set(tool.model_dump(exclude_none=True)) - {
            "function_declarations",
            *DICT_BUILTIN_TOOL_FIELDS,
        }
        if set_other:
            raise ValueError(
                f"UnifiedLlm has no equivalent for ADK tool kind(s) "
                f"{sorted(set_other)}."
            )
        for str_field in DICT_BUILTIN_TOOL_FIELDS:
            object_config: Any = getattr(tool, str_field, None)
            if object_config is None:
                continue
            builtin: AIBuiltinTool = _builtin_tool(str_field, object_config)
            existing: AIBuiltinTool | None = next(
                (item for item in list_builtin if item.kind == builtin.kind), None
            )
            if existing is None:
                list_builtin.append(builtin)
            elif existing != builtin:
                raise ValueError(
                    f"UnifiedLlm got the built-in tool {builtin.kind} twice "
                    "with different options."
                )
    # Normal return with function and built-in tools.
    return list_tools, list_builtin


def _allowed_tools(
    config: types.GenerateContentConfig, list_tools: list[AITool]
) -> tuple[list[AITool], str | None]:
    """
    The function tools the request lets the model call, and the tool choice.

    Mode NONE sends no function tools. `allowed_function_names` keeps only
    the tools it names. Mode ANY requires a call: to the one tool left, or to
    any of them.

    Returns:
        The tools to send and the tool choice (a tool name,
        AI_TOOL_CHOICE_ANY, or None for the model's own choice).
    """
    calling: types.FunctionCallingConfig | None = (
        config.tool_config.function_calling_config if config.tool_config else None
    )
    if calling is None:
        # Early return: every tool, and the model chooses.
        return list_tools, None
    if calling.mode == types.FunctionCallingConfigMode.NONE:
        # Early return: the model may call no function tool.
        return [], None
    if calling.allowed_function_names:
        set_names: set[str] = set(calling.allowed_function_names)
        list_tools = [tool for tool in list_tools if tool.name in set_names]
    if calling.mode != types.FunctionCallingConfigMode.ANY or not list_tools:
        # Early return: the model chooses among the tools left.
        return list_tools, None
    # Normal return with a required call: to the one tool, or to any of them.
    return list_tools, (
        list_tools[0].name if len(list_tools) == 1 else AI_TOOL_CHOICE_ANY
    )


def system_prompt_text(config: types.GenerateContentConfig) -> str:
    """
    The agent's instructions as one string.

    An empty system prompt takes the library default, since Bedrock refuses
    an empty one.
    """
    instruction: Any = config.system_instruction
    list_texts: list[str] = []
    if isinstance(instruction, str):
        list_texts.append(instruction)
    elif isinstance(instruction, types.Content):
        list_texts.extend(part.text for part in instruction.parts or [] if part.text)
    elif isinstance(instruction, types.Part):
        if instruction.text:
            list_texts.append(instruction.text)
    elif isinstance(instruction, list):
        for item in instruction:
            if isinstance(item, str):
                list_texts.append(item)
            elif isinstance(item, types.Part) and item.text:
                list_texts.append(item.text)
    str_prompt: str = "\n\n".join(text for text in list_texts if text.strip())
    # Normal return with the instructions, or the library's default.
    return str_prompt or AICompletionsPromptParamsBase.DEFAULT_SYSTEM_PROMPT


def thinking_level_for_budget(int_budget: int) -> str | None:
    """
    The library's thinking level for a Gemini thinking budget.

    The library sets thinking by level on every engine. A budget becomes
    the lowest level whose Gemini 2.5 budget covers it (1024 tokens is low,
    8192 medium, 16384 high, more is max). 0 turns thinking off, and -1
    (the model decides) leaves the client's level in place.

    Args:
        int_budget: ADK's `thinking_budget`.

    Returns:
        The level name, or None to keep the client's level.
    """
    if int_budget < 0:
        # Early return: the model decides, as the client's level does.
        return None
    if int_budget == 0:
        # Early return: no thinking.
        return AIThinkingLevel.OFF.value
    for level, int_level_budget in DICT_GEMINI_25_BUDGET.items():
        if level is not AIThinkingLevel.OFF and int_budget <= int_level_budget:
            # Early return with the lowest level that covers the budget.
            return level.value
    # Normal return: more than every level's budget.
    return AIThinkingLevel.MAX.value


def _thinking_options(config: types.GenerateContentConfig) -> dict[str, Any]:
    """The library's thinking options for ADK's thinking config."""
    thinking: types.ThinkingConfig | None = config.thinking_config
    dict_options: dict[str, Any] = {}
    if thinking is None:
        # Early return: ADK asked for nothing.
        return dict_options
    level: Any = getattr(thinking, "thinking_level", None)
    str_level_name: str = str(getattr(level, "name", level or "")).upper()
    str_level: str | None = None
    if str_level_name in DICT_THINKING_LEVELS:
        str_level = DICT_THINKING_LEVELS[str_level_name]
    elif thinking.thinking_budget is not None:
        str_level = thinking_level_for_budget(thinking.thinking_budget)
    if str_level is not None:
        dict_options[AIBaseCompletions.PROVIDER_OPTION_THINKING] = str_level
    if thinking.include_thoughts is not None:
        # An explicit False overrides a UnifiedLlm-wide include_thinking.
        dict_options[AIBaseCompletions.PROVIDER_OPTION_INCLUDE_THINKING] = bool(
            thinking.include_thoughts
        )
    # Normal return with the mapped options.
    return dict_options


def _response_schema(config: types.GenerateContentConfig) -> dict[str, Any] | None:
    """The JSON Schema the agent's answer must match, or None."""
    object_schema: Any = (
        config.response_json_schema
        if config.response_json_schema is not None
        else config.response_schema
    )
    # Normal return with the converted schema, when there is one.
    return schema_to_json_schema(object_schema) if object_schema is not None else None


def call_input(
    client: AIBaseCompletions,
    contents: list[types.Content],
    config: types.GenerateContentConfig | None,
) -> AdkCallInput:
    """
    Converts one ADK request into ai-api-unified call arguments.

    Args:
        client: The client that will serve the call.
        contents: ADK's conversation, oldest first.
        config: ADK's request settings.

    Returns:
        The call arguments.

    Raises:
        ValueError: When the request uses something the library cannot send.
    """
    config = config or types.GenerateContentConfig()
    list_declared, list_builtin = _tools(config)
    list_tools, str_tool_choice = _allowed_tools(config, list_declared)
    float_timeout: float | None = None
    if config.http_options is not None and config.http_options.timeout:
        # ADK and google-genai give the timeout in milliseconds.
        float_timeout = config.http_options.timeout / 1000
    # Normal return with the converted request.
    return AdkCallInput(
        system_prompt=system_prompt_text(config),
        messages=history_messages(client, contents),
        tools=list_tools,
        tool_choice=str_tool_choice,
        builtin_tools=list_builtin,
        response_schema=_response_schema(config),
        temperature=config.temperature,
        max_response_tokens=config.max_output_tokens,
        request_timeout_seconds=float_timeout,
        provider_options=_thinking_options(config),
    )
