# ai_openai_streams.py

"""
Rebuilds OpenAI responses from their streams: Chat Completions chunks, also
as OpenAI-compatible servers send them, and Responses API events.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from types import SimpleNamespace
from typing import Any

from ..ai_base import AIConversationStreamEvent
from .ai_conversation_stream import TurnStreamRebuilder, parse_tool_input
from .ai_openai_responses_tools import AIToolAdapterOpenAIResponses

FINISH_REASON_LENGTH: str = "length"
FINISH_REASON_CONTENT_FILTER: str = "content_filter"
# Where OpenAI-compatible servers put the model's reasoning, in the order
# the turn builder reads them. Some send the same text in both.
TUPLE_REASONING_FIELDS: tuple[str, ...] = ("reasoning_content", "reasoning")


class _RebuiltMessage(SimpleNamespace):
    """An assistant message rebuilt from a stream; dumps as its dict."""

    def model_dump(self, **_: Any) -> dict[str, Any]:
        """The message as a replayable dictionary; takes the SDK's options."""
        # Normal return with the fields as the provider names them.
        return dict(self.dict_replay)


class ChatTurnRebuilder(TurnStreamRebuilder):
    """Rebuilds one chat completion from its chunks."""

    def __init__(self, str_provider: str, str_engine: str) -> None:
        super().__init__(str_provider, str_engine, "a finish_reason")
        self.dict_message: dict[str, Any] = {"role": "assistant"}
        self.list_calls: list[dict[str, Any]] = []
        # The provider's tool call index, to its place in list_calls.
        self.dict_positions: dict[Any, int] = {}
        # True while a tool call is the last thing the turn wrote.
        self.bool_call_last: bool = False
        self.usage: Any = None
        # The answer's id and model, which every chunk repeats.
        self.str_response_id: str | None = None
        self.str_response_model: str | None = None

    @property
    def bool_cut_off(self) -> bool:
        # Normal return with whether the output limit ended the turn.
        return self.stop_reason == FINISH_REASON_LENGTH

    @property
    def bool_blocked(self) -> bool:
        # Normal return with whether a content filter ended the turn.
        return self.stop_reason == FINISH_REASON_CONTENT_FILTER

    def add(self, event: Any) -> Iterator[AIConversationStreamEvent]:
        if getattr(event, "usage", None) is not None:
            # A running total on servers that send it more than once.
            self.usage = event.usage
        str_id: Any = getattr(event, "id", None)
        if isinstance(str_id, str) and str_id:
            self.str_response_id = str_id
        str_model: Any = getattr(event, "model", None)
        if isinstance(str_model, str) and str_model:
            self.str_response_model = str_model
        # Loop over the chunk's choices; the turn is the first one. The last
        # chunk has none, only usage.
        for choice in getattr(event, "choices", None) or []:
            if getattr(choice, "index", 0):
                continue
            delta: Any = getattr(choice, "delta", None)
            if delta is not None:
                yield from self._add_delta(delta.model_dump(exclude_none=True))
            finish_reason: Any = getattr(choice, "finish_reason", None)
            if finish_reason:
                # Some compatible servers send "" on every chunk before the
                # last, which must not pass for the end of the turn.
                self.stop_reason = str(finish_reason)
                self.bool_ended = True

    def _add_delta(
        self, dict_delta: dict[str, Any]
    ) -> Iterator[AIConversationStreamEvent]:
        """Joins one delta onto the message."""
        list_pieces: list[dict[str, Any]] = dict_delta.pop("tool_calls", None) or []
        # Loop over the tool call pieces in the delta.
        for dict_piece in list_pieces:
            self._add_call_piece(dict_piece)
        if list_pieces:
            self.bool_call_last = True
        elif any(
            dict_delta.get(str_field)
            for str_field in ("content", *TUPLE_REASONING_FIELDS)
        ):
            # The model went on to write, so the call before it is finished.
            self.bool_call_last = False
        # Loop over the rest. Text fields, a server's own included, arrive in
        # pieces; `role` repeats whole.
        for str_key, value in dict_delta.items():
            existing: Any = self.dict_message.get(str_key)
            if str_key != "role" and isinstance(value, (str, list)):
                self.dict_message[str_key] = (
                    existing + value if isinstance(existing, type(value)) else value
                )
            else:
                self.dict_message[str_key] = value
        # Loop over the reasoning fields for the first one this delta sent.
        for str_field in TUPLE_REASONING_FIELDS:
            if isinstance(dict_delta.get(str_field), str) and dict_delta[str_field]:
                yield from self.thinking_event(dict_delta[str_field])
                break
        yield from self.text_event(dict_delta.get("content"))

    def _add_call_piece(self, dict_piece: dict[str, Any]) -> None:
        """Joins one piece of a tool call onto the call it belongs to."""
        index: Any = dict_piece.pop("index", None)
        dict_function: dict[str, Any] = dict_piece.pop("function", None) or {}
        str_id: str = str(dict_piece.get("id") or "")
        int_position: int | None = self.dict_positions.get(index)
        if int_position is not None and str_id and dict_function.get("name"):
            str_known_id: str = str(self.list_calls[int_position].get("id") or "")
            if str_known_id and str_known_id != str_id:
                # Some compatible servers give every parallel call index 0.
                int_position = None
        if int_position is None:
            int_position = len(self.list_calls)
            self.dict_positions[index] = int_position
            self.list_calls.append(
                {"type": "function", "function": {"name": "", "arguments": ""}}
            )
        dict_call: dict[str, Any] = self.list_calls[int_position]
        # Everything else on the piece is kept, such as the thought signature
        # Gemini's compatible endpoint puts in extra_content.
        # The first id stays: some servers make up a new one for every piece.
        dict_call.update(
            {
                str_key: value
                for str_key, value in dict_piece.items()
                if value and not (str_key == "id" and dict_call.get("id"))
            }
        )
        if dict_function.get("name"):
            dict_call["function"]["name"] = dict_function["name"]
        arguments: Any = dict_function.get("arguments")
        if isinstance(arguments, str):
            dict_call["function"]["arguments"] += arguments
            self.count_received(arguments)

    def incomplete_tool_calls(self) -> list[tuple[str, str]]:
        # Normal return with the calls that were not written to the end.
        return [
            (
                str(dict_call["function"]["name"]),
                str(dict_call.get("id") or ""),
            )
            for int_at, dict_call in enumerate(self.list_calls)
            if self.is_incomplete_call(
                dict_call["function"]["arguments"],
                self.bool_call_last and int_at == len(self.list_calls) - 1,
            )
        ]

    def response(self) -> Any:
        list_calls: list[dict[str, Any]] = []
        # Loop over the calls, reading arguments that do not parse as none.
        for dict_call in self.list_calls:
            dict_function: dict[str, Any] = dict(dict_call["function"])
            if not parse_tool_input(dict_function["arguments"]):
                dict_function["arguments"] = "{}"
            list_calls.append({**dict_call, "function": dict_function})
        message: _RebuiltMessage = _RebuiltMessage(
            **self.dict_message,
            tool_calls=[
                SimpleNamespace(
                    id=dict_call.get("id"),
                    function=SimpleNamespace(**dict_call["function"]),
                )
                for dict_call in list_calls
            ],
            dict_replay={**self.dict_message, "tool_calls": list_calls},
        )
        # Normal return with a chat completion's shape.
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason=self.stop_reason)],
            usage=self.usage,
            id=self.str_response_id,
            model=self.str_response_model,
        )


class ResponsesTurnRebuilder(TurnStreamRebuilder):
    """
    Reads a Responses API stream. Its last event carries the whole response,
    so nothing is rebuilt from the pieces.

    Args:
        str_provider: The provider's name, for error messages.
        str_engine: The engine token errors carry.
        callable_failure: Builds the typed error for a run that failed, from
            its error code, its message, and the response (or None).
    """

    EVENT_TEXT: str = "response.output_text.delta"
    TUPLE_THINKING_EVENTS: tuple[str, ...] = (
        "response.reasoning_summary_text.delta",
        "response.reasoning_text.delta",
    )
    # How the events end that carry what the model writes besides its answer:
    # tool call arguments, tool input, code, a patch, a refusal.
    TUPLE_UNSENT_DELTA_ENDINGS: tuple[str, ...] = (
        "arguments.delta",
        "input.delta",
        "code.delta",
        "diff.delta",
        "refusal.delta",
    )
    TUPLE_FINAL_EVENTS: tuple[str, ...] = ("response.completed", "response.incomplete")
    EVENT_FAILED: str = "response.failed"
    EVENT_ERROR: str = "error"
    STATUS_INCOMPLETE: str = "incomplete"
    REASON_MAX_OUTPUT_TOKENS: str = "max_output_tokens"

    def __init__(
        self,
        str_provider: str,
        str_engine: str,
        callable_failure: Callable[[str, str, Any], Exception],
    ) -> None:
        super().__init__(str_provider, str_engine, "response.completed")
        self._callable_failure: Callable[[str, str, Any], Exception] = callable_failure
        self.list_text: list[str] = []
        self.final_response: Any = None

    @property
    def bool_cut_off(self) -> bool:
        # Normal return with whether the output limit ended the run. A filter
        # can end one too, with another reason.
        return self.stop_reason == self.REASON_MAX_OUTPUT_TOKENS

    def add(self, event: Any) -> Iterator[AIConversationStreamEvent]:
        str_type: str = str(getattr(event, "type", "") or "")
        if str_type == self.EVENT_TEXT:
            str_text: str = str(getattr(event, "delta", "") or "")
            self.list_text.append(str_text)
            yield from self.text_event(str_text)
        elif str_type in self.TUPLE_THINKING_EVENTS:
            yield from self.thinking_event(
                getattr(event, "delta", None),
                key=(
                    str_type,
                    getattr(event, "item_id", None),
                    getattr(event, "summary_index", None),
                    getattr(event, "content_index", None),
                ),
            )
        elif str_type.endswith(self.TUPLE_UNSENT_DELTA_ENDINGS):
            # The last event carries these whole; they are only counted here.
            self.count_received(getattr(event, "delta", None))
        elif str_type in self.TUPLE_FINAL_EVENTS:
            self.final_response = event.response
            self.stop_reason = str(
                getattr(
                    getattr(event.response, "incomplete_details", None), "reason", None
                )
                or getattr(event.response, "status", None)
                or ""
            )
            self.bool_ended = True
        elif str_type == self.EVENT_FAILED:
            error: Any = getattr(event.response, "error", None)
            raise self._callable_failure(
                str(getattr(error, "code", "") or ""),
                str(getattr(error, "message", "") or ""),
                event.response,
            )
        elif str_type == self.EVENT_ERROR:
            raise self._callable_failure(
                str(getattr(event, "code", "") or ""),
                str(getattr(event, "message", "") or ""),
                None,
            )

    def _unparsed_items(self) -> list[Any]:
        """The function calls whose arguments are not a JSON object."""
        # Normal return with the calls, none before the last event.
        return [
            item
            for item in getattr(self.final_response, "output", None) or []
            if getattr(item, "type", None) == "function_call"
            and parse_tool_input(str(getattr(item, "arguments", "") or "")) is None
        ]

    def incomplete_tool_calls(self) -> list[tuple[str, str]]:
        list_items: list[Any] = self._unparsed_items()
        list_output: list[Any] = list(
            getattr(self.final_response, "output", None) or []
        )
        str_status: str = str(getattr(self.final_response, "status", "") or "")
        if str_status == self.STATUS_INCOMPLETE and list_output:
            last_item: Any = list_output[-1]
            if last_item not in list_items and (
                getattr(last_item, "type", None) == "function_call"
                or AIToolAdapterOpenAIResponses.typed_tool_calls([last_item])
            ):
                # The run stopped on a call the caller would run.
                list_items.append(last_item)
        # Normal return with each call's name and id. A built-in tool the
        # caller runs has no name of its own, so its type stands in.
        return [
            (
                str(getattr(item, "name", None) or getattr(item, "type", "")),
                str(getattr(item, "call_id", None) or getattr(item, "id", "") or ""),
            )
            for item in list_items
        ]

    def response(self) -> Any:
        if self.final_response is None:
            # Early return: the stream stopped before the last event, so only
            # its text is known.
            return SimpleNamespace(
                output=[], output_text="".join(self.list_text), status=None, usage=None
            )
        list_unparsed: list[Any] = self._unparsed_items()
        if not list_unparsed:
            # Early return with the provider's own response.
            return self.final_response
        # Normal return with the response, minus arguments nobody can read.
        return SimpleNamespace(
            output=[
                (
                    item.model_copy(update={"arguments": json.dumps({})})
                    if item in list_unparsed
                    else item
                )
                for item in self.final_response.output
            ],
            output_text=self.final_response.output_text,
            status=self.final_response.status,
            incomplete_details=self.final_response.incomplete_details,
            usage=self.final_response.usage,
            id=getattr(self.final_response, "id", None),
            model=getattr(self.final_response, "model", None),
        )
