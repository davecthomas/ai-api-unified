# ai_bedrock_streams.py

"""
Rebuilds a Converse response from its ConverseStream events, and lets a
cancelled caller wake a thread blocked reading that stream.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from ..ai_base import AIConversationStreamEvent, StreamInterrupter
from .ai_bedrock_tools import SERVER_TOOL_USE_TYPE
from .ai_conversation_stream import TurnStreamRebuilder, parse_tool_input

# Stop reasons that mean the turn ran out of room.
FROZENSET_CUT_OFF_STOP_REASONS: frozenset[str] = frozenset(
    {"max_tokens", "model_context_window_exceeded"}
)
# Stop reasons that mean AWS stopped the turn, or the model wrote it wrong.
FROZENSET_BLOCKED_STOP_REASONS: frozenset[str] = frozenset(
    {
        "content_filtered",
        "guardrail_intervened",
        "malformed_model_output",
        "malformed_tool_use",
    }
)


def delta_has_content(dict_delta: dict[str, Any]) -> bool:
    """
    Whether a contentBlockDelta's delta brings anything: `{"text": ""}` and
    `{"reasoningContent": {"text": ""}}` do not.
    """
    # Normal return: each value is the content or a dict of its fields.
    return any(
        any(value.values()) if isinstance(value, dict) else bool(value)
        for value in dict_delta.values()
    )


@dataclass
class _StreamedBlock:
    """One content block, as its deltas arrive."""

    # What contentBlockStart sent: one key naming the kind, with its fields.
    # Text, reasoning, and citations have no start event.
    dict_start: dict[str, Any] = field(default_factory=dict)
    str_text: str = ""
    str_input: str = ""
    str_reasoning: str = ""
    str_signature: str = ""
    bytes_redacted: bytes = b""
    list_result: list[dict[str, Any]] = field(default_factory=list)
    list_citations: list[dict[str, Any]] = field(default_factory=list)
    dict_image_source: dict[str, Any] = field(default_factory=dict)

    @property
    def dict_tool_use(self) -> dict[str, Any] | None:
        """The start of a tool call, or None for another kind of block."""
        # Normal return with its id, name, and type.
        return self.dict_start.get("toolUse")

    @property
    def bool_caller_runs(self) -> bool:
        """True for a tool call the caller runs, not AWS."""
        # Normal return with whether the block is a call of the caller's.
        return (
            self.dict_tool_use is not None
            and self.dict_tool_use.get("type") != SERVER_TOOL_USE_TYPE
        )

    def add_result(self, list_pieces: list[dict[str, Any]]) -> None:
        """Joins a piece of a tool result onto the ones before it."""
        list_new: list[dict[str, Any]] = [dict(piece) for piece in list_pieces]
        if (
            self.list_result
            and list_new
            and "text" in self.list_result[-1]
            and "text" in list_new[0]
        ):
            # Text goes on where the last event stopped.
            self.list_result[-1]["text"] += list_new.pop(0)["text"]
        self.list_result.extend(list_new)

    def content_block(self) -> dict[str, Any] | None:
        """The block as Converse returns it, or None when it stayed empty."""
        if self.dict_tool_use is not None:
            # Early return with a tool call. Input that does not parse reads
            # as none; incomplete_tool_calls refuses the caller's.
            return {
                "toolUse": {
                    **self.dict_tool_use,
                    "input": parse_tool_input(self.str_input) or {},
                }
            }
        if "toolResult" in self.dict_start:
            # Early return with the result of a tool AWS ran.
            return {
                "toolResult": {
                    **self.dict_start["toolResult"],
                    "content": self.list_result,
                }
            }
        if "image" in self.dict_start:
            # Early return with an image.
            return {
                "image": {**self.dict_start["image"], "source": self.dict_image_source}
            }
        if self.dict_start:
            # Early return with a kind this library does not know, as it came.
            return dict(self.dict_start)
        if self.bytes_redacted:
            # Early return with reasoning the provider encrypted.
            return {"reasoningContent": {"redactedContent": self.bytes_redacted}}
        if self.str_reasoning or self.str_signature:
            dict_reasoning: dict[str, Any] = {"text": self.str_reasoning}
            if self.str_signature:
                dict_reasoning["signature"] = self.str_signature
            # Early return with the reasoning and what signs it.
            return {"reasoningContent": {"reasoningText": dict_reasoning}}
        if self.list_citations:
            dict_cited: dict[str, Any] = {"citations": self.list_citations}
            if self.str_text:
                dict_cited["content"] = [{"text": self.str_text}]
            # Early return with the citations, and the text they support when
            # the model sends both in one block.
            return {"citationsContent": dict_cited}
        # Normal return with the text. Converse refuses an empty text block
        # when the turn is replayed, so an empty one is dropped.
        return {"text": self.str_text} if self.str_text else None


class ConverseTurnRebuilder(TurnStreamRebuilder):
    """Rebuilds one Converse response from its ConverseStream events."""

    def __init__(self, str_provider: str, str_engine: str) -> None:
        super().__init__(str_provider, str_engine, "messageStop")
        self.dict_blocks: dict[int, _StreamedBlock] = {}
        self.dict_usage: dict[str, Any] = {}
        # ResponseMetadata of the opened stream (it holds the AWS request
        # id), set by the engine when it opens the stream.
        self.dict_response_metadata: dict[str, Any] = {}
        # The model's own fields the request asked for, such as a Claude
        # refusal's stop_details.
        self.dict_model_fields: dict[str, Any] = {}

    @property
    def bool_cut_off(self) -> bool:
        # Normal return with whether the turn ran out of room.
        return self.stop_reason in FROZENSET_CUT_OFF_STOP_REASONS

    @property
    def bool_blocked(self) -> bool:
        # Normal return with whether the turn was stopped for its content.
        return self.stop_reason in FROZENSET_BLOCKED_STOP_REASONS

    def _block(self, dict_event: dict[str, Any]) -> _StreamedBlock:
        """The block an event belongs to, new or already started."""
        # Normal return with the block at the event's index.
        return self.dict_blocks.setdefault(
            int(dict_event.get("contentBlockIndex") or 0), _StreamedBlock()
        )

    def add(self, event: Any) -> Iterator[AIConversationStreamEvent]:
        if "contentBlockStart" in event:
            dict_started: dict[str, Any] = event["contentBlockStart"]
            self._block(dict_started).dict_start = dict(dict_started.get("start") or {})
        elif "contentBlockDelta" in event:
            yield from self._add_delta(event["contentBlockDelta"])
        elif "messageStop" in event:
            self.stop_reason = str(event["messageStop"].get("stopReason") or "")
            self.dict_model_fields = dict(
                event["messageStop"].get("additionalModelResponseFields") or {}
            )
            self.bool_ended = True
        elif "metadata" in event:
            # Comes after messageStop, with the turn's token counts.
            self.dict_usage = dict(event["metadata"].get("usage") or {})

    def _add_delta(
        self, dict_event: dict[str, Any]
    ) -> Iterator[AIConversationStreamEvent]:
        """Joins one delta onto its block and yields its text."""
        block: _StreamedBlock = self._block(dict_event)
        dict_delta: dict[str, Any] = dict_event.get("delta") or {}
        if "text" in dict_delta:
            block.str_text += dict_delta["text"]
            yield from self.text_event(dict_delta["text"])
        elif "toolUse" in dict_delta:
            str_piece: str = dict_delta["toolUse"].get("input") or ""
            block.str_input += str_piece
            self.count_received(str_piece)
        elif "toolResult" in dict_delta:
            block.add_result(dict_delta["toolResult"])
        elif "reasoningContent" in dict_delta:
            dict_reasoning: dict[str, Any] = dict_delta["reasoningContent"]
            block.str_reasoning += dict_reasoning.get("text") or ""
            block.str_signature += dict_reasoning.get("signature") or ""
            block.bytes_redacted += dict_reasoning.get("redactedContent") or b""
            yield from self.thinking_event(
                dict_reasoning.get("text"), key=dict_event.get("contentBlockIndex")
            )
        elif "citation" in dict_delta:
            block.list_citations.append(dict_delta["citation"])
        elif "image" in dict_delta:
            # Loop over the source's fields; image bytes arrive in pieces.
            for str_key, value in (dict_delta["image"].get("source") or {}).items():
                block.dict_image_source[str_key] = (
                    block.dict_image_source.get(str_key, b"") + value
                    if isinstance(value, bytes)
                    else value
                )

    def incomplete_tool_calls(self) -> list[tuple[str, str]]:
        list_blocks: list[_StreamedBlock] = list(self.dict_blocks.values())
        # Normal return with the caller's calls that were not written to the
        # end.
        return [
            (
                str((block.dict_tool_use or {}).get("name") or ""),
                str((block.dict_tool_use or {}).get("toolUseId") or ""),
            )
            for block in list_blocks
            if block.bool_caller_runs
            and self.is_incomplete_call(block.str_input, block is list_blocks[-1])
        ]

    def response(self) -> dict[str, Any]:
        list_content: list[dict[str, Any]] = []
        # Loop over the blocks in the order they arrived.
        for block in self.dict_blocks.values():
            dict_block: dict[str, Any] | None = block.content_block()
            if dict_block is not None:
                list_content.append(dict_block)
        # Normal return with a Converse response's shape.
        return {
            "output": {"message": {"role": "assistant", "content": list_content}},
            "stopReason": self.stop_reason or "",
            "additionalModelResponseFields": self.dict_model_fields,
            "usage": self.dict_usage,
            "ResponseMetadata": self.dict_response_metadata,
        }


class BedrockStreamInterrupter(StreamInterrupter):
    """
    Wakes a thread blocked reading a ConverseStream body.

    botocore reads through urllib3, whose response shuts its own socket down
    (urllib3 2.3 and later).
    """

    def __init__(self, raw_stream: Any) -> None:
        super().__init__(lambda _: None)
        self._raw_stream: Any = raw_stream

    def _wake(self) -> None:
        self._raw_stream.shutdown()


def bedrock_stream_interrupter(event_stream: Any) -> BedrockStreamInterrupter | None:
    """
    An interrupter for a botocore event stream, or None when the stream
    exposes no urllib3 response that can shut its socket down.
    """
    raw_stream: Any = getattr(event_stream, "_raw_stream", None)
    if not callable(getattr(raw_stream, "shutdown", None)):
        # Early return: no socket to reach.
        return None
    # Normal return with the interrupter.
    return BedrockStreamInterrupter(raw_stream)
