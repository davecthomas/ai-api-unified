# ai_conversation_stream.py

"""
Shared parts of the engines' native conversation streams.

An engine streams a turn in three steps. It opens the provider's stream,
feeds each event to a TurnStreamRebuilder, and passes the response the
rebuilder put back together to the turn builder its blocking call uses. A
streamed turn therefore reads the same as a blocking one.

The rebuilders live beside their engines (ai_openai_streams.py,
ai_google_gemini_streams.py, ai_bedrock_streams.py) and import no provider
SDK. The `claude` engine has its own stream, which also resumes paused turns.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Any, NoReturn

from ..ai_base import (
    AIBaseCompletions,
    AIConversationStreamEvent,
    AiApiObservedCompletionsResultModel,
    AITokenUsage,
    AITurnResult,
    StreamInterrupter,
    stream_caller_left,
)
from ..ai_provider_exceptions import AiProviderRequestError
from ..middleware.observability_runtime import (
    AiApiCallResultSummaryModel,
    ObservabilityMetadataValue,
)
from ..middleware.stream_usage_estimate import StreamCharCounts

OPERATION_CONVERSATION_STREAMING: str = "send_conversation_streaming"
# Separates two blocks of thinking, as the turn builders join them.
STR_THINKING_SEPARATOR: str = "\n\n"


def parse_tool_input(str_json: str) -> dict[str, Any] | None:
    """
    The arguments of a streamed tool call, joined from its pieces.

    Returns:
        The arguments, {} for a call that sent none, or None when the text
        is not a JSON object: it was cut off, or the model wrote it wrong.
    """
    if not str_json.strip():
        # Early return: a tool with no arguments.
        return {}
    try:
        parsed: Any = json.loads(str_json)
    except json.JSONDecodeError:
        # Early return: cut off or malformed.
        return None
    # Normal return with the arguments, when they are an object.
    return parsed if isinstance(parsed, dict) else None


class TurnStreamRebuilder(ABC):
    """
    Turns a provider's stream events into the caller's events, and rebuilds
    the response the provider's blocking call would have returned.

    Args:
        str_provider: The provider's name, for error messages.
        str_engine: The engine token errors carry.
        str_terminal: What ends this provider's stream, for error messages.
    """

    def __init__(self, str_provider: str, str_engine: str, str_terminal: str) -> None:
        self.str_provider: str = str_provider
        self.str_engine: str = str_engine
        self.str_terminal: str = str_terminal
        # Text pieces sent to the caller.
        self.int_chunk_count: int = 0
        # Characters the model wrote: text, thinking, and tool call input.
        self.int_received_chars: int = 0
        # Why the model stopped, as the provider spells it.
        self.stop_reason: str | None = None
        # True once the provider said the turn is over.
        self.bool_ended: bool = False
        # True once the stream was read to its end.
        self.bool_completed: bool = False
        self._thinking_key: Any = None

    @abstractmethod
    def add(self, event: Any) -> Iterator[AIConversationStreamEvent]:
        """Takes one provider event; yields what it holds for the caller."""

    @abstractmethod
    def response(self) -> Any:
        """
        The rebuilt response, complete or as far as it got. A tool call
        whose arguments are incomplete carries none, so the turn builder can
        always read it; `incomplete_tool_calls` names the call.
        """

    @abstractmethod
    def incomplete_tool_calls(self) -> list[tuple[str, str]]:
        """
        The (name, id) of each tool call the caller must not run; see
        is_incomplete_call.
        """

    def is_incomplete_call(self, str_input: str, bool_last: bool) -> bool:
        """
        True when a tool call's arguments were not written to the end.

        Parsing alone proves nothing, because a call stopped before its
        first argument reads as a call with none. So the last call of a turn
        that ran out of room is always refused, and the last call of a turn
        a filter stopped is refused when it has no arguments.

        Args:
            str_input: The arguments received.
            bool_last: True for the last thing the turn wrote.
        """
        if parse_tool_input(str_input) is None:
            # Early return: cut off in the middle, or malformed.
            return True
        # Normal return with whether the stop could have cut the call short.
        return bool_last and (
            self.bool_cut_off or (self.bool_blocked and not str_input.strip())
        )

    @property
    def bool_cut_off(self) -> bool:
        """True when the turn hit the output limit or the context window."""
        # Normal return: engines whose provider reports it override this.
        return False

    @property
    def bool_blocked(self) -> bool:
        """True when the provider stopped the turn, for example a filter."""
        # Normal return: engines whose provider reports it override this.
        return False

    def count_received(self, value: Any) -> None:
        """Adds a piece the caller is not sent, such as tool call input."""
        if isinstance(value, str):
            self.int_received_chars += len(value)

    def text_event(self, str_text: Any) -> Iterator[AIConversationStreamEvent]:
        """Yields one text piece, unless it is empty."""
        if isinstance(str_text, str) and str_text:
            self.int_chunk_count += 1
            self.count_received(str_text)
            yield AIConversationStreamEvent(text=str_text)

    def thinking_event(
        self, str_thinking: Any, key: Any = ""
    ) -> Iterator[AIConversationStreamEvent]:
        """
        Yields one piece of thinking, unless it is empty.

        Args:
            str_thinking: The piece.
            key: Which block of thinking it belongs to. A new block starts
                with the separator the turn puts between blocks, so the
                pieces join to the turn's thinking_text.
        """
        if not isinstance(str_thinking, str) or not str_thinking:
            # Early return: nothing to send.
            return
        self.count_received(str_thinking)
        bool_new_block: bool = (
            self._thinking_key is not None and key != self._thinking_key
        )
        self._thinking_key = key
        yield AIConversationStreamEvent(
            thinking=(
                STR_THINKING_SEPARATOR + str_thinking
                if bool_new_block
                else str_thinking
            )
        )

    def raise_ended_early(self, usage: Any) -> NoReturn:
        """
        Refuses a stream that stopped before the provider ended the turn.

        Args:
            usage: The tokens reported so far, which the failed call is
                billed for.

        Raises:
            AiProviderRequestError: Always.
        """
        raise AiProviderRequestError(
            f"{self.str_provider}'s stream ended before {self.str_terminal}; "
            "the turn is incomplete.",
            provider_engine=self.str_engine,
            fallback_reason=None,
            usage=usage,
        )

    def raise_if_incomplete(self) -> None:
        """
        Refuses a finished turn with an incomplete tool call. Handing it over
        would let a caller run the tool on input the model never wrote.

        Raises:
            AiProviderRequestError: A tool call's arguments are incomplete.
        """
        list_incomplete: list[tuple[str, str]] = self.incomplete_tool_calls()
        if not list_incomplete:
            # Early return: every tool call is whole.
            return
        str_calls: str = ", ".join(
            f"{str_name} ({str_id})" for str_name, str_id in list_incomplete
        )
        str_hint: str = (
            " The turn hit max_response_tokens or the context window; raise "
            "max_response_tokens or shorten the history, and retry."
            if self.bool_cut_off
            else ""
        )
        raise AiProviderRequestError(
            f"{self.str_provider}'s streamed tool call input is incomplete for "
            f"{str_calls} (stop reason {self.stop_reason!r}).{str_hint}",
            provider_engine=self.str_engine,
            fallback_reason=None,
        )


@dataclass
class OpenTurnStream:
    """
    A provider stream that is open and ready to read.

    Attributes:
        events: The provider's events.
        close: Releases the connection, or None when there is nothing to do.
        interrupter: Wakes a thread blocked reading the stream. The engine
            registers it (register_stream_closer) when it opens the stream.
    """

    events: Iterable[Any]
    close: Callable[[], Any] | None = None
    interrupter: StreamInterrupter | None = None


def stream_conversation_turn(
    engine: AIBaseCompletions,
    *,
    rebuilder: TurnStreamRebuilder,
    callable_open: Callable[[], OpenTurnStream],
    callable_observe: Callable[
        [Any], AiApiObservedCompletionsResultModel[AITurnResult]
    ],
    callable_raise_error: Callable[[Exception], None],
    dict_input_metadata: dict[str, ObservabilityMetadataValue],
    callable_request_chars: Callable[[], int],
    legacy_caller_id: str | None = None,
) -> Iterator[AIConversationStreamEvent]:
    """
    Runs one streamed turn: opens the stream, passes its pieces on, meters
    the call, and yields the finished turn last.

    Nothing here retries, because retrying a partly read stream would repeat
    output. `callable_open` retries opening it, as the blocking call does.

    Args:
        engine: The engine serving the turn.
        rebuilder: Reads the provider's events.
        callable_open: Opens the provider's stream.
        callable_observe: The engine's blocking turn builder.
        callable_raise_error: Raises a transport error as its typed error,
            and returns for any other.
        dict_input_metadata: The call's request metadata, for logs.
        callable_request_chars: Counts the characters of text the request
            sent, for the estimate recorded when the caller leaves early.
        legacy_caller_id: The engine's configured caller, if it has one.

    Yields:
        Text and thinking pieces, then one event with the turn.
    """
    dict_input_metadata["response_streaming"] = True

    def _known_usage() -> AITokenUsage | None:
        """
        The billed tokens reported so far, or None when there are none: none
        yet, or a refusal the provider does not bill.
        """
        try:
            usage: AITokenUsage = callable_observe(
                rebuilder.response()
            ).return_value._usage_to_bill()
        except Exception:
            # Early return: a half-read response that cannot be built must
            # not hide the failure that cut it short.
            return None
        bool_known: bool = (
            usage.input_tokens is not None or usage.output_tokens is not None
        )
        # Normal return with the usage, when it counts anything.
        return usage if bool_known else None

    def _open_stream() -> Iterator[AIConversationStreamEvent]:
        try:
            opened: OpenTurnStream = callable_open()
        except Exception as exception:
            if stream_caller_left():
                raise GeneratorExit from exception
            callable_raise_error(exception)
            raise
        interrupt: StreamInterrupter | None = opened.interrupter
        try:
            # Loop over the provider's events so callers see each piece as it
            # arrives.
            for event in opened.events:
                for event_out in rebuilder.add(event):
                    yield event_out
                if interrupt is not None and rebuilder.bool_ended:
                    # Disarmed once the turn is over, before the SDK closes
                    # the response on its own: from that close on, the
                    # connection may carry another request.
                    interrupt.mark_closed()
        except Exception as exception:
            if stream_caller_left():
                # Not a failure: the read was interrupted because the caller
                # left. Ends the way a closed stream does.
                raise GeneratorExit from exception
            try:
                callable_raise_error(exception)
                raise
            except AiProviderRequestError as request_error:
                if request_error.usage is None:
                    # Gemini reports tokens as it goes, and a failed call is
                    # metered from its error.
                    request_error.usage = _known_usage()
                raise
        finally:
            if interrupt is not None:
                interrupt.mark_closed()
            # Release the connection, also when the caller stops early.
            if opened.close is not None:
                try:
                    opened.close()
                except Exception:
                    pass
        if not rebuilder.bool_ended:
            if stream_caller_left():
                # An interrupted read can also look like the end of the body.
                raise GeneratorExit
            rebuilder.raise_ended_early(_known_usage())
        rebuilder.bool_completed = True

    def _build_summary(provider_elapsed_ms: float) -> AiApiCallResultSummaryModel:
        # Normal return with the summary built from the rebuilt response.
        return engine._build_streaming_completions_observability_result_summary(
            observed_result=callable_observe(rebuilder.response()),
            provider_elapsed_ms=provider_elapsed_ms,
            int_chunk_count=rebuilder.int_chunk_count,
            bool_stream_completed=rebuilder.bool_completed,
        )

    def _events() -> Iterator[AIConversationStreamEvent]:
        yield from engine._execute_streaming_provider_call_with_observability(
            operation=OPERATION_CONVERSATION_STREAMING,
            dict_input_metadata=dict_input_metadata,
            callable_open_stream=_open_stream,
            callable_build_result_summary=_build_summary,
            legacy_caller_id=legacy_caller_id,
            callable_char_counts=lambda: StreamCharCounts(
                int_request=callable_request_chars(),
                int_received=rebuilder.int_received_chars,
            ),
        )
        # Refused after metering, so the tokens are still counted.
        rebuilder.raise_if_incomplete()
        # The turn comes last, once the call has been metered.
        yield AIConversationStreamEvent(
            turn=callable_observe(rebuilder.response()).return_value
        )

    # One cost scope spans the call and the checks after it, so a refused
    # turn reports a billed request that failed.
    yield from engine._stream_with_request_cost_scope(
        OPERATION_CONVERSATION_STREAMING, _events
    )
