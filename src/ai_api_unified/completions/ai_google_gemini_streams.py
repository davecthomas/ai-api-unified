# ai_google_gemini_streams.py

"""
Rebuilds a Gemini response from its stream, and lets a cancelled caller wake
a thread blocked reading that stream.

google-genai streams through a plain generator, which exposes no connection.
A hook on the SDK's HTTP client notes the response each streamed call opens,
so the interrupter can reach its socket.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextvars import ContextVar
from types import SimpleNamespace
from typing import Any

from ..ai_base import AIConversationStreamEvent, StreamInterrupter
from .ai_conversation_stream import TurnStreamRebuilder

# The finish reason that means the turn hit its output limit.
STR_MAX_TOKENS_MARKER: str = "MAX_TOKENS"


class GeminiTurnRebuilder(TurnStreamRebuilder):
    """
    Rebuilds one generate_content response from its chunks.

    Text split across chunks becomes one part again. A part with a thought
    signature stays a part of its own, because Gemini checks the signature
    against the part it came with when the turn is replayed.
    """

    def __init__(self, str_provider: str, str_engine: str) -> None:
        super().__init__(str_provider, str_engine, "a finish_reason")
        self.list_parts: list[Any] = []
        self.finish_reason: Any = None
        self.usage_metadata: Any = None
        # The answer's id and model version, which the chunks repeat.
        self.str_response_id: str | None = None
        self.str_model_version: str | None = None
        self.bool_candidate: bool = False
        self.list_grounding_chunks: list[Any] = []
        self.list_search_queries: list[Any] = []
        self.list_url_metadata: list[Any] = []
        # Calls that arrived in pieces, which this class does not join. Vertex
        # AI sends them only for an option in tool_config, which the library
        # does not set and a caller cannot.
        self.list_partial_calls: list[tuple[str, str]] = []

    @property
    def bool_cut_off(self) -> bool:
        # Normal return with whether the output limit ended the turn.
        return STR_MAX_TOKENS_MARKER in str(self.stop_reason or "")

    def add(self, event: Any) -> Iterator[AIConversationStreamEvent]:
        if getattr(event, "usage_metadata", None) is not None:
            # Each chunk reports the running total.
            self.usage_metadata = event.usage_metadata
        str_id: Any = getattr(event, "response_id", None)
        if isinstance(str_id, str) and str_id:
            self.str_response_id = str_id
        str_version: Any = getattr(event, "model_version", None)
        if isinstance(str_version, str) and str_version:
            self.str_model_version = str_version
        feedback: Any = getattr(event, "prompt_feedback", None)
        if getattr(feedback, "block_reason", None) is not None:
            # A blocked prompt has no candidate and no finish reason.
            self.bool_ended = True
        list_candidates: list[Any] = list(getattr(event, "candidates", None) or [])
        if not list_candidates:
            # Early return: a chunk with usage or feedback only.
            return
        candidate: Any = list_candidates[0]
        self.bool_candidate = True
        self._add_metadata(candidate)
        # Loop over the chunk's parts, in order.
        for part in getattr(getattr(candidate, "content", None), "parts", None) or []:
            yield from self._add_part(part)
        if getattr(candidate, "finish_reason", None) is not None:
            self.finish_reason = candidate.finish_reason
            self.stop_reason = str(candidate.finish_reason)
            self.bool_ended = True

    def _add_part(self, part: Any) -> Iterator[AIConversationStreamEvent]:
        """Joins one part onto the turn and yields its text."""
        str_text: Any = getattr(part, "text", None)
        bool_thought: bool = getattr(part, "thought", None) is True
        if not self._has_content(part):
            # Early return: an empty piece, as the last chunk often has.
            # Gemini refuses a part with no data when the turn is replayed.
            return
        if self._is_plain_text(part):
            last_part: Any = self.list_parts[-1] if self.list_parts else None
            if (
                last_part is not None
                and self._is_plain_text(last_part)
                and (getattr(last_part, "thought", None) is True) == bool_thought
            ):
                self.list_parts[-1] = last_part.model_copy(
                    update={"text": last_part.text + str_text}
                )
            else:
                self.list_parts.append(part)
        else:
            self.list_parts.append(part)
            function_call: Any = getattr(part, "function_call", None)
            if function_call is not None and (
                getattr(function_call, "will_continue", None)
                or getattr(function_call, "partial_args", None)
            ):
                self.list_partial_calls.append(self._call_name_and_id(part))
        if bool_thought:
            yield from self.thinking_event(str_text, key=len(self.list_parts))
        else:
            yield from self.text_event(str_text)

    @staticmethod
    def _has_content(part: Any) -> bool:
        """True for a part that holds anything beside the thought flag."""
        # Normal return with whether any field is set.
        return any(
            getattr(part, str_field, None) not in (None, "")
            for str_field in type(part).model_fields
            if str_field != "thought"
        )

    @staticmethod
    def _is_plain_text(part: Any) -> bool:
        """True for a part that holds text and nothing else."""
        # Normal return with whether every other field is unset.
        return isinstance(getattr(part, "text", None), str) and not any(
            getattr(part, str_field, None)
            for str_field in type(part).model_fields
            if str_field not in ("text", "thought")
        )

    def _add_metadata(self, candidate: Any) -> None:
        """Keeps what the built-in tools report, from every chunk."""
        grounding: Any = getattr(candidate, "grounding_metadata", None)
        url_context: Any = getattr(candidate, "url_context_metadata", None)
        self.list_grounding_chunks = self._joined(
            self.list_grounding_chunks, getattr(grounding, "grounding_chunks", None)
        )
        self.list_search_queries = self._joined(
            self.list_search_queries, getattr(grounding, "web_search_queries", None)
        )
        self.list_url_metadata = self._joined(
            self.list_url_metadata, getattr(url_context, "url_metadata", None)
        )

    @staticmethod
    def _joined(list_known: list[Any], list_new: list[Any] | None) -> list[Any]:
        """
        The entries seen so far with a chunk's added. A chunk may repeat the
        earlier entries, which must not count twice.
        """
        if not list_new:
            # Early return: the chunk has none.
            return list_known
        if list_new[: len(list_known)] == list_known:
            # Early return: the chunk lists everything so far.
            return list(list_new)
        # Normal return with the entries not seen yet appended.
        return [*list_known, *(entry for entry in list_new if entry not in list_known)]

    @staticmethod
    def _call_name_and_id(part: Any) -> tuple[str, str]:
        """The name and id of a part's function call."""
        # Normal return with both as strings.
        return (
            str(getattr(part.function_call, "name", "") or ""),
            str(getattr(part.function_call, "id", "") or ""),
        )

    def incomplete_tool_calls(self) -> list[tuple[str, str]]:
        list_calls: list[tuple[str, str]] = list(self.list_partial_calls)
        if (
            self.bool_cut_off
            and self.list_parts
            and getattr(self.list_parts[-1], "function_call", None) is not None
        ):
            tuple_last: tuple[str, str] = self._call_name_and_id(self.list_parts[-1])
            if tuple_last not in list_calls:
                list_calls.append(tuple_last)
        # Normal return with the calls the caller must not run.
        return list_calls

    def response(self) -> Any:
        candidate: SimpleNamespace = SimpleNamespace(
            content=SimpleNamespace(parts=list(self.list_parts)),
            finish_reason=self.finish_reason,
            grounding_metadata=SimpleNamespace(
                grounding_chunks=self.list_grounding_chunks,
                web_search_queries=self.list_search_queries,
            ),
            url_context_metadata=SimpleNamespace(url_metadata=self.list_url_metadata),
        )
        # Normal return with a generate_content response's shape.
        return SimpleNamespace(
            candidates=[candidate] if self.bool_candidate else [],
            usage_metadata=self.usage_metadata,
            response_id=self.str_response_id,
            model_version=self.str_model_version,
        )


class GeminiStreamCancelled(Exception):
    """Stops the SDK from sending a request for a stream the caller left."""


class GeminiStreamInterrupter(StreamInterrupter):
    """
    Wakes a thread blocked reading a Gemini stream, and stops the SDK from
    reconnecting afterwards: it resumes a stream whose connection drops, and
    an interrupted one looks the same to it.
    """

    def __init__(self) -> None:
        super().__init__(self._extra_info)
        # The newest response the stream opened; a resumed stream has more
        # than one.
        self.response: Any = None

    def _extra_info(self, str_name: str) -> Any:
        """Reads from the open response's connection, when there is one."""
        if self.response is None or getattr(self.response, "is_closed", False):
            # Early return: the connection may belong to another request.
            return None
        extensions: Any = getattr(self.response, "extensions", None)
        network_stream: Any = (
            extensions.get("network_stream") if isinstance(extensions, dict) else None
        )
        get_extra_info: Any = getattr(network_stream, "get_extra_info", None)
        # Normal return with the value, or None when it cannot be reached.
        return get_extra_info(str_name) if callable(get_extra_info) else None

    def attach(self, response: Any) -> None:
        """
        Takes the response the stream just opened, or refuses it when the
        caller has left. The lock orders this with an interrupt, which then
        either finds the response or is seen here.

        Raises:
            GeminiStreamCancelled: The caller stopped reading. Raised in the
                HTTP client's hook, it makes the client close the response.
        """
        with self._lock:
            if self.bool_interrupted:
                raise GeminiStreamCancelled("The caller stopped reading this stream.")
            self.response = response

    def close_response(self) -> None:
        """Releases the connection the stream still holds."""
        close: Any = getattr(self.response, "close", None)
        if callable(close):
            close()


# The stream this context is reading, for the HTTP client's hooks. None for
# every other request the client sends.
GEMINI_OPEN_STREAM: ContextVar[GeminiStreamInterrupter | None] = ContextVar(
    "ai_api_unified_gemini_open_stream", default=None
)
_LOCK_HOOKS: threading.Lock = threading.Lock()


def _before_request(_: Any) -> None:
    """Refuses a reconnect once the caller has left the stream."""
    interrupter: GeminiStreamInterrupter | None = GEMINI_OPEN_STREAM.get()
    if interrupter is not None and interrupter.bool_interrupted:
        raise GeminiStreamCancelled("The caller stopped reading this stream.")


def _after_response(response: Any) -> None:
    """Notes the response a streamed call opened."""
    interrupter: GeminiStreamInterrupter | None = GEMINI_OPEN_STREAM.get()
    if interrupter is not None:
        interrupter.attach(response)


def install_stream_hooks(client: Any) -> None:
    """
    Adds the two hooks to a google-genai client's HTTP client, once.

    The HTTP client is private to the SDK. When it cannot be reached (a
    later SDK, or the requests-based client of a mutual TLS setup), streams
    work the same, but a cancelled caller waits for the next chunk.
    """
    http_client: Any = getattr(
        getattr(client, "_api_client", None), "_httpx_client", None
    )
    dict_hooks: Any = getattr(http_client, "event_hooks", None)
    if not isinstance(dict_hooks, dict):
        # Early return: no httpx client to hook.
        return
    with _LOCK_HOOKS:
        if _after_response not in dict_hooks.get("response", []):
            http_client.event_hooks = {
                "request": [*dict_hooks.get("request", []), _before_request],
                "response": [*dict_hooks.get("response", []), _after_response],
            }


def read_with_interrupter(
    iterator: Iterator[Any], interrupter: GeminiStreamInterrupter
) -> Iterator[Any]:
    """
    Reads a google-genai stream with its interrupter in reach of the hooks.

    The SDK sends requests while the stream is read, so the interrupter is
    set around each step, and never while the caller holds a chunk.
    """
    # Loop over the stream's chunks.
    while True:
        token = GEMINI_OPEN_STREAM.set(interrupter)
        try:
            chunk: Any = next(iterator)
        except StopIteration:
            # Early return: the stream is exhausted.
            return
        finally:
            GEMINI_OPEN_STREAM.reset(token)
        yield chunk
