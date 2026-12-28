# speech_answer.py
"""
What a provider reported about the speech call now running.

An engine notes it while the call runs, and AIVoiceBase puts it on the call's
event and cost record. It is kept in a context variable because the engine
code that sees the provider's response returns only audio.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field, replace
from decimal import Decimal

from ai_api_unified.middleware.observability_runtime import (
    TOKEN_COUNT_SOURCE_ESTIMATED,
    TOKEN_COUNT_SOURCE_PROVIDER,
    AiApiCallResultSummaryModel,
)
from ai_api_unified.middleware.request_cost import (
    note_answer_details,
    note_billed_answers,
)


_LOGGER: logging.Logger = logging.getLogger(__name__)


@dataclass
class SpeechAnswer:
    """
    One speech call's usage and cost, as far as they are known.

    Attributes:
        input_tokens: Text tokens the model read.
        output_tokens: Audio tokens it spoke.
        tokens_estimated: True when the library worked the counts out itself.
        usd_cost: The cost of a call billed by the character. A call with
            token counts is priced from those instead.
        cost_source: Where that price was read.
        reported: `provider_reported_model` and `provider_response_id`.
        billed: True once audio arrived, for a call whose cost is unknown.
    """

    input_tokens: int | None = None
    output_tokens: int | None = None
    tokens_estimated: bool = False
    usd_cost: Decimal | None = None
    cost_source: str | None = None
    reported: dict[str, str | None] = field(default_factory=dict)
    billed: bool = False

    @property
    def has_tokens(self) -> bool:
        """Whether either token count is known."""
        # Normal return with whether there is a count.
        return self.input_tokens is not None or self.output_tokens is not None

    def on_summary(
        self, summary: AiApiCallResultSummaryModel, *, bool_completed: bool = True
    ) -> AiApiCallResultSummaryModel:
        """
        The call's summary with this answer on it.

        Args:
            summary: The summary built from the audio alone.
            bool_completed: False when the caller stopped a stream early. The
                counts are then those at the last chunk read, so the cost is
                marked as an estimate.
        """
        if self.reported:
            summary = replace(summary, **self.reported)
        if self.usd_cost is not None:
            summary = replace(
                summary,
                provider_reported_usd_cost=self.usd_cost,
                provider_reported_cost_source=self.cost_source,
            )
        if not self.has_tokens:
            # Early return: nothing was counted.
            return summary
        str_source: str = (
            TOKEN_COUNT_SOURCE_ESTIMATED
            if self.tokens_estimated or not bool_completed
            else TOKEN_COUNT_SOURCE_PROVIDER
        )
        # Normal return with the counts the cost is computed from.
        return replace(
            summary,
            input_token_count=self.input_tokens,
            input_token_count_source=str_source,
            output_token_count=self.output_tokens,
            output_token_count_source=str_source,
            provider_prompt_tokens=self.input_tokens,
            provider_completion_tokens=self.output_tokens,
            provider_total_tokens=(self.input_tokens or 0) + (self.output_tokens or 0),
        )

    def on_failure(self, exception: Exception) -> None:
        """Notes on a failed call what the provider had already billed."""
        dict_details: dict[str, str | None] = dict(self.reported)
        if self.tokens_estimated:
            dict_details["input_token_count_source"] = TOKEN_COUNT_SOURCE_ESTIMATED
            dict_details["output_token_count_source"] = TOKEN_COUNT_SOURCE_ESTIMATED
        note_answer_details(exception, dict_details)
        if self.has_tokens:
            from ai_api_unified.ai_base import AITokenUsage

            note_billed_answers(
                exception,
                [
                    AITokenUsage(
                        input_tokens=self.input_tokens,
                        output_tokens=self.output_tokens,
                    )
                ],
            )
        elif self.usd_cost is not None:
            note_reported_cost(exception, self.usd_cost, self.cost_source)
        elif self.billed:
            note_billed_answers(exception, [None])
        # Normal return after noting what is known, if anything.
        return None


def note_reported_cost(
    exception: Exception, usd_cost: Decimal, str_source: str | None
) -> None:
    """Puts a cost on a failure, where the cost record reads it."""
    vars(exception).update(reported_usd_cost=usd_cost, reported_cost_source=str_source)
    # Normal return after noting the cost.
    return None


_SPEECH_ANSWER: ContextVar[SpeechAnswer | None] = ContextVar(
    "ai_api_unified_speech_answer", default=None
)


@contextmanager
def speech_answer_scope() -> Iterator[SpeechAnswer]:
    """Opens the holder for one speech call."""
    answer: SpeechAnswer = SpeechAnswer()
    token: Token[SpeechAnswer | None] = _SPEECH_ANSWER.set(answer)
    try:
        yield answer
    finally:
        try:
            _SPEECH_ANSWER.reset(token)
        except ValueError:
            # A stream closed from another context; that one never saw it.
            _LOGGER.debug("speech_answer_reset_in_other_context")


def current_speech_answer() -> SpeechAnswer:
    """
    The running call's holder, or an unread one outside a call. A stream
    reads it once, when it opens: by its next chunk the caller may have
    another speech call open, whose holder this would return.
    """
    # Normal return with the holder.
    return _SPEECH_ANSWER.get() or SpeechAnswer()
