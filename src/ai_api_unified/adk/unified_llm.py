# unified_llm.py
"""
UnifiedLlm: the ADK model class that calls ai-api-unified in process.

Google ADK talks to models only through a `BaseLlm` subclass. This one hands
each ADK request to an ai-api-unified completions client, so an ADK agent
gets everything that client does: complexity routing, falling back to the
next model, cost reporting, and the models.json allow and deny lists.

It keeps nothing between calls. Each turn's replay data travels inside the
response content, which ADK saves with the session and sends back on the
next call (see adk_response.py). A new UnifiedLlm on any server can continue
a conversation, as long as the session lives in a store every server reads.

Usage:

    from google.adk.agents import LlmAgent
    from ai_api_unified.adk import UnifiedLlm

    agent = LlmAgent(name="helper", model=UnifiedLlm(), tools=[...])

`UnifiedLlm()` builds its client from the process configuration
(models.json and the environment), the same as
`AIFactory.get_ai_completions_client()`. Pass `client=` to share a client
across agents, or `factory_options=` for per-agent settings, such as a
`config=` models document for an agent with its own model list.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import Any, Final

from google.adk.models import LlmCapabilities
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from pydantic import Field, PrivateAttr

from ..ai_base import (
    PROVIDER_OPTION_MODEL,
    AIBaseCompletions,
    AIConversationStreamEvent,
    AIStructuredOutputResult,
    AITurnResult,
)
from ..ai_factory import AIFactory
from ..completions.ai_fallback_completions import AiFallbackCompletions
from ..completions.ai_router_completions import AiRouterCompletions
from .adk_request import AdkCallInput, call_input
from .adk_response import partial_response, structured_response, turn_response

# The model name ADK shows for this class, and the prefix of a pinned one:
# "ai-api-unified/claude:claude-sonnet-4-5" pins every call to that model.
MODEL_NAME: Final[str] = "ai-api-unified"
_PIN_PREFIX: Final[str] = f"{MODEL_NAME}/"


class UnifiedLlm(BaseLlm):
    """
    ADK model class backed by an ai-api-unified completions client.

    Attributes:
        model: The name ADK shows. "ai-api-unified" uses the client's own
            routing; "ai-api-unified/<engine>:<model>" pins every call to
            one model, which still falls back along the client's chain.
        client: The completions client to call. When None, one is built
            on first use with `factory_options`.
        factory_options: Keyword arguments for
            `AIFactory.get_ai_completions_client` when `client` is None.
        provider_options: Options sent with every call, under the ones a
            request sets. `{"retry_policy": "none"}` turns off the provider
            SDK's own retries, for a caller that retries itself.
        request_timeout_seconds: Per-call timeout when the request sets none.
        max_response_tokens: Output budget when the request sets none.
    """

    model: str = MODEL_NAME
    client: AIBaseCompletions | None = None
    factory_options: dict[str, Any] = Field(default_factory=dict)
    provider_options: dict[str, Any] = Field(default_factory=dict)
    request_timeout_seconds: float | None = None
    max_response_tokens: int | None = None

    _built_client: AIBaseCompletions | None = PrivateAttr(default=None)

    @classmethod
    def supported_models(cls) -> list[str]:
        """Model names ADK's LLMRegistry resolves to this class."""
        # Normal return with the plain and pinned name patterns.
        return [rf"{MODEL_NAME}(/.+)?"]

    @property
    def capabilities(self) -> LlmCapabilities:
        """
        What ADK may ask of this model.

        A conversation with tools cannot also take a response schema, so
        ADK adds its own set_model_response tool when an agent has both.
        """
        # Normal return with the declared capabilities.
        return LlmCapabilities(output_schema_and_tools=False)

    def completions_client(self) -> AIBaseCompletions:
        """
        The client this model calls, built on first use when none was given.

        Returns:
            The ai-api-unified completions client.
        """
        if self.client is not None:
            # Early return with the client the caller supplied.
            return self.client
        if self._built_client is None:
            self._built_client = AIFactory.get_ai_completions_client(
                **self.factory_options
            )
        # Normal return with the built client.
        return self._built_client

    def _pinned_model(self) -> str | None:
        """The `engine:model` every call is pinned to, or None."""
        # Normal return with the pin from the model name, when there is one.
        return (
            self.model[len(_PIN_PREFIX) :]
            if self.model.startswith(_PIN_PREFIX)
            else None
        )

    def _call_options(self, call: AdkCallInput) -> dict[str, Any] | None:
        """This model's provider options, the request's, and the model pin."""
        dict_options: dict[str, Any] = {
            **self.provider_options,
            **call.provider_options,
        }
        str_pin: str | None = self._pinned_model()
        if str_pin is not None:
            dict_options[PROVIDER_OPTION_MODEL] = str_pin
        # Normal return with the merged options, or None when there are none.
        return dict_options or None

    @staticmethod
    def _shape_clients(
        client: AIBaseCompletions, str_pin: str | None
    ) -> tuple[AIBaseCompletions, AIBaseCompletions]:
        """
        The clients whose shapes a call's history and its turn take.

        A chain or a router picks the engine from the history's shape and
        from the turn's route stamp, so it serves both. A single engine
        pinned to another model serves the call through a chain of the
        pinned model, then itself: the history takes the pinned model's
        shapes, and the turn goes through that chain, which reads its route
        stamp.

        Args:
            client: The client the call is sent to.
            str_pin: The call's `engine:model` pin, or None.

        Returns:
            (the client that shapes history and tool results, the client
            that shapes the turn's replay token).

        Raises:
            ValueError: A malformed or unknown pin.
            AiProviderConfigurationError: The client cannot serve the pin.
        """
        if str_pin is None or isinstance(
            client, (AiFallbackCompletions, AiRouterCompletions)
        ):
            # Early return: the client routes shapes itself.
            return client, client
        pin, target = client._model_pin_for_call(str_pin)
        if not isinstance(target, AiFallbackCompletions):
            # Early return: the pin names this client's own model.
            return client, client
        client_pinned: AIBaseCompletions | None = target._client_at(
            target._pin_index(pin)
        )
        # Normal return with the pinned model for history, its chain for turns.
        return client_pinned or client, target

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        """
        Runs one model turn through ai-api-unified.

        Args:
            llm_request: ADK's request: the conversation, tools, and settings.
            stream: When True, yields partial responses as the model writes,
                then one final response with the whole turn. A pinned model
                answers in one response, since the library streams no pinned
                call.

        Yields:
            ADK responses for the turn; the last one has partial=False.

        Raises:
            ValueError: When the request uses something the library cannot
                send, such as a file by URI.
            AiProviderRequestError: When every model the client may use
                failed; its fallback_reason says why.
        """
        self._maybe_append_user_content(llm_request)
        client: AIBaseCompletions = self.completions_client()
        client_history, client_turn = self._shape_clients(client, self._pinned_model())
        call: AdkCallInput = call_input(
            client_history, llm_request.contents, llm_request.config
        )
        dict_options: dict[str, Any] | None = self._call_options(call)
        float_timeout: float | None = (
            call.request_timeout_seconds or self.request_timeout_seconds
        )
        int_max_tokens: int | None = (
            call.max_response_tokens or self.max_response_tokens
        )
        if call.response_schema is not None and not call.tools:
            if call.builtin_tools:
                raise ValueError(
                    "UnifiedLlm cannot combine an output schema with built-in "
                    "tools: structured output takes no tools. Drop the "
                    "output_schema, or the built-in tools."
                )
            dict_structured_kwargs: dict[str, Any] = {}
            if int_max_tokens is not None:
                dict_structured_kwargs["max_response_tokens"] = int_max_tokens
            result: AIStructuredOutputResult = await client.asend_structured_output(
                response_schema=call.response_schema,
                system_prompt=call.system_prompt,
                messages=call.messages,
                request_timeout_seconds=float_timeout,
                provider_options=dict_options,
                temperature=call.temperature,
                **dict_structured_kwargs,
            )
            yield structured_response(result)
            # Early return: a structured answer is one response.
            return
        dict_kwargs: dict[str, Any] = {
            "tools": call.tools or None,
            "tool_choice": call.tool_choice,
            "max_response_tokens": int_max_tokens,
            "request_timeout_seconds": float_timeout,
            "provider_options": dict_options,
            "temperature": call.temperature,
        }
        if call.builtin_tools:
            dict_kwargs["builtin_tools"] = call.builtin_tools
        bool_pinned: bool = dict_options is not None and (
            PROVIDER_OPTION_MODEL in dict_options
        )
        if stream and not bool_pinned:
            event: AIConversationStreamEvent
            async for event in client.asend_conversation_streaming(
                call.system_prompt, call.messages, **dict_kwargs
            ):
                if event.turn is not None:
                    yield turn_response(client_turn, event.turn)
                elif event.text:
                    yield partial_response(event.text, bool_thought=False)
                elif event.thinking:
                    yield partial_response(event.thinking, bool_thought=True)
            # Early return after the streamed turn.
            return
        turn: AITurnResult = await client.asend_conversation(
            call.system_prompt, call.messages, **dict_kwargs
        )
        yield turn_response(client_turn, turn)
