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

The build runs on a worker thread on the first call, so the event loop
keeps serving other requests. Instances on the same event loop with the same
`factory_options` share the client one of them built, so an app that makes
a new UnifiedLlm per turn builds the client once. A shared client is rebuilt
when the process models.json changes, and dropped when its loop closes.
"""

from __future__ import annotations

import asyncio
import json
import threading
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
from ..util.env_settings import EnvSettings
from .adk_request import AdkCallInput, call_input
from .adk_response import partial_response, structured_response, turn_response

# The model name ADK shows for this class, and the prefix of a pinned one:
# "ai-api-unified/claude:claude-sonnet-4-5" pins every call to that model.
MODEL_NAME: Final[str] = "ai-api-unified"
_PIN_PREFIX: Final[str] = f"{MODEL_NAME}/"

# Clients built for UnifiedLlm instances, by event loop, then by
# (factory_options as JSON, id of the process models config). A client's
# async connections belong to the loop that first used them, so only
# instances on that loop share it. Each entry keeps its config object, so the
# id in its key cannot be reused while the entry exists.
_dict_shared_clients: dict[
    asyncio.AbstractEventLoop,
    dict[tuple[str, int], tuple[Any, AIBaseCompletions]],
] = {}
# Held on a worker thread while a client is found or built, so calls that
# start at once build one client.
_lock_clients: Final[threading.Lock] = threading.Lock()


def _options_key(dict_factory_options: dict[str, Any]) -> str | None:
    """factory_options as sorted JSON, or None when a value is not JSON."""
    try:
        # Normal return with the options' stable text form.
        return json.dumps(dict_factory_options, sort_keys=True)
    except (TypeError, ValueError):
        # Early return: an object option, such as a config model, is not shared.
        return None


def _clear_shared_clients() -> None:
    """Forgets every shared client (tests, or a deliberate rebuild)."""
    with _lock_clients:
        _dict_shared_clients.clear()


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

    async def _acompletions_client(self) -> AIBaseCompletions:
        """
        Async twin of completions_client: the client is found or built on a
        worker thread, since a first build loads provider SDKs and reads the
        config, which takes about a second.

        Returns:
            The ai-api-unified completions client.
        """
        if self.client is not None:
            # Early return with the client the caller supplied.
            return self.client
        if self._built_client is not None:
            # Early return with the client this instance already has.
            return self._built_client
        loop: asyncio.AbstractEventLoop = asyncio.get_running_loop()
        # Normal return with the shared or newly built client.
        return await asyncio.to_thread(self._find_or_build_client, loop)

    def _find_or_build_client(
        self, loop: asyncio.AbstractEventLoop
    ) -> AIBaseCompletions:
        """
        Runs on a worker thread: this instance's client, from the loop's
        shared clients when one matches, else newly built.

        Args:
            loop: The event loop the client's calls run on.

        Returns:
            The completions client, also kept on this instance.
        """
        with _lock_clients:
            if self._built_client is None:
                self._built_client = self._shared_client(loop)
            # Normal return with the instance's client.
            return self._built_client

    def _shared_client(self, loop: asyncio.AbstractEventLoop) -> AIBaseCompletions:
        """
        The loop's shared client for this instance's factory_options, built
        when there is none or the process models.json changed. Runs with
        _lock_clients held.

        Args:
            loop: The event loop the client's calls run on.

        Returns:
            The completions client.
        """
        str_options: str | None = _options_key(self.factory_options)
        if str_options is None:
            # Early return with a client of this instance's own.
            return AIFactory.get_ai_completions_client(**self.factory_options)
        for loop_closed in [each for each in _dict_shared_clients if each.is_closed()]:
            del _dict_shared_clients[loop_closed]
        config: Any = EnvSettings().get_models_config()
        dict_loop: dict[tuple[str, int], tuple[Any, AIBaseCompletions]] = (
            _dict_shared_clients.setdefault(loop, {})
        )
        key: tuple[str, int] = (str_options, id(config))
        if key not in dict_loop:
            for key_stale in [each for each in dict_loop if each[0] == str_options]:
                del dict_loop[key_stale]
            dict_loop[key] = (
                config,
                AIFactory.get_ai_completions_client(**self.factory_options),
            )
        # Normal return with the shared client.
        return dict_loop[key][1]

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
    def _shape_client(
        client: AIBaseCompletions, str_pin: str | None
    ) -> AIBaseCompletions:
        """
        The client that shapes a call's history, tool results, and turn.

        A pinned call runs on a fallback chain: the client's own when it is
        one, else the chain a single engine builds of the pinned model then
        itself. That chain picks each tool result's engine from the
        history's shape and each turn's from its route stamp, pinned model
        included, so a turn the fallback served keeps its own shape. The
        pinned model is built here, before the history is read.

        Args:
            client: The client the call is sent to.
            str_pin: The call's `engine:model` pin, or None.

        Returns:
            The client to shape history and turns with.

        Raises:
            ValueError: A malformed or unknown pin.
            AiProviderConfigurationError: The client cannot serve the pin.
        """
        if str_pin is None or isinstance(client, AiRouterCompletions):
            # Early return: the client routes shapes itself.
            return client
        pin, target = client._model_pin_for_call(str_pin)
        if isinstance(target, AiFallbackCompletions):
            target._pin_index(pin)
        # Normal return with the chain that serves the pin, or the client.
        return target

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
                call, and so does a turn while PII redaction covers output.

        Yields:
            ADK responses for the turn; the last one has partial=False.

        Raises:
            ValueError: When the request uses something the library cannot
                send, such as a file by URI.
            AiProviderRequestError: When every model the client may use
                failed; its fallback_reason says why.
        """
        self._maybe_append_user_content(llm_request)
        client: AIBaseCompletions = await self._acompletions_client()
        str_pin: str | None = self._pinned_model()
        # A pin's first call builds the pinned model, so shaping runs on a
        # worker thread too; an unpinned call shapes nothing.
        client_shape: AIBaseCompletions = (
            client
            if str_pin is None
            else await asyncio.to_thread(self._shape_client, client, str_pin)
        )
        call: AdkCallInput = call_input(
            client_shape, llm_request.contents, llm_request.config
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
        # Output redaction cannot cover a stream, so such a turn answers in
        # one response, as a pinned one does.
        bool_redacts_output: bool = bool(client._output_redaction_on())
        if stream and not bool_pinned and not bool_redacts_output:
            event: AIConversationStreamEvent
            async for event in client.asend_conversation_streaming(
                call.system_prompt, call.messages, **dict_kwargs
            ):
                if event.turn is not None:
                    yield turn_response(client_shape, event.turn)
                elif event.text:
                    yield partial_response(event.text, bool_thought=False)
                elif event.thinking:
                    yield partial_response(event.thinking, bool_thought=True)
            # Early return after the streamed turn.
            return
        turn: AITurnResult = await client.asend_conversation(
            call.system_prompt, call.messages, **dict_kwargs
        )
        yield turn_response(client_shape, turn)
