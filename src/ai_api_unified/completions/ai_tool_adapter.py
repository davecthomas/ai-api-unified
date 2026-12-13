# ai_tool_adapter.py
"""
Tool adapters: one provider API's side of tool calling.

The library's tool types are provider-neutral: AITool and AIToolCall for a
caller's own tools, AIBuiltinTool for the tools a provider defines. Each
provider API names and shapes them its own way. A tool adapter holds that
mapping for one API, in four parts:

- the catalog: the built-in tools a model offers and the options each takes
  (`specs`);
- the request: the provider's tool definitions for a call's own tools and
  built-in tools, and any other request field or beta flag they need
  (`caller_tools`, `builtin_request`);
- the reading: what the provider's tools did during a turn (`report`), and
  the calls a built-in tool hands the caller to run (`builtin_kind_of_call`,
  `typed_tool_calls`);
- the answer: the provider's shape for the result of a call the caller ran
  (`tool_result_message`).

An engine names its adapter in `TOOL_ADAPTER` and delegates to it, so the
catalog an engine advertises and the requests it builds come from one table.

Adapters: ai_anthropic_tools.py (Messages API), ai_openai_responses_tools.py
(Responses API), ai_google_gemini_tools.py (generateContent), and
ai_bedrock_tools.py (Converse).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar
from urllib.parse import urlparse

from ..builtin_tools import (
    OPTION_ALLOWED_DOMAINS,
    OPTION_BLOCKED_DOMAINS,
    OPTION_MAX_USES,
    AIBuiltinTool,
    AIBuiltinToolKind,
    AIBuiltinToolOptionSpec,
    AIBuiltinToolPolicy,
    AIBuiltinToolReport,
    AIBuiltinToolRunsOn,
    AIBuiltinToolSpec,
)

# Option value types, as AIBuiltinToolOptionSpec.type names them.
TYPE_INTEGER: str = "integer"
TYPE_NUMBER: str = "number"
TYPE_STRING: str = "string"
TYPE_BOOLEAN: str = "boolean"
TYPE_STRING_LIST: str = "string_list"
TYPE_OBJECT: str = "object"
TYPE_OBJECT_LIST: str = "object_list"

# The typed options, described once for every adapter that offers them.
OPTION_SPEC_MAX_USES: AIBuiltinToolOptionSpec = AIBuiltinToolOptionSpec(
    name=OPTION_MAX_USES,
    type=TYPE_INTEGER,
    description="Most times the model may use the tool in the call.",
)
OPTION_SPEC_ALLOWED_DOMAINS: AIBuiltinToolOptionSpec = AIBuiltinToolOptionSpec(
    name=OPTION_ALLOWED_DOMAINS,
    type=TYPE_STRING_LIST,
    description="Only these domains are used. Not with blocked_domains.",
)
OPTION_SPEC_BLOCKED_DOMAINS: AIBuiltinToolOptionSpec = AIBuiltinToolOptionSpec(
    name=OPTION_BLOCKED_DOMAINS,
    type=TYPE_STRING_LIST,
    description="These domains are never used. Not with allowed_domains.",
)
TUPLE_DOMAIN_OPTION_SPECS: tuple[AIBuiltinToolOptionSpec, ...] = (
    OPTION_SPEC_ALLOWED_DOMAINS,
    OPTION_SPEC_BLOCKED_DOMAINS,
)

# Neutral option names for a remote MCP server, shared by the providers
# that connect to one.
OPTION_SERVER_LABEL: str = "server_label"
OPTION_SERVER_URL: str = "server_url"
OPTION_AUTHORIZATION: str = "authorization"
OPTION_ALLOWED_TOOLS: str = "allowed_tools"
TUPLE_MCP_OPTION_SPECS: tuple[AIBuiltinToolOptionSpec, ...] = (
    AIBuiltinToolOptionSpec(
        name=OPTION_SERVER_LABEL,
        type=TYPE_STRING,
        required=True,
        description="A short name for the server, unique in the call.",
    ),
    AIBuiltinToolOptionSpec(
        name=OPTION_SERVER_URL,
        type=TYPE_STRING,
        required=True,
        description="The MCP server's URL.",
    ),
    AIBuiltinToolOptionSpec(
        name=OPTION_AUTHORIZATION,
        type=TYPE_STRING,
        description="An access token the provider sends to the server.",
    ),
    AIBuiltinToolOptionSpec(
        name=OPTION_ALLOWED_TOOLS,
        type=TYPE_STRING_LIST,
        description="Only these tools of the server are offered.",
    ),
)


def item_field(value: Any, str_name: str) -> Any:
    """A field of a provider item that is a dict (replayed) or an SDK object."""
    if isinstance(value, dict):
        # Early return with the dict's value.
        return value.get(str_name)
    # Normal return with the attribute, or None.
    return getattr(value, str_name, None)


def item_dict(value: Any) -> dict[str, Any]:
    """A provider item's fields as a plain dict; empty when it has none."""
    if isinstance(value, dict):
        # Early return with a copy of the dict.
        return dict(value)
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        try:
            dumped: Any = model_dump(exclude_none=True)
        except TypeError:
            dumped = None
        if isinstance(dumped, dict):
            # Early return with the SDK's own serialization.
            return dumped
    # Normal return: nothing to read.
    return {}


@dataclass
class AIToolRequest:
    """
    What a call's built-in tools add to a provider request.

    Attributes:
        tools: The provider's tool definitions, in the caller's order.
        request_fields: Other top-level request fields the tools need.
        betas: Beta flags the tools need, each once.
    """

    tools: list[Any] = field(default_factory=list)
    request_fields: dict[str, Any] = field(default_factory=dict)
    betas: list[str] = field(default_factory=list)

    def add_beta(self, str_beta: str) -> None:
        """Adds a beta flag once."""
        if str_beta and str_beta not in self.betas:
            self.betas.append(str_beta)


class AIToolAdapter:
    """
    One provider API's mapping of the library's tool types.

    Subclasses set STR_ENGINE and override what their API has. The defaults
    describe an API with no built-in tools.
    """

    # The engine name a models.json built-in tool policy uses for this API.
    STR_ENGINE: ClassVar[str] = ""
    # True when the API takes a provider tool the library has no kind for.
    BOOL_NATIVE_TOOLS: ClassVar[bool] = False

    # The provider's own API hosts, when its tools run only there. Empty when
    # the tools do not depend on the host.
    TUPLE_API_HOSTS: ClassVar[tuple[str, ...]] = ()
    # The kind behind each provider tool name that is one of the library's
    # kinds, lowercase. A native tool is checked against the models.json
    # lists by its kind as well as by its own name.
    DICT_TYPE_KINDS: ClassVar[dict[str, str]] = {}

    # ── Catalog ──────────────────────────────────────────────────────────

    @classmethod
    def runs_on_host(cls, str_base_url: str | None) -> bool:
        """
        Whether the API at a base URL has the provider's built-in tools. A
        gateway or proxy behind a base-URL override may not.

        Args:
            str_base_url: The URL requests go to; None for the provider's
                default.
        """
        if not cls.TUPLE_API_HOSTS or not str_base_url:
            # Early return: no host rule, or the provider's own host.
            return True
        str_host: str = (urlparse(str_base_url).hostname or "").lower()
        # Normal return with whether the host is the provider's.
        return any(
            str_host == str_api_host or str_host.endswith(f".{str_api_host}")
            for str_api_host in cls.TUPLE_API_HOSTS
        )

    @classmethod
    def builtin_kind_of_type(cls, str_type: str) -> str | None:
        """
        The kind a provider's tool name stands for; None when the library
        has no kind for it.
        """
        # Normal return with the kind, or None.
        return cls.DICT_TYPE_KINDS.get(str_type.strip().lower())

    @classmethod
    def provider_type(cls, tool: AIBuiltinTool, str_model: str) -> str:
        """
        The provider's name for the tool a request would carry, with the
        version or variant its options pick: `web_search_20250305` for
        Claude's `web_search`.

        Args:
            tool: The built-in tool a call offers.
            str_model: The model id.
        """
        # Normal return: the provider uses the same name.
        return tool.kind

    @classmethod
    def denial_reason(
        cls, policy: AIBuiltinToolPolicy, tool: AIBuiltinTool, str_model: str
    ) -> str | None:
        """
        Why the models.json lists refuse a tool, or None when they allow it.
        Both of the tool's names count: its kind, and the provider's name.

        Args:
            policy: The lists.
            tool: The built-in tool a call offers.
            str_model: The model id.
        """
        # Normal return with the policy's answer for either name.
        return policy.denial_reason(
            cls.STR_ENGINE,
            tool.kind,
            other_name=(
                cls.builtin_kind_of_type(tool.kind)
                if tool.native
                else cls.provider_type(tool, str_model)
            ),
        )

    @classmethod
    def offered_kinds(cls, tuple_tools: tuple[AIBuiltinTool, ...]) -> frozenset[str]:
        """
        The kinds a call offers. A native tool that names one of the
        library's own (Gemini's `google_search`, Anthropic's
        `bash_20250124`) counts as that kind.
        """
        # Normal return with the kinds.
        return frozenset(
            (
                (cls.builtin_kind_of_type(tool.kind) or tool.kind)
                if tool.native
                else tool.kind
            )
            for tool in tuple_tools
        )

    @classmethod
    def require_same_kind(cls, tool: AIBuiltinTool) -> None:
        """
        Refuses a `type` option that turns a tool into another one. The
        option picks a version of the tool; the models.json lists were
        checked against the kind the call named.

        Raises:
            ValueError: The type is not a version of the tool's kind.
        """
        str_version: str = str(tool.options.get("type") or "")
        if str_version and cls.builtin_kind_of_type(str_version) != tool.kind:
            raise ValueError(
                f"The type option of the built-in tool {tool.kind} picks its "
                f"version, and {str_version!r} is another tool. Offer that "
                "tool by its own kind, or with AIBuiltinTool.native_tool."
            )
        # Normal return: no type, or a version of the same tool.
        return None

    @classmethod
    def specs(cls, str_model: str, **context: Any) -> dict[str, AIBuiltinToolSpec]:
        """
        The built-in tools a model offers, by kind name.

        Args:
            str_model: The model id.
            **context: Facts about the client that change the catalog (a
                Bedrock region, for example); each adapter names its own.

        Returns:
            Kind name to spec; empty when the model offers none.
        """
        # Normal return: no built-in tools.
        return {}

    @classmethod
    def capability_fields(cls, str_model: str, **context: Any) -> dict[str, Any]:
        """
        A model's catalog as the built-in tool fields of a capabilities
        object: `builtin_tools`, `builtin_tool_specs`, and
        `supports_native_builtin_tools`.
        """
        dict_specs: dict[str, AIBuiltinToolSpec] = cls.specs(str_model, **context)
        # Normal return with the capability fields.
        return {
            "builtin_tools": tuple(AIBuiltinToolKind(kind) for kind in dict_specs),
            "builtin_tool_specs": dict_specs,
            "supports_native_builtin_tools": bool(cls.BOOL_NATIVE_TOOLS),
        }

    @classmethod
    def needs_caller(cls, tool: AIBuiltinTool, spec: AIBuiltinToolSpec) -> bool:
        """
        Whether a tool, with the options it carries, hands the caller work to
        answer. An option can change it: OpenAI's shell runs in OpenAI's own
        container when asked to.

        Args:
            tool: The built-in tool a call offers.
            spec: The model's spec for its kind.
        """
        # Normal return with what the kind says.
        return spec.runs_on == AIBuiltinToolRunsOn.CALLER

    # ── Request ──────────────────────────────────────────────────────────

    @classmethod
    def builtin_request(
        cls, tuple_tools: tuple[AIBuiltinTool, ...], str_model: str, **context: Any
    ) -> AIToolRequest:
        """
        The provider request parts for a call's built-in tools.

        Args:
            tuple_tools: The call's built-in tools, already checked against
                the model's specs.
            str_model: The model id.
            **context: As for `specs`.

        Returns:
            The tool definitions and the request fields they need.
        """
        # Normal return: nothing to add.
        return AIToolRequest()

    @classmethod
    def caller_tools(cls, list_tools: list[Any]) -> list[Any]:
        """
        The provider's definitions for the caller's own tools (AITool).

        Args:
            list_tools: The call's own tools.

        Returns:
            One provider tool definition per tool, in order.
        """
        raise NotImplementedError(
            f"{cls.__name__} does not map the caller's own tools."
        )

    # ── Reading ──────────────────────────────────────────────────────────

    @classmethod
    def builtin_kind_of_call(cls, str_name: str) -> str | None:
        """
        The built-in tool kind a tool call's name stands for, when the model
        is asking the caller to run a built-in tool; None for the caller's
        own tool.
        """
        # Normal return: the caller's own tool.
        return None

    @classmethod
    def typed_tool_calls(cls, payload: Any) -> list[Any]:
        """
        The calls a built-in tool hands the caller to run that arrive
        outside the provider's ordinary function-call shape, as AIToolCall.

        Args:
            payload: The turn, as for `report`.

        Returns:
            The calls, in order; empty when the API has none.
        """
        # Normal return: every call is an ordinary function call.
        return []

    @classmethod
    def tool_result_message(
        cls, *, tool_call_id: str, result: dict[str, Any], is_error: bool
    ) -> dict[str, Any] | None:
        """
        The provider's shape for the result of a call from
        `typed_tool_calls`; None when the call is an ordinary one and the
        engine's own shape applies.
        """
        # Normal return: an ordinary tool result.
        return None

    @classmethod
    def report(cls, payload: Any, **context: Any) -> AIBuiltinToolReport:
        """
        What a turn's provider-run tools did.

        Args:
            payload: The turn as the engine holds it (content blocks,
                output items, a candidate); each adapter names its own.

        Returns:
            The uses, cited pages, and calls; empty when no tool ran.
        """
        # Normal return: nothing ran.
        return AIBuiltinToolReport()
