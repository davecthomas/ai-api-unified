"""
Built-in tools: tools a provider defines, offered to the model by name.

A caller's own tool (AITool) is described by the caller, with a schema, and
run by the caller. A built-in tool is one the provider already defines: the
caller names it and sets its options. Who runs it depends on the tool:

- The provider runs it during the request (web search, code execution,
  file search, image generation, a remote MCP server). The model reads the
  results before it answers, and the caller has no tool loop.
- The caller runs it (a shell, a text editor, a memory store). The model
  asks through an ordinary tool call (AIToolCall), and the caller answers
  with a tool result, as it does for its own tools.

Each provider has its own name and request shape for the same tool. This
module holds the provider-neutral side: the kind names (AIBuiltinToolKind),
the request type (AIBuiltinTool), what one model offers (AIBuiltinToolSpec),
what a turn reports back (AIBuiltinToolCall, AISource, use counts), the
models.json policy that allows or denies tools (AIBuiltinToolPolicy), and
the per-use fees. Each engine's tool adapter (completions/ai_tool_adapter.py)
maps a kind onto its provider's tool.

The list of kinds is not closed. A provider tool the library has no kind
for is offered by its provider name: AIBuiltinTool.native_tool(...).

What a provider-run tool reads never passes the library's input
guardrails: the provider fetches the pages and hands them to the model
inside one request. Output guardrails still check the answer.
"""

from __future__ import annotations

import fnmatch
import logging
from contextvars import ContextVar
from datetime import date
from decimal import Decimal
from enum import Enum
from typing import Any, Callable, Iterable, Mapping

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

from ai_api_unified.ai_provider_exceptions import AiProviderCapabilityUnsupportedError
from ai_api_unified.conversation_media import is_text_mime

_LOGGER: logging.Logger = logging.getLogger(__name__)


class AIBuiltinToolKind(str, Enum):
    """
    The built-in tools the library has a provider-neutral name for.

    Run by the provider:
        WEB_SEARCH: The model searches the web and reads the results.
        WEB_FETCH: The model reads the page at a URL the conversation names.
        CODE_EXECUTION: The model writes code and runs it in the provider's
            sandbox.
        FILE_SEARCH: The model searches files the caller stored with the
            provider.
        IMAGE_GENERATION: The model makes or edits an image.
        MAPS: The model looks up places on a map service.
        MCP: The model calls the tools of a remote MCP server; the provider
            makes the connection.
        TOOL_SEARCH: The model looks up the caller's own tools that were
            offered with `defer_loading`, so a large tool list stays out of
            the context window.
        ADVISOR: The model consults a stronger model during the turn.

    Run by the caller (the model asks through an AIToolCall):
        SHELL: The model runs shell commands.
        TEXT_EDITOR: The model views and edits text files.
        APPLY_PATCH: The model edits files by sending patches.
        MEMORY: The model reads and writes files in a memory directory.
    """

    WEB_SEARCH = "web_search"
    WEB_FETCH = "web_fetch"
    CODE_EXECUTION = "code_execution"
    FILE_SEARCH = "file_search"
    IMAGE_GENERATION = "image_generation"
    MAPS = "maps"
    MCP = "mcp"
    TOOL_SEARCH = "tool_search"
    ADVISOR = "advisor"
    SHELL = "shell"
    TEXT_EDITOR = "text_editor"
    APPLY_PATCH = "apply_patch"
    MEMORY = "memory"


FROZENSET_KIND_NAMES: frozenset[str] = frozenset(
    kind.value for kind in AIBuiltinToolKind
)

# Kinds a call may list more than once: one MCP tool per remote server.
FROZENSET_REPEATABLE_KINDS: frozenset[str] = frozenset({AIBuiltinToolKind.MCP.value})


class AIBuiltinToolRunsOn(str, Enum):
    """
    Who runs a built-in tool.

    PROVIDER: The provider runs it during the request; the turn reports
        what it did (builtin_tool_calls, builtin_tool_uses, sources).
    CALLER: The caller runs it; the turn requests it as an AIToolCall.
    """

    PROVIDER = "provider"
    CALLER = "caller"


# Option names with a typed field on AIBuiltinTool.
OPTION_MAX_USES: str = "max_uses"
OPTION_ALLOWED_DOMAINS: str = "allowed_domains"
OPTION_BLOCKED_DOMAINS: str = "blocked_domains"
TUPLE_TYPED_OPTIONS: tuple[str, ...] = (
    OPTION_MAX_USES,
    OPTION_ALLOWED_DOMAINS,
    OPTION_BLOCKED_DOMAINS,
)

# Longest list of domains a filter may carry; OpenAI's limit, the lowest.
INT_MAX_FILTER_DOMAINS: int = 100


class AIBuiltinToolOptionSpec(BaseModel):
    """
    One option a built-in tool takes on a model.

    Attributes:
        name: The option's name, as a caller sets it in AIBuiltinTool
            (`max_uses`, `allowed_domains`, `server_url`, ...).
        type: The value's type: `integer`, `number`, `string`, `boolean`,
            `string_list`, `object`, or `object_list`.
        required: True when a call must set it.
        description: What the option does.
    """

    model_config = ConfigDict(frozen=True)

    name: str
    type: str
    required: bool = False
    description: str = ""


class AIBuiltinToolSpec(BaseModel):
    """
    One built-in tool a model offers.

    Attributes:
        kind: The kind's name.
        runs_on: Who runs it; see AIBuiltinToolRunsOn.
        provider_type: The provider's own name for the tool, as it appears
            in the provider's documentation.
        description: What the tool does.
        options: The options the library names for it on this model. A
            call may also set any other field the provider's tool takes;
            the library sends it on unchanged.
        with_own_tools: True when the tool may share a call with the
            caller's own tools.
        beta: True when the provider marks the tool as beta.
    """

    model_config = ConfigDict(frozen=True)

    kind: str
    runs_on: AIBuiltinToolRunsOn = AIBuiltinToolRunsOn.PROVIDER
    provider_type: str
    description: str = ""
    options: tuple[AIBuiltinToolOptionSpec, ...] = ()
    with_own_tools: bool = True
    beta: bool = False

    def option(self, str_name: str) -> AIBuiltinToolOptionSpec | None:
        """The named option's spec, or None when the tool does not list it."""
        # Loop over the options to find the name.
        for option_spec in self.options:
            if option_spec.name == str_name:
                # Early return with the option.
                return option_spec
        # Normal return: not an option the library names.
        return None

    @property
    def required_options(self) -> tuple[str, ...]:
        """Names of the options a call must set."""
        # Normal return with the required names.
        return tuple(spec.name for spec in self.options if spec.required)


# Options that say what a tool may use. `tool_names` is the list inside
# OpenAI's object form of `allowed_tools`.
TUPLE_ALLOW_LIST_OPTIONS: tuple[str, ...] = (
    OPTION_ALLOWED_DOMAINS,
    "allowed_tools",
    "tool_names",
)


class AIBuiltinTool(BaseModel):
    """
    One built-in tool offered to the model for a call.

    Attributes:
        kind: Which built-in tool: an AIBuiltinToolKind name, or, with
            `native` set, the provider's own name for a tool the library
            has no kind for.
        max_uses: Most times the model may use it in the call.
        allowed_domains: Only these domains may be searched or fetched.
            Bare domains, no scheme: `example.com`, `docs.example.com`.
        blocked_domains: These domains are never searched or fetched. Set
            this or allowed_domains, not both.
        options: The tool's other options, by name. The names a model's
            spec lists (`capabilities.builtin_tool_specs`) are mapped onto
            the provider's fields; any other name is sent to the provider
            as given. The three typed options above may be set here too.
        native: True when `kind` is the provider's own tool name. The
            library sends `options` as the tool's definition and reports
            no uses for it.

    An engine whose provider cannot honor a typed option refuses the call,
    so a limit or a filter is never dropped without notice.
    """

    model_config = ConfigDict(frozen=True)

    kind: str
    max_uses: int | None = Field(default=None, ge=1)
    allowed_domains: tuple[str, ...] | None = None
    blocked_domains: tuple[str, ...] | None = None
    options: dict[str, Any] = Field(default_factory=dict)
    native: bool = False

    @classmethod
    def native_tool(cls, str_type: str, **options: Any) -> "AIBuiltinTool":
        """
        A provider tool the library has no kind for, by the provider's name.

        Args:
            str_type: The provider's name for the tool: the `type` of an
                Anthropic or OpenAI tool, the field name of a Gemini tool,
                the name of a Bedrock system tool.
            **options: The tool's fields, sent to the provider as given.

        Returns:
            The tool.
        """
        # Normal return with the native tool.
        return cls(kind=str_type, options=dict(options), native=True)

    @model_validator(mode="before")
    @classmethod
    def _lift_typed_options(cls, value: Any) -> Any:
        """Moves a typed option set under `options` to its own field."""
        if not isinstance(value, Mapping):
            # Early return: pydantic reports the type error.
            return value
        dict_value: dict[str, Any] = dict(value)
        options: Any = dict_value.get("options")
        if not isinstance(options, Mapping) or bool(dict_value.get("native")):
            # Early return: nothing to lift, or a native tool's own fields.
            return dict_value
        dict_options: dict[str, Any] = dict(options)
        # Loop over the typed options, lifting each one set under options.
        for str_name in TUPLE_TYPED_OPTIONS:
            if str_name not in dict_options:
                continue
            if dict_value.get(str_name) is not None:
                raise ValueError(f"{str_name} is set twice.")
            dict_value[str_name] = dict_options.pop(str_name)
        dict_value["options"] = dict_options
        # Normal return with the typed options in their fields.
        return dict_value

    @field_validator("kind", mode="before")
    @classmethod
    def _clean_kind(cls, value: Any) -> Any:
        """Accepts a kind member or its name."""
        if isinstance(value, AIBuiltinToolKind):
            # Early return with the member's name.
            return value.value
        if isinstance(value, str):
            # Early return with the trimmed name.
            return value.strip()
        # Normal return: pydantic reports the type error.
        return value

    @field_validator("allowed_domains", "blocked_domains", mode="before")
    @classmethod
    def _clean_domains(cls, value: Any, info: ValidationInfo) -> Any:
        """
        Strips each domain; rejects a scheme, an empty entry, a long list,
        and an empty allow list: dropping that one would let the tool use
        every domain, the opposite of what it says.
        """
        if value is None:
            # Early return: no filter.
            return None
        if isinstance(value, str):
            raise ValueError("a domain filter is a list of domains, not a string.")
        list_domains: list[str] = []
        # Loop over the domains so each is checked and trimmed.
        for raw_domain in value:
            str_domain: str = str(raw_domain).strip().lower()
            if not str_domain or "://" in str_domain:
                raise ValueError(
                    f"{raw_domain!r} is not a bare domain such as 'example.com'."
                )
            list_domains.append(str_domain)
        if len(list_domains) > INT_MAX_FILTER_DOMAINS:
            raise ValueError(
                f"a domain filter holds at most {INT_MAX_FILTER_DOMAINS} domains."
            )
        if not list_domains and info.field_name == "allowed_domains":
            raise ValueError(
                "allowed_domains is empty. Leave it out to allow every domain, "
                "or leave the tool out to allow none."
            )
        # Normal return with the cleaned list, or None for nothing blocked.
        return tuple(list_domains) or None

    @model_validator(mode="after")
    def _check(self) -> "AIBuiltinTool":
        """Refuses an unknown kind and both domain filters together."""
        if not self.kind:
            raise ValueError("a built-in tool needs a kind.")
        if self.native:
            if self.max_uses is not None or self.has_domain_filter:
                raise ValueError(
                    "a native tool takes its fields in options, as the "
                    "provider names them."
                )
            if "type" in self.options:
                # It would replace the name the models.json lists check.
                raise ValueError(
                    "a native tool's type is its name; leave `type` out of "
                    "its options."
                )
            require_no_empty_allow_list(self.options)
            # Early return: the provider checks a native tool's name.
            return self
        if self.kind not in FROZENSET_KIND_NAMES:
            raise ValueError(
                f"{self.kind!r} is not a built-in tool kind. Known: "
                f"{', '.join(sorted(FROZENSET_KIND_NAMES))}. For another "
                "provider tool, use AIBuiltinTool.native_tool(...)."
            )
        if self.allowed_domains and self.blocked_domains:
            raise ValueError("set allowed_domains or blocked_domains, not both.")
        require_no_empty_allow_list(self.options)
        # Normal return with the valid tool.
        return self

    @property
    def has_domain_filter(self) -> bool:
        """True when the tool carries an allow or a block list."""
        # Normal return with the flag.
        return bool(self.allowed_domains or self.blocked_domains)

    def set_options(self) -> dict[str, Any]:
        """Every option the call set, typed ones included, by name."""
        dict_set: dict[str, Any] = dict(self.options)
        if self.max_uses is not None:
            dict_set[OPTION_MAX_USES] = self.max_uses
        if self.allowed_domains:
            dict_set[OPTION_ALLOWED_DOMAINS] = list(self.allowed_domains)
        if self.blocked_domains:
            dict_set[OPTION_BLOCKED_DOMAINS] = list(self.blocked_domains)
        # Normal return with the options.
        return dict_set


class AISource(BaseModel):
    """
    One web page a built-in tool gave the model for its answer.

    Attributes:
        url: The page's address. Gemini returns a Google redirect address
            that leads to the page.
        title: The page's title, or its domain when the provider gives
            only that; None when the provider gives neither.
    """

    model_config = ConfigDict(frozen=True)

    url: str
    title: str | None = None

    def redacted(self, redact: Callable[[str], str]) -> "AISource":
        """
        This source with its address and title redacted, for PII output
        redaction.

        Args:
            redact: The middleware's output redaction.

        Returns:
            The redacted copy.
        """
        # Normal return with the redacted copy.
        return self.model_copy(
            update={
                "url": redact(self.url),
                "title": redact(self.title) if self.title else self.title,
            }
        )


class AIBuiltinToolFile(BaseModel):
    """
    One file a provider-run tool produced: a generated image, a chart.

    Attributes:
        mime_type: The file's type, when the provider says.
        data: The file's bytes, when the response carries them. In JSON
            they are base64 text.
        file_id: The provider's id for a file it holds instead of
            returning; None when `data` is set.
        container_id: The provider sandbox that holds `file_id`, when the
            provider needs it to download the file.
        name: The file's name, when the provider gives one.
    """

    model_config = ConfigDict(
        frozen=True, ser_json_bytes="base64", val_json_bytes="base64"
    )

    mime_type: str | None = None
    data: bytes | None = None
    file_id: str | None = None
    container_id: str | None = None
    name: str | None = None

    def redacted(self, redact: Callable[[str], str]) -> "AIBuiltinToolFile":
        """
        This file with its name redacted, and its bytes too when they are
        UTF-8 text. An image or other binary file keeps its bytes, as media
        does under input redaction.

        Args:
            redact: The middleware's output redaction.

        Returns:
            The redacted copy, or this file when there is nothing to redact.
        """
        dict_update: dict[str, Any] = {}
        if self.name:
            dict_update["name"] = redact(self.name)
        if self.data is not None and is_text_mime(self.mime_type):
            try:
                str_text: str = self.data.decode("utf-8")
            except UnicodeDecodeError:
                str_text = ""
            if str_text:
                dict_update["data"] = redact(str_text).encode("utf-8")
        # Normal return with the redacted copy, or the file unchanged.
        return self.model_copy(update=dict_update) if dict_update else self


class AIBuiltinToolCall(BaseModel):
    """
    One use of a built-in tool that the provider ran during a turn.

    Attributes:
        id: The provider's id for the use, when it gives one.
        kind: The tool's kind name, or the provider's own name for a tool
            the library has no kind for.
        ok: False when the provider reports that the use failed.
        input: What the model asked the tool for: a search query, the code
            to run, a URL. Field names are the provider's.
        output: Text the tool returned, when it returns text: the output of
            the code, a failure message.
        files: Files the tool produced.
    """

    id: str | None = None
    kind: str
    ok: bool = True
    input: dict[str, Any] = Field(default_factory=dict)
    output: str | None = None
    files: list[AIBuiltinToolFile] = Field(default_factory=list)

    def redacted(self, redact: Callable[[str], str]) -> "AIBuiltinToolCall":
        """
        This use with its input, output, and files redacted, for PII output
        redaction. The provider already ran the tool, so its input goes
        nowhere else; id, kind, and ok stay.

        Args:
            redact: The middleware's output redaction.

        Returns:
            The redacted copy.
        """
        # Normal return with the redacted copy.
        return self.model_copy(
            update={
                "input": _redacted_strings(self.input, redact),
                "output": redact(self.output) if self.output else self.output,
                "files": [each.redacted(redact) for each in self.files],
            }
        )


def _redacted_strings(value: Any, redact: Callable[[str], str]) -> Any:
    """`value` with every string in it redacted; keys and other values stay."""
    if isinstance(value, str):
        # Early return with the redacted string.
        return redact(value)
    if isinstance(value, Mapping):
        # Early return with each value redacted under its key.
        return {key: _redacted_strings(item, redact) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        # Early return with each item redacted, in the same kind of sequence.
        return type(value)(_redacted_strings(item, redact) for item in value)
    # Normal return: not text.
    return value


def kind_name(kind: Any) -> str:
    """A kind member or name as the plain name."""
    # Normal return with the name.
    return kind.value if isinstance(kind, AIBuiltinToolKind) else str(kind)


def normalize_builtin_tools(value: Any) -> tuple[AIBuiltinTool, ...]:
    """
    Turns a caller's built-in tool list into validated tools.

    Args:
        value: None, or a list whose entries are each an AIBuiltinTool, an
            AIBuiltinToolKind, a kind's name (`"web_search"`), or a mapping
            of AIBuiltinTool fields.

    Returns:
        The tools, in the caller's order; empty for None or an empty list.

    Raises:
        ValueError: An entry is not a built-in tool, or a kind that may
            appear once repeats.
    """
    if value is None:
        # Early return: the call offers no built-in tools.
        return ()
    if isinstance(value, (str, AIBuiltinTool, AIBuiltinToolKind, Mapping)):
        value = [value]
    list_tools: list[AIBuiltinTool] = []
    set_kinds: set[str] = set()
    # Loop over the entries so each becomes one validated tool.
    for entry in value:
        tool: AIBuiltinTool
        if isinstance(entry, AIBuiltinTool):
            tool = entry
        elif isinstance(entry, Mapping):
            tool = AIBuiltinTool(**entry)
        elif isinstance(entry, (str, AIBuiltinToolKind)):
            tool = AIBuiltinTool(kind=kind_name(entry))
        else:
            raise ValueError(f"{entry!r} is not a built-in tool.")
        bool_repeatable: bool = tool.native or tool.kind in FROZENSET_REPEATABLE_KINDS
        if tool.kind in set_kinds and not bool_repeatable:
            raise ValueError(f"built-in tool {tool.kind!r} is listed twice.")
        set_kinds.add(tool.kind)
        list_tools.append(tool)
    # Normal return with the validated tools.
    return tuple(list_tools)


def kinds_of(tools: Iterable[AIBuiltinTool]) -> tuple[str, ...]:
    """The kind names of a tool list, in order, each once."""
    # Normal return with the kinds.
    return tuple(dict.fromkeys(tool.kind for tool in tools))


def require_no_empty_allow_list(dict_options: Mapping[str, Any]) -> None:
    """
    Refuses an empty allow list among a tool's options, at any depth. A
    provider can read one as no limit at all: OpenAI offers every tool of an
    MCP server whose `allowed_tools` is empty.

    Args:
        dict_options: The tool's options, or one of its nested fields.

    Raises:
        ValueError: An allow list is empty.
    """
    # Loop over the options, looking inside each nested one.
    for str_name, value in dict_options.items():
        if str_name in TUPLE_ALLOW_LIST_OPTIONS and (
            isinstance(value, (list, tuple, set, frozenset, Mapping)) and not value
        ):
            raise ValueError(
                f"{str_name} is empty. Leave it out to allow everything, or "
                "leave the tool out to allow nothing."
            )
        if isinstance(value, Mapping):
            require_no_empty_allow_list(value)
    # Normal return: no list is empty.
    return None


def check_builtin_tool(
    tool: AIBuiltinTool,
    spec: AIBuiltinToolSpec | None,
    *,
    str_client: str,
    bool_own_tools: bool,
) -> None:
    """
    Refuses a built-in tool a model cannot serve as the call asks.

    Args:
        tool: The tool the call offers.
        spec: The model's spec for its kind; None for a native tool, which
            the provider checks.
        str_client: The client and model, for the message.
        bool_own_tools: True when the call also offers the caller's own
            tools.

    Raises:
        AiProviderCapabilityUnsupportedError: A required option is missing,
            a typed option has no provider field, or the tool cannot share
            a call with the caller's own tools.
        ValueError: An allow list among its options is empty.
    """
    # Checked again here: a tool's options can change after it is built.
    require_no_empty_allow_list(tool.options)
    if spec is None:
        # Early return: the provider checks a native tool.
        return None
    dict_set: dict[str, Any] = tool.set_options()
    list_missing: list[str] = [
        str_name for str_name in spec.required_options if str_name not in dict_set
    ]
    if list_missing:
        raise AiProviderCapabilityUnsupportedError(
            f"The built-in tool {tool.kind} on {str_client} needs "
            f"{', '.join(list_missing)} in its options."
        )
    # Loop over the typed options; each needs a field at the provider.
    for str_name in TUPLE_TYPED_OPTIONS:
        if str_name in dict_set and spec.option(str_name) is None:
            raise AiProviderCapabilityUnsupportedError(
                f"{str_client} does not support {str_name} on the built-in "
                f"tool {tool.kind}."
            )
    if bool_own_tools and not spec.with_own_tools:
        raise AiProviderCapabilityUnsupportedError(
            f"{str_client} does not support the built-in tool {tool.kind} on "
            "the same turn as the caller's own tools."
        )
    # Normal return: the model can serve the tool.
    return None


# The built-in tools of the call now running, set by the public call and
# read by the engine that builds the provider request.
BUILTIN_TOOLS_CALL: ContextVar[tuple[AIBuiltinTool, ...]] = ContextVar(
    "ai_api_unified_builtin_tools_call", default=()
)


def builtin_tools_for_call() -> tuple[AIBuiltinTool, ...]:
    """The built-in tools of the call now running; empty when it has none."""
    # Normal return with the call's tools.
    return BUILTIN_TOOLS_CALL.get()


class AIBuiltinToolReport(BaseModel):
    """
    What a turn's built-in tools did.

    Attributes:
        uses: How many times each kind ran, keyed by the kind's name. A
            kind that was offered and not used is absent, and so is a use
            the provider reports as failed.
        sources: The pages the answer cites, in the order first cited,
            each once.
        calls: Each use of a provider-run tool, in order.
    """

    uses: dict[str, int] = Field(default_factory=dict)
    sources: list[AISource] = Field(default_factory=list)
    calls: list[AIBuiltinToolCall] = Field(default_factory=list)

    def add_use(self, kind: Any, int_count: int = 1) -> None:
        """Counts uses of one kind."""
        str_kind: str = kind_name(kind)
        if int_count > 0:
            self.uses[str_kind] = self.uses.get(str_kind, 0) + int_count

    def add_call(self, call: AIBuiltinToolCall, *, bool_count: bool = True) -> None:
        """
        Records one use of a provider-run tool.

        Args:
            call: The use.
            bool_count: False keeps a successful use out of `uses`, for a
                step the provider does not count as a use of its own.
        """
        self.calls.append(call)
        if call.ok and bool_count:
            self.add_use(call.kind)

    def add_source(self, url: Any, title: Any = None) -> None:
        """Adds one cited page, unless it is already listed or has no URL."""
        if not isinstance(url, str) or not url.strip():
            # Early return: nothing to cite.
            return
        str_url: str = url.strip()
        if any(source.url == str_url for source in self.sources):
            # Early return: already listed.
            return
        str_title: str | None = (
            title.strip() if isinstance(title, str) and title.strip() else None
        )
        self.sources.append(AISource(url=str_url, title=str_title))

    def merge(self, other: "AIBuiltinToolReport") -> None:
        """Adds another report's uses, sources, and calls to this one."""
        # Loop over the other report's counts.
        for str_kind, int_count in other.uses.items():
            self.uses[str_kind] = self.uses.get(str_kind, 0) + int_count
        # Loop over the other report's sources, keeping each once.
        for source in other.sources:
            self.add_source(source.url, source.title)
        self.calls.extend(other.calls)


# Where send_prompt_with_result collects the report of the prompt it sends;
# None outside such a call.
BUILTIN_TOOL_REPORT_SINK: ContextVar[list[AIBuiltinToolReport] | None] = ContextVar(
    "ai_api_unified_builtin_tool_report_sink", default=None
)


# ── Policy ───────────────────────────────────────────────────────────────────

# Any engine, in a policy pattern.
STR_ANY_ENGINE: str = "*"
STR_ANY_KIND: str = "*"

# The engines that have built-in tools, as a policy names them.
ENGINE_CLAUDE: str = "claude"
ENGINE_OPENAI_RESPONSES: str = "openai-responses"
ENGINE_GOOGLE_GEMINI: str = "google-gemini"
ENGINE_BEDROCK: str = "bedrock"
FROZENSET_POLICY_ENGINES: frozenset[str] = frozenset(
    {ENGINE_CLAUDE, ENGINE_OPENAI_RESPONSES, ENGINE_GOOGLE_GEMINI, ENGINE_BEDROCK}
)
# Other engine tokens a policy may use, and the engine each one means.
# Every Bedrock model family is served by the one Bedrock engine.
DICT_POLICY_ENGINE_ALIASES: dict[str, str] = {
    "openai": ENGINE_OPENAI_RESPONSES,
    "anthropic": ENGINE_BEDROCK,
    "nova": ENGINE_BEDROCK,
    "llama": ENGINE_BEDROCK,
    "mistral": ENGINE_BEDROCK,
    "cohere": ENGINE_BEDROCK,
    "ai21": ENGINE_BEDROCK,
}
STR_GLOB_CHARACTERS: str = "*?["


def policy_engine(str_engine: str) -> str:
    """An engine token as a built-in tool policy names its engine."""
    str_token: str = str_engine.strip().lower()
    # Normal return with the engine the token means.
    return DICT_POLICY_ENGINE_ALIASES.get(str_token, str_token)


class AIBuiltinToolPolicy(BaseModel):
    """
    Which built-in tools completions calls may offer: the
    `completions.builtin_tools` section of models.json.

    Entries are `engine:kind` globs (`claude:web_search`,
    `openai-responses:code_*`, `bedrock:*`). An entry with no colon is an
    engine, meaning all its tools (`bedrock`), or a kind on every engine
    (`web_search` means `*:web_search`, and `*` every tool). Deny wins over allow, and an empty allow list allows every
    tool, as for the model lists. `"deny": ["*"]` allows none.

    The engines are claude, openai-responses, google-gemini, and bedrock.
    A native tool is matched by its provider name.

    Attributes:
        allow: Tools calls may offer; empty means all.
        deny: Tools calls may never offer; wins over allow.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    allow: list[str] = Field(default_factory=list)
    deny: list[str] = Field(default_factory=list)

    @field_validator("allow", "deny", mode="before")
    @classmethod
    def _normalize(cls, value: Any) -> Any:
        if value is None:
            # Early return: an absent list is an empty one.
            return []
        if isinstance(value, str):
            value = value.split(",")
        list_out: list[str] = []
        # Loop over patterns so each is trimmed and given its engine part.
        for raw in value:
            str_pattern: str = str(raw).strip().lower()
            if not str_pattern:
                continue
            str_engine, str_colon, str_kind = str_pattern.partition(":")
            if not str_colon and policy_engine(str_pattern) in FROZENSET_POLICY_ENGINES:
                # A bare engine means all of it, as in the model lists.
                str_kind = STR_ANY_KIND
            elif not str_colon:
                str_engine, str_kind = STR_ANY_ENGINE, str_pattern
            str_engine = policy_engine(str_engine) or STR_ANY_ENGINE
            if (
                not any(char in str_engine for char in STR_GLOB_CHARACTERS)
                and str_engine not in FROZENSET_POLICY_ENGINES
            ):
                raise ValueError(
                    f"{str_engine!r} in {str_pattern!r} is not an engine with "
                    "built-in tools. Engines: "
                    f"{', '.join(sorted(FROZENSET_POLICY_ENGINES))}."
                )
            str_kind = str_kind.strip() or STR_ANY_KIND
            if str_kind not in FROZENSET_KIND_NAMES and not any(
                char in str_kind for char in STR_GLOB_CHARACTERS
            ):
                # Not an error: a provider tool with no kind goes by its
                # provider name. A typo in a deny list must not be silent.
                _LOGGER.warning(
                    "completions.builtin_tools entry %r names no built-in tool "
                    "kind, so it matches only a provider tool called %r. Kinds: %s.",
                    str_pattern,
                    str_kind,
                    ", ".join(sorted(FROZENSET_KIND_NAMES)),
                )
            list_out.append(f"{str_engine}:{str_kind}")
        # Normal return with the normalized patterns.
        return list_out

    @property
    def open(self) -> bool:
        """True when the policy allows every tool."""
        # Normal return with the flag.
        return not self.allow and not self.deny

    @staticmethod
    def _matches(str_label: str, list_patterns: list[str]) -> str | None:
        # Loop over patterns for the first match.
        for str_pattern in list_patterns:
            if fnmatch.fnmatchcase(str_label, str_pattern):
                # Early return with the matching pattern.
                return str_pattern
        # Normal return: no pattern matched.
        return None

    def denial_reason(
        self, str_engine: str, kind: Any, *, other_name: str | None = None
    ) -> str | None:
        """
        Why a built-in tool may not be offered, or None when it may.

        Args:
            str_engine: The engine token of the client (`claude`,
                `openai-responses`, `google-gemini`, `bedrock`).
            kind: The tool's kind name, or a native tool's provider name.
            other_name: The tool's other name: the provider's name for a
                kind, or the kind a native tool's name is another spelling
                of. An entry for either name applies, so a tool denied by
                one name cannot be offered by the other.

        Returns:
            A one-line reason naming the pattern, or None.
        """
        str_token: str = policy_engine(str_engine)
        list_labels: list[str] = [
            f"{str_token}:{str_name.strip().lower()}"
            for str_name in (kind_name(kind), other_name)
            if str_name
        ]
        # Loop over the tool's names for one the deny list matches.
        for str_label in list_labels:
            str_denied: str | None = self._matches(str_label, self.deny)
            if str_denied is not None:
                # Early return: denied outright.
                return f"denied by policy pattern {str_denied!r}"
        if self.allow and not any(
            self._matches(str_label, self.allow) for str_label in list_labels
        ):
            # Early return: not on the allow list.
            return "not on the allow list"
        # Normal return: permitted.
        return None

    def is_allowed(self, str_engine: str, kind: Any) -> bool:
        """True when the policy permits the tool."""
        # Normal return with the policy answer.
        return self.denial_reason(str_engine, kind) is None


# ── Fees ─────────────────────────────────────────────────────────────────────

# Result-summary metadata keys that carry a call's use counts to pricing:
# this prefix plus the kind's name.
BUILTIN_TOOL_USES_METADATA_PREFIX: str = "builtin_tool_uses_"

PROVIDER_ANTHROPIC: str = "anthropic"
PROVIDER_OPENAI: str = "openai"
PROVIDER_GOOGLE: str = "google"
PROVIDER_BEDROCK: str = "bedrock"

BUILTIN_TOOL_FEES_EFFECTIVE_DATE: date = date(2026, 12, 13)


class AIBuiltinToolFee(BaseModel):
    """
    What a provider charges for one use of a built-in tool, on top of tokens.

    Attributes:
        usd_per_use: Dollars for one use; zero when the provider charges
            tokens only.
        source: The provider's pricing page.
        note: What a "use" is for this provider, when it needs saying.
    """

    model_config = ConfigDict(frozen=True)

    usd_per_use: Decimal
    source: str
    note: str | None = None


URL_ANTHROPIC_PRICING: str = "https://platform.claude.com/docs/en/about-claude/pricing"
URL_OPENAI_PRICING: str = "https://developers.openai.com/api/docs/pricing"
URL_GOOGLE_PRICING: str = "https://ai.google.dev/gemini-api/docs/pricing"
URL_BEDROCK_PRICING: str = "https://aws.amazon.com/bedrock/pricing/"

STR_TOKENS_ONLY: str = "Tokens only."

# List prices, read from the providers' pricing pages on the effective
# date. A provider's free allowance is not subtracted, so a reported fee is
# the most the use can cost. A pair missing here is unpriced: the use is
# counted, its fee is left out of the cost, and the call counts as unpriced.
# A tool billed by time or by what it produces (a code sandbox by the
# minute, an image by its size) has no per-use price and is left out on
# purpose.
DICT_BUILTIN_TOOL_FEES: dict[tuple[str, str], AIBuiltinToolFee] = {
    (PROVIDER_ANTHROPIC, AIBuiltinToolKind.WEB_SEARCH.value): AIBuiltinToolFee(
        usd_per_use=Decimal("0.01"),
        source=URL_ANTHROPIC_PRICING,
        note="$10 per 1,000 searches; a search that errors is not billed.",
    ),
    (PROVIDER_ANTHROPIC, AIBuiltinToolKind.WEB_FETCH.value): AIBuiltinToolFee(
        usd_per_use=Decimal("0"),
        source=URL_ANTHROPIC_PRICING,
        note=STR_TOKENS_ONLY,
    ),
    (PROVIDER_OPENAI, AIBuiltinToolKind.WEB_SEARCH.value): AIBuiltinToolFee(
        usd_per_use=Decimal("0.01"),
        source=URL_OPENAI_PRICING,
        note="$10 per 1,000 search calls, plus the search content as tokens.",
    ),
    (PROVIDER_OPENAI, AIBuiltinToolKind.FILE_SEARCH.value): AIBuiltinToolFee(
        usd_per_use=Decimal("0.0025"),
        source=URL_OPENAI_PRICING,
        note="$2.50 per 1,000 calls; vector store storage is billed apart.",
    ),
    (PROVIDER_OPENAI, AIBuiltinToolKind.MCP.value): AIBuiltinToolFee(
        usd_per_use=Decimal("0"),
        source="https://developers.openai.com/api/docs/guides/tools-connectors-mcp",
        note=STR_TOKENS_ONLY,
    ),
    (PROVIDER_OPENAI, AIBuiltinToolKind.TOOL_SEARCH.value): AIBuiltinToolFee(
        usd_per_use=Decimal("0"),
        source=URL_OPENAI_PRICING,
        note=STR_TOKENS_ONLY,
    ),
    (PROVIDER_GOOGLE, AIBuiltinToolKind.WEB_SEARCH.value): AIBuiltinToolFee(
        usd_per_use=Decimal("0.014"),
        source=URL_GOOGLE_PRICING,
        note=(
            "$14 per 1,000 search queries on Gemini 3 and later, after a "
            "monthly free allowance. Gemini does not report the billed "
            "count, so uses are the queries the response lists."
        ),
    ),
    (PROVIDER_GOOGLE, AIBuiltinToolKind.WEB_FETCH.value): AIBuiltinToolFee(
        usd_per_use=Decimal("0"),
        source=URL_GOOGLE_PRICING,
        note=STR_TOKENS_ONLY,
    ),
    (PROVIDER_GOOGLE, AIBuiltinToolKind.CODE_EXECUTION.value): AIBuiltinToolFee(
        usd_per_use=Decimal("0"),
        source=URL_GOOGLE_PRICING,
        note=STR_TOKENS_ONLY,
    ),
    (PROVIDER_GOOGLE, AIBuiltinToolKind.FILE_SEARCH.value): AIBuiltinToolFee(
        usd_per_use=Decimal("0"),
        source=URL_GOOGLE_PRICING,
        note="The retrieved passages are billed as input tokens.",
    ),
    (PROVIDER_GOOGLE, AIBuiltinToolKind.MAPS.value): AIBuiltinToolFee(
        usd_per_use=Decimal("0.014"),
        source=URL_GOOGLE_PRICING,
        note=(
            "$14 per 1,000 search queries on Gemini 3 and later, after a "
            "monthly free allowance."
        ),
    ),
    (PROVIDER_ANTHROPIC, AIBuiltinToolKind.TOOL_SEARCH.value): AIBuiltinToolFee(
        usd_per_use=Decimal("0"),
        source=URL_ANTHROPIC_PRICING,
        note=STR_TOKENS_ONLY,
    ),
    (PROVIDER_ANTHROPIC, AIBuiltinToolKind.MCP.value): AIBuiltinToolFee(
        usd_per_use=Decimal("0"),
        source=URL_ANTHROPIC_PRICING,
        note=STR_TOKENS_ONLY,
    ),
    (PROVIDER_BEDROCK, AIBuiltinToolKind.WEB_SEARCH.value): AIBuiltinToolFee(
        usd_per_use=Decimal("0.03"),
        source=URL_BEDROCK_PRICING,
        note="$30 per 1,000 web grounding requests on Amazon Nova.",
    ),
}

# Gemini 2.5 and earlier bill one grounded prompt, whatever it searched.
USD_GOOGLE_GROUNDED_PROMPT: Decimal = Decimal("0.035")
USD_GOOGLE_MAPS_GROUNDED_PROMPT: Decimal = Decimal("0.025")
TUPLE_GOOGLE_PER_PROMPT_MODEL_PREFIXES: tuple[str, ...] = (
    "gemini-2.",
    "gemini-1.",
)
# The per-prompt fee of each kind on those models, and its note.
DICT_GOOGLE_PER_PROMPT_FEES: dict[str, tuple[Decimal, str]] = {
    AIBuiltinToolKind.WEB_SEARCH.value: (
        USD_GOOGLE_GROUNDED_PROMPT,
        "$35 per 1,000 grounded prompts; one use per grounded answer.",
    ),
    AIBuiltinToolKind.MAPS.value: (
        USD_GOOGLE_MAPS_GROUNDED_PROMPT,
        "$25 per 1,000 grounded prompts; one use per grounded answer.",
    ),
}


def builtin_tool_fee(
    str_provider: str, kind: Any, str_model: str | None = None
) -> AIBuiltinToolFee | None:
    """
    The fee for one use of a built-in tool on a provider.

    Args:
        str_provider: The pricing provider (`anthropic`, `openai`, `google`,
            `bedrock`).
        kind: The built-in tool's kind, as a member or a name.
        str_model: The model, which decides the rate on Gemini.

    Returns:
        The fee, or None when no price is on record.
    """
    str_kind: str = kind_name(kind)
    fee: AIBuiltinToolFee | None = DICT_BUILTIN_TOOL_FEES.get(
        (str_provider.strip().lower(), str_kind)
    )
    if (
        fee is not None
        and str_provider.strip().lower() == PROVIDER_GOOGLE
        and str_kind in DICT_GOOGLE_PER_PROMPT_FEES
        and (str_model or "")
        .strip()
        .lower()
        .startswith(TUPLE_GOOGLE_PER_PROMPT_MODEL_PREFIXES)
    ):
        usd_per_prompt, str_note = DICT_GOOGLE_PER_PROMPT_FEES[str_kind]
        # Early return with the per-prompt rate of the older models.
        return AIBuiltinToolFee(
            usd_per_use=usd_per_prompt, source=fee.source, note=str_note
        )
    # Normal return with the fee, or None.
    return fee


def uses_metadata(dict_uses: Mapping[str, int]) -> dict[str, int]:
    """A call's use counts as result-summary metadata."""
    # Normal return with one key per used kind.
    return {
        f"{BUILTIN_TOOL_USES_METADATA_PREFIX}{str_kind}": int_count
        for str_kind, int_count in dict_uses.items()
        if int_count > 0
    }


def uses_from_metadata(dict_metadata: Mapping[str, Any] | None) -> dict[str, int]:
    """The use counts a call's result-summary metadata carries."""
    dict_uses: dict[str, int] = {}
    # Loop over the metadata, keeping the use counts.
    for str_key, value in (dict_metadata or {}).items():
        if (
            isinstance(str_key, str)
            and str_key.startswith(BUILTIN_TOOL_USES_METADATA_PREFIX)
            and isinstance(value, int)
            and not isinstance(value, bool)
            and value > 0
        ):
            dict_uses[str_key[len(BUILTIN_TOOL_USES_METADATA_PREFIX) :]] = value
    # Normal return with the counts.
    return dict_uses


def builtin_tool_cost(
    str_provider: str, str_model: str | None, dict_uses: Mapping[str, int]
) -> tuple[Decimal | None, tuple[str, ...]]:
    """
    Prices a call's built-in tool uses.

    Args:
        str_provider: The pricing provider.
        str_model: The model the call went to.
        dict_uses: Uses by kind name.

    Returns:
        (fee in USD, the kinds with no price on record). The fee is None
        when nothing was used or no used kind has a price.
    """
    usd_total: Decimal | None = None
    list_unpriced: list[str] = []
    # Loop over the used kinds, pricing each.
    for str_kind, int_count in dict_uses.items():
        fee: AIBuiltinToolFee | None = builtin_tool_fee(
            str_provider, str_kind, str_model
        )
        if fee is None:
            list_unpriced.append(str_kind)
            continue
        usd_total = (usd_total or Decimal("0")) + fee.usd_per_use * int_count
    # Normal return with the fee and what could not be priced.
    return usd_total, tuple(list_unpriced)
