# ai_anthropic_tools.py
"""
Tool adapter for Anthropic's Messages API (the `claude` engine).

Built-in tools the API runs: web search, web fetch, code execution, tool
search, the advisor, and a remote MCP server. Built-in tools the caller
runs, requested as ordinary tool calls: bash (shell), the text editor, and
memory.

Sources: platform.claude.com/docs/en/agents-and-tools/tool-use (one page
per tool), read 2026-12-13, and the anthropic SDK's ToolUnionParam.
"""

from __future__ import annotations

import re
from typing import Any, ClassVar

from ..builtin_tools import (
    AIBuiltinTool,
    AIBuiltinToolCall,
    AIBuiltinToolFile,
    AIBuiltinToolKind,
    AIBuiltinToolOptionSpec,
    AIBuiltinToolReport,
    AIBuiltinToolRunsOn,
    AIBuiltinToolSpec,
)
from .ai_tool_adapter import (
    OPTION_ALLOWED_TOOLS,
    OPTION_AUTHORIZATION,
    OPTION_SERVER_LABEL,
    OPTION_SERVER_URL,
    OPTION_SPEC_MAX_USES,
    TUPLE_DOMAIN_OPTION_SPECS,
    TUPLE_MCP_OPTION_SPECS,
    TYPE_INTEGER,
    TYPE_OBJECT,
    TYPE_STRING,
    AIToolAdapter,
    AIToolRequest,
    item_field,
)

KIND_WEB_SEARCH: str = AIBuiltinToolKind.WEB_SEARCH.value
KIND_WEB_FETCH: str = AIBuiltinToolKind.WEB_FETCH.value
KIND_CODE_EXECUTION: str = AIBuiltinToolKind.CODE_EXECUTION.value
KIND_TOOL_SEARCH: str = AIBuiltinToolKind.TOOL_SEARCH.value
KIND_ADVISOR: str = AIBuiltinToolKind.ADVISOR.value
KIND_MCP: str = AIBuiltinToolKind.MCP.value
KIND_SHELL: str = AIBuiltinToolKind.SHELL.value
KIND_TEXT_EDITOR: str = AIBuiltinToolKind.TEXT_EDITOR.value
KIND_MEMORY: str = AIBuiltinToolKind.MEMORY.value

BETA_ADVISOR: str = "advisor-tool-2026-03-01"
BETA_MCP: str = "mcp-client-2025-11-20"

OPTION_MODEL: str = "model"
OPTION_VARIANT: str = "variant"

# Tool search has two ways to match a tool: by relevance or by pattern.
DICT_TOOL_SEARCH_VARIANTS: dict[str, tuple[str, str]] = {
    "bm25": ("tool_search_tool_bm25_20251119", "tool_search_tool_bm25"),
    "regex": ("tool_search_tool_regex_20251119", "tool_search_tool_regex"),
}
STR_DEFAULT_TOOL_SEARCH_VARIANT: str = "bm25"

# The tool type that offers one MCP server's tools.
TYPE_MCP_TOOLSET: str = "mcp_toolset"

# The date that ends a Messages tool type and names its version.
REGEX_TYPE_DATE: re.Pattern[str] = re.compile(r"_\d{8}$")


class AIToolAdapterAnthropic(AIToolAdapter):
    """The Messages API's tool shapes."""

    STR_ENGINE: ClassVar[str] = "claude"
    BOOL_NATIVE_TOOLS: ClassVar[bool] = True
    TUPLE_API_HOSTS: ClassVar[tuple[str, ...]] = ("api.anthropic.com",)

    # Each kind's Messages tool type and tool name. Web search and web
    # fetch use the basic versions: every model that has the tool accepts
    # them, and they need no code execution container. Later versions add
    # dynamic filtering, which runs code and is not ZDR-eligible; a caller
    # picks one with options={"type": "web_search_20260318"}.
    DICT_TOOL_TYPES: ClassVar[dict[str, tuple[str, str]]] = {
        KIND_WEB_SEARCH: ("web_search_20250305", "web_search"),
        KIND_WEB_FETCH: ("web_fetch_20250910", "web_fetch"),
        KIND_CODE_EXECUTION: ("code_execution_20260120", "code_execution"),
        KIND_ADVISOR: ("advisor_20260301", "advisor"),
        KIND_SHELL: ("bash_20250124", "bash"),
        KIND_TEXT_EDITOR: ("text_editor_20250728", "str_replace_based_edit_tool"),
        KIND_MEMORY: ("memory_20250818", "memory"),
    }
    # The tool-call name of each kind the caller runs.
    DICT_CALLER_TOOL_NAMES: ClassVar[dict[str, str]] = {
        "bash": KIND_SHELL,
        "str_replace_based_edit_tool": KIND_TEXT_EDITOR,
        "str_replace_editor": KIND_TEXT_EDITOR,
        "memory": KIND_MEMORY,
    }
    # The kind behind each tool the API runs, by the name in its
    # server_tool_use block.
    DICT_SERVER_TOOL_KINDS: ClassVar[dict[str, str]] = {
        "web_search": KIND_WEB_SEARCH,
        "web_fetch": KIND_WEB_FETCH,
        "code_execution": KIND_CODE_EXECUTION,
        "bash_code_execution": KIND_CODE_EXECUTION,
        "text_editor_code_execution": KIND_CODE_EXECUTION,
        "tool_search_tool_bm25": KIND_TOOL_SEARCH,
        "tool_search_tool_regex": KIND_TOOL_SEARCH,
        "advisor": KIND_ADVISOR,
    }
    # The kind behind each Messages tool type, by the type without its date.
    DICT_TYPE_FAMILIES: ClassVar[dict[str, str]] = {
        "web_search": KIND_WEB_SEARCH,
        "web_fetch": KIND_WEB_FETCH,
        "code_execution": KIND_CODE_EXECUTION,
        "advisor": KIND_ADVISOR,
        "bash": KIND_SHELL,
        "text_editor": KIND_TEXT_EDITOR,
        "memory": KIND_MEMORY,
        "tool_search_tool_bm25": KIND_TOOL_SEARCH,
        "tool_search_tool_regex": KIND_TOOL_SEARCH,
        TYPE_MCP_TOOLSET: KIND_MCP,
    }
    # The beta flag each beta tool's block type needs in a request's history.
    DICT_BLOCK_BETAS: ClassVar[dict[str, str]] = {
        "advisor_tool_result": BETA_ADVISOR,
        "mcp_tool_use": BETA_MCP,
        "mcp_tool_result": BETA_MCP,
    }
    # The kind behind each result block type.
    DICT_RESULT_BLOCK_KINDS: ClassVar[dict[str, str]] = {
        "web_search_tool_result": KIND_WEB_SEARCH,
        "web_fetch_tool_result": KIND_WEB_FETCH,
        "code_execution_tool_result": KIND_CODE_EXECUTION,
        "bash_code_execution_tool_result": KIND_CODE_EXECUTION,
        "text_editor_code_execution_tool_result": KIND_CODE_EXECUTION,
        "tool_search_tool_result": KIND_TOOL_SEARCH,
        "advisor_tool_result": KIND_ADVISOR,
        "mcp_tool_result": KIND_MCP,
    }

    TUPLE_SPECS: ClassVar[tuple[AIBuiltinToolSpec, ...]] = (
        AIBuiltinToolSpec(
            kind=KIND_WEB_SEARCH,
            provider_type="web_search_20250305",
            description="Searches the web and cites the pages it used.",
            options=(OPTION_SPEC_MAX_USES, *TUPLE_DOMAIN_OPTION_SPECS),
        ),
        AIBuiltinToolSpec(
            kind=KIND_WEB_FETCH,
            provider_type="web_fetch_20250910",
            description="Reads the page at a URL the conversation names.",
            options=(OPTION_SPEC_MAX_USES, *TUPLE_DOMAIN_OPTION_SPECS),
        ),
        AIBuiltinToolSpec(
            kind=KIND_CODE_EXECUTION,
            provider_type="code_execution_20260120",
            description=(
                "Runs shell commands and edits files in Anthropic's sandbox, "
                "which has no internet access."
            ),
        ),
        AIBuiltinToolSpec(
            kind=KIND_TOOL_SEARCH,
            provider_type="tool_search_tool_bm25_20251119",
            description=(
                "Finds the caller's own tools that were offered with "
                "defer_loading, and loads the ones a request needs."
            ),
            options=(
                AIBuiltinToolOptionSpec(
                    name=OPTION_VARIANT,
                    type=TYPE_STRING,
                    description="How tools are matched: bm25 (default) or regex.",
                ),
            ),
        ),
        AIBuiltinToolSpec(
            kind=KIND_ADVISOR,
            provider_type="advisor_20260301",
            description="Consults a stronger Claude model during the turn.",
            options=(
                AIBuiltinToolOptionSpec(
                    name=OPTION_MODEL,
                    type=TYPE_STRING,
                    required=True,
                    description=(
                        "The advisor model; at least as capable as the "
                        "model that answers, or the API refuses the call."
                    ),
                ),
                OPTION_SPEC_MAX_USES,
                AIBuiltinToolOptionSpec(
                    name="max_tokens",
                    type=TYPE_INTEGER,
                    description="Most output tokens for one consultation.",
                ),
                AIBuiltinToolOptionSpec(
                    name="caching",
                    type=TYPE_OBJECT,
                    description="Prompt caching for the advisor's own prompt.",
                ),
            ),
            beta=True,
        ),
        AIBuiltinToolSpec(
            kind=KIND_MCP,
            provider_type="mcp_toolset",
            description=(
                "Calls the tools of a remote MCP server; Anthropic makes "
                "the connection."
            ),
            options=TUPLE_MCP_OPTION_SPECS,
            beta=True,
        ),
        AIBuiltinToolSpec(
            kind=KIND_SHELL,
            runs_on=AIBuiltinToolRunsOn.CALLER,
            provider_type="bash_20250124",
            description=(
                "Asks the caller to run a shell command. The call is named "
                "bash; its input has `command`, or `restart`."
            ),
        ),
        AIBuiltinToolSpec(
            kind=KIND_TEXT_EDITOR,
            runs_on=AIBuiltinToolRunsOn.CALLER,
            provider_type="text_editor_20250728",
            description=(
                "Asks the caller to view or edit a text file. The call is "
                "named str_replace_based_edit_tool; its input has `command` "
                "(view, create, str_replace, insert) and `path`."
            ),
            options=(
                AIBuiltinToolOptionSpec(
                    name="max_characters",
                    type=TYPE_INTEGER,
                    description="Most characters of a file a view returns.",
                ),
            ),
        ),
        AIBuiltinToolSpec(
            kind=KIND_MEMORY,
            runs_on=AIBuiltinToolRunsOn.CALLER,
            provider_type="memory_20250818",
            description=(
                "Asks the caller to read or write files under /memories. "
                "The call is named memory; its input has `command` (view, "
                "create, str_replace, insert, delete, rename)."
            ),
        ),
    )

    # ── Catalog ──────────────────────────────────────────────────────────

    @classmethod
    def specs(cls, str_model: str, **context: Any) -> dict[str, AIBuiltinToolSpec]:
        """Every Claude model on Anthropic's API offers the same tools."""
        # Normal return with the catalog.
        return {spec.kind: spec for spec in cls.TUPLE_SPECS}

    @classmethod
    def builtin_kind_of_type(cls, str_type: str) -> str | None:
        """
        The kind a Messages tool type is a version of: `web_search` for
        `web_search_20260318`; None when the library has no kind for it.
        """
        # Normal return with the kind, or None.
        return cls.DICT_TYPE_FAMILIES.get(
            REGEX_TYPE_DATE.sub("", str_type.strip().lower())
        )

    @classmethod
    def provider_type(cls, tool: AIBuiltinTool, str_model: str) -> str:
        """As the base class says: the Messages tool type."""
        if tool.native:
            # Early return: already the provider's name.
            return tool.kind
        if tool.kind == KIND_MCP:
            # Early return: the one tool type that offers a server's tools.
            return TYPE_MCP_TOOLSET
        if tool.options.get("type"):
            # Early return with the version the call picked.
            return str(tool.options["type"])
        if tool.kind == KIND_TOOL_SEARCH:
            str_variant: str = str(
                tool.options.get(OPTION_VARIANT) or STR_DEFAULT_TOOL_SEARCH_VARIANT
            ).lower()
            # Early return with the variant's type; the request builder
            # refuses an unknown one.
            return DICT_TOOL_SEARCH_VARIANTS.get(str_variant, (tool.kind,))[0]
        # Normal return with the version the library sends.
        return cls.DICT_TOOL_TYPES.get(tool.kind, (tool.kind,))[0]

    # ── Request ──────────────────────────────────────────────────────────

    @classmethod
    def uses_sandbox(cls, list_provider_tools: list[dict[str, Any]]) -> bool:
        """
        Whether a request's tools can run code, which is when the API lets
        it name a sandbox: code execution, and the web search and web fetch
        versions after the basic ones, which filter results with code.

        Args:
            list_provider_tools: The request's tool definitions.
        """
        # Loop over the tools for one that runs code.
        for dict_tool in list_provider_tools:
            str_type: str = str(dict_tool.get("type") or "")
            str_kind: str | None = cls.builtin_kind_of_type(str_type)
            if str_kind == KIND_CODE_EXECUTION:
                # Early return: code execution itself.
                return True
            if str_kind in (KIND_WEB_SEARCH, KIND_WEB_FETCH) and (
                str_type > cls.DICT_TOOL_TYPES[str_kind][0]
            ):
                # Early return: a later version; the types end in a date.
                return True
        # Normal return: nothing runs code.
        return False

    @classmethod
    def history_betas(cls, list_messages: list[Any]) -> list[str]:
        """
        The beta flags a conversation's earlier turns need: the Messages API
        rejects advisor and MCP blocks in the history without them.
        """
        list_betas: list[str] = []
        # Loop over the conversation's messages.
        for message in list_messages:
            list_blocks: Any = item_field(message, "content")
            if not isinstance(list_blocks, list):
                continue
            # Loop over the message's blocks, matching each to its flag.
            for block in list_blocks:
                str_type: str = str(item_field(block, "type") or "")
                str_beta: str | None = cls.DICT_BLOCK_BETAS.get(str_type)
                if str_type == "server_tool_use" and (
                    item_field(block, "name") == KIND_ADVISOR
                ):
                    str_beta = BETA_ADVISOR
                if str_beta is not None and str_beta not in list_betas:
                    list_betas.append(str_beta)
        # Normal return with the flags, in the order first needed.
        return list_betas

    @classmethod
    def caller_tools(cls, list_tools: list[Any]) -> list[dict[str, Any]]:
        """Maps AITool definitions onto Messages API tool dicts."""
        list_provider_tools: list[dict[str, Any]] = []
        # Loop over tool definitions so each maps to the Messages tool shape.
        for ai_tool in list_tools:
            dict_tool: dict[str, Any] = {
                "name": ai_tool.name,
                "description": ai_tool.description,
                "input_schema": ai_tool.input_schema,
            }
            if ai_tool.strict:
                dict_tool["strict"] = True
            if getattr(ai_tool, "defer_loading", False):
                dict_tool["defer_loading"] = True
            list_provider_tools.append(dict_tool)
        # Normal return with the Messages-shaped tool list.
        return list_provider_tools

    @classmethod
    def builtin_request(
        cls, tuple_tools: tuple[AIBuiltinTool, ...], str_model: str, **context: Any
    ) -> AIToolRequest:
        """Maps built-in tools onto the Messages API's tool definitions."""
        request: AIToolRequest = AIToolRequest()
        list_mcp_servers: list[dict[str, Any]] = []
        # Loop over the call's built-in tools so each maps to its definition.
        for tool in tuple_tools:
            dict_options: dict[str, Any] = dict(tool.options)
            if tool.native:
                # Loop over the beta flags a native tool names for itself.
                for str_beta in dict_options.pop("betas", None) or []:
                    request.add_beta(str(str_beta))
                # The type last: it is the name the policy was checked for.
                request.tools.append({**dict_options, "type": tool.kind})
                continue
            if tool.kind == KIND_MCP:
                list_mcp_servers.append(cls._mcp_server(dict_options))
                request.tools.append(cls._mcp_toolset(dict_options))
                request.add_beta(BETA_MCP)
                continue
            if tool.kind == KIND_TOOL_SEARCH:
                str_variant: str = str(
                    dict_options.pop(OPTION_VARIANT, None)
                    or STR_DEFAULT_TOOL_SEARCH_VARIANT
                ).lower()
                if str_variant not in DICT_TOOL_SEARCH_VARIANTS:
                    raise ValueError(
                        f"tool_search variant {str_variant!r} is not one of "
                        f"{', '.join(sorted(DICT_TOOL_SEARCH_VARIANTS))}."
                    )
                str_type, str_name = DICT_TOOL_SEARCH_VARIANTS[str_variant]
            else:
                str_type, str_name = cls.DICT_TOOL_TYPES[tool.kind]
            dict_tool: dict[str, Any] = {"type": str_type, "name": str_name}
            if tool.max_uses is not None:
                dict_tool["max_uses"] = tool.max_uses
            if tool.allowed_domains:
                dict_tool["allowed_domains"] = list(tool.allowed_domains)
            if tool.blocked_domains:
                dict_tool["blocked_domains"] = list(tool.blocked_domains)
            cls.require_same_kind(tool)
            # The other options are the tool's own fields, sent as given.
            dict_tool.update(dict_options)
            if tool.kind == KIND_ADVISOR:
                request.add_beta(BETA_ADVISOR)
            request.tools.append(dict_tool)
        if list_mcp_servers:
            request.request_fields["mcp_servers"] = list_mcp_servers
        # Normal return with the definitions and what they need.
        return request

    @staticmethod
    def _mcp_server(dict_options: dict[str, Any]) -> dict[str, Any]:
        """One `mcp_servers` entry from the neutral MCP options."""
        dict_server: dict[str, Any] = {
            "type": "url",
            "url": str(dict_options.get(OPTION_SERVER_URL) or ""),
            "name": str(dict_options.get(OPTION_SERVER_LABEL) or ""),
        }
        if dict_options.get(OPTION_AUTHORIZATION):
            dict_server["authorization_token"] = dict_options[OPTION_AUTHORIZATION]
        # Normal return with the server definition.
        return dict_server

    @staticmethod
    def _mcp_toolset(dict_options: dict[str, Any]) -> dict[str, Any]:
        """The `mcp_toolset` tool that offers one server's tools."""
        dict_toolset: dict[str, Any] = {
            "type": TYPE_MCP_TOOLSET,
            "mcp_server_name": str(dict_options.get(OPTION_SERVER_LABEL) or ""),
        }
        list_allowed: Any = dict_options.get(OPTION_ALLOWED_TOOLS)
        if list_allowed is not None:
            if "default_config" in dict_options or "configs" in dict_options:
                # Either one can turn on a tool the list leaves out.
                raise ValueError(
                    "An mcp tool takes allowed_tools, or default_config and "
                    "configs, not both."
                )
            # Off by default, then on for each tool the caller named.
            dict_toolset["default_config"] = {"enabled": False}
            dict_toolset["configs"] = {
                str(str_tool): {"enabled": True} for str_tool in list_allowed
            }
        # Loop over the toolset's own fields a caller set by name.
        for str_name in ("default_config", "configs", "cache_control"):
            if str_name in dict_options:
                dict_toolset[str_name] = dict_options[str_name]
        # Normal return with the toolset definition.
        return dict_toolset

    # ── Reading ──────────────────────────────────────────────────────────

    @classmethod
    def builtin_kind_of_call(cls, str_name: str) -> str | None:
        """The kind a tool_use block's name stands for, when it is built in."""
        # Normal return with the kind, or None for the caller's own tool.
        return cls.DICT_CALLER_TOOL_NAMES.get(str_name)

    @classmethod
    def report(cls, payload: Any, **context: Any) -> AIBuiltinToolReport:
        """
        What a turn's provider-run tools did, read from its content blocks.

        A use is counted from its result block, and only when it ran: a
        result that carries an error (the search limit was reached, the
        page could not be fetched) is not a use and is not billed. Sources
        are the pages the text cites, then the pages web fetch read.

        The later web search and web fetch versions run code of their own to
        filter results. That code is free and the caller did not ask for
        it, so it is listed in `calls` and left out of `uses`.

        Args:
            payload: The turn's content blocks, as dicts.
            **context: `offered_kinds`, the kinds the call offered; without
                it every use is counted.
        """
        offered_kinds: Any = context.get("offered_kinds")
        bool_count_code: bool = not offered_kinds or any(
            str(str_offered).startswith(KIND_CODE_EXECUTION)
            for str_offered in offered_kinds
        )
        report: AIBuiltinToolReport = AIBuiltinToolReport()
        dict_calls: dict[str, AIBuiltinToolCall] = {}
        list_fetched: list[tuple[Any, Any]] = []
        # Loop over the blocks: requests first open a call, results close it.
        for dict_block in payload or []:
            if not isinstance(dict_block, dict):
                continue
            str_type: str = str(dict_block.get("type") or "")
            if str_type in ("server_tool_use", "mcp_tool_use"):
                str_id: str = str(dict_block.get("id") or "")
                str_name: str = str(dict_block.get("name") or "")
                call: AIBuiltinToolCall = AIBuiltinToolCall(
                    id=str_id or None,
                    kind=(
                        KIND_MCP
                        if str_type == "mcp_tool_use"
                        else cls.DICT_SERVER_TOOL_KINDS.get(str_name, str_name)
                    ),
                    input=cls._call_input(dict_block),
                )
                dict_calls[str_id] = call
                report.calls.append(call)
            elif str_type in cls.DICT_RESULT_BLOCK_KINDS:
                str_kind: str = cls.DICT_RESULT_BLOCK_KINDS[str_type]
                str_use_id: str = str(dict_block.get("tool_use_id") or "")
                call_done: AIBuiltinToolCall | None = dict_calls.get(str_use_id)
                if call_done is None:
                    call_done = AIBuiltinToolCall(id=str_use_id or None, kind=str_kind)
                    report.calls.append(call_done)
                cls._read_result(str_type, dict_block, call_done, list_fetched)
                if call_done.ok and (
                    bool_count_code or call_done.kind != KIND_CODE_EXECUTION
                ):
                    report.add_use(call_done.kind)
            elif str_type == "text":
                # Loop over the text's citations; each names a page.
                for citation in dict_block.get("citations") or []:
                    if isinstance(citation, dict):
                        report.add_source(citation.get("url"), citation.get("title"))
        # Loop over the fetched pages, after the cited ones.
        for url, title in list_fetched:
            report.add_source(url, title)
        # Normal return with the turn's report.
        return report

    @staticmethod
    def _call_input(dict_block: dict[str, Any]) -> dict[str, Any]:
        """What the model asked a provider-run tool for."""
        dict_input: Any = dict_block.get("input")
        dict_out: dict[str, Any] = (
            dict(dict_input) if isinstance(dict_input, dict) else {}
        )
        if dict_block.get("type") == "mcp_tool_use":
            dict_out = {
                "server_label": dict_block.get("server_name"),
                "name": dict_block.get("name"),
                "arguments": dict_out,
            }
        # Normal return with the input.
        return dict_out

    @classmethod
    def _read_result(
        cls,
        str_type: str,
        dict_block: dict[str, Any],
        call: AIBuiltinToolCall,
        list_fetched: list[tuple[Any, Any]],
    ) -> None:
        """Fills one call from its result block."""
        content: Any = dict_block.get("content")
        if str_type == "web_search_tool_result":
            # A list of results ran; an error object did not.
            call.ok = isinstance(content, list)
            if not call.ok:
                call.output = cls._error_text(content)
            return None
        if str_type == "web_fetch_tool_result":
            call.ok = isinstance(content, dict) and (
                content.get("type") == "web_fetch_result"
            )
            if call.ok:
                document: Any = content.get("content")
                list_fetched.append(
                    (
                        content.get("url"),
                        document.get("title") if isinstance(document, dict) else None,
                    )
                )
            else:
                call.output = cls._error_text(content)
            return None
        if str_type == "mcp_tool_result":
            call.ok = not bool(dict_block.get("is_error"))
            call.output = cls._joined_text(content)
            return None
        if not isinstance(content, dict):
            call.output = cls._joined_text(content)
            return None
        str_content_type: str = str(content.get("type") or "")
        if str_content_type.endswith("_error") or content.get("error_code"):
            call.ok = False
            call.output = cls._error_text(content)
            return None
        if str_type == "advisor_tool_result":
            # Encrypted advice has no readable text; it is replayed as is.
            call.output = content.get("text") if "text" in content else None
            return None
        if "stdout" in content or "stderr" in content:
            # A shell command the sandbox ran.
            str_stdout: str = str(content.get("stdout") or "")
            str_stderr: str = str(content.get("stderr") or "")
            call.output = str_stdout + (
                ("\n" if str_stdout and str_stderr else "") + str_stderr
            )
            return_code: Any = content.get("return_code")
            call.ok = return_code in (None, 0)
            # Loop over the files the command left for download.
            for dict_file in content.get("content") or []:
                if isinstance(dict_file, dict) and dict_file.get("file_id"):
                    call.files.append(
                        AIBuiltinToolFile(file_id=str(dict_file["file_id"]))
                    )
            return None
        if str_type == "tool_search_tool_result":
            # Loop over the tools the search loaded, by name.
            list_names: list[str] = [
                str(reference.get("tool_name") or reference.get("name") or "")
                for reference in content.get("tool_references") or []
                if isinstance(reference, dict)
            ]
            call.output = ", ".join(name for name in list_names if name) or None
            return None
        # A file view or edit in the sandbox: the text it returned, if any.
        call.output = (
            content.get("content") if isinstance(content.get("content"), str) else None
        )
        return None

    @staticmethod
    def _error_text(content: Any) -> str | None:
        """The error code of a failed result, when it names one."""
        if isinstance(content, dict):
            # Normal return with the code.
            return str(content.get("error_code") or content.get("type") or "") or None
        # Normal return: no code.
        return None

    @staticmethod
    def _joined_text(content: Any) -> str | None:
        """The text of a result whose content is a string or text blocks."""
        if isinstance(content, str):
            # Early return with the string.
            return content or None
        if isinstance(content, list):
            # Normal return with the text blocks joined.
            return (
                "\n".join(
                    str(block.get("text") or "")
                    for block in content
                    if isinstance(block, dict) and block.get("type") == "text"
                )
                or None
            )
        # Normal return: no text.
        return None
