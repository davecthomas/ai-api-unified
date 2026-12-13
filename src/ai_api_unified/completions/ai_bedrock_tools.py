# ai_bedrock_tools.py
"""
Tool adapter for Amazon Bedrock's Converse API (the `bedrock` engine).

Built-in tools AWS runs are Converse system tools, and Amazon Nova 2 has
two: web grounding (web search) and the code interpreter (code execution).
Claude models on Bedrock have none of Anthropic's server tools (no web
search, web fetch, code execution, or MCP connector). Claude 4 and later do
take Anthropic's caller-run shell, text editor, and memory tools, as
Anthropic's own definitions in `additionalModelRequestFields`, with no beta
flag.

Sources: docs.aws.amazon.com/nova/latest/nova2-userguide (using-tools,
web-grounding), the Bedrock API reference for Tool and SystemTool, and
the Bedrock pricing page, read 2026-12-13; and live Converse calls on that
date, which settled what AWS does not document: both system tools on the
`us.` profile of Nova 2 Lite, only the code interpreter on its `global.`
profile, and the three Claude tools on Haiku 4.5 and Sonnet 4.6.
"""

from __future__ import annotations

import json
import re
from typing import Any, ClassVar

from ..builtin_tools import (
    AIBuiltinTool,
    AIBuiltinToolCall,
    AIBuiltinToolKind,
    AIBuiltinToolReport,
    AIBuiltinToolSpec,
)
from .ai_anthropic_tools import AIToolAdapterAnthropic
from .ai_tool_adapter import AIToolAdapter, AIToolRequest

KIND_WEB_SEARCH: str = AIBuiltinToolKind.WEB_SEARCH.value
KIND_CODE_EXECUTION: str = AIBuiltinToolKind.CODE_EXECUTION.value
# Anthropic's caller-run tools that Converse takes on a Claude model.
TUPLE_CLAUDE_CALLER_KINDS: tuple[str, ...] = (
    AIBuiltinToolKind.SHELL.value,
    AIBuiltinToolKind.TEXT_EDITOR.value,
    AIBuiltinToolKind.MEMORY.value,
)

NOVA_GROUNDING_TOOL: str = "nova_grounding"
NOVA_CODE_INTERPRETER_TOOL: str = "nova_code_interpreter"
SERVER_TOOL_USE_TYPE: str = "server_tool_use"
NOVA_GROUNDING_RESULT_TYPE: str = "nova_grounding_result"
NOVA_CODE_INTERPRETER_RESULT_TYPE: str = "nova_code_interpreter_result"

STR_CLAUDE_MODEL_MARKER: str = "anthropic.claude"
# The generation in a Claude 4 or later model id (claude-sonnet-4-6). Claude
# 3 ids put the number first and do not match.
REGEX_CLAUDE_GENERATION: re.Pattern[str] = re.compile(r"anthropic\.claude-[a-z]+-(\d+)")
INT_CALLER_TOOLS_CLAUDE_GENERATION: int = 4
FIELD_ADDITIONAL: str = "additionalModelRequestFields"
STR_NOVA_2_MODEL_MARKER: str = "nova-2"
STR_US_INFERENCE_PROFILE_PREFIX: str = "us."


class AIToolAdapterBedrock(AIToolAdapter):
    """Converse's tool shapes."""

    STR_ENGINE: ClassVar[str] = "bedrock"
    BOOL_NATIVE_TOOLS: ClassVar[bool] = True

    # Each kind's Converse system tool name.
    DICT_SYSTEM_TOOLS: ClassVar[dict[str, str]] = {
        KIND_WEB_SEARCH: NOVA_GROUNDING_TOOL,
        KIND_CODE_EXECUTION: NOVA_CODE_INTERPRETER_TOOL,
    }
    # Converse takes a system tool's name only as written here (checked
    # live: another case, a prefix, and an ARN are all refused).
    DICT_TYPE_KINDS: ClassVar[dict[str, str]] = {
        NOVA_GROUNDING_TOOL: KIND_WEB_SEARCH,
        NOVA_CODE_INTERPRETER_TOOL: KIND_CODE_EXECUTION,
    }
    DICT_RESULT_KINDS: ClassVar[dict[str, str]] = {
        NOVA_GROUNDING_RESULT_TYPE: KIND_WEB_SEARCH,
        NOVA_CODE_INTERPRETER_RESULT_TYPE: KIND_CODE_EXECUTION,
    }

    # Listed only so Converse accepts a history with tool blocks; see
    # apply_request_fields.
    DICT_PLACEHOLDER_TOOL: ClassVar[dict[str, Any]] = {
        "toolSpec": {
            "name": "unused_placeholder",
            "description": "Not a tool. Never call it.",
            "inputSchema": {"json": {"type": "object", "properties": {}}},
        }
    }

    # Neither system tool takes a use limit or a domain filter.
    SPEC_WEB_SEARCH: ClassVar[AIBuiltinToolSpec] = AIBuiltinToolSpec(
        kind=KIND_WEB_SEARCH,
        provider_type=NOVA_GROUNDING_TOOL,
        description=(
            "Amazon's web grounding: searches the web and cites the pages "
            "it used. US inference profiles only."
        ),
    )
    SPEC_CODE_EXECUTION: ClassVar[AIBuiltinToolSpec] = AIBuiltinToolSpec(
        kind=KIND_CODE_EXECUTION,
        provider_type=NOVA_CODE_INTERPRETER_TOOL,
        description=(
            "Amazon's code interpreter: runs Python in a sandbox AWS "
            "manages. The caller's role needs bedrock:InvokeTool."
        ),
    )

    # ── Catalog ──────────────────────────────────────────────────────────

    @classmethod
    def specs(cls, str_model: str, **context: Any) -> dict[str, AIBuiltinToolSpec]:
        """
        The built-in tools a Bedrock model offers: Amazon's system tools on
        Nova 2, and Anthropic's caller-run tools on Claude 4 and later. Web
        grounding also needs a US inference profile (`us.` model id).
        """
        str_name: str = str_model.strip().lower()
        list_specs: list[AIBuiltinToolSpec] = []
        match: re.Match[str] | None = REGEX_CLAUDE_GENERATION.search(str_name)
        if match and int(match.group(1)) >= INT_CALLER_TOOLS_CLAUDE_GENERATION:
            dict_claude: dict[str, AIBuiltinToolSpec] = AIToolAdapterAnthropic.specs(
                str_name
            )
            list_specs.extend(dict_claude[kind] for kind in TUPLE_CLAUDE_CALLER_KINDS)
        if STR_NOVA_2_MODEL_MARKER in str_name:
            if str_name.startswith(STR_US_INFERENCE_PROFILE_PREFIX):
                list_specs.append(cls.SPEC_WEB_SEARCH)
            list_specs.append(cls.SPEC_CODE_EXECUTION)
        # Normal return with the catalog.
        return {spec.kind: spec for spec in list_specs}

    @classmethod
    def builtin_kind_of_type(cls, str_type: str) -> str | None:
        """
        The kind a Converse system tool name stands for, or one of
        Anthropic's tool types, which a Claude model takes: `shell` for
        `bash_20250124`. None when the library has no kind for it.
        """
        # Normal return with the kind, or None.
        return super().builtin_kind_of_type(
            str_type
        ) or AIToolAdapterAnthropic.builtin_kind_of_type(str_type)

    @classmethod
    def provider_type(cls, tool: AIBuiltinTool, str_model: str) -> str:
        """
        As the base class says: Anthropic's tool type on a Claude model, and
        the system tool's name on any other.
        """
        if STR_CLAUDE_MODEL_MARKER in str_model.strip().lower():
            # Early return with Anthropic's name.
            return AIToolAdapterAnthropic.provider_type(tool, str_model)
        # Normal return with the system tool, or a native tool's own name.
        return (
            tool.kind
            if tool.native
            else cls.DICT_SYSTEM_TOOLS.get(tool.kind, tool.kind)
        )

    # ── Request ──────────────────────────────────────────────────────────

    @classmethod
    def caller_tools(cls, list_tools: list[Any]) -> list[dict[str, Any]]:
        """Maps AITool definitions onto Converse toolSpec entries."""
        list_provider_tools: list[dict[str, Any]] = []
        # Loop over tool definitions so each maps to a Converse toolSpec.
        for ai_tool in list_tools:
            dict_tool_spec: dict[str, Any] = {
                "name": ai_tool.name,
                "description": ai_tool.description,
                "inputSchema": {"json": ai_tool.input_schema},
            }
            if ai_tool.strict:
                dict_tool_spec["strict"] = True
            list_provider_tools.append({"toolSpec": dict_tool_spec})
        # Normal return with the Converse-shaped tool list.
        return list_provider_tools

    @classmethod
    def builtin_request(
        cls, tuple_tools: tuple[AIBuiltinTool, ...], str_model: str, **context: Any
    ) -> AIToolRequest:
        """
        Maps built-in tools onto Converse.

        On a Claude model, a named or native tool is one of Anthropic's own
        tool definitions, which Converse takes in
        `additionalModelRequestFields` (a native tool's `betas` option
        becomes `anthropic_beta`). On any other model it is a system tool,
        which Converse takes by name alone.

        Raises:
            ValueError: A system tool has options, which Converse has no
                field for.
        """
        if not tuple_tools:
            # Early return: the call offers none.
            return AIToolRequest()
        request: AIToolRequest = AIToolRequest()
        if STR_CLAUDE_MODEL_MARKER in str_model.strip().lower():
            claude_request: AIToolRequest = AIToolAdapterAnthropic.builtin_request(
                tuple_tools, str_model
            )
            dict_fields: dict[str, Any] = {"tools": claude_request.tools}
            if claude_request.betas:
                dict_fields["anthropic_beta"] = list(claude_request.betas)
            request.request_fields[FIELD_ADDITIONAL] = dict_fields
            # Early return with Anthropic's definitions.
            return request
        # Loop over the call's built-in tools so each maps to its definition.
        for tool in tuple_tools:
            if tool.options:
                raise ValueError(
                    f"The Bedrock system tool {tool.kind} takes no options; "
                    f"remove {', '.join(sorted(tool.options))}."
                )
            request.tools.append(
                {
                    "systemTool": {
                        "name": (
                            tool.kind
                            if tool.native
                            else cls.DICT_SYSTEM_TOOLS[tool.kind]
                        )
                    }
                }
            )
        # Normal return with the definitions and what they need.
        return request

    @classmethod
    def apply_request_fields(
        cls,
        dict_request_kwargs: dict[str, Any],
        request: AIToolRequest,
        messages: list[dict[str, Any]],
    ) -> None:
        """
        Adds Claude's built-in tools to a Converse request that already
        holds its thinking fields and the caller's provider_options, and
        keeps both.

        Converse refuses a history with tool blocks unless `toolConfig`
        lists a tool, and does not count the ones in
        `additionalModelRequestFields`. When the call has no tool of its
        own to list, an unused placeholder stands in on those turns only.

        Args:
            dict_request_kwargs: The Converse request, edited in place.
            request: The call's built-in tools, from `builtin_request`.
            messages: The conversation, to see whether it has tool blocks.
        """
        dict_tools: dict[str, Any] | None = request.request_fields.get(FIELD_ADDITIONAL)
        if dict_tools is None:
            # Early return: no tool rides in the model's own fields.
            return None
        existing: Any = dict_request_kwargs.get(FIELD_ADDITIONAL)
        dict_fields: dict[str, Any] = {
            **(existing if isinstance(existing, dict) else {}),
            "tools": dict_tools["tools"],
        }
        caller_betas: Any = dict_fields.get("anthropic_beta") or []
        list_betas: list[str] = (
            [caller_betas] if isinstance(caller_betas, str) else list(caller_betas)
        )
        # Loop over the tools' beta flags, adding each the caller did not set.
        for str_beta in dict_tools.get("anthropic_beta") or []:
            if str_beta not in list_betas:
                list_betas.append(str_beta)
        if list_betas:
            dict_fields["anthropic_beta"] = list_betas
        dict_request_kwargs[FIELD_ADDITIONAL] = dict_fields
        if "toolConfig" not in dict_request_kwargs and cls._has_tool_blocks(messages):
            dict_request_kwargs["toolConfig"] = {"tools": [cls.DICT_PLACEHOLDER_TOOL]}
        # Normal return after adding the tools.
        return None

    @staticmethod
    def _has_tool_blocks(messages: list[dict[str, Any]]) -> bool:
        """True when a message holds a toolUse or toolResult block."""
        # Normal return with whether any content block is a tool's.
        return any(
            isinstance(block, dict) and ("toolUse" in block or "toolResult" in block)
            for message in messages
            if isinstance(message.get("content"), list)
            for block in message["content"]
        )

    # ── Reading ──────────────────────────────────────────────────────────

    @classmethod
    def builtin_kind_of_call(cls, str_name: str) -> str | None:
        """The kind a toolUse name stands for on a Claude model."""
        # Normal return with the kind, or None for the caller's own tool.
        return AIToolAdapterAnthropic.builtin_kind_of_call(str_name)

    @classmethod
    def report(cls, payload: Any, **context: Any) -> AIBuiltinToolReport:
        """
        What a turn's system tools did, read from its Converse content
        blocks: a use for each tool result that succeeded, and a source for
        each page a `citationsContent` block cites.

        Args:
            payload: The output message's content blocks.
        """
        report: AIBuiltinToolReport = AIBuiltinToolReport()
        dict_calls: dict[str, AIBuiltinToolCall] = {}
        # Loop over the blocks: a tool use opens a call, its result closes it.
        for dict_block in payload or []:
            if not isinstance(dict_block, dict):
                continue
            dict_use: Any = dict_block.get("toolUse")
            if (
                isinstance(dict_use, dict)
                and dict_use.get("type") == SERVER_TOOL_USE_TYPE
            ):
                str_name: str = str(dict_use.get("name") or "")
                str_id: str = str(dict_use.get("toolUseId") or "")
                dict_input: Any = dict_use.get("input")
                call: AIBuiltinToolCall = AIBuiltinToolCall(
                    id=str_id or None,
                    kind=cls.DICT_TYPE_KINDS.get(str_name, str_name),
                    input=dict(dict_input) if isinstance(dict_input, dict) else {},
                )
                dict_calls[str_id] = call
                report.calls.append(call)
            dict_result: Any = dict_block.get("toolResult")
            if isinstance(dict_result, dict) and dict_result.get("type"):
                cls._read_result(dict_result, dict_calls, report)
            dict_citations: Any = dict_block.get("citationsContent")
            if not isinstance(dict_citations, dict):
                continue
            # Loop over the block's citations; each names a web page.
            for dict_citation in dict_citations.get("citations") or []:
                dict_location: Any = (
                    dict_citation.get("location")
                    if isinstance(dict_citation, dict)
                    else None
                )
                dict_web: Any = (
                    dict_location.get("web")
                    if isinstance(dict_location, dict)
                    else None
                )
                if isinstance(dict_web, dict):
                    report.add_source(dict_web.get("url"), dict_citation.get("title"))
        # Normal return with the turn's report.
        return report

    @classmethod
    def _read_result(
        cls,
        dict_result: dict[str, Any],
        dict_calls: dict[str, AIBuiltinToolCall],
        report: AIBuiltinToolReport,
    ) -> None:
        """Closes one system tool call from its result block."""
        str_type: str = str(dict_result.get("type") or "")
        str_kind: str | None = cls.DICT_RESULT_KINDS.get(str_type)
        str_id: str = str(dict_result.get("toolUseId") or "")
        call: AIBuiltinToolCall | None = dict_calls.get(str_id)
        if call is None:
            if str_kind is None:
                # Early return: not a system tool's result.
                return None
            call = AIBuiltinToolCall(id=str_id or None, kind=str_kind)
            report.calls.append(call)
        call.ok = dict_result.get("status") in (None, "success")
        if call.kind == KIND_CODE_EXECUTION:
            dict_run: dict[str, Any] = cls._code_result(dict_result.get("content"))
            str_stdout: str = str(dict_run.get("stdOut") or "")
            str_stderr: str = str(dict_run.get("stdErr") or "")
            call.output = (
                str_stdout + ("\n" if str_stdout and str_stderr else "") + str_stderr
            ) or None
            if dict_run.get("isError") or dict_run.get("exitCode") not in (None, 0):
                call.ok = False
        if call.ok:
            report.add_use(call.kind)
        # Normal return after closing the call.
        return None

    @staticmethod
    def _code_result(content: Any) -> dict[str, Any]:
        """
        The code interpreter's result, which AWS returns as a JSON object
        or as its JSON text.
        """
        # Loop over the result's content entries for the first object.
        for dict_entry in content or []:
            if not isinstance(dict_entry, dict):
                continue
            if isinstance(dict_entry.get("json"), dict):
                # Early return with the object.
                return dict_entry["json"]
            str_text: Any = dict_entry.get("text")
            if isinstance(str_text, str):
                try:
                    parsed: Any = json.loads(str_text)
                except json.JSONDecodeError:
                    # Early return with the text as the program's output.
                    return {"stdOut": str_text}
                if isinstance(parsed, dict):
                    # Early return with the parsed object.
                    return parsed
        # Normal return: nothing to read.
        return {}
