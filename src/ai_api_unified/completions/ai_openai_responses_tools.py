# ai_openai_responses_tools.py
"""
Tool adapter for OpenAI's Responses API (the `openai-responses` engine).

Built-in tools the API runs: web search, file search, the code interpreter
(code execution), image generation, a remote MCP server, and tool search.
Built-in tools the caller runs: the shell (in its local mode) and
apply_patch. The model requests those as typed output items
(`shell_call`, `apply_patch_call`), not function calls, and takes the
result as a matching typed input item, so this adapter turns each into an
AIToolCall and builds the typed result.

Sources: developers.openai.com/api/docs/guides/tools and one guide per
tool, the Responses create reference, and the pricing page, read
2026-12-13.
"""

from __future__ import annotations

import base64
import binascii
import json
import mimetypes
import re
from typing import Any, ClassVar

from ..ai_base import AIToolCall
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
    OPTION_SPEC_MAX_USES,
    TUPLE_DOMAIN_OPTION_SPECS,
    TUPLE_MCP_OPTION_SPECS,
    TYPE_INTEGER,
    TYPE_OBJECT,
    TYPE_STRING,
    TYPE_STRING_LIST,
    AIToolAdapter,
    AIToolRequest,
    item_dict,
    item_field,
)

KIND_WEB_SEARCH: str = AIBuiltinToolKind.WEB_SEARCH.value
KIND_FILE_SEARCH: str = AIBuiltinToolKind.FILE_SEARCH.value
KIND_CODE_EXECUTION: str = AIBuiltinToolKind.CODE_EXECUTION.value
KIND_IMAGE_GENERATION: str = AIBuiltinToolKind.IMAGE_GENERATION.value
KIND_MCP: str = AIBuiltinToolKind.MCP.value
KIND_TOOL_SEARCH: str = AIBuiltinToolKind.TOOL_SEARCH.value
KIND_SHELL: str = AIBuiltinToolKind.SHELL.value
KIND_APPLY_PATCH: str = AIBuiltinToolKind.APPLY_PATCH.value

# Output item types the caller answers, and the kind each stands for (None
# for an item with no kind of its own).
ITEM_SHELL_CALL: str = "shell_call"
ITEM_APPLY_PATCH_CALL: str = "apply_patch_call"
ITEM_COMPUTER_CALL: str = "computer_call"
ITEM_TOOL_SEARCH_CALL: str = "tool_search_call"
ITEM_MCP_APPROVAL_REQUEST: str = "mcp_approval_request"
DICT_TYPED_CALL_KINDS: dict[str, str | None] = {
    ITEM_SHELL_CALL: KIND_SHELL,
    ITEM_APPLY_PATCH_CALL: KIND_APPLY_PATCH,
    ITEM_COMPUTER_CALL: None,
    ITEM_TOOL_SEARCH_CALL: KIND_TOOL_SEARCH,
    ITEM_MCP_APPROVAL_REQUEST: KIND_MCP,
}
# Separates the item type from the provider's call id in an AIToolCall id.
STR_TYPED_ID_SEPARATOR: str = ":"
# The request field that caps built-in tool calls for the whole response.
FIELD_MAX_TOOL_CALLS: str = "max_tool_calls"

# The date a dated tool type ends with: web_search_2025_08_26.
REGEX_TYPE_DATE: re.Pattern[str] = re.compile(r"_\d{4}_\d{2}_\d{2}$")
REGEX_GPT_VERSION: re.Pattern[str] = re.compile(r"^gpt-(\d+)(?:\.(\d+))?")

# The API leaves a code run's output out of the response unless asked.
INCLUDE_CODE_OUTPUTS: str = "code_interpreter_call.outputs"
REGEX_DATA_URL: re.Pattern[str] = re.compile(r"^data:([^;,]+);base64,(.*)$", re.DOTALL)

# Introduces a generated image that is replayed as content.
STR_REPLAYED_IMAGE: str = "The image you generated in your last turn:"
# The first version that appends `instructions` after the input.
TUPLE_APPENDED_INSTRUCTIONS_VERSION: tuple[int, int] = (6, 2)

STR_SHARED_LIMIT: str = (
    "Most built-in tool calls in the response. OpenAI takes one limit for "
    "every built-in tool in a call, so the lowest max_uses is the one sent."
)
OPTION_SPEC_SHARED_MAX_USES: AIBuiltinToolOptionSpec = OPTION_SPEC_MAX_USES.model_copy(
    update={"description": STR_SHARED_LIMIT}
)


def appends_instructions(str_model: str) -> bool:
    """
    True for a model that reads the `instructions` field after the input, where
    the prompt cache cannot reach it: GPT-6.2 and later.
    """
    match: re.Match[str] | None = REGEX_GPT_VERSION.match(str_model.strip().lower())
    # Normal return comparing the model's version with the first such one.
    return match is not None and (
        (int(match.group(1)), int(match.group(2) or 0))
        >= TUPLE_APPENDED_INSTRUCTIONS_VERSION
    )


class AIToolAdapterOpenAIResponses(AIToolAdapter):
    """The Responses API's tool shapes."""

    STR_ENGINE: ClassVar[str] = "openai-responses"
    BOOL_NATIVE_TOOLS: ClassVar[bool] = True
    TUPLE_API_HOSTS: ClassVar[tuple[str, ...]] = ("api.openai.com",)
    DICT_TYPE_KINDS: ClassVar[dict[str, str]] = {
        "web_search": KIND_WEB_SEARCH,
        "web_search_preview": KIND_WEB_SEARCH,
        "file_search": KIND_FILE_SEARCH,
        "code_interpreter": KIND_CODE_EXECUTION,
        # OpenAI runs JavaScript the model writes to call the other tools.
        "programmatic_tool_calling": KIND_CODE_EXECUTION,
        "mcp": KIND_MCP,
        "image_generation": KIND_IMAGE_GENERATION,
        "tool_search": KIND_TOOL_SEARCH,
        "shell": KIND_SHELL,
        "local_shell": KIND_SHELL,
        "apply_patch": KIND_APPLY_PATCH,
    }

    SPEC_WEB_SEARCH: ClassVar[AIBuiltinToolSpec] = AIBuiltinToolSpec(
        kind=KIND_WEB_SEARCH,
        provider_type="web_search",
        description="Searches the web and cites the pages it used.",
        options=(
            OPTION_SPEC_SHARED_MAX_USES,
            *TUPLE_DOMAIN_OPTION_SPECS,
            AIBuiltinToolOptionSpec(
                name="search_context_size",
                type=TYPE_STRING,
                description="How much search content the model reads: low, medium, high.",
            ),
            AIBuiltinToolOptionSpec(
                name="user_location",
                type=TYPE_OBJECT,
                description="An approximate location to localize results.",
            ),
        ),
    )
    SPEC_FILE_SEARCH: ClassVar[AIBuiltinToolSpec] = AIBuiltinToolSpec(
        kind=KIND_FILE_SEARCH,
        provider_type="file_search",
        description="Searches files in the caller's OpenAI vector stores.",
        options=(
            AIBuiltinToolOptionSpec(
                name="vector_store_ids",
                type=TYPE_STRING_LIST,
                required=True,
                description="The vector stores to search.",
            ),
            OPTION_SPEC_SHARED_MAX_USES,
            AIBuiltinToolOptionSpec(
                name="max_num_results",
                type=TYPE_INTEGER,
                description="Most results one search returns, 1 to 50.",
            ),
            AIBuiltinToolOptionSpec(
                name="filters",
                type=TYPE_OBJECT,
                description="A filter on the files' attributes.",
            ),
        ),
    )
    SPEC_CODE_EXECUTION: ClassVar[AIBuiltinToolSpec] = AIBuiltinToolSpec(
        kind=KIND_CODE_EXECUTION,
        provider_type="code_interpreter",
        description=(
            "Runs Python in OpenAI's sandboxed container. The call reports "
            "what the code printed and the images it showed. OpenAI marks "
            "code that raised as completed, with no output."
        ),
        options=(
            AIBuiltinToolOptionSpec(
                name="container",
                type=TYPE_OBJECT,
                description=(
                    'The container: an id, or settings. Default {"type": '
                    '"auto"}, a container OpenAI creates and reuses.'
                ),
            ),
        ),
    )
    SPEC_IMAGE_GENERATION: ClassVar[AIBuiltinToolSpec] = AIBuiltinToolSpec(
        kind=KIND_IMAGE_GENERATION,
        provider_type="image_generation",
        description="Makes or edits an image; the turn returns its bytes.",
        options=(
            AIBuiltinToolOptionSpec(
                name="size", type=TYPE_STRING, description="The image's size."
            ),
            AIBuiltinToolOptionSpec(
                name="quality", type=TYPE_STRING, description="The image's quality."
            ),
            AIBuiltinToolOptionSpec(
                name="output_format",
                type=TYPE_STRING,
                description="The image's file format, png by default.",
            ),
            AIBuiltinToolOptionSpec(
                name="background",
                type=TYPE_STRING,
                description="The background: transparent, opaque, or auto.",
            ),
        ),
    )
    SPEC_MCP: ClassVar[AIBuiltinToolSpec] = AIBuiltinToolSpec(
        kind=KIND_MCP,
        provider_type="mcp",
        description=(
            "Calls the tools of a remote MCP server; OpenAI makes the " "connection."
        ),
        options=(
            *TUPLE_MCP_OPTION_SPECS,
            AIBuiltinToolOptionSpec(
                name="require_approval",
                type=TYPE_STRING,
                description=(
                    "never (the library's default): the server's tools run "
                    "without asking. always: each call first arrives as a "
                    "tool call named mcp_approval_request, answered with "
                    '{"approve": true} or {"approve": false}.'
                ),
            ),
        ),
    )
    SPEC_TOOL_SEARCH: ClassVar[AIBuiltinToolSpec] = AIBuiltinToolSpec(
        kind=KIND_TOOL_SEARCH,
        provider_type="tool_search",
        description=(
            "Finds the caller's own tools that were offered with "
            "defer_loading, and loads the ones a request needs."
        ),
    )
    SPEC_SHELL: ClassVar[AIBuiltinToolSpec] = AIBuiltinToolSpec(
        kind=KIND_SHELL,
        runs_on=AIBuiltinToolRunsOn.CALLER,
        provider_type="shell",
        description=(
            "Asks the caller to run shell commands. The call is named "
            "shell; its input has `commands`. Answer with stdout, stderr, "
            "and exit_code."
        ),
        options=(
            AIBuiltinToolOptionSpec(
                name="environment",
                type=TYPE_OBJECT,
                description=(
                    'Where commands run. Default {"type": "local"}: the '
                    'caller runs them. {"type": "container_auto"} has '
                    "OpenAI run them in a hosted container."
                ),
            ),
        ),
    )
    SPEC_APPLY_PATCH: ClassVar[AIBuiltinToolSpec] = AIBuiltinToolSpec(
        kind=KIND_APPLY_PATCH,
        runs_on=AIBuiltinToolRunsOn.CALLER,
        provider_type="apply_patch",
        description=(
            "Asks the caller to create, update, or delete a file. The call "
            "is named apply_patch; its input has `type`, `path`, and a "
            "`diff`."
        ),
    )

    # The first model version that has each tool that not every model has.
    DICT_MINIMUM_VERSIONS: ClassVar[dict[str, tuple[int, int]]] = {
        KIND_IMAGE_GENERATION: (5, 2),
        KIND_SHELL: (5, 2),
        KIND_APPLY_PATCH: (5, 1),
        KIND_TOOL_SEARCH: (5, 4),
    }
    # Model name parts that mark a variant without image generation.
    TUPLE_NO_IMAGE_GENERATION_MARKERS: ClassVar[tuple[str, ...]] = ("nano",)

    # ── Catalog ──────────────────────────────────────────────────────────

    @classmethod
    def specs(cls, str_model: str, **context: Any) -> dict[str, AIBuiltinToolSpec]:
        """
        The built-in tools a model offers on OpenAI's own API.

        Web search, file search, the code interpreter, and MCP are on
        every model. The others start at a model version.
        """
        str_name: str = str_model.strip().lower()
        match: re.Match[str] | None = REGEX_GPT_VERSION.match(str_name)
        tuple_version: tuple[int, int] = (
            (int(match.group(1)), int(match.group(2) or 0)) if match else (0, 0)
        )
        list_specs: list[AIBuiltinToolSpec] = [
            cls.SPEC_WEB_SEARCH,
            cls.SPEC_FILE_SEARCH,
            cls.SPEC_CODE_EXECUTION,
            cls.SPEC_MCP,
        ]
        # Loop over the version-gated tools, keeping the ones the model has.
        for spec in (
            cls.SPEC_IMAGE_GENERATION,
            cls.SPEC_TOOL_SEARCH,
            cls.SPEC_SHELL,
            cls.SPEC_APPLY_PATCH,
        ):
            if tuple_version < cls.DICT_MINIMUM_VERSIONS[spec.kind]:
                continue
            if spec.kind == KIND_IMAGE_GENERATION and any(
                marker in str_name for marker in cls.TUPLE_NO_IMAGE_GENERATION_MARKERS
            ):
                continue
            list_specs.append(spec)
        # Normal return with the catalog.
        return {spec.kind: spec for spec in list_specs}

    # ── Request ──────────────────────────────────────────────────────────

    @classmethod
    def caller_tools(cls, list_tools: list[Any]) -> list[dict[str, Any]]:
        """Maps AITool definitions onto Responses function tools."""
        list_provider_tools: list[dict[str, Any]] = []
        # Loop over tool definitions so each maps to the Responses tool shape.
        for ai_tool in list_tools:
            dict_tool: dict[str, Any] = {
                "type": "function",
                "name": ai_tool.name,
                "description": ai_tool.description,
                "parameters": ai_tool.input_schema,
            }
            if ai_tool.strict:
                dict_tool["strict"] = True
            if getattr(ai_tool, "defer_loading", False):
                dict_tool["defer_loading"] = True
            list_provider_tools.append(dict_tool)
        # Normal return with the Responses-shaped tool list.
        return list_provider_tools

    @classmethod
    def builtin_kind_of_type(cls, str_type: str) -> str | None:
        """As the base class says, for a dated type too."""
        # Normal return with the kind, or None.
        return super().builtin_kind_of_type(
            REGEX_TYPE_DATE.sub("", str_type.strip().lower())
        )

    @classmethod
    def provider_type(cls, tool: AIBuiltinTool, str_model: str) -> str:
        """As the base class says: the Responses tool type."""
        if not tool.native and tool.options.get("type"):
            # Early return with the version the call picked.
            return str(tool.options["type"])
        # Normal return: code execution alone goes by another name.
        return "code_interpreter" if tool.kind == KIND_CODE_EXECUTION else tool.kind

    @classmethod
    def needs_caller(cls, tool: AIBuiltinTool, spec: AIBuiltinToolSpec) -> bool:
        """
        As the base class says, with the two options that change it: a shell
        with a hosted environment runs at OpenAI, and an MCP server that
        requires approval asks the caller for it.
        """
        if tool.kind == KIND_SHELL:
            environment: Any = tool.options.get("environment")
            # Early return: only the local environment is the caller's.
            return (
                not isinstance(environment, dict)
                or environment.get("type", "local") == "local"
            )
        if tool.kind == KIND_MCP:
            # Early return: every setting but "never" can ask for approval.
            return (tool.options.get("require_approval") or "never") != "never"
        # Normal return with what the kind says.
        return super().needs_caller(tool, spec)

    @classmethod
    def builtin_request(
        cls, tuple_tools: tuple[AIBuiltinTool, ...], str_model: str, **context: Any
    ) -> AIToolRequest:
        """Maps built-in tools onto the Responses API's tool definitions."""
        request: AIToolRequest = AIToolRequest()
        list_limits: list[int] = []
        # Loop over the call's built-in tools so each maps to its definition.
        for tool in tuple_tools:
            dict_options: dict[str, Any] = dict(tool.options)
            if tool.max_uses is not None:
                list_limits.append(tool.max_uses)
            if tool.native:
                # The type last: it is the name the policy was checked for.
                request.tools.append({**dict_options, "type": tool.kind})
                continue
            cls.require_same_kind(tool)
            dict_tool: dict[str, Any]
            if tool.kind == KIND_WEB_SEARCH:
                dict_tool = {"type": "web_search"}
                dict_filters: dict[str, Any] = dict(
                    dict_options.pop("filters", {}) or {}
                )
                if tool.allowed_domains:
                    dict_filters["allowed_domains"] = list(tool.allowed_domains)
                if tool.blocked_domains:
                    dict_filters["blocked_domains"] = list(tool.blocked_domains)
                if dict_filters:
                    dict_tool["filters"] = dict_filters
            elif tool.kind == KIND_CODE_EXECUTION:
                request.request_fields["include"] = [INCLUDE_CODE_OUTPUTS]
                dict_tool = {
                    "type": "code_interpreter",
                    "container": dict_options.pop("container", None)
                    or {"type": "auto"},
                }
            elif tool.kind == KIND_MCP:
                dict_tool = {
                    "type": "mcp",
                    "require_approval": dict_options.pop("require_approval", None)
                    or "never",
                }
            elif tool.kind == KIND_SHELL:
                dict_tool = {
                    "type": "shell",
                    "environment": dict_options.pop("environment", None)
                    or {"type": "local"},
                }
            else:
                # file_search, image_generation, tool_search, apply_patch:
                # the kind's name is the Responses tool type.
                dict_tool = {"type": tool.kind}
            # The other options are the tool's own fields, sent as given.
            dict_tool.update(dict_options)
            request.tools.append(dict_tool)
        if list_limits:
            request.request_fields[FIELD_MAX_TOOL_CALLS] = min(list_limits)
        # Normal return with the definitions and what they need.
        return request

    @staticmethod
    def keep_use_limit(
        dict_request_kwargs: dict[str, Any], request: AIToolRequest
    ) -> None:
        """
        Keeps a tool's `max_uses` after the caller's provider_options are
        merged: they may lower the request's limit and never raise it.

        Args:
            dict_request_kwargs: The merged request, edited in place.
            request: The call's built-in tools, from `builtin_request`.
        """
        int_limit: int | None = request.request_fields.get(FIELD_MAX_TOOL_CALLS)
        if int_limit is None:
            # Early return: no tool set a limit; the caller's own one stands.
            return None
        list_limits: list[int] = [int_limit]
        extra_body: Any = dict_request_kwargs.get("extra_body")
        # Loop over the two places provider_options can set the field.
        for holder in (dict_request_kwargs, extra_body):
            value: Any = (
                holder.get(FIELD_MAX_TOOL_CALLS) if isinstance(holder, dict) else None
            )
            if isinstance(value, int) and not isinstance(value, bool):
                list_limits.append(value)
        dict_request_kwargs[FIELD_MAX_TOOL_CALLS] = min(list_limits)
        if isinstance(extra_body, dict) and FIELD_MAX_TOOL_CALLS in extra_body:
            # The SDK merges extra_body over the request. A copy, so the
            # caller's own dict stays as it was.
            dict_request_kwargs["extra_body"] = {
                str_key: value
                for str_key, value in extra_body.items()
                if str_key != FIELD_MAX_TOOL_CALLS
            }
        # Normal return after keeping the lowest limit.
        return None

    # ── Reading ──────────────────────────────────────────────────────────

    @classmethod
    def keep_unstored_images(cls, dict_request: dict[str, Any]) -> None:
        """
        Replays generated images as content, since OpenAI may not have them.

        OpenAI looks a replayed image_generation_call up by its id, and
        answers 404 unless the turn that made it was stored. This request's
        own `store` does not say whether that turn was, so the image always
        goes back as a user message holding the same bytes, which the model
        sees and can edit. A call with no image goes back by id when the
        caller has OpenAI keep the conversation, and is left out otherwise.
        The request's `input` is replaced, never the caller's list.

        Args:
            dict_request: The request, after provider_options merged.
        """
        list_items: Any = dict_request.get("input")
        if "store" not in dict_request or not isinstance(list_items, list):
            # Early return: another server's request, or plain text input.
            return
        list_kept: list[Any] = []
        # Loop over the input items to swap each generated image.
        for item in list_items:
            if item_field(item, "type") != "image_generation_call":
                list_kept.append(item)
                continue
            str_result: str = str(item_field(item, "result") or "")
            if not str_result:
                if dict_request["store"] is not False:
                    list_kept.append(item)
                continue
            str_format: str = str(item_field(item, "output_format") or "png")
            list_kept.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": STR_REPLAYED_IMAGE},
                        {
                            "type": "input_image",
                            "image_url": f"data:image/{str_format};base64,{str_result}",
                        },
                    ],
                }
            )
        dict_request["input"] = list_kept

    @classmethod
    def _answered_shell_ids(cls, list_items: list[Any]) -> set[str]:
        """Call ids of shell calls OpenAI ran itself: their output is here."""
        # Normal return with the ids that have an output item.
        return {
            str(item_field(item, "call_id") or "")
            for item in list_items
            if str(item_field(item, "type") or "") == "shell_call_output"
        }

    @classmethod
    def typed_tool_calls(cls, payload: Any) -> list[AIToolCall]:
        """
        The typed output items the caller answers, as tool calls.

        Args:
            payload: The response's output items.

        Returns:
            One AIToolCall per item. Its id is the item type, a colon, and
            the provider's call id, which `tool_result_message` reads back.
        """
        list_items: list[Any] = list(payload or [])
        set_answered: set[str] = cls._answered_shell_ids(list_items)
        list_calls: list[AIToolCall] = []
        # Loop over the output items, keeping the ones the caller answers.
        for item in list_items:
            str_type: str = str(item_field(item, "type") or "")
            if str_type not in DICT_TYPED_CALL_KINDS:
                continue
            str_call_id: str = str(item_field(item, "call_id") or "")
            if str_type == ITEM_SHELL_CALL and str_call_id in set_answered:
                # A hosted shell call: OpenAI ran it.
                continue
            if str_type == ITEM_TOOL_SEARCH_CALL and not str_call_id:
                # A hosted tool search: OpenAI ran it.
                continue
            if str_type == ITEM_MCP_APPROVAL_REQUEST:
                str_call_id = str(item_field(item, "id") or "")
            str_kind: str | None = DICT_TYPED_CALL_KINDS[str_type]
            list_calls.append(
                AIToolCall(
                    id=f"{str_type}{STR_TYPED_ID_SEPARATOR}{str_call_id}",
                    name=(
                        str_type
                        if str_type in (ITEM_MCP_APPROVAL_REQUEST, ITEM_COMPUTER_CALL)
                        else str(str_kind)
                    ),
                    input=cls._typed_call_input(str_type, item),
                    builtin_tool=str_kind,
                )
            )
        # Normal return with the calls the caller runs.
        return list_calls

    @staticmethod
    def _typed_call_input(str_type: str, item: Any) -> dict[str, Any]:
        """What a typed call asks the caller to do."""
        dict_item: dict[str, Any] = item_dict(item)
        if str_type == ITEM_SHELL_CALL:
            # Normal return with the commands and their limits.
            return dict(dict_item.get("action") or {})
        if str_type == ITEM_APPLY_PATCH_CALL:
            # Normal return with the file operation.
            return dict(dict_item.get("operation") or {})
        if str_type == ITEM_MCP_APPROVAL_REQUEST:
            # Normal return with the MCP call that waits for approval.
            return {
                "server_label": dict_item.get("server_label"),
                "name": dict_item.get("name"),
                "arguments": _parsed_json(dict_item.get("arguments")),
            }
        if str_type == ITEM_TOOL_SEARCH_CALL:
            # Normal return with the search arguments.
            return _parsed_object(dict_item.get("arguments"))
        # A computer call: its actions and pending safety checks.
        return {
            str_key: value
            for str_key, value in dict_item.items()
            if str_key not in ("type", "id", "call_id", "status")
        }

    @classmethod
    def tool_result_message(
        cls, *, tool_call_id: str, result: dict[str, Any], is_error: bool
    ) -> dict[str, Any] | None:
        """The typed input item that answers a call from `typed_tool_calls`."""
        str_type, str_separator, str_call_id = tool_call_id.partition(
            STR_TYPED_ID_SEPARATOR
        )
        if not str_separator or str_type not in DICT_TYPED_CALL_KINDS:
            # Early return: an ordinary function call.
            return None
        if str_type == ITEM_SHELL_CALL:
            dict_item: dict[str, Any] = {
                "type": "shell_call_output",
                "call_id": str_call_id,
                "output": cls._shell_output(result, is_error),
            }
            if "max_output_length" in result:
                dict_item["max_output_length"] = result["max_output_length"]
            # Early return with the shell result.
            return dict_item
        if str_type == ITEM_APPLY_PATCH_CALL:
            output: Any = result.get("output")
            # Early return with the patch result.
            return {
                "type": "apply_patch_call_output",
                "call_id": str_call_id,
                "status": "failed" if is_error else result.get("status", "completed"),
                "output": output if isinstance(output, str) else json.dumps(result),
            }
        if str_type == ITEM_MCP_APPROVAL_REQUEST:
            # Only an explicit true approves: a result that says nothing, or
            # says it some other way, must not let the call run.
            dict_response: dict[str, Any] = {
                "type": "mcp_approval_response",
                "approval_request_id": str_call_id,
                "approve": result.get("approve") is True and not is_error,
            }
            if result.get("reason"):
                dict_response["reason"] = str(result["reason"])
            # Early return with the approval answer.
            return dict_response
        if str_type == ITEM_TOOL_SEARCH_CALL:
            # Early return with the tools the caller's search found.
            return {
                "type": "tool_search_output",
                "execution": "client",
                "call_id": str_call_id,
                "status": "completed",
                "tools": list(result.get("tools") or []),
            }
        # A computer call: the result holds the screenshot, as OpenAI
        # names it. The type and the call id come last, so the result cannot
        # pass for another item or answer another call.
        return {**result, "type": "computer_call_output", "call_id": str_call_id}

    @staticmethod
    def _shell_output(result: dict[str, Any], is_error: bool) -> list[dict[str, Any]]:
        """The shell result in OpenAI's shape, from the neutral fields."""
        if isinstance(result.get("output"), list):
            # Early return: already in OpenAI's shape.
            return list(result["output"])
        bool_plain: bool = any(
            str_key in result for str_key in ("stdout", "stderr", "exit_code")
        )
        str_stdout: str = str(result.get("stdout") or "")
        str_stderr: str = str(result.get("stderr") or "")
        if not bool_plain:
            # No shell fields: the whole result is the output text.
            str_text: str = json.dumps(result)
            str_stdout, str_stderr = ("", str_text) if is_error else (str_text, "")
        dict_outcome: dict[str, Any] = (
            {"type": "timeout"}
            if result.get("timeout")
            else {
                "type": "exit",
                "exit_code": int(result.get("exit_code", 1 if is_error else 0)),
            }
        )
        # Normal return with one command result.
        return [{"stdout": str_stdout, "stderr": str_stderr, "outcome": dict_outcome}]

    @classmethod
    def report(cls, payload: Any, **context: Any) -> AIBuiltinToolReport:
        """
        What a turn's provider-run tools did, read from its output items.

        The API reports no use counts, so a use is each completed tool
        item. For web search that is each `web_search_call` that searched:
        opening a result page or finding text in it is part of the same
        search. Sources are the pages the answer's `url_citation`
        annotations cite. A file the answer cites is listed on the call
        that found it or made it.

        Args:
            payload: The response's output items.
        """
        list_items: list[Any] = list(payload or [])
        set_answered: set[str] = cls._answered_shell_ids(list_items)
        report: AIBuiltinToolReport = AIBuiltinToolReport()
        dict_by_call_id: dict[str, AIBuiltinToolCall] = {}
        # The calls a file citation can belong to: the one that ran in the
        # file's container, and the latest file search.
        dict_by_container: dict[str, AIBuiltinToolCall] = {}
        call_files: AIBuiltinToolCall | None = None
        # Loop over the output items, recording each tool the API ran.
        for item in list_items:
            str_type: str = str(item_field(item, "type") or "")
            str_status: str = str(item_field(item, "status") or "completed")
            bool_done: bool = str_status == "completed"
            str_id: str | None = str(item_field(item, "id") or "") or None
            if str_type == "web_search_call":
                action: Any = item_field(item, "action")
                str_action: str = str(item_field(action, "type") or "")
                report.add_call(
                    AIBuiltinToolCall(
                        id=str_id,
                        kind=KIND_WEB_SEARCH,
                        ok=bool_done,
                        input=_without_type(item_dict(action)),
                    ),
                    bool_count=str_action in ("", "search"),
                )
            elif str_type == "file_search_call":
                call_files = AIBuiltinToolCall(
                    id=str_id,
                    kind=KIND_FILE_SEARCH,
                    ok=bool_done,
                    input={"queries": list(item_field(item, "queries") or [])},
                )
                report.add_call(call_files)
            elif str_type == "code_interpreter_call":
                str_container: str = str(item_field(item, "container_id") or "")
                call_code: AIBuiltinToolCall = AIBuiltinToolCall(
                    id=str_id,
                    kind=KIND_CODE_EXECUTION,
                    ok=bool_done,
                    input={
                        "code": item_field(item, "code"),
                        "container_id": item_field(item, "container_id"),
                    },
                    output=cls._code_logs(item_field(item, "outputs")),
                    files=cls._code_images(item_field(item, "outputs")),
                )
                report.add_call(call_code)
                dict_by_container[str_container] = call_code
            elif str_type == "image_generation_call":
                report.add_call(cls._image_call(item, str_id))
            elif str_type == "mcp_call":
                report.add_call(
                    AIBuiltinToolCall(
                        id=str_id,
                        kind=KIND_MCP,
                        ok=item_field(item, "error") is None and str_status != "failed",
                        input={
                            "server_label": item_field(item, "server_label"),
                            "name": item_field(item, "name"),
                            "arguments": _parsed_json(item_field(item, "arguments")),
                        },
                        output=_text_or_none(
                            item_field(item, "output") or item_field(item, "error")
                        ),
                    )
                )
            elif str_type == ITEM_TOOL_SEARCH_CALL and not item_field(item, "call_id"):
                call_search: AIBuiltinToolCall = AIBuiltinToolCall(
                    id=str_id,
                    kind=KIND_TOOL_SEARCH,
                    ok=bool_done,
                    input=_parsed_object(item_field(item, "arguments")),
                )
                report.add_call(call_search)
                dict_by_call_id["tool_search"] = call_search
            elif str_type == "tool_search_output" and not item_field(item, "call_id"):
                call_found: AIBuiltinToolCall | None = dict_by_call_id.get(
                    "tool_search"
                )
                if call_found is not None:
                    # Loop over the tools the search loaded, by name.
                    call_found.output = (
                        ", ".join(
                            str(item_field(tool, "name") or "")
                            for tool in item_field(item, "tools") or []
                            if item_field(tool, "name")
                        )
                        or None
                    )
            elif str_type == ITEM_SHELL_CALL:
                str_call_id: str = str(item_field(item, "call_id") or "")
                if str_call_id in set_answered:
                    str_shell_container: str = str(
                        item_field(item_field(item, "environment"), "container_id")
                        or ""
                    )
                    call_shell: AIBuiltinToolCall = AIBuiltinToolCall(
                        id=str_call_id or str_id,
                        kind=KIND_SHELL,
                        ok=bool_done,
                        input={
                            **item_dict(item_field(item, "action")),
                            "container_id": str_shell_container or None,
                        },
                    )
                    report.add_call(call_shell)
                    dict_by_call_id[str_call_id] = call_shell
                    dict_by_container[str_shell_container] = call_shell
            elif str_type == "shell_call_output":
                call_ran: AIBuiltinToolCall | None = dict_by_call_id.get(
                    str(item_field(item, "call_id") or "")
                )
                if call_ran is not None:
                    call_ran.output = cls._shell_text(item_field(item, "output"))
            elif str_type == "message":
                # Loop over the message's parts, then each part's annotations.
                for content_part in item_field(item, "content") or []:
                    for annotation in item_field(content_part, "annotations") or []:
                        str_annotation: str = str(item_field(annotation, "type") or "")
                        if str_annotation == "url_citation":
                            report.add_source(
                                item_field(annotation, "url"),
                                item_field(annotation, "title"),
                            )
                        elif str_annotation == "container_file_citation":
                            _add_cited_file(
                                dict_by_container.get(
                                    str(item_field(annotation, "container_id") or "")
                                ),
                                annotation,
                            )
                        elif str_annotation == "file_citation":
                            _add_cited_file(call_files, annotation)
        # Normal return with the turn's report.
        return report

    @staticmethod
    def _code_logs(outputs: Any) -> str | None:
        """The text a code interpreter call printed."""
        # Normal return with the log outputs joined.
        return (
            "\n".join(
                str(item_field(output, "logs") or "")
                for output in outputs or []
                if str(item_field(output, "type") or "") == "logs"
            )
            or None
        )

    @staticmethod
    def _code_images(outputs: Any) -> list[AIBuiltinToolFile]:
        """The images a code interpreter call showed, such as a plot."""
        list_files: list[AIBuiltinToolFile] = []
        # Loop over the outputs; an image is a data URL.
        for output in outputs or []:
            match: re.Match[str] | None = REGEX_DATA_URL.match(
                str(item_field(output, "url") or "")
            )
            bytes_image: bytes | None = (
                _decoded_base64(match.group(2)) if match is not None else None
            )
            if match is not None and bytes_image is not None:
                list_files.append(
                    AIBuiltinToolFile(mime_type=match.group(1), data=bytes_image)
                )
        # Normal return with the images.
        return list_files

    @staticmethod
    def _shell_text(outputs: Any) -> str | None:
        """What a hosted shell call printed, and how a failed command ended."""
        list_parts: list[str] = []
        # Loop over the commands' results, keeping what each printed.
        for output in outputs or []:
            for str_stream in ("stdout", "stderr"):
                str_text: str = str(item_field(output, str_stream) or "")
                if str_text:
                    list_parts.append(str_text)
            outcome: Any = item_field(output, "outcome")
            exit_code: Any = item_field(outcome, "exit_code")
            if str(item_field(outcome, "type") or "") == "timeout":
                list_parts.append("[timed out]")
            elif exit_code:
                list_parts.append(f"[exit code {exit_code}]")
        # Normal return with the text, or None.
        return "\n".join(list_parts) or None

    @staticmethod
    def _image_call(item: Any, str_id: str | None) -> AIBuiltinToolCall:
        """One image generation call, with the image's bytes."""
        str_format: str = str(item_field(item, "output_format") or "png").lower()
        bytes_image: bytes | None = _decoded_base64(item_field(item, "result"))
        dict_input: dict[str, Any] = {
            str_name: item_field(item, str_name)
            for str_name in ("revised_prompt", "size", "quality", "background")
            if item_field(item, str_name) is not None
        }
        # Normal return with the call; it ran when an image came back.
        return AIBuiltinToolCall(
            id=str_id,
            kind=KIND_IMAGE_GENERATION,
            ok=bytes_image is not None,
            input=dict_input,
            files=(
                [AIBuiltinToolFile(mime_type=f"image/{str_format}", data=bytes_image)]
                if bytes_image is not None
                else []
            ),
        )


def _decoded_base64(value: Any) -> bytes | None:
    """Base64 text as bytes; None when it is empty or not base64."""
    if not isinstance(value, str) or not value:
        # Early return: nothing to decode.
        return None
    try:
        # Normal return with the bytes.
        return base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        # Normal return: not base64.
        return None


def _add_cited_file(call: AIBuiltinToolCall | None, annotation: Any) -> None:
    """Lists a file the answer cites on the call it belongs to, once."""
    str_file_id: str | None = _text_or_none(item_field(annotation, "file_id"))
    if call is None or str_file_id is None:
        # Early return: no call to list it on.
        return None
    str_name: str | None = _text_or_none(item_field(annotation, "filename"))
    bool_known: bool = any(file.file_id == str_file_id for file in call.files)
    # An image the code showed is also cited, under a name made from its id;
    # the call already has its bytes.
    bool_shown_image: bool = str(str_name or "").startswith(str_file_id) and any(
        file.data is not None for file in call.files
    )
    if not bool_known and not bool_shown_image:
        call.files.append(
            AIBuiltinToolFile(
                mime_type=mimetypes.guess_type(str_name or "")[0],
                file_id=str_file_id,
                container_id=_text_or_none(item_field(annotation, "container_id")),
                name=str_name,
            )
        )
    # Normal return after listing it.
    return None


def _parsed_object(value: Any) -> dict[str, Any]:
    """Call arguments as a dict; any other value goes under `arguments`."""
    parsed: Any = _parsed_json(value)
    if parsed is None or parsed == "":
        # Early return: no arguments.
        return {}
    # Normal return with the arguments.
    return dict(parsed) if isinstance(parsed, dict) else {"arguments": parsed}


def _parsed_json(value: Any) -> Any:
    """A JSON string parsed; any other value, or bad JSON, as given."""
    if isinstance(value, str) and value:
        try:
            # Early return with the parsed value.
            return json.loads(value)
        except json.JSONDecodeError:
            # Normal return: not JSON, keep the text.
            return value
    # Normal return with the value as given.
    return value


def _text_or_none(value: Any) -> str | None:
    """A value as text; None when it is empty."""
    if value is None or value == "":
        # Early return: nothing.
        return None
    # Normal return with the text.
    return value if isinstance(value, str) else json.dumps(value, default=str)


def _without_type(dict_value: dict[str, Any]) -> dict[str, Any]:
    """A dict without its `type` tag."""
    # Normal return with the other fields.
    return {
        str_key: value for str_key, value in dict_value.items() if str_key != "type"
    }
