# ai_google_gemini_tools.py
"""
Tool adapter for the Gemini API's generateContent (the `google-gemini`
engine).

Built-in tools Google runs: Google Search (web search), URL context (web
fetch), code execution, Google Maps, and file search. Each is a field of
`types.Tool`. The catalog is importable without the google-genai SDK; the
request builders import it when called.

Sources: aistudio.google.com/docs (one page per tool), the generateContent
API reference, and the pricing page, read 2026-12-13.
"""

from __future__ import annotations

from typing import Any, ClassVar

from ..ai_provider_exceptions import AiProviderCapabilityUnsupportedError
from ..builtin_tools import (
    TUPLE_GOOGLE_PER_PROMPT_MODEL_PREFIXES,
    AIBuiltinTool,
    AIBuiltinToolCall,
    AIBuiltinToolFile,
    AIBuiltinToolKind,
    AIBuiltinToolOptionSpec,
    AIBuiltinToolReport,
    AIBuiltinToolSpec,
)
from .ai_tool_adapter import (
    TYPE_BOOLEAN,
    TYPE_INTEGER,
    TYPE_NUMBER,
    TYPE_OBJECT,
    TYPE_STRING,
    TYPE_STRING_LIST,
    AIToolAdapter,
    AIToolRequest,
)

KIND_WEB_SEARCH: str = AIBuiltinToolKind.WEB_SEARCH.value
KIND_WEB_FETCH: str = AIBuiltinToolKind.WEB_FETCH.value
KIND_CODE_EXECUTION: str = AIBuiltinToolKind.CODE_EXECUTION.value
KIND_MAPS: str = AIBuiltinToolKind.MAPS.value
KIND_FILE_SEARCH: str = AIBuiltinToolKind.FILE_SEARCH.value

OPTION_LATITUDE: str = "latitude"
OPTION_LONGITUDE: str = "longitude"
OPTION_LANGUAGE_CODE: str = "language_code"

# The tools that run together on one call. Maps and file search each need a
# call of their own: the API answers 400 to the other pairs on most models
# (checked live on 2026-12-13, Gemini 2.5 Flash-Lite to 4 Carbon).
FROZENSET_COMBINABLE_KINDS: frozenset[str] = frozenset(
    {KIND_WEB_SEARCH, KIND_WEB_FETCH, KIND_CODE_EXECUTION}
)

# url_retrieval_status of a page the URL context tool read.
URL_RETRIEVAL_STATUS_SUCCESS: str = "URL_RETRIEVAL_STATUS_SUCCESS"
# outcome of a code execution that ran.
CODE_OUTCOME_OK: str = "OUTCOME_OK"


def _items(value: Any, str_name: str) -> list[Any]:
    """The named list field, or nothing when it is absent or not a list."""
    field: Any = getattr(value, str_name, None)
    # Normal return with the list, or an empty one.
    return list(field) if isinstance(field, (list, tuple)) else []


def _text(value: Any) -> str | None:
    """A field's text; None when it is absent or not a string."""
    # Normal return with the string, or None.
    return value if isinstance(value, str) and value else None


class AIToolAdapterGoogleGemini(AIToolAdapter):
    """generateContent's tool shapes."""

    STR_ENGINE: ClassVar[str] = "google-gemini"
    BOOL_NATIVE_TOOLS: ClassVar[bool] = True

    # Each kind's field on `types.Tool`.
    DICT_TOOL_FIELDS: ClassVar[dict[str, str]] = {
        KIND_WEB_SEARCH: "google_search",
        KIND_WEB_FETCH: "url_context",
        KIND_CODE_EXECUTION: "code_execution",
        KIND_MAPS: "google_maps",
        KIND_FILE_SEARCH: "file_search",
    }

    DICT_TYPE_KINDS: ClassVar[dict[str, str]] = {
        "google_search": KIND_WEB_SEARCH,
        "google_search_retrieval": KIND_WEB_SEARCH,
        "enterprise_web_search": KIND_WEB_SEARCH,
        "url_context": KIND_WEB_FETCH,
        "code_execution": KIND_CODE_EXECUTION,
        "google_maps": KIND_MAPS,
        "file_search": KIND_FILE_SEARCH,
        "parallel_ai_search": KIND_WEB_SEARCH,
        "exa_ai_search": KIND_WEB_SEARCH,
        "retrieval": KIND_FILE_SEARCH,
        "mcp_servers": AIBuiltinToolKind.MCP.value,
    }
    # The fields above that are a kind for the models.json lists alone.
    # Another service runs them, at its own price, so a use is never
    # reported under the kind, whose fee is Google's.
    FROZENSET_OTHER_SERVICE_FIELDS: ClassVar[frozenset[str]] = frozenset(
        {"parallel_ai_search", "exa_ai_search", "retrieval", "mcp_servers"}
    )

    # Built-in tools beside the caller's own tools are a preview on
    # Gemini 3 and later that needs every response part echoed back with
    # its thought signature; the library does not offer the combination.
    SPEC_WEB_SEARCH: ClassVar[AIBuiltinToolSpec] = AIBuiltinToolSpec(
        kind=KIND_WEB_SEARCH,
        provider_type="google_search",
        description="Grounds the answer in Google Search results.",
        options=(
            AIBuiltinToolOptionSpec(
                name="time_range_filter",
                type=TYPE_OBJECT,
                description="Only results between start_time and end_time.",
            ),
        ),
        with_own_tools=False,
    )
    SPEC_WEB_FETCH: ClassVar[AIBuiltinToolSpec] = AIBuiltinToolSpec(
        kind=KIND_WEB_FETCH,
        provider_type="url_context",
        description="Reads the pages at up to 20 URLs the prompt names.",
        with_own_tools=False,
    )
    SPEC_CODE_EXECUTION: ClassVar[AIBuiltinToolSpec] = AIBuiltinToolSpec(
        kind=KIND_CODE_EXECUTION,
        provider_type="code_execution",
        description="Runs Python on Google's servers, for up to 30 seconds.",
        with_own_tools=False,
    )
    SPEC_MAPS: ClassVar[AIBuiltinToolSpec] = AIBuiltinToolSpec(
        kind=KIND_MAPS,
        provider_type="google_maps",
        description="Grounds the answer in Google Maps places.",
        options=(
            AIBuiltinToolOptionSpec(
                name=OPTION_LATITUDE,
                type=TYPE_NUMBER,
                description="Latitude to search near; set with longitude.",
            ),
            AIBuiltinToolOptionSpec(
                name=OPTION_LONGITUDE,
                type=TYPE_NUMBER,
                description="Longitude to search near; set with latitude.",
            ),
            AIBuiltinToolOptionSpec(
                name=OPTION_LANGUAGE_CODE,
                type=TYPE_STRING,
                description="Language of the place details, such as en.",
            ),
            AIBuiltinToolOptionSpec(
                name="enable_widget",
                type=TYPE_BOOLEAN,
                description="Returns a token for Google's map widget.",
            ),
        ),
        with_own_tools=False,
    )
    SPEC_FILE_SEARCH: ClassVar[AIBuiltinToolSpec] = AIBuiltinToolSpec(
        kind=KIND_FILE_SEARCH,
        provider_type="file_search",
        description=(
            "Searches the caller's Gemini file search stores. It cannot "
            "share a call with another built-in tool."
        ),
        options=(
            AIBuiltinToolOptionSpec(
                name="file_search_store_names",
                type=TYPE_STRING_LIST,
                required=True,
                description="The stores to search, as fileSearchStores/<id>.",
            ),
            AIBuiltinToolOptionSpec(
                name="top_k",
                type=TYPE_INTEGER,
                description="Most passages one search returns.",
            ),
            AIBuiltinToolOptionSpec(
                name="metadata_filter",
                type=TYPE_STRING,
                description="A filter on the documents' metadata.",
            ),
        ),
        with_own_tools=False,
    )

    # ── Catalog ──────────────────────────────────────────────────────────

    @classmethod
    def specs(cls, str_model: str, **context: Any) -> dict[str, AIBuiltinToolSpec]:
        """
        The built-in tools a Gemini model offers on the Gemini API.

        Gemini 2.5 and later have all five. Gemini 2.0 had Google Search
        only, as the Gemini 3 image models do. Speech models and the 2.5
        image model have none.
        """
        str_name: str = str_model.strip().lower()
        list_specs: list[AIBuiltinToolSpec] = []
        if "-tts" in str_name or ("2.5" in str_name and "-image" in str_name):
            # Early return: the model takes no tools.
            return {}
        if "-image" in str_name:
            list_specs = [cls.SPEC_WEB_SEARCH]
        elif str_name.startswith(("gemini-3", "gemini-4")) or "2.5" in str_name:
            list_specs = [
                cls.SPEC_WEB_SEARCH,
                cls.SPEC_WEB_FETCH,
                cls.SPEC_CODE_EXECUTION,
                cls.SPEC_MAPS,
                cls.SPEC_FILE_SEARCH,
            ]
        elif "2.0" in str_name:
            list_specs = [cls.SPEC_WEB_SEARCH]
        # Normal return with the catalog.
        return {spec.kind: spec for spec in list_specs}

    # ── Request ──────────────────────────────────────────────────────────

    @classmethod
    def check_tools(
        cls, tuple_tools: tuple[AIBuiltinTool, ...], str_client: str
    ) -> None:
        """
        Refuses a tool list Gemini cannot serve as a whole: Maps or file
        search beside another built-in tool, or a Maps location missing its
        latitude or longitude. Native tools are left to the API.

        Args:
            tuple_tools: The call's built-in tools.
            str_client: The client and model, for the message.

        Raises:
            AiProviderCapabilityUnsupportedError: The list cannot be served.
        """
        list_named: list[AIBuiltinTool] = [
            tool for tool in tuple_tools if not tool.native
        ]
        # Loop over the named tools for one that needs a call of its own.
        for tool in list_named:
            if len(list_named) > 1 and tool.kind not in FROZENSET_COMBINABLE_KINDS:
                raise AiProviderCapabilityUnsupportedError(
                    f"{str_client} cannot run the built-in tool {tool.kind} "
                    "with another built-in tool on one call. Web search, web "
                    "fetch, and code execution can share a call."
                )
            if tool.kind == KIND_MAPS and (
                (OPTION_LATITUDE in tool.options) != (OPTION_LONGITUDE in tool.options)
            ):
                raise AiProviderCapabilityUnsupportedError(
                    f"The built-in tool maps on {str_client} needs latitude "
                    "and longitude together."
                )
        # Normal return: the list can be served.
        return None

    @classmethod
    def offered_kinds(cls, tuple_tools: tuple[AIBuiltinTool, ...]) -> frozenset[str]:
        """
        As the base class says, without the native tools another service
        runs: the report prices a kind at Google's fee.
        """
        # Normal return with the kinds Google runs.
        return super().offered_kinds(
            tuple(
                tool
                for tool in tuple_tools
                if not tool.native
                or tool.kind not in cls.FROZENSET_OTHER_SERVICE_FIELDS
            )
        )

    @classmethod
    def provider_type(cls, tool: AIBuiltinTool, str_model: str) -> str:
        """As the base class says: the Tool field."""
        # Normal return with the field, or a native tool's own name.
        return (
            tool.kind if tool.native else cls.DICT_TOOL_FIELDS.get(tool.kind, tool.kind)
        )

    @classmethod
    def caller_tools(cls, list_tools: list[Any]) -> list[Any]:
        """Maps AITool definitions onto one Tool of function declarations."""
        if not list_tools:
            # Early return: no tools, no Tool.
            return []
        from google import genai

        # Normal return with the declarations in one Tool.
        return [
            genai.types.Tool(
                function_declarations=[
                    genai.types.FunctionDeclaration(
                        name=ai_tool.name,
                        description=ai_tool.description,
                        parameters_json_schema=ai_tool.input_schema,
                    )
                    for ai_tool in list_tools
                ]
            )
        ]

    @classmethod
    def builtin_request(
        cls, tuple_tools: tuple[AIBuiltinTool, ...], str_model: str, **context: Any
    ) -> AIToolRequest:
        """Maps built-in tools onto `types.Tool` entries, one per tool."""
        request: AIToolRequest = AIToolRequest()
        if not tuple_tools:
            # Early return: nothing to add, and no SDK import.
            return request
        from google import genai

        # Loop over the call's built-in tools so each maps to its Tool field.
        for tool in tuple_tools:
            dict_options: dict[str, Any] = dict(tool.options)
            if tool.native:
                if tool.kind not in genai.types.Tool.model_fields:
                    # The SDK also takes googleSearch for google_search. One
                    # spelling, so the models.json lists cannot miss it.
                    raise ValueError(
                        f"{tool.kind!r} is not a Gemini tool. Use the SDK's "
                        "field name, such as 'computer_use'."
                    )
                request.tools.append(genai.types.Tool(**{tool.kind: dict_options}))
                continue
            if tool.kind == KIND_MAPS:
                dict_location: dict[str, Any] = {
                    str_name: dict_options.pop(str_name)
                    for str_name in (OPTION_LATITUDE, OPTION_LONGITUDE)
                    if str_name in dict_options
                }
                str_language: Any = dict_options.pop(OPTION_LANGUAGE_CODE, None)
                if dict_location or str_language:
                    request.request_fields["tool_config"] = genai.types.ToolConfig(
                        retrieval_config=genai.types.RetrievalConfig(
                            lat_lng=(
                                genai.types.LatLng(**dict_location)
                                if dict_location
                                else None
                            ),
                            language_code=str_language,
                        )
                    )
            # The other options are the tool's own fields, sent as given.
            request.tools.append(
                genai.types.Tool(**{cls.DICT_TOOL_FIELDS[tool.kind]: dict_options})
            )
        # Normal return with the Tool entries.
        return request

    # ── Reading ──────────────────────────────────────────────────────────

    @classmethod
    def report(cls, payload: Any, **context: Any) -> AIBuiltinToolReport:
        """
        What a turn's built-in tools did, read from the candidate's
        grounding metadata, URL context metadata, and content parts.

        The response carries no billed count. Gemini 3 and later bill each
        query web search or Maps ran, so each query is a use; the older
        models bill each grounded answer, so a grounded answer is one use.
        A use of web fetch is each page the URL context tool read, a use of
        code execution is each program that ran, and file search counts one
        use for an answer it grounded.

        Maps lists its queries in `web_search_queries` too, so the queries
        belong to whichever of the two the call offered. Search sources are
        the grounding chunks, whose URIs can be Google redirect links.

        Args:
            payload: The response's first candidate.
            **context: `str_model`, the model id; `offered_kinds`, the kinds
                the call offered (every kind when absent).
        """
        str_model: str = str(context.get("str_model") or "").strip().lower()
        offered: Any = context.get("offered_kinds")
        set_offered: frozenset[str] = frozenset(
            cls.DICT_TOOL_FIELDS if offered is None else offered
        )
        report: AIBuiltinToolReport = AIBuiltinToolReport()
        grounding: Any = getattr(payload, "grounding_metadata", None)
        bool_web: bool = False
        bool_maps: bool = False
        list_passages: list[str] = []
        # Loop over the grounding chunks; each names what grounded the answer.
        for chunk in _items(grounding, "grounding_chunks"):
            web: Any = getattr(chunk, "web", None)
            if _text(getattr(web, "uri", None)):
                bool_web = True
                report.add_source(web.uri, getattr(web, "title", None))
            maps: Any = getattr(chunk, "maps", None)
            if _text(getattr(maps, "uri", None)):
                bool_maps = True
                report.add_source(maps.uri, getattr(maps, "title", None))
            passage: Any = getattr(chunk, "retrieved_context", None)
            str_document: str | None = _text(getattr(passage, "title", None)) or _text(
                getattr(passage, "uri", None)
            )
            if str_document is not None:
                str_passage: str = _text(getattr(passage, "text", None)) or ""
                list_passages.append(f"{str_document}: {str_passage}".rstrip(": "))
        # Google bills each unique query and ignores an empty one.
        list_queries: list[str] = list(
            dict.fromkeys(
                str(query)
                for query in _items(grounding, "web_search_queries")
                if str(query or "").strip()
            )
        )
        cls._read_queries(
            report,
            list_queries,
            bool_search=KIND_WEB_SEARCH in set_offered,
            bool_maps=KIND_MAPS in set_offered,
            bool_web_chunks=bool_web,
            bool_maps_chunks=bool_maps,
            bool_per_prompt=str_model.startswith(
                TUPLE_GOOGLE_PER_PROMPT_MODEL_PREFIXES
            ),
        )
        if list_passages and KIND_FILE_SEARCH in set_offered:
            report.add_call(
                AIBuiltinToolCall(
                    kind=KIND_FILE_SEARCH, output="\n\n".join(list_passages)
                )
            )
        url_context: Any = getattr(payload, "url_context_metadata", None)
        # Loop over the pages the URL context tool tried to read.
        for url_metadata in _items(url_context, "url_metadata"):
            status: Any = getattr(url_metadata, "url_retrieval_status", None)
            str_status: str = str(getattr(status, "name", None) or status or "")
            str_url: str | None = _text(getattr(url_metadata, "retrieved_url", None))
            bool_read: bool = str_status.endswith(URL_RETRIEVAL_STATUS_SUCCESS)
            report.add_call(
                AIBuiltinToolCall(
                    kind=KIND_WEB_FETCH,
                    ok=bool_read,
                    input={"url": str_url} if str_url else {},
                    output=None if bool_read else str_status or None,
                )
            )
            if bool_read:
                report.add_source(str_url)
        cls._read_code_execution(payload, report)
        # Normal return with the turn's report.
        return report

    @staticmethod
    def _read_queries(
        report: AIBuiltinToolReport,
        list_queries: list[str],
        *,
        bool_search: bool,
        bool_maps: bool,
        bool_web_chunks: bool,
        bool_maps_chunks: bool,
        bool_per_prompt: bool,
    ) -> None:
        """
        Counts the turn's queries as web search or Maps uses.

        Args:
            report: The report to add to.
            list_queries: The queries the response lists.
            bool_search: True when the call offered web search.
            bool_maps: True when the call offered Maps.
            bool_web_chunks: True when a web page grounded the answer.
            bool_maps_chunks: True when a place grounded the answer.
            bool_per_prompt: True on a model that bills the grounded answer.
        """
        # When both were offered, a place with no web page means Maps ran
        # the queries; a page means web search did.
        bool_queries_are_maps: bool = bool_maps and (
            not bool_search or (bool_maps_chunks and not bool_web_chunks)
        )
        if bool_search and list_queries and not bool_queries_are_maps:
            # Queries mark a search: the URL context tool also returns
            # grounding chunks, with no query.
            report.calls.append(
                AIBuiltinToolCall(kind=KIND_WEB_SEARCH, input={"queries": list_queries})
            )
            if not bool_per_prompt:
                report.add_use(KIND_WEB_SEARCH, len(list_queries))
            elif bool_web_chunks:
                # An older model bills the answer, and only when a page
                # grounded it.
                report.add_use(KIND_WEB_SEARCH, 1)
        list_maps_queries: list[str] = list_queries if bool_queries_are_maps else []
        # An older model bills Maps only when a place grounded the answer.
        if bool_maps and (
            bool_maps_chunks or (list_maps_queries and not bool_per_prompt)
        ):
            report.calls.append(
                AIBuiltinToolCall(
                    kind=KIND_MAPS,
                    input={"queries": list_maps_queries} if list_maps_queries else {},
                )
            )
            report.add_use(
                KIND_MAPS,
                1 if bool_per_prompt else max(1, len(list_maps_queries)),
            )
        # Normal return after counting.
        return None

    @staticmethod
    def _read_code_execution(payload: Any, report: AIBuiltinToolReport) -> None:
        """Adds the programs the turn ran, with their output and files."""
        call: AIBuiltinToolCall | None = None
        # Loop over the content parts: code, then its result, then its files.
        for part in _items(getattr(payload, "content", None), "parts"):
            code: Any = getattr(part, "executable_code", None)
            str_code: str | None = _text(getattr(code, "code", None))
            if str_code is not None:
                language: Any = getattr(code, "language", None)
                call = AIBuiltinToolCall(
                    kind=KIND_CODE_EXECUTION,
                    input={
                        "code": str_code,
                        "language": str(
                            getattr(language, "name", None) or language or ""
                        ),
                    },
                )
                report.calls.append(call)
                continue
            result: Any = getattr(part, "code_execution_result", None)
            outcome: Any = getattr(result, "outcome", None)
            str_outcome: str = str(getattr(outcome, "name", None) or outcome or "")
            if call is not None and str_outcome and result is not None:
                call.ok = str_outcome.endswith(CODE_OUTCOME_OK)
                call.output = _text(getattr(result, "output", None))
                if call.ok:
                    report.add_use(KIND_CODE_EXECUTION)
                continue
            inline: Any = getattr(part, "inline_data", None)
            bytes_data: Any = getattr(inline, "data", None)
            if call is not None and isinstance(bytes_data, bytes) and bytes_data:
                call.files.append(
                    AIBuiltinToolFile(
                        mime_type=_text(getattr(inline, "mime_type", None)),
                        data=bytes_data,
                    )
                )
        # Normal return after reading the parts.
        return None
