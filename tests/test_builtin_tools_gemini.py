# test_builtin_tools_gemini.py
"""
Mocked tests for Gemini's built-in tools: the request each kind builds, the
report read from a response, the pairs the API refuses, and the models.json
policy. Responses are google-genai types, with the field layout seen live on
2026-12-13.
"""

import json
import os
from typing import Any
from unittest.mock import Mock, patch

import pytest

from ai_api_unified import (
    AIBuiltinTool,
    AIBuiltinToolKind,
    AIBuiltinToolPolicy,
    AITool,
)
from ai_api_unified.ai_provider_exceptions import (
    AiBuiltinToolDeniedError,
    AiProviderCapabilityUnsupportedError,
)

pytest.importorskip("google.genai")

from google.genai import types  # noqa: E402

from ai_api_unified.completions.ai_fallback_completions import (  # noqa: E402
    _builtin_tool_capabilities,
    _has_capability,
)
from ai_api_unified.completions.ai_google_gemini_completions import (  # noqa: E402
    GoogleGeminiCompletions,
)
from ai_api_unified.completions.ai_google_gemini_tools import (  # noqa: E402
    AIToolAdapterGoogleGemini,
)

MODEL: str = "gemini-3.8-flash"
MODEL_PER_PROMPT: str = "gemini-2.5-flash-lite"
MESSAGES: list[dict[str, Any]] = [{"role": "user", "content": "Hello."}]
STORE: str = "fileSearchStores/probe"
FILE_SEARCH: dict[str, Any] = {
    "kind": "file_search",
    "options": {"file_search_store_names": [STORE], "top_k": 3},
}
MAPS: dict[str, Any] = {
    "kind": "maps",
    "options": {"latitude": 37.77, "longitude": -122.41, "language_code": "en"},
}
WEB_CHUNK: dict[str, Any] = {
    "web": {"uri": "https://www.python.org/", "title": "python.org"}
}
MAPS_CHUNK: dict[str, Any] = {
    "maps": {"uri": "https://maps.google.com/?cid=1", "title": "Doppio Coffee"}
}


def _client(model: str = MODEL) -> GoogleGeminiCompletions:
    mock_client = Mock()
    with patch.object(
        GoogleGeminiCompletions,
        "_initialize_client",
        lambda self: setattr(self, "client", mock_client),
    ):
        return GoogleGeminiCompletions(model=model)


def _response(
    *,
    parts: list[dict[str, Any]] | None = None,
    grounding: dict[str, Any] | None = None,
    url_metadata: list[dict[str, Any]] | None = None,
) -> types.GenerateContentResponse:
    dict_candidate: dict[str, Any] = {
        "content": {"role": "model", "parts": parts or [{"text": "Answer."}]},
        "finish_reason": "STOP",
    }
    if grounding is not None:
        dict_candidate["grounding_metadata"] = grounding
    if url_metadata is not None:
        dict_candidate["url_context_metadata"] = {"url_metadata": url_metadata}
    return types.GenerateContentResponse(
        candidates=[types.Candidate(**dict_candidate)],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=30, candidates_token_count=12, total_token_count=42
        ),
    )


def _turn(
    response: types.GenerateContentResponse,
    builtin_tools: list[Any],
    model: str = MODEL,
) -> Any:
    client = _client(model)
    client.client.models.generate_content.return_value = response
    return client.send_conversation("s", MESSAGES, builtin_tools=builtin_tools)


def _config(builtin_tools: list[Any]) -> Any:
    client = _client()
    client.client.models.generate_content.return_value = _response()
    client.send_conversation("s", MESSAGES, builtin_tools=builtin_tools)
    return client.client.models.generate_content.call_args.kwargs["config"]


class TestRequest:
    @pytest.mark.parametrize(
        ("builtin_tool", "str_field"),
        [
            ("web_search", "google_search"),
            ("web_fetch", "url_context"),
            ("code_execution", "code_execution"),
            (MAPS, "google_maps"),
            (FILE_SEARCH, "file_search"),
        ],
    )
    def test_each_kind_is_its_own_tool_field(
        self, builtin_tool: Any, str_field: str
    ) -> None:
        list_tools = _config([builtin_tool]).tools
        assert len(list_tools) == 1
        assert set(list_tools[0].model_dump(exclude_none=True)) == {str_field}

    def test_a_maps_location_goes_in_the_tool_config(self) -> None:
        config = _config([MAPS])
        retrieval = config.tool_config.retrieval_config
        assert (retrieval.lat_lng.latitude, retrieval.lat_lng.longitude) == (
            37.77,
            -122.41,
        )
        assert retrieval.language_code == "en"
        assert config.tools[0].google_maps.model_dump(exclude_none=True) == {}

    def test_maps_needs_no_location(self) -> None:
        assert _config(["maps"]).tool_config is None

    def test_half_a_maps_location_is_refused(self) -> None:
        client = _client()
        with pytest.raises(AiProviderCapabilityUnsupportedError, match="together"):
            client.send_conversation(
                "s",
                MESSAGES,
                builtin_tools=[{"kind": "maps", "options": {"latitude": 1.0}}],
            )
        client.client.models.generate_content.assert_not_called()

    def test_file_search_carries_its_stores_and_options(self) -> None:
        file_search = _config([FILE_SEARCH]).tools[0].file_search
        assert file_search.file_search_store_names == [STORE]
        assert file_search.top_k == 3

    def test_file_search_without_a_store_is_refused(self) -> None:
        with pytest.raises(
            AiProviderCapabilityUnsupportedError, match="file_search_store_names"
        ):
            _client().send_conversation("s", MESSAGES, builtin_tools=["file_search"])

    def test_a_native_tool_goes_by_its_field_name(self) -> None:
        list_tools = _config([AIBuiltinTool.native_tool("google_search")]).tools
        assert list_tools[0].google_search is not None


class TestToolsTogether:
    def test_search_fetch_and_code_share_a_call(self) -> None:
        config = _config(["web_search", "web_fetch", "code_execution"])
        assert len(config.tools) == 3

    @pytest.mark.parametrize("alone", [MAPS, FILE_SEARCH])
    def test_maps_and_file_search_need_a_call_of_their_own(
        self, alone: dict[str, Any]
    ) -> None:
        client = _client()
        with pytest.raises(AiProviderCapabilityUnsupportedError, match=alone["kind"]):
            client.send_conversation("s", MESSAGES, builtin_tools=["web_search", alone])
        client.client.models.generate_content.assert_not_called()

    def test_a_fallback_skips_gemini_for_a_pair_it_refuses(self) -> None:
        client = _client()
        assert _has_capability(client, _builtin_tool_capabilities([MAPS])[0])
        assert not _has_capability(
            client, _builtin_tool_capabilities(["web_search", MAPS])[0]
        )

    def test_native_tools_are_left_to_the_api(self) -> None:
        config = _config([MAPS, AIBuiltinTool.native_tool("google_search")])
        assert len(config.tools) == 2

    @pytest.mark.parametrize("builtin_tool", ["code_execution", MAPS, FILE_SEARCH])
    def test_own_tools_beside_a_builtin_tool_are_refused(
        self, builtin_tool: Any
    ) -> None:
        own = AITool(name="get_weather", description="d", input_schema={})
        with pytest.raises(AiProviderCapabilityUnsupportedError, match="own tools"):
            _client().send_conversation(
                "s", MESSAGES, tools=[own], builtin_tools=[builtin_tool]
            )


class TestReport:
    def test_a_maps_answer_is_not_a_web_search(self) -> None:
        # Maps lists its queries under web_search_queries, as search does.
        turn = _turn(
            _response(
                grounding={
                    "web_search_queries": ["coffee shop near me"],
                    "grounding_chunks": [MAPS_CHUNK],
                }
            ),
            [MAPS],
        )
        assert turn.builtin_tool_uses == {"maps": 1}
        assert turn.builtin_tool_calls[0].input == {"queries": ["coffee shop near me"]}
        assert [source.title for source in turn.sources] == ["Doppio Coffee"]
        assert str(turn.cost.builtin_tool_usd) == "0.014"

    def test_maps_bills_each_query_or_each_grounded_answer(self) -> None:
        dict_grounding = {
            "web_search_queries": ["coffee", "cafe"],
            "grounding_chunks": [MAPS_CHUNK],
        }
        per_query = _turn(_response(grounding=dict_grounding), [MAPS])
        per_prompt = _turn(
            _response(grounding=dict_grounding), [MAPS], MODEL_PER_PROMPT
        )
        assert per_query.builtin_tool_uses == {"maps": 2}
        assert per_prompt.builtin_tool_uses == {"maps": 1}
        assert str(per_prompt.cost.builtin_tool_usd) == "0.025"

    def test_an_older_model_bills_maps_only_for_a_grounded_answer(self) -> None:
        dict_grounding = {"web_search_queries": ["coffee"]}
        turn = _turn(_response(grounding=dict_grounding), [MAPS], MODEL_PER_PROMPT)
        assert turn.builtin_tool_uses == {}

    def test_search_bills_each_query_or_each_grounded_answer(self) -> None:
        dict_grounding = {
            "web_search_queries": ["a", "b"],
            "grounding_chunks": [WEB_CHUNK],
        }
        assert _turn(
            _response(grounding=dict_grounding), ["web_search"]
        ).builtin_tool_uses == {"web_search": 2}
        assert _turn(
            _response(grounding=dict_grounding), ["web_search"], MODEL_PER_PROMPT
        ).builtin_tool_uses == {"web_search": 1}

    def test_a_native_search_counts_as_web_search(self) -> None:
        turn = _turn(
            _response(
                grounding={
                    "web_search_queries": ["a"],
                    "grounding_chunks": [WEB_CHUNK],
                }
            ),
            [AIBuiltinTool.native_tool("google_search")],
        )
        assert turn.builtin_tool_uses == {"web_search": 1}

    @pytest.mark.parametrize(
        ("chunks", "dict_uses"),
        [
            ([WEB_CHUNK], {"web_search": 2}),
            ([MAPS_CHUNK], {"maps": 2}),
            ([WEB_CHUNK, MAPS_CHUNK], {"web_search": 2, "maps": 1}),
        ],
    )
    def test_when_both_were_offered_the_chunks_say_which_ran(
        self, chunks: list[dict[str, Any]], dict_uses: dict[str, int]
    ) -> None:
        candidate = _response(
            grounding={"web_search_queries": ["a", "b"], "grounding_chunks": chunks}
        ).candidates[0]
        report = AIToolAdapterGoogleGemini.report(
            candidate, str_model=MODEL, offered_kinds={"web_search", "maps"}
        )
        assert report.uses == dict_uses

    def test_file_search_returns_the_passages(self) -> None:
        turn = _turn(
            _response(
                grounding={
                    "grounding_chunks": [
                        {
                            "retrieved_context": {
                                "title": "probe.txt",
                                "text": "The phrase is heliotrope-42.",
                            }
                        }
                    ]
                }
            ),
            [FILE_SEARCH],
        )
        assert turn.builtin_tool_uses == {"file_search": 1}
        assert (
            turn.builtin_tool_calls[0].output
            == "probe.txt: The phrase is heliotrope-42."
        )

    def test_a_page_that_did_not_load_is_a_failed_call_and_not_a_use(self) -> None:
        turn = _turn(
            _response(
                url_metadata=[
                    {
                        "retrieved_url": "https://a.example/",
                        "url_retrieval_status": "URL_RETRIEVAL_STATUS_SUCCESS",
                    },
                    {
                        "retrieved_url": "https://b.example/",
                        "url_retrieval_status": "URL_RETRIEVAL_STATUS_ERROR",
                    },
                ]
            ),
            ["web_fetch"],
        )
        assert turn.builtin_tool_uses == {"web_fetch": 1}
        assert [call.ok for call in turn.builtin_tool_calls] == [True, False]
        assert [source.url for source in turn.sources] == ["https://a.example/"]

    def test_code_returns_its_output_and_its_files_as_bytes(self) -> None:
        turn = _turn(
            _response(
                parts=[
                    {"executable_code": {"code": "plot()", "language": "PYTHON"}},
                    {"code_execution_result": {"outcome": "OUTCOME_OK", "output": "5"}},
                    {"inline_data": {"mime_type": "image/png", "data": b"\x89PNG"}},
                    {"text": "Done."},
                ]
            ),
            ["code_execution"],
        )
        call = turn.builtin_tool_calls[0]
        assert turn.builtin_tool_uses == {"code_execution": 1}
        assert (call.ok, call.output, call.input["code"]) == (True, "5", "plot()")
        assert (call.files[0].mime_type, call.files[0].data) == (
            "image/png",
            b"\x89PNG",
        )
        assert turn.text == "Done."

    def test_code_that_failed_is_not_a_use(self) -> None:
        turn = _turn(
            _response(
                parts=[
                    {"executable_code": {"code": "1/0", "language": "PYTHON"}},
                    {
                        "code_execution_result": {
                            "outcome": "OUTCOME_FAILED",
                            "output": "ZeroDivisionError",
                        }
                    },
                ]
            ),
            ["code_execution"],
        )
        assert turn.builtin_tool_uses == {}
        assert not turn.builtin_tool_calls[0].ok


class TestCatalog:
    @pytest.mark.parametrize(
        ("model", "int_count"),
        [
            ("gemini-4-hydrogen", 5),
            ("gemini-3.5-flash", 5),
            ("gemini-2.5-flash-lite", 5),
            ("gemini-3.1-flash-image", 1),
            ("gemini-2.5-flash-image", 0),
            ("gemini-3.8-flash-tts", 0),
        ],
    )
    def test_kinds_by_model(self, model: str, int_count: int) -> None:
        assert len(AIToolAdapterGoogleGemini.specs(model)) == int_count


class TestPolicy:
    def _client_with(self, dict_policy: dict[str, Any]) -> GoogleGeminiCompletions:
        str_config = json.dumps({"completions": {"builtin_tools": dict_policy}})
        with patch.dict(os.environ, {"AI_MODELS_CONFIG": str_config}):
            client = _client()
            # Read while the config is in place; the client keeps the policy.
            client._builtin_tool_policy()
        return client

    def test_a_denied_kind_is_not_listed_and_is_refused(self) -> None:
        client = self._client_with({"deny": ["google-gemini:maps"]})
        assert AIBuiltinToolKind.MAPS not in client.capabilities.builtin_tools
        assert AIBuiltinToolKind.WEB_SEARCH in client.capabilities.builtin_tools
        with pytest.raises(AiBuiltinToolDeniedError) as info:
            client.send_conversation("s", MESSAGES, builtin_tools=[MAPS])
        assert (info.value.engine, info.value.kind) == ("google-gemini", "maps")
        client.client.models.generate_content.assert_not_called()

    def test_an_allow_list_leaves_only_its_kinds(self) -> None:
        client = self._client_with({"allow": ["web_search"]})
        assert client.capabilities.builtin_tools == (AIBuiltinToolKind.WEB_SEARCH,)

    def test_a_denied_kind_is_refused_by_its_gemini_name(self) -> None:
        client = self._client_with({"deny": ["web_search", "web_fetch"]})
        for str_type in ("google_search", "google_search_retrieval", "url_context"):
            with pytest.raises(AiBuiltinToolDeniedError):
                client.send_conversation(
                    "s",
                    MESSAGES,
                    builtin_tools=[AIBuiltinTool.native_tool(str_type)],
                )
        client.client.models.generate_content.assert_not_called()


class TestSearchBilling:
    def test_an_older_model_bills_only_a_grounded_answer(self) -> None:
        turn = _turn(
            _response(grounding={"web_search_queries": ["python"]}),
            ["web_search"],
            MODEL_PER_PROMPT,
        )
        # The search is listed, and Google charges nothing for it.
        assert [call.kind for call in turn.builtin_tool_calls] == ["web_search"]
        assert turn.builtin_tool_uses == {}
        assert turn.cost.builtin_tool_usd is None
        grounded = _turn(
            _response(
                grounding={
                    "web_search_queries": ["python", "python 3"],
                    "grounding_chunks": [{"web": {"uri": "https://python.org"}}],
                }
            ),
            ["web_search"],
            MODEL_PER_PROMPT,
        )
        assert grounded.builtin_tool_uses == {"web_search": 1}
        assert str(grounded.cost.builtin_tool_usd) == "0.035"

    def test_a_newer_model_bills_each_unique_query(self) -> None:
        turn = _turn(
            _response(
                grounding={"web_search_queries": ["python", "", "python", "pip"]}
            ),
            ["web_search"],
        )
        assert turn.builtin_tool_uses == {"web_search": 2}
        assert turn.builtin_tool_calls[0].input == {"queries": ["python", "pip"]}

    def test_another_companys_search_has_no_google_fee(self) -> None:
        turn = _turn(
            _response(
                grounding={
                    "web_search_queries": ["python"],
                    "grounding_chunks": [{"web": {"uri": "https://python.org"}}],
                }
            ),
            [AIBuiltinTool.native_tool("exa_ai_search", api_key="test-key")],
        )
        # The caller's own key pays for it. The pages are still reported.
        assert turn.builtin_tool_uses == {}
        assert turn.cost.builtin_tool_usd is None
        assert [source.url for source in turn.sources] == ["https://python.org"]


@pytest.mark.parametrize(
    "str_field", ["parallel_ai_search", "exa_ai_search", "retrieval", "mcp_servers"]
)
def test_a_denied_kind_cannot_be_offered_by_another_field(str_field: str) -> None:
    client = _client()
    client.set_builtin_tool_policy(
        AIBuiltinToolPolicy(deny=["web_search", "file_search", "mcp"])
    )
    with pytest.raises(AiBuiltinToolDeniedError):
        client.send_conversation(
            "s", MESSAGES, builtin_tools=[AIBuiltinTool.native_tool(str_field)]
        )
    client.client.models.generate_content.assert_not_called()
