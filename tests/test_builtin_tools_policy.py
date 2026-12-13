# tests/test_builtin_tools_policy.py
"""
The built-in tool allow and deny lists (`completions.builtin_tools` in
models.json): how entries are read, what a denied tool does to a client's
capabilities and calls, which document a client follows, fallback
eligibility, and `builtin_tool:<kind>` as a startup requirement.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import re
import typing
from pathlib import Path
from typing import Any, Iterator
from unittest.mock import Mock, patch

import pytest
from pydantic import ValidationError

from ai_api_unified import (
    AIBuiltinTool,
    AiBuiltinToolDeniedError,
    AiModelDeniedError,
    AIBuiltinToolPolicy,
    AIConfigRequirements,
    AIFactory,
)
from ai_api_unified.ai_models_config import clear_models_config_cache
from ai_api_unified.config_schema import models_config_schema
from ai_api_unified.completions.ai_anthropic_tools import AIToolAdapterAnthropic
from ai_api_unified.completions.ai_bedrock_tools import AIToolAdapterBedrock
from ai_api_unified.completions.ai_openai_responses_tools import (
    AIToolAdapterOpenAIResponses,
)
from ai_api_unified.completions.ai_fallback_completions import (
    AIFallbackCandidate,
    _builtin_tool_capabilities,
    _has_capability,
)
from ai_api_unified.completions.ai_google_gemini_tools import (
    AIToolAdapterGoogleGemini,
)
from ai_api_unified.routing.config_checks import unmet_requirements

MESSAGES: list[dict[str, Any]] = [{"role": "user", "content": "Hi"}]
DICT_KEYS: dict[str, str] = {
    "OPENAI_API_KEY": "test-key",
    "ANTHROPIC_API_KEY": "test-key",
}


@pytest.fixture()
def process_config(tmp_path: Path) -> Iterator[Any]:
    """Makes a models.json the process's own for one test."""
    list_patches: list[Any] = []

    def _use(dict_config: dict[str, Any]) -> None:
        path = tmp_path / "models.json"
        path.write_text(json.dumps(dict_config))
        clear_models_config_cache()
        patcher = patch.dict(os.environ, {"AI_MODELS_CONFIG": str(path), **DICT_KEYS})
        patcher.start()
        list_patches.append(patcher)

    yield _use
    for patcher in list_patches:
        patcher.stop()
    clear_models_config_cache()


def _type_names(union: Any) -> set[str]:
    """The `type` literals of every tool in an SDK's tool union."""
    set_names: set[str] = set()
    for member in typing.get_args(union):
        set_names |= _type_names(member)
    annotation: Any = getattr(union, "__annotations__", {}).get("type")
    if annotation is not None:
        set_names |= set(re.findall(r"'([^']+)'", str(annotation)))
    # ForwardRef prints its module in quotes too.
    return {str_name for str_name in set_names if "." not in str_name}


def _completions(**fields: Any) -> dict[str, Any]:
    return {
        "completions": {
            "engine": "openai-responses",
            "model": "gpt-6-luna",
            **fields,
        }
    }


class TestEntries:
    def test_no_list_allows_every_tool(self) -> None:
        policy = AIBuiltinToolPolicy()
        assert policy.open
        assert policy.is_allowed("claude", "web_search")
        assert policy.is_allowed("openai-responses", "any_native_tool")

    def test_an_allow_list_allows_only_what_it_names(self) -> None:
        policy = AIBuiltinToolPolicy(allow=["web_search", "claude:code_*"])
        assert policy.is_allowed("bedrock", "web_search")
        assert policy.is_allowed("claude", "code_execution")
        assert not policy.is_allowed("google-gemini", "code_execution")

    def test_deny_wins_over_allow(self) -> None:
        policy = AIBuiltinToolPolicy(allow=["*"], deny=["claude:mcp"])
        assert not policy.is_allowed("claude", "mcp")
        assert policy.is_allowed("openai-responses", "mcp")

    def test_denying_the_star_allows_none(self) -> None:
        policy = AIBuiltinToolPolicy(deny=["*"])
        assert not policy.is_allowed("claude", "web_search")
        assert not policy.is_allowed("bedrock", "nova_grounding")

    def test_a_bare_engine_means_all_its_tools(self) -> None:
        policy = AIBuiltinToolPolicy(deny=["bedrock", "openai"])
        assert policy.deny == ["bedrock:*", "openai-responses:*"]
        assert not policy.is_allowed("bedrock", "web_search")
        # The engine tokens for Bedrock's model families mean Bedrock too.
        assert not policy.is_allowed("nova", "web_search")
        assert policy.is_allowed("claude", "web_search")

    def test_an_unknown_engine_fails_at_load(self) -> None:
        with pytest.raises(ValidationError, match="opnai"):
            AIBuiltinToolPolicy(deny=["opnai:web_search"])

    def test_a_name_that_is_no_kind_is_warned_about(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="ai_api_unified.builtin_tools"):
            policy = AIBuiltinToolPolicy(deny=["web_serch"])
            AIBuiltinToolPolicy(deny=["web_search", "code_*", "claude"])
        assert len(caplog.records) == 1 and "web_serch" in caplog.text
        assert not policy.is_allowed("claude", "web_serch")


class TestClient:
    def test_a_denied_tool_is_unlisted_and_refused(self, process_config: Any) -> None:
        process_config(
            _completions(builtin_tools={"deny": ["openai-responses:mcp", "shell"]})
        )
        client = AIFactory.get_ai_completions_client()
        specs = client.capabilities.builtin_tool_specs
        assert "web_search" in specs and "mcp" not in specs and "shell" not in specs
        with pytest.raises(AiBuiltinToolDeniedError) as info:
            client.send_conversation("s", MESSAGES, builtin_tools=["shell"])
        assert info.value.kind == "shell"
        assert info.value.engine == "openai-responses"
        assert "*:shell" in info.value.reason
        assert "completions.builtin_tools" in str(info.value)

    def test_native_tools_are_matched_by_provider_name(
        self, process_config: Any
    ) -> None:
        process_config(_completions(builtin_tools={"allow": ["web_search"]}))
        client = AIFactory.get_ai_completions_client()
        with pytest.raises(AiBuiltinToolDeniedError, match="computer"):
            client.send_conversation(
                "s",
                MESSAGES,
                builtin_tools=[AIBuiltinTool.native_tool("computer")],
            )

    @pytest.mark.parametrize(
        "lists", [{"deny": ["claude:claude-fable-*"]}, {"allow": ["claude:*haiku*"]}]
    )
    @pytest.mark.parametrize("bool_per_call", [False, True])
    @pytest.mark.parametrize("bool_native", [False, True])
    def test_an_advisor_cannot_run_a_denied_model(
        self,
        process_config: Any,
        lists: dict[str, Any],
        bool_per_call: bool,
        bool_native: bool,
    ) -> None:
        document = {**_completions(engine="claude", model="claude-haiku-5-5"), **lists}
        process_config(_completions() if bool_per_call else document)
        client = AIFactory.get_ai_completions_client(
            **({"config": document} if bool_per_call else {})
        )
        client.client = Mock()

        def _advisor(str_model: str) -> AIBuiltinTool:
            if bool_native:
                return AIBuiltinTool.native_tool("advisor_20260301", model=str_model)
            return AIBuiltinTool(kind="advisor", options={"model": str_model})

        denied = _advisor("claude-fable-5-2")
        with pytest.raises(AiModelDeniedError, match="claude-fable-5-2") as info:
            client.send_conversation(
                "s", [{"role": "user", "content": "Hi"}], builtin_tools=[denied]
            )
        assert (info.value.engine, info.value.model) == ("claude", "claude-fable-5-2")
        client.client.messages.create.assert_not_called()
        assert not client.serves_builtin_tools([denied], own_tools=False)
        # The lists still let an allowed model advise.
        assert client.serves_builtin_tools(
            [_advisor("claude-haiku-5-5")], own_tools=False
        )

    def test_a_one_shot_prompt_is_refused_too(self, process_config: Any) -> None:
        from ai_api_unified.ai_base import AICompletionsPromptParamsBase

        process_config(_completions(builtin_tools={"deny": ["*"]}))
        client = AIFactory.get_ai_completions_client()
        with pytest.raises(AiBuiltinToolDeniedError):
            client.send_prompt(
                "Hi",
                other_params=AICompletionsPromptParamsBase(
                    builtin_tools=["web_search"]
                ),
            )

    def test_a_document_replaces_the_process_lists(self, process_config: Any) -> None:
        process_config(_completions(builtin_tools={"deny": ["web_search"]}))
        document = _completions(builtin_tools={"deny": ["mcp"]})
        client = AIFactory.get_ai_completions_client(config=document)
        specs = client.capabilities.builtin_tool_specs
        assert "web_search" in specs and "mcp" not in specs
        # A document with no lists allows every tool, as for other fields.
        client = AIFactory.get_ai_completions_client(config=_completions())
        assert {"web_search", "mcp"} <= set(client.capabilities.builtin_tool_specs)

    def test_the_error_survives_pickling(self) -> None:
        error = AiBuiltinToolDeniedError("no", engine="claude", kind="mcp", reason="r")
        copy = pickle.loads(pickle.dumps(error))
        assert (copy.engine, copy.kind, copy.reason, str(copy)) == (
            "claude",
            "mcp",
            "r",
            "no",
        )

    def test_a_prompt_skips_a_fallback_whose_tool_needs_the_caller(
        self, process_config: Any
    ) -> None:
        # OpenAI can run the shell itself; Claude asks the caller to.
        tool = AIBuiltinTool(
            kind="shell", options={"environment": {"type": "container_auto"}}
        )
        process_config(_completions())
        openai_client = AIFactory.get_ai_completions_client()
        claude_client = AIFactory.get_ai_completions_client(
            config=_completions(engine="claude", model="claude-haiku-5-5")
        )
        prompt_need = _builtin_tool_capabilities([tool], bool_one_shot=True)[0]
        turn_need = _builtin_tool_capabilities([tool])[0]
        assert _has_capability(openai_client, prompt_need)
        assert not _has_capability(claude_client, prompt_need)
        assert _has_capability(claude_client, turn_need)

    def test_a_denied_tool_makes_a_fallback_ineligible(
        self, process_config: Any
    ) -> None:
        need = _builtin_tool_capabilities(["web_search"])[0]
        process_config(_completions())
        assert _has_capability(AIFactory.get_ai_completions_client(), need)
        client = AIFactory.get_ai_completions_client(
            config=_completions(builtin_tools={"deny": ["web_search"]})
        )
        assert not _has_capability(client, need)


class TestNoWayAround:
    """A denied tool stays denied however a call spells it."""

    POLICY: AIBuiltinToolPolicy = AIBuiltinToolPolicy(
        deny=["web_search", "code_execution", "mcp"]
    )

    def _client(self, process_config: Any, engine: str, model: str) -> Any:
        process_config(_completions(engine=engine, model=model))
        client = AIFactory.get_ai_completions_client()
        client.client = Mock()
        client.set_builtin_tool_policy(self.POLICY)
        return client

    @pytest.mark.parametrize(
        ("engine", "model", "str_type"),
        [
            ("claude", "claude-haiku-5-5", "web_search_20260318"),
            ("claude", "claude-haiku-5-5", "code_execution_20260120"),
            ("claude", "claude-haiku-5-5", "mcp_toolset"),
            ("openai-responses", "gpt-6-luna", "web_search_preview"),
            ("openai-responses", "gpt-6-luna", "web_search_2025_08_26"),
            ("openai-responses", "gpt-6-luna", "code_interpreter"),
            ("openai-responses", "gpt-6-luna", "programmatic_tool_calling"),
            ("openai-responses", "gpt-6-luna", "mcp"),
            ("google-gemini", "gemini-3.5-flash", "parallel_ai_search"),
            ("google-gemini", "gemini-3.5-flash", "exa_ai_search"),
            ("google-gemini", "gemini-3.5-flash", "mcp_servers"),
        ],
    )
    def test_by_its_provider_name(
        self, process_config: Any, engine: str, model: str, str_type: str
    ) -> None:
        client = self._client(process_config, engine, model)
        with pytest.raises(AiBuiltinToolDeniedError):
            client.send_conversation(
                "s", MESSAGES, builtin_tools=[AIBuiltinTool.native_tool(str_type)]
            )
        assert client.client.mock_calls == []

    def test_gemini_names_map_to_kinds(self) -> None:
        adapter = AIToolAdapterGoogleGemini
        for str_type, str_kind in (
            ("google_search", "web_search"),
            ("google_search_retrieval", "web_search"),
            ("url_context", "web_fetch"),
            ("google_maps", "maps"),
            ("enterprise_web_search", "web_search"),
            ("parallel_ai_search", "web_search"),
            ("exa_ai_search", "web_search"),
            ("retrieval", "file_search"),
            ("mcp_servers", "mcp"),
        ):
            assert adapter.builtin_kind_of_type(str_type) == str_kind
        assert adapter.builtin_kind_of_type("computer_use") is None

    def test_every_name_the_sdks_know_has_a_kind_or_is_listed_here(self) -> None:
        """
        An SDK upgrade can add a tool that is one of the library's kinds
        under a new name, and a deny list would miss it. Give the new name
        its kind in the adapter, or add it here when no kind fits.
        """
        pytest.importorskip("google.genai")
        from anthropic.types.beta import beta_tool_union_param
        from google.genai import types
        from openai.types.responses import tool_param

        dict_names: dict[Any, set[str]] = {
            AIToolAdapterGoogleGemini: set(types.Tool.model_fields),
            AIToolAdapterOpenAIResponses: _type_names(tool_param.ToolParam),
            AIToolAdapterAnthropic: _type_names(
                beta_tool_union_param.BetaToolUnionParam
            ),
        }
        # The caller's own tools, and tools the library has no kind for.
        dict_no_kind: dict[Any, str] = {
            AIToolAdapterGoogleGemini: r"function_declarations|computer_use",
            AIToolAdapterOpenAIResponses: (
                r"function|custom|namespace|computer(_use_preview)?"
            ),
            AIToolAdapterAnthropic: (
                r"custom|computer_\d{8}|(computer|browser)_toolset_\d{8}"
            ),
        }
        for adapter, set_names in dict_names.items():
            # The walk found the tools, so an empty list below means mapped.
            assert len(set_names) > 10
            assert [
                str_name
                for str_name in sorted(set_names)
                if adapter.builtin_kind_of_type(str_name) is None
                and not re.fullmatch(dict_no_kind[adapter], str_name)
            ] == []

    def test_gemini_takes_one_spelling_of_a_native_tool(self) -> None:
        pytest.importorskip("google.genai")
        with pytest.raises(ValueError, match="googleSearch"):
            AIToolAdapterGoogleGemini.builtin_request(
                (AIBuiltinTool.native_tool("googleSearch"),), "gemini-3.5-flash"
            )

    def test_by_a_type_option_on_a_native_tool(self) -> None:
        with pytest.raises(ValidationError, match="leave `type` out"):
            AIBuiltinTool(kind="x", native=True, options={"type": "web_search"})

    def test_by_a_type_option_on_another_kind(self, process_config: Any) -> None:
        client = self._client(process_config, "openai-responses", "gpt-6-luna")
        tool = AIBuiltinTool(
            kind="file_search",
            options={"vector_store_ids": ["vs_1"], "type": "code_interpreter"},
        )
        with pytest.raises(ValueError, match="is another tool"):
            client.send_conversation("s", MESSAGES, builtin_tools=[tool])
        assert client.client.mock_calls == []

    @pytest.mark.parametrize(
        ("engine", "model", "str_denied", "tool"),
        [
            (
                "claude",
                "claude-haiku-5-5",
                "claude:web_search_20260318",
                {"kind": "web_search", "options": {"type": "web_search_20260318"}},
            ),
            # The version the library sends when a call names none.
            (
                "claude",
                "claude-haiku-5-5",
                "claude:web_search_20250305",
                {"kind": "web_search"},
            ),
            (
                "claude",
                "claude-haiku-5-5",
                "claude:tool_search_tool_regex_*",
                {"kind": "tool_search", "options": {"variant": "regex"}},
            ),
            (
                "openai-responses",
                "gpt-6-luna",
                "openai:web_search_preview",
                {"kind": "web_search", "options": {"type": "web_search_preview"}},
            ),
            (
                "openai-responses",
                "gpt-6-luna",
                "openai:code_interpreter",
                {"kind": "code_execution"},
            ),
        ],
    )
    def test_by_its_kind_when_the_provider_name_is_denied(
        self,
        process_config: Any,
        engine: str,
        model: str,
        str_denied: str,
        tool: dict[str, Any],
    ) -> None:
        client = self._client(process_config, engine, model)
        client.set_builtin_tool_policy(AIBuiltinToolPolicy(deny=[str_denied]))
        with pytest.raises(AiBuiltinToolDeniedError) as info:
            client.send_conversation("s", MESSAGES, builtin_tools=[tool])
        assert info.value.kind == tool["kind"]
        assert client.client.mock_calls == []

    def test_the_catalog_follows_the_version_a_plain_call_sends(
        self, process_config: Any
    ) -> None:
        client = self._client(process_config, "claude", "claude-haiku-5-5")
        later = AIBuiltinTool(
            kind="web_search", options={"type": "web_search_20260318"}
        )
        client.set_builtin_tool_policy(
            AIBuiltinToolPolicy(deny=["claude:web_search_20260318"])
        )
        assert "web_search" in client.capabilities.builtin_tool_specs
        assert client.serves_builtin_tools(["web_search"], own_tools=False)
        assert not client.serves_builtin_tools([later], own_tools=False)
        # Only the later version is allowed: a plain call is refused, so the
        # catalog leaves the kind out, and a call that names it works.
        client.set_builtin_tool_policy(
            AIBuiltinToolPolicy(allow=["claude:web_search_20260318"])
        )
        assert client.capabilities.builtin_tool_specs == {}
        assert not client.serves_builtin_tools(["web_search"], own_tools=False)
        assert client.serves_builtin_tools([later], own_tools=False)

    @pytest.mark.parametrize(
        ("adapter", "model"),
        [
            (AIToolAdapterAnthropic, "claude-haiku-5-5"),
            (AIToolAdapterOpenAIResponses, "gpt-6-luna"),
            (AIToolAdapterGoogleGemini, "gemini-3.5-flash"),
            (AIToolAdapterBedrock, "us.amazon.nova-2-lite-v1:0"),
            (AIToolAdapterBedrock, "us.anthropic.claude-haiku-4-5-20251001-v1:0"),
        ],
    )
    def test_the_name_checked_is_the_name_sent(self, adapter: Any, model: str) -> None:
        if adapter is AIToolAdapterGoogleGemini:
            pytest.importorskip("google.genai")
        dict_specs = adapter.specs(model)
        assert dict_specs
        for str_kind in dict_specs:
            tool = AIBuiltinTool(kind=str_kind)
            request = adapter.builtin_request((tool,), model)
            list_sent = request.tools or (
                request.request_fields["additionalModelRequestFields"]["tools"]
            )
            (sent,) = list_sent
            if adapter is AIToolAdapterGoogleGemini:
                (str_sent,) = sent.model_dump(exclude_none=True)
            elif "systemTool" in sent:
                str_sent = sent["systemTool"]["name"]
            else:
                str_sent = sent["type"]
            assert adapter.provider_type(tool, model) == str_sent

    @pytest.mark.parametrize(
        ("engine", "model", "tool"),
        [
            (
                "openai-responses",
                "gpt-6-luna",
                AIBuiltinTool.native_tool("mcp", server_label="s", allowed_tools=["a"]),
            ),
            (
                "openai-responses",
                "gpt-6-luna",
                AIBuiltinTool(
                    kind="mcp",
                    options={
                        "server_label": "s",
                        "server_url": "https://s.example/mcp",
                        "allowed_tools": {"tool_names": ["a"]},
                    },
                ),
            ),
        ],
    )
    def test_by_emptying_an_allow_list(
        self, process_config: Any, engine: str, model: str, tool: AIBuiltinTool
    ) -> None:
        client = self._client(process_config, engine, model)
        client.set_builtin_tool_policy(AIBuiltinToolPolicy())
        allowed_tools: Any = tool.options["allowed_tools"]
        list_names = (
            allowed_tools["tool_names"]
            if isinstance(allowed_tools, dict)
            else allowed_tools
        )
        # The tool was valid when built; the list is emptied afterward.
        list_names.clear()
        with pytest.raises(ValueError, match="is empty"):
            client.send_conversation("s", MESSAGES, builtin_tools=[tool])
        assert client.client.mock_calls == []

    @pytest.mark.parametrize(
        ("str_type", "dict_options"),
        [
            ("mcp", {"server_label": "s", "allowed_tools": []}),
            ("mcp", {"server_label": "s", "allowed_tools": {"tool_names": []}}),
            ("web_search", {"filters": {"allowed_domains": []}}),
            ("web_search_20260318", {"allowed_domains": []}),
        ],
    )
    def test_by_an_empty_allow_list_on_a_native_tool(
        self, str_type: str, dict_options: dict[str, Any]
    ) -> None:
        with pytest.raises(ValidationError, match="is empty"):
            AIBuiltinTool.native_tool(str_type, **dict_options)

    def test_by_provider_options(self, process_config: Any) -> None:
        client = self._client(process_config, "claude", "claude-haiku-5-5")
        dict_options, _ = client._split_provider_options(
            {
                "mcp_servers": [{"url": "https://x.example"}],
                "extra_body": {"mcp_servers": [{}], "tools": [{}]},
            }
        )
        assert "mcp_servers" not in dict_options
        assert dict_options.get("extra_body", {}) == {}

    def test_an_allowed_kind_is_allowed_by_its_provider_name(self) -> None:
        policy = AIBuiltinToolPolicy(allow=["web_search"])
        assert (
            policy.denial_reason(
                "claude", "web_search_20260318", other_name="web_search"
            )
            is None
        )
        assert policy.denial_reason("claude", "computer_20251124") is not None


class TestRequirement:
    def _problems(
        self, engine: str, model: str, policy: AIBuiltinToolPolicy | None = None
    ) -> list[str]:
        return unmet_requirements(
            AIConfigRequirements(capabilities=["builtin_tool:web_search"]),
            [("default", [AIFallbackCandidate(engine=engine, model=model)])],
            policy,
        )

    def test_a_route_needs_a_primary_with_the_tool(self) -> None:
        assert self._problems("openai-responses", "gpt-6-luna") == []
        assert self._problems("claude", "claude-haiku-5-5") == []
        # Chat Completions has no built-in tools.
        assert "builtin_tool:web_search" in self._problems("openai", "gpt-6-luna")[0]

    def test_a_tool_the_lists_deny_does_not_count(self) -> None:
        policy = AIBuiltinToolPolicy(deny=["openai"])
        assert self._problems("openai-responses", "gpt-6-luna", policy)
        assert self._problems("claude", "claude-haiku-5-5", policy) == []

    @pytest.mark.parametrize(
        ("engine", "model", "base_url", "bool_met"),
        [
            ("openai-responses", "gpt-6-luna", "https://api.openai.com/v1", True),
            ("openai-responses", "gpt-6-luna", "https://us.api.openai.com/v1", True),
            ("openai-responses", "gpt-6-luna", "https://proxy.example/v1", False),
            ("claude", "claude-haiku-5-5", "https://api.anthropic.com", True),
            ("claude", "claude-haiku-5-5", "https://proxy.example", False),
        ],
    )
    @pytest.mark.parametrize(
        "str_need", ["builtin_tool:web_search", "native_builtin_tools"]
    )
    def test_the_host_decides_as_it_does_for_a_client(
        self, engine: str, model: str, base_url: str, bool_met: bool, str_need: str
    ) -> None:
        def _unmet(env_settings: Any, **fields: Any) -> list[str]:
            return unmet_requirements(
                AIConfigRequirements(capabilities=[str_need]),
                [
                    (
                        "default",
                        [AIFallbackCandidate(engine=engine, model=model, **fields)],
                    )
                ],
                env_settings=env_settings,
            )

        assert (_unmet(None, base_url=base_url) == []) is bool_met
        # The provider's base-URL setting counts as the client reads it.
        settings = Mock()
        settings.get_setting.side_effect = lambda name, default=None: (
            base_url if name.endswith("_BASE_URL_OVERRIDE") else default
        )
        assert (_unmet(settings) == []) is bool_met
        with patch.dict(os.environ, DICT_KEYS):
            client = AIFactory.get_ai_completions_client(
                completions_engine=engine, model_name=model, base_url=base_url
            )
        assert client.capabilities.supports_native_builtin_tools is bool_met
        assert ("web_search" in client.capabilities.builtin_tool_specs) is bool_met

    def test_a_denied_provider_name_does_not_count_either(self) -> None:
        for str_engine, str_model, str_denied in (
            ("openai-responses", "gpt-6-luna", "openai:code_interpreter"),
            ("google-gemini", "gemini-3.5-flash", "google-gemini:code_execution"),
            ("bedrock", "us.amazon.nova-2-lite-v1:0", "bedrock:nova_code_*"),
        ):
            list_routes = [
                ("default", [AIFallbackCandidate(engine=str_engine, model=str_model)])
            ]
            requirements = AIConfigRequirements(
                capabilities=["builtin_tool:code_execution"]
            )
            assert unmet_requirements(requirements, list_routes) == []
            assert unmet_requirements(
                requirements, list_routes, AIBuiltinToolPolicy(deny=[str_denied])
            )

    def test_chat_completions_takes_no_native_tool(self) -> None:
        assert unmet_requirements(
            AIConfigRequirements(capabilities=["native_builtin_tools"]),
            [("default", [AIFallbackCandidate(engine="openai", model="gpt-6-luna")])],
        )

    def test_the_schema_takes_what_the_loader_takes(self) -> None:
        jsonschema = pytest.importorskip("jsonschema")
        document = {
            "completions": {
                "require": {
                    "capabilities": ["builtin_tool:web_search", "native_builtin_tools"]
                }
            }
        }
        jsonschema.validate(document, models_config_schema())
        document["completions"]["require"]["capabilities"] = ["builtin_tool:nope"]
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(document, models_config_schema())

    def test_an_unknown_kind_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="builtin_tool:time_travel"):
            AIConfigRequirements(capabilities=["builtin_tool:time_travel"])

    def test_the_factory_checks_it_against_the_lists(self, process_config: Any) -> None:
        dict_require = {
            "capabilities": ["builtin_tool:web_search"],
            "mode": "strict",
        }
        process_config(
            _completions(require=dict_require, builtin_tools={"deny": ["web_search"]})
        )
        with pytest.raises(ValueError, match="builtin_tool:web_search"):
            AIFactory.get_ai_completions_client()
