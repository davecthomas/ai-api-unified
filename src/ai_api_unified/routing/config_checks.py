# config_checks.py
"""
Startup checks on the completions configuration as a whole, and the
identity every routed call records.

Config identity: `config_id` is a short one-way hash of the configured
routing (primary, fallbacks, trigger reasons, router, cooldown, thinking).
The same configuration gives the same id in every process, so a log or cost
event names the configuration that routed it. `config_version` is an
optional label set in models.json. Both ride on the observability tags of
every call the client makes, and on its request cost report.

Requirements: `completions.require` in models.json declares what callers
need from every route, and the factory checks it once at build, without
building any client:

- capabilities: each route's primary must support every listed capability
  (structured_output, tool_use, streaming, async, ...). A call starts at the
  primary, and a primary without the capability raises, so a fallback that
  has it does not help. `builtin_tool:<kind>` (builtin_tool:web_search)
  requires a built-in tool the model has and `completions.builtin_tools`
  allows.
- second_provider: each route must hold a model on a provider other than
  its primary's, so one provider's outage cannot take the route down.

A route is the default chain (primary plus fallbacks) and each router tier.
An unmet requirement logs a WARNING, or raises in strict mode.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..ai_base import AICompletionsCapabilitiesBase
from ..builtin_tools import (
    FROZENSET_KIND_NAMES,
    AIBuiltinTool,
    AIBuiltinToolPolicy,
    policy_engine,
)
from ..completions.ai_fallback_completions import (
    STR_BUILTIN_TOOL_CAPABILITY_PREFIX,
    AIFallbackCandidate,
)
from ..util.env_settings import EnvSettings

_LOGGER: logging.Logger = logging.getLogger(__name__)

# Value of the `ai_config_event` field on an unmet-requirement record.
CONFIG_EVENT_REQUIREMENT_UNMET: str = "requirement_unmet"

# Observability tag names.
TAG_CONFIG_ID: str = "config_id"
TAG_CONFIG_VERSION: str = "config_version"

INT_CONFIG_ID_HEX_CHARS: int = 12

# Provider behind each engine token, for second_provider. Engines on one
# provider share its outages, whatever the model.
DICT_PROVIDER_BY_TOKEN: dict[str, str] = {
    "openai": "openai",
    "openai-responses": "openai",
    "openai-decisions": "openai",
    "jev": "typesafe",
    "claude": "anthropic",
    "google-gemini": "google",
    "google-gemini-decisions": "google",
    "anthropic": "aws-bedrock",
    "bedrock": "aws-bedrock",
    "nova": "aws-bedrock",
    "llama": "aws-bedrock",
    "mistral": "aws-bedrock",
    "cohere": "aws-bedrock",
    "ai21": "aws-bedrock",
}

FROZENSET_CAPABILITY_FIELDS: frozenset[str] = frozenset(
    name.removeprefix("supports_")
    for name in AICompletionsCapabilitiesBase.model_fields
    if name.startswith("supports_")
    and AICompletionsCapabilitiesBase.model_fields[name].annotation is bool
)


# The capability for tools offered by provider name, as `require` spells it.
STR_NATIVE_BUILTIN_TOOLS: str = "native_builtin_tools"
# The settings each engine reads its base-URL override from, first one wins.
DICT_BASE_URL_SETTINGS: dict[str, tuple[str, ...]] = {
    "openai-responses": ("OPENAI_BASE_URL_OVERRIDE", "OPENAI_BASE_URL"),
    "claude": ("ANTHROPIC_BASE_URL_OVERRIDE",),
}


class AIConfigRequirements(BaseModel):
    """
    What every completions route must offer, checked at build.

    Attributes:
        capabilities: Capability names each route's primary must support,
            without the `supports_` prefix (structured_output, tool_use,
            streaming, async, batch, token_counting, ...), or
            `builtin_tool:<kind>` for a built-in tool.
        second_provider: True requires each route to hold a model on a
            provider other than its primary's.
        mode: "warn" logs an unmet requirement; "strict" raises.
    """

    model_config = ConfigDict(frozen=True)

    capabilities: list[str] = Field(default_factory=list)
    second_provider: bool = False
    mode: Literal["warn", "strict"] = "warn"

    @field_validator("capabilities", mode="before")
    @classmethod
    def _parse_capabilities(cls, value: Any) -> Any:
        if not isinstance(value, list):
            # Early return: pydantic reports the type error.
            return value
        list_names: list[str] = [
            str(item).strip().lower().removeprefix("supports_") for item in value
        ]
        list_unknown: list[str] = [
            name
            for name in list_names
            if name not in FROZENSET_CAPABILITY_FIELDS
            and not (
                name.startswith(STR_BUILTIN_TOOL_CAPABILITY_PREFIX)
                and name.removeprefix(STR_BUILTIN_TOOL_CAPABILITY_PREFIX)
                in FROZENSET_KIND_NAMES
            )
        ]
        if list_unknown:
            raise ValueError(
                f"Unknown capabilities {list_unknown}; expected some of "
                f"{sorted(FROZENSET_CAPABILITY_FIELDS)}, or "
                f"{STR_BUILTIN_TOOL_CAPABILITY_PREFIX}<kind> with a kind from "
                f"{sorted(FROZENSET_KIND_NAMES)}."
            )
        # Normal return with the normalized names.
        return list_names

    @property
    def empty(self) -> bool:
        """True when nothing is required."""
        # Normal return with the emptiness check.
        return not self.capabilities and not self.second_provider


def parse_config_requirements(value: Any) -> AIConfigRequirements:
    """Normalizes `completions.require` or the factory's `require=`."""
    if isinstance(value, AIConfigRequirements):
        # Early return: already parsed.
        return value
    if value is None:
        # Early return: nothing required.
        return AIConfigRequirements()
    # Normal return with the parsed mapping.
    return AIConfigRequirements.model_validate(value)


def compute_config_id(dict_config: dict[str, Any]) -> str:
    """
    A short, stable, one-way id for a routing configuration.

    Args:
        dict_config: JSON-serializable description of the configuration.

    Returns:
        The first INT_CONFIG_ID_HEX_CHARS hex characters of its SHA-256.
    """
    str_canonical: str = json.dumps(
        dict_config, sort_keys=True, separators=(",", ":"), default=str
    )
    # Normal return with the truncated digest.
    return hashlib.sha256(str_canonical.encode()).hexdigest()[:INT_CONFIG_ID_HEX_CHARS]


def provider_of(candidate: AIFallbackCandidate) -> str:
    """The provider a candidate runs on; an OpenAI-compatible server is its URL."""
    if candidate.engine == "openai-compatible":
        # Early return: each compatible server is its own provider.
        return f"openai-compatible:{candidate.base_url or 'default'}"
    # Normal return with the mapped provider, or the token itself.
    return DICT_PROVIDER_BY_TOKEN.get(candidate.engine, candidate.engine)


def static_capabilities(
    candidate: AIFallbackCandidate,
) -> AICompletionsCapabilitiesBase | None:
    """
    A model's capabilities from the engine's own table, without building a
    client; None when the engine has no table or its extra is missing.
    """
    str_model: str = (candidate.model or "").strip().lower()
    if not str_model:
        # Early return: the engine default model is not named here.
        return None
    try:
        if candidate.engine in ("openai", "openai-responses"):
            from ..completions.ai_openai_completions import (
                AICompletionsCapabilitiesOpenAI,
            )

            # Early return with the OpenAI table.
            return AICompletionsCapabilitiesOpenAI.for_model(str_model)
        if candidate.engine == "claude":
            from ..completions.ai_anthropic_completions import (
                AICompletionsCapabilitiesAnthropic,
            )

            # Early return with the Anthropic table.
            return AICompletionsCapabilitiesAnthropic.for_model(str_model)
        if candidate.engine == "google-gemini":
            from ..completions.ai_google_gemini_capabilities import (
                AICompletionsCapabilitiesGoogle,
            )

            # Early return with the Gemini table.
            return AICompletionsCapabilitiesGoogle.for_model(str_model)
        if DICT_PROVIDER_BY_TOKEN.get(candidate.engine) == "aws-bedrock":
            from ..completions.ai_bedrock_completions import (
                AICompletionsCapabilitiesBedrock,
            )

            # Early return with the Bedrock table; only the flags matter here.
            return AICompletionsCapabilitiesBedrock.for_model(
                str_model, context_window_length=1
            )
    except ImportError:
        # Early return: the engine's extra is not installed.
        return None
    # Normal return: no table for this engine.
    return None


def _builtin_tool_adapter(str_engine: str) -> Any:
    """
    The tool adapter of an engine whose built-in tools depend on the host
    it calls; None for the others.
    """
    if str_engine == "openai-responses":
        from ..completions.ai_openai_responses_tools import (
            AIToolAdapterOpenAIResponses,
        )

        # Early return with the Responses API's adapter.
        return AIToolAdapterOpenAIResponses
    if str_engine == "claude":
        from ..completions.ai_anthropic_tools import AIToolAdapterAnthropic

        # Early return with the Messages API's adapter.
        return AIToolAdapterAnthropic
    # Normal return: no host rule.
    return None


def _policy_denies(
    policy: AIBuiltinToolPolicy, candidate: AIFallbackCandidate, str_kind: str
) -> bool:
    """
    True when the lists deny a kind on a candidate's engine, by the rule a
    client applies: an entry for the provider's name for the tool counts.
    """
    str_engine: str = policy_engine(candidate.engine)
    adapter: Any = _builtin_tool_adapter(str_engine)
    if str_engine == "google-gemini":
        from ..completions.ai_google_gemini_tools import AIToolAdapterGoogleGemini

        adapter = AIToolAdapterGoogleGemini
    elif str_engine == "bedrock":
        from ..completions.ai_bedrock_tools import AIToolAdapterBedrock

        adapter = AIToolAdapterBedrock
    if adapter is None:
        # Early return: an engine with no built-in tools.
        return not policy.is_allowed(str_engine, str_kind)
    # Normal return with the adapter's answer.
    return (
        adapter.denial_reason(
            policy, AIBuiltinTool(kind=str_kind), candidate.model or ""
        )
        is not None
    )


def static_builtin_tools(
    candidate: AIFallbackCandidate, env_settings: EnvSettings | None = None
) -> tuple[frozenset[str], bool]:
    """
    What a candidate's model has in built-in tools, without building a
    client, by the rules the client applies: OpenAI's and Anthropic's tools
    run only on their own API hosts.

    Args:
        candidate: The engine, model, and base URL.
        env_settings: Settings that may hold the provider's base-URL
            override; None reads the candidate's own URL only.

    Returns:
        (the kinds the model has, whether it takes a native tool).
    """
    adapter: Any = _builtin_tool_adapter(candidate.engine)
    if adapter is not None:
        str_base_url: str = candidate.base_url or ""
        # Loop over the settings the engine reads, the first one set wins.
        for str_setting in DICT_BASE_URL_SETTINGS[candidate.engine]:
            if not str_base_url and env_settings is not None:
                str_base_url = str(env_settings.get_setting(str_setting, "") or "")
        if not adapter.runs_on_host(str_base_url.strip()):
            # Early return: another host, which may not have the tools.
            return frozenset(), False
        # Early return with the adapter's catalog. The OpenAI table serves
        # Chat Completions too, which has no built-in tools.
        return (
            frozenset(adapter.specs((candidate.model or "").strip().lower())),
            adapter.BOOL_NATIVE_TOOLS,
        )
    capabilities: AICompletionsCapabilitiesBase | None = static_capabilities(candidate)
    if capabilities is None:
        # Early return: no table for the engine.
        return frozenset(), False
    # Normal return with the engine's table.
    return (
        frozenset(capabilities.builtin_tool_specs),
        capabilities.supports_native_builtin_tools,
    )


def _lacks_capability(
    candidate: AIFallbackCandidate,
    capabilities: AICompletionsCapabilitiesBase,
    str_name: str,
    builtin_tool_policy: AIBuiltinToolPolicy,
    env_settings: EnvSettings | None,
) -> bool:
    """True when a candidate's model cannot meet one required capability."""
    if str_name == STR_NATIVE_BUILTIN_TOOLS:
        # Early return: the host decides this flag as it does the kinds.
        return not static_builtin_tools(candidate, env_settings)[1]
    if not str_name.startswith(STR_BUILTIN_TOOL_CAPABILITY_PREFIX):
        # Early return with the flag's absence.
        return not getattr(capabilities, f"supports_{str_name}", False)
    str_kind: str = str_name.removeprefix(STR_BUILTIN_TOOL_CAPABILITY_PREFIX)
    # Normal return: the model has no such tool, or the policy denies it.
    return str_kind not in static_builtin_tools(candidate, env_settings)[
        0
    ] or _policy_denies(builtin_tool_policy, candidate, str_kind)


def unmet_requirements(
    requirements: AIConfigRequirements,
    list_routes: Sequence[tuple[str, Sequence[AIFallbackCandidate]]],
    builtin_tool_policy: AIBuiltinToolPolicy | None = None,
    env_settings: EnvSettings | None = None,
) -> list[str]:
    """
    Every unmet requirement, one line each.

    Args:
        requirements: What every route must offer.
        list_routes: (route label, its candidates with the primary first).
        builtin_tool_policy: Which built-in tools calls may offer; None
            allows every tool.
        env_settings: Settings that may override a provider's base URL.

    Returns:
        Problems; empty when every route meets every requirement.
    """
    policy: AIBuiltinToolPolicy = builtin_tool_policy or AIBuiltinToolPolicy()
    list_problems: list[str] = []
    # Loop over routes so each is checked on its own.
    for str_route, candidates in list_routes:
        if not candidates:
            continue
        primary: AIFallbackCandidate = candidates[0]
        if requirements.capabilities:
            capabilities: AICompletionsCapabilitiesBase | None = static_capabilities(
                primary
            )
            if capabilities is None:
                _LOGGER.info(
                    "CONFIG: cannot check capabilities of %s on route %s "
                    "(no capability table for its engine or model).",
                    primary.label,
                    str_route,
                )
            else:
                list_missing: list[str] = [
                    name
                    for name in requirements.capabilities
                    if _lacks_capability(
                        primary, capabilities, name, policy, env_settings
                    )
                ]
                if list_missing:
                    list_problems.append(
                        f"route {str_route}: primary {primary.label} lacks "
                        f"{', '.join(list_missing)}"
                    )
        if requirements.second_provider:
            str_provider: str = provider_of(primary)
            if all(provider_of(candidate) == str_provider for candidate in candidates):
                list_problems.append(
                    f"route {str_route}: every model is on {str_provider}; "
                    "add a fallback on another provider"
                )
    # Normal return with the problems found.
    return list_problems


def enforce_requirements(
    requirements: AIConfigRequirements,
    list_routes: Sequence[tuple[str, Sequence[AIFallbackCandidate]]],
    builtin_tool_policy: AIBuiltinToolPolicy | None = None,
    env_settings: EnvSettings | None = None,
) -> list[str]:
    """
    Checks the routes and logs, or raises in strict mode. A required
    built-in tool must also be one `builtin_tool_policy` allows.

    Returns:
        The problems found (also logged).

    Raises:
        ValueError: Strict mode found a problem.
    """
    if requirements.empty:
        # Early return: nothing to check.
        return []
    list_problems: list[str] = unmet_requirements(
        requirements, list_routes, builtin_tool_policy, env_settings
    )
    if list_problems and requirements.mode == "strict":
        raise ValueError(
            "completions.require (strict) is not met: " + "; ".join(list_problems)
        )
    # Loop over problems so each is its own record.
    for str_problem in list_problems:
        _LOGGER.warning(
            "CONFIG REQUIREMENT NOT MET: %s.",
            str_problem,
            extra={
                "ai_config_event": CONFIG_EVENT_REQUIREMENT_UNMET,
                "problem": str_problem,
            },
        )
    # Normal return with the problems.
    return list_problems
