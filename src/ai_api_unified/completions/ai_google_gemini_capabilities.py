# src/ai_api_unified/completions/ai_google_gemini_capabilities.py
from datetime import date

from pydantic import Field

from ..ai_base import (
    AICompletionsCapabilitiesBase,
    AICompletionsPromptParamsBase,
    SupportedDataType,
)
from ..builtin_tools import AIBuiltinToolKind
from ..pricing.pricing_registry import PROVIDER_GOOGLE, get_model_pricing
from ..thinking import gemini_thinking_capabilities


class AICompletionsCapabilitiesGoogle(AICompletionsCapabilitiesBase):
    """
    Google Gemini-specific completions capabilities.

    Based on https://ai.google.dev/gemini-api/docs/models#gemini-2.5-flash-lite
    """

    @classmethod
    def for_model(cls, model_name: str) -> "AICompletionsCapabilitiesGoogle":
        """Create capabilities instance for specific Gemini model."""
        # Default capabilities for all Gemini models
        capabilities = {
            "reasoning": False,
            "supported_data_types": [
                SupportedDataType.TEXT,
                SupportedDataType.IMAGE,
                SupportedDataType.VIDEO,
                SupportedDataType.AUDIO,
                SupportedDataType.PDF,
            ],
            # All Gemini chat models stream via generate_content_stream.
            "supports_streaming": True,
            # All cataloged Gemini models accept function declarations with
            # forced calling, raw-JSON-schema structured output
            # (response_json_schema), and the SDK's client.aio async surface.
            "supports_tool_use": True,
            "supports_structured_output": True,
            "supports_async": True,
        }

        # Model-specific capabilities
        # Gemini 4 shares the 3.x shape: 1M context, thinking_level, and
        # implicit caching only (explicit cachedContents is not supported).
        if model_name.startswith(("gemini-3", "gemini-4")):
            capabilities.update(
                {
                    "context_window_length": 1048576,
                    "knowledge_cutoff_date": date(2025, 1, 1),  # Approximate
                    "reasoning": True,  # Gemini 3.x supports reasoning
                    # Gemini 2.5 and later cache repeated prompt prefixes
                    # implicitly; from 2026-10-15 the Gemini 3.x cache is
                    # durable (up to 24 hours, no storage fee). A cache hint
                    # has nothing to add, so the engine ignores it.
                    "implicit_prompt_caching": True,
                }
            )
        elif "2.5" in model_name:
            capabilities.update(
                {
                    "context_window_length": 1048576,
                    "knowledge_cutoff_date": date(2024, 10, 1),  # Approximate
                    "reasoning": True,  # Gemini 2.5 supports reasoning
                    "implicit_prompt_caching": True,
                }
            )
        elif "2.0" in model_name:
            capabilities.update(
                {
                    "context_window_length": 1048576,
                    "knowledge_cutoff_date": date(2024, 10, 1),  # Approximate
                    "reasoning": False,
                }
            )
        elif "1.5-pro" in model_name:
            capabilities.update(
                {
                    "context_window_length": 2097152,
                    "knowledge_cutoff_date": date(2024, 4, 1),  # Approximate
                    "reasoning": False,
                }
            )
        elif "1.5-flash" in model_name:
            capabilities.update(
                {
                    "context_window_length": 1048576,
                    "knowledge_cutoff_date": date(2024, 4, 1),  # Approximate
                    "reasoning": False,
                }
            )
        else:
            # Default for unknown models
            capabilities.update(
                {
                    "context_window_length": 1048576,
                    "knowledge_cutoff_date": None,
                    "reasoning": False,
                }
            )

        capabilities["pricing"] = get_model_pricing(PROVIDER_GOOGLE, model_name)
        capabilities["thinking"] = gemini_thinking_capabilities(model_name)
        # Google Search grounding arrived with Gemini 2.0, the URL context
        # tool (web fetch) with 2.5.
        if model_name.startswith(("gemini-3", "gemini-4")) or "2.5" in model_name:
            capabilities["builtin_tools"] = (
                AIBuiltinToolKind.WEB_SEARCH,
                AIBuiltinToolKind.WEB_FETCH,
            )
        elif "2.0" in model_name:
            capabilities["builtin_tools"] = (AIBuiltinToolKind.WEB_SEARCH,)
        return cls(**capabilities)


class AICompletionsPromptParamsGoogle(AICompletionsPromptParamsBase):
    """
    Google Gemini-specific prompt parameters.
    """

    temperature: float = Field(default=1.0, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, ge=0.0, le=1.0)
    top_k: int = Field(
        default=1, ge=1, le=40
    )  # Default is 1 per Gemini API docs; max allowed is 40
    reasoning_effort: bool = Field(default=False)
    max_output_tokens: int = Field(default=2048, ge=1, le=8192)
