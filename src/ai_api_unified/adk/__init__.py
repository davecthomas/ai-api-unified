# ai_api_unified.adk
"""
Google ADK support: `UnifiedLlm`, an ADK model class that calls
ai-api-unified in process. Install with `pip install 'ai-api-unified[adk]'`.

Importing this package registers `UnifiedLlm` with ADK's LLMRegistry, so an
agent may also name it as a string: `LlmAgent(model="ai-api-unified")`, or
`"ai-api-unified/<engine>:<model>"` to pin a model.
"""

from __future__ import annotations

try:
    import google.adk  # noqa: F401
except ImportError as e:  # pragma: no cover - exercised without the extra
    raise ImportError(
        "ai_api_unified.adk needs google-adk. Install it with "
        "pip install 'ai-api-unified[adk]'."
    ) from e

from google.adk.models.registry import LLMRegistry

from .unified_llm import MODEL_NAME, UnifiedLlm

LLMRegistry.register(UnifiedLlm)

__all__ = ["MODEL_NAME", "UnifiedLlm"]
