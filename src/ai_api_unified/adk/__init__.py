# ai_api_unified.adk
"""
Google ADK support: `UnifiedLlm`, an ADK model class that calls
ai-api-unified in process. Install with `pip install 'ai-api-unified[adk]'`.
"""

from __future__ import annotations

try:
    import google.adk  # noqa: F401
except ImportError as e:  # pragma: no cover - exercised without the extra
    raise ImportError(
        "ai_api_unified.adk needs google-adk. Install it with "
        "pip install 'ai-api-unified[adk]'."
    ) from e

from .unified_llm import MODEL_NAME, UnifiedLlm

__all__ = ["MODEL_NAME", "UnifiedLlm"]
