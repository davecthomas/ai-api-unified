# engine_models.py

"""
The models each engine lists, and each engine's default.

Data only, with no provider SDK import, so `get_model_catalog`
(model_catalog.py) can describe every engine whether or not its extra is
installed. The engine classes read the same constants, so a model added here
reaches the engine and the catalog together.

Text-to-speech models are the exception: their voice classes keep a display
name and description per model, and tests/test_model_catalog.py checks that
the names agree.

Prices, status, end dates, and replacements live in pricing/pricing_registry.py.
"""

from __future__ import annotations

from typing import Any

# ── Completions ─────────────────────────────────────────────────────────────

DEFAULT_OPENAI_COMPLETIONS_MODEL: str = "gpt-5.6-luna"
# Verified against the live models.list catalog on 2026-12-14.
TUPLE_OPENAI_COMPLETIONS_MODELS: tuple[str, ...] = (
    # --- GPT-6 family (Sep-Dec 2026) ---
    "gpt-6.3-astra",  # flagship, most capable
    "gpt-6.2-astra",  # previous flagship
    "gpt-6.2-sol",  # coding and agent workhorse
    "gpt-6.1-sol",  # previous coding and agent workhorse
    "gpt-6.1-terra",  # mid tier
    "gpt-6-astra",  # first GPT-6 flagship
    "gpt-6-sol",  # first GPT-6 workhorse
    "gpt-6-luna",  # high-volume, lowest cost
    # --- GPT-5.6 family ---
    "gpt-5.6-sol",  # previous-generation flagship
    "gpt-5.6-terra",  # previous-generation mid tier
    "gpt-5.6-luna",  # previous-generation small tier (default)
    # --- GPT-5.x earlier family ---
    "gpt-5.5",  # Apr 2026 flagship
    "gpt-5.4",  # earlier workhorse
    "gpt-5.4-mini",  # smaller, cheaper 5.4 variant
    "gpt-5.4-nano",  # lowest-cost 5.4 variant
    "gpt-5.2",  # older 5.x generation, still served
    # --- GPT-4.1 family (Apr 2025) ---
    "gpt-4.1",  # high context (1M tokens); shuts down 2027-01-14
    "gpt-4.1-mini",  # lower-cost variant; shuts down 2027-01-14
    # --- GPT-4o family; shuts down 2027-01-14 ---
    "gpt-4o",  # multimodal model (text, vision, audio)
    "gpt-4o-mini",  # cheaper multimodal variant
)

DEFAULT_CLAUDE_COMPLETIONS_MODEL: str = "claude-opus-5"
# Current Claude lineup on the native Anthropic API (aliases, not
# date-suffixed snapshots).
TUPLE_CLAUDE_COMPLETIONS_MODELS: tuple[str, ...] = (
    "claude-fable-5-2",  # most capable, premium tier
    "claude-opus-5-6",  # current Opus-tier flagship
    "claude-sonnet-5-6",  # latest speed/intelligence balance
    "claude-opus-5-5",  # previous Opus-tier flagship
    "claude-sonnet-5-5",  # previous-generation Sonnet
    "claude-haiku-5-5",  # fastest, most cost-effective
    "claude-fable-5-1",  # previous premium tier
    "claude-fable-5",  # older premium tier
    "claude-opus-5",  # older Opus (default)
    "claude-sonnet-5",  # older Sonnet
    "claude-opus-4-8",  # older Opus
    "claude-opus-4-7",  # previous-generation Opus
    "claude-opus-4-6",  # older Opus
    "claude-sonnet-4-6",  # older Sonnet
    "claude-haiku-4-5",  # previous-generation Haiku
)

DEFAULT_GEMINI_COMPLETIONS_MODEL: str = "gemini-3.8-flash"
# Context window and status label per model. Prices and lifecycle live in the
# pricing registry.
GEMINI_MODEL_SPECS: dict[str, dict[str, Any]] = {
    # Gemini 4 (GA Oct-Nov 2026): Carbon is the top reasoning tier, Neon the
    # faster reasoning tier, Hydrogen the Flash-equivalent. One 1,048,576
    # token window is shared by input and output (models.list 2026-12-14).
    "gemini-4-carbon": {"max_context_tokens": 1_048_576, "status": "Latest Stable"},
    "gemini-4-neon": {"max_context_tokens": 1_048_576, "status": "Latest Stable"},
    # Requests for Argon route to Carbon from 2026-12-15.
    "gemini-4-argon": {"max_context_tokens": 1_048_576, "status": "Deprecated"},
    "gemini-4-hydrogen": {
        "max_context_tokens": 1_048_576,
        "status": "Latest Stable",
    },
    # Gemini 3.x generation; token limits confirmed via the models.get API
    # 2026-08-03 and 2026-09-25: 1,048,576 in / 65,536 out.
    "gemini-3.8-flash": {"max_context_tokens": 1_048_576, "status": "Stable"},
    "gemini-3.7-flash": {"max_context_tokens": 1_048_576, "status": "Deprecated"},
    "gemini-3.6-flash": {"max_context_tokens": 1_048_576, "status": "Stable"},
    # Requests for 3.5 Flash route to 3.6 Flash.
    "gemini-3.5-flash": {"max_context_tokens": 1_048_576, "status": "Deprecated"},
    "gemini-3.5-flash-lite": {
        "max_context_tokens": 1_048_576,
        "status": "Latest Stable",
    },
    "gemini-3.1-flash-lite": {
        "max_context_tokens": 1_048_576,
        "status": "Deprecated",
    },
    # Latest pro tier is preview-only on the Gemini API as of 2026-08.
    "gemini-3.1-pro-preview": {"max_context_tokens": 1_048_576, "status": "Preview"},
    # Previous stable generation
    # Since 2026-12-01, 3.8 Flash answers for 2.5 Pro and 3.5 Flash-Lite for
    # 2.5 Flash.
    "gemini-2.5-pro": {"max_context_tokens": 1_048_576, "status": "Deprecated"},
    "gemini-2.5-flash": {"max_context_tokens": 1_048_576, "status": "Deprecated"},
    "gemini-2.5-flash-lite": {
        "max_context_tokens": 1_048_576,
        "status": "Stable",
    },
    # The 2.0 family and gemini-1.5-*-002 were removed: all are retired by
    # Google. models.list stopped naming the 2.0 models and generateContent
    # answers 404 for each (probed 2026-08-26), matching the 1.5 pair. This
    # list is also the fallback served when the live catalog cannot be
    # reached, so a dead entry here would be advertised as callable on
    # exactly the degraded path that cannot check it. The pricing registry
    # keeps RETIRED lifecycle entries so a request for them fails fast with a
    # clear error naming the replacement.
}

DEFAULT_BEDROCK_COMPLETIONS_MODEL: str = "amazon.nova-lite-v1:0"
# Verified against the Bedrock model cards on 2026-12-14.
TUPLE_BEDROCK_COMPLETIONS_MODELS: tuple[str, ...] = (
    "us.amazon.ergo-1.0",
    "global.amazon.ergo-1.0",
    "us.amazon.nova-2-lite-v1:0",
    "amazon.nova-micro-v1:0",
    "amazon.nova-lite-v1:0",
    "amazon.nova-pro-v1:0",
    "us.anthropic.claude-fable-5-2",
    "us.anthropic.claude-fable-5-1",
    "us.anthropic.claude-opus-5-6",
    "us.anthropic.claude-sonnet-5-6",
    "us.anthropic.claude-opus-5-5",
    "us.anthropic.claude-sonnet-5-5",
    "us.anthropic.claude-haiku-5-5",
    "us.anthropic.claude-opus-5",
    "us.anthropic.claude-sonnet-5",
    # Open-weight models hosted by AWS (text only). Qwen3 235B is
    # served in us-east-2 and us-west-2, not us-east-1.
    "deepseek.v3.2",
    "us.deepseek.r1-v1:0",  # shuts down 2027-03-30
    "qwen.qwen3-next-80b-a3b",
    "qwen.qwen3-235b-a22b-2507-v1:0",
    "qwen.qwen3-coder-next",
    "qwen.qwen3-32b-v1:0",
    # AWS limits GLM 5.3 and 5.4 to eligible accounts.
    "us.zai.glm-5.4",
    "global.zai.glm-5.4",
    "us.zai.glm-5.3",
    "global.zai.glm-5.3",
    "zai.glm-5",
    "zai.glm-4.7",
    "zai.glm-4.7-flash",
)
# Models AWS lists as supporting native structured outputs
# (Converse outputConfig.textFormat), matched as substrings; see
# https://docs.aws.amazon.com/bedrock/latest/userguide/structured-output.html
TUPLE_BEDROCK_STRUCTURED_OUTPUT_MODEL_MARKERS: tuple[str, ...] = (
    "claude-haiku-4-5",
    "claude-sonnet-4-5",
    "claude-opus-4-5",
    "claude-opus-4-6",
    "claude-opus-5",  # also matches opus-5-5 and 5-6
    "claude-sonnet-5",  # also matches sonnet-5-5 and 5-6
    "claude-haiku-5",  # matches haiku-5-5
    "claude-fable-5",  # also matches fable-5-1 and 5-2
    "deepseek.v3",
    "qwen.qwen3",
    "zai.glm",
    "amazon.ergo",
)

# ── Classification APIs ─────────────────────────────────────────────────────

DECISIONS_DEFAULT_MODEL: str = "gpt-6-luna"
# Models OpenAI's Decisions API serves. Public beta: one model so far.
FROZENSET_DECISIONS_MODELS: frozenset[str] = frozenset({DECISIONS_DEFAULT_MODEL})
# Registry key prefix: Decisions bills input only, at its own rate, so it is
# priced apart from the same model's chat rates.
DECISIONS_PRICING_MODEL_PREFIX: str = "decisions/"

GEMINI_DECISIONS_DEFAULT_MODEL: str = "gemini-decision-1"
# Models Google's Decisions API serves. One so far.
FROZENSET_GEMINI_DECISIONS_MODELS: frozenset[str] = frozenset(
    {GEMINI_DECISIONS_DEFAULT_MODEL}
)

JEV_DEFAULT_MODEL: str = "jev-latest"
# Models TypeSafe lists as current (docs.typesafe.ai/models), plus aliases.
TUPLE_JEV_MODELS: tuple[str, ...] = (
    "jev-latest",
    "jev-1.14.0",
    "jev-1.13.0",
)

# ── Embeddings ──────────────────────────────────────────────────────────────

DEFAULT_OPENAI_EMBEDDINGS_MODEL: str = "text-embedding-3-small"
TUPLE_OPENAI_EMBEDDINGS_MODELS: tuple[str, ...] = (
    "text-embedding-ada-002",
    "text-embedding-3-small",
    "text-embedding-3-large",
)

DEFAULT_GOOGLE_EMBEDDINGS_MODEL: str = "gemini-embedding-001"
TUPLE_GOOGLE_EMBEDDINGS_MODELS: tuple[str, ...] = (
    "gemini-embedding-001",
    "gemini-embedding-2",
)

DEFAULT_TITAN_EMBEDDINGS_MODEL: str = "amazon.titan-embed-text-v2:0"
TUPLE_TITAN_EMBEDDINGS_MODELS: tuple[str, ...] = (
    "amazon.titan-embed-text-v2:0",
    "amazon.titan-embed-text-v1",
)

DEFAULT_VOYAGE_EMBEDDINGS_MODEL: str = "voyage-3"
# Default output dimensions per model.
DICT_VOYAGE_MODEL_DIMENSIONS: dict[str, int] = {
    "voyage-4-large": 1024,
    "voyage-4": 1024,
    "voyage-4-lite": 1024,
    "voyage-code-4": 1024,
    "voyage-3.5": 1024,
    "voyage-3.5-lite": 1024,
    "voyage-3-lite": 512,
    "voyage-3": 1024,
    "voyage-3-large": 1024,
    "voyage-code-3": 1024,
    "voyage-finance-2": 1024,
    "voyage-law-2": 1024,
}

# ── Images ──────────────────────────────────────────────────────────────────

DEFAULT_OPENAI_IMAGES_MODEL: str = "gpt-image-2.5-sunburst"
# Verified against the live models.list catalog on 2026-11-15; the dall-e
# models and gpt-image-1 are no longer served.
TUPLE_OPENAI_IMAGES_MODELS: tuple[str, ...] = (
    "gpt-image-2.6-sunburst",
    "gpt-image-2.6-flare",
    "gpt-image-2.5-sunburst",
    "gpt-image-2.5-flare",
    "gpt-image-2",  # shuts down 2027-02-10
)

DEFAULT_GOOGLE_IMAGES_MODEL: str = "gemini-nano-banana-2.1"
# Verified against the live models.list catalog on 2026-12-14.
TUPLE_GOOGLE_IMAGES_MODELS: tuple[str, ...] = (
    "gemini-nano-banana-3",  # Nano Banana 3
    "gemini-nano-banana-2.1",  # Nano Banana 2.1
    "gemini-3.1-flash-image",  # Nano Banana 2 (deprecated)
    "gemini-3.1-flash-lite-image",  # Nano Banana 2 Lite
    "gemini-3-pro-image",  # Nano Banana Pro
    "gemini-2.5-flash-image",  # shuts down 2027-03-15
)

DEFAULT_NOVA_CANVAS_MODEL: str = "amazon.nova-canvas-v1:0"

# ── Videos ──────────────────────────────────────────────────────────────────

DEFAULT_OPENAI_VIDEOS_MODEL: str = "sora-2"
# Both retired 2026-09-24, when OpenAI shut the Videos API down.
TUPLE_OPENAI_VIDEOS_MODELS: tuple[str, ...] = ("sora-2", "sora-2-pro")

DEFAULT_GOOGLE_VIDEOS_MODEL: str = "gemini-omni-1.2-flash"
TUPLE_GOOGLE_VIDEOS_MODELS: tuple[str, ...] = (
    "gemini-omni-1.2-flash",
    "veo-3.1-generate-001",
    "veo-3.1-fast-generate-001",
    "veo-3.1-lite-generate-001",
)

DEFAULT_NOVA_REEL_MODEL: str = "amazon.nova-reel-v1:1"

# ── Text to speech ──────────────────────────────────────────────────────────

DEFAULT_OPENAI_TTS_MODEL: str = "gpt-realtime-2.1-mini"
TUPLE_OPENAI_TTS_MODELS: tuple[str, ...] = (
    "gpt-realtime-2.1-mini",
    "gpt-realtime-2.1",
    "tts-1-hd",
    "tts-1",
    "gpt-4o-mini-tts",
)

DEFAULT_GOOGLE_TTS_MODEL: str = "gemini-3.8-flash-tts"
TUPLE_GOOGLE_TTS_MODELS: tuple[str, ...] = (
    "gemini-3.8-flash-tts",
    "gemini-3.8-flash-lite-tts",
    "gemini-2.5-pro-tts",
    "gemini-2.5-flash-tts",
    "gemini-3.1-flash-tts-preview",
)

# The models stream_audio_chunks() works with. Each engine's capabilities and
# the model catalog both read this.
FROZENSET_AUDIO_CHUNK_TTS_MODELS: frozenset[str] = frozenset(
    {"gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts"}
)

# How many speakers dialogue_to_voice() takes on each model. A model not named
# here reads with one voice. Read like the set above.
DICT_TTS_MAX_SPEAKERS: dict[str, int] = {
    "gemini-3.8-flash-tts": 2,
    "gemini-3.8-flash-lite-tts": 2,
}

DEFAULT_ELEVENLABS_TTS_MODEL: str = "eleven_multilingual_v2"
TUPLE_ELEVENLABS_TTS_MODELS: tuple[str, ...] = (
    "eleven_multilingual_v2",
    "eleven_v3",
    "eleven_flash_v2_5",
)

# Azure selects a voice family, not a model id.
DEFAULT_AZURE_TTS_MODEL: str = "neural"
TUPLE_AZURE_TTS_MODELS: tuple[str, ...] = (
    "neural",
    "neural_hd",
    "openai_neural",
    "openai_hd",
)

# ── Speech to text ──────────────────────────────────────────────────────────

DEFAULT_OPENAI_STT_MODEL: str = "gpt-transcribe"
DEFAULT_GEMINI_STT_MODEL: str = "gemini-3.5-flash-lite"
# Google Cloud Speech-to-Text, used with a service account.
GOOGLE_CLOUD_STT_MODEL: str = "cloud-speech-to-text"
# ElevenLabs marks scribe_v1 deprecated and names scribe_v2 as its replacement.
DEFAULT_ELEVENLABS_STT_MODEL: str = "scribe_v2"

# ── Speech to speech ────────────────────────────────────────────────────────

DEFAULT_OPENAI_REALTIME_MODEL: str = "gpt-realtime-2.1"
TUPLE_OPENAI_REALTIME_MODELS: tuple[str, ...] = (
    "gpt-realtime-2.1",
    "gpt-realtime-2.1-mini",
    "gpt-realtime-2",
    "gpt-realtime-1.5",
    "gpt-realtime",
)

DEFAULT_NOVA_SONIC_MODEL: str = "amazon.nova-2-5-sonic"
TUPLE_NOVA_SONIC_MODELS: tuple[str, ...] = (
    "amazon.nova-2-5-sonic",
    "amazon.nova-2-sonic-v1:0",
)
