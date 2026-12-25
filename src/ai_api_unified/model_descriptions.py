# model_descriptions.py

"""
What each model is for, in a sentence or two a person can read.

A published description is quoted from the page it links to: the words are the
provider's, with Markdown removed, and may be an excerpt. Nothing is reworded,
so a claim such as "most capable" is the provider's own and may be older than
its newest model. `scripts/check_model_descriptions.py` reads every page again
and reports each quote that is no longer there.

A model with nothing usable published is named in
FROZENSET_MODELS_WITHOUT_PUBLISHED_DESCRIPTION, and the catalog describes it by
what its capability does. A line that only repeats the model's name or status
counts as nothing usable. tests/test_model_catalog.py fails when a model is in
neither place, or in both.

Data only, with no provider SDK import, like engine_models.py.
"""

from __future__ import annotations

from datetime import date
from typing import NamedTuple

from .pricing.pricing_registry import (
    PROVIDER_ANTHROPIC,
    PROVIDER_BEDROCK,
    PROVIDER_ELEVENLABS,
    PROVIDER_GOOGLE,
    PROVIDER_OPENAI,
    PROVIDER_TYPESAFE,
    PROVIDER_VOYAGE,
)

# Providers with engines but no entry in the pricing registry.
PROVIDER_AZURE: str = "azure"

# The day every quote below was last found on its page. Change it only after
# scripts/check_model_descriptions.py passes.
DATE_DESCRIPTIONS_CHECKED: date = date(2026, 12, 25)

_URL_OPENAI_MODEL: str = "https://developers.openai.com/api/docs/models/"
_URL_CLAUDE_MODELS: str = "https://platform.claude.com/docs/en/models/overview"
_URL_GEMINI_MODELS: str = "https://ai.google.dev/gemini-api/docs/models"
# Google Cloud's page for the three Veo 3.1 models that are still served.
_URL_VEO_3_1: str = (
    "https://docs.cloud.google.com/gemini/platform/models/veo/3-1-generate"
)
_URL_BEDROCK_CARDS: str = (
    "https://docs.aws.amazon.com/bedrock/latest/userguide/model-cards-"
)
_URL_ELEVENLABS_MODELS: str = "https://elevenlabs.io/docs/overview/models"
_URL_VOYAGE_MODELS: str = "https://docs.voyageai.com/docs/embeddings"
_URL_JEV: str = "https://docs.typesafe.ai/concepts/system-one"
_URL_AZURE_SPEECH: str = (
    "https://learn.microsoft.com/en-us/azure/ai-services/speech-service/"
)

# Bedrock serves one model under several region prefixes.
_TUPLE_BEDROCK_REGION_PREFIXES: tuple[str, ...] = ("us.", "global.")


class PublishedDescription(NamedTuple):
    """A provider's description and the page it is quoted from."""

    text: str
    url: str


# ── OpenAI: each model has its own page ─────────────────────────────────────

_DICT_OPENAI: dict[str, str] = {
    "gpt-6.3-astra": "Our flagship model for your hardest projects",
    "gpt-6.2-astra": (
        "A reasoning model for coding, computer use, and document editing."
    ),
    "gpt-6.2-sol": (
        "Our go-to model for everyday work, from coding to powering agents at " "scale."
    ),
    "gpt-6.1-sol": "Near-Astra performance for complex work at a lower cost.",
    "gpt-6.1-terra": (
        "A fast, efficient model for visual reasoning, precise computer use, and "
        "clear, natural writing."
    ),
    "gpt-6-astra": "A reasoning model for complex coding and professional work.",
    "gpt-6-sol": "Built to power complex coding and agentic workflows.",
    "gpt-6-luna": "Our most efficient model for focused, high-volume tasks.",
    "gpt-5.6-sol": "GPT-5.6 flagship model for complex professional work",
    "gpt-5.6-terra": "GPT-5.6 model that balances intelligence and cost",
    "gpt-5.6-luna": "GPT-5.6 model optimized for cost-sensitive workloads",
    "gpt-5.5": "A new class of intelligence for coding and professional work.",
    "gpt-5.4": "A more affordable model for coding and professional work.",
    "gpt-5.4-mini": (
        "Our strongest mini model yet for coding, computer use, and subagents"
    ),
    "gpt-5.4-nano": "Our cheapest GPT-5.4-class model for simple high-volume tasks",
    "gpt-5.3-codex": "The most capable agentic coding model to date.",
    "gpt-5.2": (
        "Previous flagship model for professional work with configurable "
        "reasoning effort"
    ),
    "gpt-5.1": (
        "The best model for coding and agentic tasks with configurable reasoning "
        "effort"
    ),
    "gpt-5.1-codex-max": (
        "A version of GPT-5.1-Codex optimized for long running tasks."
    ),
    "gpt-5": (
        "Previous intelligent reasoning model for coding and agentic tasks with "
        "configurable reasoning effort"
    ),
    "gpt-5-mini": (
        "Strong intelligence for cost sensitive, low latency, high volume workloads"
    ),
    "gpt-5-nano": "Fastest, most cost-efficient version of GPT-5",
    "gpt-4.1": "Smartest non-reasoning model",
    "gpt-4.1-mini": "Smaller, faster version of GPT-4.1",
    "gpt-4.1-nano": "Fastest, most cost-efficient version of GPT-4.1",
    "gpt-4o": "Fast, intelligent, flexible GPT model",
    "gpt-4o-mini": "Fast, affordable small model for focused tasks",
    "o4-mini": "Fast, cost-efficient reasoning model, succeeded by GPT-5 mini",
    "text-embedding-3-large": (
        "text-embedding-3-large is our most capable embedding model for both "
        "english and non-english tasks."
    ),
    "text-embedding-3-small": (
        "text-embedding-3-small is our improved, more performant version of our "
        "ada embedding model."
    ),
    "text-embedding-ada-002": "Older embedding model",
    "gpt-image-2.6-sunburst": "Image generation and editing for detailed visual work",
    "gpt-image-2.6-flare": "Image generation and editing for fast iteration",
    "gpt-image-2.5-sunburst": (
        "Our most capable model for image generation and editing"
    ),
    "gpt-image-2.5-flare": "Fast, high-quality everyday image generation",
    "gpt-image-2": "State-of-the-art image generation model",
    "sora-2": "Flagship video generation with synced audio",
    "sora-2-pro": "Most advanced synced-audio video generation",
    "gpt-realtime-2.1": (
        "It supports speech-to-speech interactions with configurable reasoning "
        "effort, instruction following, and tool use for complex voice-agent "
        "workflows."
    ),
    "gpt-realtime-2.1-mini": (
        "GPT-Realtime-2.1 mini is a distilled reasoning model for faster, "
        "lower-cost realtime voice interactions."
    ),
    "gpt-realtime-2": (
        "GPT-Realtime-2 supports speech-to-speech interactions with configurable "
        "reasoning effort, stronger instruction following, and more reliable tool "
        "use for complex voice-agent workflows."
    ),
    "gpt-realtime-1.5": (
        "GPT-Realtime-1.5 is our flagship audio model for voice agents and "
        "customer support."
    ),
    "gpt-realtime": (
        "This is our first general-availability realtime model, capable of "
        "responding to audio and text inputs in realtime over WebRTC, WebSocket, "
        "or SIP connections."
    ),
    "gpt-transcribe": (
        "High-accuracy speech-to-text model for file and Realtime input "
        "transcription"
    ),
    "gpt-4o-mini-tts": (
        "GPT-4o mini TTS is a text-to-speech model built on GPT-4o mini, a fast "
        "and powerful language model."
    ),
    "tts-1": "Text-to-speech model optimized for speed",
    "tts-1-hd": "Text-to-speech model optimized for quality",
}

# ── Anthropic ───────────────────────────────────────────────────────────────

_DICT_CLAUDE: dict[str, str] = {
    "claude-fable-5-2": "For demanding reasoning and long-horizon agentic work",
    "claude-opus-5-6": "For long-running agentic coding and knowledge work",
    "claude-sonnet-5-6": "The best combination of speed and intelligence",
    "claude-haiku-5-5": (
        "For high-volume, latency-sensitive tasks such as classification, "
        "extraction, and routing"
    ),
}

# Anthropic describes only its current models. AWS still describes the older
# ones, so their quotes come from its page on the Claude API too.
_DICT_BEDROCK_CLAUDE_OLDER: dict[str, str] = {
    "claude-fable-5-1": (
        "Claude Fable 5.1 is Anthropic's frontier model for ambitious coding, "
        "long-horizon agents, and enterprise knowledge work."
    ),
    "claude-fable-5": (
        "Claude Fable 5 is Anthropic's next-generation model for complex "
        "knowledge work and coding, capable of sustained autonomous operation "
        "across multi-day tasks."
    ),
    "claude-opus-5-5": (
        "Claude Opus 5.5 is Anthropic's most capable Opus model. Better at coding, "
        "knowledge work, and long-running tasks. It's easier to collaborate with "
        "and more cost efficient than ever."
    ),
    "claude-opus-5": (
        "Claude Opus 5 is Anthropic's most advanced Opus model, powering "
        "long-running agents while delivering improvements in coding and "
        "professional work."
    ),
    "claude-opus-4-8": (
        "Claude Opus 4.8 is an Anthropic Opus model optimized for coding, agents, "
        "and deeper reasoning in enterprise workflows."
    ),
    "claude-opus-4-7": (
        "Claude Opus 4.7 is an Anthropic Opus model built for coding, enterprise "
        "workflows, and long-running agentic tasks."
    ),
    "claude-opus-4-6": (
        "Claude Opus 4.6 is Anthropic's flagship model that plans more carefully, "
        "sustains agentic tasks longer, and operates reliably in massive codebases."
    ),
    "claude-opus-4-5": (
        "Claude Opus 4.5 is Anthropic's model for coding, agents, and computer use "
        "with improvements for spreadsheets and long-running chats."
    ),
    "claude-opus-4-5-20251101": (
        "Claude Opus 4.5 is Anthropic's model for coding, agents, and computer use "
        "with improvements for spreadsheets and long-running chats."
    ),
    "claude-opus-4-1": (
        "Claude Opus 4.1 is an upgrade to Anthropic's model with improved coding, "
        "reasoning, and agentic task capabilities."
    ),
    "claude-sonnet-5-5": (
        "Claude Sonnet 5.5 is a smarter, more efficient Sonnet. It's a clear leap "
        "forward from Sonnet 5 on coding and knowledge work, at a much lower cost "
        "per task."
    ),
    "claude-sonnet-5": (
        "Claude Sonnet 5 is Anthropic's most capable Sonnet model yet, built for "
        "coding, agents, and professional work at scale."
    ),
    "claude-sonnet-4-6": (
        "Claude Sonnet 4.6 is a full upgrade of Anthropic's mid-tier model with "
        "improved coding, computer use, long-context reasoning, and agent planning "
        "with a 1M token context window."
    ),
    "claude-sonnet-4-5": (
        "Claude Sonnet 4.5 is Anthropic's model optimized for agents, coding, and "
        "computer use with significant improvements across all benchmarks."
    ),
    "claude-haiku-4-5": (
        "Claude Haiku 4.5 is Anthropic's lightweight model optimized for speed and "
        "efficiency with strong coding and agent performance."
    ),
}

# ── Bedrock: one page per model maker, ids without a region prefix ──────────

_DICT_BEDROCK_CLAUDE_CURRENT: dict[str, str] = {
    "claude-fable-5-2": (
        "Claude Fable 5.2 is Anthropic's frontier model for technical work, "
        "setting a new bar in coding, finance, and the sciences."
    ),
    "claude-opus-5-6": (
        "Claude Opus 5.6 is Anthropic's most intelligent Opus model for complex "
        "coding and professional work. It can work for hours at a time, navigate "
        "large codebases, and create higher-quality visual artifacts."
    ),
    "claude-sonnet-5-6": (
        "Claude Sonnet 5.6 improves on Claude Sonnet 5.5 across coding, agentic, "
        "and professional tasks."
    ),
    "claude-haiku-5-5": (
        "Claude Haiku 5.5 is the fastest and most efficient model in the Claude "
        "5.5 family, built for high-volume, latency-sensitive work."
    ),
}
_TUPLE_BEDROCK_CLAUDE_MODELS: tuple[str, ...] = (
    "claude-fable-5-2",
    "claude-fable-5-1",
    "claude-opus-5-6",
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5-6",
    "claude-sonnet-5-5",
    "claude-sonnet-5",
    "claude-haiku-5-5",
)
_DICT_BEDROCK_AMAZON: dict[str, str] = {
    "amazon.ergo-1.0": (
        "Amazon Ergo-1.0 is Amazon's fast, cost-effective frontier open-weight "
        "reasoning model for software engineering and agentic workflows."
    ),
    "amazon.nova-2-lite-v1:0": (
        "Nova 2 Lite is Amazon's cost-efficient multimodal model for simple "
        "automation, document processing, and customer support across text, "
        "images, and video."
    ),
    "amazon.nova-pro-v1:0": (
        "Nova Pro is Amazon's balanced multimodal model offering strong accuracy, "
        "speed, and cost for a wide range of tasks across text, images, and video."
    ),
    "amazon.nova-lite-v1:0": (
        "Nova Lite is Amazon's low-cost multimodal model that processes text, "
        "images, and video inputs for tasks like document analysis and visual Q&A."
    ),
    "amazon.nova-micro-v1:0": (
        "Nova Micro is Amazon's fastest text-only model, optimized for speed and "
        "low cost in tasks like summarization, translation, and classification."
    ),
    "amazon.nova-2-5-sonic": (
        "Nova 2.5 Sonic is Amazon's latest speech-to-speech foundation model with "
        "improved reasoning, instruction following, and tool calling for "
        "real-time, agentic voice applications."
    ),
    "amazon.nova-2-sonic-v1:0": (
        "Nova 2 Sonic is Amazon's speech-to-speech foundation model for building "
        "natural, real-time voice conversation applications."
    ),
    "amazon.titan-embed-text-v2:0": (
        "Titan Text Embeddings V2 is Amazon's second-generation text embeddings "
        "model with configurable output dimensions and improved accuracy for "
        "retrieval tasks."
    ),
    "amazon.titan-embed-text-v1": (
        "Titan Text Embeddings G1 is Amazon's text embeddings model that converts "
        "text into numerical vector representations for search, personalization, "
        "and clustering."
    ),
    "amazon.nova-canvas-v1:0": (
        "Nova Canvas was Amazon's image generation model. It added an invisible "
        "watermark and content credentials to the images that it generated."
    ),
    "amazon.nova-reel-v1:0": (
        "Nova Reel is Amazon's video generation model that creates short videos "
        "from text and image prompts with camera motion controls."
    ),
    "amazon.nova-reel-v1:1": (
        "Nova Reel is Amazon's video generation model that creates short videos "
        "from text and image prompts with camera motion controls."
    ),
}
_DICT_BEDROCK_DEEPSEEK: dict[str, str] = {
    "deepseek.v3.2": (
        "DeepSeek V3.2 is DeepSeek's mixture-of-experts model with improved "
        "reasoning, coding, and instruction following capabilities."
    ),
    "deepseek.r1-v1:0": (
        "DeepSeek-R1 is DeepSeek's reasoning model that uses chain-of-thought to "
        "solve complex math, coding, and logic problems."
    ),
}
_DICT_BEDROCK_QWEN: dict[str, str] = {
    "qwen.qwen3-coder-next": (
        "Qwen3 Coder Next is Qwen's coding model with improved code generation, "
        "debugging, and software engineering capabilities."
    ),
    "qwen.qwen3-next-80b-a3b": (
        "Qwen3 Next 80B A3B is Qwen's efficient mixture-of-experts model with 80B "
        "total and 3B active parameters for fast, cost-effective inference."
    ),
    "qwen.qwen3-235b-a22b-2507-v1:0": (
        "Qwen3 235B A22B is Qwen's 235-billion parameter mixture-of-experts model "
        "with 22 billion active parameters, supporting text and code generation "
        "with a 128K context window."
    ),
    "qwen.qwen3-32b-v1:0": (
        "Qwen3 32B is Qwen's 32-billion parameter dense model with hybrid thinking "
        "modes for both fast responses and deep reasoning."
    ),
}
_DICT_BEDROCK_ZAI: dict[str, str] = {
    "zai.glm-5.4": (
        "GLM 5.4 is Z.AI's first Loop Transformer model, reasoning at a "
        "750B-parameter scale with a 1M-token context window and selectable Low, "
        "High, and Max reasoning settings."
    ),
    "zai.glm-5.3": (
        "GLM 5.3 is Z.AI's flagship open weight model for agentic coding and "
        "long-horizon engineering work, with a 1M-token context window and "
        "selectable reasoning effort levels."
    ),
    "zai.glm-5": (
        "GLM 5 is Z.AI's frontier-class general-purpose model with 744B parameters "
        "and 40B active, optimized for complex systems engineering and "
        "long-horizon agentic tasks."
    ),
    "zai.glm-4.7": (
        "GLM 4.7 is Z.AI's large language model with strong multilingual "
        "capabilities and solid performance on reasoning, coding, and knowledge "
        "benchmarks."
    ),
    "zai.glm-4.7-flash": (
        "GLM 4.7 Flash is Z.AI's lightweight model optimized for fast inference "
        "and low-latency tasks while maintaining strong general capabilities."
    ),
}

# ── Google: the overview page, or a model's own page ────────────────────────

_DICT_GEMINI_OVERVIEW: dict[str, str] = {
    "gemini-4-carbon": (
        "Our strongest reasoning model for complex software engineering, "
        "multimodal knowledge work, science, and cybersecurity defense."
    ),
    "gemini-4-neon": (
        "Frontier-level intelligence with fast task completion across complex "
        "software engineering, knowledge work, and science workflows."
    ),
    "gemini-3.8-flash": (
        "Our previous-generation Flash model for software engineering, autonomous "
        "agents, and complex enterprise workflows."
    ),
    "gemini-3.6-flash": (
        "Our previous-generation Flash model, balancing speed and multimodal "
        "capabilities across general agentic and everyday tasks."
    ),
    "gemini-3.5-flash-lite": (
        "Our fastest, most cost-effective 3.5 model for high-throughput execution."
    ),
    "gemini-3.1-flash-lite": (
        "Frontier-class performance rivaling larger models at a fraction of the "
        "cost."
    ),
    "gemini-nano-banana-3": (
        "Image generation and editing model with native alpha transparency, layer "
        "decomposition, and object segmentation across 1K, 2K, 4K, and 8K "
        "resolutions."
    ),
    "gemini-nano-banana-2.1": (
        "High-efficiency image generation and editing model with improved visual "
        "quality, typography, and multi-turn consistency."
    ),
    "gemini-3.1-flash-image": (
        "Powerful, high-efficiency image generation and editing, optimized for "
        "speed and high-volume use cases."
    ),
    "gemini-3.1-flash-image-preview": (
        "Powerful, high-efficiency image generation and editing, optimized for "
        "speed and high-volume use cases."
    ),
    "gemini-3.1-flash-lite-image": (
        "Ultra-low latency and cost-effective image generation and editing, "
        "designed for high-volume interactive use cases."
    ),
    "gemini-3.8-flash-tts": (
        "Flagship creative text-to-speech model for studio-grade voice fidelity, "
        "expressive acting, Voice design, and Voice replication."
    ),
    "gemini-3.8-flash-lite-tts": (
        "Fast, cost-efficient text-to-speech model for high-volume production, "
        "real-time voice agent cascades, and Voice replication."
    ),
}
_STR_NANO_BANANA_PRO: str = (
    "Nano Banana Pro is a sophisticated reasoning-driven engine for "
    "professional-grade image editing and generation, offering studio-quality "
    "precision and advanced creative control."
)
_STR_VEO_3_1: str = (
    "A state-of-the-art cinematic engine designed for high-end creative "
    "storytelling and experimental video production. Veo 3.1 is best for "
    "professional-grade 4K output, natively synchronized audio generation, and "
    "complex camera movements that require the highest level of temporal "
    "consistency and artistic control."
)
_STR_VEO_3_1_LITE: str = (
    "Veo 3.1 Lite Preview is a high-efficiency, developer-first video model "
    "providing high-fidelity video generation, editing, and cinematic control."
)
# Model id -> (page name, quote). A model on Google Cloud can have its page
# under its older Gemini API name.
_DICT_GEMINI_PAGES: dict[str, tuple[str, str]] = {
    "gemini-4-hydrogen": (
        "gemini-4-hydrogen",
        "Gemini Hydrogen (gemini-4-hydrogen) brings cutting-edge intelligence to "
        "everyone, with speed and efficiency for everyday coding and agentic "
        "workflows, featuring a unified 1M-token context window and long decode up "
        "to 1M tokens.",
    ),
    "gemini-4-argon": (
        "gemini-4-argon",
        "Gemini 4 Argon (gemini-4-argon) is a deprecated Gemini 4 frontier "
        "reasoning model.",
    ),
    "gemini-3.7-flash": (
        "gemini-3.7-flash",
        "Gemini 3.7 Flash is a previous-generation model in the Gemini 3 series of "
        "natively multimodal reasoning models, now replaced by Gemini 3.8 Flash.",
    ),
    "gemini-3.5-flash": (
        "gemini-3.5-flash",
        "Gemini 3.5 Flash is a deprecated earlier-generation Flash model that "
        "provided sustained frontier-level intelligence optimized for real-world "
        "tasks at a higher speed and lower cost.",
    ),
    "gemini-3.1-pro-preview": (
        "gemini-3.1-pro-preview",
        "It's optimized for software engineering behavior and usability, as well "
        "as agentic workflows requiring precise tool usage and reliable multi-step "
        "execution across real-world domains.",
    ),
    "gemini-2.5-pro": (
        "gemini-2.5-pro",
        "Gemini 2.5 Pro is a deprecated earlier-generation thinking model that "
        "reasoned over complex problems in code, math, and STEM.",
    ),
    "gemini-2.5-flash": (
        "gemini-2.5-flash",
        "Gemini 2.5 Flash is a deprecated earlier-generation Flash model that "
        "offered well-rounded price-performance for large-scale processing, "
        "low-latency and high-volume tasks with thinking, and agentic use cases.",
    ),
    "gemini-2.5-flash-lite": (
        "gemini-2.5-flash-lite",
        "Our most cost-efficient multimodal model, offering the fastest "
        "performance for high-frequency, lightweight tasks.",
    ),
    "gemini-decision-1": (
        "gemini-decision-1",
        "Use Gemini Decision 1 for request routing, policy checks across many "
        "rules at once, candidate scoring against a rubric, tool selection, and "
        "low-latency classification over live media streams.",
    ),
    "gemini-embedding-2": (
        "gemini-embedding-2",
        "Our first multimodal embedding model, providing efficient numerical "
        "mapping of text, images, video, audio, and PDFs into a single unified "
        "embedding space.",
    ),
    "gemini-embedding-001": (
        "gemini-embedding-001",
        "The Gemini Embedding model is best for semantic search, document "
        "retrieval, and recommendation systems that require fast, scalable "
        "similarity calculations across large datasets.",
    ),
    "gemini-3-pro-image": ("gemini-3-pro-image", _STR_NANO_BANANA_PRO),
    "gemini-3-pro-image-preview": ("gemini-3-pro-image", _STR_NANO_BANANA_PRO),
    "gemini-2.5-flash-image": (
        "gemini-2.5-flash-image",
        "Our best engine for high-velocity visual creation, offering "
        "state-of-the-art speed and efficiency.",
    ),
    "gemini-omni-1.2-flash": (
        "gemini-omni-1.2-flash",
        "Gemini Omni Flash is a high-performance model for fast, conversational "
        "video generation and editing.",
    ),
    # The preview pages open with a shutdown notice, so only the retired
    # previews link to them. The active Veo models link to _URL_VEO_3_1.
    "veo-3.1-generate-preview": ("veo-3.1-generate-preview", _STR_VEO_3_1),
    "veo-3.1-lite-generate-preview": (
        "veo-3.1-lite-generate-preview",
        _STR_VEO_3_1_LITE,
    ),
    "gemini-3.1-flash-tts-preview": (
        "gemini-3.1-flash-tts-preview",
        "The Gemini 3.1 Flash TTS Preview model provides powerful, low-latency "
        "speech generation with natural outputs, steerable prompts, and expressive "
        "audio tags for precise narration control.",
    ),
    "gemini-2.5-pro-tts": (
        "gemini-2.5-pro-preview-tts",
        "Our premium engine for studio-quality speech synthesis, offering "
        "high-fidelity and sophisticated audio generation. Gemini 2.5 Pro TTS is "
        "best for long-form content, professional narrations, and complex creative "
        "workflows that require the highest level of vocal clarity and natural "
        "prosody.",
    ),
    "gemini-2.5-flash-tts": (
        "gemini-2.5-flash-preview-tts",
        "Our fastest engine for high-fidelity speech synthesis, offering "
        "low-latency and cost-efficient audio generation. Gemini 2.5 Flash TTS is "
        "best for real-time assistants, high-volume narration, and conversational "
        "use cases that require fine-grained control over voice style and pacing.",
    ),
}

# ── Voice, embeddings, and classification providers ─────────────────────────

_DICT_ELEVENLABS: dict[str, str] = {
    "eleven_v3": "Our emotionally rich, expressive speech synthesis model",
    "eleven_multilingual_v2": "Lifelike, consistent quality speech synthesis model",
    "eleven_flash_v2_5": "Our fast, affordable speech synthesis model",
    "scribe_v2": (
        "It is designed for accurate transcription across 90+ languages. It "
        "provides precise word-level timestamps and advanced features like speaker "
        "diarization and dynamic audio tagging."
    ),
    "scribe_v1": "First generation speech recognition (outclassed by v2 models)",
}
_DICT_VOYAGE: dict[str, str] = {
    "voyage-4-large": (
        "The best general-purpose and multilingual retrieval quality. All "
        "embeddings created with the 4 series are compatible with each other."
    ),
    "voyage-4": (
        "Optimized for general-purpose and multilingual retrieval quality. All "
        "embeddings created with the 4 series are compatible with each other."
    ),
    "voyage-4-lite": (
        "Optimized for latency and cost. All embeddings created with the 4 series "
        "are compatible with each other."
    ),
    "voyage-code-4": "Optimized for code retrieval and coding agent use cases.",
    "voyage-code-3": "Optimized for code retrieval.",
    "voyage-finance-2": "Optimized for finance retrieval and RAG.",
    "voyage-law-2": (
        "Optimized for legal retrieval and RAG. Also improved performance across "
        "all domains."
    ),
    "voyage-3-large": (
        "Previous generation of text embeddings for general-purpose and "
        "multilingual retrieval quality."
    ),
    "voyage-3.5": (
        "Previous generation of text embeddings optimized for general-purpose and "
        "multilingual retrieval quality."
    ),
    "voyage-3.5-lite": (
        "Previous generation of text embeddings optimized for latency and cost."
    ),
    "voyage-3": "Optimized for general-purpose and multilingual retrieval quality.",
    "voyage-3-lite": "Optimized for latency and cost.",
}
_STR_JEV: str = (
    "System One models make fast, structured decisions for software. Jev is "
    "TypeSafe's flagship model and the first System One model."
)
# Model id -> (page name, quote).
_DICT_AZURE_SPEECH: dict[str, tuple[str, str]] = {
    "neural": (
        "text-to-speech",
        "High-quality neural voices available out of the box in 100+ languages and "
        "locales",
    ),
    "neural_hd": (
        "high-definition-voices",
        "Professional quality, accurate pronunciation, multi-talker support",
    ),
    "openai_neural": (
        "openai-voices",
        "Optimized for real-time use cases with the lowest latency, but lower "
        "quality than NeuralHD.",
    ),
    "openai_hd": ("openai-voices", "Optimized for quality."),
}

# (provider, model id) -> quote and page. Bedrock ids carry no region prefix.
DICT_PUBLISHED_DESCRIPTIONS: dict[tuple[str, str], PublishedDescription] = {
    **{
        (PROVIDER_OPENAI, str_model): PublishedDescription(
            str_text, f"{_URL_OPENAI_MODEL}{str_model}"
        )
        for str_model, str_text in _DICT_OPENAI.items()
    },
    **{
        (PROVIDER_ANTHROPIC, str_model): PublishedDescription(
            str_text, _URL_CLAUDE_MODELS
        )
        for str_model, str_text in _DICT_CLAUDE.items()
    },
    **{
        (PROVIDER_ANTHROPIC, str_model): PublishedDescription(
            str_text, f"{_URL_BEDROCK_CARDS}anthropic.html"
        )
        for str_model, str_text in _DICT_BEDROCK_CLAUDE_OLDER.items()
    },
    **{
        (PROVIDER_BEDROCK, f"anthropic.{str_model}"): PublishedDescription(
            {**_DICT_BEDROCK_CLAUDE_OLDER, **_DICT_BEDROCK_CLAUDE_CURRENT}[str_model],
            f"{_URL_BEDROCK_CARDS}anthropic.html",
        )
        for str_model in _TUPLE_BEDROCK_CLAUDE_MODELS
    },
    **{
        (PROVIDER_BEDROCK, str_model): PublishedDescription(
            str_text, f"{_URL_BEDROCK_CARDS}{str_maker}.html"
        )
        for str_maker, dict_texts in (
            ("amazon", _DICT_BEDROCK_AMAZON),
            ("deepseek", _DICT_BEDROCK_DEEPSEEK),
            ("qwen", _DICT_BEDROCK_QWEN),
            ("zai", _DICT_BEDROCK_ZAI),
        )
        for str_model, str_text in dict_texts.items()
    },
    **{
        (PROVIDER_GOOGLE, str_model): PublishedDescription(str_text, _URL_GEMINI_MODELS)
        for str_model, str_text in _DICT_GEMINI_OVERVIEW.items()
    },
    **{
        (PROVIDER_GOOGLE, str_model): PublishedDescription(
            str_text, f"{_URL_GEMINI_MODELS}/{str_page}"
        )
        for str_model, (str_page, str_text) in _DICT_GEMINI_PAGES.items()
    },
    **{
        (PROVIDER_GOOGLE, str_model): PublishedDescription(
            "Veo 3.1 is our latest line of video generation models.", _URL_VEO_3_1
        )
        for str_model in (
            "veo-3.1-generate-001",
            "veo-3.1-fast-generate-001",
            "veo-3.1-lite-generate-001",
        )
    },
    (PROVIDER_GOOGLE, "cloud-speech-to-text"): PublishedDescription(
        "Cloud Speech-to-Text is an API that lets you integrate Google's speech "
        "recognition technologies into your developer applications.",
        "https://docs.cloud.google.com/speech-to-text/docs/overview",
    ),
    **{
        (PROVIDER_ELEVENLABS, str_model): PublishedDescription(
            str_text, _URL_ELEVENLABS_MODELS
        )
        for str_model, str_text in _DICT_ELEVENLABS.items()
    },
    **{
        (PROVIDER_VOYAGE, str_model): PublishedDescription(str_text, _URL_VOYAGE_MODELS)
        for str_model, str_text in _DICT_VOYAGE.items()
    },
    **{
        (PROVIDER_TYPESAFE, str_model): PublishedDescription(_STR_JEV, _URL_JEV)
        for str_model in ("jev-latest", "jev-1.14.0", "jev-1.13.0")
    },
    **{
        (PROVIDER_AZURE, str_model): PublishedDescription(
            str_text, f"{_URL_AZURE_SPEECH}{str_page}"
        )
        for str_model, (str_page, str_text) in _DICT_AZURE_SPEECH.items()
    },
}

# Looked for and not found on 2026-12-25. Look again when one is still active.
FROZENSET_MODELS_WITHOUT_PUBLISHED_DESCRIPTION: frozenset[tuple[str, str]] = frozenset(
    {
        (PROVIDER_ANTHROPIC, "claude-3-7-sonnet-20250219"),
        (PROVIDER_ANTHROPIC, "claude-3-5-haiku-20241022"),
        (PROVIDER_ANTHROPIC, "claude-3-opus-20240229"),
        (PROVIDER_BEDROCK, "us.anthropic.claude-3-5-haiku-20241022-v1:0"),
        (PROVIDER_BEDROCK, "amazon.nova-premier-v1:0"),
        (PROVIDER_BEDROCK, "amazon.nova-sonic-v1:0"),
        (PROVIDER_GOOGLE, "gemini-2.0-flash"),
        (PROVIDER_GOOGLE, "gemini-2.0-flash-001"),
        (PROVIDER_GOOGLE, "gemini-2.0-flash-lite"),
        (PROVIDER_GOOGLE, "gemini-2.0-flash-lite-001"),
        (PROVIDER_GOOGLE, "gemini-1.5-pro-002"),
        (PROVIDER_GOOGLE, "gemini-1.5-flash-002"),
        (PROVIDER_GOOGLE, "imagen-4.0-generate-001"),
        (PROVIDER_GOOGLE, "imagen-4.0-ultra-generate-001"),
        (PROVIDER_GOOGLE, "imagen-4.0-fast-generate-001"),
        (PROVIDER_GOOGLE, "veo-3.1-fast-generate-preview"),
        (PROVIDER_GOOGLE, "veo-3.0-generate-001"),
        (PROVIDER_GOOGLE, "veo-3.0-fast-generate-001"),
        (PROVIDER_GOOGLE, "veo-2.0-generate-001"),
        (PROVIDER_OPENAI, "gpt-image-1.5"),
        (PROVIDER_OPENAI, "gpt-image-1"),
        (PROVIDER_OPENAI, "gpt-image-1-mini"),
        (PROVIDER_OPENAI, "dall-e-3"),
        (PROVIDER_OPENAI, "dall-e-2"),
    }
)


def get_published_description(
    str_provider: str, str_model: str
) -> PublishedDescription | None:
    """
    The quoted description of a model, or None when none is recorded.

    Args:
        str_provider: The catalog's provider name.
        str_model: The model id. A Bedrock region prefix is ignored.
    """
    if str_provider == PROVIDER_BEDROCK:
        # Loop over the region prefixes to find the one this id carries.
        for str_prefix in _TUPLE_BEDROCK_REGION_PREFIXES:
            str_model = str_model.removeprefix(str_prefix)
    # Normal return with the quote and its page, if any.
    return DICT_PUBLISHED_DESCRIPTIONS.get((str_provider, str_model))
