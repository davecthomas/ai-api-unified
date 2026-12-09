"""
Central AiProvider registry for optional dependency-backed engines.

This module stores provider metadata only. It intentionally does not import
optional provider SDK modules or concrete provider classes.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from .ai_provider_exceptions import AiProviderConfigurationError

AI_PROVIDER_CAPABILITY_COMPLETIONS: str = "completions"
AI_PROVIDER_CAPABILITY_EMBEDDINGS: str = "embeddings"
AI_PROVIDER_CAPABILITY_IMAGES: str = "images"
AI_PROVIDER_CAPABILITY_VIDEOS: str = "videos"
AI_PROVIDER_CAPABILITY_VOICE: str = "voice"
AI_PROVIDER_CAPABILITY_CLASSIFICATION: str = "classification"
AI_PROVIDER_CAPABILITY_SPEECH_TO_SPEECH: str = "speech_to_speech"

TypeAiProviderCapability = Literal[
    "completions",
    "embeddings",
    "classification",
    "images",
    "videos",
    "voice",
    "speech_to_speech",
]
TypeAiProviderRegistryKey = tuple[TypeAiProviderCapability, str]


class AiProviderSpec(BaseModel):
    """
    Metadata describing how to load one provider implementation lazily.

    Args:
        str_capability: Capability category for this provider.
        str_engine: Engine selector value used by runtime configuration.
        str_module_path: Python module path used by lazy import.
        str_class_name: Class identifier resolved from imported module.
        str_required_extra: Poetry optional dependency extra required for use.
        str_consumer_install_command: Install command for downstream projects.
        str_local_install_command: Install command for local repository use.
        set_str_dependency_roots: Root module names considered valid dependency
            misses for this provider.
        tuple_min_python: Oldest Python (major, minor) the extra installs its
            SDK on, when newer than the library's own minimum; None otherwise.

    Returns:
        A validated AiProviderSpec instance.
    """

    str_capability: TypeAiProviderCapability
    str_engine: str
    str_module_path: str
    str_class_name: str
    str_required_extra: str
    str_consumer_install_command: str
    str_local_install_command: str
    set_str_dependency_roots: set[str] = Field(default_factory=set)
    tuple_min_python: tuple[int, int] | None = None

    @field_validator("str_engine")
    @classmethod
    def _validate_str_engine(cls, value: str) -> str:
        """
        Normalizes engine identifiers to lowercase for deterministic lookup.

        Args:
            value: Raw engine string configured for this provider entry.

        Returns:
            A trimmed lowercase engine token.
        """
        str_engine_normalized: str = value.strip().lower()
        if not str_engine_normalized:
            raise ValueError("Provider engine must be a non-empty string.")
        # Normal return with normalized engine token.
        return str_engine_normalized


DICT_TUPLE_AI_PROVIDER_REGISTRY: dict[TypeAiProviderRegistryKey, AiProviderSpec] = {
    (
        AI_PROVIDER_CAPABILITY_COMPLETIONS,
        "openai",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_COMPLETIONS,
        str_engine="openai",
        str_module_path=("ai_api_unified.completions.ai_openai_completions"),
        str_class_name="AiOpenAICompletions",
        str_required_extra="openai",
        str_consumer_install_command=("poetry add 'ai-api-unified[openai]'"),
        str_local_install_command='poetry install --extras "openai"',
        set_str_dependency_roots={"openai"},
    ),
    (
        AI_PROVIDER_CAPABILITY_COMPLETIONS,
        "openai-responses",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_COMPLETIONS,
        str_engine="openai-responses",
        str_module_path=("ai_api_unified.completions.ai_openai_responses_completions"),
        str_class_name="AiOpenAIResponsesCompletions",
        str_required_extra="openai",
        str_consumer_install_command=("poetry add 'ai-api-unified[openai]'"),
        str_local_install_command='poetry install --extras "openai"',
        set_str_dependency_roots={"openai"},
    ),
    (
        AI_PROVIDER_CAPABILITY_COMPLETIONS,
        "openai-compatible",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_COMPLETIONS,
        str_engine="openai-compatible",
        str_module_path=("ai_api_unified.completions.ai_openai_compatible_completions"),
        str_class_name="AiOpenAICompatibleCompletions",
        str_required_extra="openai",
        str_consumer_install_command=("poetry add 'ai-api-unified[openai]'"),
        str_local_install_command='poetry install --extras "openai"',
        set_str_dependency_roots={"openai"},
    ),
    (
        AI_PROVIDER_CAPABILITY_COMPLETIONS,
        "azure-openai",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_COMPLETIONS,
        str_engine="azure-openai",
        str_module_path=("ai_api_unified.completions.ai_azure_openai_completions"),
        str_class_name="AiAzureOpenAICompletions",
        # Key auth needs only the OpenAI SDK; the azure_openai extra adds
        # azure-identity for Entra ID.
        str_required_extra="azure_openai",
        str_consumer_install_command=("poetry add 'ai-api-unified[azure_openai]'"),
        str_local_install_command='poetry install --extras "azure_openai"',
        set_str_dependency_roots={"openai"},
    ),
    (
        AI_PROVIDER_CAPABILITY_COMPLETIONS,
        "google-gemini",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_COMPLETIONS,
        str_engine="google-gemini",
        str_module_path=("ai_api_unified.completions.ai_google_gemini_completions"),
        str_class_name="GoogleGeminiCompletions",
        str_required_extra="google_gemini",
        str_consumer_install_command=("poetry add 'ai-api-unified[google_gemini]'"),
        str_local_install_command='poetry install --extras "google_gemini"',
        set_str_dependency_roots={"google", "google.genai", "google.api_core"},
    ),
    (
        AI_PROVIDER_CAPABILITY_COMPLETIONS,
        "llama",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_COMPLETIONS,
        str_engine="llama",
        str_module_path=("ai_api_unified.completions.ai_bedrock_completions"),
        str_class_name="AiBedrockCompletions",
        str_required_extra="bedrock",
        str_consumer_install_command=("poetry add 'ai-api-unified[bedrock]'"),
        str_local_install_command='poetry install --extras "bedrock"',
        set_str_dependency_roots={"boto3", "botocore"},
    ),
    (
        AI_PROVIDER_CAPABILITY_COMPLETIONS,
        "claude",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_COMPLETIONS,
        str_engine="claude",
        str_module_path=("ai_api_unified.completions.ai_anthropic_completions"),
        str_class_name="AiAnthropicCompletions",
        str_required_extra="anthropic",
        str_consumer_install_command=("poetry add 'ai-api-unified[anthropic]'"),
        str_local_install_command='poetry install --extras "anthropic"',
        set_str_dependency_roots={"anthropic"},
    ),
    (
        AI_PROVIDER_CAPABILITY_COMPLETIONS,
        "anthropic",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_COMPLETIONS,
        str_engine="anthropic",
        str_module_path=("ai_api_unified.completions.ai_bedrock_completions"),
        str_class_name="AiBedrockCompletions",
        str_required_extra="bedrock",
        str_consumer_install_command=("poetry add 'ai-api-unified[bedrock]'"),
        str_local_install_command='poetry install --extras "bedrock"',
        set_str_dependency_roots={"boto3", "botocore"},
    ),
    (
        AI_PROVIDER_CAPABILITY_COMPLETIONS,
        "mistral",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_COMPLETIONS,
        str_engine="mistral",
        str_module_path=("ai_api_unified.completions.ai_bedrock_completions"),
        str_class_name="AiBedrockCompletions",
        str_required_extra="bedrock",
        str_consumer_install_command=("poetry add 'ai-api-unified[bedrock]'"),
        str_local_install_command='poetry install --extras "bedrock"',
        set_str_dependency_roots={"boto3", "botocore"},
    ),
    (
        AI_PROVIDER_CAPABILITY_COMPLETIONS,
        "bedrock",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_COMPLETIONS,
        str_engine="bedrock",
        str_module_path=("ai_api_unified.completions.ai_bedrock_completions"),
        str_class_name="AiBedrockCompletions",
        str_required_extra="bedrock",
        str_consumer_install_command=("poetry add 'ai-api-unified[bedrock]'"),
        str_local_install_command='poetry install --extras "bedrock"',
        set_str_dependency_roots={"boto3", "botocore"},
    ),
    (
        AI_PROVIDER_CAPABILITY_COMPLETIONS,
        "nova",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_COMPLETIONS,
        str_engine="nova",
        str_module_path=("ai_api_unified.completions.ai_bedrock_completions"),
        str_class_name="AiBedrockCompletions",
        str_required_extra="bedrock",
        str_consumer_install_command=("poetry add 'ai-api-unified[bedrock]'"),
        str_local_install_command='poetry install --extras "bedrock"',
        set_str_dependency_roots={"boto3", "botocore"},
    ),
    (
        AI_PROVIDER_CAPABILITY_COMPLETIONS,
        "cohere",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_COMPLETIONS,
        str_engine="cohere",
        str_module_path=("ai_api_unified.completions.ai_bedrock_completions"),
        str_class_name="AiBedrockCompletions",
        str_required_extra="bedrock",
        str_consumer_install_command=("poetry add 'ai-api-unified[bedrock]'"),
        str_local_install_command='poetry install --extras "bedrock"',
        set_str_dependency_roots={"boto3", "botocore"},
    ),
    (
        AI_PROVIDER_CAPABILITY_COMPLETIONS,
        "ai21",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_COMPLETIONS,
        str_engine="ai21",
        str_module_path=("ai_api_unified.completions.ai_bedrock_completions"),
        str_class_name="AiBedrockCompletions",
        str_required_extra="bedrock",
        str_consumer_install_command=("poetry add 'ai-api-unified[bedrock]'"),
        str_local_install_command='poetry install --extras "bedrock"',
        set_str_dependency_roots={"boto3", "botocore"},
    ),
    (
        AI_PROVIDER_CAPABILITY_COMPLETIONS,
        "rerank",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_COMPLETIONS,
        str_engine="rerank",
        str_module_path=("ai_api_unified.completions.ai_bedrock_completions"),
        str_class_name="AiBedrockCompletions",
        str_required_extra="bedrock",
        str_consumer_install_command=("poetry add 'ai-api-unified[bedrock]'"),
        str_local_install_command='poetry install --extras "bedrock"',
        set_str_dependency_roots={"boto3", "botocore"},
    ),
    (
        AI_PROVIDER_CAPABILITY_COMPLETIONS,
        "canvas",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_COMPLETIONS,
        str_engine="canvas",
        str_module_path=("ai_api_unified.completions.ai_bedrock_completions"),
        str_class_name="AiBedrockCompletions",
        str_required_extra="bedrock",
        str_consumer_install_command=("poetry add 'ai-api-unified[bedrock]'"),
        str_local_install_command='poetry install --extras "bedrock"',
        set_str_dependency_roots={"boto3", "botocore"},
    ),
    # Classification: OpenAI's native Decisions API, then structured output
    # through each completions engine whose models can answer a JSON schema.
    (
        AI_PROVIDER_CAPABILITY_CLASSIFICATION,
        "openai-decisions",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_CLASSIFICATION,
        str_engine="openai-decisions",
        str_module_path=(
            "ai_api_unified.classification.ai_openai_decisions_classifier"
        ),
        str_class_name="AiOpenAIDecisionsClassifier",
        str_required_extra="openai",
        str_consumer_install_command=("poetry add 'ai-api-unified[openai]'"),
        str_local_install_command='poetry install --extras "openai"',
        set_str_dependency_roots={"openai"},
    ),
    # Google's native Decisions API (gemini-decision-1), on the Gemini
    # Developer API only.
    (
        AI_PROVIDER_CAPABILITY_CLASSIFICATION,
        "google-gemini-decisions",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_CLASSIFICATION,
        str_engine="google-gemini-decisions",
        str_module_path=(
            "ai_api_unified.classification.ai_google_gemini_decisions_classifier"
        ),
        str_class_name="AiGoogleGeminiDecisionsClassifier",
        str_required_extra="google_gemini",
        str_consumer_install_command=("poetry add 'ai-api-unified[google_gemini]'"),
        str_local_install_command='poetry install --extras "google_gemini"',
        set_str_dependency_roots={"google", "google.genai", "google.api_core"},
    ),
    # TypeSafe's Jev System One model, over plain HTTPS (httpx is a core
    # dependency; the `typesafe` extra names it for a clear install hint).
    (
        AI_PROVIDER_CAPABILITY_CLASSIFICATION,
        "jev",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_CLASSIFICATION,
        str_engine="jev",
        str_module_path=("ai_api_unified.classification.ai_typesafe_jev_classifier"),
        str_class_name="AiTypeSafeJevClassifier",
        str_required_extra="typesafe",
        str_consumer_install_command=("poetry add 'ai-api-unified[typesafe]'"),
        str_local_install_command='poetry install --extras "typesafe"',
        set_str_dependency_roots={"httpx"},
    ),
    # Structured output: one spec per completions engine whose models can
    # answer a JSON schema. Bedrock vendor tokens
    # without structured output (nova, llama, ...) are deliberately absent.
    (
        AI_PROVIDER_CAPABILITY_CLASSIFICATION,
        "openai",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_CLASSIFICATION,
        str_engine="openai",
        str_module_path=(
            "ai_api_unified.classification.ai_structured_output_classifier"
        ),
        str_class_name="AiStructuredOutputClassifier",
        str_required_extra="openai",
        str_consumer_install_command=("poetry add 'ai-api-unified[openai]'"),
        str_local_install_command='poetry install --extras "openai"',
        set_str_dependency_roots={"openai"},
    ),
    (
        AI_PROVIDER_CAPABILITY_CLASSIFICATION,
        "openai-responses",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_CLASSIFICATION,
        str_engine="openai-responses",
        str_module_path=(
            "ai_api_unified.classification.ai_structured_output_classifier"
        ),
        str_class_name="AiStructuredOutputClassifier",
        str_required_extra="openai",
        str_consumer_install_command=("poetry add 'ai-api-unified[openai]'"),
        str_local_install_command='poetry install --extras "openai"',
        set_str_dependency_roots={"openai"},
    ),
    (
        AI_PROVIDER_CAPABILITY_CLASSIFICATION,
        "openai-compatible",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_CLASSIFICATION,
        str_engine="openai-compatible",
        str_module_path=(
            "ai_api_unified.classification.ai_structured_output_classifier"
        ),
        str_class_name="AiStructuredOutputClassifier",
        str_required_extra="openai",
        str_consumer_install_command=("poetry add 'ai-api-unified[openai]'"),
        str_local_install_command='poetry install --extras "openai"',
        set_str_dependency_roots={"openai"},
    ),
    (
        AI_PROVIDER_CAPABILITY_CLASSIFICATION,
        "claude",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_CLASSIFICATION,
        str_engine="claude",
        str_module_path=(
            "ai_api_unified.classification.ai_structured_output_classifier"
        ),
        str_class_name="AiStructuredOutputClassifier",
        str_required_extra="anthropic",
        str_consumer_install_command=("poetry add 'ai-api-unified[anthropic]'"),
        str_local_install_command='poetry install --extras "anthropic"',
        set_str_dependency_roots={"anthropic"},
    ),
    (
        AI_PROVIDER_CAPABILITY_CLASSIFICATION,
        "google-gemini",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_CLASSIFICATION,
        str_engine="google-gemini",
        str_module_path=(
            "ai_api_unified.classification.ai_structured_output_classifier"
        ),
        str_class_name="AiStructuredOutputClassifier",
        str_required_extra="google_gemini",
        str_consumer_install_command=("poetry add 'ai-api-unified[google_gemini]'"),
        str_local_install_command='poetry install --extras "google_gemini"',
        set_str_dependency_roots={"google", "google.genai", "google.api_core"},
    ),
    (
        AI_PROVIDER_CAPABILITY_CLASSIFICATION,
        "bedrock",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_CLASSIFICATION,
        str_engine="bedrock",
        str_module_path=(
            "ai_api_unified.classification.ai_structured_output_classifier"
        ),
        str_class_name="AiStructuredOutputClassifier",
        str_required_extra="bedrock",
        str_consumer_install_command=("poetry add 'ai-api-unified[bedrock]'"),
        str_local_install_command='poetry install --extras "bedrock"',
        set_str_dependency_roots={"boto3", "botocore"},
    ),
    (
        AI_PROVIDER_CAPABILITY_CLASSIFICATION,
        "anthropic",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_CLASSIFICATION,
        str_engine="anthropic",
        str_module_path=(
            "ai_api_unified.classification.ai_structured_output_classifier"
        ),
        str_class_name="AiStructuredOutputClassifier",
        str_required_extra="bedrock",
        str_consumer_install_command=("poetry add 'ai-api-unified[bedrock]'"),
        str_local_install_command='poetry install --extras "bedrock"',
        set_str_dependency_roots={"boto3", "botocore"},
    ),
    (
        AI_PROVIDER_CAPABILITY_EMBEDDINGS,
        "openai",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_EMBEDDINGS,
        str_engine="openai",
        str_module_path=("ai_api_unified.embeddings.ai_openai_embeddings"),
        str_class_name="AiOpenAIEmbeddings",
        str_required_extra="openai",
        str_consumer_install_command=("poetry add 'ai-api-unified[openai]'"),
        str_local_install_command='poetry install --extras "openai"',
        set_str_dependency_roots={"openai"},
    ),
    (
        AI_PROVIDER_CAPABILITY_EMBEDDINGS,
        "titan",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_EMBEDDINGS,
        str_engine="titan",
        str_module_path=("ai_api_unified.embeddings.ai_titan_embeddings"),
        str_class_name="AiTitanEmbeddings",
        str_required_extra="bedrock",
        str_consumer_install_command=("poetry add 'ai-api-unified[bedrock]'"),
        str_local_install_command='poetry install --extras "bedrock"',
        set_str_dependency_roots={"boto3", "botocore"},
    ),
    (
        AI_PROVIDER_CAPABILITY_EMBEDDINGS,
        "google-gemini",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_EMBEDDINGS,
        str_engine="google-gemini",
        str_module_path=("ai_api_unified.embeddings.ai_google_gemini_embeddings"),
        str_class_name="GoogleGeminiEmbeddings",
        str_required_extra="google_gemini",
        str_consumer_install_command=("poetry add 'ai-api-unified[google_gemini]'"),
        str_local_install_command='poetry install --extras "google_gemini"',
        set_str_dependency_roots={"google", "google.genai", "google.api_core"},
    ),
    (
        AI_PROVIDER_CAPABILITY_EMBEDDINGS,
        "voyage",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_EMBEDDINGS,
        str_engine="voyage",
        str_module_path=("ai_api_unified.embeddings.ai_voyage_embeddings"),
        str_class_name="AiVoyageEmbeddings",
        str_required_extra="voyage",
        str_consumer_install_command=("poetry add 'ai-api-unified[voyage]'"),
        str_local_install_command='poetry install --extras "voyage"',
        set_str_dependency_roots={"voyageai"},
    ),
    (
        AI_PROVIDER_CAPABILITY_IMAGES,
        "openai",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_IMAGES,
        str_engine="openai",
        str_module_path="ai_api_unified.images.ai_openai_images",
        str_class_name="AIOpenAIImages",
        str_required_extra="openai",
        str_consumer_install_command=("poetry add 'ai-api-unified[openai]'"),
        str_local_install_command='poetry install --extras "openai"',
        set_str_dependency_roots={"openai"},
    ),
    (
        AI_PROVIDER_CAPABILITY_IMAGES,
        "bedrock",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_IMAGES,
        str_engine="bedrock",
        str_module_path="ai_api_unified.images.ai_bedrock_images",
        str_class_name="AINovaCanvasImages",
        str_required_extra="bedrock",
        str_consumer_install_command=("poetry add 'ai-api-unified[bedrock]'"),
        str_local_install_command='poetry install --extras "bedrock"',
        set_str_dependency_roots={"boto3", "botocore"},
    ),
    (
        AI_PROVIDER_CAPABILITY_IMAGES,
        "google-gemini",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_IMAGES,
        str_engine="google-gemini",
        str_module_path="ai_api_unified.images.ai_google_gemini_images",
        str_class_name="AIGoogleGeminiImages",
        str_required_extra="google_gemini",
        str_consumer_install_command=("poetry add 'ai-api-unified[google_gemini]'"),
        str_local_install_command='poetry install --extras "google_gemini"',
        set_str_dependency_roots={"google", "google.genai", "google.api_core"},
    ),
    (
        AI_PROVIDER_CAPABILITY_IMAGES,
        "nova",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_IMAGES,
        str_engine="nova",
        str_module_path="ai_api_unified.images.ai_bedrock_images",
        str_class_name="AINovaCanvasImages",
        str_required_extra="bedrock",
        str_consumer_install_command=("poetry add 'ai-api-unified[bedrock]'"),
        str_local_install_command='poetry install --extras "bedrock"',
        set_str_dependency_roots={"boto3", "botocore"},
    ),
    (
        AI_PROVIDER_CAPABILITY_IMAGES,
        "nova-canvas",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_IMAGES,
        str_engine="nova-canvas",
        str_module_path="ai_api_unified.images.ai_bedrock_images",
        str_class_name="AINovaCanvasImages",
        str_required_extra="bedrock",
        str_consumer_install_command=("poetry add 'ai-api-unified[bedrock]'"),
        str_local_install_command='poetry install --extras "bedrock"',
        set_str_dependency_roots={"boto3", "botocore"},
    ),
    (
        AI_PROVIDER_CAPABILITY_VIDEOS,
        "openai",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_VIDEOS,
        str_engine="openai",
        str_module_path="ai_api_unified.videos.ai_openai_videos",
        str_class_name="AIOpenAIVideos",
        str_required_extra="openai",
        str_consumer_install_command=("poetry add 'ai-api-unified[openai]'"),
        str_local_install_command='poetry install --extras "openai"',
        set_str_dependency_roots={"openai", "httpx"},
    ),
    (
        AI_PROVIDER_CAPABILITY_VIDEOS,
        "google-gemini",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_VIDEOS,
        str_engine="google-gemini",
        str_module_path="ai_api_unified.videos.ai_google_gemini_videos",
        str_class_name="AIGoogleGeminiVideos",
        str_required_extra="google_gemini",
        str_consumer_install_command=("poetry add 'ai-api-unified[google_gemini]'"),
        str_local_install_command='poetry install --extras "google_gemini"',
        set_str_dependency_roots={"google", "google.genai", "google.api_core"},
    ),
    (
        AI_PROVIDER_CAPABILITY_VIDEOS,
        "bedrock",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_VIDEOS,
        str_engine="bedrock",
        str_module_path="ai_api_unified.videos.ai_bedrock_videos",
        str_class_name="AINovaReelVideos",
        str_required_extra="bedrock",
        str_consumer_install_command=("poetry add 'ai-api-unified[bedrock]'"),
        str_local_install_command='poetry install --extras "bedrock"',
        set_str_dependency_roots={"boto3", "botocore"},
    ),
    (
        AI_PROVIDER_CAPABILITY_VIDEOS,
        "nova",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_VIDEOS,
        str_engine="nova",
        str_module_path="ai_api_unified.videos.ai_bedrock_videos",
        str_class_name="AINovaReelVideos",
        str_required_extra="bedrock",
        str_consumer_install_command=("poetry add 'ai-api-unified[bedrock]'"),
        str_local_install_command='poetry install --extras "bedrock"',
        set_str_dependency_roots={"boto3", "botocore"},
    ),
    (
        AI_PROVIDER_CAPABILITY_VIDEOS,
        "nova-reel",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_VIDEOS,
        str_engine="nova-reel",
        str_module_path="ai_api_unified.videos.ai_bedrock_videos",
        str_class_name="AINovaReelVideos",
        str_required_extra="bedrock",
        str_consumer_install_command=("poetry add 'ai-api-unified[bedrock]'"),
        str_local_install_command='poetry install --extras "bedrock"',
        set_str_dependency_roots={"boto3", "botocore"},
    ),
    (
        AI_PROVIDER_CAPABILITY_VOICE,
        "openai",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_VOICE,
        str_engine="openai",
        str_module_path="ai_api_unified.voice.ai_voice_openai",
        str_class_name="AIVoiceOpenAI",
        str_required_extra="openai",
        str_consumer_install_command=("poetry add 'ai-api-unified[openai]'"),
        str_local_install_command='poetry install --extras "openai"',
        set_str_dependency_roots={"openai"},
    ),
    (
        AI_PROVIDER_CAPABILITY_VOICE,
        "google",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_VOICE,
        str_engine="google",
        str_module_path="ai_api_unified.voice.ai_voice_google",
        str_class_name="AIVoiceGoogle",
        str_required_extra="google_gemini",
        str_consumer_install_command=("poetry add 'ai-api-unified[google_gemini]'"),
        str_local_install_command='poetry install --extras "google_gemini"',
        set_str_dependency_roots={
            "google",
            "google.genai",
            "google.api_core",
            "google.cloud",
        },
    ),
    (
        AI_PROVIDER_CAPABILITY_VOICE,
        "azure",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_VOICE,
        str_engine="azure",
        str_module_path="ai_api_unified.voice.ai_voice_azure",
        str_class_name="AIVoiceAzure",
        str_required_extra="azure_tts",
        str_consumer_install_command=("poetry add 'ai-api-unified[azure_tts]'"),
        str_local_install_command='poetry install --extras "azure_tts"',
        set_str_dependency_roots={"azure", "azure.cognitiveservices"},
    ),
    (
        AI_PROVIDER_CAPABILITY_VOICE,
        "elevenlabs",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_VOICE,
        str_engine="elevenlabs",
        str_module_path="ai_api_unified.voice.ai_voice_elevenlabs",
        str_class_name="AIVoiceElevenLabs",
        str_required_extra="elevenlabs",
        str_consumer_install_command=("poetry add 'ai-api-unified[elevenlabs]'"),
        str_local_install_command='poetry install --extras "elevenlabs"',
        set_str_dependency_roots={"elevenlabs"},
    ),
    (
        AI_PROVIDER_CAPABILITY_SPEECH_TO_SPEECH,
        "nova-sonic",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_SPEECH_TO_SPEECH,
        str_engine="nova-sonic",
        str_module_path="ai_api_unified.speech_to_speech.ai_bedrock_speech_to_speech",
        str_class_name="AINovaSonicSpeechToSpeech",
        str_required_extra="bedrock_speech",
        str_consumer_install_command=("poetry add 'ai-api-unified[bedrock_speech]'"),
        str_local_install_command='poetry install --extras "bedrock_speech"',
        # AWS's async Bedrock SDK supports Python 3.12 and later only.
        tuple_min_python=(3, 12),
        set_str_dependency_roots={
            "aws_sdk_bedrock_runtime",
            "smithy_aws_core",
            "smithy_core",
            "smithy_http",
            "awscrt",
            "boto3",
            "botocore",
        },
    ),
    (
        AI_PROVIDER_CAPABILITY_SPEECH_TO_SPEECH,
        "openai-realtime",
    ): AiProviderSpec(
        str_capability=AI_PROVIDER_CAPABILITY_SPEECH_TO_SPEECH,
        str_engine="openai-realtime",
        str_module_path="ai_api_unified.speech_to_speech.ai_openai_speech_to_speech",
        str_class_name="AIOpenAIRealtimeSpeechToSpeech",
        str_required_extra="openai_speech",
        str_consumer_install_command=("poetry add 'ai-api-unified[openai_speech]'"),
        str_local_install_command='poetry install --extras "openai_speech"',
        set_str_dependency_roots={"openai", "websockets"},
    ),
}


def get_ai_provider_spec(
    str_capability: TypeAiProviderCapability, str_engine: str
) -> AiProviderSpec:
    """
    Looks up provider metadata for the requested capability and engine pair.

    Args:
        str_capability: Provider capability bucket to resolve.
        str_engine: Engine selector token from runtime configuration.

    Returns:
        Matching AiProviderSpec for the capability/engine pair.
        Raises AiProviderConfigurationError when the pair is not registered.
    """
    str_engine_normalized: str = str_engine.strip().lower()
    tuple_registry_key: TypeAiProviderRegistryKey = (
        str_capability,
        str_engine_normalized,
    )
    ai_provider_spec: AiProviderSpec | None = DICT_TUPLE_AI_PROVIDER_REGISTRY.get(
        tuple_registry_key
    )
    if ai_provider_spec is None:
        raise AiProviderConfigurationError(
            f"Unsupported {str_capability} engine: {str_engine_normalized!r}"
        )
    # Normal return with provider metadata for the requested engine.
    return ai_provider_spec


def get_provider_spec(
    str_capability: TypeAiProviderCapability, str_engine: str
) -> AiProviderSpec:
    """
    Backward-compatible alias for get_ai_provider_spec.

    Args:
        str_capability: AiProvider capability bucket to resolve.
        str_engine: Engine selector token from runtime configuration.

    Returns:
        Matching AiProviderSpec for the capability/engine pair.
    """
    # Normal return using the canonical AiProvider lookup function.
    return get_ai_provider_spec(str_capability, str_engine)
