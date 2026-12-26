# ai_openai_embeddings.py

import logging
import random
import time
from typing import Any

from openai import BadRequestError, OpenAI
from openai.types import CreateEmbeddingResponse, EmbeddingCreateParams

from ai_api_unified.ai_openai_base import (
    AIOpenAIBase,
    DEFAULT_OPENAI_USER,
    OPENAI_USER_SETTING_KEY,
)

from ..ai_base import (
    AIBaseEmbeddings,
    AIEmbeddingsCapabilitiesBase,
    AiApiObservedEmbeddingsResultModel,
    provider_reported_kwargs,
)
from ..engine_models import (
    DEFAULT_OPENAI_EMBEDDINGS_MODEL,
    TUPLE_OPENAI_EMBEDDINGS_MODELS,
)
from ..pricing.pricing_registry import (
    PROVIDER_OPENAI,
    enforce_model_lifecycle,
    get_model_pricing,
)
from ..util.env_settings import EnvSettings
from ..util.log_safety import describe_exception
from ..util.sdk_http import TUPLE_HTTP_STATUS_ERRORS, TUPLE_HTTP_TIMEOUT_ERRORS

_LOGGER: logging.Logger = logging.getLogger(__name__)


class AIEmbeddingsCapabilitiesOpenAI(AIEmbeddingsCapabilitiesBase):
    """
    OpenAI-specific embeddings capabilities. Text-only models.

    Based on https://platform.openai.com/docs/guides/embeddings
    """

    @classmethod
    def for_model(cls, model_name: str) -> "AIEmbeddingsCapabilitiesOpenAI":
        """Create capabilities instance for a specific OpenAI embedding model."""
        pricing = get_model_pricing(PROVIDER_OPENAI, model_name)
        if model_name == "text-embedding-3-large":
            return cls(
                default_dimensions=3072,
                min_dimensions=1,
                max_dimensions=3072,
                recommended_dimensions=[256, 1024, 3072],
                max_input_tokens=8191,
                max_batch_size=2048,
                pricing=pricing,
            )
        if model_name == "text-embedding-3-small":
            return cls(
                default_dimensions=1536,
                min_dimensions=1,
                max_dimensions=1536,
                recommended_dimensions=[512, 1536],
                max_input_tokens=8191,
                max_batch_size=2048,
                pricing=pricing,
            )
        # text-embedding-ada-002 and unknown models: fixed 1536 dimensions.
        return cls(
            default_dimensions=1536,
            max_input_tokens=8191,
            max_batch_size=2048,
            pricing=pricing,
        )


class AiOpenAIEmbeddings(AIBaseEmbeddings, AIOpenAIBase):
    """
    Handles OpenAI embedding operations.
    """

    # Default output dimensions per model. Pricing now lives in the pricing
    # registry (single source of truth), not here.
    embedding_models: dict = {
        "text-embedding-ada-002": {"dimensions": 1536},
        "text-embedding-3-small": {"dimensions": 1536},
        "text-embedding-3-large": {"dimensions": 3072},
    }

    embedding_model_default = DEFAULT_OPENAI_EMBEDDINGS_MODEL
    EMBEDDING_BATCH_MAX_SIZE = 2048
    MODELS_SUPPORTING_CUSTOM_DIMENSIONS: set[str] = {
        "text-embedding-3-small",
        "text-embedding-3-large",
    }

    @property
    def list_model_names(self) -> list[str]:
        # Normal return with the engine's catalog.
        return list(TUPLE_OPENAI_EMBEDDINGS_MODELS)

    def __init__(
        self,
        model: str = DEFAULT_OPENAI_EMBEDDINGS_MODEL,
        dimensions: int = 512,
        api_key: str | None = None,
    ):
        """
        Args:
            model: Embedding model; empty falls back to the default.
            dimensions: Output dimensions; 0 falls back to the model default.
            api_key: Key for this client alone. Omitted, OPENAI_API_KEY is
                read; passed, the setting is never read.
        """
        env = EnvSettings()
        if api_key is not None and not api_key.strip():
            raise ValueError("The api_key passed to AiOpenAIEmbeddings is blank.")
        self.api_key = (
            api_key.strip()
            if api_key is not None
            else env.get_setting("OPENAI_API_KEY")
        )
        # The factory passes empty/zero values when EMBEDDING_MODEL_NAME or
        # EMBEDDING_DIMENSIONS are unset; fall back to the model's own default
        # so the provider never receives model="" or dimensions=0 (a 400).
        self.embedding_model = model or self.embedding_model_default
        enforce_model_lifecycle(PROVIDER_OPENAI, self.embedding_model)
        self.dimensions = (
            dimensions
            or AIEmbeddingsCapabilitiesOpenAI.for_model(
                self.embedding_model
            ).default_dimensions
        )
        self.base_url = self.get_api_base_url()
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        self.backoff_delays = [1, 2, 4, 8, 16]
        # Blank is unconfigured, matching AIOpenAIBase: a present-but-blank
        # OPENAI_USER would otherwise resolve to "" and normalize to None,
        # dropping caller attribution only for embeddings.
        str_configured_user: str = str(
            env.get_setting(OPENAI_USER_SETTING_KEY, DEFAULT_OPENAI_USER) or ""
        ).strip()
        self.user = str_configured_user or DEFAULT_OPENAI_USER

    @property
    def model_name(self) -> str:
        """
        Returns the OpenAI embeddings model identifier this client is using.
        """
        return self.embedding_model

    @property
    def capabilities(self) -> AIEmbeddingsCapabilitiesOpenAI:
        """Return capabilities for the configured OpenAI embedding model."""
        return AIEmbeddingsCapabilitiesOpenAI.for_model(self.embedding_model)

    def calculate_cost(self, num_tokens: int) -> float:
        """
        Deprecated. Calculate embedding cost for a token count.

        Prefer `compute_embedding_cost(input_tokens=...)`, which uses the
        registry-backed per-1M rate. This shim delegates to it.
        """
        return self.compute_embedding_cost(input_tokens=num_tokens)

    # input_type is a provider-neutral retrieval hint honored by the
    # voyage engine; this engine has no equivalent and ignores it.
    def generate_embeddings(
        self, text: str, *, input_type: str | None = None
    ) -> dict[str, Any]:
        """
        Generates embeddings for a given text using OpenAI's embeddings API.

        Args:
            text (str): The text for which to generate embeddings.

        Returns:
            dict[str, Any]: A dictionary containing the embeddings and metadata.
        """
        if not text:
            raise ValueError("Text is required for generating embeddings.")
        # Construct the request parameters for one single-text embeddings call.
        params: EmbeddingCreateParams = {
            "input": [text],
            "model": self.embedding_model,
        }
        if self.embedding_model in self.MODELS_SUPPORTING_CUSTOM_DIMENSIONS:
            params["dimensions"] = self.dimensions
        explicit_caller_id: str | None = self._get_explicit_observability_caller_id()
        if explicit_caller_id is not None:
            params["user"] = explicit_caller_id

        dict_input_metadata: dict[str, str | int | float | bool | None] = (
            self._build_embeddings_observability_input_metadata(
                list_texts=[text],
                bool_is_batch=False,
                requested_dimensions=self.dimensions,
            )
        )

        def _execute_single_embedding() -> (
            AiApiObservedEmbeddingsResultModel[dict[str, Any]]
        ):
            max_retries: int = len(self.backoff_delays)

            # Loop through retry attempts while keeping one observability sequence per public call.
            for attempt in range(max_retries):
                try:
                    response: CreateEmbeddingResponse = self.client.embeddings.create(
                        **params
                    )
                    if not response.data:
                        raise RuntimeError(
                            "OpenAI embeddings response did not contain any embeddings."
                        )
                    embedding: list[float] = response.data[0].embedding
                    if (
                        self.embedding_model in self.MODELS_SUPPORTING_CUSTOM_DIMENSIONS
                        and len(embedding) != self.dimensions
                    ):
                        raise RuntimeError(
                            "OpenAI embeddings dimensions mismatch. "
                            f"Expected {self.dimensions} but received {len(embedding)}."
                        )
                    dict_embedding_result: dict[str, Any] = {
                        "embedding": embedding,
                        "text": text,
                        "dimensions": len(embedding),
                    }
                    observed_result: AiApiObservedEmbeddingsResultModel[
                        dict[str, Any]
                    ] = AiApiObservedEmbeddingsResultModel(
                        return_value=dict_embedding_result,
                        embedding_count=1,
                        returned_dimensions=len(embedding),
                        provider_input_tokens=self._extract_openai_prompt_tokens(
                            response
                        ),
                        provider_total_tokens=self._extract_openai_total_tokens(
                            response
                        ),
                        # An embeddings response names its model and has no id.
                        **provider_reported_kwargs(response, str_id_field=None),
                    )
                    # Normal return with the single embedding result and metadata-only summary inputs.
                    return observed_result
                except TUPLE_HTTP_TIMEOUT_ERRORS as exception:
                    wait_time: int = self.backoff_delays[attempt]
                    _LOGGER.warning(
                        "OpenAI embeddings attempt %s failed: %s. Retrying in %s seconds.",
                        attempt + 1,
                        describe_exception(exception),
                        wait_time,
                    )
                    time.sleep(wait_time + random.uniform(0, 1))

                except TUPLE_HTTP_STATUS_ERRORS as exception:
                    if exception.response.status_code == 429:
                        wait_time = self.backoff_delays[attempt]
                        _LOGGER.warning(
                            "OpenAI embeddings rate limit reached. Retrying in %s seconds.",
                            wait_time,
                        )
                        time.sleep(wait_time + random.uniform(0, 1))
                        continue
                    _LOGGER.error(
                        "OpenAI embeddings HTTP error occurred: %s",
                        describe_exception(exception),
                    )
                    raise

                except Exception as exception:
                    _LOGGER.error(
                        "OpenAI embeddings unexpected error occurred: %s",
                        describe_exception(exception),
                    )
                    raise

            raise TimeoutError(
                "Failed to generate embeddings after multiple retries due to repeated timeouts."
            )

        observed_result: AiApiObservedEmbeddingsResultModel[dict[str, Any]] = (
            self._execute_provider_call_with_observability(
                capability=self.CLIENT_TYPE_EMBEDDING,
                operation="generate_embeddings",
                dict_input_metadata=dict_input_metadata,
                callable_execute=_execute_single_embedding,
                callable_build_result_summary=lambda result, provider_elapsed_ms: self._build_embeddings_observability_result_summary(
                    observed_result=result,
                    provider_elapsed_ms=provider_elapsed_ms,
                ),
                legacy_caller_id=self.user,
            )
        )
        # Normal return with the caller-facing single embedding payload.
        return observed_result.return_value

    def generate_embeddings_batch(
        self, texts: list[str], *, input_type: str | None = None
    ) -> list[dict[str, Any]]:
        """
        Generates embeddings for a batch of texts using OpenAI's embeddings API.

        Args:
            texts (list[str]): A list of text strings for which to generate embeddings.

        Returns:
            list[dict[str, Any]]: A list of dictionaries containing embeddings and metadata.
        """
        if not texts or not all(
            isinstance(text, str) and text.strip() for text in texts
        ):
            raise ValueError(
                "generate_embeddings_batch: All input texts must be non-empty strings."
            )

        # Construct the request parameters for one batch embeddings call.
        params: EmbeddingCreateParams = {
            "input": texts,
            "model": self.embedding_model,
        }
        if self.embedding_model in self.MODELS_SUPPORTING_CUSTOM_DIMENSIONS:
            params["dimensions"] = self.dimensions
        explicit_caller_id: str | None = self._get_explicit_observability_caller_id()
        if explicit_caller_id is not None:
            params["user"] = explicit_caller_id

        dict_input_metadata: dict[str, str | int | float | bool | None] = (
            self._build_embeddings_observability_input_metadata(
                list_texts=texts,
                bool_is_batch=True,
                requested_dimensions=self.dimensions,
            )
        )

        def _execute_batch_embeddings() -> (
            AiApiObservedEmbeddingsResultModel[list[dict[str, Any]]]
        ):
            max_retries: int = len(self.backoff_delays)
            attempt: int = 0

            while attempt < max_retries:
                try:
                    response: CreateEmbeddingResponse = self.client.embeddings.create(
                        **params
                    )
                    if len(response.data) != len(texts):
                        raise RuntimeError(
                            "OpenAI embeddings response count mismatch. "
                            f"Requested {len(texts)} embeddings but received {len(response.data)}."
                        )
                    list_embeddings: list[list[float]] = [
                        data.embedding for data in response.data
                    ]
                    list_dict_embeddings: list[dict[str, Any]] = []
                    # Loop through provider vectors so the caller-facing batch payload preserves input order.
                    for current_text, embedding in zip(texts, list_embeddings):
                        if (
                            self.embedding_model
                            in self.MODELS_SUPPORTING_CUSTOM_DIMENSIONS
                            and len(embedding) != self.dimensions
                        ):
                            raise RuntimeError(
                                "OpenAI embeddings dimensions mismatch. "
                                f"Expected {self.dimensions} but received {len(embedding)}."
                            )
                        list_dict_embeddings.append(
                            {
                                "embedding": embedding,
                                "text": current_text,
                                "dimensions": len(embedding),
                            }
                        )
                    int_returned_dimensions: int | None = None
                    if list_embeddings:
                        int_returned_dimensions = len(list_embeddings[0])
                    observed_result: AiApiObservedEmbeddingsResultModel[
                        list[dict[str, Any]]
                    ] = AiApiObservedEmbeddingsResultModel(
                        return_value=list_dict_embeddings,
                        embedding_count=len(list_embeddings),
                        returned_dimensions=int_returned_dimensions,
                        provider_input_tokens=self._extract_openai_prompt_tokens(
                            response
                        ),
                        provider_total_tokens=self._extract_openai_total_tokens(
                            response
                        ),
                        # An embeddings response names its model and has no id.
                        **provider_reported_kwargs(response, str_id_field=None),
                    )
                    # Normal return with the caller-facing batch embeddings payload.
                    return observed_result

                except (
                    *TUPLE_HTTP_TIMEOUT_ERRORS,
                    *TUPLE_HTTP_STATUS_ERRORS,
                ) as exception:
                    wait_time: int = self.backoff_delays[attempt]
                    if (
                        isinstance(exception, TUPLE_HTTP_STATUS_ERRORS)
                        and exception.response.status_code != 429
                    ):
                        _LOGGER.error(
                            "OpenAI embeddings HTTP error occurred: %s",
                            describe_exception(exception),
                        )
                        raise

                    _LOGGER.warning(
                        "OpenAI embeddings batch attempt %s failed: %s. Retrying in %s seconds.",
                        attempt + 1,
                        describe_exception(exception),
                        wait_time,
                    )
                    time.sleep(wait_time + random.uniform(0, 1))
                    attempt += 1

                except BadRequestError as exception:
                    _LOGGER.error(
                        "OpenAI embeddings bad request error occurred: %s",
                        describe_exception(exception),
                    )
                    raise

                except Exception as exception:
                    _LOGGER.error(
                        "OpenAI embeddings unexpected error occurred: %s",
                        describe_exception(exception),
                    )
                    raise

            raise TimeoutError(
                "Failed to generate embeddings after multiple retries due to repeated errors."
            )

        observed_result: AiApiObservedEmbeddingsResultModel[list[dict[str, Any]]] = (
            self._execute_provider_call_with_observability(
                capability=self.CLIENT_TYPE_EMBEDDING,
                operation="generate_embeddings_batch",
                dict_input_metadata=dict_input_metadata,
                callable_execute=_execute_batch_embeddings,
                callable_build_result_summary=lambda result, provider_elapsed_ms: self._build_embeddings_observability_result_summary(
                    observed_result=result,
                    provider_elapsed_ms=provider_elapsed_ms,
                ),
                legacy_caller_id=self.user,
            )
        )
        # Normal return with the caller-facing batch embeddings payload.
        return observed_result.return_value

    def _extract_openai_prompt_tokens(
        self,
        response: CreateEmbeddingResponse,
    ) -> int | None:
        """
        Extracts the provider-reported input token count from an OpenAI embeddings response.

        Args:
            response: OpenAI embeddings response object returned by the provider SDK.

        Returns:
            Provider-reported prompt token count, or None when unavailable.
        """
        usage = response.usage
        if usage is None:
            # Early return because the provider response did not include usage data.
            return None
        # Normal return with the provider-reported prompt token count.
        return usage.prompt_tokens

    def _extract_openai_total_tokens(
        self,
        response: CreateEmbeddingResponse,
    ) -> int | None:
        """
        Extracts the provider-reported total token count from an OpenAI embeddings response.

        Args:
            response: OpenAI embeddings response object returned by the provider SDK.

        Returns:
            Provider-reported total token count, or None when unavailable.
        """
        usage = response.usage
        if usage is None:
            # Early return because the provider response did not include usage data.
            return None
        # Normal return with the provider-reported total token count.
        return usage.total_tokens
