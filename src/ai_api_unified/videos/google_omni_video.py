"""
Gemini Omni Flash video generation over Google's Interactions API.

Omni replaced Veo on the Gemini Developer API on 2026-10-22. Veo answers
`models.generate_videos` with a long-running operation; Omni runs as a
background interaction, which holds the finished video inline. These helpers
build the Omni request and present its interaction as the same operation type,
so AIGoogleGeminiVideos submits, polls, and downloads either one.

Google has to keep a background interaction for it to be polled, so the prompt
and the video stay on its servers for the Interactions API's retention period.
"""

from __future__ import annotations

import base64
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar

from google.genai import errors as gerr
from google.genai import types

if TYPE_CHECKING:
    from ai_api_unified.ai_base import AIMediaReference
    from ai_api_unified.videos.ai_google_gemini_videos import (
        AIGoogleGeminiVideoProperties,
    )

T = TypeVar("T")

STR_OMNI_MODEL_PREFIX: str = "gemini-omni"
INT_OMNI_MIN_SECONDS: int = 3
INT_OMNI_MAX_SECONDS: int = 15
INT_OMNI_MAX_REFERENCE_IMAGES: int = 6
STR_TASK_IMAGE_TO_VIDEO: str = "image_to_video"
STR_TASK_REFERENCE_TO_VIDEO: str = "reference_to_video"
STR_STATUS_COMPLETED: str = "completed"
STR_USAGE_METADATA_KEY: str = "usage"
# Statuses of an interaction that is still working.
FROZENSET_RUNNING_STATUSES: frozenset[str] = frozenset({"in_progress", "queued"})
# Veo settings the Interactions API has no field for.
TUPLE_UNSUPPORTED_PROPERTIES: tuple[str, ...] = (
    "seed",
    "negative_prompt",
    "enhance_prompt",
    "person_generation",
    "output_gcs_uri",
    "compression_quality",
    "source_video",
)


def is_omni_model(str_model: str) -> bool:
    """True for a model that generates video through the Interactions API."""
    # Normal return with the prefix check.
    return str_model.strip().lower().startswith(STR_OMNI_MODEL_PREFIX)


def validate_omni_properties(properties: AIGoogleGeminiVideoProperties) -> None:
    """
    Refuses settings Omni cannot honor, before anything is billed.

    Raises:
        ValueError: Names the setting and, where there is one, the alternative.
    """
    list_unsupported: list[str] = [
        str_name
        for str_name in TUPLE_UNSUPPORTED_PROPERTIES
        if getattr(properties, str_name) is not None
    ]
    if properties.generate_audio is False:
        list_unsupported.append("generate_audio=False")
    if list_unsupported:
        raise ValueError(
            "Gemini Omni Flash does not support "
            f"{', '.join(list_unsupported)}. Describe what you want in the "
            "prompt instead, or use a Veo model with Google service-account "
            "auth."
        )
    if properties.num_videos != 1:
        raise ValueError(
            "Gemini Omni Flash makes one video per request; submit one job per "
            f"video (received num_videos={properties.num_videos})."
        )
    if not properties.download_outputs:
        raise ValueError(
            "Gemini Omni Flash returns the video itself and no URL, so "
            "download_outputs must be True."
        )
    int_seconds: int | None = properties.duration_seconds
    if int_seconds is not None and not (
        INT_OMNI_MIN_SECONDS <= int_seconds <= INT_OMNI_MAX_SECONDS
    ):
        raise ValueError(
            f"Gemini Omni Flash makes videos of {INT_OMNI_MIN_SECONDS} to "
            f"{INT_OMNI_MAX_SECONDS} seconds (received {int_seconds})."
        )
    if properties.last_frame_image is not None and properties.image is None:
        raise ValueError("last_frame_image needs image, the first frame, as well.")
    if len(properties.reference_images) > INT_OMNI_MAX_REFERENCE_IMAGES:
        raise ValueError(
            f"Gemini Omni Flash takes up to {INT_OMNI_MAX_REFERENCE_IMAGES} "
            f"reference images (received {len(properties.reference_images)})."
        )


def _image_input(media_reference: AIMediaReference) -> dict[str, Any]:
    """One image as an Interactions API input item."""
    str_mime_type: str = media_reference.mime_type or "image/png"
    if media_reference.remote_uri is not None:
        # Early return with the image Google already holds.
        return {
            "type": "image",
            "uri": media_reference.remote_uri.strip(),
            "mime_type": str_mime_type,
        }
    # Normal return with the image inline.
    return {
        "type": "image",
        "data": base64.b64encode(media_reference.read_bytes()).decode("ascii"),
        "mime_type": str_mime_type,
    }


def build_omni_request(
    *,
    str_model: str,
    str_prompt: str,
    properties: AIGoogleGeminiVideoProperties,
) -> dict[str, Any]:
    """
    Builds the `interactions.create` arguments for one video.

    Args:
        str_model: The Omni model id.
        str_prompt: The caller's prompt.
        properties: Settings that passed validate_omni_properties.

    Returns:
        Keyword arguments for a background interaction that can be polled.
    """
    dict_format: dict[str, Any] = {
        "type": "video",
        "aspect_ratio": properties.aspect_ratio,
        "resolution": properties.resolution,
    }
    if properties.duration_seconds is not None:
        dict_format["duration"] = f"{properties.duration_seconds}s"
    # First frame, last frame, then references, as Google's guide orders them.
    list_images: list[AIMediaReference] = [
        media_reference
        for media_reference in (
            properties.image,
            properties.last_frame_image,
            *properties.reference_images,
        )
        if media_reference is not None
    ]
    dict_request: dict[str, Any] = {
        "model": str_model,
        "input": [
            *[_image_input(media_reference) for media_reference in list_images],
            {"type": "text", "text": str_prompt},
        ],
        "response_format": {
            str_key: value
            for str_key, value in dict_format.items()
            if value is not None
        },
        "background": True,
        "store": True,
    }
    str_task: str | None = None
    if properties.image is not None and len(list_images) == 1:
        str_task = STR_TASK_IMAGE_TO_VIDEO
    elif properties.image is None and properties.reference_images:
        str_task = STR_TASK_REFERENCE_TO_VIDEO
    if str_task is not None:
        # The task fixes what the images are for. Left out when the request
        # mixes them, since each task accepts one arrangement.
        dict_request["generation_config"] = {"video_config": {"task": str_task}}
    # Normal return with the request.
    return dict_request


def call_interactions(callable_call: Callable[[], T]) -> T:
    """
    Runs one Interactions API call, raising the SDK's usual error types.

    That API has exception classes of its own, outside `genai.errors`. Their
    HTTP failures are raised as ClientError or ServerError, so the engine's
    retries and messages treat them like any other Google failure.
    """
    try:
        # Normal return with the call's result.
        return callable_call()
    except gerr.APIError:
        raise
    except Exception as exception:
        status_code: Any = getattr(exception, "status_code", None)
        if not isinstance(status_code, int):
            raise
        type_error: type[gerr.APIError] = (
            gerr.ServerError if status_code >= 500 else gerr.ClientError
        )
        raise type_error(
            status_code, {"error": {"code": status_code, "message": str(exception)}}
        ) from exception


@dataclass(frozen=True)
class OmniUsage:
    """The tokens one finished video is billed for."""

    int_input_tokens: int | None = None
    int_output_tokens: int | None = None
    # The share of the output that was thinking, which has its own price.
    int_thinking_tokens: int | None = None
    int_total_tokens: int | None = None


def _omni_usage(interaction: Any) -> OmniUsage:
    """The interaction's billed tokens; thinking counts as output."""
    usage: Any = getattr(interaction, "usage", None)

    def _count(str_name: str) -> int | None:
        value: Any = getattr(usage, str_name, None)
        return value if isinstance(value, int) else None

    int_video: int | None = _count("total_output_tokens")
    int_thinking: int | None = _count("total_thought_tokens")
    # Normal return with each count Google reported.
    return OmniUsage(
        int_input_tokens=_count("total_input_tokens"),
        int_output_tokens=(
            None
            if int_video is None and int_thinking is None
            else (int_video or 0) + (int_thinking or 0)
        ),
        int_thinking_tokens=int_thinking,
        int_total_tokens=_count("total_tokens"),
    )


def omni_operation(interaction: Any) -> types.GenerateVideosOperation:
    """
    Presents an interaction as the operation the Veo path works with.

    Args:
        interaction: The created or fetched interaction.

    Returns:
        An operation named by the interaction id: running, failed with the
        interaction's status, or done with the video's bytes and, in
        `metadata["usage"]`, the OmniUsage it is billed for.
    """
    status: Any = getattr(interaction, "status", None)
    str_status: str = str(getattr(status, "value", status) or "").lower()
    str_id: str = str(interaction.id)
    if str_status in FROZENSET_RUNNING_STATUSES:
        # Early return while Google is still generating.
        return types.GenerateVideosOperation(name=str_id, done=False)
    if str_status != STR_STATUS_COMPLETED:
        # Early return: failed, cancelled, or incomplete.
        return types.GenerateVideosOperation(
            name=str_id,
            done=True,
            error={"message": f"The video interaction ended as {str_status!r}."},
        )
    video: Any = getattr(interaction, "output_video", None)
    str_data: str = str(getattr(video, "data", None) or "")
    list_videos: list[types.GeneratedVideo] = []
    if str_data:
        list_videos.append(
            types.GeneratedVideo(
                video=types.Video(
                    video_bytes=base64.b64decode(str_data),
                    mime_type=str(getattr(video, "mime_type", None) or "video/mp4"),
                )
            )
        )
    # Normal return with the finished video; none when a filter withheld it.
    return types.GenerateVideosOperation(
        name=str_id,
        done=True,
        metadata={STR_USAGE_METADATA_KEY: _omni_usage(interaction)},
        response=types.GenerateVideosResponse(generated_videos=list_videos),
    )
