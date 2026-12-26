# ruff: noqa: E402

# test_google_omni_videos.py
"""
Tests for Gemini Omni Flash video generation over the Interactions API, and
for the video download on Vertex AI, where the answer holds the video itself.
"""

from __future__ import annotations

import base64
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest

pytest.importorskip("google.genai")

from google.genai import errors as gerr
from google.genai import types

from ai_api_unified import request_cost_scope
from ai_api_unified.ai_base import (
    AIBaseVideoProperties,
    AIMediaReference,
    AIVideoGenerationJob,
    AIVideoGenerationStatus,
)
from ai_api_unified.ai_provider_exceptions import (
    AiProviderConfigurationError,
    AiProviderRequestError,
)
from ai_api_unified.videos.ai_google_gemini_videos import (
    AIGoogleGeminiVideoProperties,
    AIGoogleGeminiVideos,
)
from ai_api_unified.videos.google_omni_video import (
    call_interactions,
    is_omni_model,
    omni_operation,
)

STR_OMNI: str = "gemini-omni-1.2-flash"
STR_VEO: str = "veo-3.1-lite-generate-001"
BYTES_VIDEO: bytes = b"\x00\x00\x00\x18ftypmp42"
IMAGE: AIMediaReference = AIMediaReference(bytes_data=b"ABC", mime_type="image/jpeg")
DICT_IMAGE: dict[str, str] = {
    "type": "image",
    "data": "QUJD",
    "mime_type": "image/jpeg",
}


def _interaction(str_status: str = "in_progress", data: bytes | None = None) -> Any:
    return SimpleNamespace(
        id="v1_abc",
        status=str_status,
        output_video=(
            SimpleNamespace(
                data=base64.b64encode(data).decode("ascii"), mime_type="video/mp4"
            )
            if data is not None
            else None
        ),
    )


def _engine(model: str | None = None) -> Any:
    with patch.object(AIGoogleGeminiVideos, "get_client", return_value=Mock()):
        engine: Any = AIGoogleGeminiVideos(model=model)
    engine.initial_delay = 0.0
    engine.max_jitter = 0.0
    engine.client.interactions.create.return_value = _interaction()
    return engine


def _request(properties: AIBaseVideoProperties) -> dict[str, Any]:
    engine: Any = _engine()
    engine.submit_video_generation("A boat.", properties)
    return engine.client.interactions.create.call_args.kwargs


def _properties(**fields: Any) -> AIGoogleGeminiVideoProperties:
    return AIGoogleGeminiVideoProperties(**fields)


class TestRequest:
    def test_omni_is_the_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("VIDEO_MODEL_NAME", raising=False)
        assert AIGoogleGeminiVideos.DEFAULT_VIDEO_MODEL == STR_OMNI
        assert STR_OMNI in _engine(STR_OMNI).list_model_names()
        assert is_omni_model(STR_OMNI) and not is_omni_model(STR_VEO)

    def test_a_text_prompt(self, tmp_path: Path) -> None:
        kwargs = _request(
            AIBaseVideoProperties(
                duration_seconds=3, aspect_ratio="9:16", output_dir=tmp_path
            )
        )
        assert kwargs == {
            "model": STR_OMNI,
            "input": [{"type": "text", "text": "A boat."}],
            "response_format": {
                "type": "video",
                "aspect_ratio": "9:16",
                "resolution": "720p",
                "duration": "3s",
            },
            "background": True,
            "store": True,
        }

    @pytest.mark.parametrize(
        ("dict_images", "int_images", "str_task"),
        [
            ({"image": IMAGE}, 1, "image_to_video"),
            ({"reference_images": [IMAGE, IMAGE]}, 2, "reference_to_video"),
            # Each task takes one arrangement, so a mix is left to the model.
            ({"image": IMAGE, "last_frame_image": IMAGE}, 2, None),
            ({"image": IMAGE, "reference_images": [IMAGE]}, 2, None),
        ],
    )
    def test_images_come_before_the_prompt(
        self, dict_images: dict[str, Any], int_images: int, str_task: str | None
    ) -> None:
        kwargs = _request(_properties(**dict_images))
        assert kwargs["input"] == [
            *[DICT_IMAGE] * int_images,
            {"type": "text", "text": "A boat."},
        ]
        assert kwargs.get("generation_config") == (
            {"video_config": {"task": str_task}} if str_task else None
        )

    def test_an_image_google_holds_is_sent_by_uri(self) -> None:
        kwargs = _request(
            _properties(image=AIMediaReference(remote_uri="gs://b/boat.png"))
        )
        assert kwargs["input"][0]["uri"] == "gs://b/boat.png"
        assert "data" not in kwargs["input"][0]

    @pytest.mark.parametrize(
        ("dict_fields", "str_message"),
        [
            ({"seed": 7}, "seed"),
            ({"negative_prompt": "text"}, "negative_prompt"),
            ({"generate_audio": False}, "generate_audio=False"),
            ({"person_generation": "allow_adult"}, "person_generation"),
            (
                {"source_video": AIMediaReference(remote_uri="gs://b/v.mp4")},
                "source_video",
            ),
            ({"num_videos": 2}, "one video per request"),
            ({"download_outputs": False}, "download_outputs"),
            ({"duration_seconds": 2}, "3 to 15 seconds"),
            ({"duration_seconds": 16}, "3 to 15 seconds"),
            ({"last_frame_image": IMAGE}, "first frame"),
            ({"reference_images": [IMAGE] * 7}, "up to 6"),
        ],
    )
    def test_what_omni_cannot_do_is_refused_before_it_is_billed(
        self, dict_fields: dict[str, Any], str_message: str
    ) -> None:
        engine = _engine()
        with pytest.raises(ValueError, match=str_message):
            engine.submit_video_generation("A boat.", _properties(**dict_fields))
        engine.client.interactions.create.assert_not_called()


class TestLifecycle:
    def test_the_video_is_polled_and_saved(self, tmp_path: Path) -> None:
        engine = _engine()
        engine.client.interactions.get.side_effect = [
            _interaction(),
            _interaction("completed", BYTES_VIDEO),
            _interaction("completed", BYTES_VIDEO),
        ]
        result = engine.generate_video(
            "A boat.",
            AIBaseVideoProperties(
                duration_seconds=3, poll_interval_seconds=1, output_dir=tmp_path
            ),
        )
        assert result.job.status is AIVideoGenerationStatus.COMPLETED
        assert result.job.provider_job_id == "v1_abc"
        assert result.artifacts[0].read_bytes() == BYTES_VIDEO
        assert result.artifacts[0].duration_seconds == 3
        engine.client.interactions.get.assert_called_with("v1_abc")
        engine.client.files.download.assert_not_called()

    def test_a_video_is_costed_once(self, tmp_path: Path) -> None:
        engine = _engine()
        interaction = _interaction("completed", BYTES_VIDEO)
        interaction.usage = SimpleNamespace(
            total_input_tokens=17,
            total_output_tokens=5_793,
            total_thought_tokens=364,
            total_tokens=6_174,
        )
        engine.client.interactions.get.return_value = interaction
        properties = AIBaseVideoProperties(output_dir=tmp_path)
        with request_cost_scope("unit") as scope:
            result = engine.generate_video("A boat.", properties)
            engine.download_video_result(result.job)
        assert scope.report is not None
        # 17 in at $1.50/1M, 5793 of video at $12.00, 364 of thinking at $9.00.
        assert scope.report.total_usd == Decimal("0.0728175")
        assert scope.report.billed_calls == 1
        assert scope.report.unpriced_calls == 0

    def test_a_video_with_no_usage_is_unpriced_once(self, tmp_path: Path) -> None:
        engine = _engine()
        interaction = _interaction("completed", BYTES_VIDEO)
        interaction.usage = None
        engine.client.interactions.get.return_value = interaction
        properties = AIBaseVideoProperties(output_dir=tmp_path)
        with request_cost_scope("unit") as scope:
            result = engine.generate_video("A boat.", properties)
            engine.download_video_result(result.job)
        assert scope.report is not None
        # The submit and the second download are free; the first fetch is
        # where Google's charge would have been reported.
        assert scope.report.billed_calls == 1
        assert scope.report.unpriced_calls == 1

    @pytest.mark.parametrize("str_status", ["failed", "cancelled", "incomplete"])
    def test_a_run_that_ended_without_a_video_failed(self, str_status: str) -> None:
        engine = _engine()
        engine.client.interactions.get.return_value = _interaction(str_status)
        job = engine.get_video_generation_job("v1_abc")
        assert job.status is AIVideoGenerationStatus.FAILED
        assert str_status in (job.error_message or "")

    def test_a_withheld_video_is_an_error(self) -> None:
        operation = omni_operation(_interaction("completed"))
        assert operation.done and operation.response is not None
        assert operation.response.generated_videos == []
        engine = _engine()
        engine.client.interactions.get.return_value = _interaction("completed")
        with pytest.raises(ValueError, match="no generated videos"):
            engine.download_video_result("v1_abc")


class TestAJobFromAnotherModel:
    """A client reads a job where its own model keeps it."""

    def test_a_veo_job_on_an_omni_client(self) -> None:
        engine = _engine(STR_OMNI)
        engine.client.operations.get.return_value = types.GenerateVideosOperation(
            name="models/veo/operations/op", done=False
        )
        saved = AIVideoGenerationJob(
            job_id="google-gemini:models/veo/operations/op",
            provider_job_id="models/veo/operations/op",
            status=AIVideoGenerationStatus.RUNNING,
            provider_engine="google-gemini",
            provider_model_name=STR_VEO,
        )
        for job in (saved, saved.provider_job_id):
            engine.get_video_generation_job(job)
        assert engine.client.operations.get.call_count == 2
        engine.client.interactions.get.assert_not_called()
        assert engine.get_video_generation_job(saved).provider_model_name == STR_VEO

    def test_an_omni_job_on_a_veo_client(self) -> None:
        submitted = _engine(STR_OMNI).submit_video_generation("A boat.")
        engine = _engine(STR_VEO)
        engine.client.interactions.get.return_value = _interaction()
        job = engine.get_video_generation_job(submitted)
        assert job.provider_model_name == STR_OMNI
        engine.client.operations.get.assert_not_called()

    def test_it_is_priced_as_the_model_that_made_it(self, tmp_path: Path) -> None:
        submitted = _engine(STR_OMNI).submit_video_generation(
            "A boat.", AIBaseVideoProperties(output_dir=tmp_path)
        )
        engine = _engine(STR_VEO)
        interaction = _interaction("completed", BYTES_VIDEO)
        interaction.usage = SimpleNamespace(
            total_input_tokens=0, total_output_tokens=1_000, total_thought_tokens=0
        )
        engine.client.interactions.get.return_value = interaction
        with request_cost_scope("unit") as scope:
            engine.download_video_result(engine.get_video_generation_job(submitted))
        assert scope.report is not None
        assert scope.report.total_usd == Decimal("0.012")
        assert scope.report.unpriced_calls == 0


class _InteractionsError(Exception):
    """The Interactions API's errors, which are not google.genai.errors."""

    def __init__(self, int_status: int, str_message: str) -> None:
        super().__init__(str_message)
        self.status_code: int = int_status


class TestErrors:
    @pytest.mark.parametrize(
        ("int_status", "type_error"),
        [(400, gerr.ClientError), (404, gerr.ClientError), (503, gerr.ServerError)],
    )
    def test_http_failures_become_the_sdks_usual_errors(
        self, int_status: int, type_error: type[Exception]
    ) -> None:
        failed = _InteractionsError(int_status, "No.")
        with pytest.raises(type_error) as raised:
            call_interactions(Mock(side_effect=failed))
        assert raised.value.code == int_status  # type: ignore[attr-defined]
        assert raised.value.__cause__ is failed

    @pytest.mark.parametrize(
        "error", [TimeoutError("slow"), gerr.ClientError(400, {"error": {}})]
    )
    def test_anything_else_is_raised_as_it_is(self, error: Exception) -> None:
        with pytest.raises(type(error)) as raised:
            call_interactions(Mock(side_effect=error))
        assert raised.value is error

    def test_a_busy_service_is_retried(self) -> None:
        engine = _engine()
        engine.client.interactions.create.side_effect = [
            _InteractionsError(503, "Busy."),
            _interaction(),
        ]
        job = engine.submit_video_generation("A boat.")
        assert job.status is AIVideoGenerationStatus.RUNNING
        assert engine.client.interactions.create.call_count == 2

    def test_an_unknown_model_is_a_request_error(self) -> None:
        engine = _engine("gemini-omni-9")
        engine.client.interactions.create.side_effect = _InteractionsError(
            404, "Model 'gemini-omni-9' not found."
        )
        with pytest.raises((AiProviderRequestError, RuntimeError), match="404"):
            engine.submit_video_generation("A boat.")
        assert engine.client.interactions.create.call_count == 1


class TestVeoOnVertex:
    def test_a_video_in_the_answer_is_not_fetched(self, tmp_path: Path) -> None:
        # The SDK refuses files.download on a Vertex client.
        engine = _engine(STR_VEO)
        engine.client.files.download.side_effect = ValueError("Developer client only")
        operation = types.GenerateVideosOperation(
            name="op",
            done=True,
            response=types.GenerateVideosResponse(
                generated_videos=[
                    types.GeneratedVideo(video=types.Video(video_bytes=BYTES_VIDEO))
                ]
            ),
        )
        engine.client.models.generate_videos.return_value = operation
        engine.client.operations.get.return_value = operation
        result = engine.generate_video(
            "A boat.", AIBaseVideoProperties(output_dir=tmp_path)
        )
        assert result.artifacts[0].read_bytes() == BYTES_VIDEO

    def test_a_bucket_needs_download_outputs_off(self) -> None:
        engine = _engine(STR_VEO)
        with pytest.raises(ValueError, match="download_outputs=False"):
            engine.submit_video_generation(
                "A boat.", _properties(output_gcs_uri="gs://b/out/")
            )
        engine.client.models.generate_videos.assert_not_called()

    @pytest.mark.parametrize(
        "str_model", ["veo-3.1-lite-generate-preview", "veo-3.0-generate-001"]
    )
    def test_a_retired_model_names_omni(self, str_model: str) -> None:
        with pytest.raises(AiProviderConfigurationError, match=STR_OMNI):
            _engine(str_model)
