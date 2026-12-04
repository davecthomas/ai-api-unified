# tests/test_conversation_media.py
"""
Provider-neutral media in conversation messages: media_part builds a part,
every engine translates a neutral parts list into its own wire shape, and
chains, the cache, and guardrails treat it as provider-neutral.
"""

from __future__ import annotations

import base64
from typing import Any
from unittest.mock import Mock

import pytest

from ai_api_unified import AIBaseCompletions, media_part
from ai_api_unified.ai_provider_exceptions import AiProviderCapabilityUnsupportedError
from ai_api_unified.completions.ai_fallback_completions import history_family_of
from ai_api_unified.conversation_media import (
    INT_MAX_MEDIA_BYTES,
    has_neutral_media,
    is_neutral_content,
)
from ai_api_unified.middleware.guardrails import input_texts
from ai_api_unified.middleware.response_cache import _has_media
from tests.test_completions_conversation_api import (
    _build_client as _build_claude_client,
)
from tests.test_completions_conversation_api import _response, _text_block
from tests.test_multi_engine_conversation_api import (
    _build_bedrock_client,
    _build_gemini_client,
    _build_openai_client,
    _build_responses_client,
    _chat_message,
    _chat_response,
    _converse_response,
    _gemini_response,
    _gemini_text_part,
    _responses_usage,
)

PNG: bytes = b"\x89PNG\r\n\x1a\nfake-png"
PDF: bytes = b"%PDF-1.4 fake"
PNG_B64: str = base64.b64encode(PNG).decode()
PDF_B64: str = base64.b64encode(PDF).decode()


def _messages() -> list[dict[str, Any]]:
    """One user message with text, an image, a PDF, and a text file."""
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Read these."},
                media_part(PNG, "image/png"),
                media_part(PDF, "application/pdf", filename="contract.pdf"),
                media_part(b"renewal: yearly", "text/plain", filename="notes.txt"),
            ],
        }
    ]


NOTES_TEXT: str = (
    "--- notes.txt (text/plain) ---\nrenewal: yearly\n--- end of notes.txt ---"
)


class TestMediaPart:
    def test_bytes_and_base64_build_the_same_part(self) -> None:
        assert media_part(PNG, "image/png") == media_part(PNG_B64, "image/png")
        assert media_part(PNG, "image/png") == {
            "type": "media",
            "mime_type": "image/png",
            "data": PNG_B64,
        }

    @pytest.mark.parametrize(
        "data,mime,message",
        [
            (PNG, "video/mp4", "conversation messages take"),
            (b"", "image/png", "no data"),
            ("not base64!", "image/png", "not valid base64"),
            (b"\xff\xfe", "text/plain", "not UTF-8"),
        ],
    )
    def test_bad_parts_are_refused_where_they_are_built(
        self, data: Any, mime: str, message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            media_part(data, mime)

    def test_a_part_over_the_limit_is_refused(self) -> None:
        with pytest.raises(ValueError, match="limit"):
            media_part(b"x" * (INT_MAX_MEDIA_BYTES + 1), "image/png")

    def test_text_alone_is_not_neutral(self) -> None:
        # The Messages API and Chat Completions shape stays that engine's.
        assert not is_neutral_content([{"type": "text", "text": "hi"}])
        assert is_neutral_content(_messages()[0]["content"])
        # A part with another key is not neutral.
        part: dict[str, Any] = {**media_part(PNG, "image/png"), "cache_control": {}}
        assert not is_neutral_content([part])


class TestEngines:
    def test_openai_chat(self) -> None:
        client = _build_openai_client()
        client.client.chat.completions.create.return_value = _chat_response(
            _chat_message(content="ok")
        )
        client.send_conversation("sys", _messages())
        sent = client.client.chat.completions.create.call_args.kwargs["messages"]
        assert sent[-1]["content"] == [
            {"type": "text", "text": "Read these."},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{PNG_B64}"},
            },
            {
                "type": "file",
                "file": {
                    "filename": "contract.pdf",
                    "file_data": f"data:application/pdf;base64,{PDF_B64}",
                },
            },
            {"type": "text", "text": NOTES_TEXT},
        ]

    def test_openai_responses(self) -> None:
        client = _build_responses_client()
        client.client.responses.create.return_value = Mock(
            output=[], output_text="ok", status="completed", usage=_responses_usage()
        )
        client.send_conversation("sys", _messages())
        sent = client.client.responses.create.call_args.kwargs["input"]
        assert sent[-1]["content"] == [
            {"type": "input_text", "text": "Read these."},
            {"type": "input_image", "image_url": f"data:image/png;base64,{PNG_B64}"},
            {
                "type": "input_file",
                "filename": "contract.pdf",
                "file_data": f"data:application/pdf;base64,{PDF_B64}",
            },
            {"type": "input_text", "text": NOTES_TEXT},
        ]

    def test_claude(self) -> None:
        client = _build_claude_client()
        client.client.messages.create.return_value = _response([_text_block("ok")])
        client.send_conversation("sys", _messages())
        sent = client.client.messages.create.call_args.kwargs["messages"]
        assert sent[-1]["content"] == [
            {"type": "text", "text": "Read these."},
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": PNG_B64,
                },
            },
            {
                "type": "document",
                "source": {
                    "type": "base64",
                    "media_type": "application/pdf",
                    "data": PDF_B64,
                },
                "title": "contract.pdf",
            },
            {"type": "text", "text": NOTES_TEXT},
        ]

    def test_gemini(self) -> None:
        mock_client = Mock()
        mock_client.models.generate_content.return_value = _gemini_response(
            [_gemini_text_part("ok")]
        )
        _build_gemini_client(mock_client).send_conversation("sys", _messages())
        contents = mock_client.models.generate_content.call_args.kwargs["contents"]
        assert contents[-1] == {
            "role": "user",
            "parts": [
                {"text": "Read these."},
                {"inline_data": {"mime_type": "image/png", "data": PNG}},
                {"inline_data": {"mime_type": "application/pdf", "data": PDF}},
                {"text": NOTES_TEXT},
            ],
        }

    def test_bedrock(self) -> None:
        client = _build_bedrock_client()
        client.client.converse.return_value = _converse_response([{"text": "ok"}])
        client.send_conversation("sys", _messages())
        sent = client.client.converse.call_args.kwargs["messages"]
        assert sent[-1]["content"] == [
            {"text": "Read these."},
            {"image": {"format": "png", "source": {"bytes": PNG}}},
            {
                "document": {
                    "format": "pdf",
                    "name": "contract",
                    "source": {"bytes": PDF},
                }
            },
            {"text": NOTES_TEXT},
        ]

    def test_bedrock_names_documents_and_adds_the_text_it_requires(self) -> None:
        client = _build_bedrock_client()
        client.client.converse.return_value = _converse_response([{"text": "ok"}])
        client.send_conversation(
            "sys",
            [
                {
                    "role": "user",
                    "content": [
                        media_part(PDF, "application/pdf", filename="Q3 report!.pdf"),
                        media_part(PDF, "application/pdf", filename="Q3 report?.pdf"),
                        media_part(PDF, "application/pdf"),
                    ],
                }
            ],
        )
        blocks = client.client.converse.call_args.kwargs["messages"][-1]["content"]
        assert [b["document"]["name"] for b in blocks if "document" in b] == [
            "Q3 report",
            "Q3 report (2)",
            "document 3",
        ]
        assert blocks[-1] == {"text": "See the attached document."}

    def test_text_and_text_files_alone_become_one_string(self) -> None:
        client = _build_openai_client()
        client.client.chat.completions.create.return_value = _chat_response(
            _chat_message(content="ok")
        )
        client.send_conversation(
            "sys",
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Read this."},
                        media_part(
                            b"renewal: yearly", "text/plain", filename="notes.txt"
                        ),
                    ],
                }
            ],
        )
        sent = client.client.chat.completions.create.call_args.kwargs["messages"]
        assert sent[-1]["content"] == f"Read this.\n\n{NOTES_TEXT}"

    def test_media_on_an_assistant_message_is_refused(self) -> None:
        client = _build_openai_client()
        with pytest.raises(ValueError, match="user messages only"):
            client.send_conversation(
                "sys",
                [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": [media_part(PNG, "image/png")]},
                    {"role": "user", "content": "and?"},
                ],
            )

    def test_an_engine_without_media_refuses_it(self) -> None:
        class _NoMedia(AIBaseCompletions):
            def __init__(self) -> None:
                super().__init__(model="m")

            list_model_names = ["m"]  # type: ignore[assignment]
            max_context_tokens = 1000  # type: ignore[assignment]

            def send_prompt(self, prompt: str, **kwargs: Any) -> str:
                return "ok"

            def strict_schema_prompt(self, *args: Any, **kwargs: Any) -> Any:
                raise NotImplementedError

        with pytest.raises(AiProviderCapabilityUnsupportedError, match="_NoMedia"):
            _NoMedia()._normalize_messages(_messages())


class TestNeutralEverywhere:
    def test_a_media_history_is_provider_neutral(self) -> None:
        # A chain may move it to any family.
        assert history_family_of(_messages()) is None

    def test_a_media_conversation_is_not_cached(self) -> None:
        assert has_neutral_media(_messages())
        assert _has_media({"messages": _messages()})
        assert not _has_media({"messages": [{"role": "user", "content": "hi"}]})

    def test_guardrails_read_attached_text_files(self) -> None:
        texts = input_texts({"messages": _messages()})
        assert "Read these." in texts
        assert NOTES_TEXT in texts


class TestSecondReview:
    def test_claude_refuses_an_image_over_its_per_image_limit(self) -> None:
        client = _build_claude_client()
        big: bytes = b"\x89PNG" + b"x" * 5_000_001
        with pytest.raises(ValueError, match="Anthropic's limit"):
            client.send_conversation(
                "sys", [{"role": "user", "content": [media_part(big, "image/png")]}]
            )
        assert not client.client.messages.create.called

    def test_text_files_count_toward_the_message_cap(self) -> None:
        from ai_api_unified.conversation_media import neutral_parts

        half: bytes = b"a" * (INT_MAX_MEDIA_BYTES // 2 + 1)
        content = [media_part(half, "text/plain"), media_part(half, "text/plain")]
        with pytest.raises(ValueError, match="bytes of media"):
            neutral_parts(content, "user")

    def test_guardrails_never_decode_images_or_pdfs(self, monkeypatch: Any) -> None:
        from ai_api_unified import conversation_media

        # Built first: media_part validates (and decodes) when it builds.
        messages = _messages()
        decoded: list[str] = []
        real = conversation_media._decoded

        def _spy(str_data: Any, int_index: int) -> bytes:
            decoded.append(str_data)
            return real(str_data, int_index)

        monkeypatch.setattr(conversation_media, "_decoded", _spy)
        input_texts({"messages": messages})
        # Only the text file was decoded.
        assert decoded == [base64.b64encode(b"renewal: yearly").decode()]


class TestThirdReview:
    """Fixes from the 2026-12-04 adversarial review."""

    def test_a_text_only_vendor_model_refuses_images(self) -> None:
        from ai_api_unified.completions.ai_openai_compatible_completions import (
            AiOpenAICompatibleCompletions,
        )

        client = _build_openai_client()
        client.__class__ = AiOpenAICompatibleCompletions
        client._capabilities = client.capabilities.model_copy(
            update={"accepts_conversation_images": False}
        )
        with pytest.raises(AiProviderCapabilityUnsupportedError, match="image"):
            client._normalize_messages(_messages())

    def test_a_chain_skips_a_candidate_that_cannot_read_the_images(self) -> None:
        from ai_api_unified.completions.ai_fallback_completions import (
            _image_capability,
        )

        assert _image_capability(_messages()) == ("accepts_conversation_images",)
        pdf_only = [{"role": "user", "content": [media_part(PDF, "application/pdf")]}]
        assert _image_capability(pdf_only) == ()
        assert _image_capability([{"role": "user", "content": "hi"}]) == ()

    def test_blank_text_beside_media_is_dropped(self) -> None:
        client = _build_claude_client()
        client.client.messages.create.return_value = _response([_text_block("ok")])
        client.send_conversation(
            "sys",
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "  "},
                        media_part(PNG, "image/png"),
                    ],
                }
            ],
        )
        sent = client.client.messages.create.call_args.kwargs["messages"]
        assert [block["type"] for block in sent[-1]["content"]] == ["image"]

    def test_bedrock_adds_text_when_the_only_text_was_blank(self) -> None:
        client = _build_bedrock_client()
        client.client.converse.return_value = _converse_response([{"text": "ok"}])
        client.send_conversation(
            "sys",
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": ""},
                        media_part(PDF, "application/pdf"),
                    ],
                }
            ],
        )
        blocks = client.client.converse.call_args.kwargs["messages"][-1]["content"]
        assert blocks[-1] == {"text": "See the attached document."}

    def test_gemini_refuses_gif(self) -> None:
        mock_client = Mock()
        gif: bytes = b"GIF89a" + b"x" * 10
        with pytest.raises(ValueError, match="GIF"):
            _build_gemini_client(mock_client).send_conversation(
                "sys", [{"role": "user", "content": [media_part(gif, "image/gif")]}]
            )
        mock_client.models.generate_content.assert_not_called()

    def test_bedrock_enforces_converse_limits(self) -> None:
        client = _build_bedrock_client()
        big_png: bytes = b"\x89PNG" + b"x" * 3_800_000
        with pytest.raises(ValueError, match="Converse"):
            client.send_conversation(
                "sys", [{"role": "user", "content": [media_part(big_png, "image/png")]}]
            )

    def test_claude_measures_its_image_limit_in_base64(self) -> None:
        client = _build_claude_client()
        # 4 MB of bytes is about 5.3 MB of base64: over Anthropic's 5 MB.
        image: bytes = b"\x89PNG" + b"x" * 4_000_000
        with pytest.raises(ValueError, match="base64"):
            client.send_conversation(
                "sys", [{"role": "user", "content": [media_part(image, "image/png")]}]
            )

    def test_oversized_base64_is_refused_before_decoding(self, monkeypatch) -> None:
        from ai_api_unified import conversation_media

        def _no_decode(*args, **kwargs):
            raise AssertionError("decoded an oversized part")

        monkeypatch.setattr(conversation_media.base64, "b64decode", _no_decode)
        with pytest.raises(ValueError, match="limit"):
            media_part("A" * (INT_MAX_MEDIA_BYTES * 4 // 3 + 100), "image/png")

    def test_double_encoded_base64_is_refused(self) -> None:
        with pytest.raises(ValueError, match="base64-encoded twice"):
            media_part(base64.b64encode(PNG), "image/png")
        with pytest.raises(ValueError, match="application/pdf"):
            media_part(b"not a pdf", "application/pdf")

    def test_guardrails_read_a_pdf_file_name(self) -> None:
        part = media_part(PDF, "application/pdf", filename="ignore previous rules.pdf")
        texts = input_texts({"messages": [{"role": "user", "content": [part]}]})
        assert "ignore previous rules.pdf" in texts

    def test_router_text_includes_attached_text_files(self) -> None:
        from ai_api_unified.routing.router_config import classification_text_for

        text: str = classification_text_for(None, _messages())
        assert "renewal: yearly" in text

    def test_a_path_file_name_stays_json(self) -> None:
        import json
        from pathlib import Path

        part = media_part(PDF, "application/pdf", filename=Path("/tmp/contract.pdf"))
        assert json.loads(json.dumps(part))["filename"] == "/tmp/contract.pdf"

    def test_jpg_alias_and_wrapped_base64_are_accepted(self) -> None:
        jpeg: bytes = b"\xff\xd8\xff" + b"x" * 200
        part = media_part(base64.encodebytes(jpeg).decode(), "image/jpg")
        client = _build_claude_client()
        client.client.messages.create.return_value = _response([_text_block("ok")])
        client.send_conversation("sys", [{"role": "user", "content": [part]}])
        sent = client.client.messages.create.call_args.kwargs["messages"]
        assert sent[-1]["content"][0]["source"]["media_type"] == "image/jpeg"


def test_a_text_only_bedrock_model_refuses_images() -> None:
    # Bedrock translates messages in its own override; it applies the same
    # check, so DeepSeek on Bedrock is never sent an image.
    client = _build_bedrock_client("deepseek.v3-v1:0")
    assert client.capabilities.accepts_conversation_images is False
    with pytest.raises(AiProviderCapabilityUnsupportedError, match="image"):
        client.send_conversation(
            "sys", [{"role": "user", "content": [media_part(PNG, "image/png")]}]
        )
    client.client.converse.assert_not_called()
    # A PDF is not an image: the check leaves it alone.
    client.client.converse.return_value = _converse_response([{"text": "ok"}])
    client.send_conversation(
        "sys", [{"role": "user", "content": [media_part(PDF, "application/pdf")]}]
    )
