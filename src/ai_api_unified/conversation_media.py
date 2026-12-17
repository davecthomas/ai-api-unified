# conversation_media.py
"""
Provider-neutral media in conversation messages.

A user message's `content` may be a list of parts instead of a string:

    {"role": "user", "content": [
        {"type": "text", "text": "What does this contract say about renewal?"},
        media_part(pdf_bytes, "application/pdf", filename="contract.pdf"),
    ]}

Two part types make up the neutral shape:

- `{"type": "text", "text": str}`
- `{"type": "media", "mime_type": str, "data": <base64 str>, "filename": str?}`,
  built with media_part().

Every engine translates the list into its own wire shape (see each engine's
_normalize_messages), so the same history runs on any engine, a fallback
chain may move it, and a router may route it.

Accepted media:

- Images: PNG, JPEG, GIF, and WebP, sent as images.
- PDF, sent as a document. Every engine with tool-use conversations reads
  PDFs: Claude and Bedrock as document blocks, OpenAI as a file part, Gemini
  as inline data.
- Text files (any `text/*` type, plus JSON and XML): decoded as UTF-8 and
  sent as a text part headed with the file name, since no provider needs a
  file wrapper for text and some take none.

Media goes on user messages only. A list with at least one media part is
neutral; its text parts (and text files) are joined into one string when an
engine needs no list. A list of text parts alone is not neutral: that is
also Claude's and Chat Completions' own shape, and stays that engine's
history.
"""

from __future__ import annotations

import base64
import binascii
from dataclasses import dataclass
from typing import Any

NEUTRAL_PART_TEXT: str = "text"
NEUTRAL_PART_MEDIA: str = "media"
MEDIA_KIND_IMAGE: str = "image"
MEDIA_KIND_PDF: str = "pdf"

TUPLE_IMAGE_MIME_TYPES: tuple[str, ...] = (
    "image/png",
    "image/jpeg",
    "image/gif",
    "image/webp",
)
MIME_PDF: str = "application/pdf"
# Non-text/* types that are text all the same.
TUPLE_TEXT_LIKE_MIME_TYPES: tuple[str, ...] = (
    "application/json",
    "application/xml",
)
# Per part and per message: the strictest inline limit among the providers
# (Bedrock and Claude take about this much inline; larger files belong in a
# provider's file store, which a provider-neutral history cannot reference).
INT_MAX_MEDIA_BYTES: int = 20 * 1024 * 1024


@dataclass(frozen=True)
class NeutralPart:
    """
    One validated part of a neutral content list.

    Attributes:
        kind: `text`, `image`, or `pdf`.
        text: The text, for a text part (a text file's decoded content too).
        data: The raw bytes, for an image or PDF.
        mime_type: The media type, for an image or PDF.
        filename: The file name the caller gave, if any.
    """

    kind: str
    text: str = ""
    data: bytes = b""
    mime_type: str = ""
    filename: str | None = None
    # The attached bytes' length; a text file's too, though it travels as
    # text, so it counts toward the per-message cap.
    int_source_bytes: int = 0

    @property
    def base64_data(self) -> str:
        """The bytes as base64 text."""
        # Normal return with the encoded bytes.
        return base64.b64encode(self.data).decode("ascii")

    @property
    def data_url(self) -> str:
        """The bytes as a `data:` URL."""
        # Normal return with the data URL.
        return f"data:{self.mime_type};base64,{self.base64_data}"


def media_part(
    data: bytes | str, mime_type: str, *, filename: str | None = None
) -> dict[str, Any]:
    """
    Builds one neutral media part for a user message's content list.

    Args:
        data: The raw bytes, or the same bytes already base64-encoded.
        mime_type: An image type, `application/pdf`, or a text type.
        filename: Optional name shown to the model (a document title, or
            the heading of a text file).

    Returns:
        The part, JSON-serializable.

    Raises:
        ValueError: The type is not accepted, or the data is empty or not
            valid base64.
    """
    str_data: str = (
        base64.b64encode(data).decode("ascii")
        if isinstance(data, (bytes, bytearray))
        else str(data)
    )
    dict_part: dict[str, Any] = {
        "type": NEUTRAL_PART_MEDIA,
        "mime_type": mime_type,
        "data": str_data,
    }
    if filename:
        # A string, so the part stays JSON-serializable (a Path is not).
        dict_part["filename"] = str(filename)
    # Validated now, so a bad part fails where it was built.
    _media_neutral_part(dict_part, 0)
    # Normal return with the part.
    return dict_part


def is_neutral_content(content: Any) -> bool:
    """
    True when a message content value is a neutral parts list: every part a
    text or media part as described above, and at least one media part.

    A list of text parts alone is left as it is: `[{"type": "text", ...}]` is
    also the Messages API's and Chat Completions' own shape (a replayed
    Claude turn, say), and the library has always treated it as that
    engine's history.
    """
    if not isinstance(content, list) or not any(
        isinstance(part, dict) and part.get("type") == NEUTRAL_PART_MEDIA
        for part in content
    ):
        # Early return: a string, another engine's shape, or text alone.
        return False
    # Normal return after checking every part.
    return all(
        isinstance(part, dict)
        and (
            (
                part.get("type") == NEUTRAL_PART_TEXT
                and isinstance(part.get("text"), str)
                and set(part) <= {"type", "text"}
            )
            or (
                part.get("type") == NEUTRAL_PART_MEDIA
                and set(part) <= {"type", "mime_type", "data", "filename"}
            )
        )
        for part in content
    )


def has_neutral_media(messages: Any) -> bool:
    """True when any message carries a neutral media part."""
    if not isinstance(messages, list):
        # Early return: no history.
        return False
    # Normal return after scanning the messages.
    return any(
        isinstance(message, dict)
        and is_neutral_content(message.get("content"))
        and any(part.get("type") == NEUTRAL_PART_MEDIA for part in message["content"])
        for message in messages
    )


def has_neutral_images(messages: Any) -> bool:
    """True when any message carries a neutral image part."""
    if not isinstance(messages, list):
        # Early return: no history.
        return False
    # Normal return after scanning the messages.
    return any(
        isinstance(message, dict)
        and is_neutral_content(message.get("content"))
        and any(
            part.get("type") == NEUTRAL_PART_MEDIA
            and _normalized_mime(part.get("mime_type")) in TUPLE_IMAGE_MIME_TYPES
            for part in message["content"]
        )
        for message in messages
    )


# Aliases some clients send for an accepted type.
DICT_MIME_ALIASES: dict[str, str] = {
    "image/jpg": "image/jpeg",
    "image/pjpeg": "image/jpeg",
}


def _normalized_mime(mime_type: Any) -> str:
    """A media type lowercased, without parameters, with aliases resolved."""
    str_mime: str = str(mime_type or "").split(";")[0].strip().lower()
    # Normal return with the canonical type.
    return DICT_MIME_ALIASES.get(str_mime, str_mime)


def _decoded(str_data: Any, int_index: int) -> bytes:
    """The bytes of a part's base64 data, refused before decoding when the
    text alone is over the limit."""
    if not isinstance(str_data, str) or not str_data.strip():
        raise ValueError(f"Media part {int_index} has no data.")
    # Line-wrapped base64 (base64.encodebytes, MIME bodies) is still base64.
    str_compact: str = "".join(str_data.split())
    if len(str_compact) * 3 // 4 > INT_MAX_MEDIA_BYTES + 2:
        raise ValueError(
            f"Media part {int_index} is about {len(str_compact) * 3 // 4} bytes; "
            f"the limit is {INT_MAX_MEDIA_BYTES}."
        )
    try:
        data: bytes = base64.b64decode(str_compact, validate=True)
    except (binascii.Error, ValueError) as error:
        raise ValueError(f"Media part {int_index} data is not valid base64.") from error
    if not data:
        raise ValueError(f"Media part {int_index} has no data.")
    if len(data) > INT_MAX_MEDIA_BYTES:
        raise ValueError(
            f"Media part {int_index} is {len(data)} bytes; the limit is "
            f"{INT_MAX_MEDIA_BYTES}."
        )
    # Normal return with the bytes.
    return data


def _is_text_mime(str_mime: str) -> bool:
    """True for a type whose bytes are text."""
    # Normal return with the check.
    return str_mime.startswith("text/") or str_mime in TUPLE_TEXT_LIKE_MIME_TYPES


def is_text_mime(mime_type: Any) -> bool:
    """True for a media type, as a caller wrote it, whose bytes are text."""
    # Normal return with the check on the normalized type.
    return _is_text_mime(_normalized_mime(mime_type))


def _matches_signature(str_mime: str, data: bytes) -> bool:
    """True when the bytes start the way files of the type do."""
    if str_mime == "image/png":
        return data.startswith(b"\x89PNG")
    if str_mime == "image/jpeg":
        return data.startswith(b"\xff\xd8\xff")
    if str_mime == "image/gif":
        return data.startswith((b"GIF87a", b"GIF89a"))
    if str_mime == "image/webp":
        return data[:4] == b"RIFF" and data[8:12] == b"WEBP"
    if str_mime == MIME_PDF:
        # The header may follow up to 1024 bytes of leading junk.
        return b"%PDF" in data[:1024]
    return True


def _media_neutral_part(dict_part: dict[str, Any], int_index: int) -> NeutralPart:
    """Validates one media part and returns it as a NeutralPart."""
    str_mime: str = _normalized_mime(dict_part.get("mime_type"))
    filename: Any = dict_part.get("filename")
    str_filename: str | None = str(filename) if filename else None
    data: bytes = _decoded(dict_part.get("data"), int_index)
    if (
        str_mime in TUPLE_IMAGE_MIME_TYPES or str_mime == MIME_PDF
    ) and not _matches_signature(str_mime, data):
        raise ValueError(
            f"Media part {int_index} is not a {str_mime} file: its bytes do "
            "not start as one. Was the data base64-encoded twice? Pass the "
            "raw bytes, or a base64 string."
        )
    if str_mime in TUPLE_IMAGE_MIME_TYPES:
        # Early return with an image part.
        return NeutralPart(
            kind=MEDIA_KIND_IMAGE,
            data=data,
            mime_type=str_mime,
            filename=str_filename,
            int_source_bytes=len(data),
        )
    if str_mime == MIME_PDF:
        # Early return with a document part.
        return NeutralPart(
            kind=MEDIA_KIND_PDF,
            data=data,
            mime_type=str_mime,
            filename=str_filename,
            int_source_bytes=len(data),
        )
    if _is_text_mime(str_mime):
        try:
            str_text: str = data.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError(
                f"Media part {int_index} ({str_mime}) is not UTF-8 text."
            ) from error
        str_heading: str = str_filename or "attached file"
        # Early return: a text file travels as text.
        return NeutralPart(
            kind=NEUTRAL_PART_TEXT,
            text=f"--- {str_heading} ({str_mime}) ---\n{str_text}\n--- end of {str_heading} ---",
            filename=str_filename,
            int_source_bytes=len(data),
        )
    raise ValueError(
        f"Media part {int_index} has type {str_mime or '(none)'!r}; conversation "
        "messages take PNG, JPEG, GIF, or WebP images, PDF, and text files."
    )


def neutral_parts(content: list[dict[str, Any]], str_role: str) -> list[NeutralPart]:
    """
    Validates a neutral parts list and returns its parts.

    Args:
        content: A list is_neutral_content accepted.
        str_role: The message's role; media goes on user messages only.

    Returns:
        The parts, in order.

    Raises:
        ValueError: A media part on a non-user message, an unaccepted type,
            bad data, or more than INT_MAX_MEDIA_BYTES of media in one
            message.
    """
    list_parts: list[NeutralPart] = []
    int_total: int = 0
    # Loop over the parts, validating each.
    for int_index, dict_part in enumerate(content):
        if dict_part.get("type") == NEUTRAL_PART_TEXT:
            if dict_part["text"].strip():
                # A blank part (an empty caption) is dropped: Anthropic and
                # Bedrock refuse an empty text block.
                list_parts.append(
                    NeutralPart(kind=NEUTRAL_PART_TEXT, text=dict_part["text"])
                )
            continue
        if str_role != "user":
            raise ValueError(
                f"Media parts go on user messages only; a {str_role!r} message "
                "carries one."
            )
        part: NeutralPart = _media_neutral_part(dict_part, int_index)
        int_total += part.int_source_bytes
        if int_total > INT_MAX_MEDIA_BYTES:
            raise ValueError(
                f"One message carries {int_total} bytes of media; the limit is "
                f"{INT_MAX_MEDIA_BYTES}."
            )
        list_parts.append(part)
    # Normal return with the validated parts.
    return list_parts


def media_text(dict_part: Any) -> str | None:
    """
    The text of a media part that is a text file, as the model will see it;
    None for an image, a PDF, or a part that does not validate (the engine
    refuses those when it translates the message). The type is checked
    first, so an image or PDF is never decoded here.
    """
    if not isinstance(dict_part, dict) or not _is_text_mime(
        _normalized_mime(dict_part.get("mime_type"))
    ):
        # Early return: binary media carries no text the checks can read.
        return None
    try:
        part: NeutralPart = _media_neutral_part(dict_part, 0)
    except ValueError:
        # Early return: not readable here; the engine reports why.
        return None
    # Normal return with the text, or None for binary media.
    return part.text if part.kind == NEUTRAL_PART_TEXT else None


def joined_text(list_parts: list[NeutralPart]) -> str | None:
    """The parts as one string when all are text, else None."""
    if any(part.kind != NEUTRAL_PART_TEXT for part in list_parts):
        # Early return: an image or document cannot be a string.
        return None
    # Normal return with the joined text.
    return "\n\n".join(part.text for part in list_parts)


__all__ = [
    "INT_MAX_MEDIA_BYTES",
    "MEDIA_KIND_IMAGE",
    "MEDIA_KIND_PDF",
    "NEUTRAL_PART_MEDIA",
    "NEUTRAL_PART_TEXT",
    "NeutralPart",
    "has_neutral_media",
    "is_neutral_content",
    "is_text_mime",
    "joined_text",
    "media_part",
    "media_text",
    "has_neutral_images",
    "neutral_parts",
]
