"""Reading and validating uploaded image files."""

from __future__ import annotations

from fastapi import UploadFile

from app.core.errors import AppError

_JPEG = b"\xff\xd8\xff"
_PNG = b"\x89PNG\r\n\x1a\n"
_CHUNK = 64 * 1024


async def read_image(upload: UploadFile, max_bytes: int) -> bytes:
    """Read an upload (at most ``max_bytes``) and check it is a JPEG or PNG."""
    chunks: list[bytes] = []
    size = 0
    while chunk := await upload.read(_CHUNK):
        size += len(chunk)
        if size > max_bytes:
            raise AppError(
                "payload_too_large",
                f"Image is larger than {max_bytes // (1024 * 1024)} MB",
            )
        chunks.append(chunk)
    data = b"".join(chunks)
    if not data.startswith((_JPEG, _PNG)):
        raise AppError("invalid_image", "Only JPEG and PNG images are accepted")
    return data
