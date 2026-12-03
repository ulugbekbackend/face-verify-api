"""Shared OpenAPI texts: error responses and the Idempotency-Key header."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import Header, Path

Responses = dict[int | str, dict[str, Any]]

IdempotencyKey = Annotated[
    str | None,
    Header(
        min_length=1,
        max_length=255,
        description=(
            "Optional unique key for this request (for example a UUID). Sending the same key "
            "again returns the stored result instead of checking again, and the response has "
            "`Idempotent-Replayed: true`. The same key with different images gives "
            "`409 idempotency_conflict`. Use it so that retries are safe."
        ),
    ),
]

EXTERNAL_ID_MAX_LENGTH = 255  # the size of subjects.external_id

ExternalId = Annotated[
    str,
    Path(
        min_length=1,
        max_length=EXTERNAL_ID_MAX_LENGTH,
        description="Your own id for the person, for example an employee number (1-255 chars).",
    ),
]

AUTH_ERRORS: Responses = {
    401: {"description": "`unauthorized`: the `X-API-Key` header is missing, wrong or disabled."},
    429: {
        "description": (
            "`rate_limited`: this API key sent more than `RATE_LIMIT_PER_MINUTE` requests. "
            "Wait for the `Retry-After` seconds."
        )
    },
}

IMAGE_ERRORS: Responses = {
    400: {
        "description": (
            "`invalid_image`: the file is not a JPEG or PNG, cannot be decoded, "
            "or is larger than 50 megapixels."
        )
    },
    413: {"description": "`payload_too_large`: the file is larger than `MAX_IMAGE_MB`."},
    503: {
        "description": (
            "`server_busy`: the work queue is full. Wait for the `Retry-After` seconds "
            "and send the request again."
        )
    },
}

FACE_ERRORS: Responses = {
    422: {
        "description": (
            "The photo cannot be used. `no_face`: no face found. `multiple_faces`: more than "
            "one face. `low_quality`: the face is too small, blurry, dark, bright or turned "
            "(see `details`). `validation_error`: the request is malformed."
        )
    },
}

ADMIN_ERRORS: Responses = {
    401: {"description": "`unauthorized`: the `X-Admin-Key` header is missing or wrong."},
    404: {
        "description": (
            "`not_found`: no such client, or the admin API is switched off "
            "(`ADMIN_API_KEY` is empty)."
        )
    },
}

API_DESCRIPTION = """
Face comparison service. It tells whether two photos show the same person, and it can
remember people so that new photos are checked against them.

**How to call it.** Send your API key in the `X-API-Key` header (in this page, paste it into
the `x-api-key` field of each request). Keys are created with the admin endpoints.
Photos are sent as `multipart/form-data` (JPEG or PNG).

**Errors** always look like `{"error": {"code": "...", "message": "...", "details": {}}}`.
Branch on `code`, it will not change.

**Retries.** Send an `Idempotency-Key` with verify requests, then retrying is safe. On
`503` wait for `Retry-After` seconds.

**Warning.** There is no liveness detection. The service cannot tell a real face from a
photo of a photo, so do not use it alone to protect anything sensitive.
""".strip()

TAGS: list[dict[str, str]] = [
    {"name": "detect", "description": "Look at one photo: where are the faces, are they good?"},
    {"name": "verify", "description": "Compare two photos with each other."},
    {
        "name": "subjects",
        "description": "Remember a person with reference photos, then check new photos "
        "against them.",
    },
    {"name": "verifications", "description": "History of the checks that were made."},
    {"name": "admin", "description": "Create and manage API clients. Needs `X-Admin-Key`."},
    {"name": "health", "description": "Liveness and readiness probes. No key needed."},
]
