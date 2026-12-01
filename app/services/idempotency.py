"""Helpers for ``Idempotency-Key`` handling shared by the verification services."""

from __future__ import annotations

from typing import TYPE_CHECKING

from app.core.errors import AppError

if TYPE_CHECKING:
    from app.models import Verification

REPLAY_HEADER = "Idempotent-Replayed"


def check_same_request(
    existing: Verification, *, type: str, image1_sha256: str, image2_sha256: str | None
) -> None:
    """The same key may only be reused for the same request."""
    if (existing.type, existing.image1_sha256, existing.image2_sha256) != (
        type,
        image1_sha256,
        image2_sha256,
    ):
        raise AppError(
            "idempotency_conflict",
            "This Idempotency-Key was already used for a different request",
        )


def replayed_error(existing: Verification) -> AppError:
    """The error to return when the original request had failed."""
    code = existing.error_code or "internal_error"
    return AppError(
        code,
        f"The original request failed with '{code}'",
        {"replayed": True, "verification_id": str(existing.id)},
        headers={REPLAY_HEADER: "true"},
    )
