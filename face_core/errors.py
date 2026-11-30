"""Errors raised by face_core. Each carries a stable machine-readable ``code``."""

from __future__ import annotations

from typing import Any


class FaceError(Exception):
    """Base class for all expected, user-facing face processing errors."""

    code = "face_error"

    def __init__(self, message: str = "", details: dict[str, Any] | None = None) -> None:
        super().__init__(message or self.code)
        self.message = message or self.code
        self.details: dict[str, Any] = details or {}


class InvalidImageError(FaceError):
    """The input bytes are not a decodable image."""

    code = "invalid_image"


class NoFaceError(FaceError):
    """No face was found in the image."""

    code = "no_face"


class MultipleFacesError(FaceError):
    """More than one face was found and only one is allowed."""

    code = "multiple_faces"

    def __init__(self, count: int) -> None:
        super().__init__(f"Found {count} faces, expected exactly one", {"count": count})
        self.count = count


class LowQualityError(FaceError):
    """The face was found but its quality is too low."""

    code = "low_quality"

    def __init__(self, reasons: tuple[str, ...], metrics: dict[str, float] | None = None) -> None:
        super().__init__(
            "Face quality is too low: " + ", ".join(reasons),
            {"reasons": list(reasons), "metrics": metrics or {}},
        )
        self.reasons = reasons


class EngineNotAvailableError(RuntimeError):
    """The requested engine cannot be used (optional dependency or model files missing)."""
