"""Standalone face detection and embedding core (depends only on OpenCV and NumPy)."""

from face_core.base import EmbedResult, Face, FaceEngine
from face_core.errors import (
    EngineNotAvailableError,
    FaceError,
    InvalidImageError,
    LowQualityError,
    MultipleFacesError,
    NoFaceError,
)
from face_core.factory import get_engine
from face_core.quality import QualityConfig, QualityReport, assess_quality

__all__ = [
    "EmbedResult",
    "EngineNotAvailableError",
    "Face",
    "FaceEngine",
    "FaceError",
    "InvalidImageError",
    "LowQualityError",
    "MultipleFacesError",
    "NoFaceError",
    "QualityConfig",
    "QualityReport",
    "assess_quality",
    "get_engine",
]
