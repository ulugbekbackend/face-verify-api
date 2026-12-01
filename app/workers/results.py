"""Plain, picklable result objects passed from worker processes to the API."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ErrorInfo:
    code: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FaceInfo:
    bbox: tuple[float, float, float, float]
    detection_score: float
    quality_ok: bool
    quality_score: float
    quality_reasons: tuple[str, ...]
    quality_metrics: dict[str, float]


@dataclass(frozen=True)
class DetectOutcome:
    model_name: str
    model_version: str
    duration_ms: int
    faces: tuple[FaceInfo, ...] = ()
    error: ErrorInfo | None = None


@dataclass(frozen=True)
class PairOutcome:
    model_name: str
    model_version: str
    default_threshold: float
    duration_ms: int
    score: float | None = None
    error: ErrorInfo | None = None


@dataclass(frozen=True)
class EmbedOutcome:
    """A single embedded face, used when enrolling or verifying against a subject."""

    model_name: str
    model_version: str
    default_threshold: float
    duration_ms: int
    embedding: bytes | None = None  # float32 bytes
    quality_score: float = 0.0
    error: ErrorInfo | None = None
