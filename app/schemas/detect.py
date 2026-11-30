from __future__ import annotations

from pydantic import BaseModel


class BoundingBox(BaseModel):
    x: float
    y: float
    width: float
    height: float


class FaceQuality(BaseModel):
    ok: bool
    score: float
    reasons: list[str]
    metrics: dict[str, float]


class DetectedFace(BaseModel):
    bbox: BoundingBox
    detection_score: float
    quality: FaceQuality


class DetectResponse(BaseModel):
    faces: list[DetectedFace]
    model_name: str
    model_version: str
    duration_ms: int
