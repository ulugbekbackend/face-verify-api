from __future__ import annotations

from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    """The face rectangle in pixels of the photo you sent."""

    x: float = Field(description="Left edge.")
    y: float = Field(description="Top edge.")
    width: float
    height: float


class FaceQuality(BaseModel):
    ok: bool = Field(description="True when the face is good enough to compare.")
    score: float = Field(description="From 0 to 1. Below 0.5 when `ok` is false.")
    reasons: list[str] = Field(
        description="Why the face is not good: `face_too_small`, `low_detector_confidence`, "
        "`blurry`, `too_dark`, `too_bright`, `head_turned`, `head_tilted`, `face_out_of_frame`."
    )
    metrics: dict[str, float] = Field(
        description="Measured values, for example `face_width` (pixels), `sharpness`, "
        "`brightness`, `yaw_ratio` and `roll_degrees`."
    )


class DetectedFace(BaseModel):
    bbox: BoundingBox
    detection_score: float = Field(description="How sure the detector is that this is a face.")
    quality: FaceQuality


class DetectResponse(BaseModel):
    faces: list[DetectedFace] = Field(description="Empty when no face was found.")
    model_name: str
    model_version: str
    duration_ms: int
