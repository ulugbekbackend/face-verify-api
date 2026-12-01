"""Face quality assessment: size, sharpness, brightness, detector confidence and pose."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import cv2

if TYPE_CHECKING:
    from face_core.base import Face
    from face_core.image import Image

_BLUR_CROP_SIZE = 112


@dataclass(frozen=True)
class QualityConfig:
    """Thresholds for the quality checks. All are tunable."""

    min_face_width: float = 80.0
    min_sharpness: float = 50.0  # Laplacian variance on a 112x112 grayscale crop
    min_brightness: float = 50.0
    max_brightness: float = 210.0
    min_detector_score: float = 0.6
    max_yaw_ratio: float = 0.45  # nose offset / inter-eye distance
    max_roll_degrees: float = 30.0


@dataclass(frozen=True)
class QualityReport:
    """Result of a quality assessment."""

    ok: bool
    score: float  # 0..1, the weakest of the individual sub-scores
    reasons: tuple[str, ...] = ()
    metrics: dict[str, float] = field(default_factory=dict)


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, value))


def assess_quality(
    image: Image, face: Face, config: QualityConfig | None = None, scale: float = 1.0
) -> QualityReport:
    """Check a detected face and return every reason it is not good enough.

    ``scale`` is the size of ``image`` relative to the original photo (below 1 when it was
    decoded reduced). The face width is judged and reported in original pixels.
    """
    cfg = config or QualityConfig()
    reasons: list[str] = []
    x, y, w, h = face.bbox
    face_width = w / scale

    height, width = image.shape[:2]
    x0, y0 = max(0, int(x)), max(0, int(y))
    x1, y1 = min(width, int(x + w)), min(height, int(y + h))
    crop = image[y0:y1, x0:x1]

    metrics: dict[str, float] = {
        "face_width": float(face_width),
        "detector_score": float(face.score),
    }
    sub_scores = [
        _clip01(face_width / (cfg.min_face_width * 1.5)),
        _clip01(face.score),
    ]

    if face_width < cfg.min_face_width:
        reasons.append("face_too_small")
    if face.score < cfg.min_detector_score:
        reasons.append("low_detector_confidence")

    if crop.size == 0:
        reasons.append("face_out_of_frame")
    else:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (_BLUR_CROP_SIZE, _BLUR_CROP_SIZE), interpolation=cv2.INTER_AREA)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        brightness = float(gray.mean())
        metrics["sharpness"] = sharpness
        metrics["brightness"] = brightness
        sub_scores.append(_clip01(sharpness / (cfg.min_sharpness * 2)))
        if sharpness < cfg.min_sharpness:
            reasons.append("blurry")
        if brightness < cfg.min_brightness:
            reasons.append("too_dark")
        elif brightness > cfg.max_brightness:
            reasons.append("too_bright")

    if face.landmarks.shape == (5, 2):
        right_eye, left_eye, nose = face.landmarks[0], face.landmarks[1], face.landmarks[2]
        eye_dx = float(left_eye[0] - right_eye[0])
        eye_dy = float(left_eye[1] - right_eye[1])
        eye_dist = math.hypot(eye_dx, eye_dy)
        if eye_dist > 0:
            mid_x = float(right_eye[0] + left_eye[0]) / 2
            yaw_ratio = abs(float(nose[0]) - mid_x) / eye_dist
            roll = abs(math.degrees(math.atan2(eye_dy, eye_dx)))
            metrics["yaw_ratio"] = yaw_ratio
            metrics["roll_degrees"] = roll
            if yaw_ratio > cfg.max_yaw_ratio:
                reasons.append("head_turned")
            if roll > cfg.max_roll_degrees:
                reasons.append("head_tilted")

    score = min(sub_scores) if not reasons else min(min(sub_scores), 0.49)
    return QualityReport(ok=not reasons, score=score, reasons=tuple(reasons), metrics=metrics)
