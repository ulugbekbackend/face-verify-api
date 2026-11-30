from __future__ import annotations

from typing import TYPE_CHECKING

from app.core.errors import AppError
from app.schemas.detect import BoundingBox, DetectedFace, DetectResponse, FaceQuality

if TYPE_CHECKING:
    from app.workers.runner import EngineRunner


class DetectService:
    def __init__(self, runner: EngineRunner) -> None:
        self._runner = runner

    async def detect(self, data: bytes) -> DetectResponse:
        outcome = await self._runner.detect(data)
        if outcome.error is not None:
            raise AppError(outcome.error.code, outcome.error.message, outcome.error.details)
        faces = [
            DetectedFace(
                bbox=BoundingBox(x=f.bbox[0], y=f.bbox[1], width=f.bbox[2], height=f.bbox[3]),
                detection_score=f.detection_score,
                quality=FaceQuality(
                    ok=f.quality_ok,
                    score=f.quality_score,
                    reasons=list(f.quality_reasons),
                    metrics=f.quality_metrics,
                ),
            )
            for f in outcome.faces
        ]
        return DetectResponse(
            faces=faces,
            model_name=outcome.model_name,
            model_version=outcome.model_version,
            duration_ms=outcome.duration_ms,
        )
