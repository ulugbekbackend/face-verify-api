from __future__ import annotations

from fastapi import APIRouter, Depends, UploadFile

from app.api.deps import RunnerDep, SettingsDep
from app.api.uploads import read_image
from app.core.security import get_current_client
from app.schemas.detect import DetectResponse
from app.services.detect_service import DetectService

router = APIRouter(tags=["detect"], dependencies=[Depends(get_current_client)])


@router.post("/detect", response_model=DetectResponse)
async def detect(image: UploadFile, runner: RunnerDep, settings: SettingsDep) -> DetectResponse:
    """Find faces in an image and rate each one's quality."""
    data = await read_image(image, settings.max_image_bytes)
    return await DetectService(runner).detect(data)
